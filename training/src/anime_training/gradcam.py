"""Grad-CAM: which regions of the input drove a prediction.

Weights the target convolutional layer's activation maps by the gradient of the
predicted class score with respect to those activations, then upsamples the
result to input resolution. High values mark regions that, had they been
different, would most have changed the score for that class.

The target layer per architecture is recorded in checkpoint metadata as
`gradcam_layer` (see anime_training.models.GRADCAM_LAYER) -- the last
convolutional block before global pooling, which is where spatial layout still
exists but features are semantic rather than edge-level.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

# Blue -> cyan -> green -> yellow -> red. Defined as interpolation stops rather
# than pulling in matplotlib, which would be a heavyweight dependency for the
# serving container to carry for one colour ramp.
_STOP_POSITIONS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
_STOP_RED = np.array([0, 0, 0, 255, 255])
_STOP_GREEN = np.array([0, 160, 220, 220, 0])
_STOP_BLUE = np.array([143, 255, 120, 0, 0])


def resolve_layer(model: nn.Module, dotted_name: str) -> nn.Module:
    """Look up a submodule by dotted path, e.g. 'layer4' or 'features.18'.

    nn.Sequential registers its children under their integer index as an
    attribute name, so plain getattr handles both forms.
    """
    module: nn.Module = model
    for part in dotted_name.split("."):
        module = getattr(module, part)
    return module


class GradCAM:
    """Captures a layer's activations and their gradients via hooks.

    Use as a context manager -- the hooks must be removed afterwards or they
    stay attached to the shared model instance and leak tensors on every
    subsequent forward pass.
    """

    def __init__(self, model: nn.Module, layer_name: str):
        self.model = model
        self.layer = resolve_layer(model, layer_name)
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handle = self.layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output: torch.Tensor) -> None:
        self._activations = output
        # A hook on the tensor itself rather than a module backward hook:
        # module-level backward hooks are unreliable around the in-place ReLUs
        # inside torchvision's residual blocks, whereas a tensor hook fires
        # exactly when this specific tensor's gradient is computed.
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad.detach()

    def close(self) -> None:
        self._handle.remove()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def heatmap(self, input_tensor: torch.Tensor, class_index: int) -> np.ndarray:
        """Return a HxW heatmap in [0, 1], sized to match `input_tensor`.

        Requires gradients, so this cannot run inside torch.no_grad() -- the
        enable_grad below makes that explicit rather than depending on the
        caller's context.
        """
        with torch.enable_grad():
            self.model.zero_grad(set_to_none=True)
            logits = self.model(input_tensor)

            if self._activations is None or not self._activations.requires_grad:
                raise RuntimeError(
                    "target layer produced no grad-tracked activations -- Grad-CAM "
                    "needs the model's parameters to require grad and must not run "
                    "inside torch.no_grad()"
                )

            # Backward from the raw class logit, not the softmax probability:
            # softmax gradients are attenuated by the other 14 classes, which
            # washes out the map for confident predictions.
            logits[0, class_index].backward()

        if self._gradients is None:  # pragma: no cover - guarded by the check above
            raise RuntimeError("no gradients captured for the target layer")

        # Global-average-pool the gradients into one weight per channel: how much
        # this channel's presence anywhere mattered to the score.
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations.detach()).sum(dim=1, keepdim=True)

        # ReLU keeps only evidence *for* the class; negative values are evidence
        # for other classes and would be misleading shown as "what it looked at".
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False
        )

        cam = cam[0, 0].cpu().numpy()
        cam -= cam.min()
        peak = cam.max()
        # An all-zero map means no positive evidence anywhere; return it flat
        # rather than dividing by zero into NaNs.
        return cam / peak if peak > 0 else cam


def apply_colormap(cam: np.ndarray) -> np.ndarray:
    """Map a [0, 1] heatmap to an RGB uint8 array."""
    flat = cam.ravel()
    channels = [
        np.interp(flat, _STOP_POSITIONS, stop).reshape(cam.shape)
        for stop in (_STOP_RED, _STOP_GREEN, _STOP_BLUE)
    ]
    return np.stack(channels, axis=-1).astype(np.uint8)


def overlay_heatmap(base: Image.Image, cam: np.ndarray, alpha: float = 0.6) -> Image.Image:
    """Blend a heatmap over the image the model actually saw.

    Blending is weighted by the heatmap's own intensity, so cold regions stay
    close to the original image instead of being uniformly tinted. That keeps
    the character recognisable, which is the point of showing this at all.
    """
    base_array = np.asarray(base.convert("RGB"), dtype=np.float32)
    heat = apply_colormap(cam).astype(np.float32)

    weight = (alpha * cam)[..., None]
    blended = base_array * (1.0 - weight) + heat * weight
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8))
