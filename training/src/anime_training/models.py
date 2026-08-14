"""Model construction and the two-phase freeze/unfreeze schedule."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models

from .config import ModelConfig

# Layer at which the backbone is unfrozen for fine-tuning, per architecture.
# Everything from this module onward becomes trainable in phase B; earlier layers
# stay frozen because generic edge and texture filters do not need 361 images of
# supervision to improve, and unfreezing them invites overfitting.
DEFAULT_UNFREEZE = {"resnet18": "layer3", "mobilenet_v2": "features.14"}

# Grad-CAM target: the last convolutional block before global pooling.
GRADCAM_LAYER = {"resnet18": "layer4", "mobilenet_v2": "features.18"}


def build_model(config: ModelConfig, num_classes: int) -> nn.Module:
    """Load a pretrained backbone and replace its head with a num_classes output."""
    if config.architecture == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if config.pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(config.dropout), nn.Linear(in_features, num_classes))

    elif config.architecture == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if config.pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(config.dropout), nn.Linear(in_features, num_classes)
        )

    else:  # pragma: no cover - guarded by ModelConfig validation
        raise ValueError(f"unsupported architecture: {config.architecture}")

    return model


def head_parameters(model: nn.Module, architecture: str):
    return (model.fc if architecture == "resnet18" else model.classifier).parameters()


def freeze_backbone(model: nn.Module, architecture: str) -> None:
    """Phase A: only the freshly initialised head learns.

    A randomly initialised head produces large early gradients. Letting those
    flow into pretrained weights destroys the features that transfer learning
    exists to reuse, so the backbone is held fixed until the head is sane.
    """
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in head_parameters(model, architecture):
        parameter.requires_grad = True


def unfreeze_from(model: nn.Module, architecture: str, layer_name: str | None = None) -> list[str]:
    """Phase B: unfreeze the upper backbone, keeping early generic layers frozen.

    Returns the names of the modules made trainable, for logging.
    """
    target = layer_name or DEFAULT_UNFREEZE[architecture]

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in head_parameters(model, architecture):
        parameter.requires_grad = True

    unfrozen: list[str] = []
    reached = False
    for name, module in model.named_children():
        if name == target.split(".")[0]:
            reached = True
        if not reached:
            continue
        # For nested targets like "features.14", start partway into the block.
        if "." in target and name == target.split(".")[0]:
            start = int(target.split(".")[1])
            for child_name, child in module.named_children():
                if child_name.isdigit() and int(child_name) >= start:
                    for parameter in child.parameters():
                        parameter.requires_grad = True
                    unfrozen.append(f"{name}.{child_name}")
            continue
        for parameter in module.parameters():
            parameter.requires_grad = True
        unfrozen.append(name)

    return unfrozen


def trainable_parameter_count(model: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def select_device(prefer: str | None = None) -> torch.device:
    """CUDA on Colab, MPS on Apple silicon, CPU otherwise."""
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
