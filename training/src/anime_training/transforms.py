"""Image transforms for training, validation and serving.

The deterministic transform is the reference. It is written first and defined
once, and the training transform is then chosen to agree with it on scale.
Getting that agreement wrong is the usual source of a model that validates well
and then underperforms in production: the network is fine, it is simply being
shown objects at a different size than it was trained on.

Three pipelines, two of which must be byte-identical:

    build_train_transform      -- stochastic, training only
    build_inference_transform  -- deterministic, used for validation AND serving

Validation deliberately uses the serving transform so that the number chosen for
model selection is measured through the same pipeline that will run in the API.
"""

from __future__ import annotations

from PIL import Image
from torchvision import transforms

from .config import IMAGENET_MEAN, IMAGENET_STD, AugmentConfig, DataConfig


def resize_edge(data: DataConfig) -> int:
    """Shorter-edge size to resize to before the deterministic centre crop.

    Chosen so that cropping `input_size` out of it keeps exactly
    `center_crop_ratio` of the frame -- the standard Resize(256)+CenterCrop(224)
    relationship, expressed in terms of the ratio rather than hard-coded.
    """
    return round(data.input_size / data.center_crop_ratio)


def expected_train_area(augment: AugmentConfig) -> float:
    """Mean fraction of the source area that RandomResizedCrop keeps.

    RandomResizedCrop samples the crop area uniformly from
    [min_scale, max_scale], so the expectation is just the midpoint. This exists
    so the scale agreement with inference can be asserted in a test rather than
    left as a comment nobody checks.
    """
    return (augment.min_scale + augment.max_scale) / 2.0


def inference_crop_area(data: DataConfig) -> float:
    """Fraction of the source area the deterministic centre crop keeps."""
    return data.center_crop_ratio**2


def build_inference_transform(data: DataConfig) -> transforms.Compose:
    """Deterministic pipeline used for validation, test and serving.

    Input is a PIL RGB image that has already been through offline
    preprocessing (EXIF corrected, RGB, letterboxed square). At serving time the
    API applies the same offline steps to the upload before calling this.
    """
    return transforms.Compose(
        [
            transforms.Resize(resize_edge(data), interpolation=Image.BICUBIC),
            transforms.CenterCrop(data.input_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_display_transform(data: DataConfig) -> transforms.Compose:
    """The geometric half of the inference pipeline, stopping before ToTensor.

    Produces the PIL image corresponding exactly to what the network receives,
    for overlaying a Grad-CAM heatmap. Reconstructing this by denormalising the
    input tensor would round-trip through float and reintroduce the very
    train/serve drift the shared-transform design exists to prevent, so the
    geometry is expressed once and this reuses it.
    """
    return transforms.Compose(
        [
            transforms.Resize(resize_edge(data), interpolation=Image.BICUBIC),
            transforms.CenterCrop(data.input_size),
        ]
    )


def build_train_transform(data: DataConfig, augment: AugmentConfig) -> transforms.Compose:
    """Stochastic pipeline for training only.

    Augmentation is intentionally moderate. These classes are distinguished by
    hair colour, eye shape and costume detail at roughly 30 pixels, so heavy
    colour jitter or large rotations remove the very features being learned.
    """
    steps: list[object] = [
        transforms.RandomResizedCrop(
            data.input_size,
            scale=(augment.min_scale, augment.max_scale),
            # Narrow ratio range: the offline letterbox already made every image
            # square, so aggressive aspect distortion here would only stretch
            # characters into shapes that never occur at inference.
            ratio=(0.85, 1.18),
            interpolation=Image.BICUBIC,
        )
    ]

    if augment.hflip_prob > 0:
        # Safe for these 15 characters: none is defined by an asymmetric marking
        # that a mirror would turn into a different character. Revisit if a class
        # with a one-sided scar or eyepatch is ever added.
        steps.append(transforms.RandomHorizontalFlip(p=augment.hflip_prob))

    if augment.rotation_degrees > 0:
        steps.append(
            transforms.RandomAffine(
                degrees=augment.rotation_degrees,
                translate=(0.05, 0.05),
                scale=(0.95, 1.05),
                interpolation=transforms.InterpolationMode.BILINEAR,
                # Matches the offline letterbox colour so rotation does not
                # introduce black wedges the model never sees at serving time.
                fill=(114, 114, 114),
            )
        )

    if augment.color_jitter > 0:
        steps.append(
            transforms.ColorJitter(
                brightness=augment.color_jitter,
                contrast=augment.color_jitter,
                saturation=augment.color_jitter,
                # Hue is jittered far less than the rest: shifting hue turns
                # orange-haired Ichigo toward blond Kisuke, which is label noise
                # rather than augmentation.
                hue=augment.color_jitter * 0.15,
            )
        )

    if augment.blur_prob > 0:
        steps.append(
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))],
                p=augment.blur_prob,
            )
        )

    steps += [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(steps)
