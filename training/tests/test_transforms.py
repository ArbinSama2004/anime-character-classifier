"""Tests for the transform pipelines.

The important one is test_train_and_inference_scales_agree. Scale mismatch
between training and serving is invisible in validation metrics when validation
uses the training transform, and it is the most common cause of a model that
scores well offline and disappoints in production. Pinning it here means the
agreement cannot drift when the augmentation config is tuned.
"""

from __future__ import annotations

import pytest
import torch
from PIL import Image

from anime_training.config import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    AugmentConfig,
    Config,
    DataConfig,
)
from anime_training.transforms import (
    build_inference_transform,
    build_train_transform,
    expected_train_area,
    inference_crop_area,
    resize_edge,
)


@pytest.fixture
def sample_image() -> Image.Image:
    """A 320x320 letterboxed square, matching what Stage 1 produces."""
    return Image.new("RGB", (320, 320), (114, 114, 114))


def test_inference_transform_is_deterministic(sample_image):
    transform = build_inference_transform(DataConfig())
    first = transform(sample_image)
    second = transform(sample_image)
    assert torch.equal(first, second), "inference transform must not be stochastic"


def test_train_transform_is_stochastic(sample_image):
    # A textured image, since augmentation of a flat colour can coincidentally match.
    image = Image.effect_noise((320, 320), 64).convert("RGB")
    transform = build_train_transform(DataConfig(), AugmentConfig())
    torch.manual_seed(0)
    first = transform(image)
    torch.manual_seed(1)
    second = transform(image)
    assert not torch.equal(first, second)


@pytest.mark.parametrize("input_size", [224, 288, 320])
def test_both_transforms_emit_the_configured_shape(sample_image, input_size):
    data = DataConfig(input_size=input_size)
    assert build_inference_transform(data)(sample_image).shape == (3, input_size, input_size)
    assert build_train_transform(data, AugmentConfig())(sample_image).shape == (
        3, input_size, input_size,
    )


def test_train_and_inference_scales_agree():
    """The mean training crop area must match what the centre crop keeps.

    RandomResizedCrop(scale=(0.55, 1.0)) has mean area 0.775; a 0.875 centre crop
    keeps 0.766. Within 5 points, so the network sees characters at the same size
    during training and serving.
    """
    data, augment = DataConfig(), AugmentConfig()
    train_area = expected_train_area(augment)
    serve_area = inference_crop_area(data)
    assert abs(train_area - serve_area) < 0.05, (
        f"train mean crop area {train_area:.3f} vs inference crop area "
        f"{serve_area:.3f} -- the model would be trained and served at different scales"
    )


def test_resize_edge_follows_the_crop_ratio():
    assert resize_edge(DataConfig(input_size=224, center_crop_ratio=0.875)) == 256
    assert resize_edge(DataConfig(input_size=320, center_crop_ratio=0.875)) == 366


def test_normalization_uses_imagenet_statistics(sample_image):
    """Pretrained weights are only valid under the statistics they were trained with."""
    tensor = build_inference_transform(DataConfig())(sample_image)
    expected = [(114 / 255 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD, strict=True)]
    for channel, value in enumerate(expected):
        assert tensor[channel].mean().item() == pytest.approx(value, abs=1e-4)


def test_configs_on_disk_all_load_and_validate():
    from pathlib import Path

    configs = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))
    assert configs, "no training configs found"
    for path in configs:
        config = Config.from_yaml(path)
        assert config.model.architecture in ("resnet18", "mobilenet_v2")
        assert config.data.input_size % 32 == 0


def test_invalid_config_values_are_rejected():
    with pytest.raises(ValueError):
        DataConfig(input_size=225)
    with pytest.raises(ValueError):
        DataConfig(center_crop_ratio=1.5)
    with pytest.raises(ValueError):
        AugmentConfig(min_scale=0.9, max_scale=0.5)
