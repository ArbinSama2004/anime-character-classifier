"""Tests for Grad-CAM.

The load-bearing one is test_heatmap_depends_on_the_target_class: a Grad-CAM
implementation with the gradient wired up wrongly still returns a plausible
looking heatmap, but the same one for every class. Shape and range checks alone
would not catch that.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from anime_training.config import ModelConfig
from anime_training.gradcam import (
    GradCAM,
    apply_colormap,
    overlay_heatmap,
    resolve_layer,
)
from anime_training.models import GRADCAM_LAYER, build_model

NUM_CLASSES = 15


@pytest.fixture(scope="module")
def model():
    # Untrained weights are fine here: these tests check the mechanism, not
    # whether the highlighted region is semantically correct.
    net = build_model(ModelConfig(architecture="resnet18", pretrained=False), NUM_CLASSES)
    net.eval()
    return net


@pytest.fixture
def sample_input():
    torch.manual_seed(0)
    return torch.randn(1, 3, 224, 224)


@pytest.mark.parametrize(
    ("architecture", "layer_name"),
    [("resnet18", "layer4"), ("mobilenet_v2", "features.18")],
)
def test_resolve_layer_handles_both_architectures(architecture, layer_name):
    """Dotted paths must work for nn.Sequential indices as well as named attributes."""
    net = build_model(ModelConfig(architecture=architecture, pretrained=False), NUM_CLASSES)
    layer = resolve_layer(net, GRADCAM_LAYER[architecture])
    assert layer is not None
    assert resolve_layer(net, layer_name) is layer


def test_heatmap_has_input_resolution_and_unit_range(model, sample_input):
    with GradCAM(model, "layer4") as explainer:
        cam = explainer.heatmap(sample_input, class_index=0)

    assert cam.shape == (224, 224)
    assert cam.min() >= 0.0
    assert cam.max() <= 1.0
    assert not np.isnan(cam).any()


def test_heatmap_depends_on_the_target_class(model, sample_input):
    """A miswired Grad-CAM returns the same map for every class.

    Checked across all 15 classes and asserted as "at least one pair differs",
    not a fixed pair of indices: on an untrained network, any single class has
    a real independent chance of producing an all-zero map (see
    test_heatmap_is_not_uniform), so two arbitrarily chosen classes can
    coincidentally land on that same degenerate case and appear falsely equal.
    That made a 3-fixed-class version of this test flaky roughly 1 run in 15.
    With 15 classes compared pairwise, that coincidence would have to hold for
    every single pair simultaneously to produce a false pass.
    """
    maps = []
    for class_index in range(NUM_CLASSES):
        with GradCAM(model, "layer4") as explainer:
            maps.append(explainer.heatmap(sample_input, class_index))

    all_pairs_equal = all(
        np.allclose(maps[i], maps[j])
        for i in range(NUM_CLASSES)
        for j in range(i + 1, NUM_CLASSES)
    )
    assert not all_pairs_equal, "every class produced an identical map"


def test_heatmap_is_not_uniform(model, sample_input):
    """A flat map means the weighting collapsed and nothing is being localised.

    Checked across several classes rather than one fixed index: on an
    untrained network with random weights, the post-ReLU map for any single
    class has a real (~20% in testing) chance of coming out all-zero just
    because that class's gradient happens to be non-positive everywhere in the
    target layer -- a property of Grad-CAM on random weights, not a bug. That
    made a single-class version of this test flaky. Requiring at least one of
    several classes to vary keeps the test able to catch an actual collapsed
    weighting (e.g. every class produces the same flat map) while not failing
    on this benign per-class randomness.
    """
    stds = []
    for class_index in range(NUM_CLASSES):
        with GradCAM(model, "layer4") as explainer:
            stds.append(explainer.heatmap(sample_input, class_index).std())

    assert max(stds) > 0.01, f"every class produced a flat map: {stds}"


def test_hooks_are_removed_on_context_exit(model, sample_input):
    """Hooks left attached leak activations on every later forward pass.

    The service holds one long-lived model, so a leaked hook would accumulate
    across every request rather than being cleaned up per prediction.
    """
    layer = resolve_layer(model, "layer4")
    before = len(layer._forward_hooks)

    with GradCAM(model, "layer4") as explainer:
        assert len(layer._forward_hooks) == before + 1
        explainer.heatmap(sample_input, class_index=1)

    assert len(layer._forward_hooks) == before


def test_heatmap_runs_successfully_inside_an_outer_no_grad_context(model, sample_input):
    """Guards the failure mode where explain() is called inside no_grad.

    Checks the mechanism succeeds and returns a well-formed map, not that the
    map is non-uniform: whether a *specific* class produces spatial variation
    on an untrained, randomly-initialised network is a coin flip independent of
    this (see test_heatmap_is_not_uniform, which checks that property properly
    across classes) and asserting it here made this test flaky for a reason
    unrelated to what it exists to guard.
    """
    with torch.no_grad(), GradCAM(model, "layer4") as explainer:
        # enable_grad inside heatmap() re-enables the graph, so this must
        # succeed rather than raising or silently returning garbage.
        cam = explainer.heatmap(sample_input, class_index=2)

    assert cam.shape == (224, 224)
    assert cam.min() >= 0.0
    assert cam.max() <= 1.0
    assert not np.isnan(cam).any()


def test_colormap_maps_unit_range_to_rgb():
    cam = np.linspace(0.0, 1.0, 100).reshape(10, 10)
    colored = apply_colormap(cam)

    assert colored.shape == (10, 10, 3)
    assert colored.dtype == np.uint8
    # Cold end is blue-dominant, hot end red-dominant.
    assert colored[0, 0][2] > colored[0, 0][0]
    assert colored[-1, -1][0] > colored[-1, -1][2]


def test_overlay_preserves_size_and_leaves_cold_regions_close_to_the_original():
    base = Image.new("RGB", (32, 32), (120, 130, 140))
    cam = np.zeros((32, 32), dtype=np.float32)

    overlaid = overlay_heatmap(base, cam)
    assert overlaid.size == base.size

    # With zero activation everywhere the blend weight is zero, so the output
    # must be the input -- this is what keeps the character recognisable.
    assert np.array_equal(np.asarray(overlaid), np.asarray(base))


def test_overlay_changes_hot_regions():
    base = Image.new("RGB", (32, 32), (120, 130, 140))
    cam = np.ones((32, 32), dtype=np.float32)

    overlaid = np.asarray(overlay_heatmap(base, cam))
    assert not np.array_equal(overlaid, np.asarray(base))
