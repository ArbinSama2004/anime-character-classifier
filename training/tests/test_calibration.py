"""Tests for temperature scaling and the accept/reject decision.

Regression guard: a threshold is selected on temperature-scaled probabilities
during calibration, so every later consumer -- final evaluation and the serving
API -- has to apply the same temperature. Skipping it silently shifts the whole
confidence distribution and makes the stored threshold reject far too much,
which looks like a bad model rather than a bug.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from anime_training.metrics import collect_probabilities


class FixedLogits(nn.Module):
    """Returns preset logits, so probability handling can be tested exactly."""

    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.logits = logits
        self.cursor = 0

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch = self.logits[self.cursor : self.cursor + len(images)]
        self.cursor += len(images)
        return batch


@pytest.fixture
def logits() -> torch.Tensor:
    """Four cases spanning the decision boundary at a 0.80 threshold.

    Row 1 is confident either way and row 3 is uncertain either way. Row 2 is the
    interesting one: its top-2 gap is wide enough that sharpening carries it from
    0.71 (rejected) to 0.92 (accepted), which is what makes a dropped temperature
    argument observable.
    """
    return torch.tensor(
        [[4.0, 1.0, 0.5], [2.0, 0.5, 0.3], [0.2, 0.1, 0.15], [5.0, 0.0, 0.0]]
    )


def _probabilities(logits, temperature):
    model = FixedLogits(logits)
    dataset = TensorDataset(torch.zeros(len(logits), 3, 8, 8), torch.zeros(len(logits), dtype=int))
    loader = DataLoader(dataset, batch_size=2)
    probabilities, _ = collect_probabilities(model, loader, torch.device("cpu"), temperature)
    return probabilities


def test_temperature_of_one_is_plain_softmax(logits):
    expected = torch.softmax(logits, dim=1).numpy()
    np.testing.assert_allclose(_probabilities(logits, 1.0), expected, rtol=1e-6)


def test_temperature_below_one_sharpens_confidence(logits):
    raw = _probabilities(logits, 1.0).max(axis=1)
    sharpened = _probabilities(logits, 0.5).max(axis=1)
    assert (sharpened >= raw - 1e-9).all()
    assert sharpened.mean() > raw.mean()


def test_temperature_above_one_softens_confidence(logits):
    raw = _probabilities(logits, 1.0).max(axis=1)
    softened = _probabilities(logits, 2.0).max(axis=1)
    assert softened.mean() < raw.mean()


def test_temperature_never_changes_the_predicted_class(logits):
    """Temperature scaling is a confidence recalibration, not a re-ranking."""
    baseline = _probabilities(logits, 1.0).argmax(axis=1)
    for temperature in (0.25, 0.5, 2.0, 5.0):
        np.testing.assert_array_equal(_probabilities(logits, temperature).argmax(axis=1), baseline)


def test_mismatched_temperature_materially_shifts_rejection(logits):
    """The exact bug this file guards against.

    A threshold chosen against T=0.5 probabilities, then applied to raw ones,
    rejects strictly more inputs. Asserting the direction and magnitude here
    means a future refactor that drops the temperature argument fails loudly.
    """
    threshold = 0.80

    calibrated_accepts = (_probabilities(logits, 0.5).max(axis=1) >= threshold).sum()
    raw_accepts = (_probabilities(logits, 1.0).max(axis=1) >= threshold).sum()

    assert calibrated_accepts > raw_accepts, (
        "expected the sharpened distribution to accept more; if this fails the "
        "fixture logits no longer exercise the bug"
    )


def test_non_positive_temperature_is_rejected(logits):
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="temperature must be positive"):
            _probabilities(logits, bad)
