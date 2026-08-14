"""Classification metrics and probability collection."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import nn


@dataclass
class ClassificationMetrics:
    top1_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    per_class: dict[str, dict[str, float]] = field(default_factory=dict)
    confusion: list[list[int]] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"acc={self.top1_accuracy:.3f} "
            f"macro_p={self.macro_precision:.3f} "
            f"macro_r={self.macro_recall:.3f} "
            f"macro_f1={self.macro_f1:.3f}"
        )


def compute_metrics(
    targets: np.ndarray, predictions: np.ndarray, class_slugs: tuple[str, ...]
) -> ClassificationMetrics:
    labels = list(range(len(class_slugs)))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        targets, predictions, labels=labels, average="macro", zero_division=0
    )
    per_p, per_r, per_f1, support = precision_recall_fscore_support(
        targets, predictions, labels=labels, average=None, zero_division=0
    )

    return ClassificationMetrics(
        top1_accuracy=float((targets == predictions).mean()) if len(targets) else 0.0,
        macro_precision=float(macro_p),
        macro_recall=float(macro_r),
        macro_f1=float(macro_f1),
        per_class={
            slug: {
                "precision": round(float(per_p[i]), 4),
                "recall": round(float(per_r[i]), 4),
                "f1": round(float(per_f1[i]), 4),
                "support": int(support[i]),
            }
            for i, slug in enumerate(class_slugs)
        },
        confusion=confusion_matrix(targets, predictions, labels=labels).tolist(),
    )


@torch.no_grad()
def collect_probabilities(
    model: nn.Module, loader, device: torch.device, temperature: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Run the model over a loader and return (softmax probabilities, targets).

    Probabilities rather than logits, because both the classification metrics and
    the confidence-threshold calibration downstream operate on them.

    `temperature` must be the value stored in the checkpoint metadata whenever
    one was fitted. A threshold selected on temperature-scaled probabilities is
    meaningless against raw ones, so every consumer of a stored threshold has to
    apply the same scaling -- which is why this lives here rather than being
    re-implemented per script.
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    model.eval()
    all_probabilities: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images).float() / temperature
        probabilities = torch.softmax(logits, dim=1)
        all_probabilities.append(probabilities.cpu().numpy())
        all_targets.append(np.asarray(targets))

    if not all_probabilities:
        return np.empty((0, 0)), np.empty((0,), dtype=int)

    return np.concatenate(all_probabilities), np.concatenate(all_targets)
