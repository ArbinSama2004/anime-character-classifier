"""Training loop, early stopping and checkpointing."""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from .config import Config
from .data import ClassMap
from .metrics import ClassificationMetrics, collect_probabilities, compute_metrics


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class EpochRecord:
    epoch: int
    phase: str
    train_loss: float
    val_loss: float
    val_accuracy: float
    val_macro_f1: float
    learning_rate: float
    seconds: float


@dataclass
class TrainingHistory:
    records: list[EpochRecord] = field(default_factory=list)

    def append(self, record: EpochRecord) -> None:
        self.records.append(record)

    def to_dict(self) -> list[dict]:
        return [vars(r) for r in self.records]


class EarlyStopping:
    """Stop when the monitored metric has not improved for `patience` epochs.

    Keeps a deep copy of the best weights rather than trusting the final epoch,
    because with 78 validation images the metric is noisy enough that the last
    epoch is frequently not the best one.
    """

    def __init__(self, patience: int, mode: str = "max"):
        self.patience = patience
        self.mode = mode
        self.best_score: float | None = None
        self.best_state: dict | None = None
        self.best_epoch = -1
        self.epochs_without_improvement = 0

    def is_better(self, score: float) -> bool:
        if self.best_score is None:
            return True
        return score > self.best_score if self.mode == "max" else score < self.best_score

    def step(self, score: float, model: nn.Module, epoch: int) -> bool:
        """Record the epoch. Returns True when training should stop."""
        if self.is_better(score):
            self.best_score = score
            self.best_state = copy.deepcopy(model.state_dict())
            self.best_epoch = epoch
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        return self.epochs_without_improvement >= self.patience

    def restore(self, model: nn.Module) -> None:
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    description: str,
) -> float:
    model.train()
    running_loss = 0.0
    seen = 0

    for images, targets in tqdm(loader, desc=description, leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        seen += images.size(0)

    return running_loss / max(seen, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    class_map: ClassMap,
) -> tuple[float, ClassificationMetrics]:
    model.eval()
    running_loss = 0.0
    seen = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets_on_device = targets.to(device, non_blocking=True)
        loss = criterion(model(images), targets_on_device)
        running_loss += loss.item() * images.size(0)
        seen += images.size(0)

    probabilities, targets = collect_probabilities(model, loader, device)
    predictions = probabilities.argmax(axis=1)
    metrics = compute_metrics(targets, predictions, class_map.slugs)
    return running_loss / max(seen, 1), metrics


def run_phase(
    *,
    phase: str,
    epochs: int,
    model: nn.Module,
    train_loader,
    val_loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    class_map: ClassMap,
    config: Config,
    history: TrainingHistory,
    stopper: EarlyStopping,
    epoch_offset: int = 0,
) -> bool:
    """Run one training phase. Returns True if early stopping fired."""
    for epoch in range(1, epochs + 1):
        started = time.time()
        absolute_epoch = epoch_offset + epoch

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            f"{phase} {epoch}/{epochs}",
        )
        val_loss, metrics = evaluate(model, val_loader, criterion, device, class_map)

        if scheduler is not None:
            scheduler.step()

        score = getattr(metrics, config.train.monitor)
        learning_rate = optimizer.param_groups[0]["lr"]
        history.append(
            EpochRecord(
                epoch=absolute_epoch,
                phase=phase,
                train_loss=round(train_loss, 4),
                val_loss=round(val_loss, 4),
                val_accuracy=round(metrics.top1_accuracy, 4),
                val_macro_f1=round(metrics.macro_f1, 4),
                learning_rate=learning_rate,
                seconds=round(time.time() - started, 1),
            )
        )

        marker = " *" if stopper.is_better(score) else ""
        print(
            f"  [{phase}] epoch {absolute_epoch:>3}  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"{metrics.summary()}  lr={learning_rate:.2e}{marker}"
        )

        if stopper.step(score, model, absolute_epoch):
            print(
                f"  early stopping: no {config.train.monitor} improvement for "
                f"{stopper.patience} epochs (best {stopper.best_score:.4f} "
                f"at epoch {stopper.best_epoch})"
            )
            return True

    return False
