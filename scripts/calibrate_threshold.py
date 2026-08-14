"""Stage 2: choose the confidence threshold that rejects unsupported images.

The model stays a 15-class classifier. Rejection is a decision layer on top of
it: accept the top prediction only when its softmax probability clears a
threshold. This script selects that threshold using the *validation* splits only
-- known validation for false rejections, OOD validation for false acceptances.
The test splits stay untouched for scripts/evaluate.py.

Usage:
    uv run python scripts/calibrate_threshold.py --checkpoint models/resnet18-baseline.pt
    uv run python scripts/calibrate_threshold.py --checkpoint models/x.pt --max-far 0.20
    uv run python scripts/calibrate_threshold.py --checkpoint models/x.pt --temperature-scale
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from anime_training.config import DataConfig, ModelConfig
from anime_training.data import (
    KnownDataset,
    OODDataset,
    build_loader,
    load_class_map,
    split_path,
)
from anime_training.metrics import collect_probabilities
from anime_training.models import build_model, select_device
from anime_training.transforms import build_inference_transform

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Fit a single temperature that minimises NLL on held-out known data.

    Softmax probabilities from a network fine-tuned on 361 images are usually
    overconfident, which pushes every threshold decision toward acceptance.
    Temperature scaling rescales the logits without changing which class wins, so
    accuracy is unchanged and only the confidence values move.
    """
    log_temperature = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=100)
    criterion = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = criterion(logits / log_temperature.exp(), targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.exp().item())


@torch.no_grad()
def collect_logits(model: nn.Module, loader, device: torch.device) -> torch.Tensor:
    model.eval()
    chunks = []
    for images, _ in loader:
        chunks.append(model(images.to(device)).float().cpu())
    return torch.cat(chunks) if chunks else torch.empty(0)


def sweep_thresholds(
    known_confidence: np.ndarray,
    known_correct: np.ndarray,
    ood_confidence: np.ndarray,
    steps: int = 199,
) -> pd.DataFrame:
    """Evaluate every candidate threshold on both error types.

    false_rejection_rate -- supported images pushed to "uncertain"
    false_acceptance_rate -- unsupported images accepted as a character
    """
    rows = []
    for threshold in np.linspace(0.005, 0.995, steps):
        known_accepted = known_confidence >= threshold
        ood_accepted = ood_confidence >= threshold

        frr = float(1.0 - known_accepted.mean())
        far = float(ood_accepted.mean())
        # Accuracy among the predictions actually shown to a user -- the number
        # that describes what the deployed system feels like.
        accepted_accuracy = (
            float(known_correct[known_accepted].mean()) if known_accepted.any() else 0.0
        )
        rows.append(
            {
                "threshold": round(float(threshold), 4),
                "false_rejection_rate": round(frr, 4),
                "false_acceptance_rate": round(far, 4),
                "accepted_accuracy": round(accepted_accuracy, 4),
                "youden_j": round((1 - frr) + (1 - far) - 1, 4),
                "known_accepted": int(known_accepted.sum()),
                "ood_accepted": int(ood_accepted.sum()),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--max-far", type=float, default=None,
        help="If set, pick the threshold with the lowest false-rejection rate whose "
             "false-acceptance rate stays at or below this value",
    )
    parser.add_argument(
        "--temperature-scale", action="store_true",
        help="Fit a temperature on known validation logits before selecting the threshold",
    )
    args = parser.parse_args()

    device = select_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    metadata = checkpoint["metadata"]
    class_map = load_class_map()

    if list(class_map.slugs) != metadata["index_to_slug"]:
        raise SystemExit(
            "characters.json no longer matches the checkpoint's class ordering -- "
            "the model would report the wrong character. Retrain."
        )

    data_config = DataConfig(
        input_size=metadata["input_size"],
        batch_size=32,
        num_workers=0,
        center_crop_ratio=metadata["center_crop_ratio"],
    )
    transform = build_inference_transform(data_config)

    model = build_model(
        ModelConfig(architecture=metadata["architecture"], pretrained=False),
        metadata["num_classes"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()

    known_loader = build_loader(
        KnownDataset(split_path("known_validation"), transform, class_map),
        32, shuffle=False, num_workers=0,
    )
    ood_loader = build_loader(
        OODDataset(split_path("ood_validation"), transform),
        32, shuffle=False, num_workers=0,
    )

    temperature = 1.0
    if args.temperature_scale:
        known_logits = collect_logits(model, known_loader, device)
        known_targets = torch.tensor(
            KnownDataset(split_path("known_validation"), transform, class_map).labels
        )
        temperature = fit_temperature(known_logits, known_targets)
        print(f"fitted temperature: {temperature:.3f} "
              f"({'over' if temperature > 1 else 'under'}confident before scaling)")

    # The temperature applied here is stored in the checkpoint, and evaluate.py
    # and the API must apply the same one -- the selected threshold is only
    # meaningful against identically scaled probabilities.
    known_probabilities, known_targets = collect_probabilities(
        model, known_loader, device, temperature
    )
    ood_probabilities, _ = collect_probabilities(model, ood_loader, device, temperature)

    known_confidence = known_probabilities.max(axis=1)
    known_correct = known_probabilities.argmax(axis=1) == known_targets
    ood_confidence = ood_probabilities.max(axis=1)

    # Separability, independent of any particular threshold. A value near 0.5
    # means max-softmax carries no signal about whether an input is supported and
    # no threshold choice will save the rejection mechanism.
    auroc = roc_auc_score(
        np.r_[np.ones(len(known_confidence)), np.zeros(len(ood_confidence))],
        np.r_[known_confidence, ood_confidence],
    )

    print(f"\nknown validation : n={len(known_confidence)}  "
          f"mean confidence={known_confidence.mean():.3f}  accuracy={known_correct.mean():.3f}")
    print(f"ood validation   : n={len(ood_confidence)}  "
          f"mean confidence={ood_confidence.mean():.3f}")
    print(f"separability     : AUROC={auroc:.3f}")

    curve = sweep_thresholds(known_confidence, known_correct, ood_confidence)

    if args.max_far is not None:
        feasible = curve[curve.false_acceptance_rate <= args.max_far]
        if feasible.empty:
            raise SystemExit(
                f"no threshold achieves a false-acceptance rate <= {args.max_far}; "
                f"the lowest reachable is {curve.false_acceptance_rate.min():.3f}"
            )
        best = feasible.loc[feasible.false_rejection_rate.idxmin()]
        criterion = f"lowest false-rejection rate with FAR <= {args.max_far}"
    else:
        best = curve.loc[curve.youden_j.idxmax()]
        criterion = "maximum Youden J (balances both error types equally)"

    print(f"\nselection criterion: {criterion}")
    print(f"  threshold             : {best.threshold:.3f}")
    print(f"  false rejection rate  : {best.false_rejection_rate:.3f}  "
          f"({int(len(known_confidence) * best.false_rejection_rate)} of "
          f"{len(known_confidence)} supported images called uncertain)")
    print(f"  false acceptance rate : {best.false_acceptance_rate:.3f}  "
          f"({int(best.ood_accepted)} of {len(ood_confidence)} unknown images accepted)")
    print(f"  accuracy when accepted: {best.accepted_accuracy:.3f}")

    reports_dir = PROJECT_ROOT / "docs" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.checkpoint).stem
    curve.to_csv(reports_dir / f"{stem}_threshold_curve.csv", index=False)

    metadata["rejection_threshold"] = round(float(best.threshold), 4)
    metadata["temperature"] = round(temperature, 4)
    metadata["threshold_selection"] = {
        "criterion": criterion,
        "auroc": round(float(auroc), 4),
        "known_validation_n": len(known_confidence),
        "ood_validation_n": len(ood_confidence),
        "false_rejection_rate": float(best.false_rejection_rate),
        "false_acceptance_rate": float(best.false_acceptance_rate),
        "accepted_accuracy": float(best.accepted_accuracy),
    }
    checkpoint["metadata"] = metadata
    torch.save(checkpoint, args.checkpoint)
    Path(args.checkpoint).with_suffix("").with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\nWrote threshold into {args.checkpoint}")
    print(f"Wrote {reports_dir / f'{stem}_threshold_curve.csv'}")
    print(f"\nCaveat: this threshold was selected on {len(ood_confidence)} OOD images. "
          f"Treat it as indicative;\nthe confidence interval on the false-acceptance "
          f"rate is roughly +/- {1.96 * (0.25 / len(ood_confidence)) ** 0.5:.2f}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
