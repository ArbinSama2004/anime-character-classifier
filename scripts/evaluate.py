"""Stage 2: final evaluation on the untouched test splits.

Run this once, at the end. It uses the threshold already stored in the checkpoint
by calibrate_threshold.py and never re-selects it -- choosing a threshold on the
test set and then reporting test numbers would make the rejection metrics
meaningless.

Usage:
    uv run python scripts/evaluate.py --checkpoint models/resnet18-baseline.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from anime_training.config import DataConfig, ModelConfig
from anime_training.data import (
    KnownDataset,
    OODDataset,
    build_loader,
    load_class_map,
    split_path,
)
from anime_training.metrics import collect_probabilities, compute_metrics
from anime_training.models import build_model, select_device
from anime_training.transforms import build_inference_transform

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def measure_latency(model, input_size: int, runs: int = 30) -> dict[str, float]:
    """Single-image CPU latency -- the deployment metric that actually matters.

    Measured on CPU regardless of training device, because the container serves
    on CPU.
    """
    model = model.to("cpu").eval()
    sample = torch.randn(1, 3, input_size, input_size)

    with torch.no_grad():
        for _ in range(5):  # warm up allocator and any lazy kernels
            model(sample)
        timings = []
        for _ in range(runs):
            started = time.perf_counter()
            model(sample)
            timings.append((time.perf_counter() - started) * 1000)

    timings.sort()
    return {
        "median_ms": round(timings[len(timings) // 2], 2),
        "p95_ms": round(timings[int(len(timings) * 0.95)], 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = select_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    metadata = checkpoint["metadata"]
    class_map = load_class_map()

    threshold = metadata.get("rejection_threshold")
    if threshold is None:
        raise SystemExit(
            "checkpoint has no rejection_threshold -- run scripts/calibrate_threshold.py first"
        )
    temperature = metadata.get("temperature", 1.0)

    data_config = DataConfig(
        input_size=metadata["input_size"], batch_size=32, num_workers=0,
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
        KnownDataset(split_path("known_test"), transform, class_map),
        32, shuffle=False, num_workers=0,
    )
    ood_dataset = OODDataset(split_path("ood_test"), transform)
    ood_loader = build_loader(ood_dataset, 32, shuffle=False, num_workers=0)

    # Must use the same temperature the threshold was selected under, or the
    # stored threshold is being compared against a differently scaled quantity.
    known_probabilities, known_targets = collect_probabilities(
        model, known_loader, device, temperature
    )
    ood_probabilities, _ = collect_probabilities(model, ood_loader, device, temperature)

    known_predictions = known_probabilities.argmax(axis=1)
    known_confidence = known_probabilities.max(axis=1)
    ood_confidence = ood_probabilities.max(axis=1)

    # Closed-set metrics: how good is the classifier, ignoring rejection.
    classification = compute_metrics(known_targets, known_predictions, class_map.slugs)

    # Open-set metrics: how good is the accept/reject decision.
    known_accepted = known_confidence >= threshold
    ood_accepted = ood_confidence >= threshold
    false_rejection_rate = float(1 - known_accepted.mean())
    false_acceptance_rate = float(ood_accepted.mean())

    true_rejects = int((~ood_accepted).sum())
    ood_recall = true_rejects / max(len(ood_confidence), 1)
    ood_precision = true_rejects / max(true_rejects + int((~known_accepted).sum()), 1)
    auroc = roc_auc_score(
        np.r_[np.ones(len(known_confidence)), np.zeros(len(ood_confidence))],
        np.r_[known_confidence, ood_confidence],
    )
    end_to_end_accuracy = float(
        (known_accepted & (known_predictions == known_targets)).mean()
    )

    # A single aggregate false-acceptance rate is misleading here, because it is
    # a weighted average over three categories of very different difficulty.
    # Unrelated images are rejected almost perfectly; same-series characters share
    # art style and palette with the trained classes and are the real limitation.
    # Reporting the split is what makes that limitation documentable rather than
    # buried in one number.
    per_category = {}
    for category, group in ood_dataset.frame.assign(
        confidence=ood_confidence, accepted=ood_accepted
    ).groupby("category"):
        per_category[category] = {
            "n": len(group),
            "mean_confidence": round(float(group.confidence.mean()), 4),
            "false_acceptance_rate": round(float(group.accepted.mean()), 4),
        }

    latency = measure_latency(model, metadata["input_size"])
    size_mb = round(Path(args.checkpoint).stat().st_size / (1024 * 1024), 1)

    print(f"=== {metadata['config_name']} ({metadata['architecture']}) ===")
    print(f"threshold {threshold:.3f}  temperature {temperature:.3f}\n")
    print("Classification (known test, rejection ignored)")
    print(f"  n                : {len(known_targets)}")
    print(f"  {classification.summary()}\n")
    print("Rejection (known test vs OOD test)")
    print(f"  false rejection  : {false_rejection_rate:.3f}")
    print(f"  false acceptance : {false_acceptance_rate:.3f}")
    print(f"  OOD precision    : {ood_precision:.3f}")
    print(f"  OOD recall       : {ood_recall:.3f}")
    print(f"  AUROC            : {auroc:.3f}\n")
    print("False acceptance by OOD category")
    for category, stats in sorted(per_category.items(), key=lambda kv: kv[1]["false_acceptance_rate"]):
        print(f"  {category:<14} n={stats['n']:<3} "
              f"mean_conf={stats['mean_confidence']:.3f}  "
              f"false accept={stats['false_acceptance_rate']:.1%}")
    print()
    print("End-to-end (correct AND accepted)")
    print(f"  accuracy         : {end_to_end_accuracy:.3f}\n")
    print("Deployment")
    print(f"  checkpoint size  : {size_mb} MB")
    print(f"  CPU latency      : {latency['median_ms']} ms median, {latency['p95_ms']} ms p95")

    worst = sorted(classification.per_class.items(), key=lambda kv: kv[1]["f1"])[:5]
    print("\nWeakest classes by F1")
    for slug, scores in worst:
        print(f"  {slug:<20} f1={scores['f1']:.2f}  "
              f"p={scores['precision']:.2f} r={scores['recall']:.2f} n={scores['support']}")

    report = {
        "config_name": metadata["config_name"],
        "architecture": metadata["architecture"],
        "model_version": metadata["model_version"],
        "input_size": metadata["input_size"],
        "rejection_threshold": threshold,
        "temperature": temperature,
        "classification": {
            "n": len(known_targets),
            "top1_accuracy": round(classification.top1_accuracy, 4),
            "macro_precision": round(classification.macro_precision, 4),
            "macro_recall": round(classification.macro_recall, 4),
            "macro_f1": round(classification.macro_f1, 4),
            "per_class": classification.per_class,
            "confusion_matrix": classification.confusion,
            "class_order": list(class_map.slugs),
        },
        "rejection": {
            "known_test_n": len(known_confidence),
            "ood_test_n": len(ood_confidence),
            "false_rejection_rate": round(false_rejection_rate, 4),
            "false_acceptance_rate": round(false_acceptance_rate, 4),
            "ood_precision": round(ood_precision, 4),
            "ood_recall": round(ood_recall, 4),
            "auroc": round(float(auroc), 4),
            "by_category": per_category,
        },
        "end_to_end_accuracy": round(end_to_end_accuracy, 4),
        "deployment": {"checkpoint_mb": size_mb, **latency},
        "caveats": [
            (f"Test set holds {len(known_targets)} images across 15 classes "
            f"(~5 per class); per-class metrics move ~20 points on one error."),
            (f"Rejection metrics come from {len(ood_confidence)} OOD test images; "
            f"the false-acceptance rate carries roughly +/- "
            f"{1.96 * (0.25 / len(ood_confidence)) ** 0.5:.2f} at 95% confidence."),
        ],
    }

    reports_dir = PROJECT_ROOT / "docs" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    output = reports_dir / f"{Path(args.checkpoint).stem}_evaluation.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\nWrote {output}")
    for caveat in report["caveats"]:
        print(f"\nNote: {caveat}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
