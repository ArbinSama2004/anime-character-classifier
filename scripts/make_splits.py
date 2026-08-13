"""Stage 1: build grouped, stratified, reproducible dataset splits.

Known characters get a 70/15/15 train/validation/test split. OOD images get a
50/50 validation/test split used only for threshold selection and final rejection
evaluation -- they are never training data.

Both splits assign whole groups, never individual images. A group is a cluster of
near-identical images (known set) or a single unsupported subject (OOD set), so
no visual near-duplicate and no unsupported character can straddle two subsets.

Usage:
    uv run python scripts/make_splits.py
    uv run python scripts/make_splits.py --seed 1337 --train 0.7 --val 0.15
"""

from __future__ import annotations

import argparse
import json
import random

import pandas as pd

from dataset_common import METADATA_DIR, SPLITS_DIR, load_characters


def assign_groups(sizes: dict[str, int], targets: dict[str, float], rng: random.Random):
    """Greedily assign whole groups to splits to approximate the target fractions.

    Groups are shuffled, then placed largest-first into whichever split is
    currently furthest below its quota in absolute image count. Largest-first
    matters: placing big groups while there is still slack keeps the final
    proportions close to target, which a purely random order does not guarantee
    when a handful of groups hold several images each.
    """
    total = sum(sizes.values())
    quota = {name: fraction * total for name, fraction in targets.items()}
    assigned = {name: 0 for name in targets}
    result: dict[str, str] = {}

    ordered = list(sizes.items())
    rng.shuffle(ordered)
    ordered.sort(key=lambda item: item[1], reverse=True)

    for group_id, size in ordered:
        # Deficit is measured in images, so a split that is behind catches up.
        best = max(targets, key=lambda name: (quota[name] - assigned[name], name))
        result[group_id] = best
        assigned[best] += size

    return result


def split_known(frame: pd.DataFrame, targets: dict[str, float], seed: int) -> pd.DataFrame:
    """Split within each class so every class appears in every subset."""
    assignments: dict[str, str] = {}

    for class_slug, chunk in frame.groupby("class_slug", sort=True):
        sizes = chunk.groupby("group_id").size().to_dict()
        # Per-class seeding keeps a class's split stable even if another class
        # gains or loses images later.
        class_rng = random.Random(f"{seed}:{class_slug}")
        assignments.update(assign_groups(sizes, targets, class_rng))

    frame = frame.copy()
    frame["split"] = frame["group_id"].map(assignments)
    return frame


def split_ood(frame: pd.DataFrame, targets: dict[str, float], seed: int) -> pd.DataFrame:
    """Split within each OOD category so both subsets see every kind of unknown."""
    assignments: dict[str, str] = {}

    for category, chunk in frame.groupby("category", sort=True):
        sizes = chunk.groupby("group_id").size().to_dict()
        category_rng = random.Random(f"{seed}:{category}")
        assignments.update(assign_groups(sizes, targets, category_rng))

    frame = frame.copy()
    frame["split"] = frame["group_id"].map(assignments)
    return frame


def _check_no_leakage(frame: pd.DataFrame, label: str) -> None:
    straddling = frame.groupby("group_id")["split"].nunique()
    offenders = straddling[straddling > 1]
    if not offenders.empty:
        raise AssertionError(f"{label}: {len(offenders)} groups straddle splits")
    print(f"  leakage check    : PASS ({frame['group_id'].nunique()} groups, none straddling)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    args = parser.parse_args()

    test_fraction = round(1.0 - args.train - args.val, 6)
    if test_fraction <= 0:
        raise SystemExit("--train and --val must leave room for a test split")

    characters = load_characters()

    known_manifest = METADATA_DIR / "known_processed.csv"
    ood_manifest = METADATA_DIR / "ood_processed.csv"
    for path in (known_manifest, ood_manifest):
        if not path.exists():
            raise SystemExit(f"{path} not found -- run scripts/preprocess.py first")

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    known = pd.read_csv(known_manifest)
    known = split_known(
        known,
        {"train": args.train, "validation": args.val, "test": test_fraction},
        args.seed,
    )

    print("=== KNOWN ===")
    _check_no_leakage(known, "known")
    for name in ("train", "validation", "test"):
        subset = known[known["split"] == name]
        counts = subset.groupby("class_slug").size()
        subset.drop(columns=["split"]).to_csv(SPLITS_DIR / f"known_{name}.csv", index=False)
        print(f"  {name:<16}: {len(subset):>4} images "
              f"({len(subset) / len(known):.1%}), "
              f"per class min/median/max {counts.min()}/{int(counts.median())}/{counts.max()}")

    all_slugs = {c.slug for c in characters}
    missing = all_slugs - set(known["class_slug"])
    if missing:
        raise AssertionError(f"classes absent from the dataset: {sorted(missing)}")
    for name in ("train", "validation", "test"):
        present = set(known[known["split"] == name]["class_slug"])
        absent = all_slugs - present
        if absent:
            raise AssertionError(f"{name} split is missing classes: {sorted(absent)}")
    print("  stratification   : PASS (all 15 classes in every subset)")

    ood = pd.read_csv(ood_manifest)
    ood = split_ood(ood, {"validation": 0.5, "test": 0.5}, args.seed)

    print("\n=== OOD ===")
    _check_no_leakage(ood, "ood")
    for name in ("validation", "test"):
        subset = ood[ood["split"] == name]
        subset.drop(columns=["split"]).to_csv(SPLITS_DIR / f"ood_{name}.csv", index=False)
        by_category = ", ".join(
            f"{k}={v}" for k, v in subset.groupby("category").size().items()
        )
        print(f"  {name:<16}: {len(subset):>4} images ({by_category})")

    summary = {
        "seed": args.seed,
        "known_fractions": {
            "train": args.train, "validation": args.val, "test": test_fraction,
        },
        "ood_fractions": {"validation": 0.5, "test": 0.5},
        "known_counts": known["split"].value_counts().to_dict(),
        "ood_counts": ood["split"].value_counts().to_dict(),
        "num_classes": len(characters),
        "grouping": {
            "known": "perceptual-hash near-duplicate cluster",
            "ood": "unsupported subject directory",
        },
    }
    (SPLITS_DIR / "split_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\nWrote 5 split manifests and split_summary.json to {SPLITS_DIR}")
    print("\nNote: the test split holds roughly 5 images per class. Report per-class "
          "metrics as indicative; a single error moves per-class recall by ~20 points.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
