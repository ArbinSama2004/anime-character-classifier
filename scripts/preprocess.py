"""Stage 1: turn validated raw images into a clean, uniform processed set.

Reads the manifests written by validate_dataset.py and produces upright, RGB,
letterboxed squares under data/processed/, named deterministically by class slug.
Files marked unusable in the manifest are skipped. data/raw/ is never modified.

Usage:
    uv run python scripts/preprocess.py
    uv run python scripts/preprocess.py --size 320 --format png --force
"""

from __future__ import annotations

import argparse
import shutil
import sys

import pandas as pd
from tqdm import tqdm

from dataset_common import (
    METADATA_DIR,
    PROCESSED_DIR,
    PROCESSED_SIZE,
    PROJECT_ROOT,
    load_characters,
    open_rgb,
    pad_to_square,
)


def _target_path(row: pd.Series, kind: str, index: int, extension: str):
    """Build the destination path and the stable processed filename.

    The index is the row's position within its class after a deterministic sort,
    so re-running preprocessing produces byte-identical names.
    """
    if kind == "known":
        stem = f"{row['class_slug']}_{index:04d}"
        directory = PROCESSED_DIR / "known" / row["class_slug"]
    else:
        stem = f"{row['subject'] or row['source'] or row['category']}_{index:04d}".lower()
        directory = PROCESSED_DIR / "ood" / row["category"]
        if row["source"]:
            directory = directory / row["source"]

    return directory / f"{stem}.{extension}"


def process_manifest(
    manifest_path,
    kind: str,
    size: int,
    extension: str,
    quality: int,
    group_key: str,
) -> pd.DataFrame:
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{manifest_path} not found -- run scripts/validate_dataset.py first"
        )

    frame = pd.read_csv(manifest_path)
    usable = frame[frame["status"] == "ok"].copy()
    usable = usable.sort_values(["raw_path"]).reset_index(drop=True)
    usable["_rank"] = usable.groupby(group_key).cumcount()

    rows = []
    failures = []

    for _, row in tqdm(list(usable.iterrows()), desc=f"{kind:<6}", unit="img"):
        source = PROJECT_ROOT / row["raw_path"]
        destination = _target_path(row, kind, int(row["_rank"]), extension)
        destination.parent.mkdir(parents=True, exist_ok=True)

        try:
            image = pad_to_square(open_rgb(source), size)
            if extension == "jpg":
                image.save(destination, "JPEG", quality=quality, subsampling=0, optimize=True)
            else:
                image.save(destination, "PNG", optimize=True)
        except Exception as exc:  # noqa: BLE001 - record and continue
            failures.append((row["raw_path"], f"{type(exc).__name__}: {exc}"))
            continue

        record = {
            "processed_path": destination.relative_to(PROJECT_ROOT).as_posix(),
            "raw_path": row["raw_path"],
            "group_id": row["group_id"],
            "width": size,
            "height": size,
        }
        if kind == "known":
            record.update(
                class_slug=row["class_slug"],
                class_index=int(row["class_index"]),
                series_slug=row["series_slug"],
            )
        else:
            record.update(
                category=row["category"], source=row["source"], subject=row["subject"]
            )
        rows.append(record)

    if failures:
        print(f"\n{len(failures)} {kind} images failed during processing:", file=sys.stderr)
        for path, reason in failures:
            print(f"  {path}\n      {reason}", file=sys.stderr)

    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=PROCESSED_SIZE,
                        help=f"Output square edge in pixels (default: {PROCESSED_SIZE})")
    parser.add_argument("--format", choices=("jpg", "png"), default="jpg",
                        help="Output container. JPEG quality is explicit; see --quality.")
    parser.add_argument("--quality", type=int, default=95,
                        help="JPEG quality, high by default so preprocessing is near-lossless")
    parser.add_argument("--force", action="store_true",
                        help="Delete data/processed/ before writing")
    args = parser.parse_args()

    load_characters()  # validates characters.json before any work happens

    if args.force and PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    known = process_manifest(
        METADATA_DIR / "known_images.csv", "known",
        args.size, args.format, args.quality, group_key="class_slug",
    )
    known.to_csv(METADATA_DIR / "known_processed.csv", index=False)

    ood = process_manifest(
        METADATA_DIR / "ood_images.csv", "ood",
        args.size, args.format, args.quality, group_key="category",
    )
    ood.to_csv(METADATA_DIR / "ood_processed.csv", index=False)

    print(f"\nknown : {len(known)} images -> {PROCESSED_DIR / 'known'}")
    if not known.empty:
        counts = known.groupby("class_slug").size()
        print(f"        per class min/median/max: "
              f"{counts.min()}/{int(counts.median())}/{counts.max()}")
    print(f"ood   : {len(ood)} images -> {PROCESSED_DIR / 'ood'}")
    if not ood.empty:
        for category, count in ood.groupby("category").size().items():
            print(f"        {category:<14}: {count}")
    print(f"\nAll images are {args.size}x{args.size}, RGB, letterboxed with pad colour "
          f"(114, 114, 114).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
