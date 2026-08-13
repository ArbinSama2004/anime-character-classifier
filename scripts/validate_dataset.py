"""Stage 1: validate data/raw and emit the dataset manifests.

Reads every file under data/raw, decides what is usable, and writes
data/metadata/known_images.csv and data/metadata/ood_images.csv. Nothing under
data/raw is modified -- raw stays immutable so the whole pipeline can be replayed
from the original download.

Usage:
    uv run python scripts/validate_dataset.py
    uv run python scripts/validate_dataset.py --phash-threshold 8 --report-groups 10
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import imagehash
import pandas as pd
from tqdm import tqdm

from dataset_common import (
    AVIF_SUPPORT,
    METADATA_DIR,
    OOD_CATEGORIES,
    PROJECT_ROOT,
    RAW_DIR,
    Character,
    iter_image_files,
    load_characters,
    md5_of,
    open_rgb,
    sniff_format,
    union_find_groups,
)

# Images smaller than the model input on either side would be upscaled into
# blur; they are kept in the manifest but marked unusable.
MIN_SIDE = 128


def _probe(path: Path) -> dict:
    """Collect everything decidable about a single file without mutating it."""
    # Paths are stored relative to the project root so manifests stay valid when
    # the repo is cloned elsewhere or mounted into a container.
    record = {
        "raw_path": path.relative_to(PROJECT_ROOT).as_posix(),
        "filename": path.name,
        "ext": path.suffix.lower().lstrip(".") or "(none)",
        "bytes": path.stat().st_size,
        "real_format": sniff_format(path),
        "width": None,
        "height": None,
        "aspect_ratio": None,
        "md5": md5_of(path),
        "phash": None,
        "status": "ok",
        "reason": "",
    }

    normalized_ext = {"jpg": "jpeg", "jpe": "jpeg"}.get(record["ext"], record["ext"])
    record["ext_mismatch"] = normalized_ext != record["real_format"]

    try:
        image = open_rgb(path)
    except Exception as exc:  # noqa: BLE001 - any decode failure disqualifies the file
        record["status"] = "unreadable"
        record["reason"] = f"{type(exc).__name__}: {exc}"
        return record

    width, height = image.size
    record["width"] = width
    record["height"] = height
    record["aspect_ratio"] = round(max(width, height) / min(width, height), 3)
    record["phash"] = str(imagehash.phash(image))

    if min(width, height) < MIN_SIDE:
        record["status"] = "too_small"
        record["reason"] = f"shortest side {min(width, height)}px < {MIN_SIDE}px"

    return record


def _flag_exact_duplicates(records: list[dict]) -> None:
    """Mark all but the first file of each identical-bytes group as a duplicate."""
    by_hash: dict[str, list[dict]] = collections.defaultdict(list)
    for record in records:
        by_hash[record["md5"]].append(record)

    for group in by_hash.values():
        if len(group) < 2:
            continue
        keeper = min(group, key=lambda r: r["raw_path"])
        for record in group:
            if record is keeper or record["status"] != "ok":
                continue
            record["status"] = "exact_duplicate"
            record["reason"] = f"identical bytes to {keeper['raw_path']}"


def _assign_phash_groups(frame: pd.DataFrame, key: str, threshold: int) -> pd.Series:
    """Cluster visually near-identical images so they cannot straddle a split.

    Clustering runs inside each `key` bucket (a character, or an OOD subject) and
    links any pair whose perceptual hashes are within `threshold` bits. Screenshot
    bursts from a single scene collapse into one group, which is exactly the
    leakage the grouped split needs to defend against.
    """
    groups = pd.Series(index=frame.index, dtype="object")

    for bucket, chunk in frame.groupby(key, sort=False):
        indices = list(chunk.index)
        hashes = [imagehash.hex_to_hash(h) for h in chunk["phash"]]

        edges: list[tuple[int, int]] = []
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                if hashes[i] - hashes[j] <= threshold:
                    edges.append((i, j))

        labels = union_find_groups([f"{bucket}#{i:04d}" for i in range(len(indices))], edges)
        for index, label in zip(indices, labels, strict=True):
            groups[index] = label

    return groups


def build_known_manifest(characters: list[Character], threshold: int) -> pd.DataFrame:
    records: list[dict] = []

    for character in characters:
        directory = PROJECT_ROOT / character.raw_dir
        if not directory.is_dir():
            raise FileNotFoundError(f"missing raw directory for {character.slug}: {directory}")

        files = list(iter_image_files(directory))
        for path in tqdm(files, desc=f"{character.slug:<20}", leave=False):
            record = _probe(path)
            record.update(
                class_slug=character.slug,
                class_index=character.class_index,
                series_slug=character.series_slug,
            )
            records.append(record)

    _flag_exact_duplicates(records)
    frame = pd.DataFrame(records)

    frame["group_id"] = ""
    usable = frame["status"] == "ok"
    if usable.any():
        frame.loc[usable, "group_id"] = _assign_phash_groups(
            frame.loc[usable], key="class_slug", threshold=threshold
        )

    columns = [
        "raw_path", "filename", "class_slug", "class_index", "series_slug",
        "group_id", "status", "reason", "real_format", "ext", "ext_mismatch",
        "width", "height", "aspect_ratio", "bytes", "md5", "phash",
    ]
    return frame[columns].sort_values(["class_index", "raw_path"]).reset_index(drop=True)


def build_ood_manifest(threshold: int) -> pd.DataFrame:
    records: list[dict] = []
    ood_root = RAW_DIR / "ood"

    for category in OOD_CATEGORIES:
        category_dir = ood_root / category
        if not category_dir.is_dir():
            print(f"  note: no {category} directory, skipping", file=sys.stderr)
            continue

        for path in tqdm(list(iter_image_files(category_dir)), desc=f"{category:<20}", leave=False):
            relative = path.relative_to(category_dir).parts
            record = _probe(path)
            record.update(
                category=category,
                source=relative[0] if len(relative) > 1 else "",
                subject=relative[-2] if len(relative) > 1 else "",
            )
            records.append(record)

    _flag_exact_duplicates(records)
    frame = pd.DataFrame(records)

    # OOD grouping is subject-first: the spec requires that a single unsupported
    # character never appears in both the threshold-selection and test sets.
    # Perceptual clustering then subdivides within a subject.
    frame["subject_key"] = frame["category"] + "/" + frame["source"] + "/" + frame["subject"]
    frame["group_id"] = frame["subject_key"]

    columns = [
        "raw_path", "filename", "category", "source", "subject", "group_id",
        "status", "reason", "real_format", "ext", "ext_mismatch",
        "width", "height", "aspect_ratio", "bytes", "md5", "phash",
    ]
    return frame[columns].sort_values(["category", "raw_path"]).reset_index(drop=True)


def _summarize(name: str, frame: pd.DataFrame, group_key: str, report_groups: int) -> None:
    total = len(frame)
    usable = int((frame["status"] == "ok").sum())
    print(f"\n=== {name} ===")
    print(f"  files found      : {total}")
    print(f"  usable           : {usable}")

    for status, count in frame["status"].value_counts().items():
        if status != "ok":
            print(f"    {status:<16}: {count}")

    print(f"  extension errors : {int(frame['ext_mismatch'].sum())} (real format wins)")
    formats = ", ".join(f"{k}={v}" for k, v in frame["real_format"].value_counts().items())
    print(f"  real formats     : {formats}")

    ok = frame[frame["status"] == "ok"]
    if not ok.empty:
        print(f"  non-square >1.6  : {int((ok['aspect_ratio'] > 1.6).sum())}")
        counts = ok.groupby(group_key).size()
        print(f"  per-{group_key} min/median/max: "
              f"{counts.min()}/{int(counts.median())}/{counts.max()}")

        sizes = ok.groupby("group_id").size().sort_values(ascending=False)
        collapsed = int((sizes > 1).sum())
        print(f"  near-dup groups  : {len(sizes)} groups covering {len(ok)} images "
              f"({collapsed} groups hold >1 image)")
        if report_groups and collapsed:
            print(f"  largest {report_groups} groups (inspect these for over-merging):")
            for group_id, size in sizes.head(report_groups).items():
                if size > 1:
                    print(f"    {size:>3}  {group_id}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phash-threshold", type=int, default=8,
        help="Hamming distance on 64-bit pHash below which two images are one group (default: 8)",
    )
    parser.add_argument(
        "--report-groups", type=int, default=8,
        help="How many of the largest near-duplicate groups to print (default: 8)",
    )
    args = parser.parse_args()

    if not AVIF_SUPPORT:
        print("warning: pillow-avif-plugin not installed; 8 AVIF files will be "
              "reported unreadable. Run `uv sync`.", file=sys.stderr)

    characters = load_characters()
    print(f"Loaded {len(characters)} classes from assets/characters.json")

    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    known = build_known_manifest(characters, args.phash_threshold)
    known.to_csv(METADATA_DIR / "known_images.csv", index=False)
    _summarize("KNOWN", known, "class_slug", args.report_groups)

    ood = build_ood_manifest(args.phash_threshold)
    ood.to_csv(METADATA_DIR / "ood_images.csv", index=False)
    _summarize("OOD", ood, "category", args.report_groups)

    print(f"\nWrote {METADATA_DIR / 'known_images.csv'}")
    print(f"Wrote {METADATA_DIR / 'ood_images.csv'}")

    unusable = known[known["status"] != "ok"]
    if not unusable.empty:
        print(f"\n{len(unusable)} known images excluded:")
        for _, row in unusable.iterrows():
            print(f"  [{row['status']}] {row['raw_path']}\n      {row['reason']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
