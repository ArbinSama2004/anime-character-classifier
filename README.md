# Anime Character Recognition and Interactive Character Explorer

An end-to-end computer vision application that recognises 15 anime characters from
Naruto, One Piece and Bleach using transfer learning, with confidence-based
rejection for out-of-distribution inputs.

See [docs/](docs/) for the full project overview.

## Status

| Stage | Scope | State |
| ----- | ----- | ----- |
| 1 | Project init and dataset preparation | in progress |
| 2 | Model development | not started |
| 3 | Backend (FastAPI) | not started |
| 4 | Frontend (Streamlit) and deployment | not started |

## Setup

```bash
uv sync
```

## Stage 1 pipeline

Run in order. Each step reads only what the previous one wrote, and nothing ever
modifies `data/raw/`.

```bash
uv run python scripts/validate_dataset.py
```

Audits every file under `data/raw/`, decides the real image format from its
header rather than its extension, flags unreadable and duplicate files, clusters
near-duplicates into groups, and writes `data/metadata/known_images.csv` and
`data/metadata/ood_images.csv`.

```bash
uv run python scripts/preprocess.py
```

Reads the manifests and writes upright, RGB, letterboxed 320x320 images into
`data/processed/`, named by character slug.

```bash
uv run python scripts/make_splits.py
```

Writes grouped, stratified, seeded split manifests into `data/splits/`.

## Key design decisions

**Class ordering is frozen in `assets/characters.json`.** Class indices come from
that file, never from directory listing order, because listing order varies
across machines and would silently invalidate a trained checkpoint.

**Non-square images are padded, not centre-cropped.** 261 of 647 raw images have
an aspect ratio above 1.6. Centre-cropping full-body character art routinely
removes the head, which is the most class-discriminative region.

**Splits are grouped by near-duplicate cluster.** Several character folders
contain screenshot bursts from a single scene. Allowing those frames to straddle
train and test would inflate reported accuracy.

**OOD images are never trained on.** They exist only to select and evaluate a
confidence threshold, and are grouped by subject so one unsupported character
cannot appear in both the threshold-selection and test sets.

## Limitations

The dataset holds roughly 30-40 images per character, so the test set is about 5
images per class. Per-class metrics move by around 20 points on a single
misclassification and should be read as indicative rather than precise. The OOD
threshold is selected on roughly 65 images and carries a correspondingly wide
confidence interval.
