# Anime Character Recognition and Interactive Character Explorer

An end-to-end computer vision application that recognises 15 anime characters from
Naruto, One Piece and Bleach using transfer learning, with confidence-based
rejection for out-of-distribution inputs.

See [docs/](docs/) for the full project overview.

## Status

| Stage | Scope | State |
| ----- | ----- | ----- |
| 1 | Project init and dataset preparation | complete |
| 2 | Model development | ResNet-18 trained and evaluated ([results](docs/stage2-results.md)) |
| 3 | Backend (FastAPI) | complete ([details](docs/stage3-backend.md)) |
| 4 | Frontend (Streamlit) and deployment | complete ([details](docs/stage4-frontend-deployment.md)) |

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

## Stage 2 pipeline

Real training runs on a GPU via [training/notebooks/train_colab.ipynb](training/notebooks/train_colab.ipynb).
The same three commands run locally for smoke tests.

```bash
uv run python scripts/train.py --config training/configs/resnet18.yaml
```

Two phases: the new 15-class head trains against a frozen backbone, then the
upper backbone unfreezes at a lower learning rate. Early stopping and model
selection use the validation split only.

```bash
uv run python scripts/calibrate_threshold.py --checkpoint models/resnet18-baseline.pt --temperature-scale
```

Selects the confidence threshold from known validation and OOD validation, and
writes it into the checkpoint. Never touches the test splits.

```bash
uv run python scripts/evaluate.py --checkpoint models/resnet18-baseline.pt
```

Final evaluation on the untouched test splits. Run once.

Configs live in `training/configs/`: `resnet18.yaml` is the baseline,
`mobilenet_v2.yaml` the efficiency comparison, `resnet18_320.yaml` the
resolution experiment, and `smoke.yaml` a two-epoch pipeline check.

## Stage 3: backend

```bash
uv run --package anime-api uvicorn anime_api.main:app --reload
```

Serves the selected model at `/predictions`, character metadata at
`/characters`, and mounts `assets/` as static files. Full endpoint list, error
contract and design notes in [docs/stage3-backend.md](docs/stage3-backend.md).

## Stage 4: frontend and deployment

```bash
# two terminals, for local dev
uv run --package anime-api uvicorn anime_api.main:app --reload
uv run --package anime-ui streamlit run frontend/app.py

# or the whole stack
docker compose up --build
```

UI at `http://localhost:8501`, API docs at `http://localhost:8000/docs`. Both
require a trained, calibrated checkpoint at `models/resnet18-baseline.pt`
(Stage 2). Full design notes, including how the backend image went from
17.1 GB to 3.1 GB, in [docs/stage4-frontend-deployment.md](docs/stage4-frontend-deployment.md).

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

**Training and inference are held to the same scale.** `RandomResizedCrop` with
`scale=(0.55, 1.0)` keeps a mean 0.775 of the frame; the deterministic centre
crop at ratio 0.875 keeps 0.766. Validation uses the inference transform, not the
training one, so the number driving model selection is measured through the
pipeline that will run in the API. A test pins the agreement.

**Temperature is part of the threshold.** A threshold selected on
temperature-scaled probabilities is meaningless against raw ones, so the
temperature is stored in the checkpoint and every consumer must apply it.

**Serving reuses training's preprocessing, not a re-implementation.** The
backend's live-upload path calls the exact same `open_rgb`/`pad_to_square`
functions Stage 1's offline pipeline uses, via a shared `anime_training`
module. A test asserts the two paths produce a bit-identical tensor for the
same source image.

**Assets are proxied through the frontend, never linked to the browser.**
`ApiClient.fetch_asset` fetches image/audio bytes server-side and hands them to
Streamlit directly. Under Compose the backend's hostname (`backend:8000`)
means nothing to the user's browser, so this is what lets local dev and
Compose behave identically without CORS.

**Docker images serve on CPU, deliberately.** The default PyPI torch wheel for
Linux bundles the full CUDA runtime; pinning `torch`/`torchvision` to PyTorch's
CPU-only index cut the backend image from 17.1 GB to 3.1 GB. Nothing in this
project trains inside a container — Colab or local Apple Silicon (MPS) do that
— so CUDA in the serving image was pure weight.

## Limitations

The dataset holds roughly 30-40 images per character, so the test set is about 5
images per class. Per-class metrics move by around 20 points on a single
misclassification and should be read as indicative rather than precise. The OOD
threshold is selected on roughly 65 images and carries a correspondingly wide
confidence interval.
