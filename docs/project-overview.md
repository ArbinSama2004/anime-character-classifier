# Anime Character Recognition and Interactive Character Explorer

## Project Overview

This project is an end-to-end computer vision application that recognizes anime
characters from an uploaded image using a Convolutional Neural Network (CNN)
with transfer learning. Alongside image recognition, the application provides an
interactive character explorer where users can search for supported characters
and view predefined images and voice clips.

The project is intentionally limited to **15 predefined anime characters** from
three popular series:

- **Naruto** — 5 characters
- **One Piece** — 5 characters
- **Bleach** — 5 characters

Rather than attempting to recognize every anime character, the model classifies
images among these 15 supported classes. Because a closed-set classifier will
always assign an input to one of its known classes, the application will also
use a confidence-based rejection mechanism calibrated with a separate
unknown/out-of-distribution (OOD) image set.

When the model is not sufficiently confident that an uploaded image belongs to
one of the supported classes, the application will return an uncertain result
instead of presenting the prediction as a confirmed character.

## Objectives

- Learn the complete computer vision pipeline.
- Understand image validation, preprocessing, augmentation, and dataset
  splitting.
- Apply transfer learning using a pretrained CNN.
- Compare model performance and inference efficiency.
- Evaluate confidence-based rejection using supported and OOD images.
- Build an end-to-end ML application using modern Python tooling.
- Deploy a production-like application using Docker.
- Practice clean software architecture following industry conventions.

## Project Scope

The recognition feature is designed for uploaded images that contain one
prominent character. It is not intended to detect or classify multiple
characters within the same image.

The system supports only the 15 predefined characters. Predictions for
unsupported or ambiguous images may be rejected, but the OOD mechanism cannot
guarantee that every unsupported input will be detected.

## Features

### 1. Character Recognition

Users upload an anime image. The system:

1. Validates and preprocesses the image.
2. Performs inference using a fine-tuned pretrained CNN.
3. Calculates class probabilities for the 15 supported characters.
4. Accepts or rejects the prediction using a calibrated confidence threshold.
5. For an accepted prediction, displays:
   - Character name
   - Series name
   - Prediction confidence
   - A predefined character image
   - A predefined voice clip
   - Grad-CAM visualization

If the confidence is below the calibrated threshold, the application responds:

> I’m not confident that this image contains one of the 15 supported characters.

### 2. Character Explorer

Users search for a supported character by name.

If the character is found, the application:

- Displays one of the stored character images.
- Plays the corresponding prerecorded voice clip.

Otherwise, the application responds:

> Sorry, I only know the 15 supported characters included in this project.

This feature is a deterministic asset lookup and does **not** use machine
learning.

## Dataset

### Supported-Character Dataset

- 15 supported characters
- Approximately 30–40 manually collected images per character
- Approximately 450–600 supported-character images in total
- Raw image formats may include JPG, JPEG, and PNG
- Classes will be kept as balanced as practical

Because the dataset is relatively small, the project is intended as an
educational proof of concept rather than a production-grade recognition system.

### Unknown/OOD Dataset

A separate dataset of approximately **100–200 images** will be collected to
calibrate and evaluate the rejection mechanism. It may include:

- Unsupported characters from Naruto, One Piece, and Bleach
- Characters from other anime series
- Real people and cosplay
- Western cartoon or game characters
- Animals, scenery, objects, and other non-anime images

These images will **not** be trained as a universal 16th “unknown” class.
Instead, they will be used to select a confidence threshold and evaluate whether
the system rejects unsupported inputs.

Where the number of OOD images allows it, the collection will be divided into:

- **OOD validation set:** used to select the rejection threshold
- **OOD test set:** used only for final rejection evaluation

Images of the same unsupported character or from the same source should not be
distributed across both sets when this can be avoided.

## Image Processing

Image handling is divided into three separate pipelines.

### 1. Offline Preprocessing

The offline preprocessing pipeline:

- Validates that each file can be decoded as an image.
- Rejects corrupted or unsupported files.
- Corrects EXIF orientation.
- Converts images to RGB.
- Detects exact or near-duplicate images where practical.
- Resizes while preserving aspect ratio.
- Uses center-cropping or padding to obtain a square image without blindly
  stretching it.
- Renames files consistently.
- Stores processed images and metadata.

Converting every image to JPEG is optional. PNG files may be retained when
appropriate for line art or transparency. If JPEG conversion is used, the
quality setting will be explicitly configured.

### 2. Training Transforms

Training-time transforms may include:

- Random resized crop
- Horizontal flip when appropriate
- Mild rotation or affine transformation
- Mild color jitter
- Slight blur
- Conversion to tensor
- Normalization using the pretrained model’s expected statistics

Augmentation will remain moderate so that character-defining features are not
destroyed.

### 3. Validation and Inference Transforms

Validation and inference use the same deterministic pipeline:

- Decode and validate the image.
- Correct EXIF orientation.
- Convert to RGB.
- Resize while preserving aspect ratio.
- Center-crop or pad to a square.
- Resize to 224×224.
- Convert to tensor.
- Normalize using the selected pretrained model’s expected statistics.

## Dataset Splitting

The supported-character dataset will use an approximate **70/15/15 split**:

- 70% training
- 15% validation
- 15% testing

The split will be:

- **Stratified by character** so each class is represented in every subset.
- **Grouped by original source or scene** to reduce leakage from near-duplicate
  images.
- Reproducible using a fixed random seed and saved split manifests.

The validation set will be used for model selection and training decisions. The
test set will remain untouched until the final evaluation.

Because 30–40 images per class produces only a small number of test images per
character, final metrics may vary significantly. This limitation will be
documented. Repeated stratified splitting or cross-validation may be used during
development if time permits, followed by evaluation on the fixed final test set.

## Model Training

Training will be performed in Google Colab using GPU acceleration.

Instead of training a CNN from scratch, the project will use **transfer
learning**. Initially, **ResNet-18** and **MobileNetV2** will be evaluated. The
final model will be selected by balancing validation performance with efficient
CPU inference.

The training process includes:

1. Replace the pretrained model’s classification head with a 15-class output
   layer.
2. Train the new classification head while the backbone is frozen.
3. Unfreeze selected backbone layers.
4. Fine-tune using a lower learning rate.
5. Monitor validation performance and apply early stopping.
6. Save the best model checkpoint.
7. Evaluate the selected model on the untouched test set.

Saved model artifacts will include:

- Model weights
- Model architecture name
- Class-to-index mapping
- Input dimensions
- Normalization values
- Selected confidence threshold
- Model version
- Training configuration
- Validation metrics

## OOD Rejection Strategy

The model remains a 15-class classifier. During inference, it calculates the
maximum predicted class probability:

```python
confidence, predicted_class = probabilities.max(dim=1)

if confidence < rejection_threshold:
    return "uncertain"

return predicted_class
```

The rejection threshold will not be chosen arbitrarily. Candidate thresholds
will be evaluated using both:

- Supported-character validation images
- Unknown/OOD validation images

The selected threshold should balance two types of errors:

- **False acceptance:** an unsupported image is accepted as one of the 15
  characters.
- **False rejection:** a supported character is incorrectly rejected as
  uncertain.

Confidence calibration, such as temperature scaling, may be evaluated if the raw
softmax probabilities are poorly calibrated.

## Evaluation Plan

The project will report:

### Classification Metrics

- Top-1 accuracy
- Macro precision
- Macro recall
- Macro F1 score
- Per-class precision and recall
- Confusion matrix

### OOD Rejection Metrics

- Unknown/OOD detection precision and recall
- False acceptance rate
- False rejection rate
- Selected rejection threshold
- Confidence calibration results, if applied

### Deployment Metrics

- Model file size
- CPU inference latency
- Peak memory usage, if practical

The final comparison between ResNet-18 and MobileNetV2 will consider both
predictive quality and deployment efficiency.

## Technology Stack

| Category                              | Technology                |
| ------------------------------------- | ------------------------- |
| Environment and dependency management | uv                        |
| Deep learning                         | PyTorch and Torchvision   |
| Training                              | Google Colab              |
| Backend                               | FastAPI                   |
| Validation                            | Pydantic                  |
| Frontend                              | Streamlit                 |
| Image processing                      | Pillow and OpenCV         |
| Testing                               | Pytest                    |
| Deployment                            | Docker and Docker Compose |
| Version control                       | Git and GitHub            |

## API Design

### Endpoints

```text
GET  /health
GET  /characters
GET  /characters/{character_slug}
POST /predictions
```

### Accepted Prediction Response

```json
{
  "accepted": true,
  "character": {
    "slug": "naruto-uzumaki",
    "name": "Naruto Uzumaki",
    "series": "Naruto",
    "image_url": "/assets/naruto-uzumaki.jpg",
    "voice_url": "/assets/naruto-uzumaki.mp3"
  },
  "confidence": 0.91,
  "model_version": "1.0.0"
}
```

### Rejected Prediction Response

```json
{
  "accepted": false,
  "character": null,
  "confidence": 0.43,
  "message": "I’m not confident this is a supported character.",
  "model_version": "1.0.0"
}
```

### Upload and Error Rules

The initial API contract will define:

- Maximum upload size: 5 MB
- Accepted image types: JPEG and PNG
- Animated GIF handling: rejected
- Invalid or corrupted image: HTTP 400
- Unsupported media type: HTTP 415
- Character or asset not found: HTTP 404
- Internal inference failure: HTTP 500
- Configured request timeout
- Consistent Pydantic error schemas

## Development Stages

### Stage 1 — Project Initialization and Dataset Preparation

- Initialize the project with uv.
- Configure the root project as a uv workspace.
- Create the project structure.
- Collect supported-character images.
- Collect the separate unknown/OOD image set.
- Implement image validation and offline preprocessing.
- Detect duplicate and near-duplicate images where practical.
- Create grouped, stratified train/validation/test splits.
- Save dataset manifests and metadata.
- Prepare the Google Colab notebook.

### Stage 2 — Model Development

- Implement training and validation transforms.
- Configure transfer learning for ResNet-18 and MobileNetV2.
- Train and fine-tune both models.
- Evaluate classification metrics.
- Select and save the best checkpoint.
- Calibrate the confidence threshold using known and OOD validation images.
- Evaluate classification and OOD rejection performance on untouched test data.
- Generate the confusion matrix and final evaluation report.

### Stage 3 — Backend Development

Build a FastAPI backend with:

- Health endpoint
- Character-list endpoint
- Character-lookup endpoint
- Prediction endpoint
- Pydantic request and response schemas
- Image validation and upload limits
- Model and metadata loading
- Confidence-based rejection
- Character asset loading
- Consistent error handling
- Unit and API tests

### Stage 4 — Frontend and Deployment

Build a Streamlit application with:

- Character Recognition page
- Character Explorer page
- Accepted and uncertain prediction states
- Grad-CAM visualization
- Image and audio asset display
- FastAPI integration
- Dockerfiles for the backend and frontend
- Docker Compose deployment
- Final documentation

## Project Structure

```text
anime-character-classifier/
├── backend/
│   ├── src/anime_api/
│   ├── tests/
│   ├── Dockerfile
│   └── pyproject.toml
├── frontend/
│   ├── pages/
│   ├── components/
│   ├── services/
│   ├── tests/
│   ├── Dockerfile
│   └── pyproject.toml
├── training/
│   ├── notebooks/
│   ├── src/
│   ├── configs/
│   └── tests/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── splits/
│   └── metadata/
├── assets/
│   ├── images/
│   ├── audio/
│   └── characters.json
├── models/
│   ├── model.pt
│   └── metadata.json
├── scripts/
│   ├── preprocess.py
│   ├── validate_dataset.py
│   └── evaluate.py
├── docs/
├── docker-compose.yml
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
```
(inside the data directory)
data/
├── raw/
│   ├── known/
│   │   ├── naruto/
│   │   │   ├── naruto-uzumaki/
│   │   │   ├── sasuke-uchiha/
│   │   │   └── ...
│   │   ├── one-piece/
│   │   │   └── ...
│   │   └── bleach/
│   │       └── ...
│   │
│   └── ood/
│       ├── same-series/
│       │   ├── naruto/
│       │   │   ├── Madara_Uchiha, Itachi_Uchiha,...
│       │   ├── one-piece/
│       │   │   └── Whitebeard, Boa_Hancock,...
│       │   └── bleach/
│       │       └── Yhwach, ...
│       │
│       ├── other-anime/
│       │   ├── demon-slayer/
│       │   ├── jujutsu-kaisen/
│       │
│       └── non-anime/
│           ├── real-people/
│           ├── animals/
│
├── processed/
│   ├── known/
│   └── ood/
│       ├── same-series/
│       ├── other-anime/
│       └── non-anime/
│
├── splits/
│   ├── known_train.csv
│   ├── known_validation.csv
│   ├── known_test.csv
│   ├── ood_validation.csv
│   └── ood_test.csv
│
└── metadata/
    ├── known_images.csv
    └── ood_images.csv

The root `pyproject.toml` will define the uv workspace containing the backend
and frontend projects. Large raw datasets, processed images, training artifacts,
and model weights should be excluded from regular Git tracking unless an
appropriate artifact-storage solution or Git LFS is used.

## Expected Outcome

The completed project will demonstrate an end-to-end computer vision workflow
covering dataset preparation, transfer learning, confidence-based rejection,
model evaluation, API development, frontend integration, and containerized
deployment.

The final system will recognize the 15 supported characters when confidence is
sufficient, return an uncertain result for low-confidence inputs, provide
deterministic character exploration, and clearly document the limitations caused
by the small dataset and the imperfect nature of OOD detection.
