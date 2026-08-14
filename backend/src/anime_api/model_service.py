"""Loads the selected checkpoint once and serves single-image predictions.

Every step here reuses the exact Stage 2 code -- build_model,
build_inference_transform, pad_to_square -- rather than a re-implementation, so
a served prediction is provably the same computation scripts/evaluate.py ran.
See anime_training.preprocessing's docstring for why that matters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from anime_training.config import DataConfig, ModelConfig
from anime_training.models import build_model, select_device
from anime_training.preprocessing import PROCESSED_SIZE, pad_to_square
from anime_training.transforms import build_inference_transform

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Prediction:
    accepted: bool
    class_index: int
    slug: str
    confidence: float
    probabilities: list[float]


class ModelService:
    """Holds one loaded model and its metadata. Construct once, at app startup."""

    def __init__(self, checkpoint_path: Path, device_preference: str | None = None):
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"model checkpoint not found: {checkpoint_path} -- run "
                f"scripts/train.py and scripts/calibrate_threshold.py first, or "
                f"set ANIME_API_MODEL_CHECKPOINT to an existing checkpoint"
            )

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.metadata: dict = checkpoint["metadata"]
        self.device = select_device(device_preference)

        threshold = self.metadata.get("rejection_threshold")
        if threshold is None:
            raise ValueError(
                f"{checkpoint_path} has no rejection_threshold -- run "
                f"scripts/calibrate_threshold.py before serving this checkpoint"
            )
        self.threshold = float(threshold)
        # Must match what calibrate_threshold.py fit the threshold under, or the
        # threshold is compared against a differently-scaled quantity -- the
        # exact bug training/tests/test_calibration.py guards against.
        self.temperature = float(self.metadata.get("temperature", 1.0))
        self.index_to_slug: list[str] = self.metadata["index_to_slug"]

        model = build_model(
            ModelConfig(architecture=self.metadata["architecture"], pretrained=False),
            self.metadata["num_classes"],
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.to(self.device).eval()
        self.model = model

        data_config = DataConfig(
            input_size=self.metadata["input_size"],
            center_crop_ratio=self.metadata["center_crop_ratio"],
        )
        self.transform = build_inference_transform(data_config)

        logger.info(
            "Loaded %s (%s): threshold=%.3f temperature=%.3f device=%s",
            self.metadata["config_name"],
            self.metadata["architecture"],
            self.threshold,
            self.temperature,
            self.device,
        )

    @torch.no_grad()
    def predict(self, image: Image.Image) -> Prediction:
        """Run the full serving pipeline on one already-decoded RGB image.

        `image` should already be through anime_api.image_validation's decode
        step (EXIF-corrected, RGB). pad_to_square here is the same function and
        the same PROCESSED_SIZE that scripts/preprocess.py applied to every
        training, validation and test image -- see
        backend/tests/test_serving_parity.py for the check that pins this.
        """
        padded = pad_to_square(image, PROCESSED_SIZE)
        tensor = self.transform(padded).unsqueeze(0).to(self.device)

        logits = self.model(tensor).float() / self.temperature
        probabilities = torch.softmax(logits, dim=1)[0]

        confidence, class_index = probabilities.max(dim=0)
        confidence_value = float(confidence)
        class_index_value = int(class_index)

        return Prediction(
            accepted=confidence_value >= self.threshold,
            class_index=class_index_value,
            slug=self.index_to_slug[class_index_value],
            confidence=confidence_value,
            probabilities=[float(p) for p in probabilities],
        )
