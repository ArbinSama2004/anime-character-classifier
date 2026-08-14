"""POST /predictions"""

from __future__ import annotations

import base64
import io

from fastapi import APIRouter, Depends, File, Query, UploadFile
from PIL import Image

from ..assets_service import AssetService
from ..config import Settings, get_settings
from ..dependencies import get_asset_service, get_model_service
from ..image_validation import validate_and_decode
from ..model_service import ModelService
from ..schemas import AcceptedPrediction, PredictedCharacter, RejectedPrediction

router = APIRouter(tags=["predictions"])

# A Union rather than one model: FastAPI documents both accepted/rejected
# response shapes in the OpenAPI schema. Handlers always return one concrete
# instance, never the Union itself.
PredictionResponse = AcceptedPrediction | RejectedPrediction


def _to_data_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@router.post("/predictions", response_model=PredictionResponse)
async def create_prediction(
    file: UploadFile = File(...),
    include_gradcam: bool = Query(
        False,
        description=(
            "Return a Grad-CAM overlay as an inline data URI. Off by default: it "
            "costs a second forward pass and adds ~50-100 KB to the response."
        ),
    ),
    model_service: ModelService = Depends(get_model_service),
    asset_service: AssetService = Depends(get_asset_service),
    settings: Settings = Depends(get_settings),
) -> AcceptedPrediction | RejectedPrediction:
    raw_bytes = await file.read()
    image = validate_and_decode(raw_bytes, settings.max_upload_bytes)

    # Inference is ~16ms on CPU (see docs/stage2-results.md), fast enough to run
    # inline on the event loop without offloading to a thread pool. That would
    # need revisiting under real concurrent load.
    prediction = model_service.predict(image)
    model_version = model_service.metadata.get("model_version", "unknown")

    gradcam = None
    if include_gradcam:
        # Explained against the argmax class in both branches -- for a rejection
        # that is the class it came closest to, which is what the heatmap is
        # actually showing.
        gradcam = _to_data_uri(model_service.explain(image, prediction.class_index))

    if not prediction.accepted:
        return RejectedPrediction(
            accepted=False,
            confidence=round(prediction.confidence, 4),
            model_version=model_version,
            gradcam=gradcam,
            nearest_slug=prediction.slug,
        )

    character = asset_service.get(prediction.slug)
    if character is None:
        # The checkpoint's class list and characters.json have drifted apart --
        # a server-side configuration bug, not something the client caused.
        raise RuntimeError(
            f"predicted slug {prediction.slug!r} (class_index "
            f"{prediction.class_index}) is not in characters.json"
        )

    image_path = asset_service.random_image_path(character.slug)
    audio_path = asset_service.audio_path(character.slug)

    return AcceptedPrediction(
        accepted=True,
        character=PredictedCharacter(
            slug=character.slug,
            name=character.name,
            series=character.series,
            image_url=asset_service.image_url(character.slug, image_path),
            voice_url=asset_service.audio_url(audio_path),
        ),
        confidence=round(prediction.confidence, 4),
        model_version=model_version,
        gradcam=gradcam,
    )
