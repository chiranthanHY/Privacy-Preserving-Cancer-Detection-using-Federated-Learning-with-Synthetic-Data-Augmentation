"""
backend/routes/predict.py
CT scan upload and prediction endpoint.
"""

import logging

from fastapi import APIRouter, File, Form, UploadFile, HTTPException

from backend.services.model_loader import get_model_names
from backend.services.predictor import predict

logger = logging.getLogger(__name__)

router = APIRouter()

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/tiff",
}


@router.post("/api/predict")
async def predict_scan(
    file: UploadFile = File(..., description="CT scan image (JPEG, PNG)"),
    model: str = Form("federated", description="Model name: centralized, federated, federated_augmented"),
):
    """
    Upload a CT scan image and get a cancer classification prediction.

    - **file**: CT scan image (JPEG, PNG, WebP, BMP, TIFF)
    - **model**: Which model to use (default: federated)
    """
    # Validate model name
    available_models = get_model_names()
    if model not in available_models:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model}' not found. Available: {available_models}",
        )

    # Validate file was uploaded
    if file.filename is None:
        raise HTTPException(status_code=400, detail="No file uploaded")

    # Validate content type
    if file.content_type and file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{file.content_type}'. "
                   f"Allowed: {', '.join(ALLOWED_CONTENT_TYPES)}",
        )

    # Read file bytes
    try:
        file_bytes = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read file: {e}") from e

    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    # Run prediction
    try:
        result = predict(model, file_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error("Prediction error: %s", e)
        raise HTTPException(status_code=500, detail="Internal prediction error") from e

    return result
