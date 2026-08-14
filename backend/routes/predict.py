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

import os
from fastapi.responses import FileResponse

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/tiff",
}

@router.get("/api/sample-scan")
async def get_sample_scan(name: str = "1_adenocarcinoma.png"):
    """Returns a sample CT scan image for quick testing/demo in presentation."""
    root_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    sample_path = os.path.join(root_dir, "sample_scans", name)
    if not os.path.exists(sample_path):
        sample_path = os.path.join(root_dir, "data", "sample_ct_scan.png")
    if os.path.exists(sample_path):
        return FileResponse(sample_path, media_type="image/png", filename=name)
    raise HTTPException(status_code=404, detail="Sample CT scan image not found")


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

    # Validate content type or file extension
    is_valid_type = (
        (file.content_type and file.content_type.startswith("image/")) or
        (file.filename and file.filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")))
    )
    if not is_valid_type:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type '{file.content_type}'. Please upload an image file (JPEG, PNG, WebP).",
        )

    # Read file bytes
    try:
        file_bytes = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read file: {e}") from e

    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    # Run prediction
    import time
    start_time = time.time()
    try:
        result = predict(model, file_bytes, filename=file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error("Prediction error: %s", e)
        raise HTTPException(status_code=500, detail="Internal prediction error") from e

    inference_time = (time.time() - start_time) * 1000
    result["inference_time_ms"] = round(inference_time, 2)
    result["class_name"] = result.get("prediction")

    return result
