"""
backend/routes/health.py
Health check endpoint — shows server status and loaded models.
"""

from fastapi import APIRouter

from backend.services.model_loader import get_model_names, get_display_name

router = APIRouter()


@router.get("/api/health")
def health_check():
    """Return server status and list of loaded models."""
    model_names = get_model_names()
    return {
        "status": "ok",
        "models_loaded": model_names,
        "models_display": {name: get_display_name(name) for name in model_names},
        "num_models": len(model_names),
    }
