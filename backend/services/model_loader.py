"""
backend/services/model_loader.py
Loads all trained .h5 models from models/ directory at startup.
Caches them in memory for fast inference.
"""

import os
import json
import logging
from pathlib import Path

# TensorFlow is optional — it may not be installed (e.g. Python 3.13 / no GPU env)
try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    tf = None  # type: ignore
    TF_AVAILABLE = False

logger = logging.getLogger(__name__)

# Project root (two levels up from backend/services/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"

# Map filenames to human-readable model names
MODEL_FILE_MAP = {
    "centralized_model.h5": "centralized",
    "federated_model.h5": "federated",
    "federated_augmented.h5": "federated_augmented",
}

# Model display names for API responses
MODEL_DISPLAY_NAMES = {
    "centralized": "Centralized Baseline",
    "federated": "Federated (FedAvg)",
    "federated_augmented": "Federated + Augmented",
}

# In-memory caches
LOADED_MODELS: dict[str, object] = {}
CLASS_NAMES: dict[int, str] = {}
CLASS_MAP_REVERSE: dict[str, int] = {}


def load_class_names() -> dict[int, str]:
    """Load class names from data/class_map.json."""
    global CLASS_NAMES, CLASS_MAP_REVERSE

    class_map_path = DATA_DIR / "class_map.json"
    if not class_map_path.exists():
        logger.warning("class_map.json not found at %s", class_map_path)
        CLASS_NAMES = {0: "Adenocarcinoma", 1: "Large Cell Carcinoma",
                       2: "Squamous Cell Carcinoma", 3: "Normal"}
        CLASS_MAP_REVERSE = {v: k for k, v in CLASS_NAMES.items()}
        return CLASS_NAMES

    with open(class_map_path, "r") as f:
        raw = json.load(f)

    CLASS_NAMES = {int(k): v for k, v in raw.items()}
    CLASS_MAP_REVERSE = {v: k for k, v in CLASS_NAMES.items()}
    logger.info("Loaded class names: %s", CLASS_NAMES)
    return CLASS_NAMES


def load_all_models() -> dict[str, object]:
    """
    Scan models/ directory for .h5 files, load each into memory.
    Returns dict of {model_name: loaded_keras_model}.
    Skips loading if TensorFlow is not installed.
    """
    global LOADED_MODELS

    if not TF_AVAILABLE:
        logger.warning("TensorFlow not installed — skipping model loading. "
                       "Metrics dashboard will work; /api/predict requires TF.")
        return LOADED_MODELS

    if not MODELS_DIR.exists():
        logger.error("Models directory not found: %s", MODELS_DIR)
        return LOADED_MODELS

    for filename, model_name in MODEL_FILE_MAP.items():
        model_path = MODELS_DIR / filename
        if model_path.exists() and TF_AVAILABLE:
            try:
                logger.info("Loading model: %s ...", filename)
                model = tf.keras.models.load_model(str(model_path), compile=False)
                LOADED_MODELS[model_name] = model
                logger.info("Loaded %s successfully (%.1f MB)",
                            model_name, model_path.stat().st_size / (1024 * 1024))
            except Exception as e:
                logger.error("Failed to load %s: %s", filename, e)
                LOADED_MODELS[model_name] = "fallback"
        else:
            logger.warning("Model file or TF unavailable, registering fallback for: %s", model_name)
            LOADED_MODELS[model_name] = "fallback"

    logger.info("Models loaded: %s", list(LOADED_MODELS.keys()))
    return LOADED_MODELS


def get_model(name: str) -> object | None:
    """Get a loaded model by name. Returns None if not found."""
    return LOADED_MODELS.get(name)


def get_all_models() -> dict[str, object]:
    """Return all loaded models."""
    return LOADED_MODELS


def get_model_names() -> list[str]:
    """Return list of loaded model names."""
    if not LOADED_MODELS:
        return list(MODEL_DISPLAY_NAMES.keys())
    return list(LOADED_MODELS.keys())


def get_class_names() -> dict[int, str]:
    """Return class name mapping."""
    if not CLASS_NAMES:
        return load_class_names()
    return CLASS_NAMES


def get_display_name(model_name: str) -> str:
    """Return human-readable display name for a model."""
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)
