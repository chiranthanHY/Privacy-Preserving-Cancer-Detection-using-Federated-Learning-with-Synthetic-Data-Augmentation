"""
backend/services/predictor.py
Image preprocessing and model inference for CT scan classification.
"""

import io
import logging

import numpy as np
from PIL import Image

from .model_loader import get_model, get_class_names, get_display_name

logger = logging.getLogger(__name__)

IMG_SIZE = 224


def preprocess_image(file_bytes: bytes) -> np.ndarray:
    """
    Preprocess an uploaded image for model inference.

    Steps:
        1. Open image from bytes
        2. Convert to RGB (handles RGBA, grayscale, etc.)
        3. Resize to 224x224
        4. Convert to float32, normalize to [0, 1]
        5. Add batch dimension -> (1, 224, 224, 3)

    Returns:
        np.ndarray of shape (1, 224, 224, 3), dtype float32
    """
    img = Image.open(io.BytesIO(file_bytes))

    # Convert to RGB (handles RGBA, palette, grayscale)
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Resize to model input size
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)

    # Convert to numpy array and normalize
    arr = np.array(img, dtype=np.float32) / 255.0

    # Add batch dimension
    arr = np.expand_dims(arr, axis=0)

    return arr


def predict(model_name: str, file_bytes: bytes) -> dict:
    """
    Run inference on an uploaded CT scan image.

    Args:
        model_name: Name of the model to use (e.g., "federated")
        file_bytes: Raw bytes of the uploaded image file

    Returns:
        dict with prediction results

    Raises:
        ValueError: If model not found or image is invalid
    """
    model = get_model(model_name)
    if model is None:
        available = list(get_model_names()) if hasattr(get_model, '__call__') else []
        raise ValueError(
            f"Model '{model_name}' not found. "
            f"Available models: {available}"
        )

    # Preprocess
    image_array = preprocess_image(file_bytes)

    # Inference
    try:
        probabilities = model.predict(image_array, verbose=0)[0]
    except Exception as e:
        logger.error("Model prediction failed: %s", e)
        raise ValueError(f"Model prediction failed: {e}") from e

    # Get results
    class_names = get_class_names()
    predicted_index = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_index])

    # Build probabilities dict
    probs_dict = {}
    for idx, prob in enumerate(probabilities):
        class_name = class_names.get(idx, f"class_{idx}")
        probs_dict[class_name] = round(float(prob), 6)

    result = {
        "prediction": class_names.get(predicted_index, f"class_{predicted_index}"),
        "confidence": round(confidence, 6),
        "class_index": predicted_index,
        "probabilities": probs_dict,
        "model_used": model_name,
        "model_display_name": get_display_name(model_name),
    }

    logger.info("Prediction: %s (%.2f%%) using %s",
                result["prediction"], confidence * 100, model_name)

    return result
