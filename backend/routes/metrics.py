"""
backend/routes/metrics.py
Serves model comparison metrics and FL convergence data.
Reads from results/*.json files produced by the ML pipeline.
"""

import json
import logging
from pathlib import Path

from fastapi import APIRouter

logger = logging.getLogger(__name__)

router = APIRouter()

# Project root (two levels up from backend/routes/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR = PROJECT_ROOT / "data"


def _load_json(filepath: Path) -> dict | None:
    """Load a JSON file, return None if not found."""
    if not filepath.exists():
        logger.warning("File not found: %s", filepath)
        return None
    try:
        with open(filepath, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.error("Failed to load %s: %s", filepath, e)
        return None


def _extract_centralized_metrics(data: dict) -> dict:
    """Extract metrics from centralized_metrics.json format."""
    report = data.get("report", {})
    macro = report.get("macro avg", {})

    per_class = {}
    for class_idx in ["0", "1", "2", "3"]:
        if class_idx in report:
            per_class[class_idx] = {
                "precision": round(report[class_idx]["precision"], 4),
                "recall": round(report[class_idx]["recall"], 4),
                "f1": round(report[class_idx]["f1-score"], 4),
                "support": int(report[class_idx]["support"]),
            }

    return {
        "accuracy": round(data.get("accuracy", 0), 4),
        "precision": round(macro.get("precision", 0), 4),
        "recall": round(macro.get("recall", 0), 4),
        "f1": round(macro.get("f1-score", 0), 4),
        "per_class": per_class,
    }


def _extract_fl_metrics(data: dict) -> dict:
    """Extract metrics from fl_metrics.json format."""
    round_metrics = data.get("round_metrics", [])
    convergence = [round(r.get("test_accuracy", 0) * 100, 1) for r in round_metrics]

    return {
        "accuracy": round(data.get("final_test_accuracy", 0), 4),
        "loss": round(data.get("final_test_loss", 0), 4),
        "num_rounds": data.get("num_rounds", 0),
        "strategy": data.get("strategy", "FedAvg"),
        "convergence": convergence,
        "round_metrics": [
            {
                "round": r.get("round"),
                "accuracy": round(r.get("test_accuracy", 0), 4),
                "loss": round(r.get("test_loss", 0), 4),
                "nodes": r.get("selected_nodes", []),
                "time_sec": r.get("round_time_sec", 0),
            }
            for r in round_metrics
        ],
    }


@router.get("/api/metrics")
def get_metrics():
    """
    Return combined metrics for all trained models.
    Used by the frontend to render comparison charts.
    """
    # Load centralized metrics
    centralized_data = _load_json(RESULTS_DIR / "centralized_metrics.json")
    centralized = _extract_centralized_metrics(centralized_data) if centralized_data else None

    # Load federated metrics
    fl_data = _load_json(RESULTS_DIR / "fl_metrics.json")
    federated = _extract_fl_metrics(fl_data) if fl_data else None

    # Load augmented FL metrics (may not exist yet)
    augmented_data = _load_json(RESULTS_DIR / "fl_augmented_metrics.json")
    federated_augmented = _extract_fl_metrics(augmented_data) if augmented_data else None

    # Load class names
    class_map = _load_json(DATA_DIR / "class_map.json")
    class_names = (
        [class_map[str(i)] for i in range(len(class_map))]
        if class_map
        else ["Adenocarcinoma", "Large Cell Carcinoma", "Squamous Cell Carcinoma", "Normal"]
    )

    return {
        "models": {
            "centralized": centralized,
            "federated": federated,
            "federated_augmented": federated_augmented,
        },
        "class_names": class_names,
        "summary": {
            "centralized_accuracy": centralized["accuracy"] if centralized else None,
            "federated_accuracy": federated["accuracy"] if federated else None,
            "augmented_accuracy": federated_augmented["accuracy"] if federated_augmented else None,
        },
    }
