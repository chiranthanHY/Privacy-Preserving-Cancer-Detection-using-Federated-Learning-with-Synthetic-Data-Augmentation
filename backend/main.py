"""
backend/main.py
FastAPI application for the Cancer Detection FL project.

Run with:
    cd /path/to/project
    uvicorn backend.main:app --reload --port 8000

API docs:
    http://localhost:8000/docs
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.services.model_loader import load_all_models, load_class_names
from backend.routes.health import router as health_router
from backend.routes.metrics import router as metrics_router
from backend.routes.predict import router as predict_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models at startup, cleanup at shutdown."""
    logger.info("Starting Cancer Detection FL API...")
    load_class_names()
    loaded = load_all_models()
    logger.info("API ready. %d model(s) loaded: %s",
                len(loaded), list(loaded.keys()))
    yield
    logger.info("Shutting down API.")


app = FastAPI(
    title="Cancer Detection FL API",
    description=(
        "Privacy-Preserving Cancer Detection using Federated Learning. "
        "Upload CT scan images for classification into 4 cancer types."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow frontend dev servers
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",   # Vite dev server
        "http://localhost:3000",   # React CRA
        "http://localhost:5174",   # Vite alt port
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include route modules
app.include_router(health_router)
app.include_router(metrics_router)
app.include_router(predict_router)


@app.get("/")
def root():
    """API root — basic info."""
    return {
        "name": "Cancer Detection FL API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "predict": "POST /api/predict",
            "metrics": "GET /api/metrics",
            "health": "GET /api/health",
        },
    }
