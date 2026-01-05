"""
FastAPI application entry point.
Initializes the app, loads the model, and sets up middleware.
"""

import logging
import sys
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.config import settings
from app.routes import router, limiter
from app.predict import predictor

# Setup logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan events - runs on startup and shutdown.
    We load the model here so it's ready before serving requests.
    """
    # Startup
    logger.info("Starting up...")
    
    # Get the backend directory path
    backend_dir = Path(__file__).parent.parent
    
    model_path = backend_dir / settings.MODEL_PATH
    metadata_path = backend_dir / settings.METADATA_PATH
    scalers_path = backend_dir / settings.SCALERS_PATH
    
    try:
        predictor.load_model(
            str(model_path),
            str(metadata_path),
            str(scalers_path)
        )
        logger.info("Model loaded successfully")
    except FileNotFoundError as e:
        logger.error(f"Model files not found: {e}")
        logger.error("Make sure to run the training notebook first!")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down...")


# Create the app
app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description=settings.API_DESCRIPTION,
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add rate limiter
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Include routes
app.include_router(router)


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint - just a simple welcome message."""
    return {
        "message": "Fraud Detection API",
        "version": settings.API_VERSION,
        "docs": "/docs"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )
