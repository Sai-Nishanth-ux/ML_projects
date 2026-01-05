"""
API routes for the fraud detection service.
"""

import logging
from fastapi import APIRouter, HTTPException, Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.schemas import (
    TransactionInput,
    PredictionResponse,
    BatchTransactionInput,
    BatchPredictionResponse,
    HealthResponse
)
from app.predict import predictor

logger = logging.getLogger(__name__)

# Rate limiter
limiter = Limiter(key_func=get_remote_address)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Check if the API is running and model is loaded.
    Use this endpoint for monitoring.
    """
    return HealthResponse(
        status="healthy" if predictor.is_loaded() else "degraded",
        model_loaded=predictor.is_loaded(),
        model_version=predictor.metadata.get("model_version") if predictor.metadata else None
    )


@router.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
@limiter.limit("100/minute")
async def predict_fraud(request: Request, transaction: TransactionInput):
    """
    Predict whether a single transaction is fraudulent.
    
    Returns the fraud classification, probability score, and risk level.
    """
    if not predictor.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert pydantic model to dict
        data = transaction.model_dump()
        
        # Make prediction
        result = predictor.predict(data)
        
        logger.info(f"Prediction made: fraud={result['is_fraud']}, prob={result['fraud_probability']}")
        
        return PredictionResponse(**result)
    
    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")


@router.post("/batch-predict", response_model=BatchPredictionResponse, tags=["Predictions"])
@limiter.limit("20/minute")
async def batch_predict_fraud(request: Request, batch: BatchTransactionInput):
    """
    Predict fraud for multiple transactions at once.
    
    Limited to 1000 transactions per request.
    More efficient than calling /predict multiple times.
    """
    if not predictor.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert all transactions to dicts
        data_list = [t.model_dump() for t in batch.transactions]
        
        # Make batch prediction
        results = predictor.predict_batch(data_list)
        
        # Count frauds
        fraud_count = sum(1 for r in results if r["is_fraud"])
        
        logger.info(f"Batch prediction: {len(results)} transactions, {fraud_count} flagged as fraud")
        
        return BatchPredictionResponse(
            predictions=[PredictionResponse(**r) for r in results],
            total=len(results),
            fraud_count=fraud_count
        )
    
    except ValueError as e:
        logger.error(f"Validation error in batch: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Batch prediction failed")


@router.get("/model-info", tags=["Info"])
async def get_model_info():
    """
    Get information about the loaded model.
    Useful for debugging and monitoring.
    """
    if not predictor.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return predictor.get_model_info()
