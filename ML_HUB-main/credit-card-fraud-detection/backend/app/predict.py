"""
Prediction logic for the fraud detection model.
Handles model loading and inference.
"""

import joblib
import numpy as np
import logging
from typing import Dict, Any, List, Tuple
from pathlib import Path

from app.config import settings

logger = logging.getLogger(__name__)


class FraudPredictor:
    """
    Main prediction class. Loads model once and reuses for all predictions.
    Uses singleton pattern to avoid reloading model on every request.
    """
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self.model = None
        self.metadata = None
        self.preprocessor = None
        self._initialized = True
    
    def load_model(self, model_path: str, metadata_path: str, scalers_path: str):
        """Load the model and associated files."""
        try:
            # Import here to avoid circular imports
            from model.preprocess import Preprocessor
            
            self.model = joblib.load(model_path)
            self.metadata = joblib.load(metadata_path)
            self.preprocessor = Preprocessor(scalers_path)
            
            logger.info(f"Model loaded: {self.metadata.get('model_name', 'Unknown')}")
            logger.info(f"Version: {self.metadata.get('model_version', 'Unknown')}")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def is_loaded(self) -> bool:
        """Check if model is ready for predictions."""
        return self.model is not None
    
    def get_risk_level(self, probability: float) -> str:
        """Determine risk level based on probability thresholds."""
        if probability < settings.LOW_RISK_THRESHOLD:
            return "Low"
        elif probability < settings.HIGH_RISK_THRESHOLD:
            return "Medium"
        else:
            return "High"
    
    def predict(self, transaction: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make a prediction for a single transaction.
        Returns fraud status, probability, and risk level.
        """
        if not self.is_loaded():
            raise RuntimeError("Model not loaded yet")
        
        # Preprocess the input
        features = self.preprocessor.preprocess(transaction)
        
        # Get probability
        proba = self.model.predict_proba(features)[0, 1]
        
        # Determine if fraud based on threshold
        is_fraud = proba >= settings.FRAUD_THRESHOLD
        
        return {
            "is_fraud": bool(is_fraud),
            "fraud_probability": float(round(proba, 4)),
            "risk_level": self.get_risk_level(proba)
        }
    
    def predict_batch(self, transactions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Make predictions for multiple transactions.
        More efficient than predicting one at a time.
        """
        if not self.is_loaded():
            raise RuntimeError("Model not loaded yet")
        
        # Preprocess all at once
        features = self.preprocessor.preprocess_batch(transactions)
        
        # Get probabilities for all
        probas = self.model.predict_proba(features)[:, 1]
        
        results = []
        for proba in probas:
            is_fraud = proba >= settings.FRAUD_THRESHOLD
            results.append({
                "is_fraud": bool(is_fraud),
                "fraud_probability": float(round(proba, 4)),
                "risk_level": self.get_risk_level(proba)
            })
        
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """Return model metadata."""
        if self.metadata:
            return {
                "name": self.metadata.get("model_name"),
                "version": self.metadata.get("model_version"),
                "features": self.metadata.get("n_features"),
                "threshold": settings.FRAUD_THRESHOLD
            }
        return {}


# Create singleton instance
predictor = FraudPredictor()
