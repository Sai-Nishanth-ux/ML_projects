"""
Preprocessing utilities for the fraud detection model.
Handles feature scaling and validation.
"""

import pandas as pd
import numpy as np
import joblib
import logging
from typing import Dict, Any, List

logger = logging.getLogger(__name__)


class Preprocessor:
    """Handles all preprocessing for incoming transaction data."""
    
    def __init__(self, scalers_path: str):
        self.scalers = None
        self.feature_names = None
        self.load_scalers(scalers_path)
    
    def load_scalers(self, path: str):
        """Load the saved scalers from disk."""
        try:
            self.scalers = joblib.load(path)
            self.feature_names = self.scalers['feature_names']
            logger.info(f"Scalers loaded from {path}")
        except Exception as e:
            logger.error(f"Failed to load scalers: {e}")
            raise
    
    def preprocess(self, data: Dict[str, Any]) -> np.ndarray:
        """
        Preprocess a single transaction for prediction.
        Applies the same scaling used during training.
        """
        # Convert to dataframe with correct feature order
        df = pd.DataFrame([data])[self.feature_names]
        
        # Apply scaling
        df['Amount'] = self.scalers['robust_scaler'].transform(df[['Amount']])
        df['Time'] = self.scalers['standard_scaler'].transform(df[['Time']])
        
        return df.values
    
    def preprocess_batch(self, data_list: List[Dict[str, Any]]) -> np.ndarray:
        """
        Preprocess multiple transactions at once.
        More efficient than calling preprocess() in a loop.
        """
        df = pd.DataFrame(data_list)[self.feature_names]
        
        # Apply scaling
        df['Amount'] = self.scalers['robust_scaler'].transform(df[['Amount']])
        df['Time'] = self.scalers['standard_scaler'].transform(df[['Time']])
        
        return df.values
    
    def validate_features(self, data: Dict[str, Any]) -> bool:
        """Check if all required features are present."""
        missing = set(self.feature_names) - set(data.keys())
        if missing:
            logger.warning(f"Missing features: {missing}")
            return False
        return True
