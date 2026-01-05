"""
Configuration settings for the fraud detection API.
Loads from environment variables with sensible defaults.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # API config
    API_TITLE = "Fraud Detection API"
    API_VERSION = "1.0.0"
    API_DESCRIPTION = "Credit card fraud detection service"
    
    # Server
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", 8000))
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"
    
    # Model paths - relative to backend directory
    MODEL_PATH = os.getenv("MODEL_PATH", "model/fraud_model.pkl")
    SCALERS_PATH = os.getenv("SCALERS_PATH", "model/scalers.pkl")
    METADATA_PATH = os.getenv("METADATA_PATH", "model/model_metadata.pkl")
    
    # Prediction settings
    FRAUD_THRESHOLD = float(os.getenv("FRAUD_THRESHOLD", 0.5))
    
    # Risk level thresholds
    LOW_RISK_THRESHOLD = 0.3
    HIGH_RISK_THRESHOLD = 0.6
    
    # CORS - allow these origins
    CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    
    # Rate limiting
    RATE_LIMIT = os.getenv("RATE_LIMIT", "100/minute")
    
    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


settings = Settings()
