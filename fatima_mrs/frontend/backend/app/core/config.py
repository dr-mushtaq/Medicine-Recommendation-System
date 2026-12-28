"""
Core configuration module for the application.
"""
from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    """Application settings from environment variables."""

    # API Config
    api_title: str = "Medicine Recommendation System"
    api_version: str = "1.0.0"
    debug: bool = False

    # Database
    database_url: str = "postgresql://postgres:password@localhost:5432/medicine_db"
    mongodb_url: str = "mongodb://localhost:27017"
    mongodb_db: str = "medicine_logs"

    # Security
    secret_key: str = "your-secret-key-change-in-production"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30

    # CORS
    allowed_origins: str = "http://localhost:3000,http://localhost:8501"

    # Model Config
    model_path: str = "./models"
    xgboost_model: str = "xgboost_model.pkl"
    confidence_threshold: float = 0.6

    class Config:
        env_file = ".env"
        protected_namespaces = ()

settings = Settings()
