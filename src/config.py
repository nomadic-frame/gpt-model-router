"""Configuration management for GPT Model Router."""

from functools import lru_cache
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Router
    router_api_key: str = "dev-key"
    
    # Database
    database_url: str = "postgresql://postgres:postgres@localhost:5432/modelrouter"
    
    # Cache
    redis_url: str = "redis://localhost:6379/0"
    
    # Provider API Keys
    openai_api_key: str = ""
    deepseek_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    
    # Classifier
    classifier_model: str = "all-MiniLM-L6-v2"
    
    # Bandit
    bandit_exploration: float = 0.1
    default_preference: str = "cost"  # or "quality"
    
    # Monitoring
    alert_webhook_url: Optional[str] = None
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
