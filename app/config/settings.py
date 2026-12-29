from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    llm_provider: Literal["openai", "ollama"] = "ollama"
    llm_model: str
    llm_base_url: str
    llm_api_key: str
    llm_timeout: float = 120.0

    database_url: str

    db_pool_size: int = 5
    db_max_overflow: int = 10
    db_pool_timeout: int = 30
    db_pool_recycle: int = 1800

    embedding_provider: Literal["openai", "ollama"] = "ollama"
    embedding_model: str = "nomic-embed-text"
    embedding_base_url: str = "http://localhost:11434"
    embedding_api_key: str = "ollama"
    embedding_dimensions: int = 768
    embedding_batch_size: int = 32
    embedding_timeout: float = 120.0

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
