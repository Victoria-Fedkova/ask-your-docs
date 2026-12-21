from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str | None = None
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    data_dir: Path = Path("./data")
    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 4
    max_upload_mb: int = 20


@lru_cache
def get_settings() -> Settings:
    return Settings()
