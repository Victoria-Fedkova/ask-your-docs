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
    # How many reverse proxies in front of the app append to X-Forwarded-For. The client IP
    # is read that many entries from the right; anything further left is client-supplied.
    # 0 means the app is reached directly and the socket peer address is used.
    trusted_proxy_hops: int = 0

    # Public demo mode: every visitor gets a private, temporary index plus a sample
    # document, and usage is capped so a public link can't run up the OpenAI bill.
    demo_mode: bool = False
    demo_max_upload_mb: int = 5
    demo_max_documents: int = 3
    demo_questions_per_hour: int = 20
    demo_daily_question_cap: int = 300
    demo_session_ttl_minutes: int = 60
    demo_max_sessions: int = 200  # oldest idle sessions are dropped beyond this


@lru_cache
def get_settings() -> Settings:
    return Settings()
