from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"
    log_level: str = "INFO"
    database_url: str | None = None
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    # Optional second model used only when the primary is rate-limited.
    gemini_fallback_model: str | None = None
    max_evidence_distance: float = 0.5
    max_upload_mb: int = 10
    max_documents_per_session: int = 3
    # A session nobody has used for this long is deleted with its documents.
    session_idle_minutes: int = 60
    # Comma-separated browser origins allowed to call the API, e.g.
    # "http://localhost:3000". Empty = no CORS (same-origin only).
    cors_origins: str = ""

    model_config = SettingsConfigDict(
        env_prefix="",
        case_sensitive=False,
        extra="ignore",
        env_file=Path(__file__).resolve().parents[3] / ".env",
        env_file_encoding="utf-8",
    )

    def cors_origin_list(self) -> list[str]:
        return [
            origin.strip() for origin in self.cors_origins.split(",") if origin.strip()
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings()
