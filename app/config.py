"""Application settings managed via Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, validated configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Application ---
    app_name: str = "grounded-rag-assistant"
    app_version: str = "1.0.0"
    app_env: Literal["development", "test", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_to_file: bool = True
    log_file_path: str = "./logs/app.log"
    log_max_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    log_backup_count: int = Field(default=5, ge=1, le=30)
    api_prefix: str = "/api/v1"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8501", "http://127.0.0.1:8501"]
    )

    # --- Auth & Seeded Roles ---
    auth_secret_key: SecretStr = SecretStr("dev-only-hmac-secret-change-in-production")
    auth_token_ttl_minutes: int = Field(default=60 * 24, ge=5, le=60 * 24 * 30)
    admin_bootstrap_email: str = "admin@local.dev"
    admin_bootstrap_password: SecretStr = SecretStr("Admin@12345")
    dev_bootstrap_email: str = "dev@local.dev"
    dev_bootstrap_password: SecretStr = SecretStr("User@12345")
    dev_bootstrap_api_key: SecretStr = SecretStr("dev-local-rag-key")
    allow_dev_user_fallback: bool = False

    # --- Relational Database ---
    database_url: str = "sqlite+aiosqlite:///./data/app.db"
    db_echo: bool = False

    # --- Vector Database (Qdrant) ---
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_local_path: str | None = "./data/qdrant_local"
    qdrant_collection_name: str = "document_chunks"
    qdrant_timeout_seconds: float = Field(default=10.0, gt=0)

    # --- Storage & Upload Limits ---
    upload_dir: str = "./data/uploads"
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    max_pdf_pages: int = Field(default=300, gt=0)

    # --- Zero-Cost AI Providers (Groq + BGE-small + DDGS) ---
    llm_provider: Literal["groq"] = "groq"
    llm_model: str = "openai/gpt-oss-20b"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=1024, ge=64, le=8192)
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    groq_api_key: SecretStr | None = None

    embedding_provider: Literal["sentence_transformers"] = "sentence_transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = Field(default=384, ge=64, le=3072)
    embedding_batch_size: int = Field(default=32, ge=1, le=256)

    # --- RAG Retrieval & Chunking ---
    chunk_size_chars: int = Field(default=1200, ge=250, le=8000)
    chunk_overlap_chars: int = Field(default=200, ge=0, le=2000)
    retrieval_top_k: int = Field(default=6, ge=1, le=20)
    min_similarity_score: float = Field(default=0.38, ge=0.0, le=1.0)
    max_history_turns: int = Field(default=4, ge=0, le=20)

    # --- Free Web Search (DDGS) ---
    web_search_enabled: bool = True
    web_search_max_results: int = Field(default=5, ge=1, le=10)
    web_search_timeout_seconds: float = Field(default=8.0, gt=0)

    @property
    def is_sqlite(self) -> bool:
        """Return True when configured with an async SQLite database URL."""
        return self.database_url.startswith("sqlite")

    @property
    def upload_path(self) -> Path:
        """Return resolved Path for uploaded document storage."""
        return Path(self.upload_dir)

    @model_validator(mode="after")
    def validate_cross_field_rules(self) -> "Settings":
        """Enforce security and RAG invariants across settings fields."""
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("chunk_overlap_chars must be strictly less than chunk_size_chars.")
        if self.allow_dev_user_fallback and self.app_env != "development":
            raise ValueError(
                "allow_dev_user_fallback is only permitted when app_env='development'."
            )
        if (
            self.app_env in {"staging", "production"}
            and self.auth_secret_key.get_secret_value().startswith("dev-only-")
        ):
            raise ValueError(
                "AUTH_SECRET_KEY must be set to a strong secret in staging/production."
            )
        if not self.qdrant_url and not self.qdrant_local_path:
            raise ValueError("Either qdrant_url or qdrant_local_path must be configured.")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear cached settings (intended for tests overriding environment variables)."""
    get_settings.cache_clear()
