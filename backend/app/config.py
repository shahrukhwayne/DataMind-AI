"""Application configuration.

All settings come from environment variables (or a local ``.env`` file) so that
nothing environment-specific or secret is ever hard-coded.
"""

import os
import secrets
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEV_KEY = secrets.token_urlsafe(48)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- General -----------------------------------------------------------
    app_env: str = "development"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:8501"  # comma-separated
    enable_docs: bool = True

    # --- Security ----------------------------------------------------------
    # Empty in development => a random key per process (tokens die on restart).
    # Required when APP_ENV=production.
    secret_key: SecretStr = SecretStr("")
    access_token_ttl_minutes: int = Field(default=480, ge=1)
    allow_registration: bool = True
    login_rate_limit_per_minute: int = Field(default=10, ge=1)
    heavy_rate_limit_per_minute: int = Field(default=30, ge=1)  # uploads, AI, ML, reports

    # --- LLM ---------------------------------------------------------------
    llm_provider: str = "auto"  # auto | anthropic | groq | none
    anthropic_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")
    anthropic_model: str = "claude-sonnet-5-5"
    groq_model: str = "llama-3.3-70b-versatile"
    llm_timeout_seconds: float = 60.0
    llm_max_tokens: int = Field(default=1500, ge=64)
    # Sample values (a few distinct cell values per column) help the model write correct filters,
    # but they leave your machine. Set to false to send column names and types only.
    llm_send_sample_values: bool = True

    # --- Analysis ----------------------------------------------------------
    sql_max_rows: int = Field(default=1000, ge=1)
    sql_timeout_seconds: float = Field(default=10.0, gt=0)
    analysis_max_rows: int = Field(default=200_000, ge=1000)  # larger tables are sampled (fixed seed)

    # --- Storage -----------------------------------------------------------
    data_dir: Path = Path("./data")
    # Leave empty to default to SQLite files inside ``data_dir``.
    metadata_db_url: str = ""
    analytics_db_url: str = ""
    # Optional dedicated read-only database role/URL for executing generated SQL (recommended for
    # PostgreSQL). Empty => SQLite opens the file read-only; PostgreSQL uses a READ ONLY transaction.
    analytics_readonly_db_url: str = ""

    # --- Upload limits -----------------------------------------------------
    max_upload_mb: int = Field(default=50, ge=1)
    max_rows: int = Field(default=1_000_000, ge=1)
    max_columns: int = Field(default=500, ge=1)
    # Guards against "zip bombs": an .xlsx is a zip archive.
    max_xlsx_uncompressed_mb: int = Field(default=500, ge=1)

    # --- Schema detection --------------------------------------------------
    # How to read ambiguous dates such as 03/04/2024 (only when the data cannot decide).
    date_ambiguous_dayfirst: bool = False

    # --- Preview -----------------------------------------------------------
    preview_default_rows: int = Field(default=20, ge=1)
    preview_max_rows: int = Field(default=200, ge=1)

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def max_xlsx_uncompressed_bytes(self) -> int:
        return self.max_xlsx_uncompressed_mb * 1024 * 1024

    @property
    def resolved_metadata_db_url(self) -> str:
        return self.metadata_db_url or f"sqlite:///{(self.data_dir / 'metadata.db').as_posix()}"

    @property
    def resolved_analytics_db_url(self) -> str:
        return self.analytics_db_url or f"sqlite:///{(self.data_dir / 'analytics.db').as_posix()}"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def artifact_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def effective_secret_key(self) -> str:
        """The signing key; generated per process in development, mandatory in production."""
        key = self.secret_key.get_secret_value()
        if key:
            if len(key) < 32 and self.is_production:
                raise ValueError("SECRET_KEY must be at least 32 characters in production.")
            return key
        if self.is_production:
            raise ValueError("SECRET_KEY must be set when APP_ENV=production.")
        return _DEV_KEY


@lru_cache
def get_settings() -> Settings:
    # SECRETS_DIR (e.g. /run/secrets in Docker/Kubernetes) holds one file per secret, named like the field.
    secrets_dir = os.getenv("SECRETS_DIR")
    return Settings(_secrets_dir=secrets_dir) if secrets_dir and Path(secrets_dir).is_dir() else Settings()
