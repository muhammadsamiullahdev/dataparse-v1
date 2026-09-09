"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the DataParse application.

    Values are loaded from a .env file at the project root,
    with environment variables taking precedence.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # --- Application ---
    app_name: str = "DataParse"
    app_env: str = "development"
    debug: bool = True

    # --- Database ---
    database_url: str = "sqlite:///./dataparse.db"

    # --- Redis / Celery ---
    redis_url: str = "redis://localhost:6379/0"

    # --- File Storage ---
    upload_dir: str = "./data/uploads"
    max_upload_size_mb: int = 25

    # --- Processing ---
    confidence_threshold: float = 0.85
    math_tolerance: str = "0.00"  # Used as Decimal string

    # --- Gemini API (Week 8) ---
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-pro"

    # --- Qdrant (Week 9) ---
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")


# Singleton instance — import this everywhere
settings = Settings()
