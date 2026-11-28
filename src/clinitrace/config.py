"""Configuración centralizada de CliniTrace cargada desde variables de entorno (.env)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["google_genai", "ollama", "mock"] = Field(
        default="google_genai", alias="CLINITRACE_LLM_PROVIDER"
    )
    google_api_key: str | None = Field(default=None, alias="GOOGLE_API_KEY")
    gemini_model: str = Field(default="gemini-3.1-flash-lite", alias="CLINITRACE_GEMINI_MODEL")

    ollama_base_url: str = Field(
        default="http://localhost:11434/v1", alias="OLLAMA_BASE_URL"
    )
    ollama_model: str = Field(default="qwen2.5:7b", alias="CLINITRACE_OLLAMA_MODEL")

    mlflow_tracking_uri: str = Field(
        default="sqlite:///mlflow.db", alias="MLFLOW_TRACKING_URI"
    )
    mlflow_experiment_name: str = Field(
        default="clinitrace-iaa", alias="MLFLOW_EXPERIMENT_NAME"
    )

    db_path: Path = Field(
        default=Path("data/runtime/clinitrace.db"), alias="CLINITRACE_DB_PATH"
    )
    checkpoint_db: Path = Field(
        default=Path("data/runtime/checkpoints.db"), alias="CLINITRACE_CHECKPOINT_DB"
    )
    cache_dir: Path = Field(default=Path(".cache/llm"), alias="CLINITRACE_CACHE_DIR")


def get_settings() -> Settings:
    return Settings()
