# Pydantic v2 compatible settings
# Uses the separate ``pydantic-settings`` package for ``BaseSettings``.

from typing import Optional

from pydantic_settings import BaseSettings

from pydantic import ConfigDict


class Settings(BaseSettings):
    """Application-wide configuration values.

    Environment variables with the ``ULTRON_`` prefix override defaults.
    Example: ``ULTRON_OLLAMA_MODEL=qwen2.5-coder:3b``.
    """

    app_name: str = "ULTRON"
    log_file: str = "ultron.log"
    db_path: str = "ultron.db"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-coder:3b"
    ollama_timeout: float = 30.0
    ollama_temperature: float = 0.7
    ollama_max_tokens: Optional[int] = None
    ollama_system_prompt: str = (
        "You are ULTRON, a personal digital intelligence. "
        "The prompt is a conversation transcript. Reply to the latest user turn."
    )

    # Pydantic v2 configuration – ensures the env prefix is applied.
    model_config = ConfigDict(env_prefix="ULTRON_")