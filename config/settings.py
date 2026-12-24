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

    # Local Ollama (offline primary/fallback)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-coder:3b"
    ollama_timeout: float = 30.0
    ollama_temperature: float = 0.7
    ollama_max_tokens: Optional[int] = None
    ollama_system_prompt: str = (
        "You are ULTRON, a personal digital intelligence. "
        "The prompt is a conversation transcript. Reply to the latest user turn."
    )

    # Hybrid AI routing (API keys are read strictly from OPENROUTER_API_KEY / GEMINI_API_KEY env vars)
    routing_policy: str = "cloud_first_local_fallback"
    cloud_timeout: float = 30.0
    redact_cloud_prompts: bool = True
    provider_failure_threshold: int = 3
    provider_cooldown_seconds: float = 60.0

    # OpenRouter (primary cloud)
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "nvidia/nemotron-3-nano-30b-a3b:free"

    # Gemini API (secondary cloud)
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_model: str = "gemini-2.0-flash"

    # Optional OmniRoute loopback proxy (127.0.0.1 only)
    omniroute_enabled: bool = False
    omniroute_base_url: str = "http://127.0.0.1:20128/v1"
    omniroute_model: str = "ultron-free/nemotron-nano"

    # Voice Intelligence v2 (mic, wake word, Voice ID & cloud TTS are OFF/opt-in by default)
    stt_provider: str = "faster-whisper"
    stt_model_size: str = "tiny"
    tts_provider: str = "kokoro"
    piper_model_path: str = ""
    edge_tts_enabled: bool = False
    edge_tts_cloud_consent: bool = False
    wake_word_enabled: bool = False
    voice_id_enabled: bool = False
    voice_id_threshold: float = 0.78
    voice_barge_in_enabled: bool = True

    # Vision & Environmental Awareness (camera & cloud VLM strictly OFF/consent-gated by default)
    vision_local_model: str = "qwen2.5vl:3b"
    vision_cloud_enabled: bool = False
    vision_cloud_consent: bool = False

    # Pydantic v2 configuration – ensures the env prefix is applied.
    model_config = ConfigDict(env_prefix="ULTRON_")