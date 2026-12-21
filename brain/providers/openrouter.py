"""OpenRouter cloud provider adapter (primary cloud provider for ULTRON)."""

from __future__ import annotations

import os
from typing import Optional

import httpx

from brain.providers.openai_compat import OpenAICompatibleProvider

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3-nano-30b-a3b:free"


class OpenRouterProvider(OpenAICompatibleProvider):
    """OpenRouter provider reading ``OPENROUTER_API_KEY`` from environment if not injected."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_OPENROUTER_BASE_URL,
        model: str = DEFAULT_OPENROUTER_MODEL,
        timeout: float = 30.0,
        app_title: str = "ULTRON Personal Digital Intelligence",
        client: Optional[httpx.Client] = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY")
        super().__init__(
            provider_id="openrouter",
            base_url=base_url,
            model=model,
            api_key=resolved_key,
            timeout=timeout,
            is_local=False,
            require_api_key=True,
            extra_headers={"X-Title": app_title},
            supports_vision=False,
            client=client,
        )
