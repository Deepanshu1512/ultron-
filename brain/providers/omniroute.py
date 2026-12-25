"""Optional loopback-only OmniRoute proxy provider adapter."""

from __future__ import annotations

import ipaddress
import os
from typing import Optional
from urllib.parse import urlsplit

import httpx

from brain.providers.base import ProviderError
from brain.providers.openai_compat import OpenAICompatibleProvider

DEFAULT_OMNIROUTE_BASE_URL = "http://127.0.0.1:20128/v1"
DEFAULT_OMNIROUTE_MODEL = "ultron-free/nemotron-nano"


def is_loopback_url(url: str) -> bool:
    """Return ``True`` only when *url* targets a loopback address (``127.0.0.1``, ``::1``, ``localhost``)."""
    parts = urlsplit(url)
    host = (parts.hostname or "").strip().lower()
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class OmniRouteProvider(OpenAICompatibleProvider):
    """Optional loopback-enforced OmniRoute gateway adapter.

    Refuses non-loopback URLs at construction time to preserve local proxy
    isolation. Marked ``is_local=False`` for outbound redaction purposes because
    OmniRoute typically forwards prompts to upstream cloud free-tier models.
    """

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_OMNIROUTE_BASE_URL,
        model: str = DEFAULT_OMNIROUTE_MODEL,
        api_key: Optional[str] = None,
        timeout: float = 30.0,
        client: Optional[httpx.Client] = None,
    ) -> None:
        if not is_loopback_url(base_url):
            raise ProviderError(
                "OmniRouteProvider only accepts loopback URLs (127.0.0.1, ::1, or localhost).",
                provider="omniroute",
            )
        resolved_key = api_key if api_key is not None else os.environ.get("ULTRON_OMNIROUTE_API_KEY")
        super().__init__(
            provider_id="omniroute",
            base_url=base_url,
            model=model,
            api_key=resolved_key,
            timeout=timeout,
            # Upstream targets may be cloud models, so keep outbound redaction ON.
            is_local=False,
            require_api_key=False,
            supports_vision=False,
            client=client,
        )
