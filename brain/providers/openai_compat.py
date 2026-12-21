"""Shared OpenAI-compatible HTTP chat-completions adapter (sync & SSE streaming)."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Iterator, List, Optional

import httpx

from brain.providers.base import (
    GenerationRequest,
    GenerationResponse,
    ProviderAuthError,
    ProviderCapabilities,
    ProviderError,
    ProviderHealth,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    StreamChunk,
    estimate_tokens,
    sanitize_url,
)


class OpenAICompatibleProvider:
    """Adapter for OpenAI-style ``/chat/completions`` APIs (OpenRouter, OmniRoute, etc.)."""

    def __init__(
        self,
        *,
        provider_id: str,
        base_url: str,
        model: str,
        api_key: Optional[str] = None,
        timeout: float = 30.0,
        is_local: bool = False,
        require_api_key: bool = True,
        extra_headers: Optional[Dict[str, str]] = None,
        cost_per_1k_input_usd: float = 0.0,
        cost_per_1k_output_usd: float = 0.0,
        supports_vision: bool = False,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self._provider_id = provider_id
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self._timeout = float(timeout)
        self._require_api_key = require_api_key
        self._extra_headers = dict(extra_headers or {})
        self._client = client
        self._owns_client = client is None
        self._capabilities = ProviderCapabilities(
            is_local=is_local,
            supports_streaming=True,
            supports_chat=True,
            supports_vision=supports_vision,
            supports_tool_calling=True,
            cost_per_1k_input_usd=cost_per_1k_input_usd,
            cost_per_1k_output_usd=cost_per_1k_output_usd,
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(provider_id={self._provider_id!r}, "
            f"base_url={sanitize_url(self._base_url)!r}, model={self._model!r}, "
            f"key_configured={self._api_key is not None})"
        )

    @property
    def provider_id(self) -> str:
        return self._provider_id

    @property
    def default_model(self) -> str:
        return self._model

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    @property
    def has_api_key(self) -> bool:
        return self._api_key is not None

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self._timeout)
        return self._client

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json", **self._extra_headers}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _ensure_configured(self) -> None:
        if self._require_api_key and not self._api_key:
            raise ProviderAuthError(
                f"API key is not configured for provider '{self._provider_id}'.",
                provider=self._provider_id,
            )

    def _build_payload(self, request: GenerationRequest, *, stream: bool) -> Dict[str, Any]:
        messages: List[Dict[str, str]] = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        for msg in request.messages:
            messages.append(msg.to_dict())

        payload: Dict[str, Any] = {
            "model": request.model or self._model,
            "messages": messages,
            "stream": stream,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        return payload

    def _classify_http_error(self, status_code: int, body: str) -> ProviderError:
        detail = " ".join(body.split())[:300]
        if self._api_key and self._api_key in detail:
            detail = detail.replace(self._api_key, "[REDACTED]")
        msg = f"{self._provider_id} request failed [{status_code}]" + (f": {detail}" if detail else ".")
        if status_code in (401, 403):
            return ProviderAuthError(msg, provider=self._provider_id, status_code=status_code)
        if status_code == 429:
            return ProviderRateLimitError(msg, provider=self._provider_id, status_code=status_code)
        return ProviderUnavailableError(msg, provider=self._provider_id, status_code=status_code)

    def _classify_transport_error(self, exc: Exception) -> ProviderError:
        safe_url = sanitize_url(self._base_url)
        if isinstance(exc, httpx.TimeoutException):
            return ProviderTimeoutError(
                f"Timed out contacting {self._provider_id} at {safe_url}.",
                provider=self._provider_id,
            )
        return ProviderUnavailableError(
            f"Unable to reach {self._provider_id} at {safe_url}.",
            provider=self._provider_id,
        )

    def health_check(self) -> ProviderHealth:
        start = time.monotonic()
        if self._require_api_key and not self._api_key:
            return ProviderHealth(
                provider=self._provider_id,
                healthy=False,
                is_local=self._capabilities.is_local,
                model=self._model,
                error=f"API key not configured for '{self._provider_id}'.",
            )
        try:
            resp = self._get_client().get(f"{self._base_url}/models", headers=self._headers())
            latency = round((time.monotonic() - start) * 1000.0, 1)
            if resp.status_code != 200:
                err = self._classify_http_error(resp.status_code, resp.text)
                return ProviderHealth(
                    provider=self._provider_id,
                    healthy=False,
                    is_local=self._capabilities.is_local,
                    model=self._model,
                    latency_ms=latency,
                    error=str(err),
                )
            models: List[str] = []
            try:
                data = resp.json()
                for item in data.get("data", [])[:50]:
                    if isinstance(item, dict) and isinstance(item.get("id"), str):
                        models.append(item["id"])
            except Exception:
                pass
            return ProviderHealth(
                provider=self._provider_id,
                healthy=True,
                is_local=self._capabilities.is_local,
                model=self._model,
                latency_ms=latency,
                models=tuple(models),
            )
        except (httpx.HTTPError, httpx.StreamError) as exc:
            latency = round((time.monotonic() - start) * 1000.0, 1)
            err = self._classify_transport_error(exc)
            return ProviderHealth(
                provider=self._provider_id,
                healthy=False,
                is_local=self._capabilities.is_local,
                model=self._model,
                latency_ms=latency,
                error=str(err),
            )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self._ensure_configured()
        start = time.monotonic()
        payload = self._build_payload(request, stream=False)
        model = str(payload["model"])
        try:
            resp = self._get_client().post(
                f"{self._base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            )
        except (httpx.HTTPError, httpx.StreamError) as exc:
            raise self._classify_transport_error(exc) from exc

        if resp.status_code != 200:
            raise self._classify_http_error(resp.status_code, resp.text)

        try:
            data = resp.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise ProviderResponseError(
                f"Invalid JSON from {self._provider_id}.",
                provider=self._provider_id,
            ) from exc

        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ProviderResponseError(
                f"{self._provider_id} returned no completion choices.",
                provider=self._provider_id,
            )
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message") if isinstance(first.get("message"), dict) else {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ProviderResponseError(
                f"{self._provider_id} returned an empty response.",
                provider=self._provider_id,
            )

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        in_tok = usage.get("prompt_tokens")
        out_tok = usage.get("completion_tokens")
        prompt_tokens = in_tok if isinstance(in_tok, int) else estimate_tokens(request.as_prompt_text())
        completion_tokens = out_tok if isinstance(out_tok, int) else estimate_tokens(content)
        cost = (
            (prompt_tokens / 1000.0) * self._capabilities.cost_per_1k_input_usd
            + (completion_tokens / 1000.0) * self._capabilities.cost_per_1k_output_usd
        )
        return GenerationResponse(
            content=content,
            provider=self._provider_id,
            model=str(data.get("model") or model),
            is_local=self._capabilities.is_local,
            latency_ms=round((time.monotonic() - start) * 1000.0, 1),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=round(cost, 6),
            raw=data if isinstance(data, dict) else {},
        )

    def stream(self, request: GenerationRequest) -> Iterator[StreamChunk]:
        self._ensure_configured()
        start = time.monotonic()
        payload = self._build_payload(request, stream=True)
        model = str(payload["model"])
        first_token_ms: Optional[float] = None
        produced = False

        try:
            with self._get_client().stream(
                "POST",
                f"{self._base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as resp:
                if resp.status_code != 200:
                    body = resp.read().decode("utf-8", errors="replace")
                    raise self._classify_http_error(resp.status_code, body)
                for raw_line in resp.iter_lines():
                    line = raw_line.strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        if produced:
                            yield StreamChunk(
                                delta="",
                                done=True,
                                provider=self._provider_id,
                                model=model,
                                is_local=self._capabilities.is_local,
                                ttft_ms=first_token_ms,
                            )
                        return
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError as exc:
                        raise ProviderResponseError(
                            f"Malformed SSE JSON from {self._provider_id}.",
                            provider=self._provider_id,
                        ) from exc
                    choices = chunk.get("choices") if isinstance(chunk, dict) else None
                    if not isinstance(choices, list) or not choices:
                        continue
                    delta_obj = choices[0].get("delta") if isinstance(choices[0], dict) else {}
                    delta_text = delta_obj.get("content", "") if isinstance(delta_obj, dict) else ""
                    finish_reason = choices[0].get("finish_reason") if isinstance(choices[0], dict) else None
                    if not isinstance(delta_text, str):
                        delta_text = ""
                    if delta_text and first_token_ms is None:
                        first_token_ms = round((time.monotonic() - start) * 1000.0, 1)
                    if delta_text or finish_reason is not None:
                        produced = True
                        yield StreamChunk(
                            delta=delta_text,
                            done=finish_reason is not None,
                            provider=self._provider_id,
                            model=str(chunk.get("model") or model),
                            is_local=self._capabilities.is_local,
                            ttft_ms=first_token_ms,
                        )
        except ProviderError:
            raise
        except (httpx.HTTPError, httpx.StreamError) as exc:
            raise self._classify_transport_error(exc) from exc

        if not produced:
            raise ProviderResponseError(
                f"{self._provider_id} stream produced no output chunks.",
                provider=self._provider_id,
            )

    def close(self) -> None:
        if self._owns_client and self._client is not None and not self._client.is_closed:
            self._client.close()
