"""Google Gemini REST API provider adapter (secondary cloud provider for ULTRON)."""

from __future__ import annotations

import json
import os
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

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"


class GeminiProvider:
    """Thin ``httpx`` adapter for Gemini REST ``generateContent`` / SSE streaming.

    Passes the API key via the ``x-goog-api-key`` header so credentials never
    appear in URLs or logs.
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_GEMINI_BASE_URL,
        model: str = DEFAULT_GEMINI_MODEL,
        timeout: float = 30.0,
        client: Optional[httpx.Client] = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY")
        self._provider_id = "gemini"
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = resolved_key.strip() if isinstance(resolved_key, str) and resolved_key.strip() else None
        self._timeout = float(timeout)
        self._client = client
        self._owns_client = client is None
        self._capabilities = ProviderCapabilities(
            is_local=False,
            supports_streaming=True,
            supports_chat=True,
            supports_vision=True,
            supports_tool_calling=True,
            cost_per_1k_input_usd=0.0,
            cost_per_1k_output_usd=0.0,
        )

    def __repr__(self) -> str:
        return (
            f"GeminiProvider(base_url={sanitize_url(self._base_url)!r}, "
            f"model={self._model!r}, key_configured={self._api_key is not None})"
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
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["x-goog-api-key"] = self._api_key
        return headers

    def _ensure_configured(self) -> None:
        if not self._api_key:
            raise ProviderAuthError(
                "API key is not configured for provider 'gemini'.",
                provider=self._provider_id,
            )

    def _build_payload(self, request: GenerationRequest) -> Dict[str, Any]:
        contents: List[Dict[str, Any]] = []
        for msg in request.messages:
            role = "model" if msg.role == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg.content}]})
        payload: Dict[str, Any] = {"contents": contents}
        if request.system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": request.system_prompt}]}
        gen_cfg: Dict[str, Any] = {}
        if request.temperature is not None:
            gen_cfg["temperature"] = request.temperature
        if request.max_tokens is not None:
            gen_cfg["maxOutputTokens"] = request.max_tokens
        if gen_cfg:
            payload["generationConfig"] = gen_cfg
        return payload

    @staticmethod
    def _extract_text(data: Dict[str, Any]) -> str:
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            return ""
        content = candidates[0].get("content") if isinstance(candidates[0], dict) else None
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            return ""
        return "".join(p.get("text", "") for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str))

    def _classify_http_error(self, status_code: int, body: str) -> ProviderError:
        detail = " ".join(body.split())[:300]
        if self._api_key and self._api_key in detail:
            detail = detail.replace(self._api_key, "[REDACTED]")
        msg = f"gemini request failed [{status_code}]" + (f": {detail}" if detail else ".")
        if status_code in (401, 403):
            return ProviderAuthError(msg, provider=self._provider_id, status_code=status_code)
        if status_code == 429:
            return ProviderRateLimitError(msg, provider=self._provider_id, status_code=status_code)
        return ProviderUnavailableError(msg, provider=self._provider_id, status_code=status_code)

    def _classify_transport_error(self, exc: Exception) -> ProviderError:
        safe_url = sanitize_url(self._base_url)
        if isinstance(exc, httpx.TimeoutException):
            return ProviderTimeoutError(
                f"Timed out contacting gemini at {safe_url}.",
                provider=self._provider_id,
            )
        return ProviderUnavailableError(
            f"Unable to reach gemini at {safe_url}.",
            provider=self._provider_id,
        )

    def health_check(self) -> ProviderHealth:
        start = time.monotonic()
        if not self._api_key:
            return ProviderHealth(
                provider=self._provider_id,
                healthy=False,
                is_local=False,
                model=self._model,
                error="API key not configured for 'gemini'.",
            )
        try:
            resp = self._get_client().get(f"{self._base_url}/models", headers=self._headers())
            latency = round((time.monotonic() - start) * 1000.0, 1)
            if resp.status_code != 200:
                err = self._classify_http_error(resp.status_code, resp.text)
                return ProviderHealth(
                    provider=self._provider_id,
                    healthy=False,
                    is_local=False,
                    model=self._model,
                    latency_ms=latency,
                    error=str(err),
                )
            models: List[str] = []
            try:
                data = resp.json()
                for item in data.get("models", [])[:50]:
                    name = item.get("name", "")
                    if isinstance(name, str) and name:
                        models.append(name.removeprefix("models/"))
            except Exception:
                pass
            return ProviderHealth(
                provider=self._provider_id,
                healthy=True,
                is_local=False,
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
                is_local=False,
                model=self._model,
                latency_ms=latency,
                error=str(err),
            )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self._ensure_configured()
        start = time.monotonic()
        model = request.model or self._model
        payload = self._build_payload(request)
        url = f"{self._base_url}/models/{model}:generateContent"
        try:
            resp = self._get_client().post(url, headers=self._headers(), json=payload)
        except (httpx.HTTPError, httpx.StreamError) as exc:
            raise self._classify_transport_error(exc) from exc

        if resp.status_code != 200:
            raise self._classify_http_error(resp.status_code, resp.text)

        try:
            data = resp.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise ProviderResponseError("Invalid JSON from gemini.", provider=self._provider_id) from exc

        content = self._extract_text(data if isinstance(data, dict) else {})
        if not content.strip():
            raise ProviderResponseError("gemini returned an empty response.", provider=self._provider_id)

        usage = data.get("usageMetadata") if isinstance(data, dict) and isinstance(data.get("usageMetadata"), dict) else {}
        in_tok = usage.get("promptTokenCount")
        out_tok = usage.get("candidatesTokenCount")
        return GenerationResponse(
            content=content,
            provider=self._provider_id,
            model=model,
            is_local=False,
            latency_ms=round((time.monotonic() - start) * 1000.0, 1),
            prompt_tokens=in_tok if isinstance(in_tok, int) else estimate_tokens(request.as_prompt_text()),
            completion_tokens=out_tok if isinstance(out_tok, int) else estimate_tokens(content),
            estimated_cost_usd=0.0,
            raw=data if isinstance(data, dict) else {},
        )

    def stream(self, request: GenerationRequest) -> Iterator[StreamChunk]:
        self._ensure_configured()
        start = time.monotonic()
        model = request.model or self._model
        payload = self._build_payload(request)
        url = f"{self._base_url}/models/{model}:streamGenerateContent?alt=sse"
        first_token_ms: Optional[float] = None
        produced = False

        try:
            with self._get_client().stream("POST", url, headers=self._headers(), json=payload) as resp:
                if resp.status_code != 200:
                    body = resp.read().decode("utf-8", errors="replace")
                    raise self._classify_http_error(resp.status_code, body)
                for raw_line in resp.iter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError as exc:
                        raise ProviderResponseError(
                            "Malformed SSE JSON from gemini.",
                            provider=self._provider_id,
                        ) from exc
                    if not isinstance(chunk, dict):
                        continue
                    delta = self._extract_text(chunk)
                    candidates = chunk.get("candidates")
                    finish = (
                        candidates[0].get("finishReason")
                        if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict)
                        else None
                    )
                    if delta and first_token_ms is None:
                        first_token_ms = round((time.monotonic() - start) * 1000.0, 1)
                    if delta or finish:
                        produced = True
                        yield StreamChunk(
                            delta=delta,
                            done=bool(finish),
                            provider=self._provider_id,
                            model=model,
                            is_local=False,
                            ttft_ms=first_token_ms,
                        )
        except ProviderError:
            raise
        except (httpx.HTTPError, httpx.StreamError) as exc:
            raise self._classify_transport_error(exc) from exc

        if not produced:
            raise ProviderResponseError("gemini stream produced no output chunks.", provider=self._provider_id)

    def close(self) -> None:
        if self._owns_client and self._client is not None and not self._client.is_closed:
            self._client.close()
