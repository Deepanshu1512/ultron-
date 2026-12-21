"""Local Ollama provider adapter wrapping existing :class:`brain.llm_manager.LLMManager`."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Iterator, List, Optional

import httpx

from brain.llm_manager import LLMError, LLMManager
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


class OllamaProvider:
    """Local offline-capable Ollama provider using ``/api/chat`` (sync & streaming)."""

    def __init__(
        self,
        llm_manager: LLMManager,
        *,
        provider_id: str = "ollama",
        client: Optional[httpx.Client] = None,
        supports_vision: bool = False,
    ) -> None:
        self._llm = llm_manager
        self._provider_id = provider_id
        self._client = client
        self._owns_client = client is None
        self._capabilities = ProviderCapabilities(
            is_local=True,
            supports_streaming=True,
            supports_chat=True,
            supports_vision=supports_vision,
            supports_tool_calling=False,
            cost_per_1k_input_usd=0.0,
            cost_per_1k_output_usd=0.0,
        )

    @property
    def provider_id(self) -> str:
        return self._provider_id

    @property
    def default_model(self) -> str:
        return self._llm.config.model

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    @property
    def llm_manager(self) -> LLMManager:
        return self._llm

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self._llm.config.timeout)
        return self._client

    def _url(self, path: str) -> str:
        return f"{self._llm.config.base_url.rstrip('/')}{path}"

    def _build_chat_payload(self, request: GenerationRequest, *, stream: bool) -> Dict[str, Any]:
        model = request.model or self._llm.config.model
        messages: List[Dict[str, str]] = []
        system = request.system_prompt if request.system_prompt is not None else self._llm.config.system_prompt
        if system:
            messages.append({"role": "system", "content": system})
        for msg in request.messages:
            messages.append(msg.to_dict())

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }
        options: Dict[str, Any] = {}
        temp = request.temperature if request.temperature is not None else self._llm.config.temperature
        if temp is not None:
            options["temperature"] = temp
        max_tokens = request.max_tokens if request.max_tokens is not None else self._llm.config.max_tokens
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if options:
            payload["options"] = options
        return payload

    def _classify_http_error(self, status_code: int, body: str) -> ProviderError:
        detail = " ".join(body.split())[:300]
        msg = f"Ollama request failed [{status_code}]" + (f": {detail}" if detail else ".")
        if status_code in (401, 403):
            return ProviderAuthError(msg, provider=self._provider_id, status_code=status_code)
        if status_code == 429:
            return ProviderRateLimitError(msg, provider=self._provider_id, status_code=status_code)
        return ProviderUnavailableError(msg, provider=self._provider_id, status_code=status_code)

    def _classify_exc(self, exc: Exception) -> ProviderError:
        safe_url = sanitize_url(self._llm.config.base_url)
        if isinstance(exc, httpx.TimeoutException):
            return ProviderTimeoutError(
                f"Timed out contacting Ollama at {safe_url}.",
                provider=self._provider_id,
            )
        if isinstance(exc, httpx.RequestError):
            return ProviderUnavailableError(
                f"Unable to reach Ollama at {safe_url}.",
                provider=self._provider_id,
            )
        if isinstance(exc, LLMError):
            text = str(exc).lower()
            if "timed out" in text:
                return ProviderTimeoutError(str(exc), provider=self._provider_id)
            if "unable to reach" in text or "not installed" in text:
                return ProviderUnavailableError(str(exc), provider=self._provider_id)
            return ProviderResponseError(str(exc), provider=self._provider_id)
        return ProviderResponseError("Ollama request failed unexpectedly.", provider=self._provider_id)

    def health_check(self) -> ProviderHealth:
        start = time.monotonic()
        try:
            models = self._llm.list_models()
            latency = (time.monotonic() - start) * 1000.0
            installed = self.default_model in models
            return ProviderHealth(
                provider=self._provider_id,
                healthy=installed,
                is_local=True,
                model=self.default_model,
                latency_ms=round(latency, 1),
                error=None if installed else f"Model '{self.default_model}' is not installed on Ollama.",
                models=tuple(models),
            )
        except Exception as exc:
            latency = (time.monotonic() - start) * 1000.0
            err = self._classify_exc(exc)
            return ProviderHealth(
                provider=self._provider_id,
                healthy=False,
                is_local=True,
                model=self.default_model,
                latency_ms=round(latency, 1),
                error=str(err),
            )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        start = time.monotonic()
        payload = self._build_chat_payload(request, stream=False)
        model = str(payload["model"])
        try:
            resp = self._get_client().post(self._url("/api/chat"), json=payload)
        except (httpx.HTTPError, httpx.StreamError) as exc:
            raise self._classify_exc(exc) from exc

        if resp.status_code != 200:
            raise self._classify_http_error(resp.status_code, resp.text)

        try:
            data = resp.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise ProviderResponseError("Invalid JSON from Ollama /api/chat.", provider=self._provider_id) from exc

        msg = data.get("message") if isinstance(data, dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ProviderResponseError("Ollama returned an empty response.", provider=self._provider_id)

        latency_ms = round((time.monotonic() - start) * 1000.0, 1)
        prompt_tokens = data.get("prompt_eval_count")
        completion_tokens = data.get("eval_count")
        return GenerationResponse(
            content=content,
            provider=self._provider_id,
            model=model,
            is_local=True,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else estimate_tokens(request.as_prompt_text()),
            completion_tokens=completion_tokens if isinstance(completion_tokens, int) else estimate_tokens(content),
            estimated_cost_usd=0.0,
            raw=data if isinstance(data, dict) else {},
        )

    def stream(self, request: GenerationRequest) -> Iterator[StreamChunk]:
        start = time.monotonic()
        payload = self._build_chat_payload(request, stream=True)
        model = str(payload["model"])
        first_token_ms: Optional[float] = None
        produced = False
        try:
            with self._get_client().stream("POST", self._url("/api/chat"), json=payload) as resp:
                if resp.status_code != 200:
                    body = resp.read().decode("utf-8", errors="replace")
                    raise self._classify_http_error(resp.status_code, body)
                for line in resp.iter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ProviderResponseError(
                            "Malformed JSON chunk from Ollama stream.",
                            provider=self._provider_id,
                        ) from exc
                    if not isinstance(chunk, dict):
                        raise ProviderResponseError(
                            "Unexpected Ollama stream chunk format.",
                            provider=self._provider_id,
                        )
                    msg = chunk.get("message") or {}
                    delta = msg.get("content", "") if isinstance(msg, dict) else ""
                    if not isinstance(delta, str):
                        delta = ""
                    done = bool(chunk.get("done", False))
                    if delta and first_token_ms is None:
                        first_token_ms = round((time.monotonic() - start) * 1000.0, 1)
                    if delta or done:
                        produced = True
                        yield StreamChunk(
                            delta=delta,
                            done=done,
                            provider=self._provider_id,
                            model=model,
                            is_local=True,
                            ttft_ms=first_token_ms,
                        )
        except ProviderError:
            raise
        except (httpx.HTTPError, httpx.StreamError) as exc:
            raise self._classify_exc(exc) from exc

        if not produced:
            raise ProviderResponseError("Ollama stream contained no chunks.", provider=self._provider_id)

    def close(self) -> None:
        if self._owns_client and self._client is not None and not self._client.is_closed:
            self._client.close()
