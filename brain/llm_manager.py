"""brain/llm_manager.py

Thin wrapper around the local Ollama REST API.

Synchronous operations use ``httpx.Client`` and asynchronous streaming uses
``httpx.AsyncClient.stream()``. Generation options stay in the Ollama
``options`` object while preserving supported caller overrides.

Transport, HTTP, and response-decoding failures are raised as ``LLMError``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit, urlunsplit

import httpx


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class LLMError(RuntimeError):
    """Unified exception type for all LLMManager errors."""


# ---------------------------------------------------------------------------
# Configuration & result containers
# ---------------------------------------------------------------------------
@dataclass
class LLMConfig:
    """Configuration for the Ollama connection.

    Attributes
    ----------
    base_url: Base URL of the Ollama API (default ``http://localhost:11434``).
    model: Default model name to use.
    timeout: Request timeout in seconds.
    temperature: Sampling temperature (0-2, default ``0.7``).
    max_tokens: Optional upper bound on the number of generated tokens.
    system_prompt: Optional system prompt that Ollama will prepend to every request.
    """

    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5-coder:3b"
    timeout: float = 30.0
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    system_prompt: Optional[str] = None


@dataclass
class LLMResult:
    """Result of a synchronous generation request."""

    response: str
    status: str
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMStreamChunk:
    """Chunk yielded by :meth:`generate_stream`."""

    response: str
    done: bool
    raw: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Core manager class
# ---------------------------------------------------------------------------
class LLMManager:
    """Manage communication with a local Ollama server.

    Synchronous operations use ``httpx.Client``. Asynchronous streaming uses
    ``httpx.AsyncClient.stream()``. Clients are created lazily and only when
    that side of the API is used. Externally injected clients are never closed
    by this manager; owned clients are closed by :meth:`close` and
    :meth:`aclose`.
    """

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        client: Optional[httpx.Client] = None,
        async_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._config: LLMConfig = config or LLMConfig()
        self._client: Optional[httpx.Client] = client
        self._async_client: Optional[httpx.AsyncClient] = async_client
        self._owns_client: bool = client is None
        self._owns_async_client: bool = async_client is None

    # -------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------
    def _url(self, path: str) -> str:
        return f"{self._config.base_url.rstrip('/')}{path}"

    def _safe_base_url(self) -> str:
        """Return base_url without embedded credentials or query strings."""
        parts = urlsplit(self._config.base_url)
        if not parts.scheme or not parts.netloc:
            return self._config.base_url
        hostname = parts.hostname or ""
        if ":" in hostname and not hostname.startswith("["):
            hostname = f"[{hostname}]"
        netloc = f"{hostname}:{parts.port}" if parts.port is not None else hostname
        path = parts.path.rstrip("/")
        return urlunsplit((parts.scheme, netloc, path, "", ""))

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self._config.timeout)
        return self._client

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(timeout=self._config.timeout)
        return self._async_client

    def _transport_error(self, exc: Exception) -> LLMError:
        safe_url = self._safe_base_url()
        if isinstance(exc, httpx.TimeoutException):
            message = f"Timed out contacting Ollama at {safe_url}."
        elif isinstance(exc, httpx.RequestError):
            message = f"Unable to reach Ollama at {safe_url}."
        else:
            message = f"Ollama stream failed while communicating with {safe_url}."
        return LLMError(message)

    def _http_error(self, status_code: int, body: str) -> LLMError:
        detail = " ".join(body.split())[:500]
        if detail:
            return LLMError(f"Ollama request failed [{status_code}]: {detail}")
        return LLMError(f"Ollama request failed [{status_code}].")

    def _request_sync(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> httpx.Response:
        try:
            resp = self._get_client().request(method, self._url(path), json=json_body)
        except (httpx.HTTPError, httpx.StreamError) as exc:
            raise self._transport_error(exc) from exc
        if resp.status_code != 200:
            raise self._http_error(resp.status_code, resp.text)
        return resp

    async def _request_async(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> httpx.Response:
        try:
            resp = await self._get_async_client().request(method, self._url(path), json=json_body)
        except (httpx.HTTPError, httpx.StreamError) as exc:
            raise self._transport_error(exc) from exc
        if resp.status_code != 200:
            raise self._http_error(resp.status_code, resp.text)
        return resp

    def _decode_json_object(self, resp: httpx.Response, *, what: str) -> Dict[str, Any]:
        try:
            data = resp.json()
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            raise LLMError(f"Invalid JSON received from Ollama {what}.") from exc
        if not isinstance(data, dict):
            raise LLMError(f"Ollama {what} returned an unexpected response.")
        return data

    @staticmethod
    def _extract_model_names(data: Dict[str, Any]) -> List[str]:
        if "models" not in data or not isinstance(data["models"], list):
            raise LLMError("Ollama model list has an unexpected format.")
        names: List[str] = []
        for item in data["models"]:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                raise LLMError("Ollama model list has an unexpected format.")
            names.append(item["name"])
        return names

    def _ensure_model_exists(self, name: str) -> None:
        if not self.model_exists(name):
            raise LLMError(f"Requested model '{name}' is not installed on Ollama.")

    async def _aensure_model_exists(self, name: str) -> None:
        resp = await self._request_async("GET", "/api/tags")
        data = self._decode_json_object(resp, what="while listing models")
        if name not in self._extract_model_names(data):
            raise LLMError(f"Requested model '{name}' is not installed on Ollama.")

    @staticmethod
    def _parse_stream_chunk(line: str) -> LLMStreamChunk:
        try:
            chunk = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LLMError("Malformed JSON chunk received during streaming.") from exc
        if not isinstance(chunk, dict):
            raise LLMError("Streaming chunk has an unexpected format.")
        response = chunk.get("response")
        if not isinstance(response, str):
            raise LLMError("Streaming chunk missing required 'response' field.")
        done = chunk.get("done", False)
        if not isinstance(done, bool):
            raise LLMError("Streaming chunk has invalid 'done' field.")
        return LLMStreamChunk(response=response, done=done, raw=chunk)

    # -------------------------------------------------------------------
    # Payload construction - respects Ollama's official schema.
    # -------------------------------------------------------------------
    def _build_payload(self, prompt: str, **overrides: Any) -> Dict[str, Any]:
        if not isinstance(prompt, str):
            raise LLMError("Prompt must be a string.")

        remaining = dict(overrides)
        model = remaining.pop("model", self._config.model)
        if not isinstance(model, str) or not model.strip():
            raise LLMError("Model name must be a non-empty string.")

        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
        }

        if "system" in remaining:
            system_override = remaining.pop("system")
            if system_override is not None:
                if not isinstance(system_override, str):
                    raise LLMError("'system' override must be a string or None.")
                if system_override:
                    payload["system"] = system_override
        elif self._config.system_prompt:
            payload["system"] = self._config.system_prompt

        options: Dict[str, Any] = {}
        if self._config.temperature is not None:
            options["temperature"] = self._config.temperature
        if self._config.max_tokens is not None:
            options["num_predict"] = self._config.max_tokens

        if "options" in remaining:
            options_override = remaining.pop("options")
            if options_override is not None:
                if not isinstance(options_override, Mapping):
                    raise LLMError("'options' override must be a mapping.")
                for key, value in options_override.items():
                    if not isinstance(key, str) or not key:
                        raise LLMError("Option keys must be non-empty strings.")
                    if value is None:
                        options.pop(key, None)
                    else:
                        options[key] = value

        if "temperature" in remaining:
            temperature_override = remaining.pop("temperature")
            if temperature_override is None:
                options.pop("temperature", None)
            else:
                options["temperature"] = temperature_override

        if "max_tokens" in remaining:
            max_tokens_override = remaining.pop("max_tokens")
            if max_tokens_override is None:
                options.pop("num_predict", None)
            else:
                options["num_predict"] = max_tokens_override

        if options:
            payload["options"] = options

        payload.update(remaining)
        return payload

    # -------------------------------------------------------------------
    # Public API - connection / model management
    # -------------------------------------------------------------------
    def check_connection(self) -> bool:
        """Ping the server - returns ``True`` if reachable.

        Performs ``GET /api/tags``. Connection and HTTP failures raise ``LLMError``.
        """
        self._request_sync("GET", "/api/tags")
        return True

    def list_models(self) -> List[str]:
        resp = self._request_sync("GET", "/api/tags")
        data = self._decode_json_object(resp, what="while listing models")
        return self._extract_model_names(data)

    def model_exists(self, name: str) -> bool:
        return name in self.list_models()

    def set_model(self, name: str) -> None:
        self._ensure_model_exists(name)
        self._config.model = name

    # -------------------------------------------------------------------
    # Generation - synchronous
    # -------------------------------------------------------------------
    def generate(self, prompt: str, **overrides: Any) -> LLMResult:
        """Generate a complete response synchronously.

        Returns an :class:`LLMResult`. ``overrides`` may contain valid Ollama fields;
        special handling is provided for ``temperature``, ``max_tokens``, and ``options``.
        The Ollama ``stream`` flag is always false for this call.
        """
        payload = self._build_payload(prompt, **overrides)
        payload["stream"] = False
        self._ensure_model_exists(payload["model"])
        resp = self._request_sync("POST", "/api/generate", json_body=payload)
        data = self._decode_json_object(resp, what="generate endpoint")
        response = data.get("response")
        if not isinstance(response, str):
            raise LLMError("Ollama generate response missing required 'response' field.")
        done = data.get("done", False)
        if not isinstance(done, bool):
            raise LLMError("Ollama generate response has invalid 'done' field.")
        status = "ok" if done else "incomplete"
        return LLMResult(response=response, status=status, raw=data)

    # -------------------------------------------------------------------
    # Generation - asynchronous streaming
    # -------------------------------------------------------------------
    async def generate_stream(self, prompt: str, **overrides: Any) -> AsyncGenerator[LLMStreamChunk, None]:
        """Asynchronously stream generation chunks.

        Each yielded :class:`LLMStreamChunk` contains the partial ``response`` string
        and a ``done`` flag. The response body is consumed inside
        ``AsyncClient.stream()``, which closes it when iteration finishes or the
        generator is closed.
        """
        payload = self._build_payload(prompt, **overrides)
        payload["stream"] = True
        await self._aensure_model_exists(payload["model"])
        produced = False
        try:
            async with self._get_async_client().stream(
                "POST",
                self._url("/api/generate"),
                json=payload,
            ) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise self._http_error(resp.status_code, body)
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    yield self._parse_stream_chunk(line)
                    produced = True
        except LLMError:
            raise
        except (httpx.HTTPError, httpx.StreamError, UnicodeDecodeError) as exc:
            raise self._transport_error(exc) from exc
        if not produced:
            raise LLMError("Ollama streaming response contained no chunks.")

    # -------------------------------------------------------------------
    # Accessors / cleanup
    # -------------------------------------------------------------------
    @property
    def config(self) -> LLMConfig:
        return self._config

    def close(self) -> None:
        """Close the synchronous client if this manager created it.

        Injected clients are left open. This method does not touch the event loop.
        Call :meth:`aclose` to close an async client created by this manager.
        """
        client = self._client
        if self._owns_client and client is not None and not client.is_closed:
            client.close()

    async def aclose(self) -> None:
        """Close owned synchronous and asynchronous clients.

        Injected clients are left open. Safe to call more than once.
        """
        self.close()
        async_client = self._async_client
        if self._owns_async_client and async_client is not None and not async_client.is_closed:
            await async_client.aclose()

    def __enter__(self) -> LLMManager:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    async def __aenter__(self) -> LLMManager:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()
