"""brain/llm_manager.py

Thin wrapper around the local Ollama REST API.

Synchronous generation posts to ``/api/generate`` with ``stream`` set to false.
Streaming generation uses ``httpx.AsyncClient.stream()`` and sets ``stream`` to true.
Generation options stay in the Ollama ``options`` object. System prompt, temperature,
and ``max_tokens`` (sent as ``num_predict``) are preserved.

Transport failures and non-200 responses are raised as ``LLMError``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Dict, List, Optional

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
    temperature: Sampling temperature (0‑2, default ``0.7``).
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

    Synchronous generation uses ``httpx.Client``. Streaming uses
    ``httpx.AsyncClient.stream()``. Clients are created lazily and only when
    that side of the API is used. Injected clients are not closed by this
    manager; clients created here are closed by :meth:`close` and :meth:`aclose`.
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
        # Store the most recent request payload for debugging.
        self._last_request_json: Optional[Dict[str, Any]] = None

    # -------------------------------------------------------------------
    # Internal helpers
    # -------------------------------------------------------------------
    def _url(self, path: str) -> str:
        return f"{self._config.base_url}{path}"

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self._config.timeout)
        return self._client

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(timeout=self._config.timeout)
        return self._async_client

    def _transport_error(self, exc: httpx.RequestError) -> LLMError:
        if isinstance(exc, httpx.TimeoutException):
            message = f"Timed out contacting Ollama at {self._config.base_url}."
        else:
            message = f"Unable to reach Ollama at {self._config.base_url}."
        return LLMError(message)

    def _http_error(self, status_code: int, body: str) -> LLMError:
        detail = body.strip()
        if detail:
            return LLMError(f"Ollama request failed [{status_code}]: {detail}")
        return LLMError(f"Ollama request failed [{status_code}].")

    def _request_sync(self, method: str, path: str, *, json_body: Optional[Dict[str, Any]] = None) -> httpx.Response:
        try:
            resp = self._get_client().request(method, self._url(path), json=json_body)
        except httpx.RequestError as exc:
            raise self._transport_error(exc) from exc
        if resp.status_code != 200:
            raise self._http_error(resp.status_code, resp.text)
        self._last_request_json = json_body if json_body is not None else None
        return resp

    def _decode_json_object(self, resp: httpx.Response, *, what: str) -> Dict[str, Any]:
        try:
            data = resp.json()
        except json.JSONDecodeError as exc:
            raise LLMError(f"Invalid JSON received from Ollama {what}.") from exc
        if not isinstance(data, dict):
            raise LLMError(f"Ollama {what} returned an unexpected response.")
        return data

    def _ensure_model_exists(self, name: str) -> None:
        if not self.model_exists(name):
            raise LLMError(f"Requested model '{name}' is not installed on Ollama.")

    # -------------------------------------------------------------------
    # Payload construction – respects Ollama's official schema.
    # -------------------------------------------------------------------
    def _build_payload(self, prompt: str, **overrides: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self._config.model,
            "prompt": prompt,
        }
        # System prompt – separate field.
        if self._config.system_prompt:
            payload["system"] = self._config.system_prompt
        # Options sub‑object.
        options: Dict[str, Any] = {
            "temperature": self._config.temperature,
        }
        if self._config.max_tokens is not None:
            options["num_predict"] = self._config.max_tokens
        # Apply overrides – we allow both direct ``options`` dict or high‑level keys.
        if "options" in overrides:
            options.update(overrides.pop("options"))
        if "temperature" in overrides:
            options["temperature"] = overrides.pop("temperature")
        if "max_tokens" in overrides:
            options["num_predict"] = overrides.pop("max_tokens")
        if options:
            payload["options"] = options
        # Any remaining keys are added verbatim (e.g., ``system`` override).
        payload.update(overrides)
        return payload

    # -------------------------------------------------------------------
    # Public API – connection / model management
    # -------------------------------------------------------------------
    def check_connection(self) -> bool:
        """Ping the server – returns ``True`` if reachable.

        The implementation performs a simple ``GET /api/tags`` request.
        Connection and HTTP failures raise ``LLMError``.
        """
        self._request_sync("GET", "/api/tags")
        return True

    def list_models(self) -> List[str]:
        resp = self._request_sync("GET", "/api/tags")
        data = self._decode_json_object(resp, what="while listing models")
        models = data.get("models", [])
        if not isinstance(models, list):
            raise LLMError("Ollama model list has an unexpected format.")
        names: List[str] = []
        for item in models:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                names.append(item["name"])
        return names

    def model_exists(self, name: str) -> bool:
        return name in self.list_models()

    def set_model(self, name: str) -> None:
        self._ensure_model_exists(name)
        self._config.model = name

    # -------------------------------------------------------------------
    # Generation – synchronous
    # -------------------------------------------------------------------
    def generate(self, prompt: str, **overrides: Any) -> LLMResult:
        """Generate a complete response synchronously.

        Returns an :class:`LLMResult`.  ``overrides`` may contain any valid Ollama fields;
        special handling is provided for ``temperature`` and ``max_tokens``.
        The Ollama ``stream`` flag is always false for this call.
        """
        self._ensure_model_exists(self._config.model)
        payload = self._build_payload(prompt, **overrides)
        payload["stream"] = False
        resp = self._request_sync("POST", "/api/generate", json_body=payload)
        data = self._decode_json_object(resp, what="generate endpoint")
        response = data.get("response")
        if not isinstance(response, str):
            raise LLMError("Ollama generate response missing required 'response' field.")
        status = "ok" if data.get("done", False) else "incomplete"
        return LLMResult(response=response, status=status, raw=data)

    # -------------------------------------------------------------------
    # Generation – asynchronous streaming
    # -------------------------------------------------------------------
    async def generate_stream(self, prompt: str, **overrides: Any) -> AsyncGenerator[LLMStreamChunk, None]:
        """Asynchronously stream generation chunks.

        Each yielded :class:`LLMStreamChunk` contains the partial ``response`` string and a ``done`` flag.
        The response body is consumed inside ``AsyncClient.stream()``, which closes it when
        iteration finishes or the generator is closed.
        """
        self._ensure_model_exists(self._config.model)
        payload = self._build_payload(prompt, **overrides)
        payload["stream"] = True
        self._last_request_json = payload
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
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise LLMError("Malformed JSON chunk received during streaming.") from exc
                    if not isinstance(chunk, dict) or not isinstance(chunk.get("response"), str):
                        raise LLMError("Streaming chunk missing required 'response' field.")
                    produced = True
                    yield LLMStreamChunk(
                        response=chunk["response"],
                        done=bool(chunk.get("done", False)),
                        raw=chunk,
                    )
        except LLMError:
            raise
        except httpx.RequestError as exc:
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
