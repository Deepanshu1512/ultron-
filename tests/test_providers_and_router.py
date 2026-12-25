"""Comprehensive unit and integration tests for Phase 1 — Hybrid AI Intelligence Engine."""

from __future__ import annotations

import json
from typing import Any, List

import httpx
import pytest

from brain.llm_manager import LLMConfig, LLMManager
from brain.providers.base import (
    ChatMessage,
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
    RoutingPolicy,
    StreamChunk,
    TaskKind,
)
from brain.providers.gemini import GeminiProvider
from brain.providers.ollama import OllamaProvider
from brain.providers.omniroute import OmniRouteProvider, is_loopback_url
from brain.providers.openrouter import OpenRouterProvider
from brain.router import ProviderRouter, build_provider_router
from config.settings import Settings
from core.events import EventKind, RuntimeEventBus
from core.orchestrator import Orchestrator
from core.permission_store import PermissionStore
from core.permissions import PermissionEngine
from core.execution_engine import ExecutionEngine
from memory.memory_manager import MemoryManager


def _mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


class _FakeProvider:
    def __init__(
        self,
        provider_id: str,
        *,
        is_local: bool,
        model: str = "test-model",
        supports_vision: bool = False,
        responses: List[Any] | None = None,
        stream_chunks: List[Any] | None = None,
        fail_mid_stream: bool = False,
    ) -> None:
        self._provider_id = provider_id
        self._model = model
        self._caps = ProviderCapabilities(is_local=is_local, supports_vision=supports_vision)
        self._responses = list(responses or [])
        self._stream_chunks = list(stream_chunks or [])
        self._fail_mid_stream = fail_mid_stream
        self.received_requests: List[GenerationRequest] = []
        self.calls = 0

    @property
    def provider_id(self) -> str:
        return self._provider_id

    @property
    def default_model(self) -> str:
        return self._model

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider=self._provider_id, healthy=True, is_local=self._caps.is_local, model=self._model)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.calls += 1
        self.received_requests.append(request)
        if self._responses:
            item = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
            if isinstance(item, Exception):
                raise item
            return GenerationResponse(
                content=str(item),
                provider=self._provider_id,
                model=request.model or self._model,
                is_local=self._caps.is_local,
                latency_ms=12.5,
                estimated_cost_usd=0.0 if self._caps.is_local else 0.002,
            )
        raise ProviderUnavailableError(f"{self._provider_id} down", provider=self._provider_id)

    def stream(self, request: GenerationRequest):
        self.calls += 1
        self.received_requests.append(request)
        if not self._stream_chunks:
            raise ProviderUnavailableError(f"{self._provider_id} stream down", provider=self._provider_id)
        for idx, item in enumerate(self._stream_chunks):
            if isinstance(item, Exception):
                raise item
            yield StreamChunk(
                delta=str(item),
                done=(idx == len(self._stream_chunks) - 1) and not self._fail_mid_stream,
                provider=self._provider_id,
                model=request.model or self._model,
                is_local=self._caps.is_local,
                ttft_ms=5.0,
            )
            if self._fail_mid_stream and idx == 0:
                raise ProviderTimeoutError("cut off mid-stream", provider=self._provider_id)

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# OllamaProvider tests
# ---------------------------------------------------------------------------
def test_ollama_provider_chat_stream_and_health():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5-coder:3b"}]})
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode())
            if body.get("stream"):
                ndjson = "\n".join([
                    json.dumps({"message": {"role": "assistant", "content": "Hello "}, "done": False}),
                    json.dumps({"message": {"role": "assistant", "content": "world"}, "done": True}),
                ])
                return httpx.Response(200, text=ndjson)
            assert body["messages"][0]["role"] == "system"
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": "Local reply"}, "prompt_eval_count": 10, "eval_count": 4},
            )
        return httpx.Response(404)

    client = _mock_client(handler)
    llm = LLMManager(config=LLMConfig(model="qwen2.5-coder:3b"), client=client)
    provider = OllamaProvider(llm, client=client)
    try:
        health = provider.health_check()
        assert health.healthy is True
        assert health.is_local is True

        req = GenerationRequest(messages=(ChatMessage(role="user", content="Hi"),), system_prompt="Be concise")
        resp = provider.generate(req)
        assert resp.content == "Local reply"
        assert resp.provider == "ollama"
        assert resp.is_local is True
        assert resp.estimated_cost_usd == 0.0

        chunks = list(provider.stream(req))
        assert "".join(c.delta for c in chunks) == "Hello world"
        assert chunks[-1].done is True
    finally:
        provider.close()
        llm.close()


# ---------------------------------------------------------------------------
# OpenRouterProvider tests
# ---------------------------------------------------------------------------
def test_openrouter_provider_generate_stream_and_error_redaction():
    fake_key = "sk-or-v1-testsecretkey1234567890"
    captured_headers = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content.decode())
            if body.get("stream"):
                sse = (
                    'data: {"model":"or-model","choices":[{"delta":{"content":"Hi "},"finish_reason":null}]}\n\n'
                    'data: {"model":"or-model","choices":[{"delta":{"content":"there"},"finish_reason":"stop"}]}\n\n'
                    'data: [DONE]\n\n'
                )
                return httpx.Response(200, text=sse)
            return httpx.Response(
                200,
                json={
                    "model": "or-model",
                    "choices": [{"message": {"content": "Cloud reply"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 5},
                },
            )
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "or-model"}]})
        return httpx.Response(404)

    provider = OpenRouterProvider(api_key=fake_key, client=_mock_client(handler))
    try:
        assert fake_key not in repr(provider)
        assert provider.health_check().healthy is True

        req = GenerationRequest(messages=(ChatMessage(role="user", content="Ping"),))
        resp = provider.generate(req)
        assert resp.content == "Cloud reply"
        assert resp.provider == "openrouter"
        assert resp.is_local is False
        assert captured_headers.get("authorization") == f"Bearer {fake_key}"
        assert "x-title" in captured_headers

        chunks = list(provider.stream(req))
        assert "".join(c.delta for c in chunks) == "Hi there"
    finally:
        provider.close()

    # Error responses must never leak API key and must classify 401/429 accurately.
    def err_401(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"Invalid key {fake_key}")

    p401 = OpenRouterProvider(api_key=fake_key, client=_mock_client(err_401))
    with pytest.raises(ProviderAuthError) as exc_info:
        p401.generate(GenerationRequest(messages=(ChatMessage(role="user", content="Hi"),)))
    assert fake_key not in str(exc_info.value)

    def err_429(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limited")

    p429 = OpenRouterProvider(api_key=fake_key, client=_mock_client(err_429))
    with pytest.raises(ProviderRateLimitError):
        p429.generate(GenerationRequest(messages=(ChatMessage(role="user", content="Hi"),)))

    # Missing key fails closed with ProviderAuthError.
    missing = OpenRouterProvider(api_key="")
    with pytest.raises(ProviderAuthError):
        missing.generate(GenerationRequest(messages=(ChatMessage(role="user", content="Hi"),)))


# ---------------------------------------------------------------------------
# GeminiProvider tests
# ---------------------------------------------------------------------------
def test_gemini_provider_uses_header_not_url_and_streams():
    fake_key = "AIzaTestKey12345678901234567890"
    seen_urls = []
    seen_headers = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_headers.update(dict(request.headers))
        if ":generateContent" in request.url.path:
            body = json.loads(request.content.decode())
            assert body["contents"][0]["role"] == "user"
            assert body["contents"][1]["role"] == "model"
            assert "systemInstruction" in body
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": "Gemini reply"}]}}],
                    "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 3},
                },
            )
        if ":streamGenerateContent" in request.url.path:
            sse = (
                'data: {"candidates":[{"content":{"parts":[{"text":"Gem "}]}}]}\n\n'
                'data: {"candidates":[{"content":{"parts":[{"text":"stream"}]},"finishReason":"STOP"}]}\n\n'
            )
            return httpx.Response(200, text=sse)
        return httpx.Response(404)

    provider = GeminiProvider(api_key=fake_key, client=_mock_client(handler))
    try:
        assert fake_key not in repr(provider)
        req = GenerationRequest(
            messages=(
                ChatMessage(role="user", content="First"),
                ChatMessage(role="assistant", content="Reply"),
                ChatMessage(role="user", content="Followup"),
            ),
            system_prompt="System note",
        )
        resp = provider.generate(req)
        assert resp.content == "Gemini reply"
        assert resp.provider == "gemini"
        assert seen_headers.get("x-goog-api-key") == fake_key
        assert all(fake_key not in u for u in seen_urls)

        chunks = list(provider.stream(req))
        assert "".join(c.delta for c in chunks) == "Gem stream"
        assert chunks[-1].done is True
    finally:
        provider.close()


# ---------------------------------------------------------------------------
# OmniRouteProvider loopback enforcement tests
# ---------------------------------------------------------------------------
def test_omniroute_enforces_loopback_only():
    assert is_loopback_url("http://127.0.0.1:20128/v1") is True
    assert is_loopback_url("http://localhost:20128/v1") is True
    assert is_loopback_url("http://[::1]:20128/v1") is True
    assert is_loopback_url("https://api.example.com/v1") is False
    assert is_loopback_url("http://192.168.1.10:20128/v1") is False

    with pytest.raises(ProviderError):
        OmniRouteProvider(base_url="https://remote.example.com/v1")

    p = OmniRouteProvider(base_url="http://127.0.0.1:20128/v1")
    # Upstream may be cloud free tier, so outbound redaction stays enabled.
    assert p.capabilities.is_local is False


# ---------------------------------------------------------------------------
# ProviderRouter tests (fallback, continuity, redaction, circuit breaker, policies)
# ---------------------------------------------------------------------------
def test_router_fallback_records_provenance_and_redacts_cloud_only():
    bus = RuntimeEventBus()
    events = []
    bus.subscribe(lambda ev: events.append(ev))

    cloud = _FakeProvider("openrouter", is_local=False, responses=[ProviderTimeoutError("slow", provider="openrouter")])
    local = _FakeProvider("ollama", is_local=True, responses=["Fallback local answer"])
    router = ProviderRouter([cloud, local], policy=RoutingPolicy.CLOUD_FIRST_LOCAL_FALLBACK, event_bus=bus)

    secret_text = "My token is sk-or-v1-1234567890abcdef1234567890 and otp: 654321"
    req = GenerationRequest(messages=(ChatMessage(role="user", content=secret_text),))
    resp = router.generate(req)

    # Cloud must receive redacted text; local Ollama keeps original text.
    assert "sk-or-v1-1234567890abcdef1234567890" not in cloud.received_requests[0].messages[0].content
    assert "654321" not in cloud.received_requests[0].messages[0].content
    assert "sk-or-v1-1234567890abcdef1234567890" in local.received_requests[0].messages[0].content

    assert resp.content == "Fallback local answer"
    assert resp.provider == "ollama"
    assert resp.fallback_from == "openrouter"
    assert resp.attempts == (("openrouter", "ProviderTimeoutError"), ("ollama", "ok"))

    snap = router.get_telemetry_snapshot()
    assert snap.total_calls == 1
    assert snap.fallback_count == 1
    assert snap.local_calls == 1
    assert any(ev.kind == EventKind.PROVIDER_CALL and ev.payload["fallback_from"] == "openrouter" for ev in events)


def test_router_circuit_breaker_opens_and_recovers_after_cooldown():
    now = [100.0]
    cloud = _FakeProvider(
        "openrouter",
        is_local=False,
        responses=[
            ProviderUnavailableError("500", provider="openrouter"),
            ProviderUnavailableError("500", provider="openrouter"),
            "Recovered cloud",
        ],
    )
    local = _FakeProvider("ollama", is_local=True, responses=["Local"])
    router = ProviderRouter(
        [cloud, local],
        policy=RoutingPolicy.CLOUD_FIRST_LOCAL_FALLBACK,
        failure_threshold=2,
        cooldown_seconds=30.0,
        clock=lambda: now[0],
    )
    req = GenerationRequest(messages=(ChatMessage(role="user", content="hi"),))

    assert router.generate(req).provider == "ollama"
    assert router.generate(req).provider == "ollama"
    assert cloud.calls == 2

    # Circuit is now OPEN — cloud must be skipped immediately without another call.
    r3 = router.generate(req)
    assert r3.provider == "ollama"
    assert cloud.calls == 2
    assert ("openrouter", "circuit_open") in r3.attempts

    # After cooldown expires, half_open probe succeeds and closes circuit.
    now[0] = 135.0
    r4 = router.generate(req)
    assert r4.provider == "openrouter"
    assert r4.content == "Recovered cloud"
    assert cloud.calls == 3


def test_router_local_only_and_task_routed_policies():
    cloud = _FakeProvider("openrouter", is_local=False, responses=["Cloud"])
    local = _FakeProvider("ollama", is_local=True, responses=["Local"])

    router_local = ProviderRouter([cloud, local], policy=RoutingPolicy.LOCAL_ONLY)
    r = router_local.generate(GenerationRequest(messages=(ChatMessage(role="user", content="hi"),)))
    assert r.provider == "ollama"
    assert cloud.calls == 0

    router_task = ProviderRouter([cloud, local], policy=RoutingPolicy.TASK_ROUTED)
    r_fast = router_task.generate(GenerationRequest(messages=(ChatMessage(role="user", content="hi"),), task_kind=TaskKind.CHAT_FAST))
    r_code = router_task.generate(GenerationRequest(messages=(ChatMessage(role="user", content="code"),), task_kind=TaskKind.CODING))
    assert r_fast.provider == "ollama"
    assert r_code.provider == "openrouter"


def test_router_stream_fallback_before_first_token_and_no_mid_stream_stitching():
    bad_cloud = _FakeProvider("openrouter", is_local=False, stream_chunks=[])
    good_local = _FakeProvider("ollama", is_local=True, stream_chunks=["Hello ", "local!"])
    router = ProviderRouter([bad_cloud, good_local], policy=RoutingPolicy.CLOUD_FIRST_LOCAL_FALLBACK)

    chunks = list(router.stream(GenerationRequest(messages=(ChatMessage(role="user", content="hi"),))))
    assert "".join(c.delta for c in chunks) == "Hello local!"
    assert chunks[0].provider == "ollama"
    assert chunks[0].fallback_from == "openrouter"

    mid_fail = _FakeProvider("openrouter", is_local=False, stream_chunks=["Partial "], fail_mid_stream=True)
    router2 = ProviderRouter([mid_fail, good_local], policy=RoutingPolicy.CLOUD_FIRST_LOCAL_FALLBACK)
    collected = []
    with pytest.raises(ProviderTimeoutError):
        for chunk in router2.stream(GenerationRequest(messages=(ChatMessage(role="user", content="hi"),))):
            collected.append(chunk.delta)
    assert collected == ["Partial "]


def test_router_all_providers_fail_raises_without_fabricating_reply():
    bad1 = _FakeProvider("openrouter", is_local=False, responses=[ProviderRateLimitError("429", provider="openrouter")])
    bad2 = _FakeProvider("ollama", is_local=True, responses=[ProviderUnavailableError("down", provider="ollama")])
    router = ProviderRouter([bad1, bad2])
    with pytest.raises(ProviderUnavailableError) as exc_info:
        router.generate(GenerationRequest(messages=(ChatMessage(role="user", content="hi"),)))
    assert "openrouter" in str(exc_info.value)
    assert "ollama" in str(exc_info.value)


def test_build_provider_router_offline_default_registers_ollama_only(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    s = Settings(omniroute_enabled=False)
    llm = LLMManager(config=LLMConfig(model=s.ollama_model))
    router = build_provider_router(s, llm)
    try:
        assert router.provider_ids == ("ollama",)
    finally:
        router.close()
        llm.close()


# ---------------------------------------------------------------------------
# Orchestrator integration: provenance + continuity + streaming
# ---------------------------------------------------------------------------
def test_orchestrator_provider_switch_continuity_and_streaming(tmp_path):
    cloud = _FakeProvider("openrouter", is_local=False, responses=["I remember you love Python."])
    local = _FakeProvider("ollama", is_local=True, responses=["Still here on Ollama."], stream_chunks=["Stream ", "complete."])
    # Fail cloud on turn 2 to verify turn 1 context carries seamlessly to Ollama.
    router = ProviderRouter([cloud, local], policy=RoutingPolicy.CLOUD_FIRST_LOCAL_FALLBACK)

    db_path = tmp_path / "orch_p1.db"
    perm = PermissionEngine(store=PermissionStore(db_path=db_path))
    mem = MemoryManager(db_path=db_path)
    orch = Orchestrator(
        execution_engine=ExecutionEngine(permission_engine=perm),
        memory_manager=mem,
        provider_router=router,
    )
    try:
        turn1 = orch.process_input("I love Python.")
        assert turn1["status"] == "COMPLETED"
        assert turn1["result"]["provider_meta"]["provider"] == "openrouter"

        # Now fail cloud so turn 2 falls back to local Ollama.
        cloud._responses = [ProviderTimeoutError("offline", provider="openrouter")]
        turn2 = orch.process_input("What did I just say?")
        assert turn2["status"] == "COMPLETED"
        assert turn2["result"]["provider_meta"]["provider"] == "ollama"
        assert turn2["result"]["provider_meta"]["fallback_from"] == "openrouter"

        # Ollama received turn 1's user + assistant messages intact.
        sent_contents = [m.content for m in local.received_requests[0].messages]
        assert "I love Python." in sent_contents
        assert "I remember you love Python." in sent_contents

        # Streaming turn commits reply and metadata cleanly.
        events = list(orch.process_input_stream("Give me a streamed reply"))
        chunks = [ev["delta"] for ev in events if ev["type"] == "chunk"]
        done = [ev for ev in events if ev["type"] == "done"]
        assert "".join(chunks) == "Stream complete."
        assert len(done) == 1
        assert done[0]["result"]["provider_meta"]["provider"] == "ollama"
    finally:
        router.close()
        mem.close()
        perm.close()
