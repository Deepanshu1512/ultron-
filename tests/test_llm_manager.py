import json
from typing import AsyncIterator, List

import httpx
import pytest

from brain.llm_manager import LLMConfig, LLMError, LLMManager, LLMResult, LLMStreamChunk


class AsyncChunkStream(httpx.AsyncByteStream):
    """HTTPX-compatible async byte stream that tracks resource cleanup."""

    def __init__(self, chunks: List[bytes], *, error_after: int | None = None, exc: Exception | None = None) -> None:
        self._chunks = chunks
        self._error_after = error_after
        self._exc = exc
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for index, chunk in enumerate(self._chunks):
            if self._error_after is not None and index >= self._error_after and self._exc is not None:
                raise self._exc
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


def _json_body(request: httpx.Request) -> dict:
    return json.loads(request.content.decode())


def make_sync_client(handler):
    """Build a sync client whose MockTransport records requests in a local list."""
    captured: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return handler(request)

    client = httpx.Client(transport=httpx.MockTransport(wrapped), timeout=10.0)
    return client, captured


def make_async_client(handler):
    """Build an async client whose MockTransport records requests in a local list."""
    captured: list[httpx.Request] = []

    async def wrapped(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return handler(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(wrapped), timeout=10.0)
    return client, captured


def _tags_response(*names: str) -> httpx.Response:
    return httpx.Response(200, json={"models": [{"name": name} for name in names]})


def _route_tags_and_generate(model: str, generate_response: httpx.Response):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response(model)
        if request.url.path == "/api/generate":
            return generate_response
        raise AssertionError(f"Unexpected request {request.method} {request.url.path}")

    return handler


def test_check_connection_success():
    client, _captured = make_sync_client(lambda request: httpx.Response(200, json={"models": []}))
    manager = LLMManager(client=client)
    try:
        assert manager.check_connection() is True
    finally:
        client.close()


def test_check_connection_http_error():
    client, _captured = make_sync_client(lambda request: httpx.Response(500, text="error"))
    manager = LLMManager(client=client)
    try:
        with pytest.raises(LLMError) as exc_info:
            manager.check_connection()
        message = str(exc_info.value)
        assert "500" in message
        assert "httpx" not in message.lower()
    finally:
        client.close()


def test_check_connection_connection_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client, _captured = make_sync_client(handler)
    manager = LLMManager(config=LLMConfig(base_url="http://127.0.0.1:11434"), client=client)
    try:
        with pytest.raises(LLMError) as exc_info:
            manager.check_connection()
        message = str(exc_info.value)
        assert "Unable to reach Ollama" in message
        assert "httpx" not in message.lower()
    finally:
        client.close()


def test_check_connection_timeout():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    client, _captured = make_sync_client(handler)
    manager = LLMManager(client=client)
    try:
        with pytest.raises(LLMError) as exc_info:
            manager.check_connection()
        assert "Timed out contacting Ollama" in str(exc_info.value)
    finally:
        client.close()


def test_list_models():
    client, _captured = make_sync_client(
        lambda request: httpx.Response(200, json={"models": [{"name": "m1"}, {"name": "m2"}]})
    )
    manager = LLMManager(client=client)
    try:
        assert manager.list_models() == ["m1", "m2"]
    finally:
        client.close()


def test_list_models_invalid_json():
    client, _captured = make_sync_client(lambda request: httpx.Response(200, content=b"{invalid"))
    manager = LLMManager(client=client)
    try:
        with pytest.raises(LLMError) as exc_info:
            manager.list_models()
        assert "Invalid JSON" in str(exc_info.value)
    finally:
        client.close()


@pytest.mark.parametrize("payload", [{}, {"models": "not-a-list"}, {"models": [{"missing_name": "x"}]}])
def test_list_models_unexpected_format(payload):
    client, _captured = make_sync_client(lambda request: httpx.Response(200, json=payload))
    manager = LLMManager(client=client)
    try:
        with pytest.raises(LLMError) as exc_info:
            manager.list_models()
        assert "unexpected format" in str(exc_info.value)
    finally:
        client.close()


def test_set_model_valid():
    client, _captured = make_sync_client(lambda request: _tags_response("valid"))
    manager = LLMManager(client=client)
    try:
        manager.set_model("valid")
        assert manager.config.model == "valid"
    finally:
        client.close()


def test_set_model_invalid():
    client, _captured = make_sync_client(lambda request: _tags_response("only"))
    manager = LLMManager(client=client)
    try:
        with pytest.raises(LLMError):
            manager.set_model("missing")
    finally:
        client.close()


def test_generate_success():
    client, captured = make_sync_client(
        _route_tags_and_generate(
            "test-model",
            httpx.Response(200, json={"response": "hello", "done": True}),
        )
    )
    manager = LLMManager(config=LLMConfig(model="test-model"), client=client)
    try:
        result = manager.generate("prompt")
        assert isinstance(result, LLMResult)
        assert result.response == "hello"
        assert result.status == "ok"
        assert manager._async_client is None
        generate_requests = [request for request in captured if request.url.path == "/api/generate"]
        assert len(generate_requests) == 1
        sent = _json_body(generate_requests[0])
        assert sent["model"] == "test-model"
        assert sent["prompt"] == "prompt"
        assert sent["stream"] is False
        assert "system" not in sent
        assert sent["options"]["temperature"] == manager.config.temperature
        assert "num_predict" not in sent["options"]
    finally:
        client.close()


def test_generate_payload_system_prompt_and_options():
    client, captured = make_sync_client(
        _route_tags_and_generate(
            "m",
            httpx.Response(200, json={"response": "ok", "done": True}),
        )
    )
    config = LLMConfig(model="m", system_prompt="SYS", temperature=0.4, max_tokens=32)
    manager = LLMManager(config=config, client=client)
    try:
        manager.generate("user prompt", temperature=0.2, max_tokens=50, options={"top_p": 0.9})
        sent = _json_body(captured[-1])
        assert sent["system"] == "SYS"
        assert sent["prompt"] == "user prompt"
        assert sent["stream"] is False
        assert sent["options"]["temperature"] == 0.2
        assert sent["options"]["num_predict"] == 50
        assert sent["options"]["top_p"] == 0.9
        assert set(sent["options"]) == {"temperature", "num_predict", "top_p"}
    finally:
        client.close()


def test_generate_model_override_validates_override_model():
    client, captured = make_sync_client(
        _route_tags_and_generate(
            "override-model",
            httpx.Response(200, json={"response": "ok", "done": True}),
        )
    )
    manager = LLMManager(config=LLMConfig(model="default-model"), client=client)
    try:
        result = manager.generate("prompt", model="override-model", system="Override SYS")
        assert result.response == "ok"
        sent = _json_body(captured[-1])
        assert sent["model"] == "override-model"
        assert sent["system"] == "Override SYS"
    finally:
        client.close()


def test_generate_forces_stream_false():
    client, captured = make_sync_client(
        _route_tags_and_generate(
            "test-model",
            httpx.Response(200, json={"response": "ok", "done": True}),
        )
    )
    manager = LLMManager(config=LLMConfig(model="test-model"), client=client)
    try:
        manager.generate("prompt", stream=True)
        assert _json_body(captured[-1])["stream"] is False
    finally:
        client.close()


def test_generate_http_error():
    client, _captured = make_sync_client(
        _route_tags_and_generate("test-model", httpx.Response(503, text="unavailable"))
    )
    manager = LLMManager(config=LLMConfig(model="test-model"), client=client)
    try:
        with pytest.raises(LLMError) as exc_info:
            manager.generate("prompt")
        message = str(exc_info.value)
        assert "503" in message
        assert "unavailable" in message
        assert "httpx" not in message.lower()
    finally:
        client.close()


def test_generate_connection_error():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response("test-model")
        raise httpx.ConnectError("connection refused", request=request)

    client, _captured = make_sync_client(handler)
    manager = LLMManager(config=LLMConfig(model="test-model"), client=client)
    try:
        with pytest.raises(LLMError) as exc_info:
            manager.generate("prompt")
        assert "Unable to reach Ollama" in str(exc_info.value)
    finally:
        client.close()


def test_generate_timeout_error():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response("test-model")
        raise httpx.ReadTimeout("timed out", request=request)

    client, _captured = make_sync_client(handler)
    manager = LLMManager(config=LLMConfig(model="test-model"), client=client)
    try:
        with pytest.raises(LLMError) as exc_info:
            manager.generate("prompt")
        assert "Timed out contacting Ollama" in str(exc_info.value)
    finally:
        client.close()


def test_generate_invalid_json():
    client, _captured = make_sync_client(
        _route_tags_and_generate(
            "test-model",
            httpx.Response(200, content=b"not-json", headers={"content-type": "application/json"}),
        )
    )
    manager = LLMManager(config=LLMConfig(model="test-model"), client=client)
    try:
        with pytest.raises(LLMError) as exc_info:
            manager.generate("prompt")
        assert "Invalid JSON" in str(exc_info.value)
    finally:
        client.close()


def test_generate_missing_response_field():
    client, _captured = make_sync_client(
        _route_tags_and_generate("test-model", httpx.Response(200, json={"done": True}))
    )
    manager = LLMManager(config=LLMConfig(model="test-model"), client=client)
    try:
        with pytest.raises(LLMError) as exc_info:
            manager.generate("prompt")
        assert "response" in str(exc_info.value)
    finally:
        client.close()


def test_generate_non_object_response():
    client, _captured = make_sync_client(
        _route_tags_and_generate("test-model", httpx.Response(200, json=["hello"]))
    )
    manager = LLMManager(config=LLMConfig(model="test-model"), client=client)
    try:
        with pytest.raises(LLMError):
            manager.generate("prompt")
    finally:
        client.close()


def test_error_messages_hide_credentials_and_prompt():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response("test-model")
        raise httpx.ConnectError("connect failed", request=request)

    client, _captured = make_sync_client(handler)
    config = LLMConfig(
        base_url="http://user:supersecret@127.0.0.1:11434?api_key=token123",
        model="test-model",
        system_prompt="CONFIDENTIAL_SYSTEM",
    )
    manager = LLMManager(config=config, client=client)
    try:
        with pytest.raises(LLMError) as exc_info:
            manager.generate("CONFIDENTIAL_PROMPT")
        message = str(exc_info.value)
        assert "supersecret" not in message
        assert "token123" not in message
        assert "CONFIDENTIAL_PROMPT" not in message
        assert "CONFIDENTIAL_SYSTEM" not in message
        assert "http://127.0.0.1:11434" in message
    finally:
        client.close()


@pytest.mark.asyncio
async def test_generate_stream_success():
    part1 = (json.dumps({"response": "part1", "done": False}) + "\n").encode()
    part2_full = (json.dumps({"response": "part2", "done": False}) + "\n").encode()
    done_line = (json.dumps({"response": "", "done": True, "done_reason": "stop"}) + "\n").encode()
    # Split across chunk boundaries to exercise real async byte streaming.
    stream = AsyncChunkStream([part1, part2_full[:10], part2_full[10:] + done_line])
    async_client, captured = make_async_client(
        _route_tags_and_generate("stream-model", httpx.Response(200, stream=stream))
    )
    manager = LLMManager(
        config=LLMConfig(model="stream-model", system_prompt="Be brief"),
        async_client=async_client,
    )
    try:
        chunks = []
        async for chunk in manager.generate_stream("prompt", temperature=0.1, max_tokens=12):
            chunks.append(chunk)
        assert manager._client is None
        assert stream.closed is True
        assert len(chunks) == 3
        assert all(isinstance(chunk, LLMStreamChunk) for chunk in chunks)
        assert [chunk.response for chunk in chunks] == ["part1", "part2", ""]
        assert "".join(chunk.response for chunk in chunks) == "part1part2"
        assert chunks[0].done is False
        assert chunks[1].done is False
        assert chunks[2].done is True
        assert chunks[2].raw["done_reason"] == "stop"

        generate_requests = [request for request in captured if request.url.path == "/api/generate"]
        assert len(generate_requests) == 1
        sent = _json_body(generate_requests[0])
        assert sent["stream"] is True
        assert sent["prompt"] == "prompt"
        assert sent["model"] == "stream-model"
        assert sent["system"] == "Be brief"
        assert sent["options"]["temperature"] == 0.1
        assert sent["options"]["num_predict"] == 12
    finally:
        await async_client.aclose()


@pytest.mark.asyncio
async def test_generate_stream_forces_stream_true():
    stream = AsyncChunkStream([(json.dumps({"response": "ok", "done": True}) + "\n").encode()])
    async_client, captured = make_async_client(
        _route_tags_and_generate("stream-model", httpx.Response(200, stream=stream))
    )
    manager = LLMManager(config=LLMConfig(model="stream-model"), async_client=async_client)
    try:
        chunks = [chunk async for chunk in manager.generate_stream("prompt", stream=False)]
        assert len(chunks) == 1
        assert chunks[0].done is True
        assert stream.closed is True
        assert _json_body(captured[-1])["stream"] is True
    finally:
        await async_client.aclose()


@pytest.mark.asyncio
async def test_generate_stream_http_error():
    async_client, _captured = make_async_client(
        _route_tags_and_generate("stream-model", httpx.Response(500, text="stream failed"))
    )
    manager = LLMManager(config=LLMConfig(model="stream-model"), async_client=async_client)
    try:
        with pytest.raises(LLMError) as exc_info:
            async for _chunk in manager.generate_stream("prompt"):
                pass
        message = str(exc_info.value)
        assert "500" in message
        assert "stream failed" in message
        assert "httpx" not in message.lower()
    finally:
        await async_client.aclose()


@pytest.mark.asyncio
async def test_generate_stream_connection_error():
    def async_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response("stream-model")
        raise httpx.ConnectError("connection refused", request=request)

    async_client, _captured = make_async_client(async_handler)
    manager = LLMManager(config=LLMConfig(model="stream-model"), async_client=async_client)
    try:
        with pytest.raises(LLMError) as exc_info:
            async for _chunk in manager.generate_stream("prompt"):
                pass
        assert "Unable to reach Ollama" in str(exc_info.value)
    finally:
        await async_client.aclose()


@pytest.mark.asyncio
async def test_generate_stream_timeout_error():
    def async_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags_response("stream-model")
        raise httpx.ReadTimeout("timed out", request=request)

    async_client, _captured = make_async_client(async_handler)
    manager = LLMManager(config=LLMConfig(model="stream-model"), async_client=async_client)
    try:
        with pytest.raises(LLMError) as exc_info:
            async for _chunk in manager.generate_stream("prompt"):
                pass
        assert "Timed out contacting Ollama" in str(exc_info.value)
    finally:
        await async_client.aclose()


@pytest.mark.asyncio
async def test_generate_stream_invalid_json_chunk():
    body = json.dumps({"response": "part1", "done": False}) + "\nnot-json\n"
    stream = AsyncChunkStream([body.encode()])
    async_client, _captured = make_async_client(
        _route_tags_and_generate("stream-model", httpx.Response(200, stream=stream))
    )
    manager = LLMManager(config=LLMConfig(model="stream-model"), async_client=async_client)
    try:
        with pytest.raises(LLMError) as exc_info:
            async for _chunk in manager.generate_stream("prompt"):
                pass
        assert "Malformed JSON" in str(exc_info.value)
        assert stream.closed is True
    finally:
        await async_client.aclose()


@pytest.mark.asyncio
async def test_generate_stream_missing_response_field():
    body = json.dumps({"done": False}) + "\n"
    stream = AsyncChunkStream([body.encode()])
    async_client, _captured = make_async_client(
        _route_tags_and_generate("stream-model", httpx.Response(200, stream=stream))
    )
    manager = LLMManager(config=LLMConfig(model="stream-model"), async_client=async_client)
    try:
        with pytest.raises(LLMError) as exc_info:
            async for _chunk in manager.generate_stream("prompt"):
                pass
        assert "response" in str(exc_info.value)
        assert stream.closed is True
    finally:
        await async_client.aclose()


@pytest.mark.asyncio
async def test_generate_stream_non_object_chunk():
    stream = AsyncChunkStream([b"[]\n"])
    async_client, _captured = make_async_client(
        _route_tags_and_generate("stream-model", httpx.Response(200, stream=stream))
    )
    manager = LLMManager(config=LLMConfig(model="stream-model"), async_client=async_client)
    try:
        with pytest.raises(LLMError) as exc_info:
            async for _chunk in manager.generate_stream("prompt"):
                pass
        assert "unexpected format" in str(exc_info.value)
        assert stream.closed is True
    finally:
        await async_client.aclose()


@pytest.mark.asyncio
async def test_generate_stream_empty_response():
    stream = AsyncChunkStream([b""])
    async_client, _captured = make_async_client(
        _route_tags_and_generate("stream-model", httpx.Response(200, stream=stream))
    )
    manager = LLMManager(config=LLMConfig(model="stream-model"), async_client=async_client)
    try:
        with pytest.raises(LLMError) as exc_info:
            async for _chunk in manager.generate_stream("prompt"):
                pass
        assert "no chunks" in str(exc_info.value)
        assert stream.closed is True
    finally:
        await async_client.aclose()


@pytest.mark.asyncio
async def test_generate_stream_midstream_transport_error():
    chunk1 = (json.dumps({"response": "part1", "done": False}) + "\n").encode()
    dummy_request = httpx.Request("POST", "http://localhost:11434/api/generate")
    stream = AsyncChunkStream(
        [chunk1, b"unused"],
        error_after=1,
        exc=httpx.ReadError("connection reset", request=dummy_request),
    )
    async_client, _captured = make_async_client(
        _route_tags_and_generate("stream-model", httpx.Response(200, stream=stream))
    )
    manager = LLMManager(config=LLMConfig(model="stream-model"), async_client=async_client)
    received = []
    try:
        with pytest.raises(LLMError) as exc_info:
            async for chunk in manager.generate_stream("prompt"):
                received.append(chunk)
        assert len(received) == 1
        assert "Unable to reach Ollama" in str(exc_info.value)
        assert stream.closed is True
    finally:
        await async_client.aclose()


@pytest.mark.asyncio
async def test_generate_stream_early_close_closes_stream_resource():
    chunk1 = (json.dumps({"response": "part1", "done": False}) + "\n").encode()
    chunk2 = (json.dumps({"response": "part2", "done": True}) + "\n").encode()
    stream = AsyncChunkStream([chunk1, chunk2])
    async_client, _captured = make_async_client(
        _route_tags_and_generate("stream-model", httpx.Response(200, stream=stream))
    )
    manager = LLMManager(config=LLMConfig(model="stream-model"), async_client=async_client)
    gen = manager.generate_stream("prompt")
    try:
        first = await gen.__anext__()
        assert first.response == "part1"
        assert stream.closed is False
        await gen.aclose()
        assert stream.closed is True
    finally:
        await async_client.aclose()


def test_payload_structure_with_system_and_overrides():
    client, _captured = make_sync_client(lambda request: httpx.Response(200))
    manager = LLMManager(
        config=LLMConfig(model="m", system_prompt="SYS", max_tokens=100),
        client=client,
    )
    try:
        payload = manager._build_payload(
            "user prompt",
            temperature=0.2,
            max_tokens=50,
            options={"top_k": 20},
            extra="val",
        )
        assert payload["system"] == "SYS"
        assert payload["prompt"] == "user prompt"
        assert payload["options"]["temperature"] == 0.2
        assert payload["options"]["num_predict"] == 50
        assert payload["options"]["top_k"] == 20
        assert payload["extra"] == "val"

        cleared = manager._build_payload("user prompt", system=None, max_tokens=None)
        assert "system" not in cleared
        assert "num_predict" not in cleared["options"]
    finally:
        client.close()


def test_payload_validation_rejects_invalid_overrides():
    manager = LLMManager(config=LLMConfig(model="m"))
    with pytest.raises(LLMError):
        manager._build_payload("prompt", options="invalid")
    with pytest.raises(LLMError):
        manager._build_payload("prompt", model="")
    with pytest.raises(LLMError):
        manager._build_payload("prompt", system=123)


@pytest.mark.asyncio
async def test_close_closes_owned_sync_client_only():
    manager = LLMManager(config=LLMConfig())
    sync_client = manager._get_client()
    async_client = manager._get_async_client()
    assert sync_client.is_closed is False
    assert async_client.is_closed is False
    manager.close()
    assert sync_client.is_closed is True
    assert async_client.is_closed is False
    manager.close()
    assert async_client.is_closed is False
    await async_client.aclose()


@pytest.mark.asyncio
async def test_aclose_closes_owned_clients():
    manager = LLMManager(config=LLMConfig())
    sync_client = manager._get_client()
    async_client = manager._get_async_client()
    await manager.aclose()
    assert sync_client.is_closed is True
    assert async_client.is_closed is True
    await manager.aclose()


def test_cleanup_leaves_injected_clients_open():
    sync_client, _captured = make_sync_client(lambda request: httpx.Response(200))
    manager = LLMManager(client=sync_client)
    try:
        manager.close()
        assert sync_client.is_closed is False
    finally:
        sync_client.close()


@pytest.mark.asyncio
async def test_aclose_leaves_injected_clients_open():
    sync_client, _sync_captured = make_sync_client(lambda request: httpx.Response(200))
    async_client, _captured = make_async_client(lambda request: httpx.Response(200))
    manager = LLMManager(client=sync_client, async_client=async_client)
    try:
        await manager.aclose()
        assert sync_client.is_closed is False
        assert async_client.is_closed is False
    finally:
        sync_client.close()
        await async_client.aclose()


def test_sync_context_manager_cleanup():
    with LLMManager(config=LLMConfig()) as owned:
        sync_client = owned._get_client()
        assert sync_client.is_closed is False
    assert sync_client.is_closed is True

    injected, _ = make_sync_client(lambda request: httpx.Response(200))
    try:
        with LLMManager(client=injected):
            pass
        assert injected.is_closed is False
    finally:
        injected.close()


@pytest.mark.asyncio
async def test_async_context_manager_cleanup():
    async with LLMManager(config=LLMConfig()) as owned:
        sync_client = owned._get_client()
        async_client = owned._get_async_client()
        assert sync_client.is_closed is False
        assert async_client.is_closed is False
    assert sync_client.is_closed is True
    assert async_client.is_closed is True

    injected_sync, _ = make_sync_client(lambda request: httpx.Response(200))
    injected_async, _ = make_async_client(lambda request: httpx.Response(200))
    try:
        async with LLMManager(client=injected_sync, async_client=injected_async):
            pass
        assert injected_sync.is_closed is False
        assert injected_async.is_closed is False
    finally:
        injected_sync.close()
        await injected_async.aclose()
