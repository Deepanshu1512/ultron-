import json

import httpx
import pytest

from brain.llm_manager import LLMConfig, LLMError, LLMManager, LLMResult, LLMStreamChunk


def _json_body(request: httpx.Request) -> dict:
    return json.loads(request.content.decode())


def make_sync_client(handler):
    """Build a sync client whose transport records every request."""
    captured: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return handler(request)

    client = httpx.Client(transport=httpx.MockTransport(wrapped), timeout=10.0)
    return client, captured


def make_async_client(handler):
    """Build an async client whose transport records every request."""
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
        manager.generate("user prompt", temperature=0.2, max_tokens=50)
        sent = _json_body(captured[-1])
        assert sent["system"] == "SYS"
        assert sent["prompt"] == "user prompt"
        assert sent["stream"] is False
        assert sent["options"]["temperature"] == 0.2
        assert sent["options"]["num_predict"] == 50
        assert set(sent["options"]) == {"temperature", "num_predict"}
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


async def test_generate_stream_success():
    lines = "\n".join(
        [
            json.dumps({"response": "part1", "done": False}),
            json.dumps({"response": "part2", "done": True}),
        ]
    )
    sync_client, _sync_captured = make_sync_client(lambda request: _tags_response("stream-model"))
    async_client, captured = make_async_client(
        lambda request: httpx.Response(200, content=lines.encode())
    )
    manager = LLMManager(
        config=LLMConfig(model="stream-model", system_prompt="Be brief"),
        client=sync_client,
        async_client=async_client,
    )
    try:
        chunks = []
        async for chunk in manager.generate_stream("prompt", temperature=0.1, max_tokens=12):
            chunks.append(chunk)
        assert len(chunks) == 2
        assert isinstance(chunks[0], LLMStreamChunk)
        assert chunks[0].response == "part1"
        assert chunks[0].done is False
        assert chunks[1].response == "part2"
        assert chunks[1].done is True
        assert len(captured) == 1
        sent = _json_body(captured[0])
        assert sent["stream"] is True
        assert sent["prompt"] == "prompt"
        assert sent["model"] == "stream-model"
        assert sent["system"] == "Be brief"
        assert sent["options"]["temperature"] == 0.1
        assert sent["options"]["num_predict"] == 12
    finally:
        sync_client.close()
        await async_client.aclose()


async def test_generate_stream_http_error():
    sync_client, _sync_captured = make_sync_client(lambda request: _tags_response("stream-model"))
    async_client, _captured = make_async_client(
        lambda request: httpx.Response(500, text="stream failed")
    )
    manager = LLMManager(
        config=LLMConfig(model="stream-model"),
        client=sync_client,
        async_client=async_client,
    )
    try:
        with pytest.raises(LLMError) as exc_info:
            async for _chunk in manager.generate_stream("prompt"):
                pass
        message = str(exc_info.value)
        assert "500" in message
        assert "stream failed" in message
        assert "httpx" not in message.lower()
    finally:
        sync_client.close()
        await async_client.aclose()


async def test_generate_stream_connection_error():
    def async_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    sync_client, _sync_captured = make_sync_client(lambda request: _tags_response("stream-model"))
    async_client, _captured = make_async_client(async_handler)
    manager = LLMManager(
        config=LLMConfig(model="stream-model"),
        client=sync_client,
        async_client=async_client,
    )
    try:
        with pytest.raises(LLMError) as exc_info:
            async for _chunk in manager.generate_stream("prompt"):
                pass
        assert "Unable to reach Ollama" in str(exc_info.value)
    finally:
        sync_client.close()
        await async_client.aclose()


async def test_generate_stream_invalid_json_chunk():
    body = json.dumps({"response": "part1", "done": False}) + "\nnot-json\n"
    sync_client, _sync_captured = make_sync_client(lambda request: _tags_response("stream-model"))
    async_client, _captured = make_async_client(
        lambda request: httpx.Response(200, content=body.encode())
    )
    manager = LLMManager(
        config=LLMConfig(model="stream-model"),
        client=sync_client,
        async_client=async_client,
    )
    try:
        with pytest.raises(LLMError) as exc_info:
            async for _chunk in manager.generate_stream("prompt"):
                pass
        assert "Malformed JSON" in str(exc_info.value)
    finally:
        sync_client.close()
        await async_client.aclose()


async def test_generate_stream_missing_response_field():
    body = json.dumps({"done": False}) + "\n"
    sync_client, _sync_captured = make_sync_client(lambda request: _tags_response("stream-model"))
    async_client, _captured = make_async_client(
        lambda request: httpx.Response(200, content=body.encode())
    )
    manager = LLMManager(
        config=LLMConfig(model="stream-model"),
        client=sync_client,
        async_client=async_client,
    )
    try:
        with pytest.raises(LLMError) as exc_info:
            async for _chunk in manager.generate_stream("prompt"):
                pass
        assert "response" in str(exc_info.value)
    finally:
        sync_client.close()
        await async_client.aclose()


def test_payload_structure_with_system_and_overrides():
    client, _captured = make_sync_client(lambda request: httpx.Response(200))
    manager = LLMManager(
        config=LLMConfig(model="m", system_prompt="SYS"),
        client=client,
    )
    try:
        payload = manager._build_payload("user prompt", temperature=0.2, max_tokens=50, extra="val")
        assert payload["system"] == "SYS"
        assert payload["prompt"] == "user prompt"
        assert payload["options"]["temperature"] == 0.2
        assert payload["options"]["num_predict"] == 50
        assert payload["extra"] == "val"
    finally:
        client.close()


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
