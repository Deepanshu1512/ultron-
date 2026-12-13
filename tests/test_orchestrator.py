import json

import httpx
import pytest

from brain.llm_manager import LLMError, LLMManager, LLMResult
from config.settings import Settings
from core.orchestrator import Orchestrator
from core.permissions import Action
from core.task_manager import TaskStatus
from memory.database import MemoryStoreError
from memory.memory_manager import MemoryManager


@pytest.fixture(autouse=True)
def _isolated_memory_db(tmp_path, monkeypatch):
    monkeypatch.setenv("ULTRON_DB_PATH", str(tmp_path / "orchestrator_test.db"))


class FakeLLM:
    """Test double with the synchronous generate interface."""

    def __init__(self, response="Hello from ULTRON", responses=None, error=None, invalid=None):
        self.prompts = []
        self._queue = list(responses) if responses is not None else [response]
        self.error = error
        self.invalid = invalid

    def generate(self, prompt, **overrides):
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        if self.invalid is not None:
            return self.invalid
        text = self._queue.pop(0) if len(self._queue) > 1 else self._queue[0]
        return LLMResult(response=text, status="ok", raw={"response": text, "done": True})


@pytest.fixture
def fake_llm():
    return FakeLLM(response="Hello from ULTRON")


@pytest.fixture
def orchestrator(fake_llm):
    return Orchestrator(llm_manager=fake_llm)


def test_process_input_success(orchestrator, fake_llm):
    user_input = "Hello ULTRON"
    result = orchestrator.process_input(user_input)

    assert "task_id" in result
    assert result["status"] == TaskStatus.COMPLETED.value
    assert result["result"]["response"] == "Hello from ULTRON"
    assert "error" not in result
    assert "traceback" not in result

    task_id = result["task_id"]
    assert orchestrator.get_task_status(task_id) == TaskStatus.COMPLETED.value
    assert orchestrator.get_task_result(task_id) == result["result"]
    assert fake_llm.prompts == [f"User: {user_input}"]

    messages = orchestrator.context_manager.get_recent_messages()
    assert messages == [
        {"role": "user", "content": user_input},
        {"role": "assistant", "content": "Hello from ULTRON"},
    ]


def test_invalid_input_type(orchestrator):
    with pytest.raises(TypeError):
        orchestrator.process_input(123)


def test_multiple_consecutive_messages_preserve_context():
    llm = FakeLLM(responses=["First reply", "Second reply", "Third reply"])
    orchestrator = Orchestrator(llm_manager=llm)

    turns = ["Remember the red door", "What color was the door?", "And the first reply?"]
    results = [orchestrator.process_input(text) for text in turns]

    assert [item["status"] for item in results] == [TaskStatus.COMPLETED.value] * 3
    assert [item["result"]["response"] for item in results] == [
        "First reply",
        "Second reply",
        "Third reply",
    ]
    assert len({item["task_id"] for item in results}) == 3

    assert llm.prompts[0] == "User: Remember the red door"
    assert "User: Remember the red door" in llm.prompts[1]
    assert "Assistant: First reply" in llm.prompts[1]
    assert "User: What color was the door?" in llm.prompts[1]
    assert "Assistant: Second reply" in llm.prompts[2]
    assert "User: And the first reply?" in llm.prompts[2]

    messages = orchestrator.context_manager.get_recent_messages()
    assert messages[-2:] == [
        {"role": "user", "content": turns[-1]},
        {"role": "assistant", "content": "Third reply"},
    ]
    for task_id in (item["task_id"] for item in results):
        assert orchestrator.get_task_result(task_id) is not None


def test_context_reset_keeps_task_results_and_drops_history(fake_llm):
    orchestrator = Orchestrator(llm_manager=fake_llm)
    first = orchestrator.process_input("test reset")
    task_id = first["task_id"]

    assert orchestrator.get_task_result(task_id) == first["result"]
    assert orchestrator.context_manager.get_recent_messages()

    orchestrator.reset_context()

    assert orchestrator.get_task_result(task_id) == first["result"]
    assert orchestrator.get_task_status(task_id) == TaskStatus.COMPLETED.value
    assert orchestrator.context_manager.get_recent_messages() == []
    assert orchestrator.context_manager.get_context()["metadata"] == {}

    second = orchestrator.process_input("after reset")
    assert second["status"] == TaskStatus.COMPLETED.value
    assert fake_llm.prompts[-1] == "User: after reset"
    assert "test reset" not in fake_llm.prompts[-1]


def test_llm_connection_failure():
    llm = FakeLLM(error=LLMError("Unable to reach Ollama at http://localhost:11434."))
    orchestrator = Orchestrator(llm_manager=llm)

    result = orchestrator.process_input("Hello")

    assert result["status"] == TaskStatus.FAILED.value
    assert result["error"] == "I can't reach the language model right now. Please try again."
    assert "traceback" not in result
    assert "http" not in result["error"].lower()
    assert "localhost" not in result["error"]
    assert orchestrator.get_task_status(result["task_id"]) == TaskStatus.FAILED.value
    assert orchestrator.get_task_result(result["task_id"]) is None
    assert orchestrator.context_manager.get_recent_messages() == [
        {"role": "user", "content": "Hello"}
    ]


def test_llm_timeout_is_user_friendly():
    llm = FakeLLM(error=LLMError("Timed out contacting Ollama at http://localhost:11434."))
    orchestrator = Orchestrator(llm_manager=llm)

    result = orchestrator.process_input("Hello")

    assert result["status"] == TaskStatus.FAILED.value
    assert result["error"] == "I can't reach the language model right now. Please try again."
    assert "traceback" not in result


def test_invalid_llm_response():
    llm = FakeLLM(invalid=LLMResult(response="   ", status="ok", raw={"response": "   "}))
    orchestrator = Orchestrator(llm_manager=llm)

    result = orchestrator.process_input("Hello")

    assert result["status"] == TaskStatus.FAILED.value
    assert result["error"] == "The language model returned an unusable response. Please try again."
    assert "traceback" not in result
    assert orchestrator.get_task_status(result["task_id"]) == TaskStatus.FAILED.value
    messages = orchestrator.context_manager.get_recent_messages()
    assert messages == [{"role": "user", "content": "Hello"}]


def test_invalid_llm_payload_from_manager():
    llm = FakeLLM(error=LLMError("Ollama generate response missing required 'response' field."))
    orchestrator = Orchestrator(llm_manager=llm)

    result = orchestrator.process_input("Hello")

    assert result["error"] == "The language model returned an unusable response. Please try again."
    assert "response' field" not in result["error"]


def test_task_status_transitions():
    llm = FakeLLM(response="done")
    orchestrator = Orchestrator(llm_manager=llm)
    seen = {}
    original = llm.generate

    def generate(prompt, **overrides):
        task_id = orchestrator.context_manager.current_task_id
        seen["during"] = orchestrator.get_task_status(task_id)
        return original(prompt, **overrides)

    llm.generate = generate
    result = orchestrator.process_input("status please")

    assert seen["during"] == TaskStatus.RUNNING.value
    assert result["status"] == TaskStatus.COMPLETED.value
    assert orchestrator.get_task_status(result["task_id"]) == TaskStatus.COMPLETED.value

    failing = FakeLLM(error=LLMError("Unable to reach Ollama at http://localhost:11434."))
    failed_orchestrator = Orchestrator(llm_manager=failing)
    failed_seen = {}
    failed_original = failing.generate

    def fail_generate(prompt, **overrides):
        task_id = failed_orchestrator.context_manager.current_task_id
        failed_seen["during"] = failed_orchestrator.get_task_status(task_id)
        return failed_original(prompt, **overrides)

    failing.generate = fail_generate
    failed = failed_orchestrator.process_input("status please")

    assert failed_seen["during"] == TaskStatus.RUNNING.value
    assert failed["status"] == TaskStatus.FAILED.value
    assert failed_orchestrator.get_task_status(failed["task_id"]) == TaskStatus.FAILED.value


def test_dependency_injection():
    injected = FakeLLM(response="injected reply")
    settings = Settings(ollama_model="should-not-be-used")
    orchestrator = Orchestrator(llm_manager=injected, settings=settings)

    assert orchestrator.llm_manager is injected
    result = orchestrator.process_input("Use the injected model")
    assert result["result"]["response"] == "injected reply"
    assert injected.prompts == ["User: Use the injected model"]


def test_model_configuration_comes_from_settings():
    settings = Settings(
        ollama_base_url="http://127.0.0.1:9",
        ollama_model="custom-model",
        ollama_timeout=5,
        ollama_temperature=0.2,
        ollama_max_tokens=12,
        ollama_system_prompt="SYS",
    )
    orchestrator = Orchestrator(settings=settings)
    config = orchestrator.llm_manager.config

    assert isinstance(orchestrator.llm_manager, LLMManager)
    assert config.base_url == "http://127.0.0.1:9"
    assert config.model == "custom-model"
    assert config.timeout == 5
    assert config.temperature == 0.2
    assert config.max_tokens == 12
    assert config.system_prompt == "SYS"


def test_real_llm_manager_receives_history_and_settings():
    settings = Settings(
        ollama_base_url="http://ollama.test",
        ollama_model="unit-model",
        ollama_temperature=0.3,
        ollama_max_tokens=24,
        ollama_system_prompt="SYS",
    )
    captured = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "unit-model"}]})
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"response": "ack", "done": True})
        raise AssertionError(request.url.path)

    client = httpx.Client(transport=httpx.MockTransport(handler), timeout=10.0)
    orchestrator = Orchestrator(settings=settings)
    orchestrator.llm_manager._client = client
    orchestrator.llm_manager._owns_client = False
    try:
        first = orchestrator.process_input("Hello")
        second = orchestrator.process_input("Again")
    finally:
        client.close()

    assert first["result"]["response"] == "ack"
    assert second["result"]["response"] == "ack"
    generations = [request for request in captured if request.url.path == "/api/generate"]
    assert len(generations) == 2
    first_body = json.loads(generations[0].content.decode())
    second_body = json.loads(generations[1].content.decode())
    assert first_body["model"] == "unit-model"
    assert first_body["stream"] is False
    assert first_body["system"] == "SYS"
    assert first_body["options"]["temperature"] == 0.3
    assert first_body["options"]["num_predict"] == 24
    assert first_body["prompt"] == "User: Hello"
    assert "User: Hello" in second_body["prompt"]
    assert "Assistant: ack" in second_body["prompt"]
    assert "User: Again" in second_body["prompt"]
    assert generations[0].url.host == "ollama.test"


def test_permission_enforcement_not_used(orchestrator):
    # Responding is an internal action. Privileged execution stays denied.
    exec_engine = orchestrator.execution_engine
    result = exec_engine.run(Action.EXECUTE_TASK)
    assert result["status"] == "denied"


def test_unexpected_error_hides_internals():
    class ExplodingLLM:
        def generate(self, prompt, **overrides):
            raise RuntimeError("socket payload from httpx at 127.0.0.1")

    orchestrator = Orchestrator(llm_manager=ExplodingLLM())
    result = orchestrator.process_input("Hello")

    assert result["status"] == TaskStatus.FAILED.value
    assert result["error"] == "I couldn't complete that request. Please try again."
    assert "httpx" not in result["error"]
    assert "127.0.0.1" not in result["error"]
    assert "traceback" not in result


def test_orchestrator_includes_relevant_memories_in_prompt_only(tmp_path):
    llm = FakeLLM(response="You prefer Neovim.")
    mem = MemoryManager(db_path=tmp_path / "orch_mem.db")
    try:
        mem.add_memory("User prefers Neovim for coding", category="preference", importance=0.9)
        mem.add_memory("Favorite snack is almonds", category="fact", importance=0.3)

        orchestrator = Orchestrator(llm_manager=llm, memory_manager=mem)
        outcome = orchestrator.process_input("What coding editor do I prefer?")

        assert outcome["status"] == TaskStatus.COMPLETED.value
        assert outcome["result"]["response"] == "You prefer Neovim."
        sent_prompt = llm.prompts[-1]
        assert "Relevant persistent memories:" in sent_prompt
        assert "User prefers Neovim for coding" in sent_prompt
        assert "Favorite snack is almonds" not in sent_prompt
        assert "User: What coding editor do I prefer?" in sent_prompt

        # Assistant replies must NOT be auto-saved into persistent memory.
        assert len(mem.list_memories()) == 2
        # Resetting short-term conversation context must preserve persistent memory.
        orchestrator.reset_context()
        assert orchestrator.context_manager.get_recent_messages() == []
        assert len(mem.list_memories()) == 2
    finally:
        mem.close()


def test_orchestrator_survives_memory_retrieval_failure():
    class FailingMemoryManager:
        def retrieve_relevant_memories(self, query, limit=5):
            raise MemoryStoreError("disk offline")

        def close(self):
            pass

    llm = FakeLLM(response="Still working")
    orchestrator = Orchestrator(llm_manager=llm, memory_manager=FailingMemoryManager())
    outcome = orchestrator.process_input("Hello ULTRON")

    assert outcome["status"] == TaskStatus.COMPLETED.value
    assert outcome["result"]["response"] == "Still working"
    assert llm.prompts == ["User: Hello ULTRON"]
