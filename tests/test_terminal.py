from loguru import logger

from brain.llm_manager import LLMError, LLMManager, LLMResult
from config.settings import Settings
from core.logger import configure_logger
from core.orchestrator import Orchestrator
from interface.terminal import HELP_TEXT, build_application
from main import main


class FakeLLM:
    def __init__(self, response="Hello from ULTRON", error=None, connected=True, installed=True):
        self.prompts = []
        self.response = response
        self.error = error
        self.connected = connected
        self.installed = installed
        self.closed = False
        self.config = type("Cfg", (), {"model": "test-model", "base_url": "http://localhost:11434"})()

    def generate(self, prompt, **overrides):
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return LLMResult(response=self.response, status="ok", raw={"response": self.response, "done": True})

    def check_connection(self) -> bool:
        if not self.connected:
            raise LLMError("Unable to reach Ollama at http://localhost:11434.")
        return True

    def model_exists(self, name: str) -> bool:
        if not self.connected:
            raise LLMError("Unable to reach Ollama at http://localhost:11434.")
        return self.installed and name == self.config.model

    def close(self) -> None:
        self.closed = True


def _settings(tmp_path):
    return Settings(log_file=str(tmp_path / "ultron.log"), app_name="ULTRON")


def _session(tmp_path, llm, lines):
    outputs = []
    remaining = list(lines)

    def reader(prompt=""):
        outputs.append(prompt)
        if not remaining:
            raise EOFError
        return remaining.pop(0)

    session = build_application(
        settings=_settings(tmp_path),
        llm_manager=llm,
        reader=reader,
        writer=outputs.append,
    )
    return session, outputs


def test_application_initialization_uses_injected_client_once(tmp_path, monkeypatch):
    created = []
    real_manager = LLMManager

    def factory(*args, **kwargs):
        created.append(True)
        return real_manager(*args, **kwargs)

    monkeypatch.setattr("interface.terminal.LLMManager", factory)
    llm = FakeLLM()
    settings = _settings(tmp_path)
    session = build_application(settings=settings, llm_manager=llm)

    assert created == []
    assert session.settings is settings
    assert session.orchestrator.llm_manager is llm
    assert isinstance(session.orchestrator, Orchestrator)

    before = len(logger._core.handlers)
    configure_logger(settings)
    assert len(logger._core.handlers) == before


def test_build_application_creates_one_llm_manager(tmp_path, monkeypatch):
    created = []
    real_manager = LLMManager

    def factory(*args, **kwargs):
        manager = real_manager(*args, **kwargs)
        created.append(manager)
        return manager

    monkeypatch.setattr("interface.terminal.LLMManager", factory)
    session = build_application(settings=_settings(tmp_path))
    try:
        assert len(created) == 1
        assert session.orchestrator.llm_manager is created[0]
        assert created[0].config.model == "qwen2.5-coder:3b"
    finally:
        session.close()


def test_normal_conversation_preserves_context(tmp_path):
    llm = FakeLLM(response="ack")
    session, outputs = _session(tmp_path, llm, ["Hello ULTRON", "What did I just say?", "/exit"])
    session.run()

    assert "ULTRON" in outputs
    assert "Personal digital intelligence" in outputs
    assert outputs.count("ULTRON: ack") == 2
    assert llm.prompts[0] == "User: Hello ULTRON"
    assert "User: Hello ULTRON" in llm.prompts[1]
    assert "Assistant: ack" in llm.prompts[1]
    assert "User: What did I just say?" in llm.prompts[1]
    assert llm.closed is True
    assert not any("Traceback" in line for line in outputs)


def test_empty_input_is_not_sent_to_the_model(tmp_path):
    llm = FakeLLM()
    session, outputs = _session(tmp_path, llm, ["", "   ", "/exit"])
    session.run()

    assert llm.prompts == []
    assert outputs.count("Enter a message, or type /help.") == 2


def test_special_commands_are_not_sent_to_the_model(tmp_path):
    llm = FakeLLM()
    session, outputs = _session(tmp_path, llm, ["/help", "/status", "/nope", "/exit"])
    session.run()

    assert llm.prompts == []
    assert HELP_TEXT.rstrip() in outputs
    assert "Model: test-model" in outputs
    assert "Server: http://localhost:11434" in outputs
    assert "Connection: available" in outputs
    assert "Model status: installed" in outputs
    assert "Unknown command. Type /help for available commands." in outputs
    assert "Shutting down ULTRON." in outputs


def test_context_reset_command(tmp_path):
    llm = FakeLLM(response="remembered")
    session, outputs = _session(
        tmp_path,
        llm,
        ["Remember the red door", "/reset", "What remains?", "/exit"],
    )
    session.run()

    assert "Conversation reset." in outputs
    assert llm.prompts[0] == "User: Remember the red door"
    assert llm.prompts[1] == "User: What remains?"
    assert "red door" not in llm.prompts[1]
    assert session.orchestrator.context_manager.get_recent_messages() == [
        {"role": "user", "content": "What remains?"},
        {"role": "assistant", "content": "remembered"},
    ]


def test_connection_failure_is_user_friendly(tmp_path):
    llm = FakeLLM(error=LLMError("Unable to reach Ollama at http://localhost:11434."))
    session, outputs = _session(tmp_path, llm, ["Hello", "/exit"])
    session.run()

    assert "ULTRON: I can't reach the language model right now. Please try again." in outputs
    assert not any("Traceback" in line or "httpx" in line or "localhost" in line for line in outputs)
    assert session.orchestrator.get_task_status(session.orchestrator.task_manager.list_tasks()[0].id) == "FAILED"


def test_status_reports_unavailable_connection(tmp_path):
    llm = FakeLLM(connected=False)
    session, outputs = _session(tmp_path, llm, ["/status", "/exit"])
    session.run()

    assert "Connection: unavailable" in outputs
    assert llm.prompts == []
    assert not any("Traceback" in line for line in outputs)


def test_keyboard_interrupt_shuts_down(tmp_path):
    llm = FakeLLM()

    def reader(prompt=""):
        raise KeyboardInterrupt

    session = build_application(
        settings=_settings(tmp_path),
        llm_manager=llm,
        reader=reader,
        writer=lambda text: None,
    )
    session.run()
    assert llm.closed is True


def test_eof_shuts_down_and_close_is_idempotent(tmp_path):
    llm = FakeLLM()

    def reader(prompt=""):
        raise EOFError

    session = build_application(
        settings=_settings(tmp_path),
        llm_manager=llm,
        reader=reader,
        writer=lambda text: None,
    )
    session.run()
    session.close()
    assert llm.closed is True


def test_main_starts_one_session(monkeypatch):
    calls = []

    class DummySession:
        def run(self):
            calls.append("run")

    monkeypatch.setattr("main.build_application", lambda: DummySession())
    main()
    assert calls == ["run"]
