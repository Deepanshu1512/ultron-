import json

import httpx
import pytest
from loguru import logger

from automation.computer import ComputerAutomation
from brain.llm_manager import LLMConfig, LLMError, LLMManager, LLMResult
from config.settings import Settings
from core.execution_engine import ExecutionEngine
from core.logger import configure_logger
from core.orchestrator import Orchestrator
from core.permissions import Action
from interface.terminal import (
    APPS_HELP_TEXT,
    COMPUTER_HELP_TEXT,
    HELP_TEXT,
    MEMORY_HELP_TEXT,
    PERMISSIONS_HELP_TEXT,
    SCREEN_HELP_TEXT,
    SYSTEM_HELP_TEXT,
    VOICE_HELP_TEXT,
    build_application,
)
from main import main
from memory.database import MemoryStoreError
from memory.memory_manager import MemoryManager
from system.application_manager import AppCloseResult, ApplicationManager, RunningAppInfo
from system.file_manager import WorkspaceFileManager
from system.monitoring import SystemMonitor, SystemStatus
from system.screen_observer import ActiveWindowInfo, ScreenObserver
from voice.conversation import VoiceConversationManager, VoiceTurnResult


@pytest.fixture(autouse=True)
def _isolated_terminal_db(tmp_path, monkeypatch):
    monkeypatch.setenv("ULTRON_DB_PATH", str(tmp_path / "terminal_isolated.db"))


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
    return Settings(
        log_file=str(tmp_path / "ultron.log"),
        db_path=str(tmp_path / "ultron.db"),
        app_name="ULTRON",
    )


def _session(tmp_path, llm, lines, memory_manager=None, voice_manager=None):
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
        memory_manager=memory_manager,
        voice_manager=voice_manager,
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

        def close(self):
            calls.append("close")

    monkeypatch.setattr("main.build_application", lambda: DummySession())
    main()
    assert calls == ["run", "close"]


def test_terminal_end_to_end_with_real_orchestrator_and_llm_manager(tmp_path):
    captured = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "unit-model"}]})
        if request.url.path == "/api/generate":
            body = json.loads(request.content.decode())
            return httpx.Response(200, json={"response": f"echo:{body['prompt'].splitlines()[-1]}", "done": True})
        raise AssertionError(f"Unexpected path: {request.url.path}")

    client = httpx.Client(transport=httpx.MockTransport(handler), timeout=10.0)
    settings = Settings(
        log_file=str(tmp_path / "ultron.log"),
        db_path=str(tmp_path / "e2e_ultron.db"),
        app_name="ULTRON",
        ollama_base_url="http://ollama.test",
        ollama_model="unit-model",
    )
    llm_manager = LLMManager(
        config=LLMConfig(base_url="http://ollama.test", model="unit-model"),
        client=client,
    )
    inputs = ["/help", "/status", "Hello", "Remember X", "/reset", "Fresh start", "/exit"]
    outputs = []

    def reader(prompt=""):
        outputs.append(prompt)
        return inputs.pop(0)

    session = build_application(
        settings=settings,
        llm_manager=llm_manager,
        reader=reader,
        writer=outputs.append,
    )
    try:
        session.run()
        assert "Connection: available" in outputs
        assert "Model status: installed" in outputs
        assert "ULTRON: echo:User: Hello" in outputs
        assert "ULTRON: echo:User: Remember X" in outputs
        assert "Conversation reset." in outputs
        assert "ULTRON: echo:User: Fresh start" in outputs
        assert "Shutting down ULTRON." in outputs

        gen_requests = [json.loads(req.content.decode()) for req in captured if req.url.path == "/api/generate"]
        assert len(gen_requests) == 3
        assert "User: Hello" in gen_requests[1]["prompt"]
        assert "User: Remember X" in gen_requests[1]["prompt"]
        assert "Remember X" not in gen_requests[2]["prompt"]
        assert client.is_closed is False
    finally:
        client.close()


def test_terminal_memory_commands_and_confirmations(tmp_path):
    db_path = tmp_path / "term_mem.db"
    llm = FakeLLM(response="Noted.")
    mem = MemoryManager(db_path=db_path)
    try:
        session, outputs = _session(
            tmp_path,
            llm,
            [
                "/memory",
                "/memory list",
                "/memory add User prefers Python 3.12",
                "/memory add password=secret123",
                "/memory list",
                "/memory search Python",
                "/reset",
                "/memory list",
                "/memory clear",
                "no",
                "/memory list",
                "/memory clear",
                "yes",
                "/memory list",
                "/exit",
            ],
            memory_manager=mem,
        )
        session.run()

        assert llm.prompts == []
        assert MEMORY_HELP_TEXT.rstrip() in outputs
        assert any(line.startswith("Saved memory [") for line in outputs)
        assert any("Refusing to store sensitive credentials" in line for line in outputs)
        assert any("User prefers Python 3.12" in line for line in outputs)
        assert "Conversation reset." in outputs
        assert "Memory clear cancelled." in outputs
        assert "Cleared 1 persistent memory." in outputs
        assert outputs.count("No saved memories.") >= 2
    finally:
        mem.close()


def test_terminal_memory_delete_requires_confirmation_and_persists_across_restart(tmp_path):
    db_path = tmp_path / "delete_persist.db"
    mem1 = MemoryManager(db_path=db_path)
    rec = mem1.add_memory("Project ULTRON uses SQLite", category="project")
    mem1.close()

    llm = FakeLLM()
    mem2 = MemoryManager(db_path=db_path)
    session, outputs = _session(
        tmp_path,
        llm,
        [
            f"/memory delete {rec.id}",
            "no",
            "/memory list",
            f"/memory delete {rec.id}",
            "yes",
            "/memory list",
            "/exit",
        ],
        memory_manager=mem2,
    )
    session.run()

    assert "Memory deletion cancelled." in outputs
    assert f"Deleted memory [{rec.id}]." in outputs

    reopened = MemoryManager(db_path=db_path)
    try:
        assert reopened.retrieve_memory(rec.id) is None
    finally:
        reopened.close()


def test_terminal_memory_hides_sql_errors(tmp_path):
    class BrokenMemory:
        def list_memories(self, **kwargs):
            raise MemoryStoreError("sqlite3.OperationalError: SELECT * FROM memories failed")

        def close(self):
            pass

    llm = FakeLLM()
    session, outputs = _session(tmp_path, llm, ["/memory list", "/exit"], memory_manager=BrokenMemory())
    session.run()

    assert "Memory operation failed. Please try again." in outputs
    assert not any("sqlite" in line.lower() or "select" in line.lower() for line in outputs)


def test_terminal_voice_commands_and_cleanup(tmp_path):
    class FakeVoiceManager:
        def __init__(self):
            self.active = False
            self.muted = False
            self.speaking = False
            self.turns = 0
            self.closed = False

        def start_listening(self):
            self.active = True
            return self.status()

        def stop_listening(self):
            self.active = False
            self.speaking = False
            return self.status()

        def stop_speaking(self):
            self.speaking = False

        def mute(self):
            self.muted = True
            return self.status()

        def unmute(self):
            self.muted = False
            return self.status()

        def status(self):
            return type(
                "State",
                (),
                {
                    "active": self.active,
                    "listening": False,
                    "speaking": self.speaking,
                    "muted": self.muted,
                    "language": None,
                    "last_error": None,
                },
            )()

        def process_voice_turn(self):
            self.turns += 1
            return VoiceTurnResult(status="ok", transcript="Namaste", response="Hello from voice")

        def close(self):
            self.closed = True

    llm = FakeLLM()
    voice = FakeVoiceManager()
    session, outputs = _session(
        tmp_path,
        llm,
        [
            "/voice",
            "/voice start",
            "/voice status",
            "",
            "/voice mute",
            "/voice unmute",
            "/voice stop-speech",
            "/voice stop",
            "/voice status",
            "/exit",
        ],
        voice_manager=voice,
    )
    session.run()

    assert VOICE_HELP_TEXT.rstrip() in outputs
    assert any("Voice interaction started" in line for line in outputs)
    assert "Voice active: yes" in outputs
    assert "You (voice): Namaste" in outputs
    assert "ULTRON: Hello from voice" in outputs
    assert "Microphone muted." in outputs
    assert "Microphone unmuted." in outputs
    assert "Speech stopped." in outputs
    assert "Voice interaction stopped." in outputs
    assert "Voice active: no" in outputs
    assert voice.turns == 1
    assert voice.closed is True


def test_terminal_computer_screen_apps_system_commands(tmp_path):
    class FakeCap:
        def capture_region(self, region=None, *, resolution=None):
            return 1280, 720, b"\x89PNG\r\n\x1a\npng"

    class FakeWin:
        def get_active_window(self):
            return ActiveWindowInfo(
                title="ULTRON Terminal",
                hwnd=55,
                process_name="wt.exe",
                pid=1111,
                left=0,
                top=0,
                right=1200,
                bottom=800,
            )

    class FakeProc:
        def launch(self, executable, args=()):
            return 7777

        def is_running(self, pid):
            return True

        def list_processes(self):
            return [RunningAppInfo(pid=7777, name="notepad.exe")]

        def close_gracefully(self, target_name, *, timeout=3.0):
            raise AssertionError("not called")

    class FakeMon(SystemMonitor):
        def get_status(self, *, disk_path=None):
            return SystemStatus("Windows 11", "3.12.10", 10.0, 4096.0, 16384.0, 25.0, 100.0, 500.0, 1000)

    ws = tmp_path / "ws"
    ws.mkdir()
    exec_eng = ExecutionEngine()
    screen = ScreenObserver(capture_backend=FakeCap(), window_inspector=FakeWin())
    comp = ComputerAutomation(
        execution_engine=exec_eng,
        screen_observer=screen,
        application_manager=ApplicationManager(
            registry={"notepad": ("notepad.exe",)},
            backend=FakeProc(),
            screen_observer=screen,
        ),
        file_manager=WorkspaceFileManager(allowed_roots=[ws]),
        system_monitor=FakeMon(),
    )
    orch = Orchestrator(
        settings=_settings(tmp_path),
        execution_engine=exec_eng,
        llm_manager=FakeLLM(),
        computer=comp,
    )
    inputs = [
        "/screen",
        "/screen active",
        "/screen capture",
        "/screen invalid",
        "/apps",
        "/apps list",
        "/apps open notepad",
        "/system status",
        "/system bad",
        "/computer status",
        "/computer bad",
        "/exit",
    ]
    outputs = []
    session = build_application(
        settings=_settings(tmp_path),
        orchestrator=orch,
        reader=lambda prompt="": inputs.pop(0),
        writer=outputs.append,
    )
    session.run()

    assert SCREEN_HELP_TEXT.rstrip() in outputs
    assert "Active window: ULTRON Terminal" in outputs
    assert any(line.startswith("Captured primary_display: 1280x720") for line in outputs)
    assert APPS_HELP_TEXT.rstrip() in outputs
    assert "notepad.exe (PID 7777)" in outputs
    assert any("Permission denied for LAUNCH_APPLICATION" in line for line in outputs)
    assert "OS: Windows 11 (Python 3.12.10)" in outputs
    assert SYSTEM_HELP_TEXT.rstrip() in outputs
    assert any(line.startswith("Approved workspace roots:") for line in outputs)
    assert COMPUTER_HELP_TEXT.rstrip() in outputs

    # Grant LAUNCH_APPLICATION and confirm /apps open succeeds cleanly.
    exec_eng.permission_engine.grant(Action.LAUNCH_APPLICATION)
    inputs2 = ["/apps open notepad", "/exit"]
    outputs2 = []
    session2 = build_application(
        settings=_settings(tmp_path),
        orchestrator=orch,
        reader=lambda prompt="": inputs2.pop(0),
        writer=outputs2.append,
    )
    session2.run()
    assert any(line.startswith("Launched notepad (PID 7777)") for line in outputs2)


def test_terminal_natural_language_routes_through_real_session_path(tmp_path):
    class CountingCap:
        def __init__(self):
            self.calls = 0

        def capture_region(self, region=None, *, resolution=None):
            self.calls += 1
            return 1920, 1080, b"\x89PNG\r\n\x1a\npng"

    class CountingWin:
        def __init__(self):
            self.calls = 0

        def get_active_window(self):
            self.calls += 1
            return ActiveWindowInfo(
                title="Terminal - ULTRON",
                hwnd=77,
                process_name="wt.exe",
                pid=2222,
                left=0,
                top=0,
                right=1280,
                bottom=720,
            )

    class CountingProc:
        def __init__(self):
            self.list_calls = 0

        def launch(self, executable, args=()):
            return 8888

        def is_running(self, pid):
            return True

        def list_processes(self):
            self.list_calls += 1
            return [RunningAppInfo(pid=8888, name="real_terminal_app.exe")]

        def close_gracefully(self, target_name, *, timeout=3.0):
            raise AssertionError("not called")

    class CountingMon(SystemMonitor):
        def __init__(self):
            self.calls = 0

        def get_status(self, *, disk_path=None):
            self.calls += 1
            return SystemStatus("Windows 11", "3.12.10", 8.5, 4096.0, 16384.0, 25.0, 120.0, 500.0, 1200)

    ws = tmp_path / "ws"
    ws.mkdir()
    cap = CountingCap()
    win = CountingWin()
    proc = CountingProc()
    mon = CountingMon()
    exec_eng = ExecutionEngine()
    screen = ScreenObserver(capture_backend=cap, window_inspector=win)
    comp = ComputerAutomation(
        execution_engine=exec_eng,
        screen_observer=screen,
        application_manager=ApplicationManager(
            registry={"notepad": ("notepad.exe",), "vscode": ("notepad.exe",)},
            backend=proc,
            screen_observer=screen,
        ),
        file_manager=WorkspaceFileManager(allowed_roots=[ws]),
        system_monitor=mon,
    )
    llm = FakeLLM(response="Normal LLM explanation")
    orch = Orchestrator(
        settings=_settings(tmp_path),
        execution_engine=exec_eng,
        llm_manager=llm,
        computer=comp,
    )

    inputs = [
        "apps list",
        "show running apps",
        "list installed applications",
        "Check my CPU and RAM",
        "Show system status",
        "Which application is active?",
        "What's open on my screen?",
        "Take a screenshot",
        "Open VS Code.",
        "How do I write a unit test in Python?",
        "/exit",
    ]
    outputs = []
    session = build_application(
        settings=_settings(tmp_path),
        orchestrator=orch,
        reader=lambda prompt="": inputs.pop(0),
        writer=outputs.append,
    )
    session.run()

    assert proc.list_calls == 3
    assert mon.calls == 2
    assert win.calls == 1
    assert cap.calls == 1
    assert len(llm.prompts) == 1
    assert "How do I write a unit test in Python?" in llm.prompts[0]

    assert any("ULTRON: Running applications: real_terminal_app.exe (PID 8888)" == line for line in outputs)
    assert any(line.startswith("ULTRON: Installed registered applications:") for line in outputs)
    assert any("CPU 8.5%" in line and "4096.0/16384.0 MB" in line for line in outputs)
    assert any("ULTRON: Active window: Terminal - ULTRON (wt.exe, PID 2222" in line for line in outputs)
    assert any("ULTRON: Captured primary_display (1920x1080" in line for line in outputs)
    assert any("ULTRON: Permission denied for LAUNCH_APPLICATION." == line for line in outputs)
    assert "ULTRON: Normal LLM explanation" in outputs


def test_terminal_permissions_commands_persistence_and_confirmations(tmp_path):
    class FakeCloseProc:
        def __init__(self):
            self.closed = []

        def launch(self, executable, args=()):
            return 7777

        def is_running(self, pid):
            return True

        def list_processes(self):
            return [RunningAppInfo(pid=7777, name="notepad.exe")]

        def close_gracefully(self, target_name, *, timeout=3.0):
            self.closed.append(target_name)
            return AppCloseResult(target=target_name, closed_pids=[7777], remaining_pids=[], verified=True)

    settings = _settings(tmp_path)
    proc = FakeCloseProc()
    llm = FakeLLM()

    # Session 1: inspect permissions, test permanent confirmation cancel + confirm,
    # one-time grant, temporary grant, sensitive close confirmation, revoke-temporary, and audit.
    session1_inputs = [
        "/permissions",
        "/permissions list",
        "/permissions grant CLOSE_APPLICATION permanent",
        "/permissions grant LAUNCH_APPLICATION permanent",
        "no",
        "/permissions grant LAUNCH_APPLICATION permanent",
        "yes",
        "/permissions grant MOUSE_CONTROL temporary 60",
        "/permissions grant CLOSE_APPLICATION one-time notepad.exe",
        "/apps close notepad.exe",
        "no",
        "/apps close notepad.exe",
        "yes",
        "/apps close notepad.exe",
        "/permissions revoke-temporary",
        "/permissions audit 20",
        "/exit",
    ]
    out1 = []
    session1 = build_application(
        settings=settings,
        llm_manager=llm,
        reader=lambda prompt="": session1_inputs.pop(0),
        writer=out1.append,
    )
    session1.orchestrator.computer._apps = ApplicationManager(
        registry={"notepad": ("notepad.exe",)},
        backend=proc,
        screen_observer=session1.orchestrator.computer.screen_observer,
    )
    session1.run()

    assert PERMISSIONS_HELP_TEXT.rstrip() in out1
    assert "Permanent grants are not allowed for SENSITIVE actions." in out1
    assert "Permanent grant cancelled." in out1
    assert "Granted LAUNCH_APPLICATION (permanent)." in out1
    assert "Application close cancelled." in out1
    assert "Closed notepad.exe (PIDs: [7777])." in out1
    assert proc.closed == ["notepad.exe"]
    assert "Permission denied for CLOSE_APPLICATION." in out1
    assert any("Revoked 1 temporary/one-time permission(s)." == line for line in out1)
    assert any("EXECUTION_AUTHORIZED CLOSE_APPLICATION" in line for line in out1)

    # Session 2 (restart): LAUNCH_APPLICATION permanent grant must still be active;
    # test /permissions revoke-all preserves default SAFE permissions.
    session2_inputs = [
        "/permissions list",
        "/permissions revoke-all",
        "no",
        "/permissions revoke-all",
        "yes",
        "/permissions list",
        "/exit",
    ]
    out2 = []
    session2 = build_application(
        settings=settings,
        llm_manager=llm,
        reader=lambda prompt="": session2_inputs.pop(0),
        writer=out2.append,
    )
    session2.run()

    assert any("LAUNCH_APPLICATION | tier=CONTROLLED | type=permanent" in line for line in out2)
    assert "Revoke-all cancelled." in out2
    assert any("Revoked 1 user-granted permission(s). Default SAFE permissions preserved." == line for line in out2)
    assert any("CAPTURE_SCREEN | tier=SAFE | type=default_safe" in line for line in out2)


def test_terminal_one_time_launch_grant_requires_target_and_matches_natural_language(tmp_path):
    class FakeLaunchProc:
        def __init__(self):
            self.launched = []

        def launch(self, executable, args=()):
            self.launched.append((executable, tuple(args)))
            return 4242

        def is_running(self, pid):
            return True

        def list_processes(self):
            return []

        def close_gracefully(self, target_name, *, timeout=3.0):
            return AppCloseResult(target=target_name, closed_pids=[], remaining_pids=[], verified=True)

    settings = _settings(tmp_path)
    proc = FakeLaunchProc()
    llm = FakeLLM()
    inputs = [
        "/permissions grant LAUNCH_APPLICATION one-time",
        "/permissions list",
        "/permissions grant LAUNCH_APPLICATION one-time Notepad",
        "Open Calculator.",
        "Open Notepad.",
        "Open Notepad.",
        "/permissions list",
        "/exit",
    ]
    outputs = []
    session = build_application(
        settings=settings,
        llm_manager=llm,
        reader=lambda prompt="": inputs.pop(0),
        writer=outputs.append,
    )
    session.orchestrator.computer._apps = ApplicationManager(
        registry={"notepad": ("notepad.exe",), "calculator": ("calc.exe",)},
        backend=proc,
        screen_observer=session.orchestrator.computer.screen_observer,
    )
    session.run()

    # 1. Targetless one-time LAUNCH_APPLICATION grant is rejected cleanly and nothing is stored.
    assert any("An explicit target is required for one-time LAUNCH_APPLICATION grants." == line for line in outputs)
    assert any("example: /permissions grant LAUNCH_APPLICATION one-time Notepad" in line for line in outputs)
    assert llm.prompts == []

    # 2. Explicit Notepad grant succeeds (normalized to notepad) and authorizes Open Notepad. once.
    assert "Granted LAUNCH_APPLICATION (one_time, target=notepad)." in outputs
    assert len(proc.launched) == 1
    assert proc.launched[0][0].lower().endswith("notepad.exe")
    assert outputs.count("ULTRON: Permission denied for LAUNCH_APPLICATION.") == 2  # Open Calculator. + second Open Notepad.
    assert any(
        line.startswith("ULTRON: Launched ") and "(PID 4242)." in line and "notepad" in line.lower()
        for line in outputs
    )
    assert not any("LAUNCH_APPLICATION | tier=CONTROLLED | type=one_time" in line for line in outputs)
