import time
from pathlib import Path

import pytest

from automation.computer import ComputerAutomation
from brain.llm_manager import LLMResult
from core.execution_engine import ExecutionEngine
from core.orchestrator import Orchestrator
from core.permissions import Action, PermissionEngine, PermissionTier
from system.application_manager import (
    AppCloseResult,
    ApplicationConfirmationError,
    ApplicationManager,
    ApplicationValidationError,
    RunningAppInfo,
)
from system.file_manager import (
    FileConfirmationError,
    FileManagerError,
    FileSecurityError,
    WorkspaceFileManager,
)
from system.keyboard_controller import (
    KeyboardController,
    KeyboardTimeoutError,
    KeyboardValidationError,
)
from system.monitoring import SystemMonitor, SystemStatus
from system.mouse_controller import (
    MouseController,
    MouseTimeoutError,
    MouseValidationError,
)
from system.screen_observer import (
    ActiveWindowInfo,
    ScreenObservationError,
    ScreenObserver,
)


@pytest.fixture(autouse=True)
def _isolated_computer_db(tmp_path, monkeypatch):
    monkeypatch.setenv("ULTRON_DB_PATH", str(tmp_path / "computer_isolated.db"))


class FakeCaptureBackend:
    def __init__(self, *, fail=False):
        self.fail = fail
        self.calls = []

    def capture_region(self, region=None, *, resolution=None):
        self.calls.append((region, resolution))
        if self.fail:
            raise ScreenObservationError("No primary display is available for capture.")
        w, h = resolution if resolution else (1280, 720)
        return w, h, b"\x89PNG\r\n\x1a\nfake-png-bytes"


class FakeWindowInspector:
    def __init__(self, *, window=None, fail=False):
        self.fail = fail
        self.window = window or ActiveWindowInfo(
            title="main.py - Visual Studio Code",
            hwnd=101,
            process_name="Code.exe",
            pid=4242,
            left=10,
            top=20,
            right=1010,
            bottom=720,
        )

    def get_active_window(self):
        if self.fail:
            raise ScreenObservationError("No active foreground window.")
        return self.window


class FakeMouseBackend:
    def __init__(self, *, delay=0.0, mismatch=False):
        self.pos = (100, 100)
        self.delay = delay
        self.mismatch = mismatch
        self.clicks = []
        self.scrolls = []

    def get_position(self):
        return (0, 0) if self.mismatch else self.pos

    def get_bounds(self):
        return (0, 0, 1920, 1080)

    def move(self, x: int, y: int):
        if self.delay:
            time.sleep(self.delay)
        self.pos = (x, y)

    def click(self, button: str, count: int = 1):
        self.clicks.append((button, count))

    def scroll(self, clicks: int):
        self.scrolls.append(clicks)


class FakeKeyboardBackend:
    def __init__(self, *, delay=0.0):
        self.delay = delay
        self.typed = []
        self.pressed = []
        self.hotkeys = []

    def type_text(self, text: str, *, interval: float = 0.0):
        if self.delay:
            time.sleep(self.delay)
        self.typed.append((text, interval))

    def press_key(self, key: str):
        self.pressed.append(key)

    def hotkey(self, keys):
        self.hotkeys.append(tuple(keys))


class FakeProcessBackend:
    def __init__(self):
        self.launched = []
        self.closed = []
        self.running_pids = {9001}

    def launch(self, executable: str, args=()):
        self.launched.append((executable, tuple(args)))
        return 9001

    def is_running(self, pid: int) -> bool:
        return pid in self.running_pids

    def list_processes(self):
        return [
            RunningAppInfo(pid=9001, name="Code.exe"),
            RunningAppInfo(pid=100, name="svchost.exe"),
            RunningAppInfo(pid=9002, name="notepad.exe"),
        ]

    def close_gracefully(self, target_name: str, *, timeout: float = 3.0):
        self.closed.append(target_name)
        return AppCloseResult(
            target=target_name,
            closed_pids=[9002],
            remaining_pids=[],
            verified=True,
        )


class FakeSystemMonitor(SystemMonitor):
    def get_status(self, *, disk_path=None):
        return SystemStatus(
            os_name="Windows 11",
            python_version="3.12.10",
            cpu_percent=12.5,
            memory_used_mb=6144.0,
            memory_total_mb=16384.0,
            memory_percent=37.5,
            disk_free_gb=120.5,
            disk_total_gb=512.0,
            uptime_seconds=3600,
        )


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt, **overrides):
        self.prompts.append(prompt)
        return LLMResult(response="LLM reply", status="ok", raw={"response": "LLM reply", "done": True})


def test_screen_observer_capture_and_failures():
    observer = ScreenObserver(
        default_resolution=(800, 600),
        capture_backend=FakeCaptureBackend(),
        window_inspector=FakeWindowInspector(),
    )
    shot = observer.capture_primary_display()
    assert shot.scope == "primary_display"
    assert shot.width == 800
    assert shot.height == 600
    assert shot.format == "PNG"
    assert shot.image_bytes.startswith(b"\x89PNG")

    active_shot = observer.capture_active_window(resolution=(640, 480))
    assert active_shot.scope == "active_window"
    assert active_shot.active_window.process_name == "Code.exe"
    assert active_shot.width == 640

    failing_observer = ScreenObserver(
        capture_backend=FakeCaptureBackend(fail=True),
        window_inspector=FakeWindowInspector(fail=True),
    )
    with pytest.raises(ScreenObservationError):
        failing_observer.capture_primary_display()
    with pytest.raises(ScreenObservationError):
        failing_observer.get_active_window()


def test_mouse_controller_validation_verification_and_timeout():
    mouse = MouseController(backend=FakeMouseBackend(), default_timeout=2.0)
    res = mouse.move(320, 240)
    assert res.verified is True
    assert (res.x, res.y) == (320, 240)

    click_res = mouse.double_click(400, 300, button="left")
    assert click_res.verified is True
    assert click_res.clicks == 2
    assert mouse.scroll(-3).clicks == -3

    with pytest.raises(MouseValidationError):
        mouse.move(5000, 100)
    with pytest.raises(MouseValidationError):
        mouse.move(True, 10)  # type: ignore[arg-type]
    with pytest.raises(MouseValidationError):
        mouse.click(button="invalid")
    with pytest.raises(MouseValidationError):
        mouse.scroll(0)

    slow_mouse = MouseController(backend=FakeMouseBackend(delay=0.3), default_timeout=0.05)
    with pytest.raises(MouseTimeoutError):
        slow_mouse.move(10, 10)

    unverified_mouse = MouseController(backend=FakeMouseBackend(mismatch=True))
    assert unverified_mouse.move(50, 50).verified is False


def test_keyboard_controller_validation_and_timeout():
    import ctypes
    import sys
    from system.keyboard_controller import _INPUT as KEY_INPUT
    from system.mouse_controller import _INPUT as MOUSE_INPUT

    if sys.platform == "win32" and ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(KEY_INPUT) == ctypes.sizeof(MOUSE_INPUT) == 40

    backend = FakeKeyboardBackend()
    keyboard = KeyboardController(backend=backend, default_timeout=2.0)

    typed = keyboard.type_text("Hello ULTRON")
    assert typed.verified is True
    assert backend.typed == [("Hello ULTRON", 0.0)]

    assert keyboard.press_key("enter").detail == "enter"
    assert keyboard.hotkey("ctrl", "s").detail == "ctrl+s"

    with pytest.raises(KeyboardValidationError):
        keyboard.type_text("")
    with pytest.raises(KeyboardValidationError):
        keyboard.press_key("not_a_real_key")
    with pytest.raises(KeyboardValidationError):
        keyboard.hotkey()

    slow_kb = KeyboardController(backend=FakeKeyboardBackend(delay=0.3), default_timeout=0.05)
    with pytest.raises(KeyboardTimeoutError):
        slow_kb.type_text("slow")


def test_application_manager_validation_safety_and_confirmation():
    backend = FakeProcessBackend()
    apps = ApplicationManager(
        registry={"notepad": ("notepad.exe",), "vscode": ("notepad.exe",)},
        backend=backend,
        screen_observer=ScreenObserver(
            capture_backend=FakeCaptureBackend(),
            window_inspector=FakeWindowInspector(),
        ),
    )

    launch = apps.launch_application("notepad")
    assert launch.verified is True
    assert launch.pid == 9001

    running = apps.list_running_applications()
    names = [item.name for item in running]
    assert "Code.exe" in names
    assert "svchost.exe" not in names

    with pytest.raises(ApplicationValidationError):
        apps.launch_application("notepad && calc")
    with pytest.raises(ApplicationValidationError):
        apps.launch_application("unknown_unregistered_app_xyz")
    with pytest.raises(ApplicationValidationError):
        apps.close_application("lsass.exe", confirmed=True)
    with pytest.raises(ApplicationConfirmationError):
        apps.close_application("notepad.exe", confirmed=False)

    closed = apps.close_application("notepad.exe", confirmed=True)
    assert closed.verified is True
    assert closed.closed_pids == [9002]


def test_file_manager_workspace_operations_and_security(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_outside = outside / "secret.txt"
    secret_outside.write_text("hidden", encoding="utf-8")

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    fm = WorkspaceFileManager(allowed_roots=[workspace])

    assert not hasattr(fm, "delete_file")

    notes_dir = fm.create_folder("notes")
    assert notes_dir.is_dir()

    file_a = fm.create_text_file("notes/todo.txt", "Milestone 6 notes")
    assert fm.read_text_file("notes/todo.txt") == "Milestone 6 notes"

    with pytest.raises(FileManagerError):
        fm.create_text_file("notes/todo.txt", "changed")
    with pytest.raises(FileConfirmationError):
        fm.create_text_file("notes/todo.txt", "changed", overwrite=True, confirmed=False)
    fm.create_text_file("notes/todo.txt", "updated", overwrite=True, confirmed=True)
    assert fm.read_text_file("notes/todo.txt") == "updated"

    copied = fm.copy_file("notes/todo.txt", "notes/todo_copy.txt")
    assert copied.is_file()
    moved = fm.move_file("notes/todo_copy.txt", "notes/moved.txt")
    assert moved.is_file()
    renamed = fm.rename_file("notes/moved.txt", "final.txt")
    assert renamed.name == "final.txt"

    listing = [entry.name for entry in fm.list_directory("notes")]
    assert listing == ["final.txt", "todo.txt"]
    assert [entry.name for entry in fm.search_files("*final*")] == ["final.txt"]

    # Path traversal and protected system paths must be blocked.
    with pytest.raises(FileSecurityError):
        fm.read_text_file("../outside/secret.txt")
    with pytest.raises(FileSecurityError):
        fm.read_text_file("C:/Windows/System32/drivers/etc/hosts")
    with pytest.raises(FileSecurityError):
        fm.create_text_file(".env", "API_KEY=123")
    (workspace / "leak.txt").write_text("api_key=supersecret123", encoding="utf-8")
    with pytest.raises(FileSecurityError):
        fm.read_text_file("leak.txt")


def test_permissions_tiers_confirmation_and_execution_timeouts(tmp_path):
    perm = PermissionEngine()
    assert perm.tier_for(Action.CAPTURE_SCREEN) == PermissionTier.SAFE
    assert perm.tier_for(Action.LAUNCH_APPLICATION) == PermissionTier.CONTROLLED
    assert perm.tier_for(Action.OVERWRITE_FILE) == PermissionTier.SENSITIVE
    assert perm.is_allowed(Action.CAPTURE_SCREEN) is True
    assert perm.is_allowed(Action.LAUNCH_APPLICATION) is False
    assert perm.requires_confirmation(Action.OVERWRITE_FILE) is True

    engine = ExecutionEngine(permission_engine=perm, default_timeout=0.05)

    def slow_handler(**_kwargs):
        time.sleep(0.25)
        return {"verified": True}

    engine.register_handler(Action.READ_SYSTEM_INFO, slow_handler)
    timeout_res = engine.execute(Action.READ_SYSTEM_INFO, target="host")
    assert timeout_res["status"] == "timeout"
    assert timeout_res["action_id"]
    assert timeout_res["timestamp"]

    workspace = tmp_path / "ws"
    workspace.mkdir()
    comp = ComputerAutomation(
        execution_engine=ExecutionEngine(permission_engine=PermissionEngine()),
        screen_observer=ScreenObserver(
            capture_backend=FakeCaptureBackend(),
            window_inspector=FakeWindowInspector(),
        ),
        mouse_controller=MouseController(backend=FakeMouseBackend()),
        keyboard_controller=KeyboardController(backend=FakeKeyboardBackend()),
        application_manager=ApplicationManager(
            registry={"notepad": ("notepad.exe",)},
            backend=FakeProcessBackend(),
        ),
        file_manager=WorkspaceFileManager(allowed_roots=[workspace]),
        system_monitor=FakeSystemMonitor(),
    )

    # Controlled action denied by default.
    denied = comp.run_action(Action.LAUNCH_APPLICATION, target="notepad")
    assert denied["status"] == "denied"
    assert denied["verified"] is False

    # Grant and verify structured result.
    comp.execution_engine.permission_engine.grant(Action.LAUNCH_APPLICATION)
    launched = comp.run_action(Action.LAUNCH_APPLICATION, target="notepad")
    assert launched["status"] == "success"
    assert launched["verified"] is True
    assert launched["action_name"] == "LAUNCH_APPLICATION"
    assert launched["target"] == "notepad"

    # Overwriting existing file escalates to SENSITIVE confirmation requirement.
    comp.execution_engine.permission_engine.grant(Action.WRITE_WORKSPACE_FILES)
    comp.execution_engine.permission_engine.grant(Action.OVERWRITE_FILE)
    comp.run_action(
        Action.WRITE_WORKSPACE_FILES,
        target="note.txt",
        operation="create_text_file",
        content="v1",
    )
    need_confirm = comp.run_action(
        Action.WRITE_WORKSPACE_FILES,
        target="note.txt",
        operation="create_text_file",
        content="v2",
        overwrite=True,
        confirmed=False,
    )
    assert need_confirm["status"] == "confirmation_required"
    # Bare confirmed=True without a bound token must not be trusted.
    bare_bool = comp.run_action(
        Action.WRITE_WORKSPACE_FILES,
        target="note.txt",
        operation="create_text_file",
        content="v2",
        overwrite=True,
        confirmed=True,
    )
    assert bare_bool["status"] == "confirmation_required"

    req_id = "overwrite-note-1"
    token = comp.execution_engine.permission_engine.create_confirmation(
        Action.OVERWRITE_FILE,
        target="note.txt",
        request_id=req_id,
    )
    ok_overwrite = comp.run_action(
        Action.WRITE_WORKSPACE_FILES,
        target="note.txt",
        operation="create_text_file",
        content="v2",
        overwrite=True,
        confirmation_token=token,
        request_id=req_id,
    )
    assert ok_overwrite["status"] == "success"
    assert comp.file_manager.read_text_file("note.txt") == "v2"


def test_orchestrator_computer_integration_and_permission_safety(tmp_path, monkeypatch):
    monkeypatch.setenv("ULTRON_DB_PATH", str(tmp_path / "orch_comp.db"))
    ws = tmp_path / "ws"
    ws.mkdir()
    exec_eng = ExecutionEngine()
    comp = ComputerAutomation(
        execution_engine=exec_eng,
        screen_observer=ScreenObserver(
            capture_backend=FakeCaptureBackend(),
            window_inspector=FakeWindowInspector(),
        ),
        mouse_controller=MouseController(backend=FakeMouseBackend()),
        keyboard_controller=KeyboardController(backend=FakeKeyboardBackend()),
        application_manager=ApplicationManager(
            registry={"vscode": ("notepad.exe",), "explorer": ("explorer.exe",)},
            backend=FakeProcessBackend(),
        ),
        file_manager=WorkspaceFileManager(allowed_roots=[ws]),
        system_monitor=FakeSystemMonitor(),
    )
    llm = FakeLLM()
    orchestrator = Orchestrator(
        execution_engine=exec_eng,
        llm_manager=llm,
        computer=comp,
    )

    # SAFE action works via natural language request without hitting LLM.
    win_outcome = orchestrator.process_input("Show me my active window.")
    assert win_outcome["status"] == "COMPLETED"
    assert "Code.exe" in win_outcome["result"]["response"]
    assert llm.prompts == []

    # CONTROLLED action via natural language MUST NOT bypass PermissionEngine.
    denied_outcome = orchestrator.process_input("Open VS Code.")
    assert denied_outcome["status"] == "FAILED"
    assert "Permission denied" in denied_outcome["error"]

    exec_eng.permission_engine.grant(Action.LAUNCH_APPLICATION)
    opened = orchestrator.process_input("Open VS Code.")
    assert opened["status"] == "COMPLETED"
    assert "Launched" in opened["result"]["response"]

    # Arbitrary code/shell requests are never executed as computer actions.
    normal = orchestrator.process_input("Run python -c 'import os'")
    assert normal["status"] == "COMPLETED"
    assert len(llm.prompts) == 1


def test_natural_language_apps_and_status_routing_never_fabricates(tmp_path, monkeypatch):
    monkeypatch.setenv("ULTRON_DB_PATH", str(tmp_path / "nl_routing.db"))
    ws = tmp_path / "ws"
    ws.mkdir()

    class CountingProcessBackend(FakeProcessBackend):
        def __init__(self):
            super().__init__()
            self.list_calls = 0

        def list_processes(self):
            self.list_calls += 1
            return [
                RunningAppInfo(pid=1234, name="custom_real_app.exe"),
                RunningAppInfo(pid=5678, name="svchost.exe"),
            ]

    proc_backend = CountingProcessBackend()
    exec_eng = ExecutionEngine()
    comp = ComputerAutomation(
        execution_engine=exec_eng,
        screen_observer=ScreenObserver(
            capture_backend=FakeCaptureBackend(),
            window_inspector=FakeWindowInspector(),
        ),
        mouse_controller=MouseController(backend=FakeMouseBackend()),
        keyboard_controller=KeyboardController(backend=FakeKeyboardBackend()),
        application_manager=ApplicationManager(
            registry={"notepad": ("notepad.exe",), "vscode": ("notepad.exe",)},
            backend=proc_backend,
        ),
        file_manager=WorkspaceFileManager(allowed_roots=[ws]),
        system_monitor=FakeSystemMonitor(),
    )
    llm = FakeLLM()
    orchestrator = Orchestrator(
        execution_engine=exec_eng,
        llm_manager=llm,
        computer=comp,
    )

    # "apps list" must invoke ApplicationManager, not LLM.
    apps_res = orchestrator.process_input("apps list")
    assert apps_res["status"] == "COMPLETED"
    assert proc_backend.list_calls == 1
    assert "custom_real_app.exe (PID 1234)" in apps_res["result"]["response"]
    assert "svchost.exe" not in apps_res["result"]["response"]
    assert llm.prompts == []

    # "show running apps" and "What's open on my screen?" invoke the same handler.
    show_res = orchestrator.process_input("show running apps")
    assert show_res["status"] == "COMPLETED"
    assert proc_backend.list_calls == 2
    assert "custom_real_app.exe (PID 1234)" in show_res["result"]["response"]

    screen_apps_res = orchestrator.process_input("What's open on my screen?")
    assert screen_apps_res["status"] == "COMPLETED"
    assert proc_backend.list_calls == 3

    # Installed/running query invokes real handlers and does not hit LLM.
    both_res = orchestrator.process_input("List my installed/running applications.")
    assert both_res["status"] == "COMPLETED"
    assert "Running applications:" in both_res["result"]["response"]
    assert "Installed registered applications:" in both_res["result"]["response"]
    assert llm.prompts == []

    # Active app, screenshot, CPU/RAM, and computer status route deterministically.
    active_res = orchestrator.process_input("Which application is active?")
    assert active_res["status"] == "COMPLETED"
    assert "Code.exe" in active_res["result"]["response"]

    shot_res = orchestrator.process_input("Take a screenshot.")
    assert shot_res["status"] == "COMPLETED"
    assert "Captured primary_display" in shot_res["result"]["response"]

    cpu_res = orchestrator.process_input("Check my CPU and RAM.")
    assert cpu_res["status"] == "COMPLETED"
    assert "CPU 12.5%" in cpu_res["result"]["response"]
    assert "6144.0/16384.0 MB" in cpu_res["result"]["response"]

    comp_res = orchestrator.process_input("Show my computer status.")
    assert comp_res["status"] == "COMPLETED"
    assert "Approved workspaces:" in comp_res["result"]["response"]
    assert "SAFE:" in comp_res["result"]["response"]

    # Project folder launch is blocked until LAUNCH_APPLICATION is granted.
    folder_denied = orchestrator.process_input("Open my ULTRON project folder.")
    assert folder_denied["status"] == "FAILED"
    assert "Permission denied" in folder_denied["error"]

    # Unrelated conversation still uses the LLM.
    chat_res = orchestrator.process_input("Explain why unit tests matter.")
    assert chat_res["status"] == "COMPLETED"
    assert chat_res["result"]["response"] == "LLM reply"
    assert len(llm.prompts) == 1


def test_natural_language_tool_failures_and_revoked_permissions(tmp_path, monkeypatch):
    monkeypatch.setenv("ULTRON_DB_PATH", str(tmp_path / "nl_fail.db"))
    ws = tmp_path / "ws"
    ws.mkdir()

    class EmptyProcessBackend(FakeProcessBackend):
        def list_processes(self):
            return []

    exec_eng = ExecutionEngine()
    comp = ComputerAutomation(
        execution_engine=exec_eng,
        screen_observer=ScreenObserver(
            capture_backend=FakeCaptureBackend(fail=True),
            window_inspector=FakeWindowInspector(fail=True),
        ),
        application_manager=ApplicationManager(
            registry={},
            backend=EmptyProcessBackend(),
        ),
        file_manager=WorkspaceFileManager(allowed_roots=[ws]),
        system_monitor=FakeSystemMonitor(),
    )
    llm = FakeLLM()
    orchestrator = Orchestrator(execution_engine=exec_eng, llm_manager=llm, computer=comp)

    # Empty running app list is reported honestly, never fabricated.
    empty_res = orchestrator.process_input("apps list")
    assert empty_res["status"] == "COMPLETED"
    assert "none detected" in empty_res["result"]["response"].lower()
    assert llm.prompts == []

    # Missing/uninstalled application reports failure honestly when permitted.
    exec_eng.permission_engine.grant(Action.LAUNCH_APPLICATION)
    missing_app = orchestrator.process_input("Open app nonexistent_app_xyz")
    assert missing_app["status"] == "FAILED"
    assert "not recognized or installed" in missing_app["error"]
    assert llm.prompts == []

    # Screen capture failure is reported honestly without LLM fallback.
    shot_fail = orchestrator.process_input("Take a screenshot.")
    assert shot_fail["status"] == "FAILED"
    assert "No primary display" in shot_fail["error"]
    assert llm.prompts == []

    # Revoking READ_SYSTEM_INFO rejects "apps list" cleanly.
    exec_eng.permission_engine.revoke(Action.READ_SYSTEM_INFO)
    revoked_res = orchestrator.process_input("apps list")
    assert revoked_res["status"] == "FAILED"
    assert "Permission denied for READ_SYSTEM_INFO" in revoked_res["error"]
    assert llm.prompts == []


def test_application_manager_h4_strict_allowlist_and_arg_validation(tmp_path):
    """Regression suite proving H4: no interpreters, shells, untrusted paths, or unsafe args."""
    import os
    from system.application_manager import (
        ALLOWED_EXECUTABLE_NAMES,
        BLOCKED_EXECUTABLES,
        DEFAULT_APP_REGISTRY,
        _safe_subprocess_env,
    )

    backend = FakeProcessBackend()
    apps = ApplicationManager(backend=backend)

    # 1. Default registry must NOT expose terminal/cmd/shell aliases or .cmd shims.
    assert "terminal" not in DEFAULT_APP_REGISTRY
    for key, cands in DEFAULT_APP_REGISTRY.items():
        for cand in cands:
            low = cand.lower()
            assert not low.endswith((".cmd", ".bat", ".ps1", ".vbs"))
            assert Path(low).name not in BLOCKED_EXECUTABLES
    assert "cmd.exe" in BLOCKED_EXECUTABLES
    assert "powershell.exe" in BLOCKED_EXECUTABLES
    assert "python.exe" in BLOCKED_EXECUTABLES
    assert "wt.exe" in BLOCKED_EXECUTABLES
    assert "cmd.exe" not in ALLOWED_EXECUTABLE_NAMES
    assert "powershell.exe" not in ALLOWED_EXECUTABLE_NAMES
    assert "python.exe" not in ALLOWED_EXECUTABLE_NAMES

    # 2. Direct attempts to launch interpreters, shells, script hosts, and terminal are denied.
    for blocked in (
        "terminal",
        "cmd",
        "cmd.exe",
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
        "wt.exe",
        "bash.exe",
        "wsl.exe",
        "python",
        "python.exe",
        "py.exe",
        "node.exe",
        "wscript.exe",
        "cscript.exe",
        "mshta.exe",
        "rundll32.exe",
        "regsvr32.exe",
        "certutil.exe",
        r"C:\Windows\System32\cmd.exe",
        r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
    ):
        with pytest.raises(ApplicationValidationError):
            apps.launch_application(blocked)

    # 3. Even if injected via custom registry, blocked interpreters, .cmd shims, and untrusted paths fail!
    fake_notepad = tmp_path / "notepad.exe"
    fake_notepad.write_bytes(b"MZ")
    fake_cmd = tmp_path / "code.cmd"
    fake_cmd.write_text("@echo off\r\ncalc.exe\r\n", encoding="utf-8")
    evil_apps = ApplicationManager(
        registry={
            "sneaky_cmd": ("cmd.exe",),
            "sneaky_ps": ("powershell.exe",),
            "sneaky_py": ("python.exe",),
            "sneaky_shim": (str(fake_cmd),),
            "spoofed_notepad": (str(fake_notepad),),
        },
        backend=backend,
    )
    for alias in ("sneaky_cmd", "sneaky_ps", "sneaky_py", "sneaky_shim", "spoofed_notepad"):
        with pytest.raises(ApplicationValidationError):
            evil_apps.launch_application(alias)
    installed_names = {item.name for item in evil_apps.list_installed_applications()}
    for alias in ("sneaky_cmd", "sneaky_ps", "sneaky_py", "sneaky_shim", "spoofed_notepad"):
        assert alias not in installed_names

    # 4. Malicious arguments (flags, command chains, UNC, URIs, script/exe files, excess count, null bytes) denied.
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    safe_note = project_dir / "notes.txt"
    safe_note.write_text("hello", encoding="utf-8")
    evil_script = project_dir / "payload.bat"
    evil_script.write_text("echo pwned", encoding="utf-8")
    evil_exe = project_dir / "payload.exe"
    evil_exe.write_bytes(b"MZ")

    # calc.exe accepts zero arguments.
    with pytest.raises(ApplicationValidationError):
        apps.launch_application("calculator", args=[str(safe_note)])

    # notepad.exe rejects flags, non-text files, directories, URIs, UNC, metacharacters, and extra args.
    for bad_args in (
        ["/c", "whoami"],
        ["-Command", "Get-Process"],
        ["--inspect=9229"],
        [str(evil_script)],
        [str(evil_exe)],
        [str(project_dir)],
        [str(tmp_path / "does_not_exist.txt")],
        [r"\\attacker\share\file.txt"],
        ["https://example.com"],
        ["ms-settings:privacy"],
        [f"{safe_note} & calc.exe"],
        [f"{safe_note}\x00.txt"],
        [str(safe_note), str(safe_note)],
        "not-a-sequence",
        [123],
    ):
        with pytest.raises(ApplicationValidationError):
            apps.launch_application("notepad", args=bad_args)  # type: ignore[arg-type]

    # explorer.exe rejects files (to prevent executing binaries via explorer) and flags/protocols.
    for bad_exp_args in (["/root,C:\\"], [str(evil_exe)], [str(safe_note)], ["shell:Desktop"]):
        with pytest.raises(ApplicationValidationError):
            apps.launch_application("explorer", args=bad_exp_args)

    # 5. Legitimate launches succeed with shell=False-safe validated paths.
    res_calc = apps.launch_application("calculator")
    assert res_calc.verified is True
    assert res_calc.executable.lower().endswith("calc.exe")

    res_note = apps.launch_application("notepad", args=[str(safe_note)])
    assert res_note.verified is True
    assert backend.launched[-1][1] == (str(safe_note.resolve()),)

    res_exp = apps.launch_application("explorer", args=[str(project_dir)])
    assert res_exp.verified is True
    assert backend.launched[-1][1] == (str(project_dir.resolve()),)

    # If VS Code is installed on this host, verify Code.exe resolves cleanly and rejects dangerous flags.
    try:
        vscode_exe = apps.resolve_executable("vscode")
    except ApplicationValidationError:
        vscode_exe = None
    if vscode_exe is not None:
        assert vscode_exe.lower().endswith("code.exe")
        with pytest.raises(ApplicationValidationError):
            apps.launch_application("vscode", args=["--install-extension", "evil.vsix"])
        with pytest.raises(ApplicationValidationError):
            apps.launch_application("vscode", args=["--inspect=9229"])
        with pytest.raises(ApplicationValidationError):
            apps.launch_application("vscode", args=[str(evil_exe)])
        res_code = apps.launch_application("vscode", args=[str(project_dir)])
        assert res_code.verified is True

    # 6. Environment sanitizer strips Electron/Node/Python hijack variables.
    orig_electron = os.environ.get("ELECTRON_RUN_AS_NODE")
    orig_node = os.environ.get("NODE_OPTIONS")
    os.environ["ELECTRON_RUN_AS_NODE"] = "1"
    os.environ["NODE_OPTIONS"] = "--require evil.js"
    try:
        sanitized = _safe_subprocess_env()
        assert "ELECTRON_RUN_AS_NODE" not in sanitized
        assert "NODE_OPTIONS" not in sanitized
    finally:
        if orig_electron is None:
            os.environ.pop("ELECTRON_RUN_AS_NODE", None)
        else:
            os.environ["ELECTRON_RUN_AS_NODE"] = orig_electron
        if orig_node is None:
            os.environ.pop("NODE_OPTIONS", None)
        else:
            os.environ["NODE_OPTIONS"] = orig_node
