"""Headless PySide6 verification tests for ULTRON's Phase 1 Desktop Command Center."""

from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from brain.llm_manager import LLMError, LLMResult
from config.settings import Settings
from core.permissions import Action
from interface.desktop import build_desktop_application
from system.screen_observer import ActiveWindowInfo, ScreenObserver
from system.application_manager import ApplicationManager, RunningAppInfo


class FakeDesktopLLM:
    def __init__(self, *, response: str = "Desktop reply ready.", connected: bool = True, installed: bool = True):
        self.prompts = []
        self.response = response
        self.connected = connected
        self.installed = installed
        self.closed = False
        self.config = type(
            "Cfg",
            (),
            {
                "model": "qwen2.5-coder:3b",
                "base_url": "http://localhost:11434",
                "timeout": 30.0,
                "temperature": 0.7,
                "max_tokens": None,
            },
        )()

    def generate(self, prompt: str, **overrides):
        self.prompts.append(prompt)
        if not self.connected:
            raise LLMError("Unable to reach Ollama at http://localhost:11434.")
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


@pytest.fixture(autouse=True)
def _isolate_db(tmp_path, monkeypatch):
    monkeypatch.setenv("ULTRON_DB_PATH", str(tmp_path / "desktop_isolated.db"))


@pytest.fixture
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(["ultron-test"])
    return app


def _wait_until(predicate, app: QApplication, *, timeout_s: float = 4.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    app.processEvents()
    assert predicate(), "Timed out waiting for desktop worker completion"


def _settings(tmp_path) -> Settings:
    return Settings(
        db_path=str(tmp_path / "ultron_desktop_test.db"),
        log_file=str(tmp_path / "ultron_desktop_test.log"),
    )


def test_desktop_foundation_navigation_theme_and_clean_shutdown(tmp_path, qapp):
    llm = FakeDesktopLLM()
    session = build_desktop_application(
        settings=_settings(tmp_path),
        llm_manager=llm,
        qapp=qapp,
        auto_refresh=False,
    )
    win = session.window
    try:
        assert "Command Center" in win.windowTitle()
        assert "#090C10" in qapp.styleSheet()
        expected_sections = {
            "home",
            "chat",
            "voice",
            "vision",
            "memory",
            "computer",
            "permissions",
            "mission",
            "settings",
        }
        assert set(win._pages.keys()) == expected_sections

        win.navigate_to("mission", animate=False)
        assert win.current_section == "mission"
        assert win.topbar_section.text() == "Mission Control"
        assert win._nav_buttons["mission"].property("active") is True
        assert win._nav_buttons["home"].property("active") is False

        win.navigate_to("vision", animate=False)
        assert win.topbar_section.text() == "Visual Intelligence"

        win.navigate_to("settings", animate=False)
        _wait_until(lambda: win.settings_page.settings_table.rowCount() >= 8, qapp)
        assert win.settings_page.settings_table.item(2, 1).text() == "qwen2.5-coder:3b"
    finally:
        session.close()

    assert llm.closed is True


def test_desktop_home_telemetry_and_offline_llm_reporting(tmp_path, qapp):
    llm = FakeDesktopLLM(connected=False)
    session = build_desktop_application(
        settings=_settings(tmp_path),
        llm_manager=llm,
        qapp=qapp,
        auto_refresh=False,
    )
    win = session.window
    try:
        win.home_page.refresh()
        _wait_until(lambda: not win.home_page._refreshing, qapp)

        assert win.home_page.conn_badge.text() == "Unavailable"
        assert win.topbar_conn_badge.text() == "Unavailable"
        # Real host CPU & RAM metrics come from READ_SYSTEM_INFO through ExecutionEngine (not placeholder dashes).
        assert win.home_page.tile_cpu.value_widget.text().endswith("%")
        assert win.home_page.tile_ram.value_widget.text().endswith("%")
    finally:
        session.close()


def test_desktop_chat_worker_preserves_orchestrator_and_handles_html_and_reset(tmp_path, qapp):
    llm = FakeDesktopLLM(response="Hello <User> from ULTRON.")
    session = build_desktop_application(
        settings=_settings(tmp_path),
        llm_manager=llm,
        qapp=qapp,
        auto_refresh=False,
    )
    win = session.window
    try:
        session.orchestrator.memory_manager.add_memory("User builds ULTRON in Python", category="project")
        win.navigate_to("chat", animate=False)
        win.chat_page.input_box.setText("Which Python project am I working on?")
        win.chat_page.send_current_input()
        _wait_until(lambda: not win.chat_page._busy, qapp)

        assert len(llm.prompts) == 1
        assert "User builds ULTRON in Python" in llm.prompts[0]
        plain = win.chat_page.transcript.toPlainText()
        assert "Which Python project am I working on?" in plain
        assert "Hello <User> from ULTRON." in plain
        assert win.chat_page.stop_btn.isEnabled() is False
        assert win.chat_page.voice_btn.isEnabled() is False

        win.chat_page.reset_conversation()
        assert win.chat_page._messages == []
        # Resetting conversation context preserves SQLite persistent memories.
        assert len(session.orchestrator.memory_manager.list_memories()) == 1
    finally:
        session.close()


def test_desktop_memory_permissions_and_computer_respect_permission_engine(tmp_path, qapp):
    class FakeWindowInspector:
        def get_active_window(self):
            return ActiveWindowInfo(
                title="ULTRON Workspace",
                hwnd=101,
                process_name="code.exe",
                pid=991,
                left=0,
                top=0,
                right=1280,
                bottom=720,
            )

    class FakeProcBackend:
        def launch(self, executable, args=()):
            return 100

        def is_running(self, pid):
            return True

        def list_processes(self):
            return [RunningAppInfo(pid=991, name="code.exe")]

        def close_gracefully(self, target_name, *, timeout=3.0):
            raise NotImplementedError

    llm = FakeDesktopLLM()
    session = build_desktop_application(
        settings=_settings(tmp_path),
        llm_manager=llm,
        qapp=qapp,
        auto_refresh=False,
    )
    win = session.window
    try:
        session.orchestrator.computer._screen = ScreenObserver(window_inspector=FakeWindowInspector())
        session.orchestrator.computer._apps = ApplicationManager(
            registry={"notepad": ("notepad.exe",)},
            backend=FakeProcBackend(),
            screen_observer=session.orchestrator.computer.screen_observer,
        )
        session.orchestrator.memory_manager.add_memory("Remember local-first architecture", category="fact")

        # Memory center reads existing SQLite DB directly.
        win.navigate_to("memory", animate=False)
        _wait_until(
            lambda: win.memory_page.memory_table.rowCount() == 1
            and "Remember local-first architecture" in win.memory_page.memory_table.item(0, 5).text(),
            qapp,
        )

        # Computer Control runs SAFE active-window inspection via ExecutionEngine.
        win.navigate_to("computer", animate=False)
        win.computer_page.btn_active_win.click()
        _wait_until(lambda: "ULTRON Workspace" in win.computer_page.output_box.toPlainText(), qapp)
        assert "Status: success" in win.computer_page.output_box.toPlainText()

        # Revoking READ_ACTIVE_WINDOW denies desktop UI inspection just like terminal.
        session.orchestrator.execution_engine.permission_engine.revoke(Action.READ_ACTIVE_WINDOW)
        win.computer_page.btn_active_win.click()
        _wait_until(lambda: "Status: denied" in win.computer_page.output_box.toPlainText(), qapp)

        # Permissions page displays real SAFE grants and audit events from PermissionStore.
        win.navigate_to("permissions", animate=False)
        _wait_until(lambda: win.permissions_page.audit_table.rowCount() >= 2, qapp)
        assert win.permissions_page.safe_table.rowCount() == 3  # 4 SAFE minus revoked READ_ACTIVE_WINDOW

        # Voice stays off and never captures silently.
        win.navigate_to("voice", animate=False)
        assert win.voice_page.tile_mic.value_widget.text() == "OFF"

        # List applications executes SAFE READ_SYSTEM_INFO cleanly and animated navigation works.
        win.navigate_to("computer", animate=True)
        win.computer_page.btn_list_apps.click()
        _wait_until(lambda: "Running applications" in win.computer_page.output_box.toPlainText(), qapp)
        assert "code.exe" in win.computer_page.output_box.toPlainText()
        assert "notepad.exe" in win.computer_page.output_box.toPlainText()

        # Revoking READ_SYSTEM_INFO denies listing applications through ExecutionEngine.
        session.orchestrator.execution_engine.permission_engine.revoke(Action.READ_SYSTEM_INFO)
        win.computer_page.btn_list_apps.click()
        _wait_until(lambda: "Status: denied" in win.computer_page.output_box.toPlainText(), qapp)
    finally:
        session.close()
