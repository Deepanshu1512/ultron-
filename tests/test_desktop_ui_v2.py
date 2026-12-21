"""Headless PySide6 tests for Phase 3 — Streaming Chat, Neural Orb, Dual Themes & UI v2."""

from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from brain.providers.base import (
    GenerationRequest,
    GenerationResponse,
    ProviderCapabilities,
    ProviderHealth,
    ProviderTimeoutError,
    RoutingPolicy,
    StreamChunk,
)
from brain.router import ProviderRouter
from config.settings import Settings
from core.events import RuntimeEventBus, RuntimePhase
from core.execution_engine import ExecutionEngine
from core.orchestrator import Orchestrator
from core.permission_store import PermissionStore
from core.permissions import PermissionEngine
from interface.desktop import build_desktop_application
from interface.desktop_ui.theme import current_theme_name, list_themes
from memory.memory_manager import MemoryManager


class _StreamProvider:
    def __init__(self, provider_id: str, *, is_local: bool, chunks: list[str], delay_s: float = 0.0, fail: bool = False):
        self._id = provider_id
        self._caps = ProviderCapabilities(is_local=is_local)
        self._chunks = chunks
        self._delay_s = delay_s
        self._fail = fail

    @property
    def provider_id(self) -> str:
        return self._id

    @property
    def default_model(self) -> str:
        return f"{self._id}-model"

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._caps

    def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider=self._id, healthy=True, is_local=self._caps.is_local, model=self.default_model)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if self._fail:
            raise ProviderTimeoutError("timeout", provider=self._id)
        return GenerationResponse(content="".join(self._chunks), provider=self._id, model=self.default_model, is_local=self._caps.is_local)

    def stream(self, request: GenerationRequest):
        if self._fail:
            raise ProviderTimeoutError("timeout", provider=self._id)
        for idx, text in enumerate(self._chunks):
            if self._delay_s:
                time.sleep(self._delay_s)
            yield StreamChunk(
                delta=text,
                done=idx == len(self._chunks) - 1,
                provider=self._id,
                model=self.default_model,
                is_local=self._caps.is_local,
                ttft_ms=8.0,
            )

    def close(self) -> None:
        pass


@pytest.fixture
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(["ultron-p3-test"])
    return app


def _wait_until(predicate, app: QApplication, *, timeout_s: float = 4.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    app.processEvents()
    assert predicate(), "Timed out waiting for Phase 3 UI condition"


def _build_session(tmp_path, qapp, router: ProviderRouter):
    db_path = str(tmp_path / "p3_ui.db")
    settings = Settings(db_path=db_path, log_file=str(tmp_path / "p3_ui.log"))
    bus = RuntimeEventBus()
    perm = PermissionEngine(store=PermissionStore(db_path=db_path))
    mem = MemoryManager(db_path=db_path, event_bus=bus)
    orch = Orchestrator(
        settings=settings,
        execution_engine=ExecutionEngine(permission_engine=perm, event_bus=bus),
        memory_manager=mem,
        event_bus=bus,
        provider_router=router,
    )
    return build_desktop_application(settings=settings, orchestrator=orch, qapp=qapp, auto_refresh=False)


def test_dual_theme_switching_and_neural_orb_event_sync(tmp_path, qapp):
    router = ProviderRouter([_StreamProvider("ollama", is_local=True, chunks=["ok"])])
    session = _build_session(tmp_path, qapp, router)
    win = session.window
    try:
        # Steel Cyan is default.
        assert current_theme_name() == "steel_cyan"
        assert "#090C10" in qapp.styleSheet()
        assert dict(list_themes()) == {"steel_cyan": "Steel Cyan", "crimson_core": "Crimson Core"}

        # Switch live to Crimson Core and back.
        win.switch_theme("crimson_core")
        assert current_theme_name() == "crimson_core"
        assert "#EF4444" in qapp.styleSheet()
        win.toggle_theme()
        assert current_theme_name() == "steel_cyan"

        # RuntimeEventBus drives NeuralOrbWidget phase on main thread.
        bus = session.orchestrator.event_bus
        bus.set_phase(RuntimePhase.THINKING_HARD, source="test")
        _wait_until(lambda: win.home_page.orb.current_phase == RuntimePhase.THINKING_HARD, qapp)
        assert win.home_page.orb_phase_badge.text() == "DEEP THINK"

        bus.set_phase(RuntimePhase.TOOL_RUNNING, source="test")
        _wait_until(lambda: win.home_page.orb.current_phase == RuntimePhase.TOOL_RUNNING, qapp)
        assert win.home_page.orb_phase_badge.text() == "TOOL ACTIVE"

        # Render orb paintEvent cleanly in offscreen mode without error.
        pixmap = win.home_page.orb.grab()
        assert pixmap.width() > 0 and pixmap.height() > 0
    finally:
        session.close()


def test_streaming_chat_fallback_badge_and_inline_memory_approval(tmp_path, qapp):
    bad_cloud = _StreamProvider("openrouter", is_local=False, chunks=[], fail=True)
    local = _StreamProvider("ollama", is_local=True, chunks=["Noted ", "your ", "preference."])
    router = ProviderRouter([bad_cloud, local], policy=RoutingPolicy.CLOUD_FIRST_LOCAL_FALLBACK)
    session = _build_session(tmp_path, qapp, router)
    win = session.window
    try:
        win.navigate_to("chat", animate=False)
        win.chat_page.input_box.setText("I prefer compact dark dashboards.")
        win.chat_page.send_current_input()
        _wait_until(lambda: not win.chat_page._busy, qapp)

        # Full streamed reply rendered + explicit fallback provenance badge visible.
        assert "Noted your preference." in win.chat_page.transcript.toPlainText()
        assert "ollama" in win.chat_page.provider_badge.text()
        assert "openrouter" in win.chat_page.provider_badge.text()

        # Permission-first: NOTHING auto-saved; inline approval banner shown!
        assert session.orchestrator.memory_manager.list_memories() == []
        assert win.chat_page.memory_approval_card.isHidden() is False

        # Clicking Save Memory explicitly approves and stores it.
        win.chat_page.approve_mem_btn.click()
        assert win.chat_page.memory_approval_card.isHidden() is True
        assert len(session.orchestrator.memory_manager.list_memories()) == 1

        # Home page telemetry reflects the fallback call.
        win.home_page.refresh_local_only()
        _wait_until(lambda: not win.home_page._refreshing, qapp)
        assert "Calls: 1" in win.home_page.telemetry_label.text()
        assert "Fallbacks: 1" in win.home_page.telemetry_label.text()
    finally:
        session.close()


def test_streaming_chat_stop_generation_cancels_cleanly(tmp_path, qapp):
    slow = _StreamProvider("ollama", is_local=True, chunks=["One ", "Two ", "Three ", "Four ", "Five"], delay_s=0.08)
    router = ProviderRouter([slow], policy=RoutingPolicy.LOCAL_ONLY)
    session = _build_session(tmp_path, qapp, router)
    win = session.window
    try:
        win.navigate_to("chat", animate=False)
        win.chat_page.input_box.setText("Count slowly")
        win.chat_page.send_current_input()
        _wait_until(lambda: win.chat_page.stop_btn.isEnabled() and "One" in win.chat_page.transcript.toPlainText(), qapp)
        win.chat_page.stop_btn.click()
        _wait_until(lambda: not win.chat_page._busy, qapp)
        assert win.chat_page.stop_btn.isEnabled() is False
    finally:
        session.close()


def test_memory_center_search_add_pending_deny_and_settings_policy(tmp_path, qapp):
    router = ProviderRouter([_StreamProvider("ollama", is_local=True, chunks=["hi"])])
    session = _build_session(tmp_path, qapp, router)
    win = session.window
    try:
        # Queue a proposal and deny it from Memory Center.
        session.orchestrator.memory_manager.approval_manager.propose_from_turn("My favorite color is obsidian teal.")
        win.navigate_to("memory", animate=False)
        _wait_until(lambda: win.memory_page.pending_table.rowCount() == 1 and "obsidian teal" in win.memory_page.pending_table.item(0, 4).text(), qapp)
        win.memory_page.pending_table.selectRow(0)
        win.memory_page.btn_deny.click()
        _wait_until(lambda: win.memory_page.tile_pending.value_widget.text() == "0", qapp)
        assert session.orchestrator.memory_manager.list_memories() == []
        assert session.orchestrator.memory_manager.approval_manager.propose_from_turn("My favorite color is obsidian teal!") is None

        # Explicit user add + FTS5 search.
        win.memory_page.add_box.setText("ULTRON uses native PySide6 neural orb")
        win.memory_page.btn_add.click()
        _wait_until(
            lambda: win.memory_page.memory_table.rowCount() == 1
            and win.memory_page.memory_table.item(0, 5) is not None
            and "PySide6 neural orb" in win.memory_page.memory_table.item(0, 5).text(),
            qapp,
        )

        win.memory_page.search_box.setText("neural orb")
        win.memory_page.run_search()
        assert win.memory_page.memory_table.rowCount() == 1

        # Settings routing policy change applies live.
        win.navigate_to("settings", animate=False)
        win.settings_page.policy_combo.setCurrentText("local_only")
        assert router.policy == RoutingPolicy.LOCAL_ONLY
    finally:
        session.close()
