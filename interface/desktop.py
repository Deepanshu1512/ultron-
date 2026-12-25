"""Desktop UI application entry point for ULTRON (PySide6)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Optional

from PySide6.QtWidgets import QApplication

from brain.llm_manager import LLMManager
from brain.router import ProviderRouter, build_provider_router
from config.settings import Settings
from core.events import RuntimeEventBus
from core.logger import configure_logger
from core.orchestrator import Orchestrator
from interface.desktop_ui.backend import DesktopBackendService
from interface.desktop_ui.main_window import UltronMainWindow
from interface.desktop_ui.theme import apply_theme
from memory.memory_manager import MemoryManager
from voice.conversation import VoiceConversationManager, build_voice_manager


@dataclass
class DesktopSession:
    """Own ULTRON's desktop window and shared backend lifecycle cleanly."""

    settings: Settings
    orchestrator: Orchestrator
    backend: DesktopBackendService
    app: QApplication
    window: UltronMainWindow
    voice_manager: Optional[VoiceConversationManager] = None
    _closed: bool = False

    def close(self) -> None:
        """Close workers, voice resources, HTTP clients, memory DB, and permission store once."""
        if self._closed:
            return
        self._closed = True
        self.window.shutdown()

        close_voice = getattr(self.voice_manager, "close", None)
        if callable(close_voice):
            close_voice()

        cam = getattr(self.orchestrator, "camera_controller", None)
        close_cam = getattr(cam, "close", None)
        if callable(close_cam):
            close_cam()

        analyzer = getattr(self.orchestrator, "vision_analyzer", None)
        close_analyzer = getattr(analyzer, "close", None)
        if callable(close_analyzer):
            close_analyzer()

        browser = getattr(self.orchestrator, "browser", None)
        close_browser = getattr(browser, "close", None)
        if callable(close_browser):
            close_browser()

        router = getattr(self.orchestrator, "provider_router", None)
        close_router = getattr(router, "close", None)
        if callable(close_router):
            close_router()

        llm = getattr(self.orchestrator, "llm_manager", None)
        close_llm = getattr(llm, "close", None)
        if callable(close_llm):
            close_llm()

        memory_mgr = getattr(self.orchestrator, "memory_manager", None)
        close_memory = getattr(memory_mgr, "close", None)
        if callable(close_memory):
            close_memory()

        exec_eng = getattr(self.orchestrator, "execution_engine", None)
        perms = getattr(exec_eng, "permission_engine", None)
        close_perms = getattr(perms, "close", None)
        if callable(close_perms):
            close_perms()


def build_desktop_application(
    *,
    settings: Optional[Settings] = None,
    llm_manager: Optional[LLMManager] = None,
    orchestrator: Optional[Orchestrator] = None,
    memory_manager: Optional[MemoryManager] = None,
    voice_manager: Optional[VoiceConversationManager] = None,
    provider_router: Optional[ProviderRouter] = None,
    qapp: Optional[QApplication] = None,
    auto_refresh: bool = True,
) -> DesktopSession:
    """Create a themed PySide6 session wired to one shared ULTRON backend stack."""
    active_settings = settings or Settings()
    configure_logger(active_settings)

    app = qapp or QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    apply_theme(app)

    if orchestrator is None:
        event_bus = RuntimeEventBus()
        manager = llm_manager or LLMManager(config=Orchestrator._llm_config(active_settings))
        active_router = provider_router
        if active_router is None and llm_manager is None:
            active_router = build_provider_router(active_settings, manager, event_bus=event_bus)
        mem_manager = memory_manager or MemoryManager(db_path=active_settings.db_path)
        orchestrator = Orchestrator(
            settings=active_settings,
            llm_manager=manager,
            memory_manager=mem_manager,
            event_bus=event_bus,
            provider_router=active_router,
        )

    active_voice = voice_manager
    if active_voice is None:
        active_voice = build_voice_manager(
            orchestrator,
            preferred_tts=active_settings.tts_provider,
            piper_model_path=active_settings.piper_model_path,
            edge_tts_enabled=active_settings.edge_tts_enabled,
            edge_tts_cloud_consent=active_settings.edge_tts_cloud_consent,
            voice_id_threshold=active_settings.voice_id_threshold,
            barge_in_enabled=active_settings.voice_barge_in_enabled,
        )

    backend = DesktopBackendService(
        orchestrator,
        settings=active_settings,
        voice_manager=active_voice,
    )

    session_holder: dict[str, DesktopSession] = {}

    def _on_window_close() -> None:
        sess = session_holder.get("session")
        if sess is not None:
            sess.close()

    window = UltronMainWindow(
        backend,
        on_close=_on_window_close,
        auto_refresh=auto_refresh,
    )
    session = DesktopSession(
        settings=active_settings,
        orchestrator=orchestrator,
        backend=backend,
        app=app,
        window=window,
        voice_manager=active_voice,
    )
    session_holder["session"] = session
    return session


def main() -> int:
    """Launch ULTRON's PySide6 Desktop Command Center."""
    session = build_desktop_application()
    try:
        session.window.show()
        return int(session.app.exec())
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
