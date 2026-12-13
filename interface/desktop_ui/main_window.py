"""Main command-center window shell for ULTRON's PySide6 desktop interface."""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from interface.desktop_ui.backend import DesktopBackendService, HomeSnapshot
from interface.desktop_ui.theme import fade_widget_in
from interface.desktop_ui.views import (
    BaseSectionPage,
    ChatPage,
    ComputerPage,
    HomePage,
    MemoryPage,
    MissionPage,
    PermissionsPage,
    SettingsPage,
    VisionPage,
    VoicePage,
)
from interface.desktop_ui.widgets import NavButton, StatusBadge
from interface.desktop_ui.workers import WorkerCoordinator


class UltronMainWindow(QMainWindow):
    """Primary ULTRON Desktop Command Center window."""

    def __init__(
        self,
        backend: DesktopBackendService,
        *,
        on_close: Optional[Callable[[], None]] = None,
        auto_refresh: bool = True,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.backend = backend
        self._on_close = on_close
        self._closed = False
        self.workers = WorkerCoordinator(self)

        self.setWindowTitle(f"{backend.settings.app_name} — Command Center")
        self.resize(1240, 800)
        self.setMinimumSize(980, 640)

        root = QWidget()
        root.setObjectName("RootWindow")
        self.setCentralWidget(root)

        shell_layout = QHBoxLayout(root)
        shell_layout.setContentsMargins(0, 0, 0, 0)
        shell_layout.setSpacing(0)

        # --------------------------------------------------------------
        # Left Sidebar Navigation
        # --------------------------------------------------------------
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(232)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(14, 18, 14, 14)
        side_layout.setSpacing(6)

        brand_title = QLabel(backend.settings.app_name)
        brand_title.setObjectName("BrandTitle")
        side_layout.addWidget(brand_title)

        brand_sub = QLabel("Personal Digital Intelligence")
        brand_sub.setObjectName("BrandSubtitle")
        side_layout.addWidget(brand_sub)
        side_layout.addSpacing(14)

        self._pages: Dict[str, BaseSectionPage] = {}
        self._nav_buttons: Dict[str, NavButton] = {}
        self._stack = QStackedWidget()

        self.home_page = HomePage(backend, self.workers)
        self.chat_page = ChatPage(backend, self.workers)
        self.voice_page = VoicePage(backend, self.workers)
        self.vision_page = VisionPage(backend, self.workers)
        self.memory_page = MemoryPage(backend, self.workers)
        self.computer_page = ComputerPage(backend, self.workers)
        self.permissions_page = PermissionsPage(backend, self.workers)
        self.mission_page = MissionPage(backend, self.workers)
        self.settings_page = SettingsPage(backend, self.workers)

        sections: Tuple[Tuple[str, str, str, BaseSectionPage], ...] = (
            ("home", "Command Center", "", self.home_page),
            ("chat", "Chat", "", self.chat_page),
            ("voice", "Voice Center", "P3", self.voice_page),
            ("vision", "Visual Intelligence", "P5", self.vision_page),
            ("memory", "Memory Center", "", self.memory_page),
            ("computer", "Computer Control", "", self.computer_page),
            ("permissions", "Permissions", "", self.permissions_page),
            ("mission", "Mission Control", "P7", self.mission_page),
            ("settings", "Settings", "", self.settings_page),
        )

        for key, label, badge, page in sections:
            btn = NavButton(label, badge=badge)
            btn.clicked.connect(lambda _checked=False, k=key: self.navigate_to(k))
            side_layout.addWidget(btn)
            self._nav_buttons[key] = btn
            self._pages[key] = page
            self._stack.addWidget(page)

        side_layout.addStretch(1)

        model_footer = QLabel(f"Model: {backend.settings.ollama_model}")
        model_footer.setObjectName("MutedText")
        model_footer.setWordWrap(True)
        side_layout.addWidget(model_footer)

        phase_footer = StatusBadge("Phase 1 · Foundation", tone="accent")
        side_layout.addWidget(phase_footer)

        shell_layout.addWidget(sidebar)

        # --------------------------------------------------------------
        # Right Workspace (TopBar + Content Stack + StatusStrip)
        # --------------------------------------------------------------
        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)

        topbar = QFrame()
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(48)
        top_layout = QHBoxLayout(topbar)
        top_layout.setContentsMargins(20, 0, 20, 0)
        top_layout.setSpacing(10)

        self.topbar_section = QLabel("Command Center")
        self.topbar_section.setObjectName("SectionHeading")
        top_layout.addWidget(self.topbar_section)
        top_layout.addStretch(1)

        self.topbar_conn_badge = StatusBadge("Not Checked", tone="neutral")
        top_layout.addWidget(self.topbar_conn_badge)
        right_col.addWidget(topbar)

        right_col.addWidget(self._stack, 1)

        strip = QFrame()
        strip.setObjectName("StatusStrip")
        strip.setFixedHeight(30)
        strip_layout = QHBoxLayout(strip)
        strip_layout.setContentsMargins(18, 0, 18, 0)
        self.status_strip_label = QLabel(
            f"Storage: {backend.settings.db_path}  ·  Default-Deny Permissions Active"
        )
        self.status_strip_label.setObjectName("MutedText")
        strip_layout.addWidget(self.status_strip_label)
        strip_layout.addStretch(1)
        right_col.addWidget(strip)

        shell_layout.addLayout(right_col, 1)

        # Cross-page wiring
        self.home_page.navigate_requested.connect(self.navigate_to)
        self.home_page.status_updated.connect(self._on_home_status)
        self.chat_page.turn_completed.connect(self.home_page.refresh_local_only)

        self.current_section = ""
        self.navigate_to("home", animate=False)

        if auto_refresh:
            QTimer.singleShot(0, self.home_page.refresh)

    def navigate_to(self, key: str, *, animate: bool = True) -> None:
        """Switch active stack section cleanly and refresh its data."""
        page = self._pages.get(key)
        if page is None:
            return
        self.current_section = key
        for btn_key, btn in self._nav_buttons.items():
            btn.set_active(btn_key == key)
        self._stack.setCurrentWidget(page)
        self.topbar_section.setText(page.page_title.text())
        if animate:
            fade_widget_in(page)
        if key != "home":
            page.refresh()

    def _on_home_status(self, snap: HomeSnapshot) -> None:
        if snap.ollama_connected and snap.model_installed is True:
            self.topbar_conn_badge.set_state("Ollama Ready", tone="ok")
        elif snap.ollama_connected and snap.model_installed is False:
            self.topbar_conn_badge.set_state("Model Missing", tone="warn")
        elif snap.ollama_connected:
            self.topbar_conn_badge.set_state("Connected", tone="warn")
        else:
            tone = "error" if snap.connection_label == "Unavailable" else "neutral"
            self.topbar_conn_badge.set_state(snap.connection_label, tone=tone)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.shutdown()
        super().closeEvent(event)

    def shutdown(self) -> None:
        """Cleanly terminate background workers and close owned backend resources once."""
        if self._closed:
            return
        self._closed = True
        self.workers.shutdown()
        if self._on_close is not None:
            self._on_close()
