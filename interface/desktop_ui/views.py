"""Modular view pages (Sections A-I) for ULTRON's PySide6 desktop interface."""

from __future__ import annotations

import html
import json
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap, QTextCursor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.events import RuntimePhase
from interface.desktop_ui.backend import (
    DesktopBackendService,
    HomeSnapshot,
    MemorySnapshot,
    PermissionsSnapshot,
)
from interface.desktop_ui.orb_widget import NeuralOrbWidget
from interface.desktop_ui.theme import PALETTE, current_theme_name, list_themes
from interface.desktop_ui.widgets import MetricTile, PlannedBanner, SectionCard, StatusBadge
from interface.desktop_ui.workers import StreamWorker, WorkerCoordinator


def _make_readonly_table(headers: Sequence[str]) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(list(headers))
    table.setAlternatingRowColors(True)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setStretchLastSection(True)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    table.setMinimumHeight(140)
    return table


def _fill_table(table: QTableWidget, rows: Sequence[Sequence[str]], *, empty_text: str = "") -> None:
    table.setRowCount(0)
    if not rows:
        if empty_text:
            table.setRowCount(1)
            item = QTableWidgetItem(empty_text)
            item.setForeground(Qt.GlobalColor.gray)
            table.setItem(0, 0, item)
            table.setSpan(0, 0, 1, max(1, table.columnCount()))
        return
    table.clearSpans()
    table.setRowCount(len(rows))
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            table.setItem(r_idx, c_idx, QTableWidgetItem(str(val)))


def _scroll_page(inner: QWidget) -> QScrollArea:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setWidget(inner)
    return scroll


class BaseSectionPage(QWidget):
    """Base layout container providing consistent header spacing and background task helpers."""

    def __init__(
        self,
        title: str,
        subtitle: str,
        backend: DesktopBackendService,
        workers: WorkerCoordinator,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.backend = backend
        self.workers = workers

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        content = QWidget()
        self._content_layout = QVBoxLayout(content)
        self._content_layout.setContentsMargins(24, 22, 24, 24)
        self._content_layout.setSpacing(16)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(3)
        self.page_title = QLabel(title)
        self.page_title.setObjectName("PageTitle")
        title_box.addWidget(self.page_title)

        self.page_subtitle = QLabel(subtitle)
        self.page_subtitle.setObjectName("PageSubtitle")
        self.page_subtitle.setWordWrap(True)
        title_box.addWidget(self.page_subtitle)
        header.addLayout(title_box, 1)

        self.header_actions = QHBoxLayout()
        self.header_actions.setSpacing(8)
        header.addLayout(self.header_actions)
        self._content_layout.addLayout(header)

        self.body_layout = QVBoxLayout()
        self.body_layout.setSpacing(14)
        self._content_layout.addLayout(self.body_layout)
        self._content_layout.addStretch(1)

        outer.addWidget(_scroll_page(content))

    def refresh(self) -> None:
        """Refresh page contents from backend if applicable."""


# ======================================================================
# A. HOME / COMMAND CENTER
# ======================================================================
class HomePage(BaseSectionPage):
    """Command center showing identity, live host metrics, tasks, and quick actions."""

    navigate_requested = Signal(str)
    status_updated = Signal(object)
    theme_toggle_requested = Signal()

    def __init__(
        self,
        backend: DesktopBackendService,
        workers: WorkerCoordinator,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(
            "Command Center",
            "Live neural state, hybrid provider telemetry, host metrics, and verified task activity.",
            backend,
            workers,
            parent,
        )
        self._refreshing = False

        self.conn_badge = StatusBadge("Not Checked", tone="neutral")
        self.theme_toggle_btn = QPushButton("Switch Theme")
        self.theme_toggle_btn.clicked.connect(self.theme_toggle_requested.emit)
        self.refresh_btn = QPushButton("Refresh Telemetry")
        self.refresh_btn.setObjectName("PrimaryButton")
        self.refresh_btn.clicked.connect(self.refresh)
        self.header_actions.addWidget(self.conn_badge)
        self.header_actions.addWidget(self.theme_toggle_btn)
        self.header_actions.addWidget(self.refresh_btn)

        # Neural Orb Hero + Provider Telemetry Card
        hero_card = SectionCard("Neural Core", "Real-time procedural state driven by RuntimeEventBus.")
        hero_row = QHBoxLayout()
        hero_row.setSpacing(18)

        orb_col = QVBoxLayout()
        orb_col.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.orb = NeuralOrbWidget(size=148)
        self.orb_phase_badge = StatusBadge("STANDBY", tone="accent")
        orb_col.addWidget(self.orb, 0, Qt.AlignmentFlag.AlignCenter)
        orb_col.addWidget(self.orb_phase_badge, 0, Qt.AlignmentFlag.AlignCenter)
        hero_row.addLayout(orb_col)

        provider_col = QVBoxLayout()
        provider_col.setSpacing(8)
        self.provider_summary_label = QLabel("Routing policy: loading...")
        self.provider_summary_label.setObjectName("SectionHeading")
        self.provider_summary_label.setWordWrap(True)
        provider_col.addWidget(self.provider_summary_label)

        self.provider_table = _make_readonly_table(["Provider", "Locality", "Model", "Circuit", "Latency"])
        self.provider_table.setMinimumHeight(110)
        provider_col.addWidget(self.provider_table, 1)

        self.telemetry_label = QLabel("Calls: 0 · Local: 0 · Cloud: 0 · Fallbacks: 0 · Redacted: 0 · Cost: $0.0000")
        self.telemetry_label.setObjectName("MutedText")
        self.telemetry_label.setWordWrap(True)
        provider_col.addWidget(self.telemetry_label)

        hero_row.addLayout(provider_col, 1)
        hero_card.body_layout.addLayout(hero_row)
        self.body_layout.addWidget(hero_card)

        # Metric Grid (4 tiles)
        grid = QGridLayout()
        grid.setSpacing(12)
        self.tile_model = MetricTile("Model & Connection", backend.settings.ollama_model, "Awaiting status check")
        self.tile_mode = MetricTile("Active Mode", "Safe-Tier Interactive", "Explicit permissions required")
        self.tile_cpu = MetricTile("CPU Load", "—", "Measured via ExecutionEngine")
        self.tile_ram = MetricTile("Memory Usage", "—", "Measured via ExecutionEngine")
        grid.addWidget(self.tile_model, 0, 0)
        grid.addWidget(self.tile_mode, 0, 1)
        grid.addWidget(self.tile_cpu, 0, 2)
        grid.addWidget(self.tile_ram, 0, 3)
        self.body_layout.addLayout(grid)

        # Quick Controls
        controls_card = SectionCard(
            "Quick Controls",
            "Every action passes through ULTRON's Orchestrator and PermissionEngine.",
        )
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self.btn_open_chat = QPushButton("Open Chat")
        self.btn_open_chat.clicked.connect(lambda: self.navigate_requested.emit("chat"))
        self.btn_check_conn = QPushButton("Check Model Server")
        self.btn_check_conn.clicked.connect(self._check_connection_only)
        self.btn_reset_ctx = QPushButton("Reset Conversation Context")
        self.btn_reset_ctx.clicked.connect(self._reset_context)
        self.btn_open_perms = QPushButton("Inspect Permissions")
        self.btn_open_perms.clicked.connect(lambda: self.navigate_requested.emit("permissions"))

        for btn in (self.btn_open_chat, self.btn_check_conn, self.btn_reset_ctx, self.btn_open_perms):
            btn_row.addWidget(btn)
        btn_row.addStretch(1)
        controls_card.body_layout.addLayout(btn_row)

        self.feedback_label = QLabel("")
        self.feedback_label.setObjectName("MutedText")
        self.feedback_label.setWordWrap(True)
        controls_card.body_layout.addWidget(self.feedback_label)
        self.body_layout.addWidget(controls_card)

        # Tasks + Audit side by side
        lower_row = QHBoxLayout()
        lower_row.setSpacing(12)

        tasks_card = SectionCard("Recent Tasks", "Tracked live in TaskManager during this session.")
        self.tasks_table = _make_readonly_table(["Time", "Task ID", "Status", "Input"])
        tasks_card.body_layout.addWidget(self.tasks_table)
        lower_row.addWidget(tasks_card, 1)

        audit_card = SectionCard("Recent Security Activity", "Latest events recorded by PermissionStore.")
        self.audit_table = _make_readonly_table(["Event", "Action", "Outcome"])
        audit_card.body_layout.addWidget(self.audit_table)
        lower_row.addWidget(audit_card, 1)

        self.body_layout.addLayout(lower_row)

    def refresh(self) -> None:
        self._fetch_home(check_llm=True)

    def refresh_local_only(self) -> None:
        self._fetch_home(check_llm=False)

    def _fetch_home(self, *, check_llm: bool) -> None:
        if self._refreshing:
            return
        self._refreshing = True
        self.refresh_btn.setEnabled(False)
        self.feedback_label.setText("Refreshing telemetry...")
        self.workers.submit(
            self.backend.get_home_snapshot,
            check_llm=check_llm,
            on_success=self._apply_snapshot,
            on_error=self._handle_error,
            on_done=self._finish_refresh,
        )

    def _finish_refresh(self) -> None:
        self._refreshing = False
        self.refresh_btn.setEnabled(True)

    def _handle_error(self, message: str) -> None:
        self.conn_badge.set_state("Status Error", tone="error")
        self.feedback_label.setText(f"Unable to refresh telemetry: {message}")

    def _apply_snapshot(self, snap: HomeSnapshot) -> None:
        self.status_updated.emit(snap)
        if snap.ollama_connected and snap.model_installed is True:
            self.conn_badge.set_state("Model Ready", tone="ok")
            self.tile_model.set_metric(snap.model_name, snap.connection_detail)
        elif snap.ollama_connected and snap.model_installed is False:
            self.conn_badge.set_state("Model Missing", tone="warn")
            self.tile_model.set_metric("Missing Model", snap.connection_detail)
        elif snap.ollama_connected:
            self.conn_badge.set_state("Connected", tone="warn")
            self.tile_model.set_metric(snap.model_name, snap.connection_detail)
        else:
            tone = "error" if snap.connection_label == "Unavailable" else "neutral"
            self.conn_badge.set_state(snap.connection_label, tone=tone)
            self.tile_model.set_metric(snap.connection_label, snap.connection_detail)

        counts = snap.permission_counts
        self.tile_mode.set_metric(
            f"{counts.get('default_safe', 0)} SAFE · {counts.get('user_granted', 0)} Granted",
            snap.mode,
        )

        if snap.system_status is not None:
            st = snap.system_status
            self.tile_cpu.set_metric(
                f"{st.get('cpu_percent', 0)}%",
                f"{st.get('os_name', 'Host')} · Python {st.get('python_version', '')}",
            )
            self.tile_ram.set_metric(
                f"{st.get('memory_percent', 0)}%",
                f"{st.get('memory_used_mb', 0)} / {st.get('memory_total_mb', 0)} MB · "
                f"Disk {st.get('disk_free_gb', 0)}/{st.get('disk_total_gb', 0)} GB free",
            )
        else:
            err = snap.system_error or "Unavailable"
            self.tile_cpu.set_metric("Unavailable", err)
            self.tile_ram.set_metric("Unavailable", err)

        task_rows = [
            (t["timestamp"], t["id"], t["status"], t["input"]) for t in snap.tasks
        ]
        _fill_table(self.tasks_table, task_rows, empty_text="No tasks recorded in this session yet.")

        audit_rows = [
            (ev.get("event_type", ""), ev.get("action", ""), ev.get("outcome", ""))
            for ev in snap.recent_audit
        ]
        _fill_table(self.audit_table, audit_rows, empty_text="No permission audit events recorded yet.")

        tel = self.backend.get_provider_telemetry()
        self.provider_summary_label.setText(
            f"Routing Policy: {tel['policy']}  ·  Active Providers: {len(tel['providers']) or 1}"
        )
        prov_rows = [
            (
                p["provider"],
                "local" if p["is_local"] else "cloud",
                p["model"],
                p["circuit_state"],
                f"{p['latency_ms']:.0f} ms" if isinstance(p.get("latency_ms"), (int, float)) else "—",
            )
            for p in tel["providers"]
        ]
        _fill_table(self.provider_table, prov_rows, empty_text="Local Ollama direct mode (no router attached).")
        ttft = f"{tel['last_ttft_ms']:.0f} ms" if isinstance(tel.get("last_ttft_ms"), (int, float)) else "—"
        self.telemetry_label.setText(
            f"Calls: {tel['total_calls']} · Local: {tel['local_calls']} · Cloud: {tel['cloud_calls']} · "
            f"Fallbacks: {tel['fallback_count']} · Redacted: {tel['redacted_calls']} · "
            f"TTFT: {ttft} · Cloud Est.: ${tel['estimated_cloud_cost_usd']:.4f}"
        )
        self.feedback_label.setText(f"Updated · Server {snap.server_url}")

    def set_orb_phase(self, phase: RuntimePhase | str) -> None:
        self.orb.set_phase(phase)
        tone = "accent"
        if self.orb.current_phase == RuntimePhase.ERROR:
            tone = "error"
        elif self.orb.current_phase == RuntimePhase.WAKE_WORD:
            tone = "warn"
        elif self.orb.current_phase == RuntimePhase.TOOL_RUNNING:
            tone = "ok"
        self.orb_phase_badge.set_state(self.orb.phase_label, tone=tone)

    def _check_connection_only(self) -> None:
        self.btn_check_conn.setEnabled(False)
        self.feedback_label.setText("Checking Ollama server...")
        self.workers.submit(
            self.backend.check_connection_status,
            on_success=self._on_conn_checked,
            on_error=self._handle_error,
            on_done=lambda: self.btn_check_conn.setEnabled(True),
        )

    def _on_conn_checked(self, info: Dict[str, Any]) -> None:
        if info.get("connected") and info.get("model_installed") is True:
            self.conn_badge.set_state("Model Ready", tone="ok")
        elif info.get("connected"):
            self.conn_badge.set_state(info.get("label", "Connected"), tone="warn")
        else:
            self.conn_badge.set_state("Unavailable", tone="error")
        self.tile_model.set_metric(info.get("model_name", ""), info.get("detail", ""))
        self.feedback_label.setText(info.get("detail", ""))

    def _reset_context(self) -> None:
        self.backend.reset_conversation_context()
        self.feedback_label.setText("Short-term conversation context reset. Persistent memories preserved.")


# ======================================================================
# B. CHAT INTERFACE
# ======================================================================
class ChatPage(BaseSectionPage):
    """Streaming chat interface wired to Orchestrator with inline permission-first memory approval."""

    turn_completed = Signal()

    def __init__(
        self,
        backend: DesktopBackendService,
        workers: WorkerCoordinator,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(
            "Chat Interface",
            "Live token streaming with explicit provider provenance and permission-first memory proposals.",
            backend,
            workers,
            parent,
        )
        self._busy = False
        self._active_worker: Optional[StreamWorker] = None
        self._streaming_index: Optional[int] = None
        self._messages: List[Dict[str, str]] = []
        self._pending_proposal: Optional[Dict[str, Any]] = None

        self.provider_badge = StatusBadge("Provider: Ready", tone="neutral")
        self.phase_badge = StatusBadge("Phase 3 · Streaming", tone="accent")
        self.header_actions.addWidget(self.provider_badge)
        self.header_actions.addWidget(self.phase_badge)

        self.transcript = QTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setMinimumHeight(320)
        self.transcript.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.body_layout.addWidget(self.transcript, 1)

        # Inline Permission-First Memory Approval banner (hidden unless a proposal exists)
        self.memory_approval_card = QFrame()
        self.memory_approval_card.setObjectName("PlannedBanner")
        mem_row = QHBoxLayout(self.memory_approval_card)
        mem_row.setContentsMargins(12, 10, 12, 10)
        mem_row.setSpacing(10)
        self.memory_approval_label = QLabel("")
        self.memory_approval_label.setObjectName("MutedText")
        self.memory_approval_label.setWordWrap(True)
        mem_row.addWidget(self.memory_approval_label, 1)

        self.approve_mem_btn = QPushButton("Save Memory")
        self.approve_mem_btn.setObjectName("PrimaryButton")
        self.approve_mem_btn.clicked.connect(self._approve_pending_memory)
        mem_row.addWidget(self.approve_mem_btn)

        self.deny_mem_btn = QPushButton("Don't Save")
        self.deny_mem_btn.clicked.connect(self._deny_pending_memory)
        mem_row.addWidget(self.deny_mem_btn)

        self.memory_approval_card.setVisible(False)
        self.body_layout.addWidget(self.memory_approval_card)

        self.status_line = QLabel("Ready. Messages stream through Orchestrator with explicit provider tracking.")
        self.status_line.setObjectName("MutedText")
        self.status_line.setWordWrap(True)
        self.body_layout.addWidget(self.status_line)

        composer = QHBoxLayout()
        composer.setSpacing(8)
        self.input_box = QLineEdit()
        self.input_box.setPlaceholderText("Message ULTRON (Enter to send)...")
        self.input_box.returnPressed.connect(self.send_current_input)
        composer.addWidget(self.input_box, 1)

        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("PrimaryButton")
        self.send_btn.clicked.connect(self.send_current_input)
        composer.addWidget(self.send_btn)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_generation)
        composer.addWidget(self.stop_btn)

        self.voice_btn = QPushButton("Voice (Phase 5)")
        self.voice_btn.setEnabled(False)
        self.voice_btn.setToolTip("Voice UI controls will be connected in Phase 5.")
        composer.addWidget(self.voice_btn)

        self.reset_btn = QPushButton("Reset Context")
        self.reset_btn.clicked.connect(self.reset_conversation)
        composer.addWidget(self.reset_btn)

        self.body_layout.addLayout(composer)
        self._render_transcript()

    def refresh(self) -> None:
        msgs = self.backend.get_recent_messages()
        if msgs and not self._messages:
            self._messages = msgs
            self._render_transcript()
        pending = self.backend.get_pending_memory_proposals()
        if pending and self._pending_proposal is None:
            self._show_memory_proposal(pending[0])

    def send_current_input(self) -> None:
        text = self.input_box.text().strip()
        if not text or self._busy:
            return
        self._busy = True
        self.input_box.clear()
        self.input_box.setEnabled(False)
        self.send_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.reset_btn.setEnabled(False)
        self._messages.append({"role": "user", "content": text})
        self._streaming_index = None
        self._render_transcript()
        self.status_line.setText("ULTRON is thinking...")

        self._active_worker = self.workers.submit_stream(
            lambda is_cancelled: self.backend.stream_chat_message(text, is_cancelled=is_cancelled),
            on_chunk=self._on_stream_chunk,
            on_success=self._on_reply,
            on_error=self._on_error,
            on_done=self._on_done,
        )

    def stop_generation(self) -> None:
        if self._active_worker is not None:
            self._active_worker.cancel()
        self.stop_btn.setEnabled(False)
        self.status_line.setText("Generation stopped by user.")

    def _on_stream_chunk(self, chunk: Dict[str, Any]) -> None:
        if not isinstance(chunk, dict):
            return
        delta = str(chunk.get("delta") or "")
        provider = chunk.get("provider")
        model = chunk.get("model")
        if provider:
            fb = chunk.get("fallback_from")
            red = " · Redacted" if chunk.get("redacted") else ""
            label = f"{provider} ({model})" if model else str(provider)
            if fb:
                label = f"{label} ← {fb}"
            self.provider_badge.set_state(label + red, tone="warn" if fb else "ok")

        if not delta:
            return
        if self._streaming_index is None:
            self._messages.append({"role": "assistant", "content": delta})
            self._streaming_index = len(self._messages) - 1
        else:
            self._messages[self._streaming_index]["content"] += delta
        self._render_transcript()
        self.status_line.setText("Streaming response...")

    def _on_reply(self, outcome: Optional[Dict[str, Any]]) -> None:
        if outcome is None:
            self.turn_completed.emit()
            return
        if outcome.get("type") == "error" or "error" in outcome:
            err_msg = str(outcome.get("error") or "Request failed.")
            if self._streaming_index is not None:
                self._messages[self._streaming_index] = {"role": "error", "content": f"Error: {err_msg}"}
            else:
                self._messages.append({"role": "error", "content": f"Error: {err_msg}"})
            self.status_line.setText(err_msg)
        else:
            result = outcome.get("result") if isinstance(outcome, dict) else None
            response = result.get("response") if isinstance(result, dict) else None
            if not isinstance(response, str) or not response.strip():
                msg = "The language model returned an unusable response."
                if self._streaming_index is not None:
                    self._messages[self._streaming_index] = {"role": "error", "content": msg}
                else:
                    self._messages.append({"role": "error", "content": msg})
                self.status_line.setText(msg)
            else:
                if self._streaming_index is not None:
                    self._messages[self._streaming_index]["content"] = response
                else:
                    self._messages.append({"role": "assistant", "content": response})
                meta = result.get("provider_meta") if isinstance(result, dict) else None
                if isinstance(meta, dict) and meta.get("provider"):
                    fb = meta.get("fallback_from")
                    red = " · Redacted" if meta.get("redacted") else ""
                    label = f"{meta['provider']} ({meta.get('model', '')})" if meta.get("model") else str(meta["provider"])
                    if fb:
                        label = f"{label} ← {fb}"
                    self.provider_badge.set_state(label + red, tone="warn" if fb else "ok")
                self.status_line.setText(f"Completed task {str(outcome.get('task_id', ''))[:8]}.")
                proposal = result.get("memory_proposal") if isinstance(result, dict) else None
                if isinstance(proposal, dict) and proposal.get("proposal_id"):
                    self._show_memory_proposal(proposal)
        self._streaming_index = None
        self._render_transcript()
        self.turn_completed.emit()

    def _on_error(self, message: str) -> None:
        self._messages.append({"role": "error", "content": f"Request failed: {message}"})
        self._streaming_index = None
        self._render_transcript()
        self.status_line.setText(f"Request failed: {message}")

    def _on_done(self) -> None:
        self._busy = False
        self._active_worker = None
        self.input_box.setEnabled(True)
        self.send_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.reset_btn.setEnabled(True)
        self.input_box.setFocus()

    def _show_memory_proposal(self, proposal: Dict[str, Any]) -> None:
        self._pending_proposal = proposal
        self.memory_approval_label.setText(
            f"Memory suggestion ({proposal.get('category', 'general')}/{proposal.get('layer', 'long_term')}): "
            f"\"{proposal.get('content', '')}\" — Save to permanent memory?"
        )
        self.memory_approval_card.setVisible(True)

    def _approve_pending_memory(self) -> None:
        if not self._pending_proposal:
            return
        pid = str(self._pending_proposal.get("proposal_id", ""))
        res = self.backend.approve_memory_proposal(pid)
        self._pending_proposal = None
        self.memory_approval_card.setVisible(False)
        if res.get("status") == "ok":
            self.status_line.setText(f"Approved and saved memory [{res.get('memory_id')}].")
        else:
            self.status_line.setText(str(res.get("error") or "Unable to save memory."))

    def _deny_pending_memory(self) -> None:
        if not self._pending_proposal:
            return
        pid = str(self._pending_proposal.get("proposal_id", ""))
        self.backend.deny_memory_proposal(pid)
        self._pending_proposal = None
        self.memory_approval_card.setVisible(False)
        self.status_line.setText("Memory suggestion discarded. ULTRON will not ask about it again.")

    def reset_conversation(self) -> None:
        if self._busy:
            return
        self.backend.reset_conversation_context()
        self._messages.clear()
        self._streaming_index = None
        self._render_transcript()
        self.status_line.setText("Conversation context cleared. Persistent SQLite memories remain intact.")

    def refresh_theme(self) -> None:
        self._render_transcript()

    def _render_transcript(self) -> None:
        if not self._messages:
            self.transcript.setHtml(
                f"<div style='color:{PALETTE['text_muted']}; padding:12px;'>"
                "No messages in this session yet. Type a message below to talk with ULTRON."
                "</div>"
            )
            return
        blocks: List[str] = []
        for entry in self._messages:
            role = entry.get("role", "user")
            safe_text = html.escape(entry.get("content", "")).replace("\n", "<br>")
            if role == "user":
                label = "YOU"
                color = PALETTE["text_secondary"]
                bg = PALETTE["bg_card"]
                border = PALETTE["border_subtle"]
            elif role == "error":
                label = "ULTRON · ERROR"
                color = PALETTE["error_fg"]
                bg = PALETTE["error_bg"]
                border = "#4F2227"
            else:
                label = "ULTRON"
                color = PALETTE["accent"]
                bg = PALETTE["bg_surface"]
                border = PALETTE["border_strong"]
            blocks.append(
                f"<div style='background-color:{bg}; border:1px solid {border}; border-radius:8px; "
                f"padding:10px 12px; margin-bottom:10px;'>"
                f"<div style='color:{color}; font-size:11px; font-weight:700; margin-bottom:4px;'>{label}</div>"
                f"<div style='color:{PALETTE['text_primary']}; line-height:1.45;'>{safe_text}</div>"
                f"</div>"
            )
        self.transcript.setHtml("".join(blocks))
        self.transcript.moveCursor(QTextCursor.MoveOperation.End)


# ======================================================================
# C. VOICE CENTER (Phase 5 — Voice Intelligence v2)
# ======================================================================
class VoicePage(BaseSectionPage):
    """Interactive Voice Center enforcing explicit opt-in privacy rules."""

    def __init__(
        self,
        backend: DesktopBackendService,
        workers: WorkerCoordinator,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(
            "Voice Center",
            "Local-first STT/TTS pipeline, push-to-talk, barge-in, opt-in wake word, and privacy-first Voice ID.",
            backend,
            workers,
            parent,
        )
        self.refresh_btn = QPushButton("Refresh Status")
        self.refresh_btn.clicked.connect(self.refresh)
        self.mode_badge = StatusBadge("Mic OFF · Safe", tone="neutral")
        self.header_actions.addWidget(self.mode_badge)
        self.header_actions.addWidget(self.refresh_btn)

        # Status tiles (keeps tile_mic == "OFF" at launch)
        grid = QGridLayout()
        grid.setSpacing(12)
        self.tile_mic = MetricTile("Microphone", "OFF", "Never accessed silently")
        self.tile_stt = MetricTile("Recognition (STT)", "faster-whisper", "Local offline transcription")
        self.tile_tts = MetricTile("Speech Output (TTS)", "Idle", "Kokoro → Piper → SAPI5")
        self.tile_mode = MetricTile("Active Mode", "off", "Wake word & continuous OFF by default")
        grid.addWidget(self.tile_mic, 0, 0)
        grid.addWidget(self.tile_stt, 0, 1)
        grid.addWidget(self.tile_tts, 0, 2)
        grid.addWidget(self.tile_mode, 0, 3)
        self.body_layout.addLayout(grid)

        # Explicit Conversation Controls
        controls = SectionCard(
            "Conversation Controls",
            "Audio buffers are released immediately after use. Nothing is recorded without explicit activation.",
        )
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_ptt = QPushButton("Push-to-Talk")
        self.btn_ptt.setObjectName("PrimaryButton")
        self.btn_ptt.clicked.connect(self._on_ptt)
        self.btn_start = QPushButton("Start Mode")
        self.btn_start.clicked.connect(self._on_start)
        self.btn_stop = QPushButton("Stop All")
        self.btn_stop.clicked.connect(self._on_stop)
        self.btn_mute = QPushButton("Mute")
        self.btn_mute.clicked.connect(self._on_toggle_mute)
        self.btn_interrupt = QPushButton("Interrupt (Barge-In)")
        self.btn_interrupt.clicked.connect(self._on_interrupt)
        self.btn_test_mic = QPushButton("Test Mic")
        self.btn_test_mic.clicked.connect(self._on_test_mic)
        self.btn_test_spk = QPushButton("Test Speaker")
        self.btn_test_spk.clicked.connect(self._on_test_speaker)
        for btn in (
            self.btn_ptt,
            self.btn_start,
            self.btn_stop,
            self.btn_mute,
            self.btn_interrupt,
            self.btn_test_mic,
            self.btn_test_spk,
        ):
            btn_row.addWidget(btn)
        btn_row.addStretch(1)
        controls.body_layout.addLayout(btn_row)

        self.note_label = QLabel("Microphone is OFF. Explicit user action is required to capture audio.")
        self.note_label.setObjectName("MutedText")
        self.note_label.setWordWrap(True)
        controls.body_layout.addWidget(self.note_label)
        self.body_layout.addWidget(controls)

        # Provider, Device & Voice Tuning
        cfg_card = SectionCard(
            "STT / TTS Providers & Audio Devices",
            "Large models are never downloaded automatically. Edge Neural TTS is disabled unless opted in.",
        )
        cfg_row = QHBoxLayout()
        cfg_row.setSpacing(10)
        cfg_row.addWidget(QLabel("TTS Provider:"))
        self.tts_combo = QComboBox()
        self.tts_combo.addItems(["kokoro", "piper", "sapi5", "edge"])
        cfg_row.addWidget(self.tts_combo)

        cfg_row.addWidget(QLabel("Speed:"))
        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.5, 2.0)
        self.speed_spin.setSingleStep(0.1)
        self.speed_spin.setValue(1.0)
        cfg_row.addWidget(self.speed_spin)

        cfg_row.addWidget(QLabel("Volume:"))
        self.volume_spin = QSpinBox()
        self.volume_spin.setRange(0, 100)
        self.volume_spin.setValue(100)
        cfg_row.addWidget(self.volume_spin)

        self.btn_apply_tts = QPushButton("Apply Voice Settings")
        self.btn_apply_tts.clicked.connect(self._on_apply_tts)
        cfg_row.addWidget(self.btn_apply_tts)
        cfg_row.addStretch(1)
        cfg_card.body_layout.addLayout(cfg_row)

        dev_row = QHBoxLayout()
        dev_row.setSpacing(10)
        dev_row.addWidget(QLabel("Input Device:"))
        self.in_dev_combo = QComboBox()
        dev_row.addWidget(self.in_dev_combo, 1)
        dev_row.addWidget(QLabel("Output Device:"))
        self.out_dev_combo = QComboBox()
        dev_row.addWidget(self.out_dev_combo, 1)
        cfg_card.body_layout.addLayout(dev_row)

        self.health_table = _make_readonly_table(["Provider", "Locality", "Enabled", "Available", "Status"])
        self.health_table.setMinimumHeight(110)
        cfg_card.body_layout.addWidget(self.health_table)
        self.body_layout.addWidget(cfg_card)

        # Wake Word, Continuous Mode & Privacy-First Voice ID
        optin_card = SectionCard(
            "Opt-In Modes & Privacy-First Voice ID",
            "All always-ready features are OFF by default. Voice ID stores only a local numeric embedding — never raw audio.",
        )
        opt_row = QHBoxLayout()
        opt_row.setSpacing(8)
        self.btn_wake_enable = QPushButton("Enable Wake Word")
        self.btn_wake_enable.clicked.connect(self._on_enable_wake)
        self.btn_wake_pause = QPushButton("Pause Wake")
        self.btn_wake_pause.clicked.connect(self._on_pause_wake)
        self.btn_wake_disable = QPushButton("Disable Wake")
        self.btn_wake_disable.clicked.connect(self._on_disable_wake)
        self.btn_cont_enable = QPushButton("Enable Continuous Mode")
        self.btn_cont_enable.clicked.connect(self._on_enable_continuous)
        self.btn_cont_disable = QPushButton("Disable Continuous")
        self.btn_cont_disable.clicked.connect(self._on_disable_continuous)
        self.btn_vid_delete = QPushButton("Delete Voice ID")
        self.btn_vid_delete.clicked.connect(self._on_delete_voice_id)
        for btn in (
            self.btn_wake_enable,
            self.btn_wake_pause,
            self.btn_wake_disable,
            self.btn_cont_enable,
            self.btn_cont_disable,
            self.btn_vid_delete,
        ):
            opt_row.addWidget(btn)
        opt_row.addStretch(1)
        optin_card.body_layout.addLayout(opt_row)

        self.privacy_label = QLabel(
            "Voice ID never replaces PermissionEngine confirmation for sensitive actions."
        )
        self.privacy_label.setObjectName("MutedText")
        self.privacy_label.setWordWrap(True)
        optin_card.body_layout.addWidget(self.privacy_label)
        self.body_layout.addWidget(optin_card)

    def refresh(self) -> None:
        st = self.backend.get_voice_overview()
        health = self.backend.get_voice_health()

        if st["active"]:
            self.tile_mic.set_metric("Active (Explicit)", f"Listening: {st['listening']} · Muted: {st['muted']}")
            self.mode_badge.set_state(f"Mic ON · {st.get('mode', 'active')}", tone="warn")
        else:
            self.tile_mic.set_metric("OFF", "Explicit user start required")
            self.mode_badge.set_state("Mic OFF · Safe", tone="neutral")

        self.btn_mute.setText("Unmute" if st["muted"] else "Mute")
        self.tile_stt.set_metric(str(st.get("stt_provider", "faster-whisper")), f"Lang: {st.get('language', 'auto')}")
        tts_detail = f"Pref: {st.get('tts_provider', 'kokoro')}"
        if st.get("last_tts_used"):
            tts_detail += f" · Last: {st['last_tts_used']}"
        self.tile_tts.set_metric("Speaking" if st["speaking"] else "Idle", tts_detail)
        self.tile_mode.set_metric(
            str(st.get("mode", "off")),
            f"Wake: {st.get('wake_word_state', 'disabled')} · Cont: {'ON' if st.get('continuous_enabled') else 'OFF'}",
        )

        self.tts_combo.blockSignals(True)
        self.tts_combo.setCurrentText(str(st.get("tts_provider", "kokoro")))
        self.tts_combo.blockSignals(False)

        in_devs = health.get("input_devices") or []
        out_devs = health.get("output_devices") or []
        self.in_dev_combo.clear()
        self.in_dev_combo.addItems([d["name"] for d in in_devs] or ["No input device detected"])
        self.out_dev_combo.clear()
        self.out_dev_combo.addItems([d["name"] for d in out_devs] or ["No output device detected"])

        rows = []
        stt_info = health.get("stt") or {}
        rows.append(
            (
                str(stt_info.get("provider", "faster-whisper")),
                "local",
                "yes",
                "yes" if stt_info.get("available") else "no",
                f"Model: {stt_info.get('model_size', 'tiny')}",
            )
        )
        for item in health.get("tts") or []:
            rows.append(
                (
                    item["provider_id"],
                    "local" if item["is_local"] else "cloud",
                    "yes" if item["enabled"] else "no",
                    "yes" if item["available"] else "no",
                    item["detail"],
                )
            )
        _fill_table(self.health_table, rows, empty_text="No voice providers detected.")
        self.note_label.setText(st.get("last_error") or st["note"])

    def _on_start(self) -> None:
        self.backend.voice_start()
        self.refresh()

    def _on_stop(self) -> None:
        self.backend.voice_stop()
        self.refresh()

    def _on_toggle_mute(self) -> None:
        st = self.backend.get_voice_overview()
        if st["muted"]:
            self.backend.voice_unmute()
        else:
            self.backend.voice_mute()
        self.refresh()

    def _on_interrupt(self) -> None:
        self.backend.voice_interrupt()
        self.note_label.setText("Speech/generation interrupted (barge-in).")
        self.refresh()

    def _on_ptt(self) -> None:
        self.btn_ptt.setEnabled(False)
        self.note_label.setText("Listening for one spoken turn...")
        self.workers.submit(
            self.backend.voice_push_to_talk,
            on_success=self._on_ptt_done,
            on_error=lambda msg: self.note_label.setText(f"Voice error: {msg}"),
            on_done=lambda: self.btn_ptt.setEnabled(True),
        )

    def _on_ptt_done(self, res: Dict[str, Any]) -> None:
        if res.get("status") == "ok":
            self.note_label.setText(f"You: {res.get('transcript', '')} → ULTRON: {res.get('response', '')}")
        else:
            self.note_label.setText(str(res.get("error") or f"Voice turn ended: {res.get('status')}"))
        self.refresh()

    def _on_apply_tts(self) -> None:
        self.backend.voice_set_tts_prefs(
            provider=self.tts_combo.currentText(),
            speed=self.speed_spin.value(),
            volume=self.volume_spin.value(),
        )
        self.note_label.setText(f"Voice settings applied (provider={self.tts_combo.currentText()}).")
        self.refresh()

    def _on_test_speaker(self) -> None:
        res = self.backend.voice_test_speaker()
        self.note_label.setText(
            "Speaker test triggered." if res.get("status") == "ok" else str(res.get("error") or "Speaker unavailable.")
        )

    def _on_test_mic(self) -> None:
        self.btn_test_mic.setEnabled(False)
        self.workers.submit(
            self.backend.voice_test_mic,
            on_success=lambda r: self.note_label.setText(
                f"Mic check OK (RMS={r.get('rms_level')}). Buffer discarded."
                if r.get("status") == "ok"
                else str(r.get("error") or f"Mic status: {r.get('status')}")
            ),
            on_error=lambda m: self.note_label.setText(f"Mic test failed: {m}"),
            on_done=lambda: self.btn_test_mic.setEnabled(True),
        )

    def _on_enable_wake(self) -> None:
        reply = QMessageBox.question(
            self,
            "Enable Offline Wake Word",
            "Enable local opt-in wake-word standby? No audio is uploaded or retained in memory.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.backend.voice_enable_wake_word(opt_in=True)
            self.refresh()

    def _on_pause_wake(self) -> None:
        self.backend.voice_pause_wake_word()
        self.refresh()

    def _on_disable_wake(self) -> None:
        self.backend.voice_disable_wake_word()
        self.refresh()

    def _on_enable_continuous(self) -> None:
        reply = QMessageBox.question(
            self,
            "Enable Continuous Conversation Mode",
            "Enable continuous voice conversation mode? Click Stop All at any time to exit.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.backend.voice_enable_continuous(opt_in=True)
            self.refresh()

    def _on_disable_continuous(self) -> None:
        self.backend.voice_disable_continuous()
        self.refresh()

    def _on_delete_voice_id(self) -> None:
        self.backend.voice_delete_id()
        self.privacy_label.setText("Voice ID profile cleared. No speaker embeddings stored.")
        self.refresh()


# ======================================================================
# D. VISUAL INTELLIGENCE (Phase 6 — Vision & Environmental Awareness)
# ======================================================================
class VisionPage(BaseSectionPage):
    """Interactive privacy-first Vision Center (camera OFF & local-only by default)."""

    def __init__(
        self,
        backend: DesktopBackendService,
        workers: WorkerCoordinator,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(
            "Visual Intelligence",
            "Permission-gated camera preview, screenshot understanding, OCR, and local/cloud VLM analysis.",
            backend,
            workers,
            parent,
        )
        self._current_bytes: Optional[bytes] = None
        self._current_artifact_id: Optional[str] = None

        self.camera_badge = StatusBadge("Camera OFF · Safe", tone="neutral")
        self.privacy_badge = StatusBadge("Local Only · No Uploads", tone="ok")
        self.refresh_btn = QPushButton("Refresh Vision")
        self.refresh_btn.clicked.connect(self.refresh)
        self.header_actions.addWidget(self.camera_badge)
        self.header_actions.addWidget(self.privacy_badge)
        self.header_actions.addWidget(self.refresh_btn)

        # Camera Preview & Controls
        cam_card = SectionCard(
            "Camera Preview & Explicit Controls",
            "Camera stays OFF by default and requires CAPTURE_CAMERA permission. Frames are never stored continuously.",
        )
        dev_row = QHBoxLayout()
        dev_row.addWidget(QLabel("Camera Device:"))
        self.camera_combo = QComboBox()
        dev_row.addWidget(self.camera_combo, 1)
        self.perm_status_label = QLabel("Permission: Denied")
        self.perm_status_label.setObjectName("MutedText")
        dev_row.addWidget(self.perm_status_label)
        cam_card.body_layout.addLayout(dev_row)

        self.preview_label = QLabel("Camera OFF — No visual capture device enabled.")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumHeight(200)
        self.preview_label.setStyleSheet(
            f"background-color: {PALETTE['bg_input']}; border: 1px dashed {PALETTE['border_strong']}; "
            f"border-radius: 8px; color: {PALETTE['text_muted']};"
        )
        cam_card.body_layout.addWidget(self.preview_label)

        cam_btns = QHBoxLayout()
        cam_btns.setSpacing(8)
        self.btn_start_cam = QPushButton("Start Camera")
        self.btn_start_cam.clicked.connect(self._on_start_camera)
        self.btn_pause_cam = QPushButton("Pause")
        self.btn_pause_cam.clicked.connect(self._on_pause_camera)
        self.btn_stop_cam = QPushButton("Stop Camera")
        self.btn_stop_cam.clicked.connect(self._on_stop_camera)
        self.btn_disable_cam = QPushButton("Disable")
        self.btn_disable_cam.clicked.connect(self._on_disable_camera)
        self.btn_capture_cam = QPushButton("Capture Frame")
        self.btn_capture_cam.clicked.connect(self._on_capture_frame)
        self.btn_capture_screen = QPushButton("Capture Screen")
        self.btn_capture_screen.setObjectName("PrimaryButton")
        self.btn_capture_screen.clicked.connect(self._on_capture_screen)
        self.btn_dispose_frame = QPushButton("Dispose Frame")
        self.btn_dispose_frame.clicked.connect(self.dispose_current_frame)
        for btn in (
            self.btn_start_cam,
            self.btn_pause_cam,
            self.btn_stop_cam,
            self.btn_disable_cam,
            self.btn_capture_cam,
            self.btn_capture_screen,
            self.btn_dispose_frame,
        ):
            cam_btns.addWidget(btn)
        cam_btns.addStretch(1)
        cam_card.body_layout.addLayout(cam_btns)
        self.body_layout.addWidget(cam_card)

        # Ask About Image & OCR
        qa_card = SectionCard(
            "Ask About Image & OCR",
            "Text inside images is treated strictly as untrusted data and never executes actions or saves memories.",
        )
        q_row = QHBoxLayout()
        self.question_box = QLineEdit()
        self.question_box.setPlaceholderText("Ask a question about the captured frame or screenshot...")
        self.provider_combo = QComboBox()
        self.provider_combo.addItems(["local_ollama", "cloud_gemini"])
        self.provider_combo.currentTextChanged.connect(self._on_provider_changed)
        self.cloud_consent_check = QCheckBox("Consent to cloud upload")
        self.cloud_consent_check.setChecked(False)
        self.btn_analyze = QPushButton("Analyze")
        self.btn_analyze.setObjectName("PrimaryButton")
        self.btn_analyze.clicked.connect(self._on_analyze)
        self.btn_ocr = QPushButton("Run OCR")
        self.btn_ocr.clicked.connect(self._on_ocr)
        q_row.addWidget(self.question_box, 1)
        q_row.addWidget(self.provider_combo)
        q_row.addWidget(self.cloud_consent_check)
        q_row.addWidget(self.btn_analyze)
        q_row.addWidget(self.btn_ocr)
        qa_card.body_layout.addLayout(q_row)

        self.result_box = QTextEdit()
        self.result_box.setReadOnly(True)
        self.result_box.setMinimumHeight(110)
        self.result_box.setPlaceholderText("Analysis descriptions and OCR text appear here...")
        qa_card.body_layout.addWidget(self.result_box)

        self.providers_table = _make_readonly_table(["Provider", "Locality", "Enabled", "Available", "Model", "Status"])
        self.providers_table.setMinimumHeight(100)
        qa_card.body_layout.addWidget(self.providers_table)
        self.body_layout.addWidget(qa_card)

        self.status_label = QLabel("Camera OFF. No frames retained.")
        self.status_label.setObjectName("MutedText")
        self.status_label.setWordWrap(True)
        self.body_layout.addWidget(self.status_label)

    def refresh(self) -> None:
        info = self.backend.get_vision_overview()
        cam_state = str(info.get("camera_state", "off"))
        if cam_state == "active":
            self.camera_badge.set_state("CAMERA ACTIVE — LIVE", tone="error")
        elif cam_state == "paused":
            self.camera_badge.set_state("Camera Paused", tone="warn")
        elif cam_state == "disabled":
            self.camera_badge.set_state("Camera Disabled", tone="neutral")
        else:
            self.camera_badge.set_state("Camera OFF · Safe", tone="neutral")

        self.perm_status_label.setText(
            "Permission: Granted (CAPTURE_CAMERA)"
            if info.get("camera_permitted")
            else "Permission: Denied (default-deny)"
        )

        self.camera_combo.clear()
        devs = info.get("devices") or []
        if devs:
            for d in devs:
                self.camera_combo.addItem(str(d["name"]), int(d["index"]))
        else:
            self.camera_combo.addItem(
                "No camera detected" if info.get("camera_available") else "opencv-python not installed",
                -1,
            )

        rows = [
            (
                p["provider_id"],
                "local" if p["is_local"] else "cloud",
                "yes" if p["enabled"] else "no",
                "yes" if p["available"] else "no",
                p["model"],
                p["detail"],
            )
            for p in (info.get("providers") or [])
        ]
        _fill_table(self.providers_table, rows, empty_text="No vision providers configured.")

    def _on_provider_changed(self, value: str) -> None:
        if value == "cloud_gemini":
            self.privacy_badge.set_state("Cloud VLM · Consent Required", tone="warn")
        else:
            self.privacy_badge.set_state("Local Only · No Uploads", tone="ok")

    def _show_frame(self, image_bytes: bytes, source_label: str) -> None:
        self._current_bytes = image_bytes
        pix = QPixmap()
        if pix.loadFromData(image_bytes):
            scaled = pix.scaled(480, 220, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.preview_label.setPixmap(scaled)
        else:
            self.preview_label.setText(f"Captured frame ({len(image_bytes)} bytes, {source_label})")

    def dispose_current_frame(self) -> None:
        aid = self._current_artifact_id
        self._current_bytes = None
        self._current_artifact_id = None
        self.backend.vision_dispose_frame(aid)
        self.preview_label.clear()
        self.preview_label.setText("Camera OFF — Frame disposed from memory.")
        self.status_label.setText("Active frame disposed immediately.")

    def _on_start_camera(self) -> None:
        idx = self.camera_combo.currentData()
        dev = int(idx) if isinstance(idx, int) and idx >= 0 else 0
        try:
            self.backend.camera_start(dev)
            self.status_label.setText(f"Camera {dev} started.")
        except Exception as exc:
            self.status_label.setText(str(exc))
        self.refresh()

    def _on_pause_camera(self) -> None:
        self.backend.camera_pause()
        self.refresh()

    def _on_stop_camera(self) -> None:
        self.backend.camera_stop()
        self.dispose_current_frame()
        self.refresh()

    def _on_disable_camera(self) -> None:
        self.backend.camera_disable()
        self.dispose_current_frame()
        self.refresh()

    def _on_capture_frame(self) -> None:
        try:
            res = self.backend.vision_capture_frame()
        except Exception as exc:
            self.status_label.setText(str(exc))
            return
        if res.get("status") != "ok":
            self.status_label.setText(str(res.get("error") or "Camera capture unavailable."))
            return
        self._current_artifact_id = None
        self._show_frame(res["image_bytes"], "camera")
        self.status_label.setText(f"Captured transient camera frame ({res['width']}x{res['height']}).")

    def _on_capture_screen(self) -> None:
        res = self.backend.vision_capture_screen()
        if res.get("status") != "ok":
            self.status_label.setText(str(res.get("error") or "Screen capture failed."))
            return
        self._current_artifact_id = res.get("artifact_id")
        raw = res.get("image_bytes")
        if raw:
            self._show_frame(raw, res.get("source", "screen"))
        self.status_label.setText(
            f"Captured screenshot {res['width']}x{res['height']} ({self._current_artifact_id})."
        )

    def _on_ocr(self) -> None:
        if not self._current_bytes:
            self.status_label.setText("Capture a frame or screenshot first.")
            return
        res = self.backend.vision_run_ocr(self._current_bytes)
        if res.get("status") == "ok":
            self.result_box.setPlainText(f"[UNTRUSTED OCR DATA · {res['engine']}]\n{res.get('text', '')}")
        else:
            self.result_box.setPlainText(str(res.get("error") or "OCR unavailable."))

    def _on_analyze(self) -> None:
        if not self._current_bytes:
            self.status_label.setText("Capture a frame or screenshot first.")
            return
        use_cloud = self.provider_combo.currentText() == "cloud_gemini"
        question = self.question_box.text().strip() or "Describe what is visible in this image."
        consent = self.cloud_consent_check.isChecked()
        tok: Optional[str] = None
        req_id: Optional[str] = None

        if use_cloud:
            if not consent:
                self.status_label.setText("Check 'Consent to cloud upload' before using a cloud VLM.")
                return
            reply = QMessageBox.question(
                self,
                "Confirm Cloud Image Upload",
                "Upload the current captured image to Gemini Cloud VLM for analysis?\n"
                "Local-only mode will never upload images automatically.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                self.status_label.setText("Cloud image upload cancelled.")
                return
            req_id = f"vision_{id(self._current_bytes)}"
            tok = self.backend.issue_cloud_vision_confirmation(request_id=req_id)

        self.btn_analyze.setEnabled(False)
        self.workers.submit(
            self.backend.vision_analyze_image,
            self._current_bytes,
            question,
            use_cloud=use_cloud,
            cloud_consent=consent,
            confirmation_token=tok,
            request_id=req_id,
            on_success=self._on_analysis_done,
            on_error=lambda m: self.result_box.setPlainText(f"Error: {m}"),
            on_done=lambda: self.btn_analyze.setEnabled(True),
        )

    def _on_analysis_done(self, res: Dict[str, Any]) -> None:
        if res.get("status") == "ok":
            loc = "local" if res.get("is_local") else "cloud"
            self.result_box.setPlainText(
                f"[{res.get('provider')} · {loc} · {res.get('model')}]\n"
                f"{res.get('description', '')}\n\n"
                f"Note: {res.get('untrusted_data_notice', '')}"
            )
            self.status_label.setText("Analysis complete (no actions executed, no memories saved).")
        else:
            self.result_box.setPlainText(str(res.get("error") or f"Status: {res.get('status')}"))
            self.status_label.setText(f"Analysis status: {res.get('status')}")


# ======================================================================
# E. MEMORY CENTER
# ======================================================================
class MemoryPage(BaseSectionPage):
    """Interactive permission-first Memory Center with FTS5 search, CRUD, approvals, and audit."""

    def __init__(
        self,
        backend: DesktopBackendService,
        workers: WorkerCoordinator,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(
            "Memory Center",
            "Permission-first memory control: permanent memories save only with explicit user approval.",
            backend,
            workers,
            parent,
        )
        self.refresh_btn = QPushButton("Refresh Memories")
        self.refresh_btn.clicked.connect(self.refresh)
        self.header_actions.addWidget(StatusBadge("Permission-First · FTS5", tone="ok"))
        self.header_actions.addWidget(self.refresh_btn)

        grid = QGridLayout()
        grid.setSpacing(12)
        self.tile_short = MetricTile("Short-Term Messages", "—", "In-memory ContextManager turns")
        self.tile_long = MetricTile("Approved Memories", "—", "Stored locally in SQLite + FTS5")
        self.tile_pending = MetricTile("Pending Approvals", "0", "Waiting for your explicit decision")
        grid.addWidget(self.tile_short, 0, 0)
        grid.addWidget(self.tile_long, 0, 1)
        grid.addWidget(self.tile_pending, 0, 2)
        self.body_layout.addLayout(grid)

        # Pending Approvals Card
        pending_card = SectionCard(
            "Pending Memory Approvals",
            "Denied proposals are discarded immediately (only a hash is kept so ULTRON never asks again).",
        )
        self.pending_table = _make_readonly_table(["Proposal ID", "Category", "Layer", "Importance", "Content"])
        self.pending_table.setMinimumHeight(100)
        pending_card.body_layout.addWidget(self.pending_table)
        p_btns = QHBoxLayout()
        self.btn_approve = QPushButton("Approve Selected")
        self.btn_approve.setObjectName("PrimaryButton")
        self.btn_approve.clicked.connect(self._approve_selected)
        self.btn_deny = QPushButton("Deny Selected")
        self.btn_deny.clicked.connect(self._deny_selected)
        p_btns.addWidget(self.btn_approve)
        p_btns.addWidget(self.btn_deny)
        p_btns.addStretch(1)
        pending_card.body_layout.addLayout(p_btns)
        self.body_layout.addWidget(pending_card)

        # Search & Explicit Add Bar
        controls_card = SectionCard("Search & Manage Saved Memories")
        search_row = QHBoxLayout()
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("FTS5 search approved memories...")
        self.search_box.returnPressed.connect(self.run_search)
        self.btn_search = QPushButton("Search")
        self.btn_search.clicked.connect(self.run_search)
        self.btn_clear_search = QPushButton("Show All")
        self.btn_clear_search.clicked.connect(self.refresh)
        search_row.addWidget(self.search_box, 1)
        search_row.addWidget(self.btn_search)
        search_row.addWidget(self.btn_clear_search)
        controls_card.body_layout.addLayout(search_row)

        add_row = QHBoxLayout()
        self.add_box = QLineEdit()
        self.add_box.setPlaceholderText("Explicitly add a permanent memory...")
        self.category_combo = QComboBox()
        self.category_combo.addItems(["general", "preference", "fact", "project", "episodic"])
        self.btn_add = QPushButton("Save Memory")
        self.btn_add.setObjectName("PrimaryButton")
        self.btn_add.clicked.connect(self.add_memory)
        add_row.addWidget(self.add_box, 1)
        add_row.addWidget(self.category_combo)
        add_row.addWidget(self.btn_add)
        controls_card.body_layout.addLayout(add_row)

        self.memory_table = _make_readonly_table(["ID", "Category", "Importance", "Source", "Updated", "Content"])
        controls_card.body_layout.addWidget(self.memory_table)

        action_row = QHBoxLayout()
        self.btn_edit = QPushButton("Edit Selected")
        self.btn_edit.clicked.connect(self._edit_selected)
        self.btn_delete = QPushButton("Delete Selected")
        self.btn_delete.clicked.connect(self._delete_selected)
        action_row.addWidget(self.btn_edit)
        action_row.addWidget(self.btn_delete)
        action_row.addStretch(1)
        controls_card.body_layout.addLayout(action_row)

        self.error_label = QLabel("")
        self.error_label.setObjectName("MutedText")
        controls_card.body_layout.addWidget(self.error_label)
        self.body_layout.addWidget(controls_card)

        audit_card = SectionCard("Memory Audit History", "Redacted log of saves, approvals, denials, edits, and deletions.")
        self.audit_table = _make_readonly_table(["Timestamp", "Event", "Outcome", "Memory ID", "Detail"])
        self.audit_table.setMinimumHeight(110)
        audit_card.body_layout.addWidget(self.audit_table)
        self.body_layout.addWidget(audit_card)

    def refresh(self) -> None:
        self.refresh_btn.setEnabled(False)
        self.workers.submit(
            self._load_all,
            on_success=self._apply_bundle,
            on_error=lambda msg: self.error_label.setText(msg),
            on_done=lambda: self.refresh_btn.setEnabled(True),
        )

    def _load_all(self) -> Dict[str, Any]:
        return {
            "snapshot": self.backend.get_memory_snapshot(),
            "pending": self.backend.get_pending_memory_proposals(),
            "audit": self.backend.get_memory_audit_log(limit=25),
        }

    def _apply_bundle(self, bundle: Dict[str, Any]) -> None:
        self._apply_snapshot(bundle["snapshot"])
        pending = bundle.get("pending") or []
        self.tile_pending.set_metric(str(len(pending)), "Waiting for your explicit decision")
        p_rows = [
            (
                p["proposal_id"],
                p["category"],
                p["layer"],
                f"{float(p['importance']):.2f}",
                p["content"],
            )
            for p in pending
        ]
        _fill_table(self.pending_table, p_rows, empty_text="No pending memory proposals.")
        audit = bundle.get("audit") or []
        a_rows = [
            (
                str(ev.get("timestamp", ""))[:19],
                ev.get("event_type", ""),
                ev.get("outcome", ""),
                ev.get("memory_id") or "—",
                ev.get("detail", ""),
            )
            for ev in audit
        ]
        _fill_table(self.audit_table, a_rows, empty_text="No memory audit events recorded yet.")

    def _apply_snapshot(self, snap: MemorySnapshot) -> None:
        self.tile_short.set_metric(str(len(snap.short_term_messages)), "Bounded active turn buffer")
        if snap.error:
            self.tile_long.set_metric("Unavailable", snap.error)
            self.error_label.setText(snap.error)
            _fill_table(self.memory_table, [], empty_text=snap.error)
            return

        self.error_label.setText("")
        self.tile_long.set_metric(str(len(snap.long_term_records)), f"DB: {snap.db_path}")
        rows = [
            (
                r["id"],
                r["category"],
                f"{float(r['importance']):.2f}",
                r["source"],
                str(r["updated_at"])[:19],
                r["content"],
            )
            for r in snap.long_term_records
        ]
        _fill_table(self.memory_table, rows, empty_text="No persistent memories saved yet.")

    def run_search(self) -> None:
        query = self.search_box.text().strip()
        if not query:
            self.refresh()
            return
        hits = self.backend.search_memories(query, limit=30)
        rows = [
            (
                r["id"],
                r["category"],
                f"{float(r['importance']):.2f}",
                r["source"],
                str(r["updated_at"])[:19],
                r["content"],
            )
            for r in hits
        ]
        _fill_table(self.memory_table, rows, empty_text="No matching memories found.")
        self.error_label.setText(f"Showing {len(hits)} FTS5 search result(s) for '{query}'.")

    def add_memory(self) -> None:
        content = self.add_box.text().strip()
        if not content:
            return
        category = self.category_combo.currentText()
        try:
            res = self.backend.add_memory_explicit(content, category=category)
        except Exception as exc:
            self.error_label.setText(str(exc))
            return
        if res.get("status") == "ok":
            self.add_box.clear()
            self.error_label.setText(f"Saved memory [{res['memory_id']}].")
            self.refresh()
        else:
            self.error_label.setText(str(res.get("error") or "Unable to save memory."))

    def _selected_id(self, table: QTableWidget) -> Optional[str]:
        row = table.currentRow()
        if row < 0:
            return None
        item = table.item(row, 0)
        if item is None:
            return None
        val = item.text().strip()
        return val if val and not val.startswith("No ") else None

    def _approve_selected(self) -> None:
        pid = self._selected_id(self.pending_table)
        if not pid:
            return
        res = self.backend.approve_memory_proposal(pid)
        self.error_label.setText(
            f"Approved and saved memory [{res.get('memory_id')}]."
            if res.get("status") == "ok"
            else str(res.get("error") or "Approval failed.")
        )
        self.refresh()

    def _deny_selected(self) -> None:
        pid = self._selected_id(self.pending_table)
        if not pid:
            return
        self.backend.deny_memory_proposal(pid)
        self.error_label.setText("Denied and discarded proposal. ULTRON will not ask again.")
        self.refresh()

    def _edit_selected(self) -> None:
        mid = self._selected_id(self.memory_table)
        if not mid:
            return
        row = self.memory_table.currentRow()
        current_item = self.memory_table.item(row, 5)
        current_text = current_item.text() if current_item else ""
        new_text, ok = QInputDialog.getText(self, "Edit Memory", "Updated memory text:", text=current_text)
        if not ok or not new_text.strip():
            return
        try:
            res = self.backend.update_memory_explicit(mid, content=new_text.strip())
            self.error_label.setText(
                f"Updated memory [{mid}]." if res.get("status") == "ok" else str(res.get("error"))
            )
        except Exception as exc:
            self.error_label.setText(str(exc))
            return
        self.refresh()

    def _delete_selected(self) -> None:
        mid = self._selected_id(self.memory_table)
        if not mid:
            return
        reply = QMessageBox.question(
            self,
            "Delete Memory",
            f"Permanently delete memory [{mid}]?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        res = self.backend.delete_memory_explicit(mid)
        self.error_label.setText(
            f"Deleted memory [{mid}]." if res.get("status") == "ok" else str(res.get("error") or "Delete failed.")
        )
        self.refresh()


# ======================================================================
# F. COMPUTER CONTROL
# ======================================================================
class ComputerPage(BaseSectionPage):
    """Workspace roots, registered actions, and SAFE-tier inspections via ExecutionEngine."""

    def __init__(
        self,
        backend: DesktopBackendService,
        workers: WorkerCoordinator,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(
            "Computer Control",
            "Inspect approved workspace roots, registered automation capabilities, and SAFE desktop telemetry.",
            backend,
            workers,
            parent,
        )
        self.header_actions.addWidget(StatusBadge("SAFE Inspection · Phase 4 Controls", tone="accent"))

        self.body_layout.addWidget(
            PlannedBanner(
                "Phase 4 — Controlled Actions",
                "All inspections below pass through Orchestrator -> ExecutionEngine -> PermissionEngine. "
                "Mouse, keyboard, screenshot viewer, and app-launch controls will be exposed in Phase 4.",
            )
        )

        overview = backend.get_computer_overview()
        meta_card = SectionCard("Registered Capabilities & Workspace Boundaries")
        self.workspaces_label = QLabel(
            "Approved Workspaces: " + (", ".join(overview.workspaces) or "None configured")
        )
        self.workspaces_label.setObjectName("MonoText")
        self.workspaces_label.setWordWrap(True)
        meta_card.body_layout.addWidget(self.workspaces_label)

        self.actions_label = QLabel(
            "Registered Handlers: " + (", ".join(overview.registered_actions) or "None")
        )
        self.actions_label.setObjectName("MutedText")
        self.actions_label.setWordWrap(True)
        meta_card.body_layout.addWidget(self.actions_label)

        btn_row = QHBoxLayout()
        self.btn_active_win = QPushButton("Inspect Active Window (SAFE)")
        self.btn_active_win.clicked.connect(self._inspect_active_window)
        self.btn_list_apps = QPushButton("List Running & Registered Apps (SAFE)")
        self.btn_list_apps.clicked.connect(self._inspect_apps)
        btn_row.addWidget(self.btn_active_win)
        btn_row.addWidget(self.btn_list_apps)
        btn_row.addStretch(1)
        meta_card.body_layout.addLayout(btn_row)
        self.body_layout.addWidget(meta_card)

        result_card = SectionCard("Latest Verified Execution Output")
        self.output_box = QTextEdit()
        self.output_box.setReadOnly(True)
        self.output_box.setMinimumHeight(200)
        self.output_box.setPlainText("Click an inspection button above to run a SAFE ExecutionEngine check.")
        result_card.body_layout.addWidget(self.output_box)
        self.body_layout.addWidget(result_card)

    def _inspect_active_window(self) -> None:
        self.btn_active_win.setEnabled(False)
        self.workers.submit(
            self.backend.inspect_active_window,
            on_success=self._render_outcome,
            on_error=lambda err: self.output_box.setPlainText(f"Inspection failed: {err}"),
            on_done=lambda: self.btn_active_win.setEnabled(True),
        )

    def _inspect_apps(self) -> None:
        self.btn_list_apps.setEnabled(False)
        self.workers.submit(
            self.backend.inspect_applications,
            on_success=self._render_outcome,
            on_error=lambda err: self.output_box.setPlainText(f"Inspection failed: {err}"),
            on_done=lambda: self.btn_list_apps.setEnabled(True),
        )

    def _render_outcome(self, outcome: Dict[str, Any]) -> None:
        lines = [
            f"Action: {outcome.get('action_name')}  |  Status: {outcome.get('status')}  |  Verified: {outcome.get('verified')}",
            f"Action ID: {outcome.get('action_id')}  |  Timestamp: {outcome.get('timestamp')}",
        ]
        if outcome.get("error"):
            lines.append(f"Error: {outcome['error']}")
        res = outcome.get("result")
        if isinstance(res, dict):
            lines.append("")
            if "title" in res:
                lines.append(f"Title: {res.get('title')}")
                lines.append(f"Process: {res.get('process_name')} (PID {res.get('pid')})")
                lines.append(f"Geometry: {res.get('width')}x{res.get('height')}")
            if "applications" in res:
                apps = res.get("applications") or []
                lines.append(f"Running applications ({len(apps)}):")
                for item in apps[:20]:
                    lines.append(f"  - {item.get('name')} (PID {item.get('pid')})")
            if "installed_applications" in res:
                installed = res.get("installed_applications") or []
                lines.append(f"Installed registered applications ({len(installed)}):")
                for item in installed:
                    lines.append(f"  - {item.get('name')} ({item.get('executable')})")
        self.output_box.setPlainText("\n".join(lines))


# ======================================================================
# G. PERMISSION CENTER
# ======================================================================
class PermissionsPage(BaseSectionPage):
    """Real-time inspection of PermissionEngine tiers, active grants, and SQLite audit log."""

    def __init__(
        self,
        backend: DesktopBackendService,
        workers: WorkerCoordinator,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(
            "Permission Center",
            "Live view of default SAFE permissions, user-granted capabilities, and security audit trail.",
            backend,
            workers,
            parent,
        )
        self.refresh_btn = QPushButton("Refresh Permissions")
        self.refresh_btn.clicked.connect(self.refresh)
        self.header_actions.addWidget(StatusBadge("Read-Only · Management Phase 4", tone="accent"))
        self.header_actions.addWidget(self.refresh_btn)

        self.body_layout.addWidget(
            PlannedBanner(
                "Phase 4 — Grant / Revoke UI",
                "Default-deny security model is active. Interactive grant/revoke buttons with confirmation dialogs "
                "will arrive in Phase 4 (terminal /permissions commands remain active).",
            )
        )

        safe_card = SectionCard("Default SAFE Permissions")
        self.safe_table = _make_readonly_table(["Action", "Tier", "Grant Type", "Target"])
        safe_card.body_layout.addWidget(self.safe_table)
        self.body_layout.addWidget(safe_card)

        user_card = SectionCard("User-Granted Permissions (One-Time / Temporary / Permanent)")
        self.user_table = _make_readonly_table(["Action", "Tier", "Grant Type", "Target", "Expires"])
        user_card.body_layout.addWidget(self.user_table)
        self.body_layout.addWidget(user_card)

        audit_card = SectionCard("Security Audit Log (SQLite PermissionStore)")
        self.audit_table = _make_readonly_table(["Timestamp", "Event", "Action", "Tier", "Outcome", "Reason"])
        audit_card.body_layout.addWidget(self.audit_table)
        self.body_layout.addWidget(audit_card)

    def refresh(self) -> None:
        self.refresh_btn.setEnabled(False)
        self.workers.submit(
            self.backend.get_permissions_snapshot,
            on_success=self._apply_snapshot,
            on_done=lambda: self.refresh_btn.setEnabled(True),
        )

    def _apply_snapshot(self, snap: PermissionsSnapshot) -> None:
        _fill_table(
            self.safe_table,
            [(r["action"], r["tier"], r["grant_type"], r["target"]) for r in snap.default_safe],
            empty_text="No default SAFE permissions active.",
        )
        _fill_table(
            self.user_table,
            [(r["action"], r["tier"], r["grant_type"], r["target"], r["expires_at"]) for r in snap.user_grants],
            empty_text="No user-granted permissions active (default-deny).",
        )
        _fill_table(
            self.audit_table,
            [
                (
                    str(ev.get("timestamp", ""))[:19],
                    ev.get("event_type", ""),
                    ev.get("action", ""),
                    ev.get("tier", ""),
                    ev.get("outcome", ""),
                    ev.get("reason", ""),
                )
                for ev in snap.audit_events
            ],
            empty_text="No permission audit events recorded yet.",
        )


# ======================================================================
# H. MISSION CONTROL (Phase 4 Plans + Phase 7 Tool Registry)
# ======================================================================
class MissionPage(BaseSectionPage):
    """Interactive Mission Control for bounded plans and the centralized Tool Registry."""

    def __init__(
        self,
        backend: DesktopBackendService,
        workers: WorkerCoordinator,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(
            "Mission Control",
            "Draft & execute bounded plans and inspect/control registered desktop tools under PermissionEngine.",
            backend,
            workers,
            parent,
        )
        self._plans_cache: Dict[str, Dict[str, Any]] = {}
        self._selected_plan_id: Optional[str] = None
        self._executing = False

        self._tools_cache: Dict[str, Dict[str, Any]] = {}
        self._selected_tool_id: Optional[str] = None
        self._running_tool = False

        self.refresh_btn = QPushButton("Refresh All")
        self.refresh_btn.clicked.connect(self.refresh)
        self.header_actions.addWidget(StatusBadge("Phase 4–7 · Plans & Tool Registry", tone="accent"))
        self.header_actions.addWidget(self.refresh_btn)

        self.tabs = QTabWidget()
        self.body_layout.addWidget(self.tabs)

        # --------------------------------------------------------------
        # Tab 1: Bounded Execution Plans (Phase 4)
        # --------------------------------------------------------------
        plans_tab = QWidget()
        plans_layout = QVBoxLayout(plans_tab)
        plans_layout.setContentsMargins(6, 10, 6, 6)
        plans_layout.setSpacing(12)

        composer_card = SectionCard(
            "Create Execution Plan",
            "Drafts a bounded DAG plan (max 8 steps). Nothing executes until you explicitly approve it.",
        )
        row = QHBoxLayout()
        row.setSpacing(8)
        self.goal_box = QLineEdit()
        self.goal_box.setPlaceholderText("e.g., check system status and then list running apps")
        self.goal_box.returnPressed.connect(self.create_plan)
        self.btn_create = QPushButton("Create Plan")
        self.btn_create.setObjectName("PrimaryButton")
        self.btn_create.clicked.connect(self.create_plan)
        row.addWidget(self.goal_box, 1)
        row.addWidget(self.btn_create)
        composer_card.body_layout.addLayout(row)

        self.status_label = QLabel("Ready. Every step is verified against PermissionEngine.")
        self.status_label.setObjectName("MutedText")
        self.status_label.setWordWrap(True)
        composer_card.body_layout.addWidget(self.status_label)
        plans_layout.addWidget(composer_card)

        plans_card = SectionCard("Active & Historical Plans")
        self.plans_table = _make_readonly_table(["Plan ID", "Status", "Progress", "Goal", "Updated"])
        self.plans_table.setMinimumHeight(120)
        self.plans_table.itemSelectionChanged.connect(self._on_plan_selected)
        plans_card.body_layout.addWidget(self.plans_table)

        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)
        self.btn_approve_run = QPushButton("Approve & Run")
        self.btn_approve_run.setObjectName("PrimaryButton")
        self.btn_approve_run.clicked.connect(self.approve_and_run_selected)
        self.btn_pause = QPushButton("Pause")
        self.btn_pause.clicked.connect(self.pause_selected)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.cancel_selected)
        self.btn_reject = QPushButton("Reject")
        self.btn_reject.clicked.connect(self.reject_selected)
        for btn in (self.btn_approve_run, self.btn_pause, self.btn_cancel, self.btn_reject):
            ctrl_row.addWidget(btn)
        ctrl_row.addStretch(1)
        plans_card.body_layout.addLayout(ctrl_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        plans_card.body_layout.addWidget(self.progress_bar)
        plans_layout.addWidget(plans_card)

        steps_card = SectionCard("Plan Steps & Verification Results")
        self.steps_table = _make_readonly_table(
            ["Step", "Action", "Target", "Depends On", "Tier", "Policy", "Attempts", "Status", "Result / Error"]
        )
        self.steps_table.setMinimumHeight(160)
        steps_card.body_layout.addWidget(self.steps_table)
        plans_layout.addWidget(steps_card)
        self.tabs.addTab(plans_tab, "Execution Plans")

        # --------------------------------------------------------------
        # Tab 2: Centralized Tool Registry (Phase 7)
        # --------------------------------------------------------------
        tools_tab = QWidget()
        tools_layout = QVBoxLayout(tools_tab)
        tools_layout.setContentsMargins(6, 10, 6, 6)
        tools_layout.setSpacing(12)

        reg_card = SectionCard(
            "Registered Tools & Plugins",
            "Intelligence ULTRON ki, authority user ki. LLMs cannot register tools or bypass PermissionEngine.",
        )
        self.tools_table = _make_readonly_table(
            ["Tool ID", "Name", "Permission", "Risk", "Health", "State", "Last Status", "Description"]
        )
        self.tools_table.setMinimumHeight(180)
        self.tools_table.itemSelectionChanged.connect(self._on_tool_selected)
        reg_card.body_layout.addWidget(self.tools_table)

        tctrl_row = QHBoxLayout()
        tctrl_row.setSpacing(8)
        self.btn_tool_health = QPushButton("Run Health Checks")
        self.btn_tool_health.clicked.connect(self.check_tools_health)
        self.btn_tool_toggle = QPushButton("Enable / Disable")
        self.btn_tool_toggle.clicked.connect(self.toggle_selected_tool)
        self.btn_plugin_approve = QPushButton("Approve Plugin")
        self.btn_plugin_approve.clicked.connect(self.approve_selected_plugin)
        self.btn_plugin_approve.setEnabled(False)
        for btn in (self.btn_tool_health, self.btn_tool_toggle, self.btn_plugin_approve):
            tctrl_row.addWidget(btn)
        tctrl_row.addStretch(1)
        reg_card.body_layout.addLayout(tctrl_row)

        self.tool_detail_label = QLabel("Select a tool to inspect schema, health, or run it under PermissionEngine.")
        self.tool_detail_label.setObjectName("MutedText")
        self.tool_detail_label.setWordWrap(True)
        reg_card.body_layout.addWidget(self.tool_detail_label)
        tools_layout.addWidget(reg_card)

        run_card = SectionCard(
            "Execute Selected Tool",
            "Sensitive tools always require explicit confirmation; untrusted tool outputs are isolated.",
        )
        run_row = QHBoxLayout()
        run_row.setSpacing(8)
        self.tool_params_box = QLineEdit()
        self.tool_params_box.setPlaceholderText('Optional JSON parameters (e.g., {"scope": "all"})')
        self.tool_target_box = QLineEdit()
        self.tool_target_box.setPlaceholderText("Optional target override")
        self.tool_target_box.setMaximumWidth(220)
        self.btn_run_tool = QPushButton("Run Tool")
        self.btn_run_tool.setObjectName("PrimaryButton")
        self.btn_run_tool.clicked.connect(self.run_selected_tool)
        run_row.addWidget(self.tool_params_box, 1)
        run_row.addWidget(self.tool_target_box)
        run_row.addWidget(self.btn_run_tool)
        run_card.body_layout.addLayout(run_row)

        self.tool_output_box = QTextEdit()
        self.tool_output_box.setReadOnly(True)
        self.tool_output_box.setMinimumHeight(110)
        self.tool_output_box.setPlainText("Select a tool above and click Run Tool to inspect normalized output.")
        run_card.body_layout.addWidget(self.tool_output_box)
        tools_layout.addWidget(run_card)

        history_card = SectionCard("Tool Execution History")
        self.tool_history_table = _make_readonly_table(
            ["Exec ID", "Tool ID", "Action", "Target", "Status", "Verified", "ms", "Summary", "Timestamp"]
        )
        self.tool_history_table.setMinimumHeight(130)
        history_card.body_layout.addWidget(self.tool_history_table)
        tools_layout.addWidget(history_card)

        self.tabs.addTab(tools_tab, "Tool Registry")

    def refresh(self) -> None:
        plans = self.backend.list_plans()
        self._plans_cache = {p["plan_id"]: p for p in plans}
        rows = [
            (
                p["plan_id"],
                p["status"],
                f"{int(round(float(p['progress']) * 100))}%",
                p["goal"],
                str(p.get("updated_at", ""))[:19],
            )
            for p in plans
        ]
        _fill_table(self.plans_table, rows, empty_text="No execution plans created yet.")
        if self._selected_plan_id and self._selected_plan_id in self._plans_cache:
            self._render_plan_detail(self._plans_cache[self._selected_plan_id])
        elif plans:
            self._selected_plan_id = plans[0]["plan_id"]
            self.plans_table.selectRow(0)
            self._render_plan_detail(plans[0])
        else:
            self._selected_plan_id = None
            self.progress_bar.setValue(0)
            _fill_table(self.steps_table, [], empty_text="Select or create a plan to inspect its steps.")

        self.refresh_tools()

    def refresh_tools(self) -> None:
        tools = self.backend.list_registered_tools()
        self._tools_cache = {t["tool_id"]: t for t in tools}
        t_rows = []
        for t in tools:
            health_str = "Healthy" if (t["available"] and t["healthy"]) else ("Unavailable" if not t["available"] else "Unhealthy")
            if t["is_plugin"] and not t["approved"]:
                state_str = "Plugin (Unapproved)"
            elif t["enabled"]:
                state_str = "Enabled"
            else:
                state_str = "Disabled"
            t_rows.append(
                (
                    t["tool_id"],
                    t["name"],
                    t["action"],
                    t["risk_level"],
                    health_str,
                    state_str,
                    t["last_status"],
                    t["description"],
                )
            )
        _fill_table(self.tools_table, t_rows, empty_text="No registered tools found.")

        history = self.backend.get_tool_history(limit=30)
        h_rows = [
            (
                h["execution_id"],
                h["tool_id"],
                h["action"],
                h["target"] or "—",
                h["status"],
                "yes" if h["verified"] else "no",
                f"{float(h['duration_ms']):.1f}",
                h["summary"],
                str(h.get("timestamp", ""))[:19],
            )
            for h in history
        ]
        _fill_table(self.tool_history_table, h_rows, empty_text="No tool executions recorded yet.")

        if self._selected_tool_id and self._selected_tool_id in self._tools_cache:
            self._render_tool_detail(self._tools_cache[self._selected_tool_id])
        elif tools:
            self._selected_tool_id = tools[0]["tool_id"]
            self.tools_table.selectRow(0)
            self._render_tool_detail(tools[0])

    def _on_tool_selected(self) -> None:
        row = self.tools_table.currentRow()
        if row < 0:
            return
        item = self.tools_table.item(row, 0)
        if item is None:
            return
        tid = item.text().strip()
        tool = self._tools_cache.get(tid)
        if tool is not None:
            self._selected_tool_id = tid
            self._render_tool_detail(tool)

    def _render_tool_detail(self, tool: Dict[str, Any]) -> None:
        is_unapproved_plugin = bool(tool.get("is_plugin") and not tool.get("approved"))
        self.btn_plugin_approve.setEnabled(is_unapproved_plugin)
        self.btn_tool_toggle.setText("Disable" if tool.get("enabled") else "Enable")
        confirm_note = " | Confirmation: REQUIRED" if tool.get("requires_confirmation") else ""
        untrusted_note = " | Output: Untrusted Data" if tool.get("untrusted_output") else ""
        self.tool_detail_label.setText(
            f"[{tool['tool_id']}] {tool['name']} — Risk: {tool['risk_level']} ({tool['action']})"
            f"{confirm_note}{untrusted_note} | Health: {tool.get('health_reason', 'OK')}"
        )

    def check_tools_health(self) -> None:
        self.backend.check_tools_health()
        self.refresh_tools()

    def toggle_selected_tool(self) -> None:
        tid = self._selected_tool_id
        if not tid or tid not in self._tools_cache:
            return
        tool = self._tools_cache[tid]
        try:
            self.backend.set_tool_enabled(tid, not bool(tool.get("enabled")))
            self.refresh_tools()
        except Exception as exc:
            self.tool_output_box.setPlainText(f"Unable to toggle tool '{tid}': {exc}")

    def approve_selected_plugin(self) -> None:
        tid = self._selected_tool_id
        if not tid or tid not in self._tools_cache:
            return
        tool = self._tools_cache[tid]
        reply = QMessageBox.question(
            self,
            "Approve Third-Party Plugin",
            f"Approve third-party plugin '{tid}' ({tool.get('name')})?\n"
            f"Permission: {tool.get('action')} ({tool.get('risk_level')})\n\n"
            "Plugins stay disabled unless explicitly approved. PermissionEngine still enforces grants.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            self.tool_output_box.setPlainText(f"Plugin approval declined for '{tid}'.")
            return
        self.backend.approve_plugin_tool(tid, confirmed=True)
        self.refresh_tools()

    def run_selected_tool(self) -> None:
        tid = self._selected_tool_id
        if not tid or tid not in self._tools_cache or self._running_tool:
            return
        tool = self._tools_cache[tid]
        raw_json = self.tool_params_box.text().strip()
        params: Dict[str, Any] = {}
        if raw_json:
            try:
                parsed = json.loads(raw_json)
                if not isinstance(parsed, dict):
                    raise ValueError("JSON params must be an object.")
                params = parsed
            except Exception as exc:
                self.tool_output_box.setPlainText(f"Parameter JSON error: {exc}")
                return

        target_override = self.tool_target_box.text().strip() or None
        eff_target = target_override
        if eff_target is None:
            target_param = tool.get("target_param")
            if isinstance(target_param, str) and target_param in params and params[target_param] is not None:
                cand = str(params[target_param]).strip()
                if cand:
                    eff_target = cand
        if eff_target is None:
            default_target = tool.get("default_target")
            if isinstance(default_target, str) and default_target.strip():
                eff_target = default_target.strip()
        req_id = f"tool_{uuid.uuid4().hex[:12]}"
        confirmation_token: Optional[str] = None
        if tool.get("requires_confirmation"):
            reply = QMessageBox.question(
                self,
                "Confirm Sensitive Tool Execution",
                f"Execute SENSITIVE tool '{tid}' ({tool.get('action')})?\n"
                f"Target: {eff_target or '(none)'}\n\n"
                "Authorize this sensitive action once?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                self.tool_output_box.setPlainText(f"Confirmation declined for '{tid}'.")
                return
            confirmation_token = self.backend.issue_tool_confirmation(
                tid,
                target=eff_target,
                request_id=req_id,
            )

        self._running_tool = True
        self.btn_run_tool.setEnabled(False)
        self.tool_output_box.setPlainText(f"Running '{tid}'...")
        self.workers.submit(
            self.backend.execute_registered_tool,
            tid,
            params=params,
            target=target_override,
            confirmation_token=confirmation_token,
            request_id=req_id,
            on_success=self._on_tool_executed,
            on_error=lambda err: self.tool_output_box.setPlainText(f"Tool execution failed: {err}"),
            on_done=self._on_tool_done,
        )

    def _on_tool_executed(self, result: Dict[str, Any]) -> None:
        lines = [
            f"Tool: {result.get('tool_id')} | Status: {result.get('status')} | Verified: {result.get('verified')} | Duration: {result.get('duration_ms')} ms",
            f"Action: {result.get('action')} ({result.get('risk_level')}) | Target: {result.get('target') or '—'}",
        ]
        if result.get("untrusted_data"):
            lines.append("Notice: Returned text/data is marked UNTRUSTED_DATA (isolated from prompt instructions).")
        if result.get("error"):
            lines.append(f"Error: {result.get('error')}")
        if result.get("data") is not None:
            lines.append("")
            lines.append(json.dumps(result["data"], indent=2, default=str))
        self.tool_output_box.setPlainText("\n".join(lines))
        self.refresh_tools()

    def _on_tool_done(self) -> None:
        self._running_tool = False
        self.btn_run_tool.setEnabled(True)

    def create_plan(self) -> None:
        goal = self.goal_box.text().strip()
        if not goal:
            return
        self.btn_create.setEnabled(False)
        self.status_label.setText("Building bounded execution plan...")
        self.workers.submit(
            self.backend.create_plan,
            goal,
            on_success=self._on_plan_created,
            on_error=self._on_plan_error,
            on_done=lambda: self.btn_create.setEnabled(True),
        )

    def _on_plan_created(self, plan: Dict[str, Any]) -> None:
        self.goal_box.clear()
        self._selected_plan_id = plan["plan_id"]
        self.status_label.setText(
            f"Drafted plan [{plan['plan_id']}] with {len(plan['steps'])} step(s). Review and click Approve & Run."
        )
        self.refresh()

    def _on_plan_error(self, message: str) -> None:
        self.status_label.setText(f"Plan error: {message}")

    def _on_plan_selected(self) -> None:
        row = self.plans_table.currentRow()
        if row < 0:
            return
        item = self.plans_table.item(row, 0)
        if item is None:
            return
        pid = item.text().strip()
        plan = self._plans_cache.get(pid)
        if plan is not None:
            self._selected_plan_id = pid
            self._render_plan_detail(plan)

    def _render_plan_detail(self, plan: Dict[str, Any]) -> None:
        self.progress_bar.setValue(int(round(float(plan.get("progress", 0.0)) * 100)))
        step_rows = [
            (
                s["step_id"],
                s["action"],
                s["target"] or "—",
                ", ".join(s["depends_on"]) or "—",
                s["risk_tier"],
                s["policy"],
                str(s["attempts"]),
                s["status"],
                s.get("error") or s.get("result_summary") or "—",
            )
            for s in plan.get("steps", [])
        ]
        _fill_table(self.steps_table, step_rows, empty_text="Plan has no steps.")
        if plan.get("summary"):
            self.status_label.setText(f"[{plan['plan_id']}] {plan['status']} — {plan['summary']}")

    def approve_and_run_selected(self) -> None:
        pid = self._selected_plan_id
        if not pid or self._executing:
            return
        plan = self.backend.get_plan(pid)
        if plan is None:
            return

        confirmation_tokens: Dict[str, str] = {}
        # Explicitly confirm any SENSITIVE step via dialog before minting a bound single-use token.
        for step in plan.get("steps", []):
            if step["status"] in {"PENDING", "AWAITING_CONFIRMATION"} and step["policy"] == "NEEDS_CONFIRMATION":
                reply = QMessageBox.question(
                    self,
                    "Confirm Sensitive Plan Step",
                    f"Plan {pid}, step {step['step_id']}:\n"
                    f"Action: {step['action']}\nTarget: {step.get('target') or '(none)'}\n\n"
                    "Authorize this sensitive action once?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    self.status_label.setText(f"Confirmation declined for step '{step['step_id']}'.")
                    return
                tok = self.backend.issue_step_confirmation(pid, step["step_id"])
                if tok:
                    confirmation_tokens[step["step_id"]] = tok

        self._executing = True
        self.btn_approve_run.setEnabled(False)
        self.status_label.setText(f"Executing plan [{pid}]...")
        self.workers.submit(
            self.backend.execute_plan,
            pid,
            approved=True,
            confirmation_tokens=confirmation_tokens,
            on_success=self._on_plan_executed,
            on_error=self._on_plan_error,
            on_done=self._on_exec_done,
        )

    def _on_plan_executed(self, plan: Dict[str, Any]) -> None:
        self._selected_plan_id = plan["plan_id"]
        self.refresh()

    def _on_exec_done(self) -> None:
        self._executing = False
        self.btn_approve_run.setEnabled(True)

    def pause_selected(self) -> None:
        if not self._selected_plan_id:
            return
        self.backend.pause_plan(self._selected_plan_id)
        self.refresh()

    def cancel_selected(self) -> None:
        if not self._selected_plan_id:
            return
        self.backend.cancel_plan(self._selected_plan_id)
        self.refresh()

    def reject_selected(self) -> None:
        if not self._selected_plan_id:
            return
        self.backend.reject_plan(self._selected_plan_id)
        self.refresh()


# ======================================================================
# I. SETTINGS
# ======================================================================
class SettingsPage(BaseSectionPage):
    """Runtime theme & routing policy controls plus sanitized configuration snapshot."""

    theme_changed = Signal(str)

    def __init__(
        self,
        backend: DesktopBackendService,
        workers: WorkerCoordinator,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(
            "Settings",
            "Switch appearance themes, AI routing policy, and inspect sanitized local storage settings.",
            backend,
            workers,
            parent,
        )
        self.refresh_btn = QPushButton("Refresh Settings")
        self.refresh_btn.clicked.connect(self.refresh)
        self.header_actions.addWidget(StatusBadge("Interactive · Secrets Hidden", tone="accent"))
        self.header_actions.addWidget(self.refresh_btn)

        controls_card = SectionCard(
            "Appearance & AI Routing",
            "Changes apply immediately for this session. API keys are never displayed here.",
        )
        row = QHBoxLayout()
        row.setSpacing(12)

        row.addWidget(QLabel("Theme:"))
        self.theme_combo = QComboBox()
        for tid, label in list_themes():
            self.theme_combo.addItem(label, tid)
        idx = self.theme_combo.findData(current_theme_name())
        if idx >= 0:
            self.theme_combo.setCurrentIndex(idx)
        self.theme_combo.currentIndexChanged.connect(self._on_theme_selected)
        row.addWidget(self.theme_combo)

        row.addSpacing(20)
        row.addWidget(QLabel("Routing Policy:"))
        self.policy_combo = QComboBox()
        self.policy_combo.addItems(
            ["cloud_first_local_fallback", "local_first", "local_only", "task_routed"]
        )
        self.policy_combo.currentTextChanged.connect(self._on_policy_selected)
        row.addWidget(self.policy_combo)
        row.addStretch(1)
        controls_card.body_layout.addLayout(row)

        self.feedback_label = QLabel("")
        self.feedback_label.setObjectName("MutedText")
        controls_card.body_layout.addWidget(self.feedback_label)
        self.body_layout.addWidget(controls_card)

        card = SectionCard(
            "Configuration & Storage",
            "Environment variables prefixed with ULTRON_ override defaults cleanly.",
        )
        self.settings_table = _make_readonly_table(["Setting", "Value"])
        card.body_layout.addWidget(self.settings_table)
        self.body_layout.addWidget(card)

    def _on_theme_selected(self) -> None:
        tid = self.theme_combo.currentData()
        if isinstance(tid, str):
            self.theme_changed.emit(tid)
            self.feedback_label.setText(f"Theme switched to {self.theme_combo.currentText()}.")
            self.refresh()

    def _on_policy_selected(self, policy_name: str) -> None:
        if not policy_name:
            return
        res = self.backend.set_routing_policy(policy_name)
        if res.get("status") == "ok":
            self.feedback_label.setText(f"Routing policy set to '{policy_name}'.")
            self.refresh()
        elif res.get("status") == "unavailable":
            self.feedback_label.setText("Direct Ollama mode active (no ProviderRouter attached).")

    def refresh(self) -> None:
        data = self.backend.get_settings_snapshot()
        self.policy_combo.blockSignals(True)
        self.policy_combo.setCurrentText(data.get("routing_policy", "local_only"))
        self.policy_combo.blockSignals(False)

        self.theme_combo.blockSignals(True)
        t_idx = self.theme_combo.findData(current_theme_name())
        if t_idx >= 0:
            self.theme_combo.setCurrentIndex(t_idx)
        self.theme_combo.blockSignals(False)

        rows = [
            ("Application Name", data["app_name"]),
            ("Ollama Server URL", data["ollama_base_url"]),
            ("Active Model", data["ollama_model"]),
            ("Routing Policy", data.get("routing_policy", "local_only")),
            ("Active Providers", data.get("providers", "ollama")),
            ("STT Provider", data.get("stt_provider", "faster-whisper")),
            ("TTS Provider", data.get("tts_provider", "kokoro")),
            ("Request Timeout", data["ollama_timeout"]),
            ("Temperature", data["ollama_temperature"]),
            ("Max Tokens", data["ollama_max_tokens"]),
            ("SQLite Database Path", data["db_path"]),
            ("SQLite Database Size", data["db_size"]),
            ("Log File Path", data["log_file"]),
            ("Log File Size", data["log_size"]),
            ("UI Theme", data["theme"]),
        ]
        _fill_table(self.settings_table, rows)
