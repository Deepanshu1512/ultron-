"""Modular view pages (Sections A-I) for ULTRON's PySide6 desktop interface."""

from __future__ import annotations

import html
from typing import Any, Callable, Dict, List, Optional, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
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
# C. VOICE CENTER (Phase 3 UI Integration)
# ======================================================================
class VoicePage(BaseSectionPage):
    """Voice status view adhering strictly to explicit-mic privacy rules."""

    def __init__(
        self,
        backend: DesktopBackendService,
        workers: WorkerCoordinator,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(
            "Voice Center",
            "Speech recognition and TTS subsystem telemetry (microphone never activates silently).",
            backend,
            workers,
            parent,
        )
        self.refresh_btn = QPushButton("Refresh Status")
        self.refresh_btn.clicked.connect(self.refresh)
        self.header_actions.addWidget(StatusBadge("UI Controls · Phase 3", tone="planned"))
        self.header_actions.addWidget(self.refresh_btn)

        self.body_layout.addWidget(
            PlannedBanner(
                "Phase 3 — Planned UI",
                "VoiceConversationManager (Faster-Whisper STT + Windows SAPI TTS) is active in CLI via /voice. "
                "Interactive desktop buttons are staged for Phase 3 so microphone controls stay explicit.",
            )
        )

        grid = QGridLayout()
        grid.setSpacing(12)
        self.tile_mic = MetricTile("Microphone", "OFF", "Never accessed silently")
        self.tile_stt = MetricTile("Recognition Engine", "Faster-Whisper", "Hindi / English / Hinglish")
        self.tile_tts = MetricTile("Speech Output", "Windows SAPI", "Local synthesis")
        self.tile_lang = MetricTile("Language Mode", "auto", "Configurable per session")
        grid.addWidget(self.tile_mic, 0, 0)
        grid.addWidget(self.tile_stt, 0, 1)
        grid.addWidget(self.tile_tts, 0, 2)
        grid.addWidget(self.tile_lang, 0, 3)
        self.body_layout.addLayout(grid)

        controls = SectionCard("Planned Voice Controls (Phase 3)")
        row = QHBoxLayout()
        for label in ("Start Voice (Phase 3)", "Push-to-Talk (Phase 3)", "Mute Mic (Phase 3)", "Stop Speech (Phase 3)"):
            btn = QPushButton(label)
            btn.setEnabled(False)
            row.addWidget(btn)
        row.addStretch(1)
        controls.body_layout.addLayout(row)
        self.note_label = QLabel("")
        self.note_label.setObjectName("MutedText")
        controls.body_layout.addWidget(self.note_label)
        self.body_layout.addWidget(controls)

    def refresh(self) -> None:
        st = self.backend.get_voice_overview()
        if st["active"]:
            self.tile_mic.set_metric("Active (Explicit)", f"Listening: {st['listening']} · Muted: {st['muted']}")
        else:
            self.tile_mic.set_metric("OFF", "Explicit user start required")
        self.tile_tts.set_metric("Speaking" if st["speaking"] else "Idle", "Windows Speech API")
        self.tile_lang.set_metric(str(st["language"]), st.get("last_error") or "No errors")
        self.note_label.setText(st["note"])


# ======================================================================
# D. VISUAL INTELLIGENCE (Phase 5 Planned)
# ======================================================================
class VisionPage(BaseSectionPage):
    """Planned camera and visual intelligence workspace (Camera OFF by default)."""

    def __init__(
        self,
        backend: DesktopBackendService,
        workers: WorkerCoordinator,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(
            "Visual Intelligence",
            "Camera observation, scene understanding, and gesture recognition.",
            backend,
            workers,
            parent,
        )
        self.header_actions.addWidget(StatusBadge("Planned · Phase 5", tone="planned"))
        self.body_layout.addWidget(
            PlannedBanner(
                "Phase 5 — Planned",
                "Camera subsystem is not active in Phase 1. Camera hardware stays OFF by default with no silent capture. "
                "Consent-based facial recognition and object/scene understanding will be integrated in Phase 5.",
            )
        )

        card = SectionCard("Camera Preview & Controls (Unavailable in Phase 1)")
        preview = QLabel("Camera OFF — No visual capture device enabled.")
        preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview.setMinimumHeight(200)
        preview.setStyleSheet(
            f"background-color: {PALETTE['bg_input']}; border: 1px dashed {PALETTE['border_strong']}; "
            f"border-radius: 8px; color: {PALETTE['text_muted']};"
        )
        card.body_layout.addWidget(preview)

        row = QHBoxLayout()
        for label in ("Enable Camera (Phase 5)", "Capture Frame (Phase 5)", "Disable Camera (Phase 5)"):
            btn = QPushButton(label)
            btn.setEnabled(False)
            row.addWidget(btn)
        row.addStretch(1)
        card.body_layout.addLayout(row)
        self.body_layout.addWidget(card)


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
# H. MISSION CONTROL (Future Phase 7)
# ======================================================================
class MissionPage(BaseSectionPage):
    """Unimplemented future module cleanly identified as unavailable."""

    def __init__(
        self,
        backend: DesktopBackendService,
        workers: WorkerCoordinator,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(
            "Mission Control",
            "Future project tracking, task orchestration, priorities, deadlines, and multi-agent workflows.",
            backend,
            workers,
            parent,
        )
        self.header_actions.addWidget(StatusBadge("Planned · Phase 7", tone="planned"))
        self.body_layout.addWidget(
            PlannedBanner(
                "Unavailable — Planned (Phase 7)",
                "Mission Control has not been implemented yet. No placeholder project timelines, deadlines, or fake "
                "progress bars are shown here. It will connect to multi-agent workflow orchestration in Phase 7.",
            )
        )
        card = SectionCard("Planned Scope")
        info = QLabel(
            "• Projects & milestone tracking\n"
            "• Task priorities, deadlines, and blockers\n"
            "• Multi-agent execution workflows"
        )
        info.setObjectName("MutedText")
        card.body_layout.addWidget(info)
        self.body_layout.addWidget(card)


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
