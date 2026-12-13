"""Application-layer facade exposing existing ULTRON backend services safely to PySide6."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit, urlunsplit

from brain.llm_manager import LLMError
from config.settings import Settings
from core.orchestrator import Orchestrator
from core.permissions import Action
from voice.conversation import VoiceConversationManager


def _sanitize_url(url: str) -> str:
    parts = urlsplit(url)
    if not parts.scheme or not parts.netloc:
        return url
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    return urlunsplit((parts.scheme, netloc, parts.path.rstrip("/"), "", ""))


def _file_size_label(path_str: str) -> str:
    path = Path(path_str)
    if not path.exists() or not path.is_file():
        return "Not created yet"
    size = path.stat().st_size
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.2f} MB"


@dataclass(frozen=True)
class HomeSnapshot:
    """Real runtime telemetry for Home / Command Center."""

    app_name: str
    mode: str
    server_url: str
    model_name: str
    ollama_connected: bool
    model_installed: Optional[bool]
    connection_label: str
    connection_detail: str
    system_status: Optional[Dict[str, Any]]
    system_error: Optional[str]
    tasks: List[Dict[str, Any]] = field(default_factory=list)
    recent_audit: List[Dict[str, Any]] = field(default_factory=list)
    permission_counts: Dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class MemorySnapshot:
    """Read-only snapshot of short-term context and persistent SQLite memories."""

    read_allowed: bool
    short_term_messages: List[Dict[str, str]]
    long_term_records: List[Dict[str, Any]]
    db_path: str
    error: Optional[str] = None


@dataclass(frozen=True)
class PermissionsSnapshot:
    """Read-only snapshot of PermissionEngine grants and PermissionStore audit events."""

    default_safe: List[Dict[str, Any]]
    user_grants: List[Dict[str, Any]]
    audit_events: List[Dict[str, Any]]


@dataclass(frozen=True)
class ComputerOverview:
    """Read-only view of approved workspaces and registered actions."""

    workspaces: List[str]
    registered_actions: List[str]


class DesktopBackendService:
    """Thread-safe Application Layer bridge between PySide6 views and ULTRON core."""

    def __init__(
        self,
        orchestrator: Orchestrator,
        *,
        settings: Optional[Settings] = None,
        voice_manager: Optional[VoiceConversationManager] = None,
    ) -> None:
        self._orchestrator = orchestrator
        self._settings = settings or getattr(orchestrator, "_settings", None) or Settings()
        self._voice_manager = voice_manager
        # Serialize access to non-thread-safe shared backend state (ContextManager, TaskManager, MemoryDatabase).
        self._op_lock = threading.RLock()

    @property
    def orchestrator(self) -> Orchestrator:
        return self._orchestrator

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def voice_manager(self) -> Optional[VoiceConversationManager]:
        return self._voice_manager

    # ------------------------------------------------------------------
    # LLM & Home Command Center
    # ------------------------------------------------------------------
    def check_connection_status(self) -> Dict[str, Any]:
        """Query local Ollama server & configured model availability safely."""
        llm = self._orchestrator.llm_manager
        cfg = llm.config
        safe_url = _sanitize_url(cfg.base_url)
        try:
            llm.check_connection()
        except LLMError as exc:
            return {
                "connected": False,
                "model_installed": None,
                "server_url": safe_url,
                "model_name": cfg.model,
                "label": "Unavailable",
                "detail": str(exc),
            }
        except Exception:
            return {
                "connected": False,
                "model_installed": None,
                "server_url": safe_url,
                "model_name": cfg.model,
                "label": "Unavailable",
                "detail": f"Unable to reach Ollama at {safe_url}.",
            }

        try:
            installed = llm.model_exists(cfg.model)
        except LLMError as exc:
            return {
                "connected": True,
                "model_installed": None,
                "server_url": safe_url,
                "model_name": cfg.model,
                "label": "Connected (Model Unknown)",
                "detail": str(exc),
            }
        except Exception:
            return {
                "connected": True,
                "model_installed": None,
                "server_url": safe_url,
                "model_name": cfg.model,
                "label": "Connected (Model Unknown)",
                "detail": "Connected to Ollama, but model verification failed.",
            }

        if installed:
            return {
                "connected": True,
                "model_installed": True,
                "server_url": safe_url,
                "model_name": cfg.model,
                "label": "Connected · Model Ready",
                "detail": f"{cfg.model} ready on {safe_url}",
            }
        return {
            "connected": True,
            "model_installed": False,
            "server_url": safe_url,
            "model_name": cfg.model,
            "label": "Model Missing",
            "detail": f"Connected to {safe_url}, but '{cfg.model}' is not installed.",
        }

    def get_home_snapshot(self, *, check_llm: bool = True) -> HomeSnapshot:
        """Gather real host metrics, tasks, permissions, and connection state."""
        conn_info = (
            self.check_connection_status()
            if check_llm
            else {
                "connected": False,
                "model_installed": None,
                "server_url": _sanitize_url(self._orchestrator.llm_manager.config.base_url),
                "model_name": self._orchestrator.llm_manager.config.model,
                "label": "Not Checked",
                "detail": "Click Refresh to probe Ollama.",
            }
        )

        with self._op_lock:
            sys_outcome = self._orchestrator.execute_action(
                Action.READ_SYSTEM_INFO,
                target="host",
                operation="status",
            )
            system_status: Optional[Dict[str, Any]] = None
            system_error: Optional[str] = None
            if sys_outcome.get("status") == "success" and isinstance(sys_outcome.get("result"), dict):
                system_status = dict(sys_outcome["result"])
            else:
                system_error = str(sys_outcome.get("error") or "System status unavailable.")

            raw_tasks = self._orchestrator.task_manager.list_tasks()
            tasks: List[Dict[str, Any]] = []
            for task in reversed(raw_tasks[-12:]):
                tasks.append(
                    {
                        "id": task.id[:8],
                        "status": task.status.value,
                        "input": self._summarize_task_input(task.input),
                        "timestamp": task.timestamp.strftime("%H:%M:%S"),
                    }
                )

            perms = self._orchestrator.execution_engine.permission_engine
            details = perms.list_permission_details()
            default_count = sum(1 for item in details if item.is_default)
            user_count = sum(1 for item in details if not item.is_default)
            audit_events = perms.get_audit_log(limit=8)

        return HomeSnapshot(
            app_name=self._settings.app_name,
            mode="Safe-Tier Interactive · Explicit Permissions",
            server_url=conn_info["server_url"],
            model_name=conn_info["model_name"],
            ollama_connected=bool(conn_info["connected"]),
            model_installed=conn_info["model_installed"],
            connection_label=conn_info["label"],
            connection_detail=conn_info["detail"],
            system_status=system_status,
            system_error=system_error,
            tasks=tasks,
            recent_audit=audit_events,
            permission_counts={"default_safe": default_count, "user_granted": user_count},
        )

    # ------------------------------------------------------------------
    # Chat / Conversation (Phase 1 -> Orchestrator.process_input)
    # ------------------------------------------------------------------
    def send_chat_message(self, user_input: str) -> Dict[str, Any]:
        """Process one user input turn through the existing Orchestrator."""
        with self._op_lock:
            return self._orchestrator.process_input(user_input)

    def reset_conversation_context(self) -> None:
        """Reset transient working context without clearing persistent memories."""
        with self._op_lock:
            self._orchestrator.reset_context()

    def get_recent_messages(self) -> List[Dict[str, str]]:
        """Return recent messages held in short-term ContextManager."""
        with self._op_lock:
            raw = self._orchestrator.context_manager.get_recent_messages()
        normalized: List[Dict[str, str]] = []
        for item in raw:
            if isinstance(item, dict):
                normalized.append(
                    {
                        "role": str(item.get("role", "user")),
                        "content": str(item.get("content", "")),
                    }
                )
            else:
                normalized.append({"role": "user", "content": str(item)})
        return normalized

    # ------------------------------------------------------------------
    # Read-Only Subsystem Snapshots (Memory, Permissions, Computer, Voice, Settings)
    # ------------------------------------------------------------------
    def get_memory_snapshot(self, *, limit: int = 50) -> MemorySnapshot:
        """Read current short-term messages and SQLite long-term memories."""
        with self._op_lock:
            short_msgs = self.get_recent_messages()
            perms = self._orchestrator.execution_engine.permission_engine
            allowed = bool(perms.is_allowed(Action.READ_MEMORY))
            if not allowed:
                return MemorySnapshot(
                    read_allowed=False,
                    short_term_messages=short_msgs,
                    long_term_records=[],
                    db_path=self._settings.db_path,
                    error="Memory read access is currently not permitted.",
                )
            try:
                records = self._orchestrator.memory_manager.list_memories(limit=limit)
            except Exception:
                return MemorySnapshot(
                    read_allowed=True,
                    short_term_messages=short_msgs,
                    long_term_records=[],
                    db_path=self._settings.db_path,
                    error="Unable to read persistent memory storage.",
                )
            rows: List[Dict[str, Any]] = []
            for rec in records:
                rows.append(
                    {
                        "id": getattr(rec, "id", ""),
                        "category": getattr(rec, "category", "general"),
                        "content": getattr(rec, "content", ""),
                        "importance": getattr(rec, "importance", 0.5),
                        "updated_at": getattr(rec, "updated_at", ""),
                        "source": getattr(rec, "source", "user"),
                    }
                )
            return MemorySnapshot(
                read_allowed=True,
                short_term_messages=short_msgs,
                long_term_records=rows,
                db_path=self._settings.db_path,
            )

    def get_permissions_snapshot(self, *, audit_limit: int = 25) -> PermissionsSnapshot:
        """Read current PermissionEngine grants and SQLite audit history."""
        with self._op_lock:
            perms = self._orchestrator.execution_engine.permission_engine
            details = perms.list_permission_details()
            default_safe: List[Dict[str, Any]] = []
            user_grants: List[Dict[str, Any]] = []
            for item in details:
                entry = {
                    "action": item.action.name,
                    "tier": item.tier.value,
                    "grant_type": item.grant_type.value,
                    "target": item.target or "—",
                    "expires_at": item.expires_at or "Never",
                }
                if item.is_default:
                    default_safe.append(entry)
                else:
                    user_grants.append(entry)
            audit_events = perms.get_audit_log(limit=audit_limit)
            return PermissionsSnapshot(
                default_safe=default_safe,
                user_grants=user_grants,
                audit_events=audit_events,
            )

    def get_computer_overview(self) -> ComputerOverview:
        """Return approved workspace roots and registered computer actions."""
        with self._op_lock:
            comp = self._orchestrator.computer
            workspaces = [str(p) for p in comp.file_manager.allowed_roots]
            actions = sorted(act.name for act in comp.execution_engine.registered_actions)
            return ComputerOverview(workspaces=workspaces, registered_actions=actions)

    def inspect_active_window(self) -> Dict[str, Any]:
        """Explicitly inspect the foreground window through PermissionEngine (SAFE tier)."""
        with self._op_lock:
            return self._orchestrator.execute_action(Action.READ_ACTIVE_WINDOW, target="active_window")

    def inspect_applications(self) -> Dict[str, Any]:
        """Explicitly list running and registered apps through PermissionEngine (SAFE tier)."""
        with self._op_lock:
            return self._orchestrator.execute_action(
                Action.READ_SYSTEM_INFO,
                target="host",
                operation="list_all_apps",
            )

    def get_voice_overview(self) -> Dict[str, Any]:
        """Return explicit voice subsystem status without starting audio capture."""
        if self._voice_manager is None:
            return {
                "attached": False,
                "active": False,
                "listening": False,
                "speaking": False,
                "muted": False,
                "language": "auto",
                "last_error": None,
                "note": "Microphone is OFF. Voice interaction is user-initiated only (UI controls in Phase 3).",
            }
        st = self._voice_manager.status()
        return {
            "attached": True,
            "active": st.active,
            "listening": st.listening,
            "speaking": st.speaking,
            "muted": st.muted,
            "language": st.language or "auto",
            "last_error": st.last_error,
            "note": "Explicit voice session attached.",
        }

    def get_settings_snapshot(self) -> Dict[str, Any]:
        """Return sanitized runtime settings and storage sizing."""
        cfg = self._orchestrator.llm_manager.config
        s = self._settings
        return {
            "app_name": s.app_name,
            "ollama_base_url": _sanitize_url(cfg.base_url),
            "ollama_model": cfg.model,
            "ollama_timeout": f"{cfg.timeout:.1f}s",
            "ollama_temperature": str(cfg.temperature),
            "ollama_max_tokens": str(cfg.max_tokens) if cfg.max_tokens is not None else "Unbounded (model default)",
            "db_path": s.db_path,
            "db_size": _file_size_label(s.db_path),
            "log_file": s.log_file,
            "log_size": _file_size_label(s.log_file),
            "theme": "ULTRON Dark Charcoal / Steel Cyan",
        }

    @staticmethod
    def _summarize_task_input(task_input: Any) -> str:
        if isinstance(task_input, dict):
            action = task_input.get("action", "ACTION")
            target = task_input.get("target")
            return f"{action} ({target})" if target else str(action)
        text = " ".join(str(task_input).split())
        if len(text) > 72:
            return text[:69] + "..."
        return text or "(empty)"
