"""Application-layer facade exposing existing ULTRON backend services safely to PySide6."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional
from urllib.parse import urlsplit, urlunsplit

from brain.llm_manager import LLMError
from brain.providers.base import RoutingPolicy
from config.settings import Settings
from core.events import RuntimeEventBus
from core.orchestrator import Orchestrator
from core.permissions import Action
from interface.desktop_ui.theme import get_theme_label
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

    @property
    def event_bus(self) -> Optional[RuntimeEventBus]:
        return getattr(self._orchestrator, "event_bus", None)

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

    def stream_chat_message(
        self,
        user_input: str,
        *,
        is_cancelled: Optional[Callable[[], bool]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Stream one user turn through Orchestrator.process_input_stream() safely."""
        with self._op_lock:
            stream_fn = getattr(self._orchestrator, "process_input_stream", None)
            if not callable(stream_fn):
                outcome = self._orchestrator.process_input(user_input)
                if "error" in outcome:
                    yield {"type": "error", **outcome}
                else:
                    text = outcome.get("result", {}).get("response", "")
                    if text:
                        yield {"type": "chunk", "delta": text, "provider": "local", "model": ""}
                    yield {"type": "done", **outcome}
                return
            for item in stream_fn(user_input):
                if is_cancelled is not None and is_cancelled():
                    return
                yield item

    def get_provider_telemetry(self) -> Dict[str, Any]:
        """Return sanitized provider routing policy, health snapshot, and session telemetry."""
        router = getattr(self._orchestrator, "provider_router", None)
        if router is None:
            return {
                "policy": "local_only",
                "providers": [],
                "total_calls": 0,
                "local_calls": 0,
                "cloud_calls": 0,
                "fallback_count": 0,
                "redacted_calls": 0,
                "estimated_cloud_cost_usd": 0.0,
                "last_provider": "ollama",
                "last_model": self._orchestrator.llm_manager.config.model,
                "last_ttft_ms": None,
                "last_latency_ms": None,
            }
        tel = router.get_telemetry_snapshot()
        health = [
            {
                "provider": h.provider,
                "healthy": h.healthy,
                "is_local": h.is_local,
                "model": h.model,
                "circuit_state": h.circuit_state,
                "latency_ms": h.latency_ms,
                "error": h.error,
            }
            for h in router.get_health_snapshot()
        ]
        return {
            "policy": router.policy.value,
            "providers": health,
            "total_calls": tel.total_calls,
            "local_calls": tel.local_calls,
            "cloud_calls": tel.cloud_calls,
            "fallback_count": tel.fallback_count,
            "redacted_calls": tel.redacted_calls,
            "estimated_cloud_cost_usd": tel.estimated_cloud_cost_usd,
            "last_provider": tel.last_provider,
            "last_model": tel.last_model,
            "last_ttft_ms": tel.last_ttft_ms,
            "last_latency_ms": tel.last_latency_ms,
        }

    def set_routing_policy(self, policy_name: str) -> Dict[str, Any]:
        """Update active ProviderRouter routing policy safely at runtime."""
        router = getattr(self._orchestrator, "provider_router", None)
        if router is None:
            return {"status": "unavailable", "error": "ProviderRouter is not attached."}
        try:
            policy = RoutingPolicy(policy_name)
        except ValueError:
            return {"status": "invalid", "error": f"Unknown routing policy: {policy_name}"}
        with self._op_lock:
            router.set_policy(policy)
        return {"status": "ok", "policy": policy.value}

    def add_memory_explicit(self, content: str, *, category: str = "general") -> Dict[str, Any]:
        """Explicitly save a user-initiated memory record (WRITE_MEMORY gated)."""
        with self._op_lock:
            perms = self._orchestrator.execution_engine.permission_engine
            if not perms.is_allowed(Action.WRITE_MEMORY):
                return {"status": "denied", "error": "Memory write access is not permitted."}
            rec = self._orchestrator.memory_manager.add_memory(content, category=category, source="user")
            return {"status": "ok", "memory_id": rec.id, "content": rec.content}

    def update_memory_explicit(self, memory_id: str, *, content: str) -> Dict[str, Any]:
        """Edit an existing saved memory record (WRITE_MEMORY gated)."""
        with self._op_lock:
            perms = self._orchestrator.execution_engine.permission_engine
            if not perms.is_allowed(Action.WRITE_MEMORY):
                return {"status": "denied", "error": "Memory write access is not permitted."}
            rec = self._orchestrator.memory_manager.update_memory(memory_id, content=content)
            return {"status": "ok", "memory_id": rec.id, "content": rec.content}

    def delete_memory_explicit(self, memory_id: str) -> Dict[str, Any]:
        """Delete a single saved memory record (WRITE_MEMORY gated)."""
        with self._op_lock:
            perms = self._orchestrator.execution_engine.permission_engine
            if not perms.is_allowed(Action.WRITE_MEMORY):
                return {"status": "denied", "error": "Memory write access is not permitted."}
            deleted = self._orchestrator.memory_manager.delete_memory(memory_id)
            return {"status": "ok" if deleted else "not_found"}

    # ------------------------------------------------------------------
    # Mission Control / Task Planning (Phase 4)
    # ------------------------------------------------------------------
    def create_plan(self, goal: str, *, use_llm: bool = True) -> Dict[str, Any]:
        """Draft and persist a bounded execution plan (never auto-executes)."""
        with self._op_lock:
            plan = self._orchestrator.planner.create_plan(goal, use_llm=use_llm)
            self._orchestrator.plan_executor.register_plan(plan)
            return plan.to_public_dict()

    def list_plans(self, *, limit: int = 30) -> List[Dict[str, Any]]:
        with self._op_lock:
            return [p.to_public_dict() for p in self._orchestrator.plan_executor.list_plans(limit=limit)]

    def get_plan(self, plan_id: str) -> Optional[Dict[str, Any]]:
        with self._op_lock:
            plan = self._orchestrator.plan_executor.get_plan(plan_id)
            return plan.to_public_dict() if plan is not None else None

    def execute_plan(
        self,
        plan_id: str,
        *,
        approved: bool = True,
        confirmation_tokens: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Execute an approved plan strictly through ExecutionEngine/PermissionEngine."""
        plan = self._orchestrator.plan_executor.execute_plan(
            plan_id,
            approved=approved,
            confirmation_tokens=confirmation_tokens,
        )
        return plan.to_public_dict()

    def reject_plan(self, plan_id: str) -> Dict[str, Any]:
        with self._op_lock:
            return self._orchestrator.plan_executor.reject_plan(plan_id).to_public_dict()

    def pause_plan(self, plan_id: str) -> Dict[str, Any]:
        with self._op_lock:
            return self._orchestrator.plan_executor.pause_plan(plan_id).to_public_dict()

    def cancel_plan(self, plan_id: str) -> Dict[str, Any]:
        with self._op_lock:
            return self._orchestrator.plan_executor.cancel_plan(plan_id).to_public_dict()

    def issue_step_confirmation(self, plan_id: str, step_id: str) -> Optional[str]:
        """Mint a single-use bound confirmation token after explicit user UI approval."""
        with self._op_lock:
            plan = self._orchestrator.plan_executor.get_plan(plan_id)
            if plan is None:
                return None
            step = plan.get_step(step_id)
            if step is None:
                return None
            perms = self._orchestrator.execution_engine.permission_engine
            return perms.create_confirmation(
                step.action,
                target=step.target,
                request_id=f"{plan.plan_id}:{step.step_id}:{step.attempts + 1}",
            )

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

    def get_pending_memory_proposals(self) -> List[Dict[str, Any]]:
        """Return transient memory proposals awaiting explicit user approval."""
        with self._op_lock:
            approval_mgr = getattr(self._orchestrator.memory_manager, "approval_manager", None)
            if approval_mgr is None:
                return []
            return [prop.to_public_dict() for prop in approval_mgr.list_pending()]

    def approve_memory_proposal(self, proposal_id: str, *, edited_content: Optional[str] = None) -> Dict[str, Any]:
        """Approve a pending memory proposal and persist it to SQLite."""
        with self._op_lock:
            perms = self._orchestrator.execution_engine.permission_engine
            if not perms.is_allowed(Action.WRITE_MEMORY):
                return {"status": "denied", "error": "Memory write access is not permitted."}
            approval_mgr = getattr(self._orchestrator.memory_manager, "approval_manager", None)
            if approval_mgr is None:
                return {"status": "failed", "error": "Memory approval manager unavailable."}
            record = approval_mgr.approve(proposal_id, edited_content=edited_content)
            return {"status": "ok", "memory_id": record.id, "content": record.content}

    def deny_memory_proposal(self, proposal_id: str) -> Dict[str, Any]:
        """Deny and discard a pending memory proposal permanently (hash-only)."""
        with self._op_lock:
            approval_mgr = getattr(self._orchestrator.memory_manager, "approval_manager", None)
            if approval_mgr is None:
                return {"status": "failed", "error": "Memory approval manager unavailable."}
            denied = approval_mgr.deny(proposal_id)
            return {"status": "ok" if denied else "not_found"}

    def get_memory_audit_log(self, *, limit: int = 50) -> List[Dict[str, Any]]:
        """Return recent redacted memory audit events."""
        with self._op_lock:
            getter = getattr(self._orchestrator.memory_manager, "get_audit_log", None)
            return getter(limit=limit) if callable(getter) else []

    def search_memories(self, query: str, *, limit: int = 20) -> List[Dict[str, Any]]:
        """Search approved memories using FTS5 hybrid retrieval."""
        with self._op_lock:
            perms = self._orchestrator.execution_engine.permission_engine
            if not perms.is_allowed(Action.READ_MEMORY):
                return []
            records = self._orchestrator.memory_manager.search_memories(query, limit=limit)
            return [
                {
                    "id": rec.id,
                    "category": rec.category,
                    "layer": getattr(rec, "layer", "long_term"),
                    "content": rec.content,
                    "importance": rec.importance,
                    "updated_at": rec.updated_at,
                    "source": rec.source,
                }
                for rec in records
            ]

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
                "mode": "off",
                "wake_word_enabled": False,
                "wake_word_state": "disabled",
                "continuous_enabled": False,
                "voice_id_enabled": False,
                "voice_id_enrolled": False,
                "barge_in_enabled": True,
                "stt_provider": self._settings.stt_provider,
                "tts_provider": self._settings.tts_provider,
                "last_tts_used": None,
                "last_tts_fallback_from": None,
                "last_error": None,
                "note": "Microphone is OFF. Explicit user opt-in is required before any recording.",
            }
        st = self._voice_manager.status()
        return {
            "attached": True,
            "active": st.active,
            "listening": st.listening,
            "speaking": st.speaking,
            "muted": st.muted,
            "language": st.language or "auto",
            "mode": st.mode,
            "wake_word_enabled": st.wake_word_enabled,
            "wake_word_state": st.wake_word_state,
            "continuous_enabled": st.continuous_enabled,
            "voice_id_enabled": st.voice_id_enabled,
            "voice_id_enrolled": st.voice_id_enrolled,
            "barge_in_enabled": st.barge_in_enabled,
            "stt_provider": st.stt_provider,
            "tts_provider": st.tts_provider,
            "last_tts_used": st.last_tts_used,
            "last_tts_fallback_from": st.last_tts_fallback_from,
            "last_error": st.last_error,
            "note": "Microphone is OFF until you click Start or Push-to-Talk." if not st.active else f"Voice mode: {st.mode}",
        }

    def get_voice_health(self) -> Dict[str, Any]:
        if self._voice_manager is None:
            return {"stt": {"provider": self._settings.stt_provider, "available": False}, "tts": [], "input_devices": [], "output_devices": []}
        return self._voice_manager.get_provider_health()

    def voice_start(self) -> Dict[str, Any]:
        if self._voice_manager is None:
            return {"status": "unavailable"}
        self._voice_manager.start_listening()
        return {"status": "ok", **self.get_voice_overview()}

    def voice_stop(self) -> Dict[str, Any]:
        if self._voice_manager is None:
            return {"status": "unavailable"}
        self._voice_manager.stop_listening()
        return {"status": "ok", **self.get_voice_overview()}

    def voice_mute(self) -> Dict[str, Any]:
        if self._voice_manager is None:
            return {"status": "unavailable"}
        self._voice_manager.mute()
        return {"status": "ok", **self.get_voice_overview()}

    def voice_unmute(self) -> Dict[str, Any]:
        if self._voice_manager is None:
            return {"status": "unavailable"}
        self._voice_manager.unmute()
        return {"status": "ok", **self.get_voice_overview()}

    def voice_interrupt(self) -> Dict[str, Any]:
        if self._voice_manager is None:
            return {"status": "unavailable"}
        self._voice_manager.interrupt()
        return {"status": "ok", **self.get_voice_overview()}

    def voice_push_to_talk(self) -> Dict[str, Any]:
        if self._voice_manager is None:
            return {"status": "unavailable", "error": "Voice manager unavailable."}
        res = self._voice_manager.process_voice_turn()
        return {
            "status": res.status,
            "transcript": res.transcript,
            "response": res.response,
            "error": res.error,
            "tts_error": res.tts_error,
        }

    def voice_enable_wake_word(self, *, opt_in: bool = False) -> Dict[str, Any]:
        if self._voice_manager is None:
            return {"status": "unavailable"}
        self._voice_manager.enable_wake_word(opt_in=opt_in)
        return {"status": "ok", **self.get_voice_overview()}

    def voice_pause_wake_word(self) -> Dict[str, Any]:
        if self._voice_manager is None:
            return {"status": "unavailable"}
        self._voice_manager.pause_wake_word()
        return {"status": "ok", **self.get_voice_overview()}

    def voice_disable_wake_word(self) -> Dict[str, Any]:
        if self._voice_manager is None:
            return {"status": "unavailable"}
        self._voice_manager.disable_wake_word()
        return {"status": "ok", **self.get_voice_overview()}

    def voice_enable_continuous(self, *, opt_in: bool = False) -> Dict[str, Any]:
        if self._voice_manager is None:
            return {"status": "unavailable"}
        self._voice_manager.enable_continuous_mode(opt_in=opt_in)
        return {"status": "ok", **self.get_voice_overview()}

    def voice_disable_continuous(self) -> Dict[str, Any]:
        if self._voice_manager is None:
            return {"status": "unavailable"}
        self._voice_manager.disable_continuous_mode()
        return {"status": "ok", **self.get_voice_overview()}

    def voice_set_tts_prefs(
        self,
        *,
        provider: Optional[str] = None,
        voice: Optional[str] = None,
        speed: Optional[float] = None,
        volume: Optional[int] = None,
    ) -> Dict[str, Any]:
        if self._voice_manager is None:
            return {"status": "unavailable"}
        self._voice_manager.set_tts_preferences(provider=provider, voice=voice, speed=speed, volume=volume)
        return {"status": "ok", **self.get_voice_overview()}

    def voice_test_speaker(self) -> Dict[str, Any]:
        if self._voice_manager is None:
            return {"status": "unavailable"}
        err = self._voice_manager.test_speaker()
        return {"status": "ok" if err is None else "error", "error": err}

    def voice_test_mic(self) -> Dict[str, Any]:
        if self._voice_manager is None:
            return {"status": "unavailable"}
        return self._voice_manager.test_microphone(duration_seconds=0.5)

    def voice_delete_id(self) -> Dict[str, Any]:
        if self._voice_manager is None:
            return {"status": "unavailable"}
        deleted = self._voice_manager.speaker_verifier.delete_profile()
        return {"status": "ok", "deleted": deleted}

    # ------------------------------------------------------------------
    # Vision & Environmental Awareness (Phase 6)
    # ------------------------------------------------------------------
    def get_vision_overview(self) -> Dict[str, Any]:
        cam = getattr(self._orchestrator, "camera_controller", None)
        analyzer = getattr(self._orchestrator, "vision_analyzer", None)
        perms = self._orchestrator.execution_engine.permission_engine
        cam_permitted = bool(perms.is_allowed(Action.CAPTURE_CAMERA))
        devices = [
            {"index": d.index, "name": d.name}
            for d in (cam.list_devices() if cam is not None else [])
        ]
        providers = analyzer.list_provider_health() if analyzer is not None else []
        return {
            "camera_state": cam.state.value if cam is not None else "disabled",
            "camera_available": bool(cam.is_available) if cam is not None else False,
            "camera_permitted": cam_permitted,
            "camera_device_index": cam.device_index if cam is not None else None,
            "devices": devices,
            "providers": providers,
        }

    def camera_start(self, device_index: int = 0) -> Dict[str, Any]:
        cam = getattr(self._orchestrator, "camera_controller", None)
        if cam is None:
            return {"status": "unavailable", "error": "Camera controller unavailable."}
        state = cam.start(device_index)
        return {"status": "ok", "camera_state": state.value}

    def camera_pause(self) -> Dict[str, Any]:
        cam = getattr(self._orchestrator, "camera_controller", None)
        if cam is None:
            return {"status": "unavailable"}
        return {"status": "ok", "camera_state": cam.pause().value}

    def camera_resume(self) -> Dict[str, Any]:
        cam = getattr(self._orchestrator, "camera_controller", None)
        if cam is None:
            return {"status": "unavailable"}
        return {"status": "ok", "camera_state": cam.resume().value}

    def camera_stop(self) -> Dict[str, Any]:
        cam = getattr(self._orchestrator, "camera_controller", None)
        if cam is None:
            return {"status": "unavailable"}
        return {"status": "ok", "camera_state": cam.stop().value}

    def camera_disable(self) -> Dict[str, Any]:
        cam = getattr(self._orchestrator, "camera_controller", None)
        if cam is None:
            return {"status": "unavailable"}
        return {"status": "ok", "camera_state": cam.disable().value}

    def vision_capture_frame(self) -> Dict[str, Any]:
        cam = getattr(self._orchestrator, "camera_controller", None)
        if cam is None:
            return {"status": "unavailable", "error": "Camera controller unavailable."}
        frame = cam.capture_frame()
        return {
            "status": "ok",
            "width": frame.width,
            "height": frame.height,
            "byte_length": len(frame.image_bytes),
            "captured_at": frame.captured_at,
            "image_bytes": frame.image_bytes,
            "source": "camera",
        }

    def vision_capture_screen(self, *, scope: str = "primary_display") -> Dict[str, Any]:
        screen = getattr(self._orchestrator, "screen_perception", None)
        if screen is None:
            return {"status": "unavailable", "error": "Screen perception unavailable."}
        with self._op_lock:
            res = screen.capture(scope=scope)
        if res.get("status") != "success":
            return {"status": res.get("status", "failed"), "error": res.get("error")}
        snap = res["snapshot"]
        return {
            "status": "ok",
            "artifact_id": snap.artifact_id,
            "width": snap.width,
            "height": snap.height,
            "byte_length": snap.byte_length,
            "captured_at": snap.captured_at,
            "image_bytes": screen.get_image_bytes(snap.artifact_id),
            "source": f"screen ({snap.scope})",
        }

    def vision_analyze_image(
        self,
        image_bytes: bytes,
        question: str,
        *,
        use_cloud: bool = False,
        cloud_consent: bool = False,
        confirmation_token: Optional[str] = None,
        request_id: Optional[str] = None,
        include_ocr: bool = False,
    ) -> Dict[str, Any]:
        analyzer = getattr(self._orchestrator, "vision_analyzer", None)
        if analyzer is None:
            return {"status": "unavailable", "error": "Vision analyzer unavailable."}
        res = analyzer.analyze_image(
            image_bytes,
            question,
            use_cloud=use_cloud,
            cloud_consent=cloud_consent,
            confirmation_token=confirmation_token,
            request_id=request_id,
            include_ocr=include_ocr,
        )
        return {
            "status": res.status,
            "provider": res.provider,
            "model": res.model,
            "is_local": res.is_local,
            "description": res.description,
            "ocr_text": res.ocr_text,
            "redacted": res.redacted,
            "untrusted_data_notice": res.untrusted_data_notice,
            "error": res.error,
        }

    def vision_run_ocr(self, image_bytes: bytes) -> Dict[str, Any]:
        analyzer = getattr(self._orchestrator, "vision_analyzer", None)
        if analyzer is None:
            return {"status": "unavailable", "error": "OCR service unavailable."}
        res = analyzer.run_ocr(image_bytes)
        return {
            "status": "ok" if (res.available and not res.error) else "unavailable",
            "available": res.available,
            "engine": res.engine,
            "text": res.text,
            "error": res.error,
            "untrusted_data": res.untrusted_data,
        }

    def vision_dispose_frame(self, artifact_id: Optional[str] = None) -> Dict[str, Any]:
        analyzer = getattr(self._orchestrator, "vision_analyzer", None)
        if analyzer is not None and artifact_id:
            analyzer.dispose_frame(artifact_id)
        return {"status": "ok"}

    def vision_clear_frames(self) -> Dict[str, Any]:
        analyzer = getattr(self._orchestrator, "vision_analyzer", None)
        if analyzer is not None:
            analyzer.clear_frames()
        return {"status": "ok"}

    def issue_cloud_vision_confirmation(self, *, request_id: str) -> str:
        with self._op_lock:
            perms = self._orchestrator.execution_engine.permission_engine
            return perms.create_confirmation(
                Action.ANALYZE_IMAGE_CLOUD,
                target="image_upload",
                request_id=request_id,
            )

    # ------------------------------------------------------------------
    # Centralized Tool Registry (Phase 7)
    # ------------------------------------------------------------------
    def list_registered_tools(self) -> List[Dict[str, Any]]:
        registry = getattr(self._orchestrator, "tool_registry", None)
        if registry is None:
            return []
        with self._op_lock:
            return registry.list_tools(include_disabled=True)

    def check_tools_health(self) -> Dict[str, Any]:
        registry = getattr(self._orchestrator, "tool_registry", None)
        if registry is None:
            return {}
        results = registry.check_health()
        return {
            tid: {
                "available": h.available,
                "healthy": h.healthy,
                "reason": h.reason,
                "checked_at": h.checked_at,
            }
            for tid, h in results.items()
        }

    def set_tool_enabled(self, tool_id: str, enabled: bool) -> Dict[str, Any]:
        registry = getattr(self._orchestrator, "tool_registry", None)
        if registry is None:
            return {"status": "unavailable", "error": "Tool registry unavailable."}
        with self._op_lock:
            if enabled:
                registry.enable_tool(tool_id, caller="desktop_ui")
            else:
                registry.disable_tool(tool_id, caller="desktop_ui")
        return {"status": "ok", "tool_id": tool_id, "enabled": enabled}

    def approve_plugin_tool(self, tool_id: str, *, confirmed: bool = True) -> Dict[str, Any]:
        registry = getattr(self._orchestrator, "tool_registry", None)
        if registry is None:
            return {"status": "unavailable", "error": "Tool registry unavailable."}
        with self._op_lock:
            registry.approve_plugin(tool_id, confirmed=confirmed, caller="desktop_ui")
        return {"status": "ok", "tool_id": tool_id, "approved": True}

    def issue_tool_confirmation(
        self,
        tool_id: str,
        *,
        target: Optional[str] = None,
        request_id: str,
    ) -> Optional[str]:
        registry = getattr(self._orchestrator, "tool_registry", None)
        if registry is None:
            return None
        tool = registry.get(tool_id)
        if tool is None:
            return None
        with self._op_lock:
            perms = self._orchestrator.execution_engine.permission_engine
            return perms.create_confirmation(
                tool.action,
                target=target if target is not None else tool.default_target,
                request_id=request_id,
            )

    def execute_registered_tool(
        self,
        tool_id: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        target: Optional[str] = None,
        confirmation_token: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._op_lock:
            exec_fn = getattr(self._orchestrator, "execute_tool", None)
            if callable(exec_fn):
                return exec_fn(
                    tool_id,
                    params,
                    target=target,
                    confirmation_token=confirmation_token,
                    request_id=request_id,
                )
            registry = getattr(self._orchestrator, "tool_registry", None)
            if registry is None:
                return {"status": "failed", "verified": False, "error": "Tool registry unavailable."}
            return registry.execute(
                tool_id,
                params,
                target=target,
                confirmation_token=confirmation_token,
                request_id=request_id,
                caller="desktop_ui",
            ).to_public_dict()

    def get_tool_history(self, *, tool_id: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
        registry = getattr(self._orchestrator, "tool_registry", None)
        if registry is None:
            return []
        with self._op_lock:
            return registry.get_history(tool_id=tool_id, limit=limit)

    def get_settings_snapshot(self) -> Dict[str, Any]:
        """Return sanitized runtime settings and storage sizing."""
        cfg = self._orchestrator.llm_manager.config
        s = self._settings
        router = getattr(self._orchestrator, "provider_router", None)
        providers_summary = ", ".join(router.provider_ids) if router is not None else "ollama"
        policy_label = router.policy.value if router is not None else "local_only"
        return {
            "app_name": s.app_name,
            "ollama_base_url": _sanitize_url(cfg.base_url),
            "ollama_model": cfg.model,
            "ollama_timeout": f"{cfg.timeout:.1f}s",
            "ollama_temperature": str(cfg.temperature),
            "ollama_max_tokens": str(cfg.max_tokens) if cfg.max_tokens is not None else "Unbounded (model default)",
            "routing_policy": policy_label,
            "providers": providers_summary,
            "stt_provider": s.stt_provider,
            "tts_provider": s.tts_provider,
            "db_path": s.db_path,
            "db_size": _file_size_label(s.db_path),
            "log_file": s.log_file,
            "log_size": _file_size_label(s.log_file),
            "theme": f"ULTRON Dark / {get_theme_label()}",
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
