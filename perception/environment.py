"""Read-only, permission-gated environmental context snapshot (no auto-memory)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from core.execution_engine import ExecutionEngine
from core.permissions import Action


@dataclass(frozen=True)
class EnvironmentSnapshot:
    """Lightweight read-only awareness context (optional for chat/voice)."""

    active_window_title: Optional[str] = None
    active_process: Optional[str] = None
    cpu_percent: Optional[float] = None
    memory_percent: Optional[float] = None

    def as_context_line(self) -> str:
        parts = []
        if self.active_window_title:
            proc = f" ({self.active_process})" if self.active_process else ""
            parts.append(f"Active window: {self.active_window_title}{proc}")
        if self.cpu_percent is not None:
            parts.append(f"CPU: {self.cpu_percent}%")
        if self.memory_percent is not None:
            parts.append(f"RAM: {self.memory_percent}%")
        return " · ".join(parts)


class EnvironmentObserver:
    """Collects minimal read-only context strictly through ``ExecutionEngine``."""

    def __init__(self, execution_engine: ExecutionEngine) -> None:
        self._exec_eng = execution_engine

    def snapshot(self) -> EnvironmentSnapshot:
        win_title: Optional[str] = None
        proc_name: Optional[str] = None
        cpu_pct: Optional[float] = None
        mem_pct: Optional[float] = None

        win_res: Dict[str, Any] = self._exec_eng.execute(Action.READ_ACTIVE_WINDOW, target="active_window")
        if win_res.get("status") == "success" and isinstance(win_res.get("result"), dict):
            win_title = str(win_res["result"].get("title") or "") or None
            proc_name = str(win_res["result"].get("process_name") or "") or None

        sys_res: Dict[str, Any] = self._exec_eng.execute(Action.READ_SYSTEM_INFO, target="host", operation="status")
        if sys_res.get("status") == "success" and isinstance(sys_res.get("result"), dict):
            cpu_val = sys_res["result"].get("cpu_percent")
            mem_val = sys_res["result"].get("memory_percent")
            cpu_pct = float(cpu_val) if isinstance(cpu_val, (int, float)) else None
            mem_pct = float(mem_val) if isinstance(mem_val, (int, float)) else None

        return EnvironmentSnapshot(
            active_window_title=win_title,
            active_process=proc_name,
            cpu_percent=cpu_pct,
            memory_percent=mem_pct,
        )
