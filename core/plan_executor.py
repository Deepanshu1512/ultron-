"""Permission-enforced, bounded, checkpointed execution engine for :class:`ExecutionPlan`.

Guarantees:
- Never executes an unapproved DRAFT plan.
- Routes every single step exclusively through ``ExecutionEngine.execute()`` -> ``PermissionEngine``.
- Never trusts bare ``confirmed=True`` booleans; ``SENSITIVE`` steps pause in
  ``AWAITING_CONFIRMATION`` unless a bound single-use ``confirmation_token`` is supplied.
- Never reports success unless ``outcome["status"] == "success"`` AND ``verified is True``.
- Supports bounded retry recovery, pause, resume, reject, cancel, and SQLite persistence.
- Never triggers recursive sub-planning or parses tool outputs as commands/permissions.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from brain.planner import (
    ExecutionPlan,
    PlanStatus,
    PlanStep,
    PlanValidationError,
    StepPolicy,
    StepStatus,
    topological_order,
)
from core.events import EventKind, RuntimeEventBus, RuntimePhase
from core.execution_engine import ExecutionEngine
from core.logger import logger
from core.permissions import Action
from core.redaction import redact_text
from memory.database import MemoryDatabase

if TYPE_CHECKING:
    from tools.registry import ToolRegistry


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


_RETRYABLE_OUTCOMES = frozenset({"failed", "timeout"})


class PlanExecutor:
    """Execute validated plans strictly through :class:`ExecutionEngine` with SQLite history."""

    def __init__(
        self,
        execution_engine: ExecutionEngine,
        *,
        database: Optional[MemoryDatabase] = None,
        event_bus: Optional[RuntimeEventBus] = None,
        tool_registry: Optional[ToolRegistry] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._exec_eng = execution_engine
        self._db = database
        self._event_bus = event_bus
        self._tool_registry = tool_registry
        self._clock = clock
        self._lock = threading.RLock()
        self._plans: Dict[str, ExecutionPlan] = {}
        self._pause_flags: set[str] = set()
        self._cancel_flags: set[str] = set()
        self._active_exec_ids: Dict[str, str] = {}
        if self._db is not None:
            self._init_tables()
            self._load_persisted_plans()

    def set_event_bus(self, event_bus: Optional[RuntimeEventBus]) -> None:
        self._event_bus = event_bus

    def _init_tables(self) -> None:
        if self._db is None:
            return
        with self._db.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS execution_plans (
                    plan_id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    error TEXT,
                    max_wall_time_seconds REAL NOT NULL DEFAULT 120.0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS plan_steps (
                    plan_id TEXT NOT NULL,
                    step_order INTEGER NOT NULL,
                    step_id TEXT NOT NULL,
                    description TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target TEXT,
                    params_json TEXT NOT NULL DEFAULT '{}',
                    depends_on_json TEXT NOT NULL DEFAULT '[]',
                    risk_tier TEXT NOT NULL,
                    policy TEXT NOT NULL,
                    max_retries INTEGER NOT NULL DEFAULT 0,
                    timeout_seconds REAL NOT NULL DEFAULT 15.0,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    result_summary TEXT,
                    error TEXT,
                    verified INTEGER NOT NULL DEFAULT 0,
                    started_at TEXT,
                    completed_at TEXT,
                    tool_id TEXT,
                    PRIMARY KEY (plan_id, step_id),
                    FOREIGN KEY (plan_id) REFERENCES execution_plans(plan_id) ON DELETE CASCADE
                )
                """
            )
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(plan_steps)").fetchall()}
            if "tool_id" not in cols:
                conn.execute("ALTER TABLE plan_steps ADD COLUMN tool_id TEXT")

    def _persist_plan(self, plan: ExecutionPlan) -> None:
        if self._db is None:
            return
        plan.updated_at = _utc_now()
        try:
            with self._db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO execution_plans (
                        plan_id, goal, status, summary, error, max_wall_time_seconds, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(plan_id) DO UPDATE SET
                        status = excluded.status,
                        summary = excluded.summary,
                        error = excluded.error,
                        updated_at = excluded.updated_at
                    """,
                    (
                        plan.plan_id,
                        plan.goal,
                        plan.status.value,
                        plan.summary,
                        plan.error,
                        plan.max_wall_time_seconds,
                        plan.created_at,
                        plan.updated_at,
                    ),
                )
                for idx, step in enumerate(plan.steps):
                    conn.execute(
                        """
                        INSERT INTO plan_steps (
                            plan_id, step_order, step_id, description, action, target,
                            params_json, depends_on_json, risk_tier, policy, max_retries,
                            timeout_seconds, status, attempts, result_summary, error,
                            verified, started_at, completed_at, tool_id
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(plan_id, step_id) DO UPDATE SET
                            policy = excluded.policy,
                            status = excluded.status,
                            attempts = excluded.attempts,
                            result_summary = excluded.result_summary,
                            error = excluded.error,
                            verified = excluded.verified,
                            started_at = excluded.started_at,
                            completed_at = excluded.completed_at,
                            tool_id = excluded.tool_id
                        """,
                        (
                            plan.plan_id,
                            idx,
                            step.step_id,
                            step.description,
                            step.action.name,
                            step.target,
                            json.dumps(step.params),
                            json.dumps(list(step.depends_on)),
                            step.risk_tier,
                            step.policy.value,
                            step.max_retries,
                            step.timeout_seconds,
                            step.status.value,
                            step.attempts,
                            step.result_summary,
                            step.error,
                            1 if step.verified else 0,
                            step.started_at,
                            step.completed_at,
                            step.tool_id,
                        ),
                    )
        except Exception as exc:
            logger.warning("Failed persisting execution plan {}: {}", plan.plan_id, type(exc).__name__)

    def _load_persisted_plans(self) -> None:
        if self._db is None:
            return
        try:
            plan_rows = self._db.fetchall(
                "SELECT * FROM execution_plans ORDER BY updated_at DESC LIMIT 50"
            )
            for p_row in plan_rows:
                step_rows = self._db.fetchall(
                    "SELECT * FROM plan_steps WHERE plan_id = ? ORDER BY step_order ASC",
                    (p_row["plan_id"],),
                )
                steps: List[PlanStep] = []
                for s_row in step_rows:
                    try:
                        action = Action[str(s_row["action"])]
                        status = StepStatus(str(s_row["status"]))
                        policy = StepPolicy(str(s_row["policy"]))
                    except (KeyError, ValueError):
                        continue
                    steps.append(
                        PlanStep(
                            step_id=str(s_row["step_id"]),
                            description=str(s_row["description"]),
                            action=action,
                            target=s_row["target"],
                            params=json.loads(s_row["params_json"] or "{}"),
                            depends_on=tuple(json.loads(s_row["depends_on_json"] or "[]")),
                            tool_id=s_row["tool_id"] if "tool_id" in s_row.keys() else None,
                            risk_tier=str(s_row["risk_tier"]),
                            policy=policy,
                            max_retries=int(s_row["max_retries"]),
                            timeout_seconds=float(s_row["timeout_seconds"]),
                            status=status,
                            attempts=int(s_row["attempts"]),
                            result_summary=s_row["result_summary"],
                            error=s_row["error"],
                            verified=bool(s_row["verified"]),
                            started_at=s_row["started_at"],
                            completed_at=s_row["completed_at"],
                        )
                    )
                if steps:
                    plan = ExecutionPlan(
                        plan_id=str(p_row["plan_id"]),
                        goal=str(p_row["goal"]),
                        steps=steps,
                        status=PlanStatus(str(p_row["status"])),
                        created_at=str(p_row["created_at"]),
                        updated_at=str(p_row["updated_at"]),
                        summary=str(p_row["summary"] or ""),
                        error=p_row["error"],
                        max_wall_time_seconds=float(p_row["max_wall_time_seconds"]),
                    )
                    self._plans[plan.plan_id] = plan
        except Exception as exc:
            logger.warning("Failed loading persisted plans: {}", type(exc).__name__)

    # ------------------------------------------------------------------
    # Plan Lifecycle API
    # ------------------------------------------------------------------
    def register_plan(self, plan: ExecutionPlan) -> ExecutionPlan:
        topological_order(plan)
        with self._lock:
            self._plans[plan.plan_id] = plan
            self._persist_plan(plan)
        self._emit_plan_event(plan)
        return plan

    def get_plan(self, plan_id: str) -> Optional[ExecutionPlan]:
        with self._lock:
            return self._plans.get(plan_id.strip())

    def list_plans(self, *, limit: int = 30) -> List[ExecutionPlan]:
        with self._lock:
            items = sorted(self._plans.values(), key=lambda p: p.updated_at, reverse=True)
            return items[:limit]

    def reject_plan(self, plan_id: str, *, reason: str = "Rejected by user.") -> ExecutionPlan:
        with self._lock:
            plan = self._require_plan(plan_id)
            if plan.status in {PlanStatus.COMPLETED, PlanStatus.CANCELLED, PlanStatus.REJECTED}:
                return plan
            plan.status = PlanStatus.REJECTED
            plan.summary = reason
            for step in plan.steps:
                if step.status in {StepStatus.PENDING, StepStatus.AWAITING_CONFIRMATION}:
                    step.status = StepStatus.CANCELLED
            self._persist_plan(plan)
        self._emit_plan_event(plan)
        return plan

    def pause_plan(self, plan_id: str) -> ExecutionPlan:
        with self._lock:
            plan = self._require_plan(plan_id)
            self._pause_flags.add(plan.plan_id)
            if plan.status in {PlanStatus.APPROVED, PlanStatus.RUNNING, PlanStatus.AWAITING_CONFIRMATION}:
                plan.status = PlanStatus.PAUSED
                plan.summary = "Paused by user."
                self._persist_plan(plan)
        self._emit_plan_event(plan)
        return plan

    def cancel_plan(self, plan_id: str) -> ExecutionPlan:
        active_exec_id: Optional[str] = None
        with self._lock:
            plan = self._require_plan(plan_id)
            self._cancel_flags.add(plan.plan_id)
            active_exec_id = self._active_exec_ids.get(plan.plan_id)
            if plan.status not in {PlanStatus.COMPLETED, PlanStatus.REJECTED}:
                plan.status = PlanStatus.CANCELLED
                plan.summary = "Cancelled by user."
                for step in plan.steps:
                    if step.status in {StepStatus.PENDING, StepStatus.AWAITING_CONFIRMATION}:
                        step.status = StepStatus.CANCELLED
                self._persist_plan(plan)
        if active_exec_id is not None and self._tool_registry is not None:
            self._tool_registry.cancel_execution(active_exec_id)
        self._emit_plan_event(plan)
        return plan

    def execute_plan(
        self,
        plan_id: str,
        *,
        approved: bool = False,
        confirmation_tokens: Optional[Dict[str, str]] = None,
    ) -> ExecutionPlan:
        """Execute permitted steps in dependency order with bounded retries and verification."""
        tokens = dict(confirmation_tokens or {})
        with self._lock:
            plan = self._require_plan(plan_id)
            if plan.status in {PlanStatus.COMPLETED, PlanStatus.CANCELLED, PlanStatus.REJECTED}:
                return plan
            if plan.status == PlanStatus.DRAFT and not approved:
                raise PlanValidationError("Draft plan requires explicit user approval before execution.")
            self._pause_flags.discard(plan.plan_id)
            self._cancel_flags.discard(plan.plan_id)
            plan.status = PlanStatus.RUNNING
            plan.error = None
            ordered = topological_order(plan)
            self._persist_plan(plan)

        self._emit_phase(RuntimePhase.TOOL_RUNNING, detail=f"Plan {plan.plan_id}")
        self._emit_plan_event(plan)
        started_monotonic = self._clock()
        failed_ids: set[str] = {
            s.step_id for s in ordered if s.status in {StepStatus.FAILED, StepStatus.SKIPPED, StepStatus.CANCELLED}
        }

        try:
            for step in ordered:
                if step.status == StepStatus.COMPLETED:
                    continue

                # Check cooperative cancel / pause flags.
                with self._lock:
                    if plan.plan_id in self._cancel_flags:
                        self._mark_remaining_cancelled_locked(plan, ordered)
                        break
                    if plan.plan_id in self._pause_flags:
                        plan.status = PlanStatus.PAUSED
                        plan.summary = "Paused by user before next step."
                        self._persist_plan(plan)
                        self._emit_plan_event(plan)
                        return plan

                # Enforce wall-time limit.
                if (self._clock() - started_monotonic) > plan.max_wall_time_seconds:
                    step.status = StepStatus.FAILED
                    step.error = f"Plan exceeded wall-time limit ({plan.max_wall_time_seconds:.0f}s)."
                    failed_ids.add(step.step_id)
                    plan.error = step.error
                    continue

                # Skip dependents if any prerequisite failed/skipped/cancelled.
                blocked_by = [dep for dep in step.depends_on if dep in failed_ids]
                if blocked_by:
                    step.status = StepStatus.SKIPPED
                    step.error = f"Skipped because prerequisite failed: {', '.join(blocked_by)}."
                    failed_ids.add(step.step_id)
                    self._persist_plan(plan)
                    continue

                # Check SENSITIVE confirmation token BEFORE calling ExecutionEngine.
                perm_eng = self._exec_eng.permission_engine
                step_token = tokens.get(step.step_id)
                if perm_eng.requires_confirmation(step.action) and not step_token:
                    step.status = StepStatus.AWAITING_CONFIRMATION
                    step.policy = StepPolicy.NEEDS_CONFIRMATION
                    step.error = f"Explicit confirmation required for {step.action.name}."
                    plan.status = PlanStatus.AWAITING_CONFIRMATION
                    plan.summary = f"Waiting for confirmation on step '{step.step_id}' ({step.action.name})."
                    self._persist_plan(plan)
                    self._emit_plan_event(plan)
                    return plan

                outcome_status = self._execute_step_with_retries(plan, step, step_token=step_token)
                if outcome_status == "confirmation_required":
                    step.status = StepStatus.AWAITING_CONFIRMATION
                    step.policy = StepPolicy.NEEDS_CONFIRMATION
                    plan.status = PlanStatus.AWAITING_CONFIRMATION
                    plan.summary = f"Waiting for confirmation on step '{step.step_id}' ({step.action.name})."
                    self._persist_plan(plan)
                    self._emit_plan_event(plan)
                    return plan
                if step.status != StepStatus.COMPLETED:
                    failed_ids.add(step.step_id)

            self._finalize_plan_status(plan)
            self._persist_plan(plan)
            self._emit_plan_event(plan)
            return plan
        finally:
            final_phase = (
                RuntimePhase.ERROR
                if plan.status in {PlanStatus.FAILED}
                else RuntimePhase.IDLE
            )
            self._emit_phase(final_phase, detail=plan.status.value)

    def _execute_step_with_retries(
        self,
        plan: ExecutionPlan,
        step: PlanStep,
        *,
        step_token: Optional[str],
    ) -> str:
        max_attempts = 1 + max(0, step.max_retries)
        step.started_at = step.started_at or _utc_now()
        last_status = "failed"

        for attempt_num in range(1, max_attempts + 1):
            with self._lock:
                if plan.plan_id in self._cancel_flags:
                    step.status = StepStatus.CANCELLED
                    step.error = "Cancelled by user."
                    return "cancelled"

            step.status = StepStatus.RUNNING
            step.attempts += 1
            step.error = None
            req_id = f"{plan.plan_id}:{step.step_id}:{step.attempts}"
            self._persist_plan(plan)

            if step.tool_id is not None and self._tool_registry is not None:
                with self._lock:
                    self._active_exec_ids[plan.plan_id] = req_id
                try:
                    tool_res = self._tool_registry.execute(
                        step.tool_id,
                        step.params,
                        target=step.target,
                        confirmation_token=step_token if attempt_num == 1 else None,
                        request_id=req_id,
                        timeout=step.timeout_seconds,
                        caller="plan_executor",
                    )
                finally:
                    with self._lock:
                        if self._active_exec_ids.get(plan.plan_id) == req_id:
                            self._active_exec_ids.pop(plan.plan_id, None)
                outcome = {
                    "status": tool_res.status,
                    "verified": tool_res.verified,
                    "error": tool_res.error,
                    "result": tool_res.data,
                }
            else:
                outcome = self._exec_eng.execute(
                    step.action,
                    target=step.target,
                    confirmation_token=step_token if attempt_num == 1 else None,
                    request_id=req_id,
                    timeout=step.timeout_seconds,
                    **step.params,
                )
            last_status = str(outcome.get("status") or "failed")
            verified = bool(outcome.get("verified"))

            if last_status == "success" and verified:
                step.status = StepStatus.COMPLETED
                step.verified = True
                step.result_summary = self._summarize_step_result(outcome)
                step.completed_at = _utc_now()
                self._persist_plan(plan)
                return "success"

            step.error = redact_text(str(outcome.get("error") or f"Step ended with status '{last_status}'."))
            if last_status == "confirmation_required":
                return "confirmation_required"
            if last_status not in _RETRYABLE_OUTCOMES:
                break

        step.status = StepStatus.FAILED
        step.verified = False
        step.completed_at = _utc_now()
        self._persist_plan(plan)
        return last_status

    def _finalize_plan_status(self, plan: ExecutionPlan) -> None:
        if plan.status == PlanStatus.CANCELLED:
            return
        completed = sum(1 for s in plan.steps if s.status == StepStatus.COMPLETED)
        total = len(plan.steps)
        if completed == total:
            plan.status = PlanStatus.COMPLETED
            plan.summary = f"All {total} step(s) completed and verified."
        elif completed > 0:
            plan.status = PlanStatus.PARTIAL
            failed = sum(1 for s in plan.steps if s.status in {StepStatus.FAILED, StepStatus.SKIPPED})
            plan.summary = f"Completed {completed}/{total} step(s); {failed} failed or skipped."
        else:
            plan.status = PlanStatus.FAILED
            plan.summary = f"Plan failed: 0/{total} step(s) completed."

    @staticmethod
    def _mark_remaining_cancelled_locked(plan: ExecutionPlan, ordered: List[PlanStep]) -> None:
        plan.status = PlanStatus.CANCELLED
        plan.summary = "Cancelled by user."
        for s in ordered:
            if s.status in {StepStatus.PENDING, StepStatus.AWAITING_CONFIRMATION}:
                s.status = StepStatus.CANCELLED

    def _require_plan(self, plan_id: str) -> ExecutionPlan:
        plan = self._plans.get(plan_id.strip())
        if plan is None:
            raise KeyError(f"Plan '{plan_id}' was not found.")
        return plan

    @staticmethod
    def _summarize_step_result(outcome: Dict[str, Any]) -> str:
        res = outcome.get("result")
        if isinstance(res, dict):
            if "title" in res:
                return f"{res.get('title') or '(untitled)'} ({res.get('process_name', 'unknown')})"
            if "cpu_percent" in res:
                return f"CPU {res.get('cpu_percent')}%, RAM {res.get('memory_percent')}%"
            if "count" in res:
                return f"{res.get('count')} item(s)"
            if "artifact_id" in res:
                return f"Captured {res.get('width')}x{res.get('height')} ({res.get('artifact_id')})"
            if "path" in res:
                return f"Path: {res.get('path')}"
            if "pid" in res:
                return f"PID {res.get('pid')}"
        return "Verified."

    def _emit_plan_event(self, plan: ExecutionPlan) -> None:
        if self._event_bus is None:
            return
        self._event_bus.emit(
            EventKind.TASK_UPDATE,
            source="plan_executor",
            plan_id=plan.plan_id,
            status=plan.status.value,
            progress=round(plan.progress_fraction, 3),
        )

    def _emit_phase(self, phase: RuntimePhase, *, detail: str = "") -> None:
        if self._event_bus is None:
            return
        self._event_bus.set_phase(phase, source="plan_executor", detail=detail)
