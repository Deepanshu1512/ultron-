"""Bounded, dependency-aware task planner producing schema-validated execution plans.

Security invariants:
- The LLM is strictly an untrusted plan drafter, NEVER an executor or permission authority.
- Only registered ``Action`` enum members are accepted in plans.
- Risk tiers and confirmation requirements are computed exclusively by ``PermissionEngine``.
- Cycles, self-dependencies, unknown dependency IDs, excessive step counts, and recursive
  sub-planning (``depth > 0``) are rejected unconditionally.
"""

from __future__ import annotations

import json
import re
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

from brain.providers.base import ChatMessage, GenerationRequest, TaskKind
from core.permissions import Action, PermissionEngine, PermissionTier

if TYPE_CHECKING:
    from automation.computer import ComputerAutomation
    from brain.router import ProviderRouter
    from tools.registry import ToolRegistry

_MULTI_STEP_SPLIT_RE = re.compile(
    r"\s+(?:and\s+then|then|after\s+that|followed\s+by)\s+|\s*;\s*",
    re.IGNORECASE,
)
_JSON_ARRAY_RE = re.compile(r"\[[\s\S]*\]")

DEFAULT_MAX_STEPS = 8
DEFAULT_MAX_RETRIES = 2
DEFAULT_MAX_WALL_TIME_SECONDS = 120.0
DEFAULT_STEP_TIMEOUT_SECONDS = 15.0


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PlanValidationError(ValueError):
    """Raised when a proposed execution plan violates schema, bounds, or DAG rules."""


class PlanStatus(str, Enum):
    DRAFT = "DRAFT"
    APPROVED = "APPROVED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


class StepStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    CANCELLED = "CANCELLED"


class StepPolicy(str, Enum):
    AUTO_ALLOWED = "AUTO_ALLOWED"
    NEEDS_GRANT = "NEEDS_GRANT"
    NEEDS_CONFIRMATION = "NEEDS_CONFIRMATION"
    UNSUPPORTED = "UNSUPPORTED"


@dataclass
class PlanStep:
    """One bounded, permission-annotated step inside an :class:`ExecutionPlan`."""

    step_id: str
    description: str
    action: Action
    target: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)
    depends_on: Tuple[str, ...] = ()
    tool_id: Optional[str] = None
    risk_tier: str = PermissionTier.CONTROLLED.value
    policy: StepPolicy = StepPolicy.NEEDS_GRANT
    max_retries: int = 1
    timeout_seconds: float = DEFAULT_STEP_TIMEOUT_SECONDS
    status: StepStatus = StepStatus.PENDING
    attempts: int = 0
    result_summary: Optional[str] = None
    error: Optional[str] = None
    verified: bool = False
    started_at: Optional[str] = None
    completed_at: Optional[str] = None

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "description": self.description,
            "action": self.action.name,
            "tool_id": self.tool_id,
            "target": self.target,
            "params": dict(self.params),
            "depends_on": list(self.depends_on),
            "risk_tier": self.risk_tier,
            "policy": self.policy.value,
            "max_retries": self.max_retries,
            "timeout_seconds": self.timeout_seconds,
            "status": self.status.value,
            "attempts": self.attempts,
            "result_summary": self.result_summary,
            "error": self.error,
            "verified": self.verified,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }


@dataclass
class ExecutionPlan:
    """Dependency-aware, bounded plan awaiting approval or in execution."""

    plan_id: str
    goal: str
    steps: List[PlanStep]
    status: PlanStatus = PlanStatus.DRAFT
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)
    summary: str = ""
    error: Optional[str] = None
    max_wall_time_seconds: float = DEFAULT_MAX_WALL_TIME_SECONDS
    depth: int = 0

    @property
    def progress_fraction(self) -> float:
        if not self.steps:
            return 0.0
        done = sum(
            1
            for s in self.steps
            if s.status in {StepStatus.COMPLETED, StepStatus.FAILED, StepStatus.SKIPPED, StepStatus.CANCELLED}
        )
        return done / len(self.steps)

    @property
    def requires_confirmation(self) -> bool:
        return any(s.policy == StepPolicy.NEEDS_CONFIRMATION for s in self.steps)

    @property
    def missing_grants(self) -> List[str]:
        return [
            f"{s.action.name}({s.target})" if s.target else s.action.name
            for s in self.steps
            if s.policy == StepPolicy.NEEDS_GRANT
        ]

    def get_step(self, step_id: str) -> Optional[PlanStep]:
        for step in self.steps:
            if step.step_id == step_id:
                return step
        return None

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "goal": self.goal,
            "status": self.status.value,
            "progress": round(self.progress_fraction, 3),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "summary": self.summary,
            "error": self.error,
            "max_wall_time_seconds": self.max_wall_time_seconds,
            "requires_confirmation": self.requires_confirmation,
            "missing_grants": self.missing_grants,
            "steps": [s.to_public_dict() for s in self.steps],
        }


def topological_order(plan: ExecutionPlan) -> List[PlanStep]:
    """Return steps in valid dependency order; raise :class:`PlanValidationError` on cycles."""
    by_id = {s.step_id: s for s in plan.steps}
    if len(by_id) != len(plan.steps):
        raise PlanValidationError("Duplicate step_id detected in execution plan.")

    in_degree: Dict[str, int] = {s.step_id: 0 for s in plan.steps}
    dependents: Dict[str, List[str]] = {s.step_id: [] for s in plan.steps}

    for step in plan.steps:
        seen_deps = set()
        for dep in step.depends_on:
            if dep == step.step_id:
                raise PlanValidationError(f"Step '{step.step_id}' cannot depend on itself.")
            if dep not in by_id:
                raise PlanValidationError(f"Step '{step.step_id}' references unknown dependency '{dep}'.")
            if dep in seen_deps:
                continue
            seen_deps.add(dep)
            in_degree[step.step_id] += 1
            dependents[dep].append(step.step_id)

    queue = deque(s.step_id for s in plan.steps if in_degree[s.step_id] == 0)
    ordered: List[PlanStep] = []
    while queue:
        sid = queue.popleft()
        ordered.append(by_id[sid])
        for nxt in dependents[sid]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(ordered) != len(plan.steps):
        raise PlanValidationError("Execution plan contains a dependency cycle.")
    return ordered


class TaskPlanner:
    """Create bounded, DAG-validated, permission-annotated execution plans."""

    def __init__(
        self,
        *,
        permission_engine: PermissionEngine,
        computer: Optional[ComputerAutomation] = None,
        provider_router: Optional[ProviderRouter] = None,
        tool_registry: Optional[ToolRegistry] = None,
        allowed_actions: Optional[Sequence[Action]] = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_retries_per_step: int = DEFAULT_MAX_RETRIES,
        max_wall_time_seconds: float = DEFAULT_MAX_WALL_TIME_SECONDS,
    ) -> None:
        self._perms = permission_engine
        self._computer = computer
        self._router = provider_router
        self._tool_registry = tool_registry
        registry_actions: set[Action] = set()
        if tool_registry is not None:
            for item in tool_registry.list_tools(include_disabled=True):
                if item.get("is_plugin") and not item.get("approved"):
                    continue
                try:
                    registry_actions.add(Action[item["action"]])
                except KeyError:
                    continue
        if allowed_actions is not None:
            self._allowed_actions = set(allowed_actions)
        elif computer is not None:
            self._allowed_actions = set(computer.execution_engine.registered_actions) | registry_actions
        else:
            self._allowed_actions = registry_actions
        self._max_steps = max(1, int(max_steps))
        self._max_retries = max(0, int(max_retries_per_step))
        self._max_wall_time = float(max_wall_time_seconds)

    def create_plan(
        self,
        goal: str,
        *,
        use_llm: bool = True,
        max_steps: Optional[int] = None,
        depth: int = 0,
    ) -> ExecutionPlan:
        """Draft a validated plan in ``DRAFT`` state (never executes automatically)."""
        if depth > 0:
            raise PlanValidationError("Recursive sub-planning is prohibited (depth must be 0).")
        if not isinstance(goal, str) or not goal.strip():
            raise PlanValidationError("Goal must be a non-empty string.")
        clean_goal = goal.strip()
        step_cap = self._max_steps if max_steps is None else min(self._max_steps, max(1, int(max_steps)))

        steps = self._decompose_deterministic(clean_goal)
        if not steps and use_llm and self._router is not None:
            steps = self._decompose_with_llm(clean_goal, step_cap=step_cap)

        if not steps:
            raise PlanValidationError(
                "Could not build an executable plan from that goal using registered tools. "
                "Try stating concrete steps (e.g., 'check system status and then list running apps')."
            )

        return self.build_validated_plan(clean_goal, steps, max_steps=step_cap, depth=depth)

    def build_validated_plan(
        self,
        goal: str,
        raw_steps: Sequence[Dict[str, Any] | PlanStep],
        *,
        max_steps: Optional[int] = None,
        depth: int = 0,
    ) -> ExecutionPlan:
        """Validate arbitrary step dicts or :class:`PlanStep` objects into a safe DAG plan."""
        if depth > 0:
            raise PlanValidationError("Recursive sub-planning is prohibited (depth must be 0).")
        step_cap = self._max_steps if max_steps is None else min(self._max_steps, max(1, int(max_steps)))
        if not raw_steps:
            raise PlanValidationError("Execution plan must contain at least one step.")
        if len(raw_steps) > step_cap:
            raise PlanValidationError(f"Execution plan exceeds max_steps limit ({len(raw_steps)} > {step_cap}).")

        validated_steps: List[PlanStep] = []
        for idx, item in enumerate(raw_steps, start=1):
            if isinstance(item, PlanStep):
                step = self._revalidate_step(item)
            elif isinstance(item, dict):
                step = self._parse_step_dict(item, idx)
            else:
                raise PlanValidationError("Each plan step must be a dict or PlanStep.")
            validated_steps.append(step)

        plan = ExecutionPlan(
            plan_id=f"plan_{uuid.uuid4().hex[:10]}",
            goal=goal.strip(),
            steps=validated_steps,
            status=PlanStatus.DRAFT,
            max_wall_time_seconds=self._max_wall_time,
            depth=0,
        )
        topological_order(plan)
        return plan

    def _decompose_deterministic(self, goal: str) -> List[Dict[str, Any]]:
        if self._computer is None:
            return []
        parts = [p.strip() for p in _MULTI_STEP_SPLIT_RE.split(goal) if p and p.strip()]
        if not parts:
            parts = [goal]

        steps: List[Dict[str, Any]] = []
        prev_id: Optional[str] = None
        for idx, part in enumerate(parts, start=1):
            intent = self._computer.parse_action_request(part)
            if intent is None or not isinstance(intent.get("action"), Action):
                return []
            sid = f"s{idx}"
            action = intent["action"]
            steps.append(
                {
                    "step_id": sid,
                    "description": part,
                    "action": action.name,
                    "target": intent.get("target"),
                    "params": dict(intent.get("params") or {}),
                    "depends_on": [prev_id] if prev_id else [],
                    "max_retries": 1 if self._perms.tier_for(action) == PermissionTier.SAFE else 0,
                }
            )
            prev_id = sid
        return steps

    def _decompose_with_llm(self, goal: str, *, step_cap: int) -> List[Dict[str, Any]]:
        if self._router is None or not self._allowed_actions:
            return []
        allowed_names = sorted(a.name for a in self._allowed_actions)
        tool_hint = ""
        if self._tool_registry is not None:
            enabled_tools = [t["tool_id"] for t in self._tool_registry.list_tools(include_disabled=False)]
            if enabled_tools:
                tool_hint = f" Enabled tool_ids (optional): {', '.join(enabled_tools)}."
        system = (
            "You are a bounded task planner for ULTRON. Return ONLY a JSON array of up to "
            f"{step_cap} step objects. Allowed action names: {', '.join(allowed_names)}.{tool_hint} "
            'Each object MUST have keys: "step_id", "description", "action", "target", "params", "depends_on". '
            "Never invent unsupported actions or shell commands."
        )
        req = GenerationRequest(
            messages=(ChatMessage(role="user", content=f"Create a minimal step plan for: {goal}"),),
            system_prompt=system,
            temperature=0.1,
            max_tokens=800,
            task_kind=TaskKind.PLANNING,
        )
        resp = self._router.generate(req)
        match = _JSON_ARRAY_RE.search(resp.content)
        if not match:
            raise PlanValidationError("Planner model did not return a valid JSON step array.")
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise PlanValidationError("Planner model returned malformed JSON.") from exc
        if not isinstance(parsed, list):
            raise PlanValidationError("Planner output must be a JSON array of steps.")
        return parsed

    def _parse_step_dict(self, data: Dict[str, Any], index: int) -> PlanStep:
        step_id = str(data.get("step_id") or f"s{index}").strip()
        if not step_id:
            raise PlanValidationError("step_id must be non-empty.")
        desc = str(data.get("description") or "").strip()
        if not desc:
            raise PlanValidationError(f"Step '{step_id}' is missing a description.")

        raw_tool_id = data.get("tool_id")
        tool_id = str(raw_tool_id).strip() if isinstance(raw_tool_id, str) and raw_tool_id.strip() else None

        raw_action = data.get("action")
        if raw_action is None and tool_id is not None and self._tool_registry is not None:
            reg_tool = self._tool_registry.get(tool_id)
            if reg_tool is None:
                raise PlanValidationError(f"Unsupported tool_id '{tool_id}' in step '{step_id}'.")
            action = reg_tool.action
        elif isinstance(raw_action, Action):
            action = raw_action
        elif isinstance(raw_action, str):
            try:
                action = Action[raw_action.strip().upper()]
            except KeyError as exc:
                raise PlanValidationError(f"Unsupported action '{raw_action}' in step '{step_id}'.") from exc
        else:
            raise PlanValidationError(f"Invalid action type in step '{step_id}'.")

        target = data.get("target")
        if target is not None:
            target = str(target).strip() or None

        params = data.get("params") or {}
        if not isinstance(params, dict):
            raise PlanValidationError(f"params in step '{step_id}' must be a mapping.")

        raw_deps = data.get("depends_on") or ()
        if isinstance(raw_deps, (str, bytes)) or not isinstance(raw_deps, Sequence):
            raise PlanValidationError(f"depends_on in step '{step_id}' must be a sequence of step IDs.")
        deps = tuple(str(d).strip() for d in raw_deps if str(d).strip())

        raw_retries = data.get("max_retries", 0)
        if isinstance(raw_retries, bool) or not isinstance(raw_retries, int) or raw_retries < 0:
            raise PlanValidationError(f"max_retries in step '{step_id}' must be a non-negative integer.")
        max_retries = min(raw_retries, self._max_retries)

        raw_timeout = data.get("timeout_seconds", DEFAULT_STEP_TIMEOUT_SECONDS)
        if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)) or float(raw_timeout) <= 0:
            raise PlanValidationError(f"timeout_seconds in step '{step_id}' must be positive.")
        timeout = min(float(raw_timeout), 60.0)

        return self._annotate_policy(
            PlanStep(
                step_id=step_id,
                description=desc,
                action=action,
                target=target,
                params=dict(params),
                depends_on=deps,
                tool_id=tool_id,
                max_retries=max_retries,
                timeout_seconds=timeout,
            )
        )

    def _revalidate_step(self, step: PlanStep) -> PlanStep:
        return self._annotate_policy(
            PlanStep(
                step_id=step.step_id,
                description=step.description,
                action=step.action,
                target=step.target,
                params=dict(step.params),
                depends_on=tuple(step.depends_on),
                tool_id=step.tool_id,
                max_retries=min(max(0, int(step.max_retries)), self._max_retries),
                timeout_seconds=min(max(0.1, float(step.timeout_seconds)), 60.0),
                status=step.status,
                attempts=step.attempts,
                result_summary=step.result_summary,
                error=step.error,
                verified=step.verified,
                started_at=step.started_at,
                completed_at=step.completed_at,
            )
        )

    def _annotate_policy(self, step: PlanStep) -> PlanStep:
        if step.tool_id is not None and self._tool_registry is not None:
            tool = self._tool_registry.get(step.tool_id)
            if tool is None:
                raise PlanValidationError(f"Tool '{step.tool_id}' is not registered.")
            if tool.is_plugin and not tool.approved:
                raise PlanValidationError(f"Plugin tool '{step.tool_id}' is not approved.")
            if not tool.enabled:
                raise PlanValidationError(f"Tool '{step.tool_id}' is disabled.")
            if step.action != tool.action:
                raise PlanValidationError(
                    f"Step '{step.step_id}' action '{step.action.name}' does not match tool '{tool.tool_id}' permission '{tool.action.name}'."
                )
            try:
                step.params = tool.input_schema.validate(step.params)
            except Exception as exc:
                raise PlanValidationError(f"Invalid params for tool '{tool.tool_id}': {exc}") from exc
            if step.target is None:
                if tool.target_param and step.params.get(tool.target_param) is not None:
                    raw_t = str(step.params[tool.target_param]).strip()
                    if raw_t:
                        step.target = raw_t
                elif tool.default_target:
                    step.target = tool.default_target

        tier = self._perms.tier_for(step.action)
        if tier == PermissionTier.INTERNAL:
            raise PlanValidationError(f"Internal action '{step.action.name}' is not allowed inside plans.")
        if self._allowed_actions and step.action not in self._allowed_actions:
            raise PlanValidationError(f"Action '{step.action.name}' is not registered or allowed in plans.")

        if self._perms.requires_confirmation(step.action):
            policy = StepPolicy.NEEDS_CONFIRMATION
        elif self._perms.is_allowed(step.action, target=step.target):
            policy = StepPolicy.AUTO_ALLOWED
        else:
            policy = StepPolicy.NEEDS_GRANT

        step.risk_tier = tier.value
        step.policy = policy
        return step
