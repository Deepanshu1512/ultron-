"""Decision Engine classifying user objectives, required tools, and permission needs.

Strictly advisory and read-only: never executes actions and never grants permissions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, List, Optional, Tuple

from core.permissions import Action, PermissionEngine

if TYPE_CHECKING:
    from automation.computer import ComputerAutomation
    from tools.registry import ToolRegistry

_MULTI_STEP_SPLIT_RE = re.compile(
    r"\s+(?:and\s+then|then|after\s+that|followed\s+by)\s+|\s*;\s*",
    re.IGNORECASE,
)
_MEMORY_QUERY_RE = re.compile(
    r"\b(?:what\s+do\s+you\s+remember|do\s+you\s+remember|recall\s+my|what\s+is\s+my|what\s+did\s+i\s+(?:say|tell))\b",
    re.IGNORECASE,
)
_CASUAL_RE = re.compile(
    r"^(?:hi|hello|hey|thanks|thank\s+you|good\s+(?:morning|afternoon|evening|night)|how\s+are\s+you|who\s+are\s+you|ok|okay|cool|nice)[\s.!?]*$",
    re.IGNORECASE,
)
_AMBIGUOUS_ACTION_RE = re.compile(
    r"^(?:open|launch|close|delete|remove|create|make|run|do|fix|handle|update|move|copy)\s*(?:it|that|this|something|stuff|things)?[\s.!?]*$",
    re.IGNORECASE,
)


class IntentKind(str, Enum):
    """High-level classification of a user request."""

    CASUAL_CHAT = "casual_chat"
    MEMORY_QUERY = "memory_query"
    SINGLE_ACTION = "single_action"
    MULTI_STEP_GOAL = "multi_step_goal"
    CLARIFICATION_NEEDED = "clarification_needed"


@dataclass(frozen=True)
class DecisionResult:
    """Structured analysis produced by :class:`DecisionEngine`."""

    intent: IntentKind
    objective: str
    required_actions: Tuple[Action, ...] = ()
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    needs_permission: bool = False
    missing_permissions: Tuple[str, ...] = ()
    needs_confirmation: bool = False
    sensitive_actions: Tuple[str, ...] = ()
    confidence: float = 0.7
    reasoning: str = ""
    segments: Tuple[str, ...] = field(default_factory=tuple)
    recommended_tools: Tuple[str, ...] = ()


class DecisionEngine:
    """Analyze user text to determine intent, tools, clarification, and permission needs."""

    def __init__(
        self,
        *,
        computer: Optional[ComputerAutomation] = None,
        permission_engine: Optional[PermissionEngine] = None,
        tool_registry: Optional[ToolRegistry] = None,
    ) -> None:
        self._computer = computer
        self._perms = permission_engine
        self._tool_registry = tool_registry

    def analyze(self, user_input: str) -> DecisionResult:
        if not isinstance(user_input, str) or not user_input.strip():
            return DecisionResult(
                intent=IntentKind.CLARIFICATION_NEEDED,
                objective="",
                needs_clarification=True,
                clarification_question="What would you like ULTRON to help with?",
                confidence=1.0,
                reasoning="Input was empty.",
            )

        cleaned = user_input.strip()

        if _CASUAL_RE.match(cleaned):
            return DecisionResult(
                intent=IntentKind.CASUAL_CHAT,
                objective=cleaned,
                confidence=0.95,
                reasoning="Matches casual greeting or acknowledgment.",
            )

        if _AMBIGUOUS_ACTION_RE.match(cleaned):
            return DecisionResult(
                intent=IntentKind.CLARIFICATION_NEEDED,
                objective=cleaned,
                needs_clarification=True,
                clarification_question="Please specify the exact application, file, or target you want me to act on.",
                confidence=0.9,
                reasoning="Action verb lacks a concrete target.",
            )

        # Check multi-step segments first (e.g., "check system status and then take a screenshot").
        raw_parts = [p.strip() for p in _MULTI_STEP_SPLIT_RE.split(cleaned) if p and p.strip()]
        if len(raw_parts) >= 2 and self._computer is not None:
            parsed_actions: List[Tuple[Action, Optional[str]]] = []
            for part in raw_parts:
                intent = self._computer.parse_action_request(part)
                if intent is not None and isinstance(intent.get("action"), Action):
                    parsed_actions.append((intent["action"], intent.get("target")))
            if len(parsed_actions) >= 2:
                return self._build_action_decision(
                    IntentKind.MULTI_STEP_GOAL,
                    cleaned,
                    parsed_actions,
                    confidence=0.9,
                    reasoning=f"Detected {len(parsed_actions)} sequential desktop/system steps.",
                    segments=tuple(raw_parts),
                )

        # Single deterministic desktop/system action check.
        if self._computer is not None:
            single = self._computer.parse_action_request(cleaned)
            if single is not None and isinstance(single.get("action"), Action):
                return self._build_action_decision(
                    IntentKind.SINGLE_ACTION,
                    cleaned,
                    [(single["action"], single.get("target"))],
                    confidence=0.92,
                    reasoning=f"Matched deterministic action {single['action'].name}.",
                    segments=(cleaned,),
                )

        if _MEMORY_QUERY_RE.search(cleaned):
            return DecisionResult(
                intent=IntentKind.MEMORY_QUERY,
                objective=cleaned,
                confidence=0.82,
                reasoning="Matches memory recall question.",
            )

        # Multi-clause objective that couldn't be parsed deterministically still classifies as MULTI_STEP_GOAL.
        if len(raw_parts) >= 2:
            return DecisionResult(
                intent=IntentKind.MULTI_STEP_GOAL,
                objective=cleaned,
                confidence=0.65,
                reasoning="Contains sequential clauses requiring planning.",
                segments=tuple(raw_parts),
            )

        return DecisionResult(
            intent=IntentKind.CASUAL_CHAT,
            objective=cleaned,
            confidence=0.6,
            reasoning="No explicit tool command or multi-step directive detected.",
        )

    def _build_action_decision(
        self,
        intent: IntentKind,
        objective: str,
        actions_with_targets: List[Tuple[Action, Optional[str]]],
        *,
        confidence: float,
        reasoning: str,
        segments: Tuple[str, ...],
    ) -> DecisionResult:
        actions: List[Action] = []
        missing: List[str] = []
        sensitive: List[str] = []

        recommended_tools: List[str] = []
        enabled_by_action: dict[Action, List[str]] = {}
        if self._tool_registry is not None:
            for item in self._tool_registry.list_tools(include_disabled=False):
                try:
                    act_enum = Action[item["action"]]
                except KeyError:
                    continue
                enabled_by_action.setdefault(act_enum, []).append(item["tool_id"])

        for action, target in actions_with_targets:
            actions.append(action)
            for tid in enabled_by_action.get(action, ()):
                if tid not in recommended_tools:
                    recommended_tools.append(tid)
            if self._perms is not None:
                if not self._perms.is_allowed(action, target=target):
                    label = f"{action.name}({target})" if target else action.name
                    if label not in missing:
                        missing.append(label)
                if self._perms.requires_confirmation(action):
                    if action.name not in sensitive:
                        sensitive.append(action.name)

        return DecisionResult(
            intent=intent,
            objective=objective,
            required_actions=tuple(actions),
            needs_permission=bool(missing),
            missing_permissions=tuple(missing),
            needs_confirmation=bool(sensitive),
            sensitive_actions=tuple(sensitive),
            confidence=confidence,
            reasoning=reasoning,
            segments=segments,
            recommended_tools=tuple(recommended_tools),
        )
