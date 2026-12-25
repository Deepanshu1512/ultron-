"""Orchestrator

Coordinates a user turn across the task lifecycle, conversation context, and
the local language model. Generation uses the injected or settings-built
``LLMManager``. Privileged execution is not invoked here; internal actions are
checked through the execution engine's permission model.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Dict, List, Optional

from automation.browser import ControlledBrowser
from automation.computer import ComputerAutomation
from brain.decision_engine import DecisionEngine
from brain.llm_manager import LLMConfig, LLMError, LLMManager
from brain.planner import TaskPlanner
from brain.providers.base import (
    ChatMessage,
    GenerationRequest,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    TaskKind,
)
from brain.router import ProviderRouter
from config.settings import Settings
from core.context_manager import ContextManager
from core.events import EventKind, RuntimeEventBus, RuntimePhase
from core.execution_engine import ExecutionEngine
from core.logger import logger
from core.permission_store import PermissionStore
from core.permissions import Action, PermissionEngine
from core.plan_executor import PlanExecutor
from core.task_manager import TaskManager, TaskStatus
from memory.memory_manager import MemoryManager
from perception.camera import CameraController
from perception.environment import EnvironmentObserver
from perception.screen import ScreenPerceptionService
from perception.ui_inspector import UIInspector
from perception.vision import GeminiCloudVisionProvider, OllamaVisionProvider, VisionAnalyzer
from system.clipboard import ClipboardManager
from system.window_manager import WindowManager
from tools.builtin import register_builtin_tools
from tools.registry import ToolRegistry


_CONNECTION_ERROR = "I can't reach the language model right now. Please try again."
_MODEL_ERROR = "The configured language model is not available."
_REQUEST_ERROR = "The language model request failed. Please try again."
_RESPONSE_ERROR = "The language model returned an unusable response. Please try again."
_GENERIC_ERROR = "I couldn't complete that request. Please try again."
_PERMISSION_ERROR = "I'm not allowed to respond to that request."


class OrchestratorError(RuntimeError):
    """A failure whose message is safe to show to the user."""

    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


class Orchestrator:
    """Coordinate one user turn from input to a model response.

    Parameters
    ----------
    task_manager: TaskManager | None, optional
        Allows injection of a custom manager (e.g., a mock in tests).
    context_manager: ContextManager | None, optional
    execution_engine: ExecutionEngine | None, optional
    llm_manager: LLMManager | None, optional
        Language-model client. When omitted, one is built from ``settings``.
    settings: Settings | None, optional
        Central application settings, including Ollama model configuration.
    memory_manager: MemoryManager | None, optional
        Persistent memory store. When omitted, one is built from ``settings.db_path``.
    computer: ComputerAutomation | None, optional
        Controlled computer automation workspace reusing ``execution_engine``.
    """

    def __init__(
        self,
        task_manager: Optional[TaskManager] = None,
        context_manager: Optional[ContextManager] = None,
        execution_engine: Optional[ExecutionEngine] = None,
        llm_manager: Optional[LLMManager] = None,
        settings: Optional[Settings] = None,
        memory_manager: Optional[MemoryManager] = None,
        computer: Optional[ComputerAutomation] = None,
        event_bus: Optional[RuntimeEventBus] = None,
        provider_router: Optional[ProviderRouter] = None,
    ) -> None:
        self._task_mgr = task_manager or TaskManager()
        self._ctx_mgr = context_manager or ContextManager()
        self._settings = settings or Settings()
        self._event_bus = event_bus or RuntimeEventBus()
        if execution_engine is not None:
            self._exec_eng = execution_engine
            if getattr(self._exec_eng, "event_bus", None) is None:
                set_bus = getattr(self._exec_eng, "set_event_bus", None)
                if callable(set_bus):
                    set_bus(self._event_bus)
        else:
            perm_store = PermissionStore(db_path=self._settings.db_path)
            self._exec_eng = ExecutionEngine(
                permission_engine=PermissionEngine(store=perm_store),
                event_bus=self._event_bus,
            )
        self._llm = llm_manager or LLMManager(config=self._llm_config(self._settings))
        self._provider_router = provider_router
        if self._provider_router is not None and self._provider_router.event_bus is None:
            self._provider_router.set_event_bus(self._event_bus)
        self._memory_mgr = memory_manager or MemoryManager(
            db_path=self._settings.db_path,
            context_manager=self._ctx_mgr,
            event_bus=self._event_bus,
        )
        set_mem_bus = getattr(self._memory_mgr, "set_event_bus", None)
        if callable(set_mem_bus):
            set_mem_bus(self._event_bus)
        self._computer = computer or ComputerAutomation(execution_engine=self._exec_eng)
        self._window_manager = WindowManager(screen_observer=self._computer.screen_observer)
        self._clipboard_manager = ClipboardManager()
        self._browser = ControlledBrowser()
        self._ui_inspector = UIInspector(screen_observer=self._computer.screen_observer)
        self._tool_registry = ToolRegistry(self._exec_eng, event_bus=self._event_bus)
        register_builtin_tools(
            self._tool_registry,
            computer=self._computer,
            window_manager=self._window_manager,
            clipboard_manager=self._clipboard_manager,
            browser=self._browser,
            ui_inspector=self._ui_inspector,
        )
        self._decision_engine = DecisionEngine(
            computer=self._computer,
            permission_engine=self._exec_eng.permission_engine,
            tool_registry=self._tool_registry,
        )
        self._planner = TaskPlanner(
            permission_engine=self._exec_eng.permission_engine,
            computer=self._computer,
            provider_router=self._provider_router,
            tool_registry=self._tool_registry,
        )
        mem_db = getattr(self._memory_mgr, "database", None)
        self._plan_executor = PlanExecutor(
            self._exec_eng,
            database=mem_db,
            event_bus=self._event_bus,
            tool_registry=self._tool_registry,
        )
        self._camera = CameraController(
            self._exec_eng.permission_engine,
            event_bus=self._event_bus,
        )
        self._screen_perception = ScreenPerceptionService(
            self._exec_eng,
            self._computer.screenshot_cache,
        )
        self._vision_analyzer = VisionAnalyzer(
            self._exec_eng.permission_engine,
            local_provider=OllamaVisionProvider(
                base_url=self._settings.ollama_base_url,
                model=self._settings.vision_local_model,
                timeout=self._settings.ollama_timeout,
            ),
            cloud_provider=GeminiCloudVisionProvider(
                base_url=self._settings.gemini_base_url,
                model=self._settings.gemini_model,
                enabled=self._settings.vision_cloud_enabled,
                timeout=self._settings.cloud_timeout,
            ),
            screenshot_cache=self._computer.screenshot_cache,
            event_bus=self._event_bus,
        )
        self._env_observer = EnvironmentObserver(self._exec_eng)
        # Store task results independently of context so they survive context resets.
        self._task_results: Dict[str, Any] = {}

    @staticmethod
    def _llm_config(settings: Settings) -> LLMConfig:
        return LLMConfig(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout=settings.ollama_timeout,
            temperature=settings.ollama_temperature,
            max_tokens=settings.ollama_max_tokens,
            system_prompt=settings.ollama_system_prompt,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def process_input(self, user_input: str) -> Dict[str, Any]:
        """Process a raw user input string.

        The task moves PENDING → RUNNING → COMPLETED, or FAILED when the model
        cannot produce a usable reply. The return value contains ``task_id``,
        ``status``, and ``result`` on success. Failures contain ``error`` and
        do not include tracebacks or transport details.
        """
        if not isinstance(user_input, str):
            raise TypeError("user_input must be a string")

        task = None
        try:
            task = self._task_mgr.create_task(user_input)
            logger.info("Created task task_id={}", task.id)

            self._ctx_mgr.set_context(user_input=user_input, task_id=task.id)
            self._ctx_mgr.add_message({"role": "user", "content": user_input})

            task = self._task_mgr.update_status(task.id, TaskStatus.RUNNING)
            logger.info("Task running task_id={}", task.id)
            self._event_bus.emit(
                EventKind.TASK_UPDATE,
                source="orchestrator",
                task_id=task.id,
                status=task.status.value,
            )

            self._require_response_permission()
            action_intent = self._computer.parse_action_request(user_input)
            if action_intent is not None:
                return self._process_computer_intent(task, action_intent)

            self._event_bus.set_phase(RuntimePhase.THINKING_NORMAL, source="orchestrator")
            relevant_memories = self._retrieve_relevant_memories(user_input)
            provider_meta: Optional[Dict[str, Any]] = None
            if self._provider_router is not None:
                gen_req = self._build_generation_request(relevant_memories)
                gen_resp = self._provider_router.generate(gen_req)
                response = self._validated_text(gen_resp.content)
                provider_meta = {
                    "provider": gen_resp.provider,
                    "model": gen_resp.model,
                    "is_local": gen_resp.is_local,
                    "fallback_from": gen_resp.fallback_from,
                    "redacted": gen_resp.redacted,
                    "latency_ms": gen_resp.latency_ms,
                    "attempts": list(gen_resp.attempts),
                }
            else:
                prompt = self._build_prompt(relevant_memories)
                generated = self._llm.generate(prompt)
                response = self._validated_response(generated)
            self._ctx_mgr.add_message({"role": "assistant", "content": response})

            payload: Dict[str, Any] = {"response": response}
            if provider_meta is not None:
                payload["provider_meta"] = provider_meta
            # Permission-first memory: NEVER auto-save; only propose for explicit approval.
            proposal = self._propose_memory_if_worthy(user_input)
            if proposal is not None:
                payload["memory_proposal"] = proposal
            self._store_result(task.id, payload)

            task = self._task_mgr.update_status(task.id, TaskStatus.COMPLETED)
            self._event_bus.emit(
                EventKind.TASK_UPDATE,
                source="orchestrator",
                task_id=task.id,
                status=task.status.value,
            )
            self._event_bus.set_phase(RuntimePhase.IDLE, source="orchestrator")
            logger.info("Task completed task_id={}", task.id)
            return {
                "task_id": task.id,
                "status": task.status.value,
                "result": payload,
            }
        except Exception as exc:
            logger.exception("Task failed task_id={}", getattr(task, "id", None))
            if task is not None:
                try:
                    task = self._task_mgr.update_status(task.id, TaskStatus.FAILED)
                except Exception:
                    task = self._task_mgr.get_task(task.id)
                self._event_bus.emit(
                    EventKind.TASK_UPDATE,
                    source="orchestrator",
                    task_id=task.id,
                    status=task.status.value,
                )
            self._event_bus.set_phase(RuntimePhase.ERROR, source="orchestrator")
            body: Dict[str, Any] = {"error": self._public_error_message(exc)}
            if task is not None:
                body["task_id"] = task.id
                body["status"] = task.status.value
            return body

    def process_input_stream(
        self,
        user_input: str,
        *,
        task_kind: TaskKind = TaskKind.GENERAL,
    ) -> Iterator[Dict[str, Any]]:
        """Process one user turn with streaming chunks when a ``ProviderRouter`` is attached.

        Yields structured dicts:
        - ``{"type": "chunk", "delta": str, "provider": str, "model": str, ...}``
        - ``{"type": "done", "task_id": str, "status": "COMPLETED", "result": dict}``
        - ``{"type": "error", "task_id": str | None, "status": "FAILED", "error": str}``
        """
        if not isinstance(user_input, str):
            raise TypeError("user_input must be a string")

        if self._provider_router is None:
            outcome = self.process_input(user_input)
            if "error" in outcome:
                yield {"type": "error", **outcome}
            else:
                text = outcome["result"].get("response", "")
                if text:
                    yield {"type": "chunk", "delta": text, "provider": "ollama", "model": self._llm.config.model, "is_local": True, "redacted": False, "fallback_from": None}
                yield {"type": "done", **outcome}
            return

        task = None
        try:
            task = self._task_mgr.create_task(user_input)
            self._ctx_mgr.set_context(user_input=user_input, task_id=task.id)
            self._ctx_mgr.add_message({"role": "user", "content": user_input})
            task = self._task_mgr.update_status(task.id, TaskStatus.RUNNING)
            self._event_bus.emit(EventKind.TASK_UPDATE, source="orchestrator", task_id=task.id, status=task.status.value)

            self._require_response_permission()
            action_intent = self._computer.parse_action_request(user_input)
            if action_intent is not None:
                outcome = self._process_computer_intent(task, action_intent)
                if "error" in outcome:
                    yield {"type": "error", **outcome}
                else:
                    yield {"type": "chunk", "delta": outcome["result"].get("response", ""), "provider": "local-action", "model": "deterministic", "is_local": True, "redacted": False, "fallback_from": None}
                    yield {"type": "done", **outcome}
                return

            self._event_bus.set_phase(RuntimePhase.THINKING_NORMAL, source="orchestrator")
            relevant_memories = self._retrieve_relevant_memories(user_input)
            gen_req = self._build_generation_request(relevant_memories, task_kind=task_kind)
            parts: List[str] = []
            provider_meta: Dict[str, Any] = {}
            for chunk in self._provider_router.stream(gen_req):
                if chunk.delta:
                    parts.append(chunk.delta)
                provider_meta = {
                    "provider": chunk.provider,
                    "model": chunk.model,
                    "is_local": chunk.is_local,
                    "fallback_from": chunk.fallback_from,
                    "redacted": chunk.redacted,
                    "ttft_ms": chunk.ttft_ms,
                    "attempts": list(chunk.attempts),
                }
                yield {
                    "type": "chunk",
                    "delta": chunk.delta,
                    "done": chunk.done,
                    **provider_meta,
                }

            response = self._validated_text("".join(parts))
            self._ctx_mgr.add_message({"role": "assistant", "content": response})
            payload: Dict[str, Any] = {"response": response, "provider_meta": provider_meta}
            proposal = self._propose_memory_if_worthy(user_input)
            if proposal is not None:
                payload["memory_proposal"] = proposal
            self._store_result(task.id, payload)
            task = self._task_mgr.update_status(task.id, TaskStatus.COMPLETED)
            self._event_bus.emit(EventKind.TASK_UPDATE, source="orchestrator", task_id=task.id, status=task.status.value)
            self._event_bus.set_phase(RuntimePhase.IDLE, source="orchestrator")
            yield {
                "type": "done",
                "task_id": task.id,
                "status": task.status.value,
                "result": payload,
            }
        except Exception as exc:
            logger.exception("Streaming task failed task_id={}", getattr(task, "id", None))
            if task is not None:
                try:
                    task = self._task_mgr.update_status(task.id, TaskStatus.FAILED)
                except Exception:
                    task = self._task_mgr.get_task(task.id)
                self._event_bus.emit(EventKind.TASK_UPDATE, source="orchestrator", task_id=task.id, status=task.status.value)
            self._event_bus.set_phase(RuntimePhase.ERROR, source="orchestrator")
            err_payload: Dict[str, Any] = {"type": "error", "error": self._public_error_message(exc)}
            if task is not None:
                err_payload["task_id"] = task.id
                err_payload["status"] = task.status.value
            yield err_payload

    def get_task_status(self, task_id: str) -> str:
        """Return the current status string of the given task.

        Raises ``KeyError`` if the task does not exist.
        """
        task = self._task_mgr.get_task(task_id)
        return task.status.value

    def get_task_result(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve the stored result for ``task_id``.

        Results recorded by this orchestrator survive :meth:`reset_context`.
        Returns ``None`` if no result is available.
        """
        if task_id in self._task_results:
            return self._task_results[task_id]
        meta = self._ctx_mgr.get_context()["metadata"]
        results = meta.get("results", {})
        return results.get(task_id)

    def reset_context(self) -> None:
        """Clear the working conversation. Does not affect existing tasks.
        """
        self._ctx_mgr.clear_context()

    def execute_action(
        self,
        action: Action,
        *,
        target: Optional[str] = None,
        confirmation_token: Optional[str] = None,
        request_id: Optional[str] = None,
        confirmed: bool = False,
        timeout: Optional[float] = None,
        **params: Any,
    ) -> Dict[str, Any]:
        """Execute a controlled desktop/workspace action and track task status."""
        task = self._task_mgr.create_task({"action": getattr(action, "name", str(action)), "target": target})
        self._task_mgr.update_status(task.id, TaskStatus.RUNNING)
        outcome = self._computer.run_action(
            action,
            target=target,
            confirmation_token=confirmation_token,
            request_id=request_id,
            confirmed=confirmed,
            timeout=timeout,
            **params,
        )
        outcome["task_id"] = task.id
        if outcome.get("status") == "success":
            self._store_result(task.id, outcome)
            self._task_mgr.update_status(task.id, TaskStatus.COMPLETED)
        else:
            self._task_mgr.update_status(task.id, TaskStatus.FAILED)
        return outcome

    def execute_tool(
        self,
        tool_id: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        target: Optional[str] = None,
        confirmation_token: Optional[str] = None,
        request_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Execute a registered tool strictly through :class:`ToolRegistry` and track task status."""
        task = self._task_mgr.create_task({"tool_id": tool_id, "target": target})
        self._task_mgr.update_status(task.id, TaskStatus.RUNNING)
        res = self._tool_registry.execute(
            tool_id,
            params,
            target=target,
            confirmation_token=confirmation_token,
            request_id=request_id,
            idempotency_key=idempotency_key,
            timeout=timeout,
            caller="orchestrator",
        )
        payload = res.to_public_dict()
        payload["task_id"] = task.id
        if res.status == "success" and res.verified:
            self._store_result(task.id, payload)
            self._task_mgr.update_status(task.id, TaskStatus.COMPLETED)
        else:
            self._task_mgr.update_status(task.id, TaskStatus.FAILED)
        return payload

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _require_response_permission(self) -> None:
        """Consult the permission engine for this internal turn.

        ``ExecutionEngine.execute`` rejects internal actions, so generation is
        not routed through it. The check still uses that engine's permissions
        and does not grant privileged actions.
        """
        permissions = self._exec_eng.permission_engine
        allowed = permissions.is_allowed(Action.PROCESS_INPUT) and permissions.is_allowed(
            Action.GENERATE_RESPONSE
        )
        if not allowed:
            raise OrchestratorError(_PERMISSION_ERROR)

    def _conversation_prompt(self) -> str:
        lines = []
        for message in self._ctx_mgr.get_recent_messages():
            if isinstance(message, dict):
                role = str(message.get("role", "user")).strip() or "user"
                lines.append(f"{role.capitalize()}: {message.get('content', '')}")
            else:
                lines.append(str(message))
        return "\n".join(lines)

    def _propose_memory_if_worthy(self, user_input: str) -> Optional[Dict[str, Any]]:
        """Evaluate user text for permanent memory WITHOUT saving automatically."""
        perms = self._exec_eng.permission_engine
        if not (perms.is_allowed(Action.READ_MEMORY) and perms.is_allowed(Action.WRITE_MEMORY)):
            return None
        try:
            approval_mgr = getattr(self._memory_mgr, "approval_manager", None)
            if approval_mgr is None:
                return None
            proposal = approval_mgr.propose_from_turn(user_input)
            return proposal.to_public_dict() if proposal is not None else None
        except Exception:
            logger.warning("Memory proposal evaluation failed; skipping suggestion.")
            return None

    def _retrieve_relevant_memories(self, user_input: str) -> List[Any]:
        """Retrieve bounded relevant memories without letting failures interrupt chat."""
        if not self._exec_eng.permission_engine.is_allowed(Action.READ_MEMORY):
            return []
        try:
            retriever = getattr(self._memory_mgr, "retrieve_relevant_memories", None)
            if callable(retriever):
                records = retriever(user_input, limit=5)
            else:
                records = self._memory_mgr.search_memories(user_input, limit=5)
            return list(records) if records else []
        except Exception:
            logger.warning("Persistent memory retrieval failed; continuing without memory context.")
            return []

    def _build_prompt(self, memories: List[Any]) -> str:
        conversation = self._conversation_prompt()
        if not memories:
            return conversation
        memory_lines = ["Relevant persistent memories:"]
        for item in memories:
            content = getattr(item, "content", None)
            if not isinstance(content, str) or not content.strip():
                continue
            category = getattr(item, "category", "general")
            memory_lines.append(f"- [{category}] {content.strip()}")
        if len(memory_lines) == 1:
            return conversation
        return "\n".join(memory_lines) + "\n\n" + conversation

    def _build_generation_request(
        self,
        memories: List[Any],
        *,
        task_kind: TaskKind = TaskKind.GENERAL,
    ) -> GenerationRequest:
        """Build a canonical provider-agnostic chat request preserving full history."""
        chat_messages: List[ChatMessage] = []
        for message in self._ctx_mgr.get_recent_messages():
            if isinstance(message, dict):
                role = str(message.get("role", "user")).strip().lower() or "user"
                if role not in {"user", "assistant", "system"}:
                    role = "user"
                chat_messages.append(ChatMessage(role=role, content=str(message.get("content", ""))))
            else:
                chat_messages.append(ChatMessage(role="user", content=str(message)))

        system_parts: List[str] = []
        base_system = getattr(getattr(self._llm, "config", None), "system_prompt", None) or self._settings.ollama_system_prompt
        if base_system:
            system_parts.append(str(base_system).strip())
        memory_lines: List[str] = []
        for item in memories:
            content = getattr(item, "content", None)
            if not isinstance(content, str) or not content.strip():
                continue
            category = getattr(item, "category", "general")
            memory_lines.append(f"- [{category}] {content.strip()}")
        if memory_lines:
            system_parts.append("Relevant persistent memories:\n" + "\n".join(memory_lines))

        cfg = getattr(self._llm, "config", None)
        return GenerationRequest(
            messages=tuple(chat_messages),
            system_prompt="\n\n".join(system_parts) if system_parts else None,
            temperature=getattr(cfg, "temperature", self._settings.ollama_temperature),
            max_tokens=getattr(cfg, "max_tokens", self._settings.ollama_max_tokens),
            task_kind=task_kind,
        )

    @staticmethod
    def _validated_text(response: Any) -> str:
        if not isinstance(response, str) or not response.strip():
            raise OrchestratorError(_RESPONSE_ERROR)
        return response

    def _validated_response(self, generated: Any) -> str:
        return self._validated_text(getattr(generated, "response", None))

    def _store_result(self, task_id: str, payload: Dict[str, Any]) -> None:
        meta = self._ctx_mgr.get_context()["metadata"]
        results = meta.get("results", {})
        results[task_id] = payload
        self._ctx_mgr.update_metadata(results=results)
        self._task_results[task_id] = payload

    def _process_computer_intent(self, task: Any, intent: Dict[str, Any]) -> Dict[str, Any]:
        outcome = self._computer.run_action(
            intent["action"],
            target=intent.get("target"),
            **intent.get("params", {}),
        )
        outcome["task_id"] = task.id
        status = outcome.get("status")
        if status == "success":
            summary = self._format_action_summary(outcome)
            self._ctx_mgr.add_message({"role": "assistant", "content": summary})
            payload = {"response": summary, "action_result": outcome}
            self._store_result(task.id, payload)
            task = self._task_mgr.update_status(task.id, TaskStatus.COMPLETED)
            logger.info("Task completed task_id={} action={}", task.id, outcome.get("action_name"))
            return {
                "task_id": task.id,
                "status": task.status.value,
                "result": payload,
            }

        task = self._task_mgr.update_status(task.id, TaskStatus.FAILED)
        logger.warning("Task failed task_id={} action={} status={}", task.id, outcome.get("action_name"), status)
        return {
            "task_id": task.id,
            "status": task.status.value,
            "error": outcome.get("error") or "The requested desktop action could not be completed.",
            "action_result": outcome,
        }

    @staticmethod
    def _format_action_summary(outcome: Dict[str, Any]) -> str:
        action_name = outcome.get("action_name") or outcome.get("action")
        result = outcome.get("result") or {}
        if action_name == Action.READ_ACTIVE_WINDOW.name:
            return (
                f"Active window: {result.get('title') or '(untitled)'} "
                f"({result.get('process_name', 'unknown')}, PID {result.get('pid', 'n/a')}, "
                f"{result.get('width', 0)}x{result.get('height', 0)})"
            )
        if action_name == Action.CAPTURE_SCREEN.name:
            return (
                f"Captured {result.get('scope', 'screen')} "
                f"({result.get('width')}x{result.get('height')}, {result.get('byte_length', 0)} bytes PNG)."
            )
        if action_name == Action.READ_SYSTEM_INFO.name:
            op = result.get("operation", "status")
            if op in {"list_apps", "list_installed_apps", "list_all_apps"}:
                lines: List[str] = []
                if "applications" in result:
                    apps = result.get("applications") or []
                    if apps:
                        lines.append(
                            "Running applications: "
                            + ", ".join(f"{app.get('name')} (PID {app.get('pid')})" for app in apps)
                        )
                    else:
                        lines.append("Running applications: none detected.")
                if "installed_applications" in result:
                    installed = result.get("installed_applications") or []
                    if installed:
                        lines.append(
                            "Installed registered applications: "
                            + ", ".join(f"{app.get('name')} ({app.get('executable')})" for app in installed)
                        )
                    else:
                        lines.append("Installed registered applications: none found.")
                return "\n".join(lines)

            summary = (
                f"System status: {result.get('os_name')} (Python {result.get('python_version')}), "
                f"CPU {result.get('cpu_percent')}%, "
                f"Memory {result.get('memory_used_mb')}/{result.get('memory_total_mb')} MB ({result.get('memory_percent')}%), "
                f"Disk free {result.get('disk_free_gb')}/{result.get('disk_total_gb')} GB."
            )
            if op == "computer_status":
                perms = result.get("permissions") or {}
                workspaces = ", ".join(result.get("approved_workspaces") or [])
                summary += (
                    f" Approved workspaces: {workspaces or 'none'}."
                    f" SAFE: {', '.join(perms.get('SAFE', [])) or 'none'}."
                    f" CONTROLLED: {', '.join(perms.get('CONTROLLED', [])) or 'none'}."
                )
            return summary
        if action_name == Action.LAUNCH_APPLICATION.name:
            return f"Launched {result.get('target', outcome.get('target'))} (PID {result.get('pid')})."
        if action_name == Action.CLOSE_APPLICATION.name:
            return f"Closed {result.get('target', outcome.get('target'))} (verified={result.get('verified')})."
        if action_name == Action.WRITE_WORKSPACE_FILES.name:
            return f"Workspace updated: {result.get('path')}."
        if action_name == Action.KEYBOARD_CONTROL.name:
            return f"Keyboard action completed: {result.get('detail')}."
        return f"Completed {action_name}."

    def _public_error_message(self, exc: Exception) -> str:
        if isinstance(exc, OrchestratorError):
            return exc.user_message
        if isinstance(exc, ProviderError):
            return self._friendly_provider_error(exc)
        if isinstance(exc, LLMError):
            return self._friendly_llm_error(exc)
        return _GENERIC_ERROR

    @staticmethod
    def _friendly_provider_error(exc: ProviderError) -> str:
        if isinstance(exc, ProviderResponseError):
            return _RESPONSE_ERROR
        if isinstance(exc, ProviderAuthError):
            return _REQUEST_ERROR
        if isinstance(exc, (ProviderTimeoutError, ProviderRateLimitError, ProviderUnavailableError)):
            return _CONNECTION_ERROR
        return _REQUEST_ERROR

    @staticmethod
    def _friendly_llm_error(exc: LLMError) -> str:
        text = str(exc).lower()
        if "unable to reach" in text or "timed out" in text:
            return _CONNECTION_ERROR
        if "not installed" in text:
            return _MODEL_ERROR
        if "request failed" in text:
            return _REQUEST_ERROR
        return _RESPONSE_ERROR

    @property
    def task_manager(self) -> TaskManager:
        return self._task_mgr

    @property
    def context_manager(self) -> ContextManager:
        return self._ctx_mgr

    @property
    def execution_engine(self) -> ExecutionEngine:
        return self._exec_eng

    @property
    def llm_manager(self) -> LLMManager:
        return self._llm

    @property
    def memory_manager(self) -> MemoryManager:
        return self._memory_mgr

    @property
    def computer(self) -> ComputerAutomation:
        return self._computer

    @property
    def event_bus(self) -> RuntimeEventBus:
        return self._event_bus

    @property
    def provider_router(self) -> Optional[ProviderRouter]:
        return self._provider_router

    @property
    def decision_engine(self) -> DecisionEngine:
        return self._decision_engine

    @property
    def planner(self) -> TaskPlanner:
        return self._planner

    @property
    def plan_executor(self) -> PlanExecutor:
        return self._plan_executor

    @property
    def camera_controller(self) -> CameraController:
        return self._camera

    @property
    def screen_perception(self) -> ScreenPerceptionService:
        return self._screen_perception

    @property
    def vision_analyzer(self) -> VisionAnalyzer:
        return self._vision_analyzer

    @property
    def environment_observer(self) -> EnvironmentObserver:
        return self._env_observer

    @property
    def tool_registry(self) -> ToolRegistry:
        return self._tool_registry

    @property
    def window_manager(self) -> WindowManager:
        return self._window_manager

    @property
    def clipboard_manager(self) -> ClipboardManager:
        return self._clipboard_manager

    @property
    def browser(self) -> ControlledBrowser:
        return self._browser

    @property
    def ui_inspector(self) -> UIInspector:
        return self._ui_inspector
