"""Orchestrator

Coordinates a user turn across the task lifecycle, conversation context, and
the local language model. Generation uses the injected or settings-built
``LLMManager``. Privileged execution is not invoked here; internal actions are
checked through the execution engine's permission model.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from automation.computer import ComputerAutomation
from brain.llm_manager import LLMConfig, LLMError, LLMManager
from config.settings import Settings
from core.context_manager import ContextManager
from core.execution_engine import ExecutionEngine
from core.logger import logger
from core.permission_store import PermissionStore
from core.permissions import Action, PermissionEngine
from core.task_manager import TaskManager, TaskStatus
from memory.memory_manager import MemoryManager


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
    ) -> None:
        self._task_mgr = task_manager or TaskManager()
        self._ctx_mgr = context_manager or ContextManager()
        self._settings = settings or Settings()
        if execution_engine is not None:
            self._exec_eng = execution_engine
        else:
            perm_store = PermissionStore(db_path=self._settings.db_path)
            self._exec_eng = ExecutionEngine(permission_engine=PermissionEngine(store=perm_store))
        self._llm = llm_manager or LLMManager(config=self._llm_config(self._settings))
        self._memory_mgr = memory_manager or MemoryManager(
            db_path=self._settings.db_path,
            context_manager=self._ctx_mgr,
        )
        self._computer = computer or ComputerAutomation(execution_engine=self._exec_eng)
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

            self._require_response_permission()
            action_intent = self._computer.parse_action_request(user_input)
            if action_intent is not None:
                return self._process_computer_intent(task, action_intent)

            relevant_memories = self._retrieve_relevant_memories(user_input)
            prompt = self._build_prompt(relevant_memories)
            generated = self._llm.generate(prompt)
            response = self._validated_response(generated)
            self._ctx_mgr.add_message({"role": "assistant", "content": response})

            payload = {"response": response}
            self._store_result(task.id, payload)

            task = self._task_mgr.update_status(task.id, TaskStatus.COMPLETED)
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
            body: Dict[str, Any] = {"error": self._public_error_message(exc)}
            if task is not None:
                body["task_id"] = task.id
                body["status"] = task.status.value
            return body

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

    def _validated_response(self, generated: Any) -> str:
        response = getattr(generated, "response", None)
        if not isinstance(response, str) or not response.strip():
            raise OrchestratorError(_RESPONSE_ERROR)
        return response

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
        if isinstance(exc, LLMError):
            return self._friendly_llm_error(exc)
        return _GENERIC_ERROR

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
