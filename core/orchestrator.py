"""Orchestrator

Coordinates a user turn across the task lifecycle, conversation context, and
the local language model. Generation uses the injected or settings-built
``LLMManager``. Privileged execution is not invoked here; internal actions are
checked through the execution engine's permission model.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from brain.llm_manager import LLMConfig, LLMError, LLMManager
from config.settings import Settings
from core.context_manager import ContextManager
from core.execution_engine import ExecutionEngine
from core.logger import logger
from core.permissions import Action
from core.task_manager import TaskManager, TaskStatus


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
    """

    def __init__(
        self,
        task_manager: Optional[TaskManager] = None,
        context_manager: Optional[ContextManager] = None,
        execution_engine: Optional[ExecutionEngine] = None,
        llm_manager: Optional[LLMManager] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self._task_mgr = task_manager or TaskManager()
        self._ctx_mgr = context_manager or ContextManager()
        self._exec_eng = execution_engine or ExecutionEngine()
        self._settings = settings or Settings()
        self._llm = llm_manager or LLMManager(config=self._llm_config(self._settings))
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
            generated = self._llm.generate(self._conversation_prompt())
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
