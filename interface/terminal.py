"""Interactive terminal session for ULTRON.

The session owns prompts, commands, and displayed text. Task lifecycle,
permissions, and model calls stay in the orchestrator.
"""

from __future__ import annotations

from typing import Callable, List, Optional

from brain.llm_manager import LLMError, LLMManager
from config.settings import Settings
from core.logger import configure_logger
from core.orchestrator import Orchestrator

Reader = Callable[[str], str]
Writer = Callable[[str], None]

HELP_TEXT = """\
Commands:
  /help    Show available commands
  /reset   Clear the current conversation
  /status  Show connection and model status
  /exit    Shut down ULTRON
"""

_UNUSABLE_RESPONSE = "The language model returned an unusable response. Please try again."
_GENERIC_ERROR = "I couldn't complete that request. Please try again."


class TerminalSession:
    """Read user lines, dispatch commands, and print model replies."""

    def __init__(
        self,
        orchestrator: Orchestrator,
        *,
        settings: Optional[Settings] = None,
        reader: Optional[Reader] = None,
        writer: Optional[Writer] = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.settings = settings
        self._reader = reader or input
        self._writer = writer or print
        self._closed = False

    def run(self) -> None:
        """Run until the user exits, or until input is closed or interrupted."""
        self.write_banner()
        try:
            while True:
                try:
                    raw = self._reader("You> ")
                except KeyboardInterrupt:
                    self.write("")
                    self.write("Shutting down ULTRON.")
                    break
                except EOFError:
                    self.write("Shutting down ULTRON.")
                    break
                if self.handle_line(raw):
                    break
        except KeyboardInterrupt:
            self.write("")
            self.write("Shutting down ULTRON.")
        finally:
            self.close()

    def handle_line(self, raw: str) -> bool:
        """Handle one line. Return True when the session should stop."""
        if not isinstance(raw, str):
            return False
        text = raw.strip()
        if not text:
            self.write("Enter a message, or type /help.")
            return False
        if text.startswith("/"):
            return self.handle_command(text)
        self.handle_message(text)
        return False

    def handle_command(self, text: str) -> bool:
        command = text.lower()
        if command == "/exit":
            self.write("Shutting down ULTRON.")
            return True
        if command == "/help":
            self.write(HELP_TEXT.rstrip())
            return False
        if command == "/reset":
            self.orchestrator.reset_context()
            self.write("Conversation reset.")
            return False
        if command == "/status":
            for line in self.status_lines():
                self.write(line)
            return False
        self.write("Unknown command. Type /help for available commands.")
        return False

    def handle_message(self, text: str) -> None:
        try:
            outcome = self.orchestrator.process_input(text)
        except Exception:
            self.write(f"ULTRON: {_GENERIC_ERROR}")
            return
        if "error" in outcome:
            self.write(f"ULTRON: {outcome['error']}")
            return
        result = outcome.get("result") if isinstance(outcome, dict) else None
        response = result.get("response") if isinstance(result, dict) else None
        if not isinstance(response, str) or not response.strip():
            self.write(f"ULTRON: {_UNUSABLE_RESPONSE}")
            return
        self.write(f"ULTRON: {response}")

    def write_banner(self) -> None:
        name = self.settings.app_name if self.settings is not None else "ULTRON"
        self.write(name)
        self.write("Personal digital intelligence")
        self.write("Type a message, /help for commands, or /exit to quit.")

    def status_lines(self) -> List[str]:
        llm = self.orchestrator.llm_manager
        config = llm.config
        lines = [f"Model: {config.model}", f"Server: {config.base_url}"]
        try:
            llm.check_connection()
        except LLMError:
            lines.append("Connection: unavailable")
            return lines
        except Exception:
            lines.append("Connection: unavailable")
            return lines
        lines.append("Connection: available")
        try:
            installed = llm.model_exists(config.model)
        except LLMError:
            lines.append("Model status: unknown")
            return lines
        except Exception:
            lines.append("Model status: unknown")
            return lines
        lines.append("Model status: installed" if installed else "Model status: not installed")
        return lines

    def write(self, text: str) -> None:
        self._writer(text)

    def close(self) -> None:
        """Close the language-model client once."""
        if self._closed:
            return
        self._closed = True
        llm = getattr(self.orchestrator, "llm_manager", None)
        close = getattr(llm, "close", None)
        if callable(close):
            close()


def build_application(
    settings: Optional[Settings] = None,
    llm_manager: Optional[LLMManager] = None,
    orchestrator: Optional[Orchestrator] = None,
    reader: Optional[Reader] = None,
    writer: Optional[Writer] = None,
) -> TerminalSession:
    """Create one settings object, logger, model client, and orchestrator.

    Injected objects are reused. The orchestrator does not build a second
    language-model client when ``llm_manager`` is provided.
    """
    active_settings = settings or Settings()
    configure_logger(active_settings)
    if orchestrator is None:
        manager = llm_manager or LLMManager(config=Orchestrator._llm_config(active_settings))
        orchestrator = Orchestrator(settings=active_settings, llm_manager=manager)
    return TerminalSession(
        orchestrator,
        settings=active_settings,
        reader=reader,
        writer=writer,
    )
