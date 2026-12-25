from pathlib import Path
from typing import Optional

from loguru import logger

from config.settings import Settings
from core.redaction import redact_text

_configured = False


def _redact_record(record: dict) -> None:
    """Scrub secrets/credentials from log messages before they reach disk."""
    message = record.get("message")
    if isinstance(message, str):
        record["message"] = redact_text(message)


def configure_logger(settings: Optional[Settings] = None) -> None:
    """Configure the process logger once.

    Diagnostic logs go to ``Settings.log_file``. They are not written to the
    console, so an interactive session can own user-facing output. A second
    call does nothing.
    """
    global _configured
    if _configured:
        return
    active = settings or Settings()
    log_path = Path(active.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.configure(patcher=_redact_record)
    logger.add(str(log_path), rotation="10 MB", level="DEBUG", enqueue=True)
    _configured = True
