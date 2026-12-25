"""Background task runner so blocking backend calls never freeze the Qt UI thread."""

from __future__ import annotations

from typing import Any, Callable, Optional, Set

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal


class WorkerSignals(QObject):
    """Qt signals delivered back onto the main GUI thread."""

    finished = Signal(object)
    failed = Signal(str)
    completed = Signal()
    progress = Signal(object)


class FunctionWorker(QRunnable):
    """Execute one callable inside ``QThreadPool`` and emit typed signals."""

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self.signals = WorkerSignals()
        self.cancelled = False

    def run(self) -> None:
        try:
            if self.cancelled:
                return
            result = self._fn(*self._args, **self._kwargs)
            if not self.cancelled:
                self.signals.finished.emit(result)
        except Exception as exc:
            if not self.cancelled:
                message = str(exc).strip() or type(exc).__name__
                self.signals.failed.emit(message)
        finally:
            self.signals.completed.emit()


class StreamWorker(QRunnable):
    """Iterate a streaming generator off the GUI thread with cooperative cancellation."""

    def __init__(self, stream_factory: Callable[[Callable[[], bool]], Any]) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self._stream_factory = stream_factory
        self.signals = WorkerSignals()
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True

    def run(self) -> None:
        final_item: Any = None
        try:
            for item in self._stream_factory(lambda: self.cancelled):
                if self.cancelled:
                    return
                if isinstance(item, dict) and item.get("type") in {"done", "error"}:
                    final_item = item
                    break
                self.signals.progress.emit(item)
            if not self.cancelled:
                self.signals.finished.emit(final_item)
        except Exception as exc:
            if not self.cancelled:
                message = str(exc).strip() or type(exc).__name__
                self.signals.failed.emit(message)
        finally:
            self.signals.completed.emit()


class WorkerCoordinator(QObject):
    """Manage background workers cleanly across widget lifecycle and shutdown."""

    def __init__(self, parent: Optional[QObject] = None, *, pool: Optional[QThreadPool] = None) -> None:
        super().__init__(parent)
        self._pool = pool or QThreadPool.globalInstance()
        self._active: Set[QRunnable] = set()
        self._shutting_down = False

    @property
    def active_count(self) -> int:
        return len(self._active)

    def submit(
        self,
        fn: Callable[..., Any],
        *args: Any,
        on_success: Optional[Callable[[Any], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        on_done: Optional[Callable[[], None]] = None,
        **kwargs: Any,
    ) -> Optional[FunctionWorker]:
        if self._shutting_down:
            return None

        worker = FunctionWorker(fn, *args, **kwargs)
        self._active.add(worker)

        if on_success is not None:
            worker.signals.finished.connect(on_success)
        if on_error is not None:
            worker.signals.failed.connect(on_error)

        def _finalize() -> None:
            self._active.discard(worker)
            if on_done is not None and not self._shutting_down:
                on_done()
            worker.signals.deleteLater()

        worker.signals.completed.connect(_finalize)
        self._pool.start(worker)
        return worker

    def submit_stream(
        self,
        stream_factory: Callable[[Callable[[], bool]], Any],
        *,
        on_chunk: Optional[Callable[[Any], None]] = None,
        on_success: Optional[Callable[[Any], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        on_done: Optional[Callable[[], None]] = None,
    ) -> Optional[StreamWorker]:
        if self._shutting_down:
            return None

        worker = StreamWorker(stream_factory)
        self._active.add(worker)

        if on_chunk is not None:
            worker.signals.progress.connect(on_chunk)
        if on_success is not None:
            worker.signals.finished.connect(on_success)
        if on_error is not None:
            worker.signals.failed.connect(on_error)

        def _finalize() -> None:
            self._active.discard(worker)
            if on_done is not None and not self._shutting_down:
                on_done()
            worker.signals.deleteLater()

        worker.signals.completed.connect(_finalize)
        self._pool.start(worker)
        return worker

    def shutdown(self, *, wait_ms: int = 3000) -> None:
        """Mark coordinator closing and wait for active workers to finish cleanly."""
        self._shutting_down = True
        for worker in list(self._active):
            setattr(worker, "cancelled", True)
        self._pool.waitForDone(wait_ms)
        self._active.clear()
