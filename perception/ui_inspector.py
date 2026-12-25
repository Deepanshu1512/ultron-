"""Screen observation and UI element inspection returning strictly untrusted metadata."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, List, Optional, Protocol

from core.redaction import contains_sensitive_data, redact_text
from perception.ocr import OCRService
from system.screen_observer import ActiveWindowInfo, ScreenObserver


@dataclass(frozen=True)
class UIElementInfo:
    """Identified control/element inside an inspected window."""

    control_type: str
    text: str
    hwnd: int
    left: int
    top: int
    width: int
    height: int
    enabled: bool = True
    untrusted_data: bool = True


@dataclass(frozen=True)
class UIInspectionResult:
    """Structured screen/window UI inspection summary with untrusted-data framing."""

    window_title: str
    process_name: str
    pid: int
    element_count: int
    elements: List[UIElementInfo] = field(default_factory=list)
    ocr_text: str = ""
    redacted: bool = False
    untrusted_data: bool = True
    verified: bool = True
    timestamp: str = ""


class UIElementBackend(Protocol):
    """Protocol for enumerating child UI controls inside a window."""

    def list_elements(self, hwnd: int, *, limit: int = 40) -> List[UIElementInfo]:
        ...


class Win32UIElementBackend:
    """Windows ``EnumChildWindows`` inspector extracting control classes, labels, and bounds."""

    def list_elements(self, hwnd: int, *, limit: int = 40) -> List[UIElementInfo]:
        if not hasattr(ctypes, "windll"):
            return []
        user32 = ctypes.windll.user32
        if hwnd <= 0:
            return []
        elements: List[UIElementInfo] = []

        @ctypes.WINFUNCTYPE(ctypes.wintypes.BOOL, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)
        def _child_cb(child_hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(child_hwnd):
                return True
            cls_buf = ctypes.create_unicode_buffer(128)
            user32.GetClassNameW(child_hwnd, cls_buf, 128)
            txt_len = int(user32.GetWindowTextLengthW(child_hwnd))
            txt_buf = ctypes.create_unicode_buffer(max(min(txt_len + 1, 256), 1))
            user32.GetWindowTextW(child_hwnd, txt_buf, len(txt_buf))

            rect = ctypes.wintypes.RECT()
            if not user32.GetWindowRect(child_hwnd, ctypes.byref(rect)):
                return True
            raw_text = txt_buf.value.strip()
            safe_text = redact_text(raw_text) if raw_text else ""
            elements.append(
                UIElementInfo(
                    control_type=cls_buf.value.strip() or "Control",
                    text=safe_text,
                    hwnd=int(child_hwnd),
                    left=int(rect.left),
                    top=int(rect.top),
                    width=max(0, int(rect.right) - int(rect.left)),
                    height=max(0, int(rect.bottom) - int(rect.top)),
                    enabled=bool(user32.IsWindowEnabled(child_hwnd)),
                    untrusted_data=True,
                )
            )
            return len(elements) < limit

        user32.EnumChildWindows(hwnd, _child_cb, 0)
        return elements[:limit]


class UIInspector:
    """Safely inspect foreground UI elements & optional OCR without treating text as instructions."""

    def __init__(
        self,
        *,
        screen_observer: Optional[ScreenObserver] = None,
        element_backend: Optional[UIElementBackend] = None,
        ocr_service: Optional[OCRService] = None,
    ) -> None:
        self._screen = screen_observer or ScreenObserver()
        self._elements: UIElementBackend = element_backend or Win32UIElementBackend()
        self._ocr = ocr_service or OCRService()

    def inspect_active_ui(self, *, limit: int = 30, include_ocr: bool = False) -> UIInspectionResult:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0 or limit > 100:
            raise ValueError("limit must be between 1 and 100.")
        win: ActiveWindowInfo = self._screen.get_active_window()
        raw_elements = self._elements.list_elements(win.hwnd, limit=limit)
        redacted = False
        sanitized_elements: List[UIElementInfo] = []
        for el in raw_elements:
            if el.text and contains_sensitive_data(el.text):
                redacted = True
            safe_txt = redact_text(el.text) if el.text else ""
            sanitized_elements.append(
                UIElementInfo(
                    control_type=el.control_type,
                    text=safe_txt,
                    hwnd=el.hwnd,
                    left=el.left,
                    top=el.top,
                    width=el.width,
                    height=el.height,
                    enabled=el.enabled,
                    untrusted_data=True,
                )
            )

        ocr_text = ""
        if include_ocr and self._ocr.is_available:
            shot = self._screen.capture_active_window()
            ocr_res = self._ocr.extract(shot.image_bytes)
            if ocr_res.text:
                if contains_sensitive_data(ocr_res.text):
                    redacted = True
                ocr_text = redact_text(ocr_res.text)

        safe_title = redact_text(win.title)
        if safe_title != win.title:
            redacted = True

        return UIInspectionResult(
            window_title=safe_title,
            process_name=win.process_name,
            pid=win.pid,
            element_count=len(sanitized_elements),
            elements=sanitized_elements,
            ocr_text=ocr_text,
            redacted=redacted,
            untrusted_data=True,
            verified=True,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
