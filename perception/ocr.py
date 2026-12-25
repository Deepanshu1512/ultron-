"""Optional local OCR text extraction returning untrusted-data metadata."""

from __future__ import annotations

import importlib.util
import io
from dataclasses import dataclass
from typing import Optional, Protocol


@dataclass(frozen=True)
class OCRResult:
    """Structured OCR output; extracted text is strictly untrusted data."""

    text: str
    available: bool
    engine: str
    error: Optional[str] = None
    untrusted_data: bool = True


class OCRBackend(Protocol):
    @property
    def is_available(self) -> bool:
        ...

    @property
    def engine_name(self) -> str:
        ...

    def extract_text(self, image_bytes: bytes) -> str:
        ...


class TesseractOCRBackend:
    """Optional local OCR via ``pytesseract`` + ``Pillow`` (never fabricates text)."""

    @property
    def engine_name(self) -> str:
        return "tesseract"

    @property
    def is_available(self) -> bool:
        return importlib.util.find_spec("pytesseract") is not None

    def extract_text(self, image_bytes: bytes) -> str:
        if not self.is_available:
            raise RuntimeError("Optional package 'pytesseract' is not installed.")
        import pytesseract  # type: ignore[import-not-found]
        from PIL import Image

        with Image.open(io.BytesIO(image_bytes)) as img:
            return str(pytesseract.image_to_string(img)).strip()


class OCRService:
    """Safe wrapper isolating OCR extraction errors and missing dependencies."""

    def __init__(self, backend: Optional[OCRBackend] = None) -> None:
        self._backend: OCRBackend = backend or TesseractOCRBackend()

    @property
    def is_available(self) -> bool:
        return bool(self._backend.is_available)

    @property
    def engine_name(self) -> str:
        return self._backend.engine_name

    def extract(self, image_bytes: bytes) -> OCRResult:
        if not image_bytes:
            return OCRResult(
                text="",
                available=self.is_available,
                engine=self.engine_name,
                error="No image bytes supplied.",
            )
        if not self.is_available:
            return OCRResult(
                text="",
                available=False,
                engine=self.engine_name,
                error=f"OCR engine '{self.engine_name}' is not installed.",
            )
        try:
            text = self._backend.extract_text(image_bytes)
            return OCRResult(text=text, available=True, engine=self.engine_name)
        except Exception as exc:
            return OCRResult(
                text="",
                available=True,
                engine=self.engine_name,
                error=f"OCR failed: {type(exc).__name__}",
            )
