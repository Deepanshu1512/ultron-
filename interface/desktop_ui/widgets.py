"""Reusable themed widgets for ULTRON's PySide6 desktop command center."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from interface.desktop_ui.theme import PALETTE


class StatusBadge(QLabel):
    """Compact semantic status indicator pill."""

    _STYLES = {
        "ok": (PALETTE["ok_fg"], PALETTE["ok_bg"], "#184739"),
        "warn": (PALETTE["warn_fg"], PALETTE["warn_bg"], "#4A3A19"),
        "error": (PALETTE["error_fg"], PALETTE["error_bg"], "#4F2227"),
        "planned": (PALETTE["planned_fg"], PALETTE["planned_bg"], "#223857"),
        "accent": (PALETTE["accent"], PALETTE["accent_dim"], PALETTE["accent_hover"]),
        "neutral": (PALETTE["text_secondary"], PALETTE["bg_elevated"], PALETTE["border_strong"]),
    }

    def __init__(self, text: str = "Ready", tone: str = "neutral", parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.set_state(text, tone)

    def set_state(self, text: str, tone: str = "neutral") -> None:
        fg, bg, border = self._STYLES.get(tone, self._STYLES["neutral"])
        self.setText(text)
        self.setStyleSheet(
            f"color: {fg}; background-color: {bg}; border: 1px solid {border}; "
            "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 600;"
        )


class SectionCard(QFrame):
    """Framed dark panel card with a title and clean content layout."""

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SectionCard")
        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(16, 14, 16, 14)
        self._root.setSpacing(10)

        header = QHBoxLayout()
        header.setSpacing(8)
        title_col = QVBoxLayout()
        title_col.setSpacing(2)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("SectionHeading")
        title_col.addWidget(self.title_label)

        self.subtitle_label = QLabel(subtitle)
        self.subtitle_label.setObjectName("MutedText")
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setVisible(bool(subtitle))
        title_col.addWidget(self.subtitle_label)

        header.addLayout(title_col, 1)
        self._header_layout = header
        self._root.addLayout(header)

        self.body_layout = QVBoxLayout()
        self.body_layout.setSpacing(8)
        self._root.addLayout(self.body_layout)

    def add_header_widget(self, widget: QWidget) -> None:
        self._header_layout.addWidget(widget)


class MetricTile(QFrame):
    """Metric card displaying real system/runtime values or an unavailable marker."""

    def __init__(self, label: str, value: str = "—", detail: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("MetricTile")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        self.label_widget = QLabel(label)
        self.label_widget.setObjectName("MetricLabel")
        layout.addWidget(self.label_widget)

        self.value_widget = QLabel(value)
        self.value_widget.setObjectName("MetricValue")
        layout.addWidget(self.value_widget)

        self.detail_widget = QLabel(detail)
        self.detail_widget.setObjectName("MutedText")
        self.detail_widget.setWordWrap(True)
        self.detail_widget.setVisible(bool(detail))
        layout.addWidget(self.detail_widget)

    def set_metric(self, value: str, detail: str = "") -> None:
        self.value_widget.setText(value)
        self.detail_widget.setText(detail)
        self.detail_widget.setVisible(bool(detail))


class NavButton(QPushButton):
    """Sidebar navigation button supporting active state styling."""

    def __init__(self, label: str, *, badge: str = "", parent: Optional[QWidget] = None) -> None:
        display = f"{label}  ·  {badge}" if badge else label
        super().__init__(display, parent)
        self.setObjectName("NavButton")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setProperty("active", False)

    def set_active(self, active: bool) -> None:
        self.setProperty("active", bool(active))
        self.style().unpolish(self)
        self.style().polish(self)


class PlannedBanner(QFrame):
    """Honest banner marking future-phase modules without simulated data."""

    def __init__(
        self,
        phase_label: str,
        summary: str,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("PlannedBanner")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(12)

        badge = StatusBadge(phase_label, tone="planned")
        badge.setFixedHeight(24)
        layout.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)

        text = QLabel(summary)
        text.setObjectName("MutedText")
        text.setWordWrap(True)
        layout.addWidget(text, 1)
