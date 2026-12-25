"""Theme tokens, typography, and QSS styling for ULTRON's desktop command center."""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QPropertyAnimation
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication, QGraphicsOpacityEffect, QWidget

THEMES = {
    "steel_cyan": {
        "label": "Steel Cyan",
        "bg_window": "#090C10",
        "bg_sidebar": "#0D1117",
        "bg_surface": "#121720",
        "bg_card": "#161C26",
        "bg_elevated": "#1C2432",
        "bg_input": "#0E131B",
        "border_subtle": "#222C3A",
        "border_strong": "#2E3B4E",
        "text_primary": "#E6EDF5",
        "text_secondary": "#94A3B8",
        "text_muted": "#64748B",
        "accent": "#38BDF8",
        "accent_hover": "#0EA5E9",
        "accent_dim": "#10283A",
        "orb_core": "#7DD3FC",
        "orb_glow": "#0EA5E9",
        "orb_ring": "#38BDF8",
        "orb_wake": "#FBBF24",
        "ok_fg": "#34D399",
        "ok_bg": "#0F2922",
        "warn_fg": "#FBBF24",
        "warn_bg": "#2B2210",
        "error_fg": "#F87171",
        "error_bg": "#2F1619",
        "planned_fg": "#93C5FD",
        "planned_bg": "#152236",
    },
    "crimson_core": {
        "label": "Crimson Core",
        "bg_window": "#0A0607",
        "bg_sidebar": "#10090B",
        "bg_surface": "#160D10",
        "bg_card": "#1C1014",
        "bg_elevated": "#26151A",
        "bg_input": "#0F080A",
        "border_subtle": "#331A20",
        "border_strong": "#4A232C",
        "text_primary": "#F5ECEE",
        "text_secondary": "#C4A3AA",
        "text_muted": "#8A656E",
        "accent": "#EF4444",
        "accent_hover": "#DC2626",
        "accent_dim": "#361115",
        "orb_core": "#FDE68A",
        "orb_glow": "#DC2626",
        "orb_ring": "#F87171",
        "orb_wake": "#F59E0B",
        "ok_fg": "#34D399",
        "ok_bg": "#0F2922",
        "warn_fg": "#FBBF24",
        "warn_bg": "#2B2210",
        "error_fg": "#FCA5A5",
        "error_bg": "#3A1418",
        "planned_fg": "#FDBA74",
        "planned_bg": "#2C1810",
    },
}

DEFAULT_THEME = "steel_cyan"
_active_theme = DEFAULT_THEME

PALETTE = {k: v for k, v in THEMES[DEFAULT_THEME].items() if k != "label"}


def current_theme_name() -> str:
    """Return active theme identifier (``steel_cyan`` or ``crimson_core``)."""
    return _active_theme


def list_themes() -> list[tuple[str, str]]:
    """Return available ``(theme_id, display_label)`` pairs."""
    return [(tid, str(spec["label"])) for tid, spec in THEMES.items()]


def get_theme_label(theme_name: str | None = None) -> str:
    tid = theme_name or _active_theme
    spec = THEMES.get(tid, THEMES[DEFAULT_THEME])
    return str(spec["label"])


def build_stylesheet() -> str:
    """Return ULTRON's dark charcoal/black application stylesheet."""
    p = PALETTE
    return f"""
    QMainWindow, QWidget#RootWindow {{
        background-color: {p["bg_window"]};
        color: {p["text_primary"]};
        font-family: "Segoe UI", "Inter", sans-serif;
        font-size: 13px;
    }}

    QFrame#Sidebar {{
        background-color: {p["bg_sidebar"]};
        border-right: 1px solid {p["border_subtle"]};
    }}

    QFrame#TopBar {{
        background-color: {p["bg_sidebar"]};
        border-bottom: 1px solid {p["border_subtle"]};
    }}

    QFrame#StatusStrip {{
        background-color: {p["bg_sidebar"]};
        border-top: 1px solid {p["border_subtle"]};
    }}

    QLabel#BrandTitle {{
        color: {p["text_primary"]};
        font-size: 18px;
        font-weight: 700;
        letter-spacing: 3px;
    }}

    QLabel#BrandSubtitle {{
        color: {p["text_muted"]};
        font-size: 11px;
        letter-spacing: 0.5px;
    }}

    QLabel#PageTitle {{
        color: {p["text_primary"]};
        font-size: 20px;
        font-weight: 600;
    }}

    QLabel#PageSubtitle {{
        color: {p["text_secondary"]};
        font-size: 12px;
    }}

    QLabel#SectionHeading {{
        color: {p["text_primary"]};
        font-size: 14px;
        font-weight: 600;
    }}

    QLabel#MutedText {{
        color: {p["text_secondary"]};
        font-size: 12px;
    }}

    QLabel#MonoText {{
        color: {p["text_primary"]};
        font-family: "Cascadia Code", "Consolas", monospace;
        font-size: 12px;
    }}

    QPushButton#NavButton {{
        background-color: transparent;
        color: {p["text_secondary"]};
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 9px 12px;
        text-align: left;
        font-size: 13px;
        font-weight: 500;
    }}

    QPushButton#NavButton:hover {{
        background-color: {p["bg_surface"]};
        color: {p["text_primary"]};
        border-color: {p["border_subtle"]};
    }}

    QPushButton#NavButton[active="true"] {{
        background-color: {p["accent_dim"]};
        color: {p["accent"]};
        border: 1px solid {p["accent_hover"]};
        font-weight: 600;
    }}

    QFrame#SectionCard, QFrame#MetricTile, QFrame#PlannedBanner {{
        background-color: {p["bg_card"]};
        border: 1px solid {p["border_subtle"]};
        border-radius: 10px;
    }}

    QFrame#PlannedBanner {{
        background-color: {p["bg_surface"]};
        border-color: {p["border_strong"]};
    }}

    QLabel#MetricValue {{
        color: {p["text_primary"]};
        font-size: 20px;
        font-weight: 600;
    }}

    QLabel#MetricLabel {{
        color: {p["text_muted"]};
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }}

    QPushButton {{
        background-color: {p["bg_elevated"]};
        color: {p["text_primary"]};
        border: 1px solid {p["border_strong"]};
        border-radius: 7px;
        padding: 7px 14px;
        font-weight: 500;
    }}

    QPushButton:hover {{
        background-color: #242E40;
        border-color: {p["accent"]};
    }}

    QPushButton:disabled {{
        background-color: {p["bg_surface"]};
        color: {p["text_muted"]};
        border-color: {p["border_subtle"]};
    }}

    QPushButton#PrimaryButton {{
        background-color: {p["accent_dim"]};
        color: {p["accent"]};
        border: 1px solid {p["accent_hover"]};
        font-weight: 600;
    }}

    QPushButton#PrimaryButton:hover {{
        background-color: #16364D;
    }}

    QLineEdit, QPlainTextEdit, QTextEdit {{
        background-color: {p["bg_input"]};
        color: {p["text_primary"]};
        border: 1px solid {p["border_subtle"]};
        border-radius: 8px;
        padding: 8px 10px;
        selection-background-color: {p["accent_dim"]};
    }}

    QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus {{
        border-color: {p["accent"]};
    }}

    QTableWidget {{
        background-color: {p["bg_input"]};
        alternate-background-color: {p["bg_surface"]};
        color: {p["text_primary"]};
        gridline-color: {p["border_subtle"]};
        border: 1px solid {p["border_subtle"]};
        border-radius: 8px;
    }}

    QHeaderView::section {{
        background-color: {p["bg_card"]};
        color: {p["text_secondary"]};
        border: none;
        border-bottom: 1px solid {p["border_subtle"]};
        padding: 6px 8px;
        font-size: 11px;
        font-weight: 600;
    }}

    QScrollArea {{
        border: none;
        background-color: transparent;
    }}

    QScrollBar:vertical {{
        background: {p["bg_window"]};
        width: 8px;
        margin: 0px;
    }}

    QScrollBar::handle:vertical {{
        background: {p["border_strong"]};
        min-height: 24px;
        border-radius: 4px;
    }}

    QTabWidget::pane {{
        border: 1px solid {p["border_subtle"]};
        border-radius: 8px;
        background-color: {p["bg_surface"]};
        padding: 6px;
    }}

    QTabBar::tab {{
        background-color: {p["bg_card"]};
        color: {p["text_secondary"]};
        border: 1px solid {p["border_subtle"]};
        border-bottom: none;
        border-top-left-radius: 6px;
        border-top-right-radius: 6px;
        padding: 7px 16px;
        margin-right: 4px;
        font-weight: 500;
    }}

    QTabBar::tab:selected {{
        background-color: {p["accent_dim"]};
        color: {p["accent"]};
        border-color: {p["accent_hover"]};
        font-weight: 600;
    }}
    """


def apply_theme(app: QApplication, theme_name: str = DEFAULT_THEME) -> str:
    """Apply dark Qt palette, base font, and stylesheet to *app* for *theme_name*."""
    global _active_theme
    resolved = theme_name if theme_name in THEMES else DEFAULT_THEME
    _active_theme = resolved
    spec = THEMES[resolved]
    for key, val in spec.items():
        if key != "label":
            PALETTE[key] = val

    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(PALETTE["bg_window"]))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(PALETTE["text_primary"]))
    palette.setColor(QPalette.ColorRole.Base, QColor(PALETTE["bg_input"]))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(PALETTE["bg_surface"]))
    palette.setColor(QPalette.ColorRole.Text, QColor(PALETTE["text_primary"]))
    palette.setColor(QPalette.ColorRole.Button, QColor(PALETTE["bg_elevated"]))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(PALETTE["text_primary"]))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(PALETTE["accent_dim"]))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(PALETTE["text_primary"]))
    app.setPalette(palette)
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(build_stylesheet())
    return resolved


def fade_widget_in(widget: QWidget, *, duration_ms: int = 140) -> None:
    """Apply a subtle fade-in transition when switching views."""
    effect = QGraphicsOpacityEffect(widget)
    widget.setGraphicsEffect(effect)
    anim = QPropertyAnimation(effect, b"opacity", widget)
    anim.setDuration(duration_ms)
    anim.setStartValue(0.35)
    anim.setEndValue(1.0)
    anim.setEasingCurve(QEasingCurve.Type.OutCubic)

    def _cleanup() -> None:
        if widget.graphicsEffect() is effect:
            widget.setGraphicsEffect(None)

    anim.finished.connect(_cleanup)
    widget._fade_anim = anim  # type: ignore[attr-defined]
    anim.start()
