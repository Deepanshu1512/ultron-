"""Native PySide6 QPainter animated neural orb driven by RuntimePhase events.

Renders a lightweight procedural particle sphere, breathing core glow, and
counter-rotating orbital rings with zero QtWebEngine, browser, or JS dependencies.
Automatically pauses animation timers when hidden to minimize CPU usage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QHideEvent, QPainter, QPen, QRadialGradient, QShowEvent
from PySide6.QtWidgets import QSizePolicy, QWidget

from core.events import RuntimePhase
from interface.desktop_ui.theme import PALETTE


@dataclass(frozen=True)
class OrbProfile:
    label: str
    pulse_speed: float
    ring_rpm: float
    particle_jitter: float
    core_gain: float


_PHASE_PROFILES: dict[RuntimePhase, OrbProfile] = {
    RuntimePhase.IDLE: OrbProfile("STANDBY", 1.1, 0.2, 0.04, 0.65),
    RuntimePhase.WAKE_WORD: OrbProfile("WAKE", 3.2, 0.8, 0.10, 0.90),
    RuntimePhase.LISTENING: OrbProfile("LISTENING", 2.8, 0.6, 0.14, 0.92),
    RuntimePhase.THINKING_EASY: OrbProfile("THINKING", 2.0, 0.9, 0.10, 0.82),
    RuntimePhase.THINKING_NORMAL: OrbProfile("THINKING", 2.8, 1.4, 0.15, 0.92),
    RuntimePhase.THINKING_HARD: OrbProfile("DEEP THINK", 4.0, 2.2, 0.22, 1.00),
    RuntimePhase.TOOL_RUNNING: OrbProfile("TOOL ACTIVE", 2.6, 3.4, 0.14, 0.95),
    RuntimePhase.SPEAKING: OrbProfile("SPEAKING", 3.6, 0.9, 0.18, 0.98),
    RuntimePhase.ERROR: OrbProfile("ERROR", 4.5, 0.0, 0.20, 0.90),
}


class NeuralOrbWidget(QWidget):
    """Procedural animated neural orb synced to :class:`core.events.RuntimePhase`."""

    def __init__(
        self,
        *,
        size: int = 160,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._phase = RuntimePhase.IDLE
        self._tick = 0.0
        self._stopped = False
        self._nodes = self._generate_lattice(28)

        self.setMinimumSize(size, size)
        self.setMaximumSize(size + 60, size + 60)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self._timer = QTimer(self)
        self._timer.setInterval(33)  # ~30 FPS smooth, light on CPU
        self._timer.timeout.connect(self._advance)

    @property
    def current_phase(self) -> RuntimePhase:
        return self._phase

    @property
    def phase_label(self) -> str:
        return _PHASE_PROFILES[self._phase].label

    def set_phase(self, phase: RuntimePhase | str) -> None:
        if isinstance(phase, str):
            try:
                phase = RuntimePhase(phase)
            except ValueError:
                phase = RuntimePhase.IDLE
        self._phase = phase
        self.update()

    def stop_animation(self) -> None:
        self._stopped = True
        self._timer.stop()

    def showEvent(self, event: QShowEvent) -> None:
        if not self._stopped:
            self._timer.start()
        super().showEvent(event)

    def hideEvent(self, event: QHideEvent) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def _advance(self) -> None:
        profile = _PHASE_PROFILES[self._phase]
        self._tick += 0.033 * profile.pulse_speed
        self.update()

    def _colors(self) -> tuple[QColor, QColor, QColor]:
        if self._phase == RuntimePhase.ERROR:
            return QColor("#FCA5A5"), QColor("#EF4444"), QColor("#F87171")
        if self._phase == RuntimePhase.WAKE_WORD:
            return QColor("#FEF08A"), QColor(PALETTE["orb_wake"]), QColor("#FBBF24")
        return (
            QColor(PALETTE["orb_core"]),
            QColor(PALETTE["orb_glow"]),
            QColor(PALETTE["orb_ring"]),
        )

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        cx = w / 2.0
        cy = h / 2.0
        radius = min(w, h) * 0.34
        profile = _PHASE_PROFILES[self._phase]
        core_col, glow_col, ring_col = self._colors()

        breath = 1.0 + 0.06 * math.sin(self._tick * 1.8)
        eff_r = radius * breath

        # 1) Outer atmospheric glow
        outer = QRadialGradient(QPointF(cx, cy), eff_r * 1.55)
        g_inner = QColor(glow_col)
        g_inner.setAlpha(int(120 * profile.core_gain))
        g_mid = QColor(glow_col)
        g_mid.setAlpha(int(42 * profile.core_gain))
        g_out = QColor(glow_col)
        g_out.setAlpha(0)
        outer.setColorAt(0.0, g_inner)
        outer.setColorAt(0.55, g_mid)
        outer.setColorAt(1.0, g_out)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(outer)
        painter.drawEllipse(QPointF(cx, cy), eff_r * 1.55, eff_r * 1.55)

        # 2) Core luminous sphere
        sphere = QRadialGradient(QPointF(cx - eff_r * 0.16, cy - eff_r * 0.16), eff_r * 1.1)
        c0 = QColor(core_col)
        c0.setAlpha(int(235 * profile.core_gain))
        c1 = QColor(glow_col)
        c1.setAlpha(int(165 * profile.core_gain))
        c2 = QColor(PALETTE["bg_window"])
        c2.setAlpha(30)
        sphere.setColorAt(0.0, c0)
        sphere.setColorAt(0.45, c1)
        sphere.setColorAt(1.0, c2)
        painter.setBrush(sphere)
        painter.drawEllipse(QPointF(cx, cy), eff_r, eff_r)

        # 3) Procedural synaptic lattice nodes & links
        pts: list[QPointF] = []
        spin = self._tick * (0.55 + profile.ring_rpm * 0.25)
        for idx, (ang, dist, phase_off) in enumerate(self._nodes):
            theta = ang + spin * (1.0 if idx % 2 == 0 else -0.7)
            jitter = profile.particle_jitter * math.sin(self._tick * 2.5 + phase_off)
            rr = eff_r * max(0.12, min(0.95, dist + jitter))
            pts.append(QPointF(cx + math.cos(theta) * rr, cy + math.sin(theta) * rr))

        link_col = QColor(core_col)
        link_col.setAlpha(58)
        painter.setPen(QPen(link_col, 1.0))
        for i in range(len(pts)):
            p1 = pts[i]
            p2 = pts[(i + 5) % len(pts)]
            painter.drawLine(p1, p2)

        node_col = QColor(core_col)
        node_col.setAlpha(210)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(node_col)
        for pt in pts:
            painter.drawEllipse(pt, 1.7, 1.7)

        # 4) Orbital rings (counter-rotating when TOOL_RUNNING / THINKING)
        ring_pen_col = QColor(ring_col)
        ring_pen_col.setAlpha(155 if self._phase != RuntimePhase.IDLE else 90)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(ring_pen_col, 1.6))

        angle_deg = (self._tick * 45.0 * max(0.3, profile.ring_rpm)) % 360.0
        ring_rect = QRectF(cx - eff_r * 1.18, cy - eff_r * 1.18, eff_r * 2.36, eff_r * 2.36)
        painter.drawArc(ring_rect, int(angle_deg * 16), 110 * 16)
        painter.drawArc(ring_rect, int((angle_deg + 180) * 16), 95 * 16)

        if self._phase in {RuntimePhase.TOOL_RUNNING, RuntimePhase.THINKING_HARD, RuntimePhase.THINKING_NORMAL}:
            inner_ring = QColor(core_col)
            inner_ring.setAlpha(130)
            painter.setPen(QPen(inner_ring, 1.3))
            r2 = QRectF(cx - eff_r * 1.36, cy - eff_r * 1.36, eff_r * 2.72, eff_r * 2.72)
            rev_deg = (-angle_deg * 1.45) % 360.0
            painter.drawArc(r2, int(rev_deg * 16), 80 * 16)
            painter.drawArc(r2, int((rev_deg + 180) * 16), 80 * 16)

        if self._phase in {RuntimePhase.LISTENING, RuntimePhase.SPEAKING, RuntimePhase.WAKE_WORD}:
            ripple_phase = (self._tick * 0.9) % 1.0
            ripple_r = eff_r * (1.02 + ripple_phase * 0.45)
            rip_col = QColor(ring_col)
            rip_col.setAlpha(int(140 * (1.0 - ripple_phase)))
            painter.setPen(QPen(rip_col, 1.5))
            painter.drawEllipse(QPointF(cx, cy), ripple_r, ripple_r)

        painter.end()

    @staticmethod
    def _generate_lattice(count: int) -> list[tuple[float, float, float]]:
        nodes: list[tuple[float, float, float]] = []
        golden = math.pi * (3.0 - math.sqrt(5.0))
        for i in range(count):
            dist = 0.22 + 0.65 * math.sqrt((i + 0.5) / count)
            angle = i * golden
            nodes.append((angle, dist, i * 0.7))
        return nodes
