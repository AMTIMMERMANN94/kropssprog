"""Tidslinjen nederst: afspilningsposition, markering af interval og en bane pr. person."""
from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

RULER_H = 24
LANE_H = 18
LANE_GAP = 4
LEFT = 96
RIGHT = 12

# Hændelsestyper: farve, form og navn. Formen gør, at typerne kan skelnes uden farver.
EVENT_STYLES = {
    "mikroudtryk": (QColor("#ef4444"), "diamond", "Muligt mikroudtryk"),
    "smil": (QColor("#eab308"), "circle", "Smil"),
    "selvberøring": (QColor("#10b981"), "square", "Hånd ved ansigt"),
    "lukket_holdning": (QColor("#64748b"), "bar", "Krydsede arme"),
    "nik": (QColor("#0ea5e9"), "triangle_up", "Nik"),
    "ryst": (QColor("#d946ef"), "triangle_down", "Hovedrysten"),
    "hotspot": (QColor("#f97316"), "star", "Sted værd at undersøge"),
}
SPEECH_PID = 0


@dataclass
class Lane:
    pid: int
    label: str
    color: QColor
    runs: list[tuple[float, float]] = field(default_factory=list)
    events: list[tuple[float, float, str, str]] = field(default_factory=list)   # (t0, t1, type, tekst)
    run_colors: list[QColor] | None = None    # bruges af tale-banen (farve pr. taler)
    run_texts: list[str] | None = None


def fmt(sec: float) -> str:
    m, s = divmod(max(sec, 0.0), 60)
    return f"{int(m):02d}:{s:04.1f}"


class TimelineWidget(QWidget):
    seekRequested = Signal(float)
    selectionChanged = Signal(float, float)
    personClicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.duration = 0.0
        self.position = 0.0
        self.sel: tuple[float, float] | None = None
        self.lanes: list[Lane] = []
        self.selected_pid: int | None = None
        self._drag: str | None = None
        self._press_x = 0.0
        self._anchor = 0.0
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFocusPolicy(Qt.NoFocus)  # tastaturet styres fra vinduet: I/O, piletaster og personlisten
        self.setAccessibleName("Tidslinje")
        self.setAccessibleDescription("Træk for at markere et interval. Klik på en persons bane for at vælge personen.")
        self._update_height()

    # ---------- data ----------
    def set_duration(self, d: float):
        self.duration = max(d, 0.001)
        self.update()

    def set_lanes(self, lanes: list[Lane]):
        self.lanes = lanes
        self._update_height()
        self.update()

    def set_position(self, t: float):
        self.position = t
        self.update()

    def set_selection(self, t0: float, t1: float, emit: bool = True):
        t0, t1 = sorted((max(0.0, t0), min(self.duration, t1)))
        self.sel = (t0, t1)
        self.update()
        if emit:
            self.selectionChanged.emit(t0, t1)

    def set_selected_pid(self, pid: int | None):
        self.selected_pid = pid
        self.update()

    def _update_height(self):
        h = RULER_H + max(len(self.lanes), 1) * (LANE_H + LANE_GAP) + 10
        self.setFixedHeight(max(h, 70))

    # ---------- geometri ----------
    def _x(self, t: float) -> float:
        w = self.width() - LEFT - RIGHT
        return LEFT + (t / self.duration) * w if self.duration else LEFT

    def _t(self, x: float) -> float:
        w = max(self.width() - LEFT - RIGHT, 1)
        return min(max((x - LEFT) / w * self.duration, 0.0), self.duration)

    def _lane_at(self, y: float) -> Lane | None:
        if y < RULER_H:
            return None
        i = int((y - RULER_H) // (LANE_H + LANE_GAP))
        return self.lanes[i] if 0 <= i < len(self.lanes) else None

    # ---------- tegning ----------
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        from . import theme
        th = theme.current()
        fg = QColor(th.text)
        muted = QColor(th.muted)
        p.fillRect(self.rect(), QColor(th.surface))

        # Lineal
        font = QFont(self.font())
        font.setPointSizeF(max(font.pointSizeF() - 2, 8))
        p.setFont(font)
        if self.duration > 0:
            w = self.width() - LEFT - RIGHT
            steps = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600]
            step = next((s for s in steps if w / (self.duration / s) >= 70), 600)
            t = 0.0
            while t <= self.duration + 1e-6:
                x = self._x(t)
                p.setPen(QPen(muted, 1))
                p.drawLine(QPointF(x, RULER_H - 7), QPointF(x, RULER_H))
                p.setPen(fg)
                p.drawText(QRectF(x - 40, 2, 80, RULER_H - 9), Qt.AlignHCenter | Qt.AlignVCenter, fmt(t)[:-2] if step >= 1 else fmt(t))
                t += step

        # Baner
        for i, lane in enumerate(self.lanes):
            y = RULER_H + i * (LANE_H + LANE_GAP) + LANE_GAP / 2
            sel = lane.pid == self.selected_pid
            p.setPen(fg if sel else muted)
            f2 = QFont(font)
            f2.setBold(sel)
            p.setFont(f2)
            fm = QFontMetrics(f2)
            p.drawText(QRectF(6, y, LEFT - 10, LANE_H), Qt.AlignVCenter | Qt.AlignLeft,
                       fm.elidedText(lane.label, Qt.ElideRight, LEFT - 12))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(128, 128, 128, 40))
            p.drawRoundedRect(QRectF(LEFT, y, self.width() - LEFT - RIGHT, LANE_H), 3, 3)
            for k, (a, b) in enumerate(lane.runs):
                c = QColor(lane.run_colors[k] if lane.run_colors else lane.color)
                c.setAlpha(230 if sel or lane.pid == SPEECH_PID else 140)
                p.setBrush(c)
                x0, x1 = self._x(a), self._x(b)
                p.drawRoundedRect(QRectF(x0, y + 3, max(x1 - x0, 2), LANE_H - 6), 2, 2)
            if sel:
                for a, b, kind, _txt in lane.events:
                    style = EVENT_STYLES.get(kind)
                    if style is None:
                        continue
                    if kind == "hotspot":
                        band = QColor(style[0])
                        band.setAlpha(70)
                        p.setPen(Qt.NoPen)
                        p.setBrush(band)
                        p.drawRect(QRectF(self._x(a), y + 2, max(self._x(b) - self._x(a), 3), LANE_H - 4))
                    draw_marker(p, style, QPointF(self._x(a), y + LANE_H / 2))
            if sel:
                p.setPen(QPen(lane.color, 1.5))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(QRectF(LEFT, y, self.width() - LEFT - RIGHT, LANE_H), 3, 3)
                p.setPen(Qt.NoPen)

        # Markering
        if self.sel:
            x0, x1 = self._x(self.sel[0]), self._x(self.sel[1])
            p.setBrush(QColor(80, 160, 255, 55))
            p.setPen(Qt.NoPen)
            p.drawRect(QRectF(x0, 0, x1 - x0, self.height()))
            p.setPen(QPen(QColor(80, 160, 255), 2))
            p.drawLine(QPointF(x0, 0), QPointF(x0, self.height()))
            p.drawLine(QPointF(x1, 0), QPointF(x1, self.height()))

        # Afspilningsposition
        x = self._x(self.position)
        p.setPen(QPen(QColor("#ff4d4d"), 2))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        p.setBrush(QColor("#ff4d4d"))
        p.setPen(Qt.NoPen)
        p.drawPolygon([QPointF(x - 5, 0), QPointF(x + 5, 0), QPointF(x, 7)])
        p.end()

    # ---------- mus ----------
    def _near_edge(self, x: float) -> str | None:
        if not self.sel:
            return None
        if abs(x - self._x(self.sel[0])) < 6:
            return "start"
        if abs(x - self._x(self.sel[1])) < 6:
            return "end"
        return None

    def mousePressEvent(self, e):
        if self.duration <= 0 or e.button() != Qt.LeftButton:
            return
        x, y = e.position().x(), e.position().y()
        self._press_x = x
        if y < RULER_H:
            self._drag = "seek"
            self.seekRequested.emit(self._t(x))
            return
        edge = self._near_edge(x)
        if edge:
            self._drag = edge
            return
        self._drag = "new"
        self._anchor = self._t(x)

    def _tooltip_at(self, x: float, y: float) -> str:
        lane = self._lane_at(y)
        if lane is None or self.duration <= 0:
            return ""
        t = self._t(x)
        tol = 4 / max(self.width() - LEFT - RIGHT, 1) * self.duration
        if lane.pid == self.selected_pid:
            for a, b, kind, txt in lane.events:
                if abs(a - t) <= tol and kind in EVENT_STYLES:
                    return f"{fmt(a)}  {txt}"
        if lane.run_texts:
            for (a, b), txt in zip(lane.runs, lane.run_texts):
                if a - tol <= t <= b + tol:
                    return f"{fmt(a)}  {txt}"
        if x < LEFT:
            return lane.label
        return ""

    def mouseMoveEvent(self, e):
        x = e.position().x()
        if self._drag is None:
            self.setCursor(Qt.SizeHorCursor if self._near_edge(x) and e.position().y() >= RULER_H else Qt.ArrowCursor)
            tip = self._tooltip_at(x, e.position().y())
            if tip:
                QToolTip.showText(e.globalPosition().toPoint(), tip, self)
            else:
                QToolTip.hideText()
            return
        t = self._t(x)
        if self._drag == "seek":
            self.seekRequested.emit(t)
        elif self._drag == "new" and abs(x - self._press_x) > 3:
            self.set_selection(self._anchor, t, emit=False)
        elif self._drag == "start" and self.sel:
            self.set_selection(t, self.sel[1], emit=False)
        elif self._drag == "end" and self.sel:
            self.set_selection(self.sel[0], t, emit=False)

    def mouseReleaseEvent(self, e):
        x, y = e.position().x(), e.position().y()
        drag, self._drag = self._drag, None
        if drag == "new" and abs(x - self._press_x) <= 3:
            # Enkelt klik: hop til tidspunktet og vælg personens bane
            self.seekRequested.emit(self._t(x))
            lane = self._lane_at(y)
            if lane and lane.pid != SPEECH_PID:
                self.personClicked.emit(lane.pid)
        elif drag in ("new", "start", "end") and self.sel:
            if self.sel[1] - self.sel[0] < 0.2:
                self.sel = None
                self.update()
            else:
                self.selectionChanged.emit(*self.sel)


def draw_marker(p: QPainter, style, c: QPointF, r: float = 3.5) -> None:
    color, shape, _ = style
    p.setPen(QPen(QColor(0, 0, 0, 120), 0.8))
    p.setBrush(color)
    x, y = c.x(), c.y()
    if shape == "circle":
        p.drawEllipse(c, r, r)
    elif shape == "square":
        p.drawRect(QRectF(x - r, y - r, 2 * r, 2 * r))
    elif shape == "bar":
        p.drawRect(QRectF(x - r * 0.6, y - r * 1.3, r * 1.2, r * 2.6))
    elif shape == "diamond":
        p.drawPolygon([QPointF(x, y - r * 1.3), QPointF(x + r * 1.3, y), QPointF(x, y + r * 1.3), QPointF(x - r * 1.3, y)])
    elif shape == "triangle_up":
        p.drawPolygon([QPointF(x, y - r * 1.2), QPointF(x + r * 1.2, y + r), QPointF(x - r * 1.2, y + r)])
    elif shape == "triangle_down":
        p.drawPolygon([QPointF(x, y + r * 1.2), QPointF(x + r * 1.2, y - r), QPointF(x - r * 1.2, y - r)])
    elif shape == "star":
        import math
        pts = []
        for i in range(10):
            rr = r * 1.6 if i % 2 == 0 else r * 0.7
            ang = -math.pi / 2 + i * math.pi / 5
            pts.append(QPointF(x + rr * math.cos(ang), y + rr * math.sin(ang)))
        p.drawPolygon(pts)


class TimelineLegend(QWidget):
    """Forklaring af hændelsesmarkørerne med både form, farve og tekst."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(20)
        self.setAccessibleName("Forklaring til tidslinjen: " + ", ".join(v[2] for v in EVENT_STYLES.values()))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        fm = p.fontMetrics()
        x = LEFT
        from . import theme
        p.setPen(QColor(theme.current().muted))
        label = "Vist for valgt person:"
        p.drawText(QRectF(6, 0, LEFT + 200, self.height()), Qt.AlignVCenter | Qt.AlignLeft, label)
        x = max(LEFT, 6 + fm.horizontalAdvance(label) + 12)
        for style in EVENT_STYLES.values():
            draw_marker(p, style, QPointF(x + 5, self.height() / 2))
            p.setPen(QColor(theme.current().text))
            p.drawText(QRectF(x + 14, 0, 200, self.height()), Qt.AlignVCenter | Qt.AlignLeft, style[2])
            x += 14 + fm.horizontalAdvance(style[2]) + 16
        p.end()
