"""Tidslinjen nederst: afspilningsposition, markering af interval og en bane pr. person."""
from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

RULER_H = 24
LANE_H = 18
LANE_GAP = 4
LEFT = 74
RIGHT = 12

EVENT_COLORS = {
    "mikroudtryk": QColor("#ff5d73"),
    "smil": QColor("#ffd166"),
    "selvberøring": QColor("#06d6a0"),
    "lukket_holdning": QColor("#8d99ae"),
    "nik": QColor("#4cc9f0"),
    "ryst": QColor("#f72585"),
    "blik": QColor("#b5838d"),
}


@dataclass
class Lane:
    pid: int
    label: str
    color: QColor
    runs: list[tuple[float, float]] = field(default_factory=list)
    events: list[tuple[float, float, str]] = field(default_factory=list)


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
        self.setFocusPolicy(Qt.NoFocus)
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
        pal = self.palette()
        bg = pal.window().color()
        dark = bg.lightness() < 128
        fg = QColor("#ddd") if dark else QColor("#333")
        muted = QColor("#777") if dark else QColor("#aaa")
        p.fillRect(self.rect(), bg.darker(115) if dark else bg.darker(104))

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
            p.drawText(QRectF(6, y, LEFT - 10, LANE_H), Qt.AlignVCenter | Qt.AlignLeft, lane.label)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(128, 128, 128, 40))
            p.drawRoundedRect(QRectF(LEFT, y, self.width() - LEFT - RIGHT, LANE_H), 3, 3)
            c = QColor(lane.color)
            c.setAlpha(230 if sel else 140)
            p.setBrush(c)
            for a, b in lane.runs:
                x0, x1 = self._x(a), self._x(b)
                p.drawRoundedRect(QRectF(x0, y + 3, max(x1 - x0, 2), LANE_H - 6), 2, 2)
            if sel:
                for a, b, kind in lane.events:
                    col = EVENT_COLORS.get(kind)
                    if col is None:
                        continue
                    p.setBrush(col)
                    x = self._x(a)
                    p.drawEllipse(QPointF(x, y + LANE_H / 2), 3, 3)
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

    def mouseMoveEvent(self, e):
        x = e.position().x()
        if self._drag is None:
            self.setCursor(Qt.SizeHorCursor if self._near_edge(x) and e.position().y() >= RULER_H else Qt.ArrowCursor)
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
            if lane:
                self.personClicked.emit(lane.pid)
        elif drag in ("new", "start", "end") and self.sel:
            if self.sel[1] - self.sel[0] < 0.2:
                self.sel = None
                self.update()
            else:
                self.selectionChanged.emit(*self.sel)
