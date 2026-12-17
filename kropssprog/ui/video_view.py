"""Videovisning med skelet, ansigtskontur og klikbare personer."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..analysis.detector import FACE_CONTOUR_EDGES
from ..analysis.pipeline import Analysis

POSE_EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28), (15, 19), (16, 20), (0, 7), (0, 8),
]


class VideoView(QWidget):
    personClicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image: QImage | None = None
        self.analysis: Analysis | None = None
        self.index = 0
        self.colors: dict[int, QColor] = {}
        self.labels: dict[int, str] = {}
        self.selected_pid: int | None = None
        self.show_skeleton = True
        self.show_face = True
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(480, 270)
        self.setMouseTracking(True)

    def set_frame(self, rgb: np.ndarray | None, index: int):
        if rgb is not None:
            h, w = rgb.shape[:2]
            self.image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.index = index
        self.update()

    def _target(self) -> QRectF:
        if self.image is None:
            return QRectF(self.rect())
        iw, ih = self.image.width(), self.image.height()
        s = min(self.width() / iw, self.height() / ih)
        w, h = iw * s, ih * s
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _present(self) -> list[int]:
        a = self.analysis
        if a is None or len(a.times) == 0:
            return []
        return [pid for pid, p in a.persons.items() if p.present[self.index]]

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#111"))
        if self.image is None:
            p.setPen(QColor("#888"))
            p.drawText(self.rect(), Qt.AlignCenter, "Åbn et videoklip for at begynde  (⌘O)")
            p.end()
            return
        r = self._target()
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(r, self.image)
        p.setRenderHint(QPainter.Antialiasing)
        p.setClipRect(r)
        if self.analysis is None:
            p.end()
            return

        def pt(x, y):
            return QPointF(r.x() + x * r.width(), r.y() + y * r.height())

        font = QFont(self.font())
        font.setBold(True)
        p.setFont(font)
        for pid in self._present():
            per = self.analysis.persons[pid]
            i = self.index
            col = QColor(self.colors.get(pid, QColor("#0f0")))
            sel = pid == self.selected_pid
            dim = self.selected_pid is not None and not sel
            if dim:
                col.setAlpha(110)
            b = per.bbox[i]
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(col, 3 if sel else 1.5))
            p.drawRoundedRect(QRectF(pt(b[0], b[1]), pt(b[2], b[3])), 4, 4)
            if self.show_skeleton and per.has_pose[i]:
                lm = per.pose[i]
                p.setPen(QPen(col, 2.5 if sel else 1.5))
                for a_, b_ in POSE_EDGES:
                    if lm[a_, 3] > 0.5 and lm[b_, 3] > 0.5:
                        p.drawLine(pt(*lm[a_, :2]), pt(*lm[b_, :2]))
            if self.show_face and per.has_face[i]:
                c = per.contour[i]
                fc = QColor(col)
                fc.setAlpha(170 if not dim else 70)
                p.setPen(QPen(fc, 1))
                for a_, b_ in FACE_CONTOUR_EDGES:
                    p.drawLine(pt(*c[a_]), pt(*c[b_]))
            label = self.labels.get(pid, f"Person {pid}")
            tl = pt(b[0], b[1])
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(label) + 10
            box = QRectF(tl.x(), max(tl.y() - fm.height() - 4, r.y()), tw, fm.height() + 4)
            bgc = QColor(col)
            bgc.setAlpha(220 if not dim else 90)
            p.setPen(Qt.NoPen)
            p.setBrush(bgc)
            p.drawRoundedRect(box, 3, 3)
            p.setPen(QColor("#000"))
            p.drawText(box, Qt.AlignCenter, label)
        p.end()

    def _pid_at(self, pos) -> int | None:
        if self.analysis is None or self.image is None:
            return None
        r = self._target()
        x = (pos.x() - r.x()) / r.width()
        y = (pos.y() - r.y()) / r.height()
        best, best_area = None, 9.0
        for pid in self._present():
            b = self.analysis.persons[pid].bbox[self.index]
            if b[0] <= x <= b[2] and b[1] <= y <= b[3]:
                area = (b[2] - b[0]) * (b[3] - b[1])
                if area < best_area:
                    best, best_area = pid, area
        return best

    def mouseMoveEvent(self, e):
        self.setCursor(Qt.PointingHandCursor if self._pid_at(e.position()) else Qt.ArrowCursor)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            pid = self._pid_at(e.position())
            if pid is not None:
                self.personClicked.emit(pid)
