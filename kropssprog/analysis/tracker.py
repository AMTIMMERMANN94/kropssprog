"""Enkel tracker, der giver hver person et fast ID gennem klippet."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


@dataclass
class _Track:
    tid: int
    bbox: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    last_frame: int = 0


class Tracker:
    """Grådig matching på overlap og afstand, med kort hukommelse for personer der forsvinder."""

    def __init__(self, max_gap_frames: int = 15):
        self.max_gap = max_gap_frames
        self.tracks: list[_Track] = []
        self.next_id = 1

    def update(self, frame: int, boxes: list[np.ndarray]) -> list[int]:
        alive = [t for t in self.tracks if frame - t.last_frame <= self.max_gap]
        self.tracks = alive
        pairs = []
        for ti, t in enumerate(alive):
            gap = frame - t.last_frame
            pred = t.bbox + t.velocity * gap
            tc = (pred[:2] + pred[2:]) / 2
            tsize = max(pred[2] - pred[0], pred[3] - pred[1])
            for di, b in enumerate(boxes):
                ov = iou(pred, b)
                bc = (b[:2] + b[2:]) / 2
                dist = float(np.linalg.norm(tc - bc)) / max(tsize, 1e-3)
                if ov > 0.1 or dist < 0.6:
                    score = ov - 0.3 * dist
                    pairs.append((score, ti, di))
        pairs.sort(reverse=True)
        ids = [0] * len(boxes)
        used_t, used_d = set(), set()
        for score, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t = alive[ti]
            gap = max(frame - t.last_frame, 1)
            t.velocity = 0.5 * t.velocity + 0.5 * (boxes[di] - t.bbox) / gap
            t.bbox = boxes[di].copy()
            t.last_frame = frame
            ids[di] = t.tid
        for di, b in enumerate(boxes):
            if di not in used_d:
                t = _Track(tid=self.next_id, bbox=b.copy(), last_frame=frame)
                self.next_id += 1
                self.tracks.append(t)
                ids[di] = t.tid
        return ids
