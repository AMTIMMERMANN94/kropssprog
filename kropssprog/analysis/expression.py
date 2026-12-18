"""Ansigtsudtryk med en trænet model (HSEmotion EfficientNet-B0, Apache 2.0).

Modellen er trænet på hundredtusindvis af ansigter (AffectNet) og genkender otte udtryk.
Den bruges sammen med muskelmålingerne (blendshapes/FACS) til at finde korte, svage udtryk
(mulige mikroudtryk) mere sikkert, end musklerne kan alene.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Modellens rækkefølge (AffectNet, 8 klasser), oversat.
CLASSES = ["vrede", "foragt", "afsky", "frygt", "glæde", "neutral", "tristhed", "overraskelse"]
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


class ExpressionModel:
    min_face_px = 28

    def __init__(self, model: Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.size = int(self.sess.get_inputs()[0].shape[2])

    def __call__(self, rgb: np.ndarray, face_box: np.ndarray) -> Optional[np.ndarray]:
        h, w = rgb.shape[:2]
        cx, cy = (face_box[0] + face_box[2]) / 2 * w, (face_box[1] + face_box[3]) / 2 * h
        half = max((face_box[2] - face_box[0]) * w, (face_box[3] - face_box[1]) * h) * 0.6
        if half * 2 < self.min_face_px:
            return None
        y0, y1 = int(max(0, cy - half)), int(min(h, cy + half))
        x0, x1 = int(max(0, cx - half)), int(min(w, cx + half))
        if y1 - y0 < 8 or x1 - x0 < 8:
            return None
        crop = cv2.resize(rgb[y0:y1, x0:x1], (self.size, self.size), interpolation=cv2.INTER_AREA)
        x = ((crop.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)[None]
        logits = self.sess.run(None, {self.inp: x})[0][0]
        p = np.exp(logits - logits.max())
        return (p / p.sum()).astype(np.float32)
