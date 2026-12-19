"""Måling pr. billede: skelet (33 punkter) og ansigt (478 punkter + 52 blendshapes).

Alt kører lokalt med Googles MediaPipe-modeller.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

# Rækkefølgen af MediaPipes 52 blendshapes (ARKit-kompatible navne).
BLENDSHAPE_NAMES = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft",
    "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft",
    "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen",
    "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
]
BS_INDEX = {n: i for i, n in enumerate(BLENDSHAPE_NAMES)}


def _contour_indices() -> tuple[np.ndarray, list[tuple[int, int]]]:
    conns = vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS
    idx = sorted({c.start for c in conns} | {c.end for c in conns})
    remap = {v: i for i, v in enumerate(idx)}
    edges = [(remap[c.start], remap[c.end]) for c in conns]
    return np.array(idx, dtype=np.int32), edges


FACE_CONTOUR_IDX, FACE_CONTOUR_EDGES = _contour_indices()

# Udvalgte ansigtspunkter (indeks i det fulde 478-punkts net) til hovedstilling.
NOSE_TIP = 1
CHIN = 152
FOREHEAD = 10
LEFT_CHEEK = 234   # billedets venstre side
RIGHT_CHEEK = 454
EYE_OUTER_A = 33
EYE_OUTER_B = 263


@dataclass
class FaceObs:
    bbox: np.ndarray            # x0, y0, x1, y1 (normaliseret 0-1)
    blend: np.ndarray           # (52,)
    head: np.ndarray            # yaw, pitch, roll (geometriske mål, se head_pose)
    contour: np.ndarray         # (K, 2) normaliserede punkter til visning
    nose: np.ndarray            # (2,)
    kp5: Optional[np.ndarray] = None   # (5, 2) øjne, næse, mundvige til ansigtsgenkendelse


@dataclass
class PoseObs:
    lm: np.ndarray              # (33, 4) x, y, z, visibility i billedkoordinater
    world: np.ndarray           # (33, 3) meter, centreret i hofterne
    bbox: np.ndarray


@dataclass
class Detection:
    bbox: np.ndarray
    pose: Optional[PoseObs] = None
    face: Optional[FaceObs] = None
    face_check: Optional[float] = None   # kun ansigt uden skelet: ansigtsdetektorens sikkerhed (0-1)

    def head_box(self) -> np.ndarray:
        """Hovedets boks: bruges til tracking, fordi den er mere stabil end hele kroppen."""
        if self.face is not None:
            return self.face.bbox.copy()
        if self.pose is not None:
            pts = self.pose.lm[:11]
            vis = pts[:, 3] > 0.5
            if vis.sum() >= 3:
                b = _bbox(pts[vis])
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                half = max(b[2] - b[0], b[3] - b[1]) * 0.75
                return np.array([cx - half, cy - half * 1.1, cx + half, cy + half * 1.3], dtype=np.float32)
        b = self.bbox
        h = (b[3] - b[1]) * 0.18
        cx = (b[0] + b[2]) / 2
        return np.array([cx - h * 0.6, b[1], cx + h * 0.6, b[1] + h], dtype=np.float32)


def head_pose(pts: np.ndarray, aspect: float) -> np.ndarray:
    """Geometriske mål for hovedets stilling ud fra 2D-punkter.

    yaw:  -1..1, positiv = næsen peger mod billedets højre side
    pitch: positiv = hovedet bøjet nedad
    roll: grader, positiv = hovedet hælder med uret (set fra kameraet)
    """
    p = pts[:, :2].copy()
    p[:, 0] *= aspect  # gør x og y sammenlignelige
    l, r, n = p[LEFT_CHEEK], p[RIGHT_CHEEK], p[NOSE_TIP]
    width = np.linalg.norm(r - l) + 1e-6
    mid = (l + r) / 2
    yaw = float(np.clip(2 * (n[0] - mid[0]) / width, -1, 1))
    top, chin = p[FOREHEAD], p[CHIN]
    height = np.linalg.norm(chin - top) + 1e-6
    # Næsespidsen ligger ved ret hoved ca. 55 % nede ad ansigtet.
    pitch = float((n[1] - top[1]) / height - 0.55)
    ea, eb = p[EYE_OUTER_A], p[EYE_OUTER_B]
    roll = float(np.degrees(np.arctan2(eb[1] - ea[1], eb[0] - ea[0])))
    if roll > 90:
        roll -= 180
    elif roll < -90:
        roll += 180
    return np.array([yaw, pitch, roll], dtype=np.float32)


def _bbox(pts: np.ndarray) -> np.ndarray:
    return np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()], dtype=np.float32)


class FrameAnalyzer:
    def __init__(self, pose_model: Path, face_model: Path, max_people: int = 6,
                 face_check_model: Optional[Path] = None):
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(pose_model)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=max_people,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        ))
        self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(face_model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_people,
            output_face_blendshapes=True,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        ))

        # Ansigter uden skelet kontrolleres med en separat ansigtsdetektor: ansigtsnettet kan
        # "se" et ansigt i fx en reol i baggrunden og blive ved med at følge det.
        self.checker = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(face_check_model)),
            min_detection_confidence=0.2)) if face_check_model else None

    def close(self) -> None:
        self.pose.close()
        self.face.close()
        if self.checker is not None:
            self.checker.close()

    def _check_face(self, rgb: np.ndarray, box: np.ndarray) -> float:
        h, w = rgb.shape[:2]
        cx, cy = (box[0] + box[2]) / 2 * w, (box[1] + box[3]) / 2 * h
        half = max((box[2] - box[0]) * w, (box[3] - box[1]) * h)
        x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
        x1, y1 = int(min(w, cx + half)), int(min(h, cy + half))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return 0.0
        crop = cv2.resize(rgb[y0:y1, x0:x1], (192, 192), interpolation=cv2.INTER_LINEAR)
        r = self.checker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
        return max((d.categories[0].score for d in r.detections), default=0.0)

    def __call__(self, rgb: np.ndarray, timestamp_ms: int) -> list[Detection]:
        h, w = rgb.shape[:2]
        aspect = w / h
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        pres = self.pose.detect_for_video(image, timestamp_ms)
        fres = self.face.detect_for_video(image, timestamp_ms)

        poses: list[PoseObs] = []
        for i, lms in enumerate(pres.pose_landmarks):
            lm = np.array([[p.x, p.y, p.z, p.visibility if p.visibility is not None else 1.0] for p in lms], dtype=np.float32)
            world = np.array([[p.x, p.y, p.z] for p in pres.pose_world_landmarks[i]], dtype=np.float32)
            vis = lm[:, 3] > 0.3
            pts = lm[vis] if vis.sum() >= 4 else lm
            if not plausible_pose(lm):
                continue
            poses.append(PoseObs(lm=lm, world=world, bbox=np.clip(_bbox(pts), 0, 1)))

        faces: list[FaceObs] = []
        for i, lms in enumerate(fres.face_landmarks):
            pts = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            blend = np.zeros(len(BLENDSHAPE_NAMES), dtype=np.float32)
            if fres.face_blendshapes and i < len(fres.face_blendshapes):
                for c in fres.face_blendshapes[i]:
                    j = BS_INDEX.get(c.category_name)
                    if j is not None:
                        blend[j] = c.score
            faces.append(FaceObs(
                bbox=_bbox(pts),
                blend=blend,
                head=head_pose(pts, aspect),
                contour=pts[FACE_CONTOUR_IDX, :2].copy(),
                nose=pts[NOSE_TIP, :2].copy(),
                kp5=np.stack([pts[[33, 133], :2].mean(0), pts[[362, 263], :2].mean(0),
                              pts[NOSE_TIP, :2], pts[61, :2], pts[291, :2]]).astype(np.float32),
            ))

        # Knyt ansigter til skeletter: ansigtets næse skal ligge tæt på skelettets næse.
        dets = [Detection(bbox=p.bbox.copy(), pose=p) for p in poses]
        used: set[int] = set()
        for f in faces:
            fw = f.bbox[2] - f.bbox[0]
            best, best_d = None, 1e9
            for k, d in enumerate(dets):
                if k in used or d.pose is None:
                    continue
                nose = d.pose.lm[0, :2]
                dist = np.linalg.norm(nose - f.nose)
                if dist < max(fw * 0.6, 0.02) and dist < best_d:
                    best, best_d = k, dist
            if best is None:
                # Lempeligere anden chance: ansigtet ligger i skelettets hovedområde
                # (fx små ansigter i totalbilleder). Ellers bliver samme person talt to gange.
                for k, d in enumerate(dets):
                    if k in used or d.pose is None:
                        continue
                    hb = d.head_box()
                    cx, cy = (f.bbox[0] + f.bbox[2]) / 2, (f.bbox[1] + f.bbox[3]) / 2
                    inside = hb[0] <= cx <= hb[2] and hb[1] <= cy <= hb[3]
                    dist = np.linalg.norm(d.pose.lm[0, :2] - f.nose)
                    if inside and dist < max(fw * 1.5, 0.04) and dist < best_d:
                        best, best_d = k, dist
            if best is not None:
                used.add(best)
                dets[best].face = f
                b = dets[best].bbox
                dets[best].bbox = np.array([min(b[0], f.bbox[0]), min(b[1], f.bbox[1]),
                                            max(b[2], f.bbox[2]), max(b[3], f.bbox[3])], dtype=np.float32)
            else:
                # Kun ansigt synligt (fx tæt nærbillede): personboks ud fra ansigtet.
                fw, fh = f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1]
                bb = np.array([f.bbox[0] - fw * 0.3, f.bbox[1] - fh * 0.2,
                               f.bbox[2] + fw * 0.3, f.bbox[3] + fh * 0.4], dtype=np.float32)
                dets.append(Detection(bbox=np.clip(bb, 0, 1), face=f))
        dets = dedupe(dets)
        if self.checker is not None:
            for d in dets:
                if d.pose is None and d.face is not None:
                    d.face_check = self._check_face(rgb, d.face.bbox)
        return dets


def plausible_pose(lm: np.ndarray) -> bool:
    """Afviser skeletter, der ikke kan være en (siddende eller stående) person: hovedet ligger
    et godt stykke under skuldrene. Sker i uskarpe billeder under kamerabevægelser, hvor
    skelet-modellen "ser" en person i en mørk flade."""
    head_y = float(np.mean(lm[:11, 1]))
    shoulder_y = float(np.mean(lm[[11, 12], 1]))
    shoulder_w = float(abs(lm[11, 0] - lm[12, 0]))
    return head_y <= shoulder_y + max(0.5 * shoulder_w, 0.02)


def same_head(a: np.ndarray, b: np.ndarray) -> bool:
    """To hovedbokse dækker det samme hoved: midterne ligger under en halv hovedbredde fra hinanden,
    eller den mindste boks' midte ligger inde i den største (fx skelettets gæt på hovedet i et
    nærbillede, hvor kroppen er skåret væk, ved siden af det fundne ansigt)."""
    ca, cb = (a[:2] + a[2:]) / 2, (b[:2] + b[2:]) / 2
    size = max(a[2] - a[0], b[2] - b[0], 1e-3)
    if float(np.linalg.norm(ca - cb)) < 0.5 * size:
        return True
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    big, c = (a, cb) if area_a >= area_b else (b, ca)
    return bool(big[0] <= c[0] <= big[2] and big[1] <= c[1] <= big[3])


def _quality(d: Detection) -> float:
    q = 2.0 if d.face is not None else 0.0
    if d.pose is not None:
        q += 1.0 + float(np.mean(d.pose.lm[:, 3]))
    return q


def dedupe(dets: list[Detection]) -> list[Detection]:
    """Samme person fundet to gange i ét billede (to skeletter, eller skelet + løst ansigt) bliver til én.

    Ellers får personen to spor og dermed to numre på samme tid.
    """
    if len(dets) < 2:
        return dets
    order = sorted(range(len(dets)), key=lambda k: -_quality(dets[k]))
    kept: list[Detection] = []
    for k in order:
        d = dets[k]
        hb = d.head_box()
        twin = next((e for e in kept if same_head(e.head_box(), hb)), None)
        if twin is None:
            kept.append(d)
            continue
        # Behold den bedste måling, men tag ansigt eller skelet med fra dubletten, hvis det mangler.
        if twin.face is None and d.face is not None:
            twin.face = d.face
        elif twin.pose is None and d.pose is not None:
            twin.pose = d.pose
        else:
            continue
        boxes = [x.bbox for x in (twin.pose, twin.face) if x is not None]
        twin.bbox = np.array([min(b[0] for b in boxes), min(b[1] for b in boxes),
                              max(b[2] for b in boxes), max(b[3] for b in boxes)], dtype=np.float32)
    return kept
