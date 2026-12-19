"""Genkendelse af personer på tværs af klipskift.

Et interview er ofte klippet, så kameraet skifter mellem personerne. Trackeren
følger kun en person inden for ét klip (én indstilling). Her samles sporene fra
alle klip til personer ud fra, hvordan de ser ud.

- Ansigtsgenkendelse med SFace (OpenCV Zoo, Apache 2.0), som er trænet til at
  kende forskel på personer. Den følger med Mac-appen.
- Uden SFace bruges et generelt billede-fingeraftryk af hovedet (MediaPipe Image
  Embedder). Det er svagere, så det bruges kun på tværs af klipskift og med en
  strengere grænse.

To spor, der er i billedet samtidig, er altid forskellige personer. Alt kører lokalt.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Grænser for gennemsnitlig cosinus-lighed mellem to grupper af spor.
SFACE_SAME = 0.363       # OpenCVs anbefalede grænse for samme person
SFACE_DUPLICATE = 0.75   # samtidige spor med så høj lighed er samme person fundet to gange
SFACE_DIFFERENT = 0.2    # under denne lighed er to ansigter med sikkerhed forskellige personer
GENERIC_SAME = 0.78
SAME_PERSON = GENERIC_SAME


class CutDetector:
    """Finder klipskift: et pludseligt skift i billedets farvefordeling, eller et pludseligt
    spring i selve billedet (fx to nærbilleder med samme baggrund og farver, eller et hurtigt
    panorerings-skift mellem to personer)."""

    def __init__(self, threshold: float = 0.45, jump: float = 0.12):
        self.threshold = threshold
        self.jump = jump
        self.prev: Optional[np.ndarray] = None
        self.prev_gray: Optional[np.ndarray] = None
        self.recent: list[float] = []

    def __call__(self, bgr: np.ndarray) -> bool:
        small = cv2.resize(bgr, (64, 36), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
        hist /= max(hist.sum(), 1.0)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        cut = False
        if self.prev is not None:
            dist = 0.5 * float(np.abs(hist - self.prev).sum())   # 0 = ens, 1 = helt forskellige
            pix = float(np.abs(gray - self.prev_gray).mean()) / 255.0
            calm = float(np.median(self.recent)) if self.recent else 0.0
            cut = dist > self.threshold or (pix > self.jump and (dist > 0.2 or pix > 4 * calm))
            self.recent = (self.recent + [pix])[-10:]
        self.prev = hist
        self.prev_gray = gray
        return cut


class FaceEmbedder:
    """Fingeraftryk af hovedet (ansigt, hår og lidt omgivelse) til genkendelse."""

    def __init__(self, model: Path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self.embedder = vision.ImageEmbedder.create_from_options(vision.ImageEmbedderOptions(
            base_options=BaseOptions(model_asset_path=str(model)), l2_normalize=True))

    def close(self) -> None:
        self.embedder.close()

    def __call__(self, bgr: np.ndarray, face_box: np.ndarray, expand: float = 1.6) -> Optional[np.ndarray]:
        h, w = bgr.shape[:2]
        cx, cy = (face_box[0] + face_box[2]) / 2 * w, (face_box[1] + face_box[3]) / 2 * h
        half = max((face_box[2] - face_box[0]) * w, (face_box[3] - face_box[1]) * h) * expand / 2
        if half < 12:      # for lille ansigt til at sige noget om identitet
            return None
        x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
        x1, y1 = int(min(w, cx + half)), int(min(h, cy + half))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        rgb = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        r = self.embedder.embed(img)
        return np.asarray(r.embeddings[0].embedding, np.float32)


class FaceIdentity:
    """SFace: et 128-tals ansigtsfingeraftryk, trænet til genkendelse af personer."""

    min_face_px = 40

    def __init__(self, model: Path):
        self.rec = cv2.FaceRecognizerSF.create(str(model), "")

    def close(self) -> None:
        pass

    def __call__(self, bgr: np.ndarray, face) -> Optional[np.ndarray]:
        if face is None or getattr(face, "kp5", None) is None:
            return None
        h, w = bgr.shape[:2]
        b = face.bbox
        fw, fh = (b[2] - b[0]) * w, (b[3] - b[1]) * h
        if min(fw, fh) < self.min_face_px:
            return None
        # Drejet meget væk fra kameraet: fingeraftrykket bliver upålideligt.
        k = face.kp5 * np.array([w, h], np.float32)
        eye_mid = (k[0] + k[1]) / 2
        eye_dist = float(np.linalg.norm(k[1] - k[0]))
        if eye_dist < 0.25 * fw or abs(k[2, 0] - eye_mid[0]) > 0.45 * eye_dist:
            return None
        row = np.array([[b[0] * w, b[1] * h, fw, fh, *k.flatten(), 1.0]], np.float32)
        crop = self.rec.alignCrop(bgr, row)
        feat = self.rec.feature(crop).flatten().astype(np.float32)
        n = float(np.linalg.norm(feat))
        return feat / n if n > 0 else None


def descriptor(embs: list[np.ndarray]) -> Optional[np.ndarray]:
    if not embs:
        return None
    m = np.mean(embs, axis=0)
    n = float(np.linalg.norm(m))
    return m / n if n > 0 else None


def cluster(groups: list[dict], threshold: float = SAME_PERSON,
            across_shots_only: bool = False, duplicate: Optional[float] = None) -> list[list[int]]:
    """Samler spor til personer (gennemsnitlig kobling).

    groups: [{"frames": set[int], "shots": set[int], "desc": np.ndarray | None}]
    across_shots_only: spor fra samme klip samles ikke (bruges med det svage fingeraftryk).
    duplicate: spor, der er i billedet samtidig, samles alligevel, hvis ligheden er mindst
        denne værdi (samme person fundet to gange). Kun med ansigtsgenkendelse.
    Returnerer lister af indeks i groups, én liste pr. person.
    """
    clusters = [{"members": [i], "frames": set(g["frames"]), "shots": set(g.get("shots", ())),
                 "descs": [g["desc"]] if g["desc"] is not None else []}
                for i, g in enumerate(groups)]

    def sim(a, b) -> float:
        if not a["descs"] or not b["descs"]:
            return -1.0
        if across_shots_only and a["shots"] & b["shots"]:
            return -1.0
        s = float(np.mean([da @ db for da in a["descs"] for db in b["descs"]]))
        if len(a["frames"] & b["frames"]) > 2:      # i billedet samtidig
            return s if duplicate is not None and s >= duplicate else -1.0
        return s

    while True:
        best, pair = threshold, None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                s = sim(clusters[i], clusters[j])
                if s >= best:
                    best, pair = s, (i, j)
        if pair is None:
            break
        i, j = pair
        a, b = clusters[i], clusters.pop(j)
        a["members"] += b["members"]
        a["frames"] |= b["frames"]
        a["shots"] |= b["shots"]
        a["descs"] += b["descs"]
    return [c["members"] for c in clusters]


def _hist_sim(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - 0.5 * float(np.abs(a - b).sum())


def attach_weak(groups: list[dict], members: list[list[int]], threshold: float = GENERIC_SAME,
                min_score: float = 0.5, margin: float = 0.05) -> list[list[int]]:
    """Knytter personer uden ansigtsfingeraftryk til de genkendte personer.

    Typisk totalbilleder, hvor ansigterne er for små eller set fra siden til ansigtsgenkendelse.
    Uden dette får hver person et nyt nummer i hvert totalbillede.

    1. Sporene uden ansigtsfingeraftryk samles først indbyrdes på det generelle fingeraftryk
       (fx "personen til venstre i totalbillederne" på tværs af alle totalbilleder).
    2. Hver samling knyttes til den genkendte person, den ligner mest på hoved (generelt
       fingeraftryk) og tøj (farver under hovedet), hvis de aldrig er i billedet samtidig og
       ligheden er klart bedre end den næstbedste. To samlinger, der er i billedet samtidig,
       kan ikke blive den samme person.

    groups: som i cluster(), plus "weak" (generelt fingeraftryk eller None) og "hist" (tøjfarver).
    members: resultatet af cluster(). Returnerer en ny liste af medlemslister.
    """
    def pool(idx: list[int]) -> dict:
        return {"members": list(idx),
                "frames": set().union(*(groups[k]["frames"] for k in idx)),
                "weak": [groups[k]["weak"] for k in idx if groups[k].get("weak") is not None],
                "hist": [groups[k]["hist"] for k in idx if groups[k].get("hist") is not None]}

    strong = [pool(m) for m in members if any(groups[k]["desc"] is not None for k in m)]
    loose = [m for m in members if not any(groups[k]["desc"] is not None for k in m)]
    if not loose:
        return members
    # 1. Saml de løse spor indbyrdes.
    sub = [{"frames": pool(m)["frames"], "shots": set(), "desc": descriptor(pool(m)["weak"])} for m in loose]
    weak = [pool([k for i in mem for k in loose[i]]) for mem in cluster(sub, threshold)]

    def score(w: dict, s: dict) -> Optional[float]:
        # Samtidig i billedet: ikke samme person. Et par billeder omkring et klipskift tolereres.
        if len(w["frames"] & s["frames"]) > max(2, 0.02 * min(len(w["frames"]), len(s["frames"]))):
            return None
        parts = []
        if w["weak"] and s["weak"]:
            parts.append(float(np.mean([a @ b for a in w["weak"] for b in s["weak"]])))
        if w["hist"] and s["hist"]:
            parts.append(_hist_sim(np.mean(w["hist"], axis=0), np.mean(s["hist"], axis=0)))
        return float(np.mean(parts)) if parts else None

    # 2. Grådig tildeling: det sikreste valg først, og genberegn efter hver tildeling,
    #    fordi personen nu fylder flere billeder.
    open_ = list(range(len(weak)))
    while open_ and strong:
        best = None
        for wi in open_:
            sc = sorted(((score(weak[wi], s), si) for si, s in enumerate(strong)),
                        key=lambda x: 1e9 if x[0] is None else -x[0])
            if sc[0][0] is None or sc[0][0] < min_score:
                continue
            runner = sc[1][0] if len(sc) > 1 and sc[1][0] is not None else -1.0
            if sc[0][0] - runner < margin:
                continue
            key = (sc[0][0] - runner, len(weak[wi]["frames"]))
            if best is None or key > best[0]:
                best = (key, wi, sc[0][1])
        if best is None:
            break
        _, wi, si = best
        s, w = strong[si], weak[wi]
        s["members"] += w["members"]
        s["frames"] |= w["frames"]
        s["weak"] += w["weak"]
        s["hist"] += w["hist"]
        open_.remove(wi)
    return [s["members"] for s in strong] + [weak[wi]["members"] for wi in open_]
