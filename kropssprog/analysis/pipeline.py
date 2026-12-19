"""Gennemløb af et videoklip: måler alle personer billede for billede og gemmer resultatet."""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from .detector import BLENDSHAPE_NAMES, FACE_CONTOUR_IDX, Detection, FrameAnalyzer, PoseObs, same_head
from .expression import CLASSES as EXPR_CLASSES
from .expression import ExpressionModel
from .identity import (GENERIC_SAME, SFACE_DIFFERENT, SFACE_DUPLICATE, SFACE_SAME, CutDetector, FaceEmbedder, FaceIdentity,
                       attach_weak, cluster, descriptor)
from .tracker import Tracker

FORMAT_VERSION = 4
N_BS = len(BLENDSHAPE_NAMES)
N_CONTOUR = len(FACE_CONTOUR_IDX)


@dataclass
class PersonTrack:
    pid: int
    present: np.ndarray      # (N,) bool
    bbox: np.ndarray         # (N, 4)
    has_pose: np.ndarray     # (N,) bool
    pose: np.ndarray         # (N, 33, 4)
    world: np.ndarray        # (N, 33, 3)
    has_face: np.ndarray     # (N,) bool
    blend: np.ndarray        # (N, 52)
    head: np.ndarray         # (N, 3)
    contour: np.ndarray      # (N, K, 2)
    expr: np.ndarray = None  # (N, 8) sandsynligheder fra udtryksmodellen (NaN uden ansigt)

    @classmethod
    def empty(cls, pid: int, n: int) -> "PersonTrack":
        nan = np.float32(np.nan)
        return cls(
            pid=pid,
            present=np.zeros(n, bool),
            bbox=np.full((n, 4), nan, np.float32),
            has_pose=np.zeros(n, bool),
            pose=np.full((n, 33, 4), nan, np.float32),
            world=np.full((n, 33, 3), nan, np.float32),
            has_face=np.zeros(n, bool),
            blend=np.full((n, N_BS), nan, np.float32),
            head=np.full((n, 3), nan, np.float32),
            contour=np.full((n, N_CONTOUR, 2), nan, np.float32),
            expr=np.full((n, len(EXPR_CLASSES)), nan, np.float32),
        )

    def first_time_index(self) -> int:
        idx = np.flatnonzero(self.present)
        return int(idx[0]) if len(idx) else 0


@dataclass
class Analysis:
    video_path: str
    width: int
    height: int
    video_fps: float
    duration: float
    times: np.ndarray                      # (N,) sekunder
    persons: dict[int, PersonTrack]
    meta: dict = field(default_factory=dict)   # kategori, kontekst m.m.

    @property
    def analysis_fps(self) -> float:
        if len(self.times) < 2:
            return 1.0
        return float(1.0 / np.median(np.diff(self.times)))

    def index_at(self, t: float) -> int:
        if len(self.times) == 0:
            return 0
        i = int(np.searchsorted(self.times, t))
        if i <= 0:
            return 0
        if i >= len(self.times):
            return len(self.times) - 1
        return i if abs(self.times[i] - t) < abs(self.times[i - 1] - t) else i - 1

    # ---- gem / indlæs -------------------------------------------------
    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {"times": self.times}
        for pid, p in self.persons.items():
            for name in ("present", "bbox", "has_pose", "pose", "world", "has_face", "blend", "head", "contour", "expr"):
                if getattr(p, name) is not None:
                    arrays[f"p{pid}_{name}"] = getattr(p, name)
        np.savez_compressed(folder / "data.npz", **arrays)
        info = {
            "format": FORMAT_VERSION,
            "video_path": self.video_path,
            "width": self.width,
            "height": self.height,
            "video_fps": self.video_fps,
            "duration": self.duration,
            "persons": sorted(self.persons),
            "meta": self.meta,
        }
        (folder / "analyse.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    def save_meta(self, folder: Path) -> None:
        f = folder / "analyse.json"
        info = json.loads(f.read_text(encoding="utf-8"))
        info["meta"] = self.meta
        f.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "Analysis":
        info = json.loads((folder / "analyse.json").read_text(encoding="utf-8"))
        if info.get("format") != FORMAT_VERSION:
            raise ValueError("Analysen er lavet med en ældre version")
        with np.load(folder / "data.npz", allow_pickle=False) as data:
            persons = {}
            for pid in info["persons"]:
                kw = {name: data[f"p{pid}_{name}"] for name in
                      ("present", "bbox", "has_pose", "pose", "world", "has_face", "blend", "head", "contour")}
                n = len(kw["present"])
                expr = data[f"p{pid}_expr"] if f"p{pid}_expr" in data else np.full((n, len(EXPR_CLASSES)), np.nan, np.float32)
                persons[pid] = PersonTrack(pid=pid, expr=expr, **kw)
            times = data["times"]
        return cls(video_path=info["video_path"], width=info["width"], height=info["height"],
                   video_fps=info["video_fps"], duration=info["duration"], times=times,
                   persons=persons, meta=info.get("meta", {}))


def _appearance(bgr: np.ndarray, head: np.ndarray) -> np.ndarray:
    """Farvehistogram af området under hovedet (tøj), til at genkende en person efter et udfald."""
    h, w = bgr.shape[:2]
    hw, hh = head[2] - head[0], head[3] - head[1]
    x0, x1 = int(max(0, (head[0] - hw * 0.3) * w)), int(min(w, (head[2] + hw * 0.3) * w))
    y0, y1 = int(max(0, (head[3] + hh * 0.1) * h)), int(min(h, (head[3] + hh * 1.5) * h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return np.zeros(64, np.float32)
    hsv = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256]).flatten()
    s = hist.sum()
    return (hist / s).astype(np.float32) if s > 0 else hist.astype(np.float32)


def _faces_differ(a: list, b: list) -> bool:
    """Ansigtsgenkendelsen siger klart, at to spor er forskellige personer (fx et klipskift,
    der ikke blev opdaget, mellem to nærbilleder)."""
    da = descriptor([o[5] for o in a[-60:] if len(o) > 5 and o[5] is not None])
    db = descriptor([o[5] for o in b[:60] if len(o) > 5 and o[5] is not None])
    return da is not None and db is not None and float(da @ db) < SFACE_DIFFERENT


def _merge_tracks(observations: dict, fps: float) -> list[list]:
    """Samler spor, der med stor sandsynlighed er den samme person (fx efter et kort udfald)."""
    tracks = [sorted(obs, key=lambda o: o[0]) for obs in observations.values() if obs]
    tracks.sort(key=lambda o: o[0][0])
    merged: list[list] = []
    for tr in tracks:
        start = tr[0][0]
        head0 = tr[0][2]
        hist_b = np.mean([o[3] for o in tr[: max(1, int(fps))]], axis=0)
        best, best_score = None, -1e9
        for k, m in enumerate(merged):
            end = m[-1][0]
            if end >= start or m[-1][4] != tr[0][4]:   # kun inden for samme klip
                continue
            gap = (start - end) / fps
            head1 = m[-1][2]
            size = max(head1[2] - head1[0], head0[2] - head0[0], 1e-3)
            c1 = (head1[:2] + head1[2:]) / 2
            c0 = (head0[:2] + head0[2:]) / 2
            dist = float(np.linalg.norm(c1 - c0)) / size
            hist_a = np.mean([o[3] for o in m[-max(1, int(fps)):]], axis=0)
            sim = 1.0 - 0.5 * float(np.abs(hist_a - hist_b).sum())  # 1 = ens farver
            ok = (gap <= 3.0 and dist < 1.5) or (gap <= 20.0 and dist < 3.0 and sim > 0.75)
            if ok and _faces_differ(m, tr):
                ok = False
            if ok:
                score = sim - 0.2 * dist - 0.02 * gap
                if score > best_score:
                    best, best_score = k, score
        if best is None:
            merged.append(list(tr))
        else:
            merged[best].extend(tr)
    return merged


def _merge_duplicates(groups: list[list]) -> list[list]:
    """Samler spor, der kører samtidig på det samme hoved (samme person fundet to gange).

    Sker fx når skelet og ansigt i nogle billeder ikke bliver koblet. Uden dette får
    personen to numre på samme tid.
    """
    heads = [{o[0]: o[2] for o in g} for g in groups]
    parent = list(range(len(groups)))

    def root(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            shared = heads[i].keys() & heads[j].keys()
            if len(shared) < 3:
                continue
            same = sum(same_head(heads[i][f], heads[j][f]) for f in shared)
            if same >= 0.5 * len(shared):
                parent[root(j)] = root(i)
    out: dict[int, list] = {}
    for k, g in enumerate(groups):
        out.setdefault(root(k), []).extend(g)
    return list(out.values())


def _phantom(group: list) -> bool:
    """Et "ansigt" uden krop, som ansigtsdetektoren ikke kan genfinde (fx mønster i en reol)."""
    checks = [o[1].face_check for o in group if o[1].face_check is not None]
    if len(checks) < 0.8 * len(group):
        return False
    return float(np.median(checks)) < 0.6


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def _head_of(p: PersonTrack, i: int) -> np.ndarray:
    pose = PoseObs(lm=p.pose[i], world=p.world[i], bbox=p.bbox[i]) if p.has_pose[i] else None
    return Detection(bbox=p.bbox[i], pose=pose).head_box()


def _drop_faceless_overlaps(people: list[PersonTrack]) -> None:
    """En krop uden ansigt, der i samme billede dækker en anden persons ansigt, er næsten altid
    en fejlmåling (fx uskarpt billede under en kamerabevægelse). Den fjernes i det billede, så
    personen ikke får to numre på én gang."""
    if len(people) < 2:
        return
    n = len(people[0].present)
    for i in range(n):
        here = [p for p in people if p.present[i]]
        if len(here) < 2:
            continue
        for p in here:
            if p.has_face[i]:
                continue
            b = p.bbox[i]
            for q in here:
                if q is p or not q.has_face[i]:
                    continue
                c = q.contour[i]
                face = np.array([np.nanmin(c[:, 0]), np.nanmin(c[:, 1]), np.nanmax(c[:, 0]), np.nanmax(c[:, 1])],
                                np.float32)
                # Ikke bare "i nærheden": en person set bagfra i forgrunden må gerne dække den andens
                # ansigt. Kun samme hoved eller næsten samme boks tæller som fejlmåling.
                if same_head(_head_of(p, i), face) or _box_iou(b, q.bbox[i]) > 0.5:
                    p.present[i] = False
                    p.has_pose[i] = False
                    for arr in (p.bbox, p.pose, p.world, p.blend, p.head, p.contour, p.expr):
                        arr[i] = np.nan
                    break


def video_key(path: Path) -> str:
    """Nøgle til at genkende et klip, der allerede er analyseret."""
    st = path.stat()
    h = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}|v{FORMAT_VERSION}".encode())
    return h.hexdigest()[:16]


class Cancelled(Exception):
    pass


def analyze_video(
    path: Path,
    pose_model: Path,
    face_model: Path,
    target_fps: float = 15.0,
    max_width: int = 960,
    progress: Optional[Callable[[float], None]] = None,
    cancel: Optional[threading.Event] = None,
    min_track_seconds: float = 0.5,
    embed_model: Optional[Path] = None,
    face_id_model: Optional[Path] = None,
    expr_model: Optional[Path] = None,
    face_check_model: Optional[Path] = None,
) -> Analysis:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Kan ikke åbne videoen: {path}")
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if vfps <= 0 or vfps > 240:
        vfps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, int(round(vfps / target_fps)))
    scale = min(1.0, max_width / max(width, 1))

    analyzer = FrameAnalyzer(pose_model, face_model,
                             face_check_model=face_check_model if face_check_model and Path(face_check_model).is_file() else None)
    expr = ExpressionModel(expr_model) if expr_model and Path(expr_model).is_file() else None
    # Genkendelse: SFace hvis den findes, ellers det generelle fingeraftryk.
    face_id = FaceIdentity(face_id_model) if face_id_model and Path(face_id_model).is_file() else None
    # Det generelle fingeraftryk bruges også med SFace: til spor, hvor ansigtet aldrig er
    # stort eller frontalt nok til SFace (fx totalbilleder), så de ikke bliver en ny person.
    embedder = FaceEmbedder(embed_model) if embed_model else None
    eff_fps = vfps / step
    tracker = Tracker(max_gap_frames=int(round(2.0 * eff_fps)))
    cuts = CutDetector()
    shot = 0
    embed_every = max(1, int(round(eff_fps / 3)))     # ca. 3 fingeraftryk pr. sekund pr. person
    times: list[float] = []
    observations: dict[int, list[tuple]] = {}
    fidx = 0
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            ok = cap.grab()
            if not ok:
                break
            if fidx % step == 0:
                ok, bgr = cap.retrieve()
                if not ok:
                    break
                if scale < 1.0:
                    bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                if cuts(bgr):
                    # Nyt klip: personerne kan ikke følges på placering hen over skiftet.
                    shot += 1
                    nxt = tracker.next_id
                    tracker = Tracker(max_gap_frames=tracker.max_gap)
                    tracker.next_id = nxt
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                t = fidx / vfps
                dets = analyzer(rgb, int(round(t * 1000)))
                heads = [d.head_box() for d in dets]
                ids = tracker.update(len(times), heads)
                for tid, d, hb in zip(ids, dets, heads):
                    obs = observations.setdefault(tid, [])
                    emb = gen = None
                    if len(obs) % embed_every == 0:
                        if face_id is not None:
                            emb = face_id(bgr, d.face)
                        if embedder is not None:
                            # Ansigtet når det er fundet, ellers hovedet ud fra skelettet (fx ved bøjet hoved).
                            gen = embedder(bgr, d.face.bbox) if d.face is not None else embedder(bgr, hb, 1.3)
                    ex = expr(rgb, d.face.bbox) if (expr is not None and d.face is not None) else None
                    obs.append((len(times), d, hb, _appearance(bgr, hb), shot, emb, gen, ex))
                times.append(t)
                if progress and total:
                    progress(min(fidx / total, 0.99))
            fidx += 1
    finally:
        analyzer.close()
        if embedder is not None:
            embedder.close()
        cap.release()

    n = len(times)
    groups = _merge_duplicates(_merge_tracks(observations, eff_fps))
    # Korte stumper uden ansigtsfingeraftryk er næsten altid støj (fx baggrunden i et klipskift).
    # De fjernes, før personerne samles, så de ikke klumper sig sammen til en "person".
    groups = [g for g in groups if len(g) >= min_track_seconds * eff_fps
              or any(o[5] is not None for o in g)]
    if face_id is not None:
        # Saml spor (fx fra forskellige klip), der er den samme person.
        info = [{"frames": {o[0] for o in g}, "shots": {o[4] for o in g},
                 "desc": descriptor([o[5] for o in g if o[5] is not None]),
                 "weak": descriptor([o[6] for o in g if o[6] is not None]),
                 "hist": np.mean([o[3] for o in g], axis=0)} for g in groups]
        members = cluster(info, SFACE_SAME, duplicate=SFACE_DUPLICATE)
        members = attach_weak(info, members, GENERIC_SAME)
        groups = [[o for k in mem for o in groups[k]] for mem in members]
    elif embedder is not None:
        info = [{"frames": {o[0] for o in g}, "shots": {o[4] for o in g},
                 "desc": descriptor([o[6] for o in g if o[6] is not None])} for g in groups]
        members = cluster(info, GENERIC_SAME, across_shots_only=True)
        groups = [[o for k in mem for o in groups[k]] for mem in members]
    groups = [g for g in groups if not _phantom(g)]
    tracks: dict[int, PersonTrack] = {}
    for gid, obs in enumerate(groups, start=1):
        p = tracks[gid] = PersonTrack.empty(gid, n)
        # Har personen to målinger i samme billede, bruges den med ansigt.
        obs = sorted(obs, key=lambda o: (o[0], o[1].face is None, o[1].pose is None))
        for i, d, *rest in obs:
            o_ex = rest[-1]
            if p.present[i]:
                continue
            p.present[i] = True
            p.bbox[i] = d.bbox
            if d.pose is not None:
                p.has_pose[i] = True
                p.pose[i] = d.pose.lm
                p.world[i] = d.pose.world
            if d.face is not None:
                p.has_face[i] = True
                p.blend[i] = d.face.blend
                p.head[i] = d.face.head
                p.contour[i] = d.face.contour
            if o_ex is not None:
                p.expr[i] = o_ex

    _drop_faceless_overlaps(list(tracks.values()))

    # Fjern korte spor (støj) og nummerér personerne i den rækkefølge, de dukker op.
    keep = [p for p in tracks.values() if p.present.sum() >= min_track_seconds * eff_fps]
    keep.sort(key=lambda p: (p.first_time_index(), -p.present.sum()))
    persons = {}
    for new_id, p in enumerate(keep, start=1):
        p.pid = new_id
        persons[new_id] = p

    duration = (total / vfps) if total else (times[-1] if times else 0.0)
    if progress:
        progress(1.0)
    return Analysis(video_path=str(path), width=width, height=height, video_fps=float(vfps),
                    duration=float(duration), times=np.array(times, np.float32), persons=persons)
