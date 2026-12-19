"""Tjekker genkendelse af personer på tværs af klipskift (bruges i CI).

Laver et kunstigt interview ud fra Intels testklip (to personer, CC BY 4.0):
skiftevis nærbilleder af kvinden (K) og manden (M) og enkelte totalbilleder (W).
Kræver: python scripts/check_reid.py <head-pose-klip.mp4> [walking-klip.mp4]
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kropssprog import paths  # noqa: E402
import kropssprog.analysis.pipeline as pipeline  # noqa: E402
from kropssprog.analysis.pipeline import analyze_video  # noqa: E402

_cluster = pipeline.cluster


def _debug_cluster(info, *a, **kw):
    """Viser ligheden mellem sporene, så grænsen kan justeres."""
    for i, g in enumerate(info):
        fr = sorted(g["frames"])
        print(f"spor {i}: billeder {fr[0]}-{fr[-1]} ({len(fr)})", "fingeraftryk" if g["desc"] is not None else "-")
    for i, gi in enumerate(info):
        row = []
        for gj in info:
            row.append("  -  " if gi["desc"] is None or gj["desc"] is None else f"{float(gi['desc'] @ gj['desc']):5.2f}")
        print(f"{i:2d}", " ".join(row))
    return _cluster(info, *a, **kw)


pipeline.cluster = _debug_cluster


def make_interview(src: str, out_path: str) -> list[dict]:
    random.seed(3)
    cap = cv2.VideoCapture(src)
    fps, W, H = cap.get(5), int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    shots, t, start = [], 0.0, 2.0
    for who in ["K", "M", "K", "M", "W", "K", "M", "M", "K", "W", "M", "K", "M", "K"]:
        dur = random.uniform(2.0, 4.5)
        z, dx = random.uniform(0.9, 1.1), random.uniform(-0.03, 0.03)
        cx, cw = {"K": (0.25 + dx, 0.5 * z), "M": (0.72 + dx, 0.5 * z), "W": (0.5, 1.0)}[who]
        x0, x1 = int(max(0, cx - cw / 2) * W), int(min(1, cx + cw / 2) * W)
        y1 = int(min(1, cw) * H)
        cap.set(1, int(start * fps))
        for _ in range(int(dur * fps)):
            ok, f = cap.read()
            if not ok:
                break
            out.write(cv2.resize(f[0:y1, x0:x1], (640, 360), interpolation=cv2.INTER_AREA))
        shots.append({"who": who, "t0": t, "t1": t + dur})
        t += dur
        start += dur + random.uniform(1, 6)
    out.release()
    return shots


def ids_in(a, t0, t1):
    sel = (a.times >= t0) & (a.times < t1)
    return Counter({pid: int(p.present[sel].sum()) for pid, p in a.persons.items() if p.present[sel].sum()})


def main() -> int:
    m = paths.ensure_models()
    fid = m.get(paths.FACE_ID_MODEL)
    print("Ansigtsgenkendelse:", fid or "generel (SFace mangler)")
    kw = dict(embed_model=m["mobilenet_v3_large.tflite"], face_id_model=fid,
              face_check_model=m.get("blaze_face_short_range.tflite"))
    shots = make_interview(sys.argv[1], "/tmp/interview_test.mp4")
    a = analyze_video(Path("/tmp/interview_test.mp4"), m["pose_landmarker_full.task"], m["face_landmarker.task"], **kw)
    dom = {"K": [], "M": []}
    for s in shots:
        c = ids_in(a, s["t0"] + 0.3, s["t1"] - 0.3)
        print(s["who"], round(s["t0"], 1), dict(c))
        if s["who"] in dom and c:
            dom[s["who"]].append(c.most_common(1)[0][0])
    ok = True
    best = {}
    for who, ids in dom.items():
        pid, n = Counter(ids).most_common(1)[0]
        best[who] = pid
        print(f"{who}: person {pid} i {n} af {len(ids)} nærbilleder")
        ok &= n >= 0.8 * len(ids)
    ok &= best["K"] != best["M"]
    if len(sys.argv) > 2:
        b = analyze_video(Path(sys.argv[2]), m["pose_landmarker_full.task"], m["face_landmarker.task"], **kw)
        early, late = ids_in(b, 5, 15), ids_in(b, 63, 68)
        print("Gående klip:", len(b.persons), "personer; tidligt", dict(early), "sent", dict(late))
        if early and late:
            ok &= early.most_common(1)[0][0] != late.most_common(1)[0][0]
    print("OK" if ok else "FEJL: genkendelsen ramte forkert")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
