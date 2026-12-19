"""Tjekker, at hver person beholder ét nummer gennem et klip (fejlsøgning og CI).

Brug: python scripts/check_ids.py <videofil eller YouTube-link> <ud-mappe> [fps]
      python scripts/check_ids.py <videofil> <ud-mappe> --data <data.npz>   (tjek en gemt analyse)

Skriver i ud-mappen:
- rapport.txt: personer, hvornår de er i billedet, klipskift, og billeder hvor to numre
  sidder på den samme person (dubletter)
- personer.png: ansigter for hver person fordelt over klippet (én række pr. nummer), så man
  med øjnene kan se, om et nummer dækker flere personer, eller en person har flere numre
- klip.png: ét billede fra hvert klip med numrene tegnet på
- resultat.json: tallene fra rapporten
"""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kropssprog import paths, sources  # noqa: E402
import kropssprog.analysis.pipeline as pipeline  # noqa: E402
from kropssprog.analysis.identity import CutDetector  # noqa: E402

_cluster = pipeline.cluster
_debug: dict = {}


def _debug_cluster(info, *a, **kw):
    _debug["n_spor"] = len(info)
    _debug["uden_fingeraftryk"] = sum(g["desc"] is None for g in info)
    return _cluster(info, *a, **kw)


pipeline.cluster = _debug_cluster

if hasattr(pipeline, "attach_weak"):
    _attach = pipeline.attach_weak

    def _debug_attach(info, members, *a, **kw):
        import pickle
        _debug["attach"] = (info, members, a, kw)
        if _debug.get("dump"):
            with open(_debug["dump"], "wb") as f:
                pickle.dump(_debug["attach"], f)
        return _attach(info, members, *a, **kw)

    pipeline.attach_weak = _debug_attach


def head_box(p, i) -> np.ndarray:
    """Ansigtets boks ud fra konturen, ellers toppen af personboksen."""
    if p.has_face[i]:
        c = p.contour[i]
        return np.array([c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()], np.float32)
    b = p.bbox[i]
    h = (b[3] - b[1]) * 0.18
    cx = (b[0] + b[2]) / 2
    return np.array([cx - h * 0.6, b[1], cx + h * 0.6, b[1] + h], np.float32)


def same_spot(a: np.ndarray, b: np.ndarray) -> bool:
    """To hoveder samme sted: midterpunkterne ligger tættere end en halv hovedbredde."""
    ca, cb = (a[:2] + a[2:]) / 2, (b[:2] + b[2:]) / 2
    size = max(a[2] - a[0], b[2] - b[0], 1e-3)
    return float(np.linalg.norm(ca - cb)) < 0.5 * size


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def segments(mask: np.ndarray, times: np.ndarray, gap: int = 3) -> list[tuple[float, float]]:
    idx = np.flatnonzero(mask)
    out = []
    if not len(idx):
        return out
    s = p = idx[0]
    for i in idx[1:]:
        if i - p > gap:
            out.append((s, p))
            s = i
        p = i
    out.append((s, p))
    return [(round(float(times[a]), 1), round(float(times[b]), 1)) for a, b in out]


def shot_starts(video: Path, times: np.ndarray) -> list[int]:
    """Indeks i analysen, hvor et nyt klip begynder (samme detektor som analysen). Læser klippet én gang."""
    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    want = {int(round(float(t) * vfps)): i for i, t in enumerate(times)}
    det = CutDetector()
    starts = [0]
    fidx = 0
    while want:
        if not cap.grab():
            break
        i = want.pop(fidx, None)
        if i is not None:
            ok, f = cap.retrieve()
            if not ok:
                break
            f = cv2.resize(f, (320, int(320 * f.shape[0] / f.shape[1])))
            if det(f) and i > 0:
                starts.append(i)
        fidx += 1
    cap.release()
    return starts


def frame_at(cap, t: float):
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
    ok, f = cap.read()
    return f if ok else None


def load_npz(video: Path, data: Path) -> "pipeline.Analysis":
    """En analyse gemt af appen (data.npz), uden analyse.json."""
    with np.load(data, allow_pickle=False) as d:
        pids = sorted({int(k[1:].split("_")[0]) for k in d.files if k.endswith("_present")})
        persons = {}
        for pid in pids:
            kw = {n: d[f"p{pid}_{n}"] for n in
                  ("present", "bbox", "has_pose", "pose", "world", "has_face", "blend", "head", "contour")}
            persons[pid] = pipeline.PersonTrack(pid=pid, **kw)
        times = d["times"]
    cap = cv2.VideoCapture(str(video))
    vfps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return pipeline.Analysis(video_path=str(video), width=w, height=h, video_fps=vfps, duration=n / vfps,
                             times=times, persons=persons)


def main() -> int:
    src, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    _debug["dump"] = out / "sammenlaegning.pkl"
    if sources.is_url(src):
        video, title = sources.download_video(src, out / "kilde")
        print("Titel:", title)
    else:
        video = Path(src)
    if len(sys.argv) > 4 and sys.argv[3] == "--data":
        a, fid = load_npz(video, Path(sys.argv[4])), None
    else:
        fps = float(sys.argv[3]) if len(sys.argv) > 3 else 25.0
        m = paths.ensure_models()
        fid = m.get(paths.FACE_ID_MODEL)
        a = pipeline.analyze_video(video, m["pose_landmarker_full.task"], m["face_landmarker.task"], target_fps=fps,
                                   embed_model=m["mobilenet_v3_large.tflite"], face_id_model=fid,
                                   expr_model=m.get("enet_b0_8_best_vgaf.onnx"),
                                   face_check_model=m.get("blaze_face_short_range.tflite"))
        a.save(out / "analyse")   # kan indlæses igen med Analysis.load
    times = a.times
    lines = [f"Klip: {video.name}  {a.duration:.1f} s, analyseret ved {a.analysis_fps:.1f} billeder/s",
             f"Ansigtsgenkendelse: {'SFace' if fid else 'generel'}",
             f"Spor før sammenlægning: {_debug.get('n_spor')}, heraf uden fingeraftryk: {_debug.get('uden_fingeraftryk')}",
             f"Personer: {len(a.persons)}", ""]
    for pid, p in a.persons.items():
        secs = p.present.sum() / a.analysis_fps
        lines.append(f"Person {pid}: {secs:.1f} s i billedet, ansigt {p.has_face.sum() / max(p.present.sum(), 1):.0%}  "
                     f"{segments(p.present, times)[:15]}")

    # Dubletter: to numre på samme hoved i samme billede.
    dup_frames, dup_pairs = 0, Counter()
    for i in range(len(times)):
        here = [pid for pid, p in a.persons.items() if p.present[i]]
        hit = False
        for x in range(len(here)):
            for y in range(x + 1, len(here)):
                px, py = a.persons[here[x]], a.persons[here[y]]
                if same_spot(head_box(px, i), head_box(py, i)) or box_iou(px.bbox[i], py.bbox[i]) > 0.5:
                    dup_pairs[(here[x], here[y])] += 1
                    hit = True
        dup_frames += hit
    lines += ["", f"Billeder med to numre på samme person (samme hoved eller næsten samme boks): {dup_frames} af {len(times)}",
              f"  par: {dict(dup_pairs)}"]

    starts = shot_starts(video, times)
    lines += ["", f"Klipskift: {len(starts) - 1}"]
    shots = []
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else len(times)
        ids = {pid: int(p.present[s:e].sum()) for pid, p in a.persons.items() if p.present[s:e].sum()}
        shots.append({"t0": float(times[s]), "t1": float(times[e - 1]), "ids": ids})
        lines.append(f"  klip {k:2d} {times[s]:6.1f}-{times[e - 1]:6.1f} s: {ids}")
    (out / "rapport.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    # Ansigter pr. person, fordelt over klippet.
    cap = cv2.VideoCapture(str(video))
    T, cols = 72, 16
    rows = []
    for pid, p in a.persons.items():
        idx = np.flatnonzero(p.present & p.has_face)
        if not len(idx):
            idx = np.flatnonzero(p.present)
        pick = idx[np.linspace(0, len(idx) - 1, min(cols, len(idx))).astype(int)] if len(idx) else []
        row = np.full((T + 14, cols * T, 3), 255, np.uint8)
        cv2.putText(row, f"Person {pid}", (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        for c, i in enumerate(pick):
            f = frame_at(cap, times[i])
            if f is None:
                continue
            h, w = f.shape[:2]
            b = head_box(p, i)
            cx, cy = (b[0] + b[2]) / 2 * w, (b[1] + b[3]) / 2 * h
            half = max((b[2] - b[0]) * w, (b[3] - b[1]) * h) * 0.8
            x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
            x1, y1 = int(min(w, cx + half)), int(min(h, cy + half))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            crop = cv2.resize(f[y0:y1, x0:x1], (T, T - 12))
            row[14:14 + T - 12, c * T:(c + 1) * T] = crop
            cv2.putText(row, f"{times[i]:.0f}s", (c * T + 2, T + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
        rows.append(row)
    if rows:
        cv2.imwrite(str(out / "personer.png"), np.vstack(rows))

    # Ét billede midt i hvert klip med numrene på.
    tiles = []
    for s in shots[:40]:
        t = (s["t0"] + s["t1"]) / 2
        i = a.index_at(t)
        f = frame_at(cap, times[i])
        if f is None:
            continue
        h, w = f.shape[:2]
        for pid, p in a.persons.items():
            if not p.present[i]:
                continue
            b = head_box(p, i)
            x0, y0, x1, y1 = int(b[0] * w), int(b[1] * h), int(b[2] * w), int(b[3] * h)
            cv2.rectangle(f, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.putText(f, str(pid), (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(f, f"{times[i]:.1f}s", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        tiles.append(cv2.resize(f, (320, int(320 * h / w))))
    cap.release()
    if tiles:
        th = tiles[0].shape[0]
        tiles = [cv2.resize(t, (320, th)) for t in tiles]
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)])
        cv2.imwrite(str(out / "klip.png"), grid)

    (out / "resultat.json").write_text(json.dumps({
        "personer": len(a.persons), "dublet_billeder": dup_frames, "billeder": len(times),
        "klip": shots, "spor": _debug.get("n_spor"), "uden_fingeraftryk": _debug.get("uden_fingeraftryk"),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
