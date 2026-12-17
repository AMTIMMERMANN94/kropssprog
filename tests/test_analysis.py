import os
from pathlib import Path

import numpy as np
import pytest

from kropssprog.analysis.detector import BS_INDEX
from kropssprog.analysis.features import compute_signals, detect_events
from kropssprog.analysis.pipeline import Analysis, PersonTrack
from kropssprog.analysis.summary import describe_rules, summarize
from kropssprog.analysis.tracker import Tracker

FPS = 15.0


def _person(n=300):
    """Syntetisk person: står frontalt, krydser armene i 4-8 s og smiler med øjnene i 10-12 s."""
    p = PersonTrack.empty(1, n)
    p.present[:] = True
    p.bbox[:] = [0.3, 0.1, 0.7, 0.9]
    p.has_pose[:] = True
    lm = np.zeros((33, 4), np.float32)
    lm[:, 3] = 0.9
    pts = {0: (0.5, 0.2), 7: (0.47, 0.2), 8: (0.53, 0.2), 9: (0.49, 0.23), 10: (0.51, 0.23),
           11: (0.42, 0.3), 12: (0.58, 0.3), 13: (0.40, 0.45), 14: (0.60, 0.45),
           15: (0.38, 0.6), 16: (0.62, 0.6), 19: (0.38, 0.62), 20: (0.62, 0.62),
           23: (0.45, 0.7), 24: (0.55, 0.7)}
    for k, (x, y) in pts.items():
        lm[k, :2] = (x, y)
    p.pose[:] = lm
    world = np.zeros((33, 3), np.float32)
    world[11] = (0.2, -0.5, 0)
    world[12] = (-0.2, -0.5, 0)
    world[23] = (0.1, 0, 0)
    world[24] = (-0.1, 0, 0)
    p.world[:] = world
    t = np.arange(n) / FPS
    crossed = (t >= 4) & (t < 8)
    p.pose[crossed, 15, :2] = (0.58, 0.46)  # venstre håndled ved højre albue
    p.pose[crossed, 16, :2] = (0.42, 0.46)
    p.pose[crossed, 19, :2] = (0.58, 0.46)
    p.pose[crossed, 20, :2] = (0.42, 0.46)
    p.has_face[:] = True
    p.blend[:] = 0.02
    smile = (t >= 10) & (t < 12)
    for k in ("mouthSmileLeft", "mouthSmileRight"):
        p.blend[smile, BS_INDEX[k]] = 0.7
    for k in ("cheekSquintLeft", "cheekSquintRight"):
        p.blend[smile, BS_INDEX[k]] = 0.4
    p.head[:] = (0.0, 0.0, 0.0)
    return p, t.astype(np.float32)


def test_signals_and_events():
    p, t = _person()
    sig = compute_signals(p, t, 16 / 9)
    assert np.nanmean(sig["arme_krydset"][(t >= 4.5) & (t < 7.5)]) > 0.9
    assert np.nanmean(sig["arme_krydset"][t < 3.5]) == 0
    ev = detect_events(sig)
    kinds = {e.kind for e in ev}
    assert "lukket_holdning" in kinds
    smiles = [e for e in ev if e.kind == "smil"]
    assert len(smiles) == 1 and "Duchenne" in smiles[0].text
    s = summarize(sig, ev, 0, 20)
    assert s["krop"]["andel_tid_arme_krydset"]["interval"] > 0.15
    text = describe_rules(s)
    assert "Armene er krydset" in text and "smil" in text


def test_interval_outside_person():
    p, t = _person()
    p.present[:150] = False
    p.has_pose[:150] = False
    p.has_face[:150] = False
    sig = compute_signals(p, t, 16 / 9)
    s = summarize(sig, detect_events(sig), 0, 5)
    assert s["dækning"]["person_målt_pct"] == 0


def test_tracker_keeps_ids():
    tr = Tracker(max_gap_frames=5)
    a = np.array([0.1, 0.1, 0.2, 0.2], np.float32)
    b = np.array([0.6, 0.1, 0.7, 0.2], np.float32)
    ids0 = tr.update(0, [a, b])
    ids1 = tr.update(1, [b + 0.005, a + 0.005])
    assert ids1 == ids0[::-1]
    ids2 = tr.update(4, [a + 0.01])  # kort udfald
    assert ids2 == [ids0[0]]


def test_save_load_roundtrip(tmp_path):
    p, t = _person(50)
    a = Analysis(video_path="x.mp4", width=1280, height=720, video_fps=30, duration=50 / FPS,
                 times=t, persons={1: p}, meta={"kategori": "interview", "kontekst": "æøå"})
    a.save(tmp_path)
    b = Analysis.load(tmp_path)
    assert b.meta["kontekst"] == "æøå"
    np.testing.assert_allclose(b.persons[1].blend, p.blend)
    assert b.index_at(1.0) == 15


@pytest.mark.skipif(not os.environ.get("KROPSSPROG_TESTVIDEO"), reason="sæt KROPSSPROG_TESTVIDEO for at køre på en rigtig video")
def test_real_video():
    from kropssprog import paths
    from kropssprog.analysis.pipeline import analyze_video

    m = paths.ensure_models()
    a = analyze_video(Path(os.environ["KROPSSPROG_TESTVIDEO"]), m["pose_landmarker_full.task"], m["face_landmarker.task"])
    assert a.persons


def test_identity_cluster_joins_same_person_across_shots():
    import numpy as np
    from kropssprog.analysis.identity import cluster
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=128), rng.normal(size=128)

    def d(v):
        v = v + rng.normal(scale=0.3, size=128)
        return v / np.linalg.norm(v)

    groups = [
        {"frames": set(range(0, 10)), "shots": {0}, "desc": d(a)},
        {"frames": set(range(10, 20)), "shots": {1}, "desc": d(b)},
        {"frames": set(range(20, 30)), "shots": {2}, "desc": d(a)},
        {"frames": set(range(20, 30)), "shots": {2}, "desc": d(a)},   # samtidig: anden person
        {"frames": set(range(30, 40)), "shots": {3}, "desc": None},
    ]
    res = sorted(sorted(m) for m in cluster(groups, 0.6))
    assert [0, 2] in res or [0, 3] in res
    assert [1] in res and [4] in res
    assert not any({2, 3} <= set(m) for m in res)


def test_identity_cluster_duplicate_detection_merges_only_when_very_similar():
    import numpy as np
    from kropssprog.analysis.identity import cluster
    v = np.zeros(8); v[0] = 1
    w = np.zeros(8); w[1] = 1
    same = [{"frames": set(range(10)), "shots": {0}, "desc": v},
            {"frames": set(range(10)), "shots": {0}, "desc": v}]
    assert len(cluster(same, 0.5, duplicate=0.9)) == 1
    assert len(cluster(same, 0.5)) == 2
    diff = [{"frames": set(range(10)), "shots": {0}, "desc": v},
            {"frames": set(range(10)), "shots": {0}, "desc": w}]
    assert len(cluster(diff, 0.5, duplicate=0.9)) == 2
