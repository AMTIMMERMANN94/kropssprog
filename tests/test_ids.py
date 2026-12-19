"""Hver person skal have ét nummer: dubletter i samme billede og totalbilleder uden ansigt."""
import numpy as np

from kropssprog.analysis.detector import Detection, FaceObs, PoseObs, dedupe, same_head
from kropssprog.analysis.identity import attach_weak
from kropssprog.analysis.pipeline import _merge_duplicates


def _face(box):
    box = np.array(box, np.float32)
    return FaceObs(bbox=box, blend=np.zeros(52, np.float32), head=np.zeros(3, np.float32),
                   contour=np.zeros((1, 2), np.float32), nose=(box[:2] + box[2:]) / 2)


def _pose(head_center, size=0.1):
    lm = np.zeros((33, 4), np.float32)
    lm[:, 3] = 0.9
    cx, cy = head_center
    for k in range(11):
        lm[k, :2] = (cx + (k % 3 - 1) * size / 3, cy + (k % 2) * size / 4)
    lm[11:, :2] = (cx, cy + 3 * size)
    box = np.array([cx - size, cy - size, cx + size, cy + 4 * size], np.float32)
    return PoseObs(lm=lm, world=np.zeros((33, 3), np.float32), bbox=box)


def test_same_head_detects_box_inside_box():
    assert same_head(np.array([0.4, 0.1, 0.6, 0.4]), np.array([0.45, 0.05, 0.55, 0.2]))
    assert not same_head(np.array([0.1, 0.1, 0.2, 0.2]), np.array([0.7, 0.1, 0.8, 0.2]))


def test_dedupe_merges_pose_only_and_face_only_of_same_person():
    f = _face([0.45, 0.15, 0.55, 0.3])
    p = _pose((0.5, 0.24))
    dets = [Detection(bbox=p.bbox.copy(), pose=p), Detection(bbox=f.bbox.copy(), face=f)]
    out = dedupe(dets)
    assert len(out) == 1 and out[0].face is not None and out[0].pose is not None


def test_dedupe_keeps_two_people():
    a, b = _pose((0.25, 0.3)), _pose((0.75, 0.3))
    assert len(dedupe([Detection(bbox=a.bbox, pose=a), Detection(bbox=b.bbox, pose=b)])) == 2


def test_parallel_tracks_on_same_head_are_merged():
    head = np.array([0.4, 0.1, 0.5, 0.2], np.float32)
    other = np.array([0.7, 0.1, 0.8, 0.2], np.float32)
    g1 = [(i, None, head) for i in range(0, 50)]
    g2 = [(i, None, head + 0.01) for i in range(10, 40)]     # samme hoved, fundet to gange
    g3 = [(i, None, other) for i in range(0, 50)]            # en anden person samtidig
    out = _merge_duplicates([g1, g2, g3])
    assert sorted(len(g) for g in out) == [50, 80]


def _unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def test_wide_shots_attach_to_the_right_person():
    rng = np.random.default_rng(1)
    T, R = rng.normal(size=16), rng.normal(size=16)
    hist_t, hist_r = np.zeros(64, np.float32), np.zeros(64, np.float32)
    hist_t[:4] = 0.25
    hist_r[10:14] = 0.25

    def g(frames, desc, weak, hist):
        return {"frames": set(frames), "shots": set(), "desc": desc, "weak": weak, "hist": hist}

    groups = [
        g(range(0, 50), _unit(T), _unit(T), hist_t),               # 0 nærbillede T
        g(range(50, 100), _unit(R), _unit(R), hist_r),             # 1 nærbillede R
        g(range(100, 150), None, _unit(T + 0.6 * rng.normal(size=16)), hist_t),   # 2 totalbillede, T
        g(range(100, 150), None, _unit(R + 0.6 * rng.normal(size=16)), hist_r),   # 3 totalbillede, R
        g(range(150, 200), _unit(T), _unit(T), hist_t),            # 4 nærbillede T
        g(range(200, 250), None, _unit(T + 0.6 * rng.normal(size=16)), hist_t),   # 5 totalbillede, T
        g(range(200, 250), None, _unit(R + 0.6 * rng.normal(size=16)), hist_r),   # 6 totalbillede, R
    ]
    members = [[0, 4], [1], [2], [3], [5], [6]]
    out = sorted(sorted(m) for m in attach_weak(groups, members, threshold=0.5))
    assert out == [[0, 2, 4, 5], [1, 3, 6]]


def test_unclear_wide_shot_gets_its_own_number():
    hist = np.full(64, 1 / 64, np.float32)
    v = _unit(np.ones(16))
    groups = [{"frames": set(range(0, 10)), "shots": set(), "desc": v, "weak": v, "hist": hist},
              {"frames": set(range(10, 20)), "shots": set(), "desc": v, "weak": v, "hist": hist},
              {"frames": set(range(20, 30)), "shots": set(), "desc": None, "weak": v, "hist": hist}]
    # To genkendte personer er lige gode bud: ingen tildeling.
    out = attach_weak(groups, [[0], [1], [2]])
    assert [2] in out


def test_faceless_body_on_top_of_another_face_is_removed():
    from kropssprog.analysis.pipeline import PersonTrack, _drop_faceless_overlaps
    a, b = PersonTrack.empty(1, 3), PersonTrack.empty(2, 3)
    a.present[:] = True
    a.has_face[:] = True
    a.bbox[:] = [0.3, 0.1, 0.7, 0.9]
    a.contour[:, ::2] = [0.45, 0.15]
    a.contour[:, 1::2] = [0.55, 0.35]
    b.present[:] = True
    b.bbox[:] = [0.25, 0.05, 0.75, 0.95]     # uskarp krop uden ansigt oven på person 1
    b.bbox[2] = [0.8, 0.1, 0.95, 0.9]        # i sidste billede står den et andet sted
    _drop_faceless_overlaps([a, b])
    assert a.present.all()
    assert list(b.present) == [False, False, True]


def test_upside_down_skeleton_is_rejected():
    from kropssprog.analysis.detector import plausible_pose
    good = _pose((0.5, 0.2)).lm
    assert plausible_pose(good)
    bad = good.copy()
    bad[:11, 1] += 0.5      # hovedet langt under skuldrene
    assert not plausible_pose(bad)
