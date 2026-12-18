"""Omsætter rå målinger til tolkbare signaler pr. billede: kropsholdning, gestik, FACS-lignende
action units, følelseskomposit, blink, blikretning og hovedbevægelser."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .detector import BS_INDEX
from .expression import CLASSES as EXPR_CLASSES
from .pipeline import PersonTrack

# FACS action units tilnærmet med MediaPipes blendshapes. (navn, beskrivelse, blendshapes)
ACTION_UNITS: list[tuple[str, str, tuple[str, ...]]] = [
    ("AU1", "indre øjenbryn løftet", ("browInnerUp",)),
    ("AU2", "ydre øjenbryn løftet", ("browOuterUpLeft", "browOuterUpRight")),
    ("AU4", "øjenbryn sænket/rynket", ("browDownLeft", "browDownRight")),
    ("AU5", "øvre øjenlåg løftet (vidt åbne øjne)", ("eyeWideLeft", "eyeWideRight")),
    ("AU6", "kinder løftet", ("cheekSquintLeft", "cheekSquintRight")),
    ("AU7", "øjenlåg strammet (knibne øjne)", ("eyeSquintLeft", "eyeSquintRight")),
    ("AU9", "næse rynket", ("noseSneerLeft", "noseSneerRight")),
    ("AU10", "overlæbe løftet", ("mouthUpperUpLeft", "mouthUpperUpRight")),
    ("AU12", "mundvige trukket op (smil)", ("mouthSmileLeft", "mouthSmileRight")),
    ("AU14", "smilehuller (mundvige strammet ind)", ("mouthDimpleLeft", "mouthDimpleRight")),
    ("AU15", "mundvige trukket ned", ("mouthFrownLeft", "mouthFrownRight")),
    ("AU17", "hage løftet", ("mouthShrugLower",)),
    ("AU18", "læber spidset", ("mouthPucker",)),
    ("AU20", "læber strakt ud til siden", ("mouthStretchLeft", "mouthStretchRight")),
    ("AU24", "læber presset sammen", ("mouthPressLeft", "mouthPressRight")),
    ("AU26", "kæbe sænket (mund åben)", ("jawOpen",)),
    ("AU28", "læber suget ind", ("mouthRollLower", "mouthRollUpper")),
]
AU_DESC = {a: d for a, d, _ in ACTION_UNITS}

# Klassiske EMFACS-kombinationer. Værdierne er relative og skal læses mod personens egen baseline.
EMOTIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "glæde": ("AU6 + AU12", ("AU6", "AU12", "AU12")),
    "overraskelse": ("AU1 + AU2 + AU5 + AU26", ("AU1", "AU2", "AU5", "AU26")),
    "frygt": ("AU1 + AU4 + AU5 + AU20", ("AU1", "AU4", "AU5", "AU20")),
    "vrede": ("AU4 + AU7 + AU24", ("AU4", "AU7", "AU24")),
    "afsky": ("AU9 + AU10", ("AU9", "AU10")),
    "tristhed": ("AU1 + AU4 + AU15", ("AU1", "AU4", "AU15")),
    "foragt": ("ensidigt AU12/AU14", ()),
}

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_EAR, R_EAR, NOSE = 23, 24, 7, 8, 0
L_IDX, R_IDX, MOUTH_L, MOUTH_R = 19, 20, 9, 10
VIS = 0.5


@dataclass
class Signals:
    t: np.ndarray
    fps: float
    series: dict[str, np.ndarray]

    def __getitem__(self, k: str) -> np.ndarray:
        return self.series[k]


def _bs(blend: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    return np.mean([blend[:, BS_INDEX[n]] for n in names], axis=0)


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x
    out = x.copy()
    valid = ~np.isnan(x)
    xs = np.where(valid, x, 0.0)
    w = np.ones(k)
    num = np.convolve(xs, w, mode="same")
    den = np.convolve(valid.astype(float), w, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den == 0] = np.nan
    return out


def compute_signals(p: PersonTrack, times: np.ndarray, aspect: float) -> Signals:
    n = len(times)
    fps = float(1.0 / np.median(np.diff(times))) if n > 1 else 1.0
    S: dict[str, np.ndarray] = {}
    nan = lambda: np.full(n, np.nan, np.float32)  # noqa: E731

    # ---------------- krop ----------------
    lm = p.pose.copy()
    lm[..., 0] *= aspect  # samme skala på x og y
    vis = lm[..., 3]
    xy = lm[..., :2]
    ok_sh = p.has_pose & (vis[:, L_SH] > VIS) & (vis[:, R_SH] > VIS)
    sw = np.where(ok_sh, np.linalg.norm(xy[:, L_SH] - xy[:, R_SH], axis=1), np.nan)
    sw = np.where(sw > 1e-3, sw, np.nan)
    sh_mid = (xy[:, L_SH] + xy[:, R_SH]) / 2

    def d(a, b):
        return np.linalg.norm(xy[:, a] - xy[:, b], axis=1) / sw

    def v(i):
        return vis[:, i] > VIS

    # Hånd ved ansigt / mund
    hand_face = np.zeros(n, np.float32)
    for hand in (L_WR, R_WR, L_IDX, R_IDX):
        for face_pt in (NOSE, MOUTH_L, MOUTH_R):
            close = v(hand) & (d(hand, face_pt) < 0.5)
            hand_face = np.maximum(hand_face, close.astype(np.float32))
    S["hånd_ved_ansigt"] = np.where(ok_sh, hand_face, np.nan)

    # Krydsede arme
    both_arms = v(L_WR) & v(R_WR) & v(L_EL) & v(R_EL)
    hug = (d(L_WR, R_EL) < 0.6) & (d(R_WR, L_EL) < 0.6)
    crossed_x = ((xy[:, L_WR, 0] - xy[:, R_WR, 0]) * (xy[:, L_SH, 0] - xy[:, R_SH, 0])) < 0
    chest = ((xy[:, L_WR, 1] - sh_mid[:, 1]) / sw > 0.2) & ((xy[:, R_WR, 1] - sh_mid[:, 1]) / sw < 1.8)
    near_torso = (np.abs(xy[:, L_WR, 0] - sh_mid[:, 0]) / sw < 0.7) & (np.abs(xy[:, R_WR, 0] - sh_mid[:, 0]) / sw < 0.7)
    arms = (hug | (crossed_x & chest & near_torso)) & both_arms
    S["arme_krydset"] = np.where(ok_sh, arms.astype(np.float32), np.nan)

    S["hænder_synlige"] = np.where(p.has_pose, (v(L_WR).astype(float) + v(R_WR).astype(float)) / 2, np.nan)
    S["armåbenhed"] = np.where(ok_sh & v(L_WR) & v(R_WR), d(L_WR, R_WR), np.nan)
    raised = (v(L_WR) & (xy[:, L_WR, 1] < sh_mid[:, 1])) | (v(R_WR) & (xy[:, R_WR, 1] < sh_mid[:, 1]))
    S["hænder_over_skuldre"] = np.where(ok_sh, raised.astype(np.float32), np.nan)

    # Skuldre: afstand ører-skuldre i forhold til skulderbredde (lav = skuldre trukket op)
    ears_ok = v(L_EAR) & v(R_EAR)
    ear_mid_y = (xy[:, L_EAR, 1] + xy[:, R_EAR, 1]) / 2
    S["hals_skulder"] = np.where(ok_sh & ears_ok, (sh_mid[:, 1] - ear_mid_y) / sw, np.nan)
    S["skulderhældning"] = np.where(ok_sh, np.degrees(np.arctan2(xy[:, L_SH, 1] - xy[:, R_SH, 1],
                                                                  np.abs(xy[:, L_SH, 0] - xy[:, R_SH, 0]) + 1e-6)), np.nan)

    # Læn og rotation (3D, meter, centreret i hofterne)
    w = p.world
    hips_ok = ok_sh & v(L_HIP) & v(R_HIP)
    sh_w = (w[:, L_SH] + w[:, R_SH]) / 2
    hip_w = (w[:, L_HIP] + w[:, R_HIP]) / 2
    torso = sh_w - hip_w
    tl = np.linalg.norm(torso, axis=1) + 1e-6
    S["læn_mod_kamera"] = np.where(hips_ok, (-torso[:, 2]) / tl, np.nan)  # + = overkrop mod kameraet
    S["sidehældning"] = np.where(hips_ok, np.degrees(np.arctan2(torso[:, 0], -torso[:, 1])), np.nan)
    shv = w[:, L_SH] - w[:, R_SH]
    S["kropsrotation"] = np.where(ok_sh, np.degrees(np.arctan2(shv[:, 2], np.abs(shv[:, 0]) + 1e-6)), np.nan)

    # Bevægelse (pr. sekund, i skulderbredder)
    def speed(idx):
        pts = xy[:, idx]
        ok = vis[:, idx] > VIS
        dv = np.full(n, np.nan)
        if n > 1:
            diff = np.linalg.norm(pts[1:] - pts[:-1], axis=-1)
            okk = ok[1:] & ok[:-1]
            diff = np.where(okk, diff, np.nan)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                m = np.nanmean(diff, axis=1) if diff.ndim > 1 else diff
            dv[1:] = m * fps / sw[1:]
        return dv

    with np.errstate(all="ignore"):
        S["håndbevægelse"] = _smooth(speed([L_WR, R_WR]), max(1, int(fps * 0.3))).astype(np.float32)
        S["kropsbevægelse"] = _smooth(speed([NOSE, L_SH, R_SH, L_EL, R_EL]), max(1, int(fps * 0.3))).astype(np.float32)

    # ---------------- ansigt ----------------
    f = p.has_face
    b = p.blend
    for au, _desc, names in ACTION_UNITS:
        S[au] = np.where(f, _bs(b, names), np.nan).astype(np.float32)
    smile_l = b[:, BS_INDEX["mouthSmileLeft"]]
    smile_r = b[:, BS_INDEX["mouthSmileRight"]]
    dimple = np.abs(b[:, BS_INDEX["mouthDimpleLeft"]] - b[:, BS_INDEX["mouthDimpleRight"]])
    S["smil_asymmetri"] = np.where(f, np.abs(smile_l - smile_r), np.nan).astype(np.float32)
    for emo, (_label, aus) in EMOTIONS.items():
        if emo == "foragt":
            val = np.abs(smile_l - smile_r) + dimple
        else:
            val = np.mean([S[a] for a in aus], axis=0)
        S["emo_" + emo] = np.where(f, val, np.nan).astype(np.float32)

    blink = np.maximum(b[:, BS_INDEX["eyeBlinkLeft"]], b[:, BS_INDEX["eyeBlinkRight"]])
    S["blink"] = np.where(f, blink, np.nan).astype(np.float32)
    look_side = (b[:, BS_INDEX["eyeLookOutLeft"]] + b[:, BS_INDEX["eyeLookInRight"]]
                 - b[:, BS_INDEX["eyeLookInLeft"]] - b[:, BS_INDEX["eyeLookOutRight"]]) / 2
    look_down = (b[:, BS_INDEX["eyeLookDownLeft"]] + b[:, BS_INDEX["eyeLookDownRight"]]
                 - b[:, BS_INDEX["eyeLookUpLeft"]] - b[:, BS_INDEX["eyeLookUpRight"]]) / 2
    S["blik_side"] = np.where(f, look_side, np.nan).astype(np.float32)
    S["blik_ned"] = np.where(f, look_down, np.nan).astype(np.float32)
    S["hoved_drej_absolut"] = np.where(f, p.head[:, 0], np.nan).astype(np.float32)
    S["hoved_bøj"] = np.where(f, p.head[:, 1], np.nan).astype(np.float32)
    S["hoved_hæld"] = np.where(f, p.head[:, 2], np.nan).astype(np.float32)
    # "Væk" måles i forhold til personens egen typiske retning i klippet, fordi kameravinkel og
    # placering i billedet flytter de absolutte værdier.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yaw0 = np.nanmedian(np.where(f, p.head[:, 0], np.nan)) if f.any() else 0.0
        look0 = np.nanmedian(np.where(f, look_side, np.nan)) if f.any() else 0.0
    away = (np.abs(p.head[:, 0] - yaw0) > 0.3) | (np.abs(look_side - look0) > 0.35)
    S["hoved_drej"] = np.where(f, p.head[:, 0] - yaw0, np.nan).astype(np.float32)
    S["kigger_væk"] = np.where(f, away.astype(np.float32), np.nan)

    # Udtryk fra den trænede ansigtsmodel (hvis analysen har dem).
    if getattr(p, "expr", None) is not None and np.isfinite(p.expr).any():
        for k, name in enumerate(EXPR_CLASSES):
            S["model_" + name] = p.expr[:, k].astype(np.float32)

    return Signals(t=times, fps=fps, series=S)


# ------------------------------------------------------------------ hændelser
@dataclass
class Event:
    t0: float
    t1: float
    kind: str
    text: str
    strength: float = 0.0


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Sammenhængende forløb hvor mask er sand: [(start, slut_inkl), ...]."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    dm = np.diff(m.astype(int))
    starts = np.flatnonzero(dm == 1)
    ends = np.flatnonzero(dm == -1) - 1
    return list(zip(starts, ends))


def _fill_short_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    out = mask.copy()
    for s, e in _runs(~mask):
        if s > 0 and e < len(mask) - 1 and e - s + 1 <= max_gap:
            out[s:e + 1] = True
    return out


# Muskler (FACS), der typisk følger med hvert udtryk; bruges som støtte for modellens udslag.
MODEL_SUPPORT = {"vrede": ("AU4", "AU7", "AU24"), "foragt": ("AU14", "AU12"), "afsky": ("AU9", "AU10"),
                 "frygt": ("AU1", "AU4", "AU5", "AU20"), "glæde": ("AU6", "AU12"),
                 "tristhed": ("AU1", "AU4", "AU15"), "overraskelse": ("AU1", "AU2", "AU5", "AU26")}


def _model_micro_expressions(S, t, fps, blinking, au_delta) -> list:
    """Mikroudtryk ud fra den trænede ansigtsmodel: et udtryk, der kortvarigt (højst ½ s) springer
    markant op over personens lokale niveau og falder igen. Styrkes, når musklerne bevæger sig med."""
    ev = []
    win = max(3, int(fps * 2))
    for emo, aus in MODEL_SUPPORT.items():
        x = S.get("model_" + emo)
        if x is None or np.all(np.isnan(x)):
            continue
        x = x.astype(float)
        base = _rolling_median(x, win)
        delta = np.nan_to_num(x - base, nan=0)
        mask = (delta > 0.25) & (np.nan_to_num(x, nan=0) > 0.35) & ~blinking
        for s, e in _runs(mask):
            dur = t[e] - t[s] + 1 / fps
            if dur > 0.5:
                continue
            # Udtrykket skal falde igen bagefter (ellers er det starten på et længere udtryk).
            after = x[e + 1:e + 1 + max(2, int(fps * 0.4))]
            if len(after) and np.nanmin(after) > base[e] + 0.6 * delta[e]:
                continue
            support = []
            for a in aus:
                if a not in au_delta and a in S:
                    xa = S[a].astype(float)
                    au_delta[a] = np.nan_to_num(xa - _rolling_median(xa, max(3, int(fps * 3))), nan=0)
                if a in au_delta and np.max(au_delta[a][s:e + 1]) > 0.08:
                    support.append(a)
            peak = float(np.nanmax(x[s:e + 1]))
            single = e == s
            if single and not support:
                continue    # et enkelt billede uden muskelstøtte er for usikkert
            txt = f"muligt mikroudtryk: {emo} ({dur * 1000:.0f} ms, model {peak:.0%}"
            txt += (", " + "+".join(support) + ")") if support else ")"
            ev.append(Event(float(t[s]), float(t[s] + dur), "mikroudtryk", txt, peak + 0.1 * len(support)))
    return ev


def detect_events(sig: Signals) -> list[Event]:
    t, fps, S = sig.t, sig.fps, sig.series
    ev: list[Event] = []
    gap = max(1, int(fps * 0.3))

    def state_events(key, kind, text, min_s):
        x = S[key]
        mask = _fill_short_gaps(np.nan_to_num(x, nan=0) > 0.5, gap)
        for s, e in _runs(mask):
            dur = t[e] - t[s] + 1 / fps
            if dur >= min_s:
                ev.append(Event(float(t[s]), float(t[e] + 1 / fps), kind, text))

    state_events("hånd_ved_ansigt", "selvberøring", "hånd ved ansigt/mund", 0.4)
    state_events("arme_krydset", "lukket_holdning", "arme krydset", 1.0)
    state_events("kigger_væk", "blik", "kigger væk fra kameraet/samtalepartneren", 1.0)

    # Blink
    bl = np.nan_to_num(S["blink"], nan=0) > 0.5
    for s, e in _runs(bl):
        if t[e] - t[s] < 0.6:
            ev.append(Event(float(t[s]), float(t[e] + 1 / fps), "blink", "blink"))

    # Smil, med skelnen mellem "ægte" (Duchenne: AU6+AU12) og socialt smil (kun AU12)
    au12 = np.nan_to_num(S["AU12"], nan=0)
    au6 = np.nan_to_num(S["AU6"], nan=0)
    au7 = np.nan_to_num(S["AU7"], nan=0)
    for s, e in _runs(_fill_short_gaps(au12 > 0.35, gap)):
        if t[e] - t[s] + 1 / fps < 0.25:
            continue
        seg = slice(s, e + 1)
        duch = (au6[seg].max() > 0.2) or (au7[seg].max() > 0.4)
        asym = float(np.nanmean(S["smil_asymmetri"][seg]))
        txt = "smil med øjnene (Duchenne, AU6+AU12)" if duch else "smil uden øjenmuskler (socialt smil, kun AU12)"
        if asym > 0.2:
            txt += ", skævt/ensidigt"
        ev.append(Event(float(t[s]), float(t[e] + 1 / fps), "smil", txt, float(au12[seg].max())))

    has_model = "model_neutral" in S
    # Mikroudtryk: kort udsving (< 0,5 s) i en følelseskomposit over personens lokale niveau.
    # Blink giver falske udslag i øjenmusklerne, så billeder omkring et blink springes over,
    # og ved sammensatte udtryk skal mindst to af musklerne bevæge sig samtidig.
    win = max(3, int(fps * 3))
    blinking = np.nan_to_num(S["blink"], nan=0) > 0.35
    blinking = blinking | np.roll(blinking, 1) | np.roll(blinking, -1)
    au_delta = {}
    for emo in EMOTIONS:
        x = S["emo_" + emo].astype(float)
        if np.all(np.isnan(x)):
            continue
        aus = sorted(set(EMOTIONS[emo][1]))
        for a in aus:
            if a not in au_delta:
                xa = S[a].astype(float)
                au_delta[a] = np.nan_to_num(xa - _rolling_median(xa, win), nan=0)
        base = _rolling_median(x, win)
        delta = x - base
        thr = 0.12 if emo != "foragt" else 0.18
        mask = (np.nan_to_num(delta, nan=0) > thr) & ~blinking
        if len(aus) >= 2:
            active = np.sum([au_delta[a] > 0.1 for a in aus], axis=0)
            mask &= active >= 2
        if has_model:
            continue    # den trænede model bruges i stedet (se nedenfor)
        for s, e in _runs(mask):
            dur = t[e] - t[s] + 1 / fps
            peak = float(np.nanmax(delta[s:e + 1]))
            if dur <= 0.5 and (e > s or peak > thr * 1.7):
                ev.append(Event(float(t[s]), float(t[s] + dur), "mikroudtryk",
                                f"muligt mikroudtryk: {emo}", peak))

    if has_model:
        ev += _model_micro_expressions(S, t, fps, blinking, au_delta)

    # Nik og hovedrysten: hurtige frem-og-tilbage bevægelser
    for key, kind, text, amp in (("hoved_bøj", "nik", "nikker", 0.035), ("hoved_drej", "ryst", "ryster på hovedet", 0.12)):
        x = _smooth(S[key].astype(float), max(1, int(fps * 0.15)))
        ext = _extrema(x, amp)
        i = 0
        while i < len(ext) - 2:
            a, b2, c = ext[i], ext[i + 1], ext[i + 2]
            if t[c] - t[a] <= 1.4:
                j = i + 2
                while j + 1 < len(ext) and t[ext[j + 1]] - t[ext[j]] <= 0.7 and t[ext[j + 1]] - t[a] <= 4.0:
                    j += 1
                ev.append(Event(float(t[a]), float(t[ext[j]]), kind, text))
                i = j + 1
            else:
                i += 1

    ev.sort(key=lambda e: e.t0)
    return ev


def _rolling_median(x: np.ndarray, win: int) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan)
    half = win // 2
    for i in range(0, n, max(1, win // 6)):
        seg = x[max(0, i - half): i + half + 1]
        if np.any(~np.isnan(seg)):
            out[i: i + max(1, win // 6)] = np.nanmedian(seg)
    return out


def _extrema(x: np.ndarray, amp: float) -> list[int]:
    """Skiftende lokale maksima/minima med mindst `amp` udsving imellem."""
    idx = np.flatnonzero(~np.isnan(x))
    if len(idx) < 3:
        return []
    out = [idx[0]]
    direction = 0
    for i in idx[1:]:
        last = out[-1]
        if direction >= 0 and x[i] > x[last]:
            if direction == 0 and x[i] - x[last] >= amp:
                direction = 1
            if direction == 1:
                out[-1] = i
                continue
        if direction <= 0 and x[i] < x[last]:
            if direction == 0 and x[last] - x[i] >= amp:
                direction = -1
            if direction == -1:
                out[-1] = i
                continue
        if direction == 1 and x[last] - x[i] >= amp:
            out.append(i)
            direction = -1
        elif direction == -1 and x[i] - x[last] >= amp:
            out.append(i)
            direction = 1
    return out[1:] if len(out) > 1 else []
