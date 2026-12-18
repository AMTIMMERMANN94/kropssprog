"""Troværdighedsanalyse: finder steder i klippet, der er værd at undersøge nærmere.

Der findes ikke ét tegn på løgn. Forskningen peger på, at man bedst kan sige noget,
når flere kanaler (ord, stemme, ansigt og krop) afviger fra personens eget normale niveau
på samme tidspunkt, eller når ord og krop siger hvert sit. Det kan skyldes løgn, men også
nervøsitet, ubehag, at spørgsmålet er svært, eller at personen tænker sig om.

Modulet finder derfor "hotspots": tidspunkter, hvor flere kanaler afviger samtidig, og
modsætninger mellem ord og krop. Det afgør ikke, om nogen lyver.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .features import Event, Signals
from .summary import fmt_t

# ---------------------------------------------------------------- ordlister (dansk + engelsk)
VERBAL_MARKERS: dict[str, tuple[str, ...]] = {
    "forsikring om ærlighed": (
        "ærligt talt", "helt ærligt", "for at være ærlig", "jeg sværger", "tro mig", "det lover jeg",
        "honestly", "to be honest", "to tell you the truth", "trust me", "i swear", "believe me", "frankly",
    ),
    "forbehold og usikkerhed": (
        "så vidt jeg husker", "så vidt jeg ved", "jeg kan ikke huske", "kan ikke huske", "ikke hvad jeg kan huske",
        "jeg tror nok", "sådan set", "på en måde", "mere eller mindre",
        "as far as i know", "as far as i remember", "i don't recall", "i don't remember", "i can't recall",
        "to the best of my knowledge", "kind of", "sort of", "i guess",
    ),
    "benægtelse": (
        "jeg har ikke", "jeg gjorde ikke", "jeg har aldrig", "det har jeg ikke", "det gjorde jeg ikke",
        "i did not", "i didn't", "i never", "i have never", "i would never", "i wasn't",
    ),
    "afstand i sproget": (
        "den kvinde", "den mand", "den person", "that woman", "that man", "that person", "those people",
    ),
}
FILLERS = ("øh", "øhm", "øhh", "hmm", "æh", "um", "uh", "uhm", "erm", "er,")
YES = ("ja", "jo", "jep", "yes", "yeah", "yep", "sure", "correct", "rigtigt", "præcis")
NO = ("nej", "nope", "no", "never", "aldrig", "ikke", "not")

# Hvor langt fra personens normale niveau (robust z-værdi) før en måling tæller som afvigelse.
Z_FACE = 2.0
Z_MOVE = 2.0
WINDOW = 1.5      # sekunder til hver side, når kanaler skal falde sammen i tid


@dataclass
class Cue:
    t0: float
    t1: float
    channel: str      # ansigt, krop, blik, stemme, ord, modsætning
    text: str


@dataclass
class CredibilityResult:
    cues: list[Cue] = field(default_factory=list)
    hotspots: list[dict] = field(default_factory=list)


def _robust_z(x: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(x)
        mad = np.nanmedian(np.abs(x - med)) * 1.4826
    if not np.isfinite(med):
        return np.full_like(x, np.nan, dtype=np.float32)
    spread = max(float(mad), float(np.nanstd(x)) * 0.5, 1e-3)
    return ((x - med) / spread).astype(np.float32)


def _runs(mask: np.ndarray, t: np.ndarray, min_s: float, fps: float) -> list[tuple[float, float]]:
    out = []
    m = np.asarray(mask, bool)
    if not m.any():
        return out
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1):
        if (e - s + 1) / fps >= min_s:
            out.append((float(t[s]), float(t[e] + 1 / fps)))
    return out


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x
    valid = ~np.isnan(x)
    num = np.convolve(np.where(valid, x, 0.0), np.ones(k), mode="same")
    den = np.convolve(valid.astype(float), np.ones(k), mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den == 0] = np.nan
    return out


def _has_word(text: str, words: tuple[str, ...]) -> Optional[str]:
    low = " " + re.sub(r"[^\wæøåÆØÅ' ]", " ", text.lower()) + " "
    for w in words:
        if f" {w} " in low:
            return w
    return None


def _phrases(text: str, phrases: tuple[str, ...]) -> list[str]:
    low = " " + re.sub(r"\s+", " ", text.lower().replace(",", " ").replace(".", " ")) + " "
    return [p for p in phrases if f" {p} " in low]


# ---------------------------------------------------------------- kanaler
def face_cues(sig: Signals) -> list[Cue]:
    t, fps = sig.t, sig.fps
    k = max(1, int(fps * 0.4))
    cues = []
    for key, label in (("AU24", "læberne presses sammen (AU24)"),
                       ("AU15", "mundvigene trækkes ned (AU15)"),
                       ("AU4", "øjenbrynene sænkes (AU4)"),
                       ("AU20", "læberne strækkes ud (AU20, ses ved frygt/ubehag)"),
                       ("emo_foragt", "skævt/ensidigt smil")):
        if key not in sig.series:
            continue
        z = _robust_z(_smooth(sig[key].astype(float), k))
        for a, b in _runs(np.nan_to_num(z) > Z_FACE, t, 0.2, fps):
            cues.append(Cue(a, b, "ansigt", label))
    return cues


def body_cues(sig: Signals, speaking: np.ndarray) -> list[Cue]:
    t, fps = sig.t, sig.fps
    cues = []
    if "håndbevægelse" in sig.series and "kropsbevægelse" in sig.series:
        mv = np.nansum([sig["håndbevægelse"], sig["kropsbevægelse"]], axis=0)
        mv[np.isnan(sig["håndbevægelse"]) & np.isnan(sig["kropsbevægelse"])] = np.nan
        z = _robust_z(_smooth(mv.astype(float), max(1, int(fps * 2))))
        for a, b in _runs(np.nan_to_num(z) > Z_MOVE, t, 0.5, fps):
            cues.append(Cue(a, b, "krop", "pludselig uro i kroppen"))
        # Frysning: markant mindre bevægelse end normalt, mens personen taler.
        for a, b in _runs((np.nan_to_num(z, nan=0) < -1.2) & speaking, t, 1.5, fps):
            cues.append(Cue(a, b, "krop", "kroppen 'fryser' (meget mindre bevægelse end normalt) mens personen taler"))
    return cues


def event_cues(events: list[Event], duration: float, fps: float) -> list[Cue]:
    cues = []
    blinks = [e.t0 for e in events if e.kind == "blink"]
    base_rate = len(blinks) / max(duration, 1.0)          # blink pr. sekund i hele klippet
    for e in events:
        if e.kind == "selvberøring":
            cues.append(Cue(e.t0, e.t1, "krop", e.text))
        elif e.kind == "lukket_holdning":
            cues.append(Cue(e.t0, e.t1, "krop", e.text))
        elif e.kind == "blik":
            cues.append(Cue(e.t0, e.t1, "blik", e.text))
        elif e.kind == "mikroudtryk":
            cues.append(Cue(e.t0, e.t1, "ansigt", e.text))
    # Blinkbyger: mindst 3 blink på 3 sekunder og over dobbelt så hyppigt som normalt.
    blinks = np.array(sorted(blinks))
    i = 0
    while i < len(blinks):
        j = np.searchsorted(blinks, blinks[i] + 3.0)
        n = j - i
        if n >= 3 and n / 3.0 > 2 * base_rate:
            cues.append(Cue(float(blinks[i]), float(blinks[j - 1]) + 0.3, "blik", f"blinkbyge ({n} blink på 3 s)"))
            i = j
        else:
            i += 1
    return cues


def speech_cues(audio, pid: int, events: list[Event]) -> list[Cue]:
    if audio is None or not getattr(audio, "segments", None):
        return []
    segs = sorted(audio.segments, key=lambda s: s.start)
    own = [s for s in segs if s.speaker == pid]
    cues: list[Cue] = []
    if not own:
        return cues

    def z_of(vals):
        arr = np.array([np.nan if v is None else v for v in vals], float)
        return _robust_z(arr) if np.isfinite(arr).sum() >= 3 else np.full(len(arr), np.nan)

    zp = z_of([s.pitch_hz for s in own])
    zr = z_of([s.words_per_min for s in own])
    zv = z_of([s.volume_db for s in own])
    for s, p, r, v in zip(own, zp, zr, zv):
        if p > 1.5:
            cues.append(Cue(s.start, s.end, "stemme", "stemmen går op i leje"))
        if np.isfinite(r) and abs(r) > 1.8:
            cues.append(Cue(s.start, s.end, "stemme", "taler markant " + ("hurtigere" if r > 0 else "langsommere") + " end normalt"))
        if np.isfinite(v) and abs(v) > 1.8:
            cues.append(Cue(s.start, s.end, "stemme", "taler markant " + ("højere" if v > 0 else "lavere") + " end normalt"))
        words = re.findall(r"[\wæøå']+", s.text.lower())
        fill = sum(1 for w in words if w in FILLERS)
        if fill >= 2 or (words and fill / len(words) > 0.12):
            cues.append(Cue(s.start, s.end, "stemme", f"mange fyldord ({fill})"))
        for kind, phrases in VERBAL_MARKERS.items():
            for ph in _phrases(s.text, phrases):
                cues.append(Cue(s.start, s.end, "ord", f"{kind}: \u201c{ph}\u201d"))

    # Lang pause, før personen svarer en anden.
    gaps = []
    for prev, cur in zip(segs, segs[1:]):
        if cur.speaker == pid and prev.speaker not in (None, pid):
            gaps.append((cur.start - prev.end, cur))
    if gaps:
        med = float(np.median([g for g, _ in gaps]))
        for g, cur in gaps:
            if g > max(1.5, med + 1.0):
                cues.append(Cue(cur.start - g, cur.start, "stemme", f"lang pause før svaret ({g:.1f} s)"))

    # Modsætning mellem ord og hoved: siger ja men ryster, siger nej men nikker.
    shakes = [e for e in events if e.kind == "ryst"]
    nods = [e for e in events if e.kind == "nik"]
    for s in own:
        yes, no = _has_word(s.text, YES), _has_word(s.text, NO)
        if yes and not no and any(e.t0 < s.end + 0.5 and e.t1 > s.start - 0.5 for e in shakes):
            cues.append(Cue(s.start, s.end, "modsætning", f"siger \u201c{yes}\u201d men ryster på hovedet"))
        if no and not yes and any(e.t0 < s.end + 0.5 and e.t1 > s.start - 0.5 for e in nods):
            cues.append(Cue(s.start, s.end, "modsætning", f"siger \u201c{no}\u201d men nikker"))
    return cues


def _speaking_mask(audio, pid: int, t: np.ndarray) -> np.ndarray:
    m = np.zeros(len(t), bool)
    if audio is not None:
        for s in getattr(audio, "segments", []) or []:
            if s.speaker == pid:
                m |= (t >= s.start) & (t <= s.end)
    return m


# ---------------------------------------------------------------- samlet analyse
def analyze(sig: Signals, events: list[Event], audio, pid: int, duration: float) -> CredibilityResult:
    t = sig.t
    speaking = _speaking_mask(audio, pid, t)
    cues = (face_cues(sig) + body_cues(sig, speaking) + event_cues(events, duration, sig.fps)
            + speech_cues(audio, pid, events))
    cues.sort(key=lambda c: c.t0)
    return CredibilityResult(cues=cues, hotspots=find_hotspots(cues, audio, pid))


def find_hotspots(cues: list[Cue], audio=None, pid: Optional[int] = None, max_n: int = 10) -> list[dict]:
    """Tidspunkter, hvor mindst tre kanaler afviger samtidig (eller ord og krop er i modsætning)."""
    if not cues:
        return []
    weight = {"modsætning": 2}
    centers = sorted({round((c.t0 + c.t1) / 2, 1) for c in cues})
    cand = []
    for tc in centers:
        near = [c for c in cues if c.t0 <= tc + WINDOW and c.t1 >= tc - WINDOW]
        chans = {c.channel for c in near}
        score = sum(weight.get(ch, 1) for ch in chans)
        if score >= 3:
            cand.append((tc, score, near))
    # Slå overlappende kandidater sammen og behold den stærkeste.
    spots: list[dict] = []
    for tc, score, near in sorted(cand, key=lambda x: (-x[1], x[0])):
        # Afgræns til der, hvor signalerne faktisk falder sammen (lange tilstande kan strække sig vidt).
        a = max(min(c.t0 for c in near), tc - 2 * WINDOW)
        b = min(max(c.t1 for c in near), tc + 2 * WINDOW)
        if any(a < s["t1"] and b > s["t0"] for s in spots):
            continue
        texts = []
        for c in sorted(near, key=lambda c: c.t0):
            label = f"{c.channel}: {c.text}"
            if label not in texts:
                texts.append(label)
        said = ""
        if audio is not None:
            said = " ".join(s.text for s in audio.segments if s.speaker == pid and s.start < b and s.end > a)[:240]
        spots.append({"t0": a, "t1": b, "styrke": score, "kanaler": sorted({c.channel for c in near}),
                      "signaler": texts[:10], "sagt": said})
        if len(spots) >= max_n:
            break
    spots.sort(key=lambda s: s["t0"])
    return spots


def summarize_credibility(res: CredibilityResult, t0: float, t1: float) -> dict:
    """Det, briefingen og chatten får om troværdighed i intervallet."""
    spots = [s for s in res.hotspots if s["t1"] > t0 and s["t0"] < t1]
    contra = [c for c in res.cues if c.channel == "modsætning" and c.t1 > t0 and c.t0 < t1]
    verbal = [c for c in res.cues if c.channel == "ord" and c.t1 > t0 and c.t0 < t1]
    counts: dict[str, int] = {}
    for c in res.cues:
        if c.t1 > t0 and c.t0 < t1:
            counts[c.channel] = counts.get(c.channel, 0) + 1
    return {
        "hotspots": [{"tid": f"{fmt_t(s['t0'])}-{fmt_t(s['t1'])}", "styrke": s["styrke"],
                      "kanaler": s["kanaler"], "signaler": s["signaler"], "sagt": s["sagt"]} for s in spots],
        "modsætninger_mellem_ord_og_krop": [{"tid": fmt_t(c.t0), "hvad": c.text} for c in contra],
        "verbale_markører": [{"tid": fmt_t(c.t0), "hvad": c.text} for c in verbal][:15],
        "antal_afvigelser_pr_kanal": counts,
        "note": ("Hotspots er steder, hvor mindst tre kanaler (ord, stemme, ansigt, krop, blik) afviger "
                 "fra personens eget niveau samtidig. De viser, hvor man bør se og spørge nærmere, ikke at personen lyver."),
    }


def describe_credibility(c: dict) -> str:
    lines = ["**Troværdighed: steder værd at undersøge**"]
    if not c["hotspots"] and not c["modsætninger_mellem_ord_og_krop"]:
        lines.append("- Ingen steder, hvor flere kanaler afviger fra personens normale niveau samtidig.")
    for s in c["hotspots"]:
        lines.append(f"- **{s['tid']}** ({len(s['kanaler'])} kanaler): " + "; ".join(x.split(': ', 1)[1] for x in s["signaler"][:5]))
        if s["sagt"]:
            lines.append(f"  - Sagt: \u201c{s['sagt']}\u201d")
    for m in c["modsætninger_mellem_ord_og_krop"]:
        lines.append(f"- {m['tid']}: {m['hvad']}")
    lines.append("")
    lines.append("*Ingen af disse tegn beviser løgn. De kan også skyldes nervøsitet, ubehag eller at personen tænker sig om.*")
    return "\n".join(lines)
