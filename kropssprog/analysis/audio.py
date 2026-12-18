"""Lyd: transskription (Whisper, lokalt), stemme (lydstyrke, tonehøjde, tempo) og hvem der taler."""
from __future__ import annotations

import json
import subprocess
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .detector import BS_INDEX

SR = 16000
HOP = 0.1  # sekunder mellem stemmemålinger
AUDIO_VERSION = 2


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: Optional[int] = None      # person-id (gæt ud fra mundbevægelser)
    speaker_sure: bool = False
    volume_db: Optional[float] = None
    pitch_hz: Optional[float] = None
    pitch_var: Optional[float] = None  # standardafvigelse i halvtoner
    words_per_min: Optional[float] = None


@dataclass
class AudioResult:
    language: Optional[str]
    segments: list[Segment] = field(default_factory=list)
    t: list[float] = field(default_factory=list)
    volume_db: list[Optional[float]] = field(default_factory=list)
    pitch_hz: list[Optional[float]] = field(default_factory=list)
    note: str = ""
    version: int = 2            # 2: talere koblet med stemmegrupper og segmenter delt ved pauser

    def save(self, path: Path) -> None:
        d = asdict(self)
        path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "AudioResult":
        d = json.loads(path.read_text(encoding="utf-8"))
        d.setdefault("version", 1)  # gemt før versionsfeltet fandtes
        segs = [Segment(**s) for s in d.pop("segments", [])]
        return cls(segments=segs, **d)


def load_audio(video: Path, ffmpeg: str) -> Optional[np.ndarray]:
    """Lyden som 16 kHz mono float32, eller None hvis klippet ikke har lyd."""
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(SR),
           "-f", "s16le", "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, check=True, timeout=1800).stdout
    except subprocess.CalledProcessError:
        return None
    if len(out) < SR:  # under ½ sekund lyd
        return None
    return np.frombuffer(out, np.int16).astype(np.float32) / 32768.0


def prosody(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lydstyrke (dB) og tonehøjde (Hz) for hvert 0,1 s. Tonehøjde er NaN, hvor der ikke er stemme."""
    win = int(0.04 * SR)
    hop = int(HOP * SR)
    n = max(0, (len(audio) - win) // hop + 1)
    t = np.arange(n) * HOP + 0.02
    rms = np.array([np.sqrt(np.mean(audio[i * hop:i * hop + win] ** 2) + 1e-12) for i in range(n)])
    db = 20 * np.log10(rms + 1e-9)
    f0 = np.full(n, np.nan)
    if n == 0:
        return t, db, f0
    floor = max(np.percentile(db, 30) + 6, -45)
    lo, hi = SR // 400, SR // 70
    w = np.hanning(win)
    for i in np.flatnonzero(db > floor):
        x = audio[i * hop:i * hop + win] * w
        x = x - x.mean()
        spec = np.fft.rfft(x, 2 * win)
        ac = np.fft.irfft(spec * np.conj(spec))[:win]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        seg = ac[lo:hi]
        k = int(np.argmax(seg))
        if seg[k] > 0.45:
            f0[i] = SR / (lo + k)
    return t, db, f0


def _split_on_pauses(seg, gap: float = 0.7) -> list[tuple[float, float, str]]:
    """Deler et Whisper-segment ved pauser, så et taler-skift ikke ender midt i et segment."""
    words = getattr(seg, "words", None) or []
    if not words:
        t = seg.text.strip()
        return [(float(seg.start), float(seg.end), t)] if t else []
    parts, cur = [], [words[0]]
    for w in words[1:]:
        if w.start - cur[-1].end > gap:
            parts.append(cur)
            cur = []
        cur.append(w)
    parts.append(cur)
    out = []
    for ws in parts:
        text = "".join(w.word for w in ws).strip()
        if text:
            out.append((float(ws[0].start), float(ws[-1].end), text))
    return out


def transcribe(audio: np.ndarray, model_size: str, model_dir: Path,
               progress: Optional[Callable[[float], None]] = None) -> tuple[list[Segment], Optional[str]]:
    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device="cpu", compute_type="int8", download_root=str(model_dir))
    dur = len(audio) / SR
    segs, info = model.transcribe(audio, vad_filter=True, beam_size=1, condition_on_previous_text=False,
                                  word_timestamps=True)
    out = []
    for s in segs:
        for start, end, text in _split_on_pauses(s):
            out.append(Segment(start=start, end=end, text=text))
        if progress and dur:
            progress(min(s.end / dur, 1.0))
    return out, getattr(info, "language", None)


def _semitone_std(f0: np.ndarray) -> Optional[float]:
    f = f0[~np.isnan(f0)]
    if len(f) < 5:
        return None
    st = 12 * np.log2(f / np.median(f))
    return float(np.std(st))


def attach_voice(segments: list[Segment], t: np.ndarray, db: np.ndarray, f0: np.ndarray) -> None:
    for s in segments:
        m = (t >= s.start) & (t <= s.end)
        if m.any():
            s.volume_db = round(float(np.mean(db[m])), 1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                p = float(np.nanmedian(f0[m])) if np.any(~np.isnan(f0[m])) else None
            s.pitch_hz = round(p) if p else None
            v = _semitone_std(f0[m])
            s.pitch_var = round(v, 1) if v is not None else None
        dur = max(s.end - s.start, 0.3)
        s.words_per_min = round(60 * len(s.text.split()) / dur)


def assign_speakers(segments: list[Segment], analysis) -> None:
    """Gætter hvem der taler ud fra, hvis mund bevæger sig mest i segmentet."""
    times = analysis.times
    for s in segments:
        m = (times >= s.start) & (times <= s.end)
        if m.sum() < 2:
            continue
        scores = {}
        for pid, p in analysis.persons.items():
            face = p.has_face & m
            if face.sum() < max(2, 0.4 * m.sum()):
                continue
            jaw = p.blend[face, BS_INDEX["jawOpen"]]
            lower = p.blend[face, BS_INDEX["mouthLowerDownLeft"]] + p.blend[face, BS_INDEX["mouthLowerDownRight"]]
            motion = np.mean(np.abs(np.diff(jaw))) + 0.5 * np.mean(np.abs(np.diff(lower))) + 0.3 * np.std(jaw)
            scores[pid] = float(motion)
        if not scores:
            continue
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        best, val = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        if val > 0.012:
            s.speaker = best
            s.speaker_sure = len(ranked) == 1 or val > 1.5 * second


def analyze_audio(video: Path, analysis, ffmpeg: str, model_size: str, model_dir: Path,
                  progress: Optional[Callable[[str, float], None]] = None) -> AudioResult:
    say = progress or (lambda m, f: None)
    say("Læser lyden…", 0.0)
    audio = load_audio(video, ffmpeg)
    if audio is None:
        return AudioResult(language=None, note="Klippet har ingen lyd.")
    say("Måler stemmeleje og lydstyrke…", 0.0)
    t, db, f0 = prosody(audio)
    say("Indlæser talemodellen (første gang hentes den, det kan tage et par minutter)…", 0.0)
    note = ""
    try:
        segs, lang = transcribe(audio, model_size, model_dir,
                                (lambda f: progress("Skriver talen ned (Whisper)…", f)) if progress else None)
    except Exception as e:  # noqa: BLE001
        segs, lang = [], None
        note = f"Transskription mislykkedes: {e}"
    attach_voice(segs, t, db, f0)
    assign_speakers(segs, analysis)
    say("Kobler stemmer til personer…", 0.0)
    try:
        from .voice import refine_speakers
        visible = {pid: p.has_face for pid, p in analysis.persons.items()}
        refine_speakers(segs, audio, visible, analysis.times, max_speakers=max(2, min(6, len(analysis.persons) + 1)))
    except Exception:  # noqa: BLE001 - stemmekobling er en forbedring, ikke et krav
        import traceback
        traceback.print_exc()
    rnd = lambda a: [None if (v is None or np.isnan(v)) else round(float(v), 1) for v in a]  # noqa: E731
    return AudioResult(language=lang, segments=segs, t=[round(float(x), 2) for x in t],
                       volume_db=rnd(db), pitch_hz=rnd(f0), note=note, version=AUDIO_VERSION)
