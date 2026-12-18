import numpy as np

from kropssprog.analysis.audio import Segment
from kropssprog.analysis.voice import SR, refine_speakers


def _voice(f0, tilt, dur, rng):
    t = np.arange(int(dur * SR)) / SR
    vib = 1 + 0.02 * np.sin(2 * np.pi * 5 * t)
    x = sum((1 / k ** tilt) * np.sin(2 * np.pi * f0 * k * vib * t + rng.uniform(0, 6)) for k in range(1, 25))
    env = 0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 3 * t))      # stavelser
    return (x * env / 8 + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


def test_voice_groups_fix_wrong_mouth_guesses():
    rng = np.random.default_rng(0)
    order = [1, 2, 1, 2, 1, 2, 1, 2, 1, 2]
    pieces, segs, t = [], [], 0.0
    for who in order:
        dur = rng.uniform(1.5, 3.0)
        pieces.append(_voice(110 if who == 1 else 210, 1.0 if who == 1 else 1.8, dur, rng))
        seg = Segment(t, t + dur, f"tekst {who}", pitch_hz=110.0 if who == 1 else 210.0)
        seg.speaker, seg.speaker_sure = who, True
        segs.append(seg)
        pieces.append(np.zeros(int(0.5 * SR), np.float32))
        t += dur + 0.5
    audio = np.concatenate(pieces)
    # To forkerte mund-gæt: lytteren var i billedet og bevægede munden.
    segs[2].speaker, segs[2].speaker_sure = 2, False
    segs[5].speaker, segs[5].speaker_sure = 1, False
    times = np.arange(0, t, 1 / 15)
    visible = {1: np.ones(len(times), bool), 2: np.ones(len(times), bool)}
    refine_speakers(segs, audio, visible, times)
    assert [s.speaker for s in segs] == order
