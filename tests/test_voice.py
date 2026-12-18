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


def test_two_voice_groups_never_share_one_person(monkeypatch):
    """To stemmegrupper må ikke begge tildeles samme person, og et sikkert mund-gæt overskrives ikke."""
    import numpy as np
    from kropssprog.analysis import voice
    from kropssprog.analysis.audio import Segment

    segs = [Segment(i, i + 0.9, "x", speaker=1 if i % 3 else 2, speaker_sure=bool(i % 2)) for i in range(12)]
    before = [(s.speaker, s.speaker_sure) for s in segs]
    monkeypatch.setattr(voice, "segment_embedding", lambda *a: np.zeros(3))
    monkeypatch.setattr(voice, "voice_groups", lambda e, m=4: np.array([i % 2 for i in range(len(e))]))
    voice.refine_speakers(segs, np.zeros(16000 * 13, np.float32), {}, np.arange(0, 13, 0.1))
    for (sp, sure), s in zip(before, segs):
        if sure:
            assert s.speaker == sp          # sikre gæt flyttes ikke
        if s.speaker != sp:
            assert not s.speaker_sure       # flyttede linjer er altid usikre
    owners = {}
    for i, s in enumerate(segs):
        if s.speaker != before[i][0]:
            owners.setdefault(i % 2, set()).add(s.speaker)
    assert len({p for v in owners.values() for p in v}) == sum(len(v) for v in owners.values())
