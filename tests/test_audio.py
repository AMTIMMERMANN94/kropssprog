import numpy as np

from kropssprog.analysis.audio import SR, AudioResult, Segment, assign_speakers, attach_voice, prosody
from kropssprog.analysis.detector import BS_INDEX
from kropssprog.analysis.pipeline import Analysis, PersonTrack
from kropssprog.analysis.summary import describe_rules, summarize_speech


def test_prosody_finds_pitch_and_silence():
    t = np.arange(int(SR * 2)) / SR
    tone = 0.3 * np.sin(2 * np.pi * 150 * t) + 0.1 * np.sin(2 * np.pi * 300 * t)
    audio = np.concatenate([np.zeros(SR), tone, np.zeros(SR)]).astype(np.float32)
    ts, db, f0 = prosody(audio)
    voiced = (ts > 1.2) & (ts < 2.8)
    assert np.nanmedian(f0[voiced]) == np.clip(np.nanmedian(f0[voiced]), 140, 160)
    assert np.all(np.isnan(f0[ts < 0.8]))
    assert db[voiced].mean() > db[ts < 0.8].mean() + 30


def _analysis_two_people():
    n = 150
    times = (np.arange(n) / 15).astype(np.float32)
    persons = {}
    for pid in (1, 2):
        p = PersonTrack.empty(pid, n)
        p.present[:] = True
        p.has_face[:] = True
        p.blend[:] = 0.02
        persons[pid] = p
    # person 1 taler 0-5 s, person 2 taler 5-10 s (munden bevæger sig)
    persons[1].blend[:75, BS_INDEX["jawOpen"]] = 0.1 + 0.3 * (np.arange(75) % 2)
    persons[2].blend[75:, BS_INDEX["jawOpen"]] = 0.1 + 0.3 * (np.arange(75) % 2)
    return Analysis("x.mp4", 640, 360, 15, 10, times, persons)


def test_speaker_assignment_and_speech_summary():
    a = _analysis_two_people()
    segs = [Segment(0.5, 4.5, "Hej, jeg hedder Anna og søger jobbet"), Segment(5.5, 9.5, "Hvorfor vil du gerne arbejde her")]
    assign_speakers(segs, a)
    assert [s.speaker for s in segs] == [1, 2]
    ts = np.arange(100) * 0.1
    attach_voice(segs, ts, np.full(100, -20.0), np.full(100, 180.0))
    assert segs[0].pitch_hz == 180 and segs[0].words_per_min > 0
    au = AudioResult(language="da", segments=segs)
    s = summarize_speech(au, 1, 0, 10, {1: "Kandidat", 2: "Interviewer"})
    assert s["taletid_sek"]["Kandidat"] > 3
    assert any("Interviewer: Hvorfor" in u for u in s["udskrift"])
    assert s["personens_stemme"]["interval"]["tonehøjde_hz"] == 180
    summary = {"interval": {"fra": "00:00.0", "til": "00:10.0", "sekunder": 10},
               "dækning": {"ansigt_målt_pct": 100, "krop_målt_pct": 0}, "hændelser_antal": {}, "tale": s}
    assert "Taletid" in describe_rules(summary)


def test_audio_roundtrip(tmp_path):
    au = AudioResult(language="da", segments=[Segment(0, 1, "hej", speaker=1)], t=[0.1], volume_db=[-20.0], pitch_hz=[None])
    au.save(tmp_path / "a.json")
    b = AudioResult.load(tmp_path / "a.json")
    assert b.segments[0].text == "hej" and b.segments[0].speaker == 1
