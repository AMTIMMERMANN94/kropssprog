import numpy as np

from kropssprog.analysis.audio import AudioResult, Segment
from kropssprog.analysis.credibility import analyze, describe_credibility, summarize_credibility
from kropssprog.analysis.features import Event, Signals


def _signals(n=600, fps=15.0):
    t = np.arange(n) / fps
    rng = np.random.default_rng(1)
    s = {k: (0.1 + 0.01 * rng.standard_normal(n)).astype(np.float32)
         for k in ("AU24", "AU15", "AU4", "AU20", "emo_foragt", "håndbevægelse", "kropsbevægelse")}
    s["AU24"][300:315] = 0.6          # læber presses sammen ved 20 s
    return Signals(t=t, fps=fps, series=s)


def test_hotspot_when_several_channels_deviate_together():
    sig = _signals()
    events = [Event(19.5, 21.0, "selvberøring", "hånd ved ansigt/mund"),
              Event(19.0, 21.5, "ryst", "ryster på hovedet")]
    audio = AudioResult(language="da", segments=[
        Segment(2, 5, "Hvad lavede du i går?", speaker=2),
        Segment(5.5, 9, "Jeg var hjemme hele aftenen.", speaker=1, pitch_hz=120, words_per_min=150),
        Segment(10, 13, "Var du alene?", speaker=2),
        Segment(13.5, 17, "Ja, jeg så fjernsyn.", speaker=1, pitch_hz=118, words_per_min=155),
        Segment(17.2, 18.5, "Og i nat?", speaker=2),
        Segment(19.0, 21.5, "Ja, helt ærligt, jeg var hjemme.", speaker=1, pitch_hz=122, words_per_min=150),
    ])
    res = analyze(sig, events, audio, pid=1, duration=40)
    c = summarize_credibility(res, 0, 40)
    assert c["hotspots"], c
    spot = c["hotspots"][0]
    assert spot["tid"].startswith("00:1")
    assert {"ansigt", "krop", "ord", "modsætning"} <= set(spot["kanaler"])
    assert any("ryster" in m["hvad"] for m in c["modsætninger_mellem_ord_og_krop"])
    assert "beviser" in describe_credibility(c)


def test_no_hotspot_in_calm_clip():
    res = analyze(_signals(), [], None, pid=1, duration=40)
    sig_quiet = summarize_credibility(res, 0, 40)
    assert sig_quiet["hotspots"] == []
