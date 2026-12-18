"""Sammenfatning af én persons signaler i et markeret tidsinterval."""
from __future__ import annotations

import numpy as np

from .expression import CLASSES as EXPR_CLASSES

from .features import ACTION_UNITS, AU_DESC, EMOTIONS, Event, Signals


def fmt_t(sec: float) -> str:
    m, s = divmod(max(sec, 0.0), 60)
    return f"{int(m):02d}:{s:04.1f}"


def _mean(x):
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else None


def _frac(x):
    x = x[~np.isnan(x)]
    return float((x > 0.5).mean()) if len(x) else None


def _r(v, nd=2):
    return None if v is None else round(v, nd)


def summarize(sig: Signals, events: list[Event], t0: float, t1: float) -> dict:
    t = sig.t
    S = sig.series
    sel = (t >= t0) & (t <= t1)
    n_sel = int(sel.sum())
    dur = max(t1 - t0, 1e-6)
    face_frames = int((~np.isnan(S["AU12"][sel])).sum())
    pose_frames = int((~np.isnan(S["hænder_synlige"][sel])).sum())
    out: dict = {
        "interval": {"fra": fmt_t(t0), "til": fmt_t(t1), "sekunder": round(dur, 1)},
        "dækning": {
            "person_målt_pct": round(100 * max(face_frames, pose_frames) / max(n_sel, 1)),
            "ansigt_målt_pct": round(100 * face_frames / max(n_sel, 1)),
            "krop_målt_pct": round(100 * pose_frames / max(n_sel, 1)),
        },
    }

    def cmp(key, kind="mean"):
        """Værdi i intervallet sammenlignet med personens niveau i hele klippet."""
        x_all = S[key]
        x_sel = x_all[sel]
        f = _frac if kind == "frac" else _mean
        v, b = f(x_sel), f(x_all)
        return {"interval": _r(v), "hele_klippet": _r(b)}

    if pose_frames:
        body = {
            "andel_tid_arme_krydset": cmp("arme_krydset", "frac"),
            "andel_tid_hånd_ved_ansigt": cmp("hånd_ved_ansigt", "frac"),
            "andel_tid_hænder_over_skuldre": cmp("hænder_over_skuldre", "frac"),
            "hænder_synlige_andel": cmp("hænder_synlige"),
            "armåbenhed_skulderbredder": cmp("armåbenhed"),
            "håndbevægelse_pr_sek": cmp("håndbevægelse"),
            "kropsbevægelse_pr_sek": cmp("kropsbevægelse"),
            "hals_skulder_afstand (lavere=skuldre trukket op)": cmp("hals_skulder"),
            "skulderhældning_grader": cmp("skulderhældning"),
            "læn_mod_kamera (+ = frem mod kamera, - = tilbage)": cmp("læn_mod_kamera"),
            "kropsrotation_grader (0 = front mod kamera)": cmp("kropsrotation"),
        }
        out["krop"] = {k: v for k, v in body.items() if v["interval"] is not None}

    if face_frames:
        aus = {}
        for au, desc, _ in ACTION_UNITS:
            x = S[au][sel]
            m = _mean(x)
            if m is None:
                continue
            base = _mean(S[au])
            peak = float(np.nanmax(x))
            aus[f"{au} {desc}"] = {"gns": _r(m), "maks": _r(peak), "hele_klippet_gns": _r(base)}
        emos = {}
        for emo, (combo, _) in EMOTIONS.items():
            x = S["emo_" + emo]
            m = _mean(x[sel])
            if m is None:
                continue
            emos[emo] = {"kombination": combo, "gns": _r(m), "maks": _r(float(np.nanmax(x[sel]))),
                         "hele_klippet_gns": _r(_mean(x))}
        model = {}
        for c in EXPR_CLASSES:
            key = "model_" + c
            if key not in S:
                continue
            x = S[key]
            m = _mean(x[sel])
            if m is None:
                continue
            model[c] = {"gns": _r(m), "maks": _r(float(np.nanmax(x[sel]))), "hele_klippet_gns": _r(_mean(x))}
        face_time = face_frames / sig.fps
        blinks = [e for e in events if e.kind == "blink" and t0 <= e.t0 <= t1]
        out["ansigt"] = {
            "action_units (0-1)": aus,
            "følelseskomposit (relative, sammenlign med hele klippet)": emos,
            "udtryk fra ansigtsmodel (sandsynlighed 0-1)": model,
            "blink_pr_minut": round(60 * len(blinks) / face_time, 1) if face_time > 2 else None,
            "blink_pr_minut_hele_klippet": _blink_rate(events, S, sig.fps),
            "andel_tid_kigger_væk (ift. typisk retning)": cmp("kigger_væk", "frac"),
            "hoveddrejning ift. personens typiske retning (+ = mod billedets højre)": cmp("hoved_drej"),
            "hovedbøjning (+ = nedad)": cmp("hoved_bøj"),
            "hovedhældning_grader": cmp("hoved_hæld"),
            "blik_ned (+ = nedad)": cmp("blik_ned"),
        }

    in_iv = [e for e in events if e.t1 >= t0 and e.t0 <= t1 and e.kind != "blink"]
    counts: dict[str, int] = {}
    for e in in_iv:
        counts[e.text] = counts.get(e.text, 0) + 1
    out["hændelser_antal"] = counts
    # Begræns listen, men behold de stærkeste mikroudtryk
    shown = sorted(in_iv, key=lambda e: (e.kind != "mikroudtryk", -e.strength))[:40]
    shown.sort(key=lambda e: e.t0)
    out["hændelser"] = [f"{fmt_t(e.t0)}-{fmt_t(e.t1)} {e.text}" for e in shown]
    return out


def _blink_rate(events, S, fps):
    face_time = float((~np.isnan(S["blink"])).sum()) / fps
    n = sum(1 for e in events if e.kind == "blink")
    return round(60 * n / face_time, 1) if face_time > 2 else None


def describe_rules(summary: dict) -> str:
    """Regelbaseret briefing uden sprogmodel. Bruges når ingen AI-motor er valgt eller tilgængelig."""
    lines: list[str] = []
    iv = summary["interval"]
    cov = summary["dækning"]
    lines.append(f"**Interval {iv['fra']}–{iv['til']}** ({iv['sekunder']} s). Ansigt målt {cov['ansigt_målt_pct']} % af tiden, krop {cov['krop_målt_pct']} %.")
    obs: list[str] = []

    def rel(d, hi=1.3, lo=0.7):
        a, b = d.get("interval"), d.get("hele_klippet")
        if a is None or b is None or abs(b) < 1e-6:
            return None
        r = a / b
        return "mere end" if r > hi else "mindre end" if r < lo else None

    k = summary.get("krop", {})
    if k:
        ak = k.get("andel_tid_arme_krydset", {}).get("interval")
        if ak and ak >= 0.15:
            obs.append(f"Armene er krydset {ak:.0%} af tiden. Det ses ofte ved afstand, selvbeskyttelse eller blot komfort/kulde.")
        hf = k.get("andel_tid_hånd_ved_ansigt", {}).get("interval")
        if hf and hf > 0.1:
            obs.append(f"Hånden er ved ansigtet {hf:.0%} af tiden. Selvberøring hænger ofte sammen med anspændthed, tænkning eller selvberoligelse.")
        hm = k.get("håndbevægelse_pr_sek", {})
        r = rel(hm)
        if r:
            obs.append(f"Håndbevægelserne er {r} personens eget niveau i klippet ({'mere animeret/engageret' if r == 'mere end' else 'mere afdæmpet eller tilbageholdende'}).")
        bm = k.get("kropsbevægelse_pr_sek", {})
        r = rel(bm)
        if r:
            obs.append(f"Kroppen bevæger sig {r} normalt for personen" + (" (uro eller engagement)." if r == "mere end" else " (stilhed kan være ro, koncentration eller 'frys')."))
        hs = k.get("hals_skulder_afstand (lavere=skuldre trukket op)", {})
        if hs.get("interval") and hs.get("hele_klippet") and hs["interval"] < 0.9 * hs["hele_klippet"]:
            obs.append("Skuldrene er trukket op mod ørerne i forhold til personens normale. Det kan være anspændthed eller usikkerhed.")
        ln = k.get("læn_mod_kamera (+ = frem mod kamera, - = tilbage)", {}).get("interval")
        if ln is not None and abs(ln) > 0.12:
            obs.append("Overkroppen læner sig " + ("frem mod kameraet (ofte interesse/engagement)." if ln > 0 else "tilbage fra kameraet (ofte afstand, afslappethed eller skepsis)."))
        rot = k.get("kropsrotation_grader (0 = front mod kamera)", {}).get("interval")
        if rot is not None and abs(rot) > 25:
            obs.append(f"Kroppen er drejet ca. {abs(rot):.0f}° væk fra front mod kameraet.")
    a = summary.get("ansigt", {})
    if a:
        emos = a.get("følelseskomposit (relative, sammenlign med hele klippet)", {})
        ups = []
        for emo, d in emos.items():
            if d["hele_klippet_gns"] and d["gns"] > 1.4 * d["hele_klippet_gns"] and d["gns"] > 0.08:
                ups.append(emo)
        if ups:
            obs.append("Ansigtet viser mere " + ", ".join(ups) + " end personens gennemsnit i klippet (målt via FACS-kombinationer).")
        br, bb = a.get("blink_pr_minut"), a.get("blink_pr_minut_hele_klippet")
        if br is not None:
            s = f"Blinkfrekvens {br:.0f}/min"
            if bb:
                s += f" (hele klippet {bb:.0f}/min)"
            if br > 30:
                s += ". Højt blinkniveau ses ofte ved kognitiv belastning eller stress."
            obs.append(s + ("" if s.endswith(".") else "."))
        kv = a.get("andel_tid_kigger_væk (ift. typisk retning)", {}).get("interval")
        if kv and kv > 0.3:
            obs.append(f"Personen kigger væk {kv:.0%} af tiden (kan være tænkning, ubehag eller blot at situationen kræver det).")
    counts = summary.get("hændelser_antal", {})
    duch = counts.get("smil med øjnene (Duchenne, AU6+AU12)", 0) + counts.get("smil med øjnene (Duchenne, AU6+AU12), skævt/ensidigt", 0)
    soc = counts.get("smil uden øjenmuskler (socialt smil, kun AU12)", 0) + counts.get("smil uden øjenmuskler (socialt smil, kun AU12), skævt/ensidigt", 0)
    if duch or soc:
        obs.append(f"{duch + soc} smil: {duch} med øjenmuskler (typisk spontan glæde), {soc} uden (ofte høfligt/socialt smil).")
    micro = sum(v for kk, v in counts.items() if kk.startswith("muligt mikroudtryk"))
    if micro:
        kinds = [kk.replace("muligt mikroudtryk: ", "") for kk in counts if kk.startswith("muligt mikroudtryk")]
        obs.append(f"{micro} mulige mikroudtryk ({', '.join(kinds)}). Korte udsving kan også skyldes tale eller måleusikkerhed.")
    for key, txt in (("nikker", "nik"), ("ryster på hovedet", "hovedrysten")):
        if counts.get(key):
            obs.append(f"{counts[key]} × {txt}.")
    if not obs:
        obs.append("Ingen markante afvigelser fra personens eget niveau i dette interval.")
    lines += ["", "**Observationer**"] + [f"- {o}" for o in obs]
    ev = summary.get("hændelser", [])
    if ev:
        lines += ["", "**Tidslinje**"] + [f"- {e}" for e in ev[:15]]
    tale = summary.get("tale")
    if tale and tale.get("taletid_sek"):
        parts = ", ".join(f"{k} {v:.0f} s" for k, v in tale["taletid_sek"].items())
        lines += ["", "**Tale**", f"- Taletid i intervallet: {parts}."]
        st = tale.get("personens_stemme")
        if st:
            a, b = st["interval"], st["hele_klippet"]
            if a.get("tonehøjde_hz") and b.get("tonehøjde_hz") and a["tonehøjde_hz"] > b["tonehøjde_hz"] * 1.08:
                lines.append("- Stemmen ligger højere end personens normale leje (ses ofte ved anspændthed eller begejstring).")
            if a.get("ord_pr_minut") and b.get("ord_pr_minut"):
                r = a["ord_pr_minut"] / b["ord_pr_minut"]
                if r > 1.2 or r < 0.8:
                    lines.append(f"- Taler {'hurtigere' if r > 1 else 'langsommere'} end normalt for personen ({a['ord_pr_minut']:.0f} mod {b['ord_pr_minut']:.0f} ord/min).")
        for u in tale.get("udskrift", [])[:8]:
            lines.append(f"- {u}")
    lines += ["", "*Regelbaseret beskrivelse. Kropssprog er altid flertydigt; læs tolkningerne som hypoteser, ikke konklusioner.*"]
    return "\n".join(lines)


def summarize_speech(audio, pid: int, t0: float, t1: float, labels: dict[int, str]) -> dict | None:
    """Hvad der bliver sagt i intervallet, hvem der (formentlig) siger det, og personens stemme."""
    if audio is None:
        return None
    if not audio.segments:
        return {"note": audio.note or "Ingen tale fundet i klippet."}
    segs = [s for s in audio.segments if s.end >= t0 and s.start <= t1]

    def who(s):
        if s.speaker is None:
            return "ukendt taler"
        name = labels.get(s.speaker, f"Person {s.speaker}")
        return name if s.speaker_sure else f"{name} (usikkert)"

    lines, total = [], 0
    for s in segs:
        line = f"{fmt_t(s.start)} {who(s)}: {s.text}"
        total += len(line)
        if total > 4000:
            lines.append("… (resten udeladt)")
            break
        lines.append(line)
    talk: dict[str, float] = {}
    for s in segs:
        k = labels.get(s.speaker, f"Person {s.speaker}") if s.speaker is not None else "ukendt"
        talk[k] = round(talk.get(k, 0.0) + min(s.end, t1) - max(s.start, t0), 1)

    def stats(ss):
        vals = lambda attr: [getattr(s, attr) for s in ss if getattr(s, attr) is not None]  # noqa: E731
        avg = lambda xs: round(float(np.mean(xs)), 1) if xs else None  # noqa: E731
        return {"lydstyrke_db": avg(vals("volume_db")), "tonehøjde_hz": avg(vals("pitch_hz")),
                "tonevariation_halvtoner": avg(vals("pitch_var")), "ord_pr_minut": avg(vals("words_per_min"))}

    own_all = [s for s in audio.segments if s.speaker == pid]
    own = [s for s in segs if s.speaker == pid]
    out = {
        "sprog": audio.language,
        "taletid_sek": talk,
        "udskrift": lines,
    }
    if own:
        out["personens_stemme"] = {"interval": stats(own), "hele_klippet": stats(own_all)}
    out["note"] = ("Taleren er gættet ud fra stemme og mundbevægelser; linjer markeret (usikkert) kan have forkert taler. "
                   "Lydstyrke afhænger af mikrofonens placering.")
    return out
