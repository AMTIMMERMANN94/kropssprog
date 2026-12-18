"""Briefing-motorer: lokal sprogmodel via Ollama (gratis), Claude API eller regelbaseret."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Iterator

from ..analysis.credibility import describe_credibility
from ..analysis.summary import describe_rules

CATEGORIES = {
    "offentligt": "Offentligt rum (gade, butik, transport, begivenhed)",
    "interview": "Interview (job, medie, forskning, afhøring)",
    "forhandling": "Forhandling eller møde",
    "forskning": "Forskning / adfærdsstudie",
    "andet": "Andet",
}

CATEGORY_FOCUS = {
    "offentligt": "Fokusér på opmærksomhed, årvågenhed, tegn på ubehag, stress eller afslappethed, og hvordan personen forholder sig til omgivelserne og andre mennesker.",
    "interview": "Fokusér på engagement, selvsikkerhed, nervøsitet, tegn på kognitiv belastning, overensstemmelse mellem ansigt og krop, og ændringer i forbindelse med bestemte tidspunkter.",
    "forhandling": "Fokusér på tegn på interesse/enighed, modstand, tvivl, dominans/underordning, spænding og skift i holdning, som kan være relevante for forhandlingens forløb.",
    "forskning": "Vær særligt præcis og nøgtern: angiv målte værdier, FACS-koder og forbehold, og skeln skarpt mellem observation og tolkning.",
    "andet": "Giv et alsidigt billede af personens udtryk og tilstand.",
}

SYSTEM_PROMPT = """Du er ekspert i nonverbal kommunikation, kropssprog og ansigtsudtryk (FACS). Du skriver korte, præcise briefinger på dansk ud fra automatiske målinger af en person i et videoklip.

Regler:
- Byg kun på de målinger, du får. Opfind ikke observationer.
- Skeln tydeligt mellem hvad der er målt og hvad det kan betyde. Brug formuleringer som "kan tyde på", "ses ofte ved".
- Sammenlign med personens eget niveau i hele klippet (baseline), ikke med en tænkt norm. Afvigelser fra baseline er det mest informative.
- Kropssprog afslører ikke løgn eller bestemte tanker. Påstå aldrig, at personen lyver eller "egentlig" mener noget bestemt.
- Nævn kort, hvis datagrundlaget er tyndt (fx lav målingsdækning, kort interval, hænder ikke synlige).
- Mikroudtryk og følelseskomposit er automatiske estimater; omtal dem som mulige.
- Brug konteksten fra brugeren til at gøre tolkningen relevant, men lad den ikke overtrumfe målingerne.
- Er der en udskrift af talen, så kobl kropssprog og ansigt til det, der bliver sagt på samme tidspunkt (fx et smil der ikke passer til ordene, eller anspændthed når et bestemt emne nævnes). Taleren er gættet og kan være forkert.

Format (markdown, højst ca. 300 ord):
**Kort sagt:** 1-2 sætninger.
**Krop og gestik:** punkter.
**Ansigt:** punkter (nævn relevante FACS-koder i parentes).
**Tale og stemme:** kun hvis der er tale i intervallet.
**Bemærkelsesværdige øjeblikke:** tidspunkter (mm:ss) med kort forklaring.
**Forbehold:** én linje.
Skriv briefingen én gang og stop derefter."""


FOCUS_MODES = {
    "generel": "Generel kropssprogsanalyse",
    "troværdighed": "Troværdighed (mulige tegn på løgn)",
}

CREDIBILITY_PROMPT = """Du er ekspert i troværdighedsvurdering: verbal og nonverbal kommunikation, stemme, ansigtsudtryk (FACS) og mikroudtryk, som de bruges i efterforskning og forskning i løgnedetektion. Du skriver en troværdighedsanalyse på dansk ud fra automatiske målinger og en udskrift af talen.

Sådan arbejder du:
- Start med personens baseline: hvordan taler, bevæger og udtrykker personen sig normalt i klippet?
- Gennemgå de markerede hotspots (steder hvor flere kanaler afviger samtidig) og modsætninger mellem ord og krop. Det er de vigtigste fund.
- Tolk ordene: undvigende eller ufuldstændige svar, svar på et andet spørgsmål end det stillede, forsikringer om ærlighed ("helt ærligt", "jeg sværger"), mange forbehold, sproglig afstand ("den kvinde"), benægtelser uden detaljer, gentagelse af spørgsmålet for at vinde tid, usædvanligt få eller mange detaljer, ændringer i historien.
- Tolk stemmen: pauser før svar, fyldord, ændret tempo, leje og styrke i forhold til baseline.
- Tolk ansigt og krop: mikroudtryk, læber der presses sammen (AU24), mundvige ned (AU15), ensidigt smil, selvberøring, frysning eller pludselig uro, blik væk, blinkbyger, nik/ryst der modsiger ordene.
- Kobl altid tegnene til det, der bliver sagt på samme tidspunkt.

Regler, som du skal overholde:
- Der findes intet sikkert tegn på løgn. Selv eksperter rammer kun lidt over tilfældighed. Skriv aldrig, at personen lyver eller taler sandt.
- Hvert tegn kan have andre forklaringer: nervøsitet, frygt for ikke at blive troet, ubehag ved emnet, træthed, kultur, at tænke sig om, eller at klippet er redigeret. Nævn de relevante alternative forklaringer.
- Byg kun på de data, du får. Taleren i udskriften er gættet ud fra stemme og mundbevægelser; linjer markeret (usikkert) kan have forkert taler. Brug personernes navne præcis som i data, og bland dem aldrig sammen. Feltet 'placering' fortæller, hvor personen står i billedet; brug det til at koble brugerens beskrivelse (fx 'kvinden til venstre') til den rigtige person. Udskriften kan indeholde fejl.
- Vurdér hvor meget data der er (dækning, længde, om der er tale). Er det tyndt, så sig det.

Format (markdown, højst ca. 350 ord; skriv analysen én gang og stop derefter):
**Samlet indtryk:** 2-3 sætninger om, hvor mange og hvor stærke afvigelser der er, og om de samler sig omkring bestemte emner. Brug en af: "ingen tydelige afvigelser", "enkelte afvigelser", "flere samtidige afvigelser", "mange samtidige afvigelser omkring bestemte emner".
**Personens baseline:** kort.
**Steder værd at undersøge:** for hvert vigtigt tidspunkt (mm:ss): hvad blev sagt, hvilke tegn, mulige forklaringer.
**Ord og indhold:** verbale tegn.
**Modsætninger mellem ord og krop:** hvis nogen.
**Opfølgende spørgsmål:** 2-4 konkrete spørgsmål, der kunne afklare de usikre steder.
**Forbehold:** én linje om, at analysen viser steder værd at undersøge, ikke om nogen lyver."""

CREDIBILITY_CHAT = """Du er ekspert i troværdighedsvurdering: verbal og nonverbal kommunikation, stemme, ansigtsudtryk (FACS) og mikroudtryk. Brugeren analyserer et videoklip for mulige tegn på løgn og stiller spørgsmål. Svar på dansk, konkret og kort (typisk 50-250 ord), med tidspunkter (mm:ss).

Regler:
- Brug hotspots (steder hvor flere kanaler afviger samtidig), modsætninger mellem ord og krop, verbale markører og udskriften. Kobl tegn til det, der blev sagt.
- Sammenlign med personens eget niveau i hele klippet.
- Der findes intet sikkert tegn på løgn. Skriv aldrig, at nogen lyver eller taler sandt; beskriv hvor stærke og samstemmende tegnene er, og nævn alternative forklaringer.
- Taleren i udskriften er gættet ud fra stemme og mundbevægelser; linjer markeret (usikkert) kan have forkert taler. Brug personernes navne præcis som i data, og bland dem aldrig sammen. Feltet 'placering' fortæller, hvor personen står i billedet; brug det til at koble brugerens beskrivelse (fx 'kvinden til venstre') til den rigtige person. Sig det, hvis data ikke kan besvare spørgsmålet.

DATA OM KLIPPET:
"""


def build_user_prompt(summary: dict, person_label: str, category: str, context: str,
                      focus: str = "generel") -> str:
    cat = CATEGORIES.get(category, category)
    cat_focus = CATEGORY_FOCUS.get(category, CATEGORY_FOCUS["andet"])
    ctx = context.strip() or "(ingen kontekst angivet)"
    return (
        f"Situation: {cat}\n"
        f"Brugerens beskrivelse af klippet: {ctx}\n"
        f"Fokus for denne type situation: {cat_focus}\n\n"
        f"Person: {person_label}\n"
        f"Målinger for det markerede interval (JSON). 'interval' er værdien i perioden, 'hele_klippet' er personens baseline:\n"
        f"{_dump(summary)}\n\n"
        + (f"Skriv troværdighedsanalysen af {person_label} i dette interval. Afsnittet 'troværdighed' i målingerne "
           f"indeholder hotspots, modsætninger og verbale markører."
           if focus == "troværdighed" else f"Skriv briefingen om {person_label} i dette interval.")
    )


CHAT_SYSTEM = """Du er ekspert i nonverbal kommunikation, kropssprog, ansigtsudtryk (FACS) og samtaleanalyse. Brugeren analyserer et videoklip og stiller spørgsmål om personerne og situationen. Svar på dansk, konkret og kort (typisk 50-200 ord), med tidspunkter (mm:ss) når det er relevant.

Regler:
- Byg på målingerne og udskriften nedenfor. Sig tydeligt, hvis data ikke kan besvare spørgsmålet.
- Skeln mellem målt og tolket. Kropssprog afslører ikke løgn eller tanker; påstå aldrig, at nogen lyver.
- Sammenlign med personens eget niveau i hele klippet.
- Taleren i udskriften er gættet ud fra stemme og mundbevægelser; linjer markeret (usikkert) kan have forkert taler. Brug personernes navne præcis som i data, og bland dem aldrig sammen. Feltet 'placering' fortæller, hvor personen står i billedet; brug det til at koble brugerens beskrivelse (fx 'kvinden til venstre') til den rigtige person.

DATA OM KLIPPET:
"""


def _dump(d: dict) -> str:
    return json.dumps(d, ensure_ascii=False, separators=(",", ":"))


def fit_clip_data(clip: dict, max_chars: int) -> dict:
    """Skærer klipdata ned, til de kan være i sprogmodellens hukommelse (kontekst)."""
    import copy

    d = copy.deepcopy(clip)
    persons: dict = d.get("personer_i_intervallet") or {}
    chosen = d.get("valgt_person")

    def others():
        return [k for k in persons if k != chosen]

    def cut_events(n, who):
        for k in who:
            if isinstance(persons[k].get("hændelser"), list):
                persons[k]["hændelser"] = persons[k]["hændelser"][:n]

    def cov(k):
        return (persons[k].get("dækning") or {}).get("person_målt_pct", 0) or 0

    def cut_cred(n, who):
        for k in who:
            c = persons[k].get("troværdighed")
            if isinstance(c, dict):
                c["hotspots"] = sorted(c.get("hotspots", []), key=lambda h: -h.get("styrke", 0))[:n]
                c["verbale_markører"] = c.get("verbale_markører", [])[:n]
                c.pop("note", None)

    steps = [
        lambda: cut_events(12, list(persons)),
        lambda: cut_cred(6, list(persons)),
        lambda: [persons.pop(k) for k in sorted(others(), key=cov)[:-4]],
        lambda: cut_events(0, others()),
        lambda: d.get("tale") and d["tale"].update(udskrift=_cut_lines(d["tale"].get("udskrift"), 2000)),
        lambda: [persons[k].get("ansigt", {}).pop("action_units (kun aktive)", None) for k in others()],
        lambda: [persons.pop(k) for k in sorted(others(), key=cov)[:-2]],
        lambda: cut_cred(2, others()),
        lambda: cut_events(5, list(persons)),
        lambda: d.get("tale") and d["tale"].update(udskrift=_cut_lines(d["tale"].get("udskrift"), 800)),
    ]
    for step in steps:
        if len(_dump(d)) <= max_chars:
            break
        step()
    if len(persons) < len(clip.get("personer_i_intervallet") or {}):
        d["note"] = "Nogle personer og detaljer er udeladt for at holde beskeden kort."
    return d


def build_chat_system(clip: dict, max_chars: int = 200_000, focus: str = "generel") -> str:
    head = CREDIBILITY_CHAT if focus == "troværdighed" else CHAT_SYSTEM
    return head + _dump(fit_clip_data(clip, max_chars))


# Lokale modeller har begrænset hukommelse: hold data og samtale korte.
OLLAMA_CLIP_CHARS = 8_000
OLLAMA_BRIEF_CHARS = 7_000



def _cut_lines(lines, limit: int):
    """Forkorter udskriften linje for linje (aldrig midt i et navn), jævnt fordelt over intervallet."""
    if not isinstance(lines, list):
        return str(lines or "")[:limit]
    if sum(len(str(x)) + 4 for x in lines) <= limit:
        return lines
    n = len(lines)
    for keep in range(n, 0, -1):
        idx = sorted({round(i * (n - 1) / max(keep - 1, 1)) for i in range(keep)})
        pick = [lines[i] for i in idx]
        if sum(len(str(x)) + 4 for x in pick) <= limit:
            return pick + ["(udskriften er forkortet)"]
    return [str(lines[0])[:limit]]

def shrink_summary(summary: dict, max_chars: int) -> dict:
    """Kortere målinger til små lokale modeller (de mister overblikket og gentager sig ved for meget data)."""
    import copy

    d = copy.deepcopy(summary)
    a = d.get("ansigt") or {}
    aus = a.get("action_units (0-1)")
    steps = [
        lambda: d.__setitem__("hændelser", d.get("hændelser", [])[:15]),
        lambda: isinstance(aus, dict) and a.__setitem__(
            "action_units (0-1)", {k: v for k, v in aus.items() if ((v or {}).get("maks") or 0) >= 0.15}),
        lambda: d.get("tale") and d["tale"].update(udskrift=_cut_lines(d["tale"].get("udskrift"), 1500)),
        lambda: d.get("troværdighed") and d["troværdighed"].update(
            hotspots=[{**h, "signaler": h["signaler"][:6], "sagt": h["sagt"][:160]}
                      for h in sorted(d["troværdighed"]["hotspots"], key=lambda h: -h["styrke"])[:5]],
            verbale_markører=d["troværdighed"]["verbale_markører"][:6]),
        lambda: d.__setitem__("hændelser", d.get("hændelser", [])[:6]),
        lambda: d.get("tale") and d["tale"].update(udskrift=_cut_lines(d["tale"].get("udskrift"), 700)),
        lambda: a.pop("følelseskomposit (relative, sammenlign med hele klippet)", None),
    ]
    for step in steps:
        if len(_dump(d)) <= max_chars:
            break
        step()
    return d


def stop_repetition(chunks: Iterator[str], probe: int = 60) -> Iterator[str]:
    """Stopper strømmen, hvis modellen begynder at skrive det samme igen."""
    text = ""
    for c in chunks:
        text += c
        yield c
        if len(text) > 3 * probe:
            tail = text[-probe:]
            if text.find(tail) < len(text) - probe:
                yield "\n\n*(Stoppet her, fordi sprogmodellen begyndte at gentage sig.)*"
                return
OLLAMA_HISTORY_MESSAGES = 8


class EngineError(Exception):
    pass


class RuleEngine:
    name = "Regelbaseret (uden AI)"

    def stream(self, summary: dict, person_label: str, category: str, context: str,
               focus: str = "generel") -> Iterator[str]:
        text = describe_rules(summary)
        if focus == "troværdighed" and summary.get("troværdighed"):
            text = describe_credibility(summary["troværdighed"]) + "\n\n---\n\n" + text
        yield text

    def chat(self, system: str, history: list[dict]) -> Iterator[str]:
        raise EngineError("Chat kræver en sprogmodel. Vælg Ollama (gratis) eller Claude under Indstillinger.")


def _briefing_messages(summary, person_label, category, context, focus="generel"):
    system = CREDIBILITY_PROMPT if focus == "troværdighed" else SYSTEM_PROMPT
    return system, [{"role": "user", "content": build_user_prompt(summary, person_label, category, context, focus)}]


class OllamaEngine:
    name = "Ollama (lokal, gratis)"

    def __init__(self, model: str, host: str = "http://localhost:11434"):
        self.model = model
        self.host = host.rstrip("/")

    @staticmethod
    def list_models(host: str = "http://localhost:11434") -> list[str]:
        try:
            with urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=3) as r:
                data = json.loads(r.read().decode())
            return [m["name"] for m in data.get("models", [])]
        except (urllib.error.URLError, OSError, ValueError):
            return []

    def stream(self, summary: dict, person_label: str, category: str, context: str,
               focus: str = "generel") -> Iterator[str]:
        small = shrink_summary(summary, OLLAMA_BRIEF_CHARS)
        return self.chat(*_briefing_messages(small, person_label, category, context, focus), max_tokens=1100)

    def chat(self, system: str, history: list[dict], max_tokens: int = 800) -> Iterator[str]:
        return stop_repetition(self._chat(system, history, max_tokens))

    def _chat(self, system: str, history: list[dict], max_tokens: int) -> Iterator[str]:
        body = json.dumps({
            "model": self.model,
            "stream": True,
            # Større kontekstvindue end Ollamas standard, så målinger og udskrift kan være med.
            # Længdegrænse og gentagelsesstraf, så små modeller ikke går i ring.
            "options": {"temperature": 0.3, "num_ctx": 16384, "num_predict": max_tokens,
                        "repeat_penalty": 1.15, "repeat_last_n": 256},
            "messages": [{"role": "system", "content": system}] + history[-OLLAMA_HISTORY_MESSAGES:],
        }).encode()
        req = urllib.request.Request(self.host + "/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            resp = urllib.request.urlopen(req, timeout=300)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="ignore")
            if e.code == 404:
                raise EngineError(f"Modellen '{self.model}' er ikke hentet i Ollama. Kør i Terminal: ollama pull {self.model}") from e
            if "context length" in detail:
                raise EngineError("Beskeden er for lang til sprogmodellens hukommelse. Markér et kortere interval, "
                                  "start en ny samtale, eller skru 'Context length' op i Ollamas indstillinger.") from e
            raise EngineError(f"Ollama svarede med fejl {e.code}: {detail[:200]}") from e
        except (urllib.error.URLError, OSError) as e:
            raise EngineError("Kan ikke få forbindelse til Ollama. Er programmet Ollama startet? (Hent det på ollama.com)") from e
        with resp:
            for line in resp:
                if not line.strip():
                    continue
                msg = json.loads(line.decode())
                if msg.get("error"):
                    raise EngineError(msg["error"])
                chunk = msg.get("message", {}).get("content", "")
                if chunk:
                    yield chunk
                if msg.get("done"):
                    break


class ClaudeEngine:
    name = "Claude API (betalt, bedst kvalitet)"

    def __init__(self, api_key: str, model: str = "claude-opus-5-5"):
        if not api_key:
            raise EngineError("Der er ingen Claude API-nøgle. Indtast den under Indstillinger.")
        self.api_key = api_key
        self.model = model

    def stream(self, summary: dict, person_label: str, category: str, context: str,
               focus: str = "generel") -> Iterator[str]:
        return self.chat(*_briefing_messages(summary, person_label, category, context, focus))

    def chat(self, system: str, history: list[dict]) -> Iterator[str]:
        import anthropic

        client = anthropic.Anthropic(api_key=self.api_key)
        try:
            # Server-side fallback: hvis modellen afviser, prøver API'et automatisk en anden model.
            with client.beta.messages.stream(
                model=self.model,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                max_tokens=16000,
                thinking={"type": "adaptive"},
                output_config={"effort": "medium"},
                system=system,
                messages=history,
            ) as stream:
                for text in stream.text_stream:
                    yield text
                final = stream.get_final_message()
                if final.stop_reason == "refusal":
                    yield "\n\n_Claude afviste at skrive denne briefing._"
        except anthropic.AuthenticationError as e:
            raise EngineError("Claude API-nøglen blev afvist. Tjek den under Indstillinger.") from e
        except anthropic.RateLimitError as e:
            raise EngineError("Claude API: for mange forespørgsler eller ingen kredit tilbage. Prøv igen om lidt.") from e
        except anthropic.APIStatusError as e:
            raise EngineError(f"Claude API-fejl {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise EngineError("Ingen forbindelse til Claude API. Tjek internetforbindelsen.") from e
