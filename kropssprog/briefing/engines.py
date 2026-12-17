"""Briefing-motorer: lokal sprogmodel via Ollama (gratis), Claude API eller regelbaseret."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Iterator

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
**Forbehold:** én linje."""


def build_user_prompt(summary: dict, person_label: str, category: str, context: str) -> str:
    cat = CATEGORIES.get(category, category)
    focus = CATEGORY_FOCUS.get(category, CATEGORY_FOCUS["andet"])
    ctx = context.strip() or "(ingen kontekst angivet)"
    return (
        f"Situation: {cat}\n"
        f"Brugerens beskrivelse af klippet: {ctx}\n"
        f"Fokus for denne type situation: {focus}\n\n"
        f"Person: {person_label}\n"
        f"Målinger for det markerede interval (JSON). 'interval' er værdien i perioden, 'hele_klippet' er personens baseline:\n"
        f"{json.dumps(summary, ensure_ascii=False, indent=1)}\n\n"
        f"Skriv briefingen om {person_label} i dette interval."
    )


CHAT_SYSTEM = """Du er ekspert i nonverbal kommunikation, kropssprog, ansigtsudtryk (FACS) og samtaleanalyse. Brugeren analyserer et videoklip og stiller spørgsmål om personerne og situationen. Svar på dansk, konkret og kort (typisk 50-200 ord), med tidspunkter (mm:ss) når det er relevant.

Regler:
- Byg på målingerne og udskriften nedenfor. Sig tydeligt, hvis data ikke kan besvare spørgsmålet.
- Skeln mellem målt og tolket. Kropssprog afslører ikke løgn eller tanker; påstå aldrig, at nogen lyver.
- Sammenlign med personens eget niveau i hele klippet.
- Taleren i udskriften er gættet ud fra mundbevægelser og kan være forkert.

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

    steps = [
        lambda: cut_events(12, list(persons)),
        lambda: [persons.pop(k) for k in sorted(others(), key=cov)[:-4]],
        lambda: cut_events(0, others()),
        lambda: d.get("tale") and d["tale"].update(udskrift=str(d["tale"].get("udskrift", ""))[:2000]),
        lambda: [persons[k].get("ansigt", {}).pop("action_units (kun aktive)", None) for k in others()],
        lambda: [persons.pop(k) for k in sorted(others(), key=cov)[:-2]],
        lambda: cut_events(5, list(persons)),
        lambda: d.get("tale") and d["tale"].update(udskrift=str(d["tale"].get("udskrift", ""))[:800]),
    ]
    for step in steps:
        if len(_dump(d)) <= max_chars:
            break
        step()
    if len(persons) < len(clip.get("personer_i_intervallet") or {}):
        d["note"] = "Nogle personer og detaljer er udeladt for at holde beskeden kort."
    return d


def build_chat_system(clip: dict, max_chars: int = 200_000) -> str:
    return CHAT_SYSTEM + _dump(fit_clip_data(clip, max_chars))


# Lokale modeller har begrænset hukommelse: hold data og samtale korte.
OLLAMA_CLIP_CHARS = 8_000
OLLAMA_HISTORY_MESSAGES = 8


class EngineError(Exception):
    pass


class RuleEngine:
    name = "Regelbaseret (uden AI)"

    def stream(self, summary: dict, person_label: str, category: str, context: str) -> Iterator[str]:
        yield describe_rules(summary)

    def chat(self, system: str, history: list[dict]) -> Iterator[str]:
        raise EngineError("Chat kræver en sprogmodel. Vælg Ollama (gratis) eller Claude under Indstillinger.")


def _briefing_messages(summary, person_label, category, context):
    return SYSTEM_PROMPT, [{"role": "user", "content": build_user_prompt(summary, person_label, category, context)}]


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

    def stream(self, summary: dict, person_label: str, category: str, context: str) -> Iterator[str]:
        return self.chat(*_briefing_messages(summary, person_label, category, context))

    def chat(self, system: str, history: list[dict]) -> Iterator[str]:
        body = json.dumps({
            "model": self.model,
            "stream": True,
            # Større kontekstvindue end Ollamas standard, så målinger og udskrift kan være med.
            "options": {"temperature": 0.3, "num_ctx": 16384},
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

    def stream(self, summary: dict, person_label: str, category: str, context: str) -> Iterator[str]:
        return self.chat(*_briefing_messages(summary, person_label, category, context))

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
