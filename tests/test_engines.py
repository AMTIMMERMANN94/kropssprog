import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from kropssprog.briefing.engines import EngineError, OllamaEngine, RuleEngine, build_user_prompt

SUMMARY = {"interval": {"fra": "00:00.0", "til": "00:10.0", "sekunder": 10.0},
           "dækning": {"person_målt_pct": 100, "ansigt_målt_pct": 100, "krop_målt_pct": 0},
           "hændelser_antal": {}, "hændelser": []}


class FakeOllama(BaseHTTPRequestHandler):
    received = {}

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"models": [{"name": "gemma3:4b"}]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.received = body
        if body["model"] != "gemma3:4b":
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"error":"model not found"}')
            return
        self.send_response(200)
        self.end_headers()
        for part in ("Kort ", "sagt."):
            self.wfile.write((json.dumps({"message": {"content": part}, "done": False}) + "\n").encode())
        self.wfile.write((json.dumps({"message": {"content": ""}, "done": True}) + "\n").encode())

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), FakeOllama)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_ollama_streams_and_sends_context(server):
    eng = OllamaEngine("gemma3:4b", server)
    out = "".join(eng.stream(SUMMARY, "Kandidat", "interview", "Jobsamtale"))
    assert out == "Kort sagt."
    user = FakeOllama.received["messages"][1]["content"]
    assert "Jobsamtale" in user and "Kandidat" in user and "Interview" in user


def test_ollama_lists_models(server):
    assert OllamaEngine.list_models(server) == ["gemma3:4b"]


def test_ollama_missing_model(server):
    with pytest.raises(EngineError, match="ollama pull"):
        list(OllamaEngine("findes-ikke", server).stream(SUMMARY, "P", "andet", ""))


def test_ollama_not_running():
    with pytest.raises(EngineError, match="Ollama"):
        list(OllamaEngine("gemma3:4b", "http://127.0.0.1:9").stream(SUMMARY, "P", "andet", ""))


def test_rule_engine_and_prompt():
    assert "Interval" in "".join(RuleEngine().stream(SUMMARY, "P", "andet", ""))
    assert "(ingen kontekst angivet)" in build_user_prompt(SUMMARY, "P", "andet", "")


def test_ollama_chat_keeps_history(server):
    from kropssprog.briefing.engines import build_chat_system
    eng = OllamaEngine("gemma3:4b", server)
    system = build_chat_system({"klip": "test", "tale": {"udskrift": ["00:01 Person 1: hej"]}})
    hist = [{"role": "user", "content": "Hvad sker der?"}, {"role": "assistant", "content": "Noget."},
            {"role": "user", "content": "Og så?"}]
    assert "".join(eng.chat(system, hist)) == "Kort sagt."
    msgs = FakeOllama.received["messages"]
    assert msgs[0]["role"] == "system" and "Person 1: hej" in msgs[0]["content"]
    assert [m["content"] for m in msgs[1:]] == ["Hvad sker der?", "Noget.", "Og så?"]
    assert FakeOllama.received["options"]["num_ctx"] >= 8192


def test_rule_engine_chat_explains():
    with pytest.raises(EngineError, match="Ollama"):
        RuleEngine().chat("", [])


def test_fit_clip_data_shrinks_to_budget():
    from kropssprog.briefing.engines import build_chat_system, fit_clip_data
    ev = [{"t": f"00:{i:02d}", "tekst": "muligt mikroudtryk: vrede"} for i in range(25)]
    persons = {f"Person {i}": {"dækning": {"person_målt_pct": i}, "krop": {"x": 1},
                               "ansigt": {"action_units (kun aktive)": {f"AU{j}": j for j in range(15)}},
                               "hændelser": list(ev)} for i in range(1, 15)}
    clip = {"valgt_person": "Person 3", "personer_i_intervallet": persons,
            "tale": {"udskrift": "ord " * 2000}}
    small = fit_clip_data(clip, 8000)
    assert "Person 3" in small["personer_i_intervallet"]
    assert len(build_chat_system(clip, 8000)) < 12000
    assert len(clip["personer_i_intervallet"]) == 14  # originalen er uændret


def test_stop_repetition_cuts_loops():
    from kropssprog.briefing.engines import stop_repetition
    para = "**Samlet indtryk:** Personen viser flere samtidige afvigelser omkring spørgsmålet om lønnen. "
    out = "".join(stop_repetition(iter([para[i:i + 7] for i in range(0, len(para), 7)] * 5)))
    assert out.count("Samlet indtryk") <= 2
    assert "gentage sig" in out
    normal = "".join(stop_repetition(iter(["Kort sagt: rolig. ", "Krop: åben holdning. ", "Ansigt: smiler ofte."])))
    assert "gentage" not in normal


def test_shrink_summary_for_small_models():
    from kropssprog.briefing.engines import _dump, shrink_summary
    s = {"hændelser": [f"00:{i:02d} smil" for i in range(60)], "tale": {"udskrift": "ord " * 3000},
         "troværdighed": {"hotspots": [{"styrke": i, "signaler": ["a: b"] * 12, "sagt": "x" * 400} for i in range(12)],
                          "verbale_markører": [{"tid": "00:01", "hvad": "x"}] * 20}}
    small = shrink_summary(s, 7000)
    assert len(_dump(small)) < len(_dump(s))
    assert len(small["troværdighed"]["hotspots"]) <= 5
    assert len(s["hændelser"]) == 60
