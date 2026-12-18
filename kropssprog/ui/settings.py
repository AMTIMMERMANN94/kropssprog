"""Brugerindstillinger. API-nøglen gemmes i macOS' nøglering (Keychain), aldrig i en fil."""
from __future__ import annotations

from PySide6.QtCore import QSettings

ENGINES = ("ollama", "claude", "regler")
ENGINE_LABELS = {
    "ollama": "Ollama – lokal AI, gratis",
    "claude": "Claude API – bedst kvalitet, betalt",
    "regler": "Regelbaseret – uden AI",
}
DEFAULT_OLLAMA_MODEL = "gemma3:4b"
DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
_KEYRING_SERVICE = "Kropssprog"
_KEYRING_USER = "anthropic_api_key"


class Settings:
    def __init__(self) -> None:
        self.q = QSettings("Kropssprog", "Kropssprog")

    @property
    def engine(self) -> str:
        v = self.q.value("engine", "ollama")
        return v if v in ENGINES else "ollama"

    @engine.setter
    def engine(self, v: str) -> None:
        self.q.setValue("engine", v)

    @property
    def ollama_model(self) -> str:
        return self.q.value("ollama_model", DEFAULT_OLLAMA_MODEL) or DEFAULT_OLLAMA_MODEL

    @ollama_model.setter
    def ollama_model(self, v: str) -> None:
        self.q.setValue("ollama_model", v)

    @property
    def ollama_host(self) -> str:
        return self.q.value("ollama_host", "http://localhost:11434") or "http://localhost:11434"

    @property
    def claude_model(self) -> str:
        return self.q.value("claude_model", DEFAULT_CLAUDE_MODEL) or DEFAULT_CLAUDE_MODEL

    @claude_model.setter
    def claude_model(self, v: str) -> None:
        self.q.setValue("claude_model", v)

    @property
    def analysis_fps(self) -> int:
        return int(self.q.value("analysis_fps_v2", 25))

    @analysis_fps.setter
    def analysis_fps(self, v: int) -> None:
        self.q.setValue("analysis_fps_v2", int(v))

    @property
    def analyze_audio(self) -> bool:
        return str(self.q.value("analyze_audio", "true")).lower() == "true"

    @analyze_audio.setter
    def analyze_audio(self, v: bool) -> None:
        self.q.setValue("analyze_audio", "true" if v else "false")

    @property
    def whisper_model(self) -> str:
        v = self.q.value("whisper_model", "small")
        return v if v in ("base", "small", "medium") else "small"

    @whisper_model.setter
    def whisper_model(self, v: str) -> None:
        self.q.setValue("whisper_model", v)

    # --- API-nøgle i Keychain ---
    def api_key(self) -> str:
        try:
            import keyring
            return keyring.get_password(_KEYRING_SERVICE, _KEYRING_USER) or ""
        except Exception:
            return ""

    def set_api_key(self, key: str) -> bool:
        try:
            import keyring
            if key:
                keyring.set_password(_KEYRING_SERVICE, _KEYRING_USER, key)
            else:
                try:
                    keyring.delete_password(_KEYRING_SERVICE, _KEYRING_USER)
                except Exception:
                    pass
            return True
        except Exception:
            return False
