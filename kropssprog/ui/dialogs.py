"""Dialoger: åbn klip (kategori + kontekst) og indstillinger."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from ..briefing.engines import CATEGORIES, OllamaEngine
from .settings import ENGINE_LABELS, ENGINES, Settings

VIDEO_FILTER = "Video (*.mp4 *.mov *.m4v *.avi *.mkv *.webm);;Alle filer (*)"


class ClipDialog(QDialog):
    """Vælg klip, kategori og en beskrivelse af situationen."""

    def __init__(self, parent=None, path: str = "", category: str = "andet", context: str = "",
                 edit_only: bool = False):
        super().__init__(parent)
        self.setWindowTitle("Rediger kontekst" if edit_only else "Åbn videoklip")
        self.setMinimumWidth(520)
        form = QFormLayout()

        self.path_edit = QLineEdit(path)
        self.path_edit.setPlaceholderText("Vælg en videofil…")
        browse = QPushButton("Vælg…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.path_edit, 1)
        row.addWidget(browse)
        roww = QWidget()
        roww.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        if not edit_only:
            form.addRow("Videoklip:", roww)

        self.category = QComboBox()
        for key, label in CATEGORIES.items():
            self.category.addItem(label, key)
        i = self.category.findData(category)
        self.category.setCurrentIndex(max(i, 0))
        form.addRow("Situation:", self.category)

        self.context = QPlainTextEdit(context)
        self.context.setPlaceholderText(
            "Beskriv situationen, så AI'en kan tolke bedre. Fx: \"Jobsamtale. Personen til venstre er "
            "kandidaten, til højre intervieweren. Ved 01:20 spørges der ind til et tidligere job.\"")
        self.context.setMinimumHeight(110)
        form.addRow("Kontekst:", self.context)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Gem" if edit_only else "Analysér")
        buttons.button(QDialogButtonBox.Cancel).setText("Annullér")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        self.edit_only = edit_only
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(buttons)

    def _browse(self):
        p, _ = QFileDialog.getOpenFileName(self, "Vælg videoklip", str(Path.home()), VIDEO_FILTER)
        if p:
            self.path_edit.setText(p)

    def _accept(self):
        if not self.edit_only and not Path(self.path_edit.text()).is_file():
            self.path_edit.setFocus()
            self.path_edit.setStyleSheet("border: 1px solid #d33;")
            return
        self.accept()

    def values(self) -> tuple[str, str, str]:
        return self.path_edit.text(), self.category.currentData(), self.context.toPlainText().strip()


class SettingsDialog(QDialog):
    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.s = settings
        self.setWindowTitle("Indstillinger")
        self.setMinimumWidth(520)
        form = QFormLayout()

        self.engine = QComboBox()
        for e in ENGINES:
            self.engine.addItem(ENGINE_LABELS[e], e)
        self.engine.setCurrentIndex(ENGINES.index(settings.engine))
        form.addRow("Briefing-motor:", self.engine)

        self.ollama_model = QComboBox()
        self.ollama_model.setEditable(True)
        models = OllamaEngine.list_models(settings.ollama_host)
        for m in models:
            self.ollama_model.addItem(m)
        self.ollama_model.setCurrentText(settings.ollama_model)
        form.addRow("Ollama-model:", self.ollama_model)
        hint = ("Ollama kører ikke eller har ingen modeller. Installér fra ollama.com og kør i Terminal:\n"
                f"ollama pull {settings.ollama_model}") if not models else f"{len(models)} model(ler) fundet i Ollama."
        self.ollama_hint = QLabel(hint)
        self.ollama_hint.setWordWrap(True)
        self.ollama_hint.setStyleSheet("color: #888;")
        form.addRow("", self.ollama_hint)

        self.api_key = QLineEdit(settings.api_key())
        self.api_key.setEchoMode(QLineEdit.Password)
        self.api_key.setPlaceholderText("sk-ant-… (kun hvis du vælger Claude)")
        form.addRow("Claude API-nøgle:", self.api_key)
        self.claude_model = QComboBox()
        self.claude_model.setEditable(True)
        for m in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"):
            self.claude_model.addItem(m)
        self.claude_model.setCurrentText(settings.claude_model)
        form.addRow("Claude-model:", self.claude_model)
        note = QLabel("Nøglen gemmes i macOS' nøglering. Kun talmålinger sendes til Claude, aldrig video eller billeder.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #888;")
        form.addRow("", note)

        self.fps = QSpinBox()
        self.fps.setRange(5, 30)
        self.fps.setValue(settings.analysis_fps)
        self.fps.setSuffix(" billeder/sek")
        form.addRow("Analysetæthed:", self.fps)
        fps_note = QLabel("Højere giver bedre mikroudtryk, men tager længere tid. Gælder nye analyser.")
        fps_note.setWordWrap(True)
        fps_note.setStyleSheet("color: #888;")
        form.addRow("", fps_note)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Gem")
        buttons.button(QDialogButtonBox.Cancel).setText("Annullér")
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(buttons)

    def _save(self):
        self.s.engine = self.engine.currentData()
        self.s.ollama_model = self.ollama_model.currentText().strip()
        self.s.claude_model = self.claude_model.currentText().strip()
        self.s.analysis_fps = self.fps.value()
        key = self.api_key.text().strip()
        if key != self.s.api_key():
            self.s.set_api_key(key)
        self.accept()
