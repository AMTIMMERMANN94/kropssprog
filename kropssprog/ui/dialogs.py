"""Dialoger: åbn klip (kategori + kontekst) og indstillinger."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from ..briefing.engines import CATEGORIES, FOCUS_MODES, OllamaEngine
from ..sources import is_url
from .settings import ENGINE_LABELS, ENGINES, Settings

VIDEO_FILTER = "Video (*.mp4 *.mov *.m4v *.avi *.mkv *.webm);;Alle filer (*)"


class ClipDialog(QDialog):
    """Vælg klip, kategori og en beskrivelse af situationen."""

    def __init__(self, parent=None, path: str = "", category: str = "andet", context: str = "",
                 edit_only: bool = False, focus: str = "generel"):
        super().__init__(parent)
        self.setWindowTitle("Rediger kontekst" if edit_only else "Åbn klip")
        self.setMinimumWidth(520)
        form = QFormLayout()

        self.path_edit = QLineEdit(path)
        self.path_edit.setPlaceholderText("https://www.youtube.com/watch?v=…")
        self.path_edit.setAccessibleName("Videofil eller link")
        self.path_edit.textChanged.connect(lambda _: self.error.hide())
        browse = QPushButton("Vælg fil…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.path_edit, 1)
        row.addWidget(browse)
        roww = QWidget()
        roww.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        self.error = QLabel()
        self.error.setWordWrap(True)
        from . import theme
        self.error.setStyleSheet(f"color: {'#ff8a80' if theme.current().dark else '#c5221f'};")
        self.error.hide()
        hint = QLabel("Indsæt et link til en video (fx YouTube), eller vælg en fil på din Mac.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        if not edit_only:
            form.addRow("Video:", roww)
            form.addRow("", hint)
            form.addRow("", self.error)

        self.category = QComboBox()
        for key, label in CATEGORIES.items():
            self.category.addItem(label, key)
        i = self.category.findData(category)
        self.category.setCurrentIndex(max(i, 0))
        form.addRow("Situation:", self.category)

        self.focus = QComboBox()
        for key, label in FOCUS_MODES.items():
            self.focus.addItem(label, key)
        self.focus.setCurrentIndex(max(self.focus.findData(focus), 0))
        self.focus.setAccessibleName("Analysefokus")
        form.addRow("Analysefokus:", self.focus)
        fhint = QLabel("Troværdighed finder steder, hvor ord, stemme, ansigt og krop afviger fra personens "
                       "normale niveau samtidig. Det viser, hvor man bør se nærmere, ikke om nogen lyver.")
        fhint.setObjectName("muted")
        fhint.setWordWrap(True)
        form.addRow("", fhint)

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
        src = self.path_edit.text().strip()
        if not self.edit_only and not (is_url(src) or Path(src).is_file()):
            self.error.setText("⚠︎ Indsæt et link, der starter med https://, eller vælg en videofil med knappen Vælg fil…"
                               if src else "⚠︎ Indsæt et link, eller vælg en videofil med knappen Vælg fil…")
            self.error.show()
            self.path_edit.setFocus()
            return
        self.accept()

    def values(self) -> tuple[str, str, str]:
        return self.path_edit.text().strip(), self.category.currentData(), self.context.toPlainText().strip()

    def focus_value(self) -> str:
        return self.focus.currentData()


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
        self.ollama_hint.setObjectName("muted")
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
        note.setObjectName("muted")
        form.addRow("", note)

        self.fps = QSpinBox()
        self.fps.setRange(5, 30)
        self.fps.setValue(settings.analysis_fps)
        self.fps.setSuffix(" billeder/sek")
        form.addRow("Analysetæthed:", self.fps)
        fps_note = QLabel("Højere giver bedre mikroudtryk, men tager længere tid. Gælder nye analyser.")
        fps_note.setWordWrap(True)
        fps_note.setObjectName("muted")
        form.addRow("", fps_note)

        self.audio = QCheckBox("Analysér tale og lyd")
        self.audio.setChecked(settings.analyze_audio)
        form.addRow("Tale:", self.audio)
        self.whisper = QComboBox()
        for key, label in (("base", "Hurtig (base)"), ("small", "Anbefalet (small)"), ("medium", "Mest præcis, langsom (medium)")):
            self.whisper.addItem(label, key)
        self.whisper.setCurrentIndex(max(self.whisper.findData(settings.whisper_model), 0))
        form.addRow("Transskription:", self.whisper)
        w_note = QLabel("Talen skrives ned lokalt med Whisper. Modellen hentes første gang (150–1500 MB).")
        w_note.setObjectName("muted")
        w_note.setWordWrap(True)
        form.addRow("", w_note)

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
        self.s.analyze_audio = self.audio.isChecked()
        self.s.whisper_model = self.whisper.currentData()
        key = self.api_key.text().strip()
        if key != self.s.api_key():
            self.s.set_api_key(key)
        self.accept()
