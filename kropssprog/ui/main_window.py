"""Hovedvinduet."""
from __future__ import annotations

import json
import threading
import traceback
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressDialog, QPushButton, QSizePolicy, QSplitter, QStyle, QTabWidget, QTextBrowser,
    QToolBar, QVBoxLayout, QWidget,
)

from .. import paths
from ..analysis.features import compute_signals, detect_events
from ..analysis.pipeline import Analysis, Cancelled, analyze_video, video_key
from ..analysis.summary import describe_rules, fmt_t, summarize
from ..briefing.engines import CATEGORIES, ClaudeEngine, EngineError, OllamaEngine, RuleEngine
from .dialogs import ClipDialog, SettingsDialog
from .settings import ENGINE_LABELS, Settings
from .timeline import Lane, TimelineWidget
from .video_view import VideoView

PALETTE = ["#4cc9f0", "#f72585", "#ffd166", "#06d6a0", "#ff8c42", "#b388eb", "#90be6d", "#f94144",
           "#43aa8b", "#f8961e", "#577590", "#e5989b"]


# ---------------------------------------------------------------- baggrundsarbejde
class AnalysisWorker(QObject):
    progress = Signal(str, float)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, path: Path, fps: int):
        super().__init__()
        self.path = path
        self.fps = fps
        self.cancel = threading.Event()

    _last = -1.0

    def _report(self, f: float):
        if f - self._last >= 0.005 or f >= 1.0:
            self._last = f
            self.progress.emit("Analyserer kropssprog og ansigtsudtryk…", f)

    def run(self):
        try:
            self.progress.emit("Henter analysemodeller (kun første gang)…", 0.0)
            models = paths.ensure_models(lambda n, f: self.progress.emit("Henter analysemodeller…", f))
            self.progress.emit("Analyserer kropssprog og ansigtsudtryk…", 0.0)
            a = analyze_video(self.path, models["pose_landmarker_full.task"], models["face_landmarker.task"],
                              target_fps=self.fps, cancel=self.cancel,
                              progress=self._report)
            self.finished.emit(a)
        except Cancelled:
            self.failed.emit("")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.failed.emit(str(e))


class BriefingWorker(QObject):
    chunk = Signal(str)
    finished = Signal()
    failed = Signal(str)

    def __init__(self, engine, summary, label, category, context):
        super().__init__()
        self.args = (engine, summary, label, category, context)

    def run(self):
        engine, summary, label, category, context = self.args
        try:
            for c in engine.stream(summary, label, category, context):
                self.chunk.emit(c)
            self.finished.emit()
        except EngineError as e:
            self.failed.emit(str(e))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.failed.emit(f"Uventet fejl: {e}")


def _start(worker: QObject, owner: QObject) -> QThread:
    th = QThread(owner)
    worker.moveToThread(th)
    th.started.connect(worker.run)
    th.start()
    return th


# ---------------------------------------------------------------- video
class VideoSource:
    def __init__(self, path: str):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise IOError("Kan ikke åbne videoen")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        if self.fps <= 0 or self.fps > 240:
            self.fps = 25.0
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.next_frame = 0

    def read_at(self, t: float) -> tuple[np.ndarray | None, float]:
        target = int(round(t * self.fps))
        if self.count:
            target = min(max(target, 0), self.count - 1)
        if target != self.next_frame:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            self.next_frame = target
        return self.read_next()

    def read_next(self) -> tuple[np.ndarray | None, float]:
        ok, bgr = self.cap.read()
        if not ok:
            return None, self.next_frame / self.fps
        t = self.next_frame / self.fps
        self.next_frame += 1
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), t

    def close(self):
        self.cap.release()


# ---------------------------------------------------------------- vindue
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Kropssprog")
        self.resize(1400, 880)
        self.settings = Settings()
        self.analysis: Analysis | None = None
        self.analysis_dir: Path | None = None
        self.video: VideoSource | None = None
        self.signals: dict = {}
        self.events: dict = {}
        self.selected_pid: int | None = None
        self.position = 0.0
        self.play_end: float | None = None
        self._threads: list[QThread] = []
        self._briefing_text = ""
        self._last_summary: dict | None = None

        # --- værktøjslinje
        tb = QToolBar()
        tb.setMovable(False)
        tb.setIconSize(QSize(18, 18))
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.addToolBar(tb)
        st = self.style()
        a_open = QAction(st.standardIcon(QStyle.SP_DialogOpenButton), "Åbn klip…", self)
        a_open.setShortcut(QKeySequence.Open)
        a_open.triggered.connect(self.open_clip)
        tb.addAction(a_open)
        a_ctx = QAction("Kontekst…", self)
        a_ctx.triggered.connect(self.edit_context)
        tb.addAction(a_ctx)
        tb.addSeparator()
        self.a_skel = QAction("Skelet", self, checkable=True, checked=True)
        self.a_skel.toggled.connect(self._toggle_overlays)
        self.a_face = QAction("Ansigtskontur", self, checkable=True, checked=True)
        self.a_face.toggled.connect(self._toggle_overlays)
        tb.addAction(self.a_skel)
        tb.addAction(self.a_face)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        self.engine_label = QLabel()
        tb.addWidget(self.engine_label)
        a_set = QAction("Indstillinger…", self)
        a_set.setShortcut(QKeySequence("Ctrl+,"))
        a_set.triggered.connect(self.open_settings)
        tb.addAction(a_set)

        # --- video + kontroller + tidslinje
        self.view = VideoView()
        self.view.personClicked.connect(self.select_person)
        self.timeline = TimelineWidget()
        self.timeline.seekRequested.connect(self.seek)
        self.timeline.selectionChanged.connect(self._on_selection)
        self.timeline.personClicked.connect(self.select_person)

        self.play_btn = QPushButton()
        self.play_btn.setIcon(st.standardIcon(QStyle.SP_MediaPlay))
        self.play_btn.setToolTip("Afspil/pause (mellemrum)")
        self.play_btn.clicked.connect(self.toggle_play)
        self.play_sel_btn = QPushButton("Afspil markering")
        self.play_sel_btn.clicked.connect(self.play_selection)
        self.in_btn = QPushButton("Start her (I)")
        self.in_btn.clicked.connect(lambda: self._set_edge(True))
        self.out_btn = QPushButton("Slut her (O)")
        self.out_btn.clicked.connect(lambda: self._set_edge(False))
        self.all_btn = QPushButton("Markér hele klippet")
        self.all_btn.clicked.connect(self.select_all)
        self.time_label = QLabel("00:00.0 / 00:00.0")
        self.sel_label = QLabel("Ingen markering. Træk i tidslinjen for at markere et interval.")
        self.sel_label.setStyleSheet("color: #999;")
        ctl = QHBoxLayout()
        for w in (self.play_btn, self.time_label, self.play_sel_btn, self.in_btn, self.out_btn, self.all_btn):
            ctl.addWidget(w)
        ctl.addStretch(1)
        ctl.addWidget(self.sel_label)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(8, 8, 4, 8)
        ll.addWidget(self.view, 1)
        ll.addLayout(ctl)
        ll.addWidget(self.timeline)

        # --- højre panel
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(4, 8, 8, 8)
        self.clip_info = QLabel("Intet klip åbnet.")
        self.clip_info.setWordWrap(True)
        self.clip_info.setTextFormat(Qt.RichText)
        rl.addWidget(self.clip_info)
        rl.addWidget(QLabel("<b>Personer</b> <span style='color:#999'>(klik i videoen eller her · dobbeltklik for at omdøbe)</span>"))
        self.person_list = QListWidget()
        self.person_list.setMaximumHeight(150)
        self.person_list.itemClicked.connect(lambda it: self.select_person(it.data(Qt.UserRole)))
        self.person_list.itemDoubleClicked.connect(self.rename_person)
        rl.addWidget(self.person_list)
        self.brief_btn = QPushButton("Lav briefing")
        self.brief_btn.setEnabled(False)
        self.brief_btn.clicked.connect(self.make_briefing)
        rl.addWidget(self.brief_btn)
        self.tabs = QTabWidget()
        self.briefing = QTextBrowser()
        self.briefing.setOpenExternalLinks(True)
        self.briefing.setPlaceholderText("Vælg en person og markér et interval i tidslinjen.")
        self.measure = QPlainTextEdit()
        self.measure.setReadOnly(True)
        self.tabs.addTab(self.briefing, "Briefing")
        self.tabs.addTab(self.measure, "Målinger")
        rl.addWidget(self.tabs, 1)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([980, 420])
        self.setCentralWidget(split)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._update_engine_label()

    # ------------------------------------------------------------ åbn og analysér
    def open_clip(self):
        dlg = ClipDialog(self)
        if dlg.exec() != ClipDialog.Accepted:
            return
        path, category, context = dlg.values()
        self.load_clip(Path(path), category, context)

    def load_clip(self, path: Path, category: str = "andet", context: str = ""):
        self.stop()
        folder = paths.analyses_dir() / video_key(path)
        if (folder / "analyse.json").exists():
            try:
                a = Analysis.load(folder)
                a.meta["kategori"] = category
                a.meta["kontekst"] = context
                a.save_meta(folder)
                self._set_analysis(a, folder)
                return
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        worker = AnalysisWorker(path, self.settings.analysis_fps)
        prog = QProgressDialog("Forbereder…", "Annullér", 0, 1000, self)
        prog.setWindowTitle("Analyserer klip")
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        prog.setAutoClose(False)
        prog.setAutoReset(False)
        prog.canceled.connect(worker.cancel.set)
        self._job = {"prog": prog, "folder": folder, "name": path.name, "category": category, "context": context}
        # Slots er metoder på vinduet, så Qt kører dem i hovedtråden.
        worker.progress.connect(self._analysis_progress)
        worker.finished.connect(self._analysis_done)
        worker.failed.connect(self._analysis_failed)
        self._worker = worker
        self._analysis_thread = _start(worker, self)
        self._threads.append(self._analysis_thread)

    def _analysis_progress(self, txt: str, f: float):
        prog = self._job["prog"]
        prog.setLabelText(f"{txt}\n{self._job['name']}")
        prog.setValue(int(f * 1000))

    def _analysis_done(self, a: Analysis):
        self._job["prog"].close()
        self._analysis_thread.quit()
        a.meta = {"kategori": self._job["category"], "kontekst": self._job["context"], "navne": {}}
        a.save(self._job["folder"])
        self._set_analysis(a, self._job["folder"])

    def _analysis_failed(self, msg: str):
        self._job["prog"].close()
        self._analysis_thread.quit()
        if msg:
            QMessageBox.critical(self, "Analysen fejlede", msg)

    def _set_analysis(self, a: Analysis, folder: Path):
        if self.video:
            self.video.close()
        try:
            self.video = VideoSource(a.video_path)
        except IOError:
            QMessageBox.critical(self, "Fejl", f"Kan ikke åbne videoen:\n{a.video_path}")
            return
        self.analysis = a
        self.analysis_dir = folder
        aspect = a.width / max(a.height, 1)
        self.signals = {pid: compute_signals(p, a.times, aspect) for pid, p in a.persons.items()}
        self.events = {pid: detect_events(s) for pid, s in self.signals.items()}
        self.colors = {pid: QColor(PALETTE[(pid - 1) % len(PALETTE)]) for pid in a.persons}
        self.view.analysis = a
        self.view.colors = self.colors
        self.selected_pid = None
        self.view.selected_pid = None
        self._refresh_people()
        self.timeline.set_duration(a.duration)
        self.timeline.sel = None
        self.select_all()
        self.seek(0.0)
        self._update_clip_info()
        self.briefing.clear()
        self.measure.clear()
        self.setWindowTitle(f"Kropssprog – {Path(a.video_path).name}")
        if not a.persons:
            QMessageBox.information(self, "Ingen personer", "Der blev ikke fundet nogen personer i klippet.")

    def label(self, pid: int) -> str:
        names = (self.analysis.meta.get("navne") or {}) if self.analysis else {}
        return names.get(str(pid)) or f"Person {pid}"

    def _refresh_people(self):
        a = self.analysis
        self.person_list.clear()
        lanes = []
        labels = {}
        for pid, p in a.persons.items():
            lab = self.label(pid)
            labels[pid] = lab
            pm = QPixmap(12, 12)
            pm.fill(self.colors[pid])
            secs = p.present.sum() / max(a.analysis_fps, 1e-6)
            it = QListWidgetItem(QIcon(pm), f"{lab}   ·  synlig {secs:.0f} s")
            it.setData(Qt.UserRole, pid)
            self.person_list.addItem(it)
            runs = []
            pres = p.present
            start = None
            for i, v in enumerate(pres):
                if v and start is None:
                    start = i
                if (not v or i == len(pres) - 1) and start is not None:
                    end = i if v else i - 1
                    runs.append((float(a.times[start]), float(a.times[end]) + 1 / a.analysis_fps))
                    start = None
            evs = [(e.t0, e.t1, e.kind) for e in self.events.get(pid, []) if e.kind != "blink"]
            lanes.append(Lane(pid=pid, label=lab, color=self.colors[pid], runs=runs, events=evs))
        self.view.labels = labels
        self.timeline.set_lanes(lanes)
        self.timeline.set_selected_pid(self.selected_pid)

    def rename_person(self, item: QListWidgetItem):
        pid = item.data(Qt.UserRole)
        name, ok = QInputDialog.getText(self, "Omdøb person", "Navn eller rolle (fx \"Kandidat\"):", text=self.label(pid))
        if ok and self.analysis:
            self.analysis.meta.setdefault("navne", {})[str(pid)] = name.strip() or f"Person {pid}"
            self.analysis.save_meta(self.analysis_dir)
            self._refresh_people()
            self.view.update()

    def edit_context(self):
        if not self.analysis:
            return
        m = self.analysis.meta
        dlg = ClipDialog(self, path=self.analysis.video_path, category=m.get("kategori", "andet"),
                         context=m.get("kontekst", ""), edit_only=True)
        if dlg.exec() == ClipDialog.Accepted:
            _p, m["kategori"], m["kontekst"] = dlg.values()
            self.analysis.save_meta(self.analysis_dir)
            self._update_clip_info()

    def _update_clip_info(self):
        a = self.analysis
        if not a:
            return
        cat = CATEGORIES.get(a.meta.get("kategori", "andet"), "Andet")
        ctx = a.meta.get("kontekst") or "<i style='color:#999'>ingen kontekst (Kontekst… i værktøjslinjen)</i>"
        self.clip_info.setText(f"<b>{Path(a.video_path).name}</b> · {fmt_t(a.duration)}<br>"
                               f"<span style='color:#999'>Situation:</span> {cat}<br>"
                               f"<span style='color:#999'>Kontekst:</span> {ctx}")

    # ------------------------------------------------------------ afspilning
    def seek(self, t: float):
        if not self.video or not self.analysis:
            return
        rgb, t_real = self.video.read_at(t)
        self._show(rgb, t_real if rgb is not None else t)

    def _show(self, rgb, t: float):
        self.position = t
        idx = self.analysis.index_at(t)
        self.view.set_frame(rgb, idx)
        self.timeline.set_position(t)
        self.time_label.setText(f"{fmt_t(t)} / {fmt_t(self.analysis.duration)}")

    def toggle_play(self):
        if self.timer.isActive():
            self.stop()
        else:
            self.play_end = None
            self._play()

    def play_selection(self):
        if not self.timeline.sel:
            return
        self.seek(self.timeline.sel[0])
        self.play_end = self.timeline.sel[1]
        self._play()

    def _play(self):
        if not self.video:
            return
        if self.position >= self.analysis.duration - 0.05:
            self.seek(0)
        self.timer.start(int(1000 / self.video.fps))
        self.play_btn.setIcon(self.style().standardIcon(QStyle.SP_MediaPause))

    def stop(self):
        self.timer.stop()
        self.play_btn.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))

    def _tick(self):
        rgb, t = self.video.read_next()
        if rgb is None or (self.play_end is not None and t >= self.play_end):
            self.stop()
            return
        self._show(rgb, t)

    def keyPressEvent(self, e):
        k = e.key()
        if k == Qt.Key_Space:
            self.toggle_play()
        elif k == Qt.Key_I:
            self._set_edge(True)
        elif k == Qt.Key_O:
            self._set_edge(False)
        elif k in (Qt.Key_Left, Qt.Key_Right) and self.video:
            step = 1 / self.video.fps * (10 if e.modifiers() & Qt.ShiftModifier else 1)
            self.seek(self.position + (step if k == Qt.Key_Right else -step))
        else:
            super().keyPressEvent(e)

    # ------------------------------------------------------------ markering og personer
    def select_all(self):
        if self.analysis:
            self.timeline.set_selection(0.0, self.analysis.duration)

    def _set_edge(self, start: bool):
        if not self.analysis:
            return
        t0, t1 = self.timeline.sel or (0.0, self.analysis.duration)
        if start:
            t0 = self.position
            t1 = max(t1, t0 + 0.5)
        else:
            t1 = self.position
            t0 = min(t0, t1 - 0.5)
        self.timeline.set_selection(t0, t1)

    def _on_selection(self, t0: float, t1: float):
        self.sel_label.setText(f"Markeret: {fmt_t(t0)} – {fmt_t(t1)}  ({t1 - t0:.1f} s)")
        self._update_measurements()

    def select_person(self, pid: int):
        if not self.analysis or pid not in self.analysis.persons:
            return
        self.selected_pid = pid
        self.view.selected_pid = pid
        self.view.update()
        self.timeline.set_selected_pid(pid)
        for i in range(self.person_list.count()):
            it = self.person_list.item(i)
            if it.data(Qt.UserRole) == pid:
                self.person_list.setCurrentItem(it)
        self.brief_btn.setEnabled(True)
        self._update_measurements()
        self.make_briefing()

    def _current_summary(self) -> dict | None:
        if self.selected_pid is None or not self.analysis:
            return None
        t0, t1 = self.timeline.sel or (0.0, self.analysis.duration)
        return summarize(self.signals[self.selected_pid], self.events[self.selected_pid], t0, t1)

    def _update_measurements(self):
        s = self._current_summary()
        self.brief_btn.setText(f"Lav briefing om {self.label(self.selected_pid)}" if s else "Lav briefing")
        self.measure.setPlainText(json.dumps(s, ensure_ascii=False, indent=2) if s else "")

    # ------------------------------------------------------------ briefing
    def _engine(self):
        e = self.settings.engine
        if e == "claude":
            return ClaudeEngine(self.settings.api_key(), self.settings.claude_model)
        if e == "ollama":
            return OllamaEngine(self.settings.ollama_model, self.settings.ollama_host)
        return RuleEngine()

    def make_briefing(self):
        s = self._current_summary()
        if not s:
            return
        cov = s["dækning"]
        label = self.label(self.selected_pid)
        if cov["person_målt_pct"] == 0:
            self.briefing.setMarkdown(f"**{label}** er ikke synlig i det markerede interval. Markér et interval, hvor personen er med (de farvede felter i tidslinjen).")
            return
        try:
            engine = self._engine()
        except EngineError as e:
            self.briefing.setMarkdown(f"⚠️ {e}")
            return
        self._last_summary = s
        self._briefing_text = ""
        header = f"### {label} · {s['interval']['fra']}–{s['interval']['til']}\n\n"
        self.briefing.setMarkdown(header + f"_Skriver briefing med {engine.name}…_")
        self.brief_btn.setEnabled(False)
        self.tabs.setCurrentIndex(0)
        m = self.analysis.meta
        self._brief_header = header
        worker = BriefingWorker(engine, s, label, m.get("kategori", "andet"), m.get("kontekst", ""))
        worker.chunk.connect(self._brief_chunk)
        worker.finished.connect(self._brief_done)
        worker.failed.connect(self._brief_failed)
        self._bworker = worker
        self._brief_thread = _start(worker, self)
        self._threads.append(self._brief_thread)

    def _brief_chunk(self, c: str):
        self._briefing_text += c
        self.briefing.setMarkdown(self._brief_header + self._briefing_text)
        sb = self.briefing.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _brief_done(self):
        self._brief_thread.quit()
        self.brief_btn.setEnabled(True)

    def _brief_failed(self, msg: str):
        self._brief_thread.quit()
        self.brief_btn.setEnabled(True)
        self.briefing.setMarkdown(self._brief_header + f"⚠️ {msg}\n\n---\n\n" + describe_rules(self._last_summary))

    # ------------------------------------------------------------ diverse
    def open_settings(self):
        if SettingsDialog(self.settings, self).exec():
            self._update_engine_label()

    def _update_engine_label(self):
        e = self.settings.engine
        extra = f" ({self.settings.ollama_model})" if e == "ollama" else ""
        self.engine_label.setText(f"Briefing: {ENGINE_LABELS[e].split(' – ')[0]}{extra}   ")

    def _toggle_overlays(self):
        self.view.show_skeleton = self.a_skel.isChecked()
        self.view.show_face = self.a_face.isChecked()
        self.view.update()

    def closeEvent(self, e):
        self.stop()
        for th in self._threads:
            th.quit()
            th.wait(2000)
        if self.video:
            self.video.close()
        super().closeEvent(e)
