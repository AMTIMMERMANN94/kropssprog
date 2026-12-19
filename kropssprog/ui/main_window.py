"""Hovedvinduet."""
from __future__ import annotations

import html
import re
import json
import shutil
import ssl
import threading
import traceback
import urllib.error
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QFont, QIcon, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
    QMenu, QMessageBox, QProgressDialog, QPushButton, QSizePolicy, QSplitter, QStackedWidget, QStyle,
    QTabWidget, QTextBrowser, QToolBar, QToolButton, QVBoxLayout, QWidget,
)

from .. import paths
from ..analysis.audio import AUDIO_VERSION, AudioResult, analyze_audio
from ..analysis.credibility import analyze as analyze_credibility
from ..analysis.credibility import describe_credibility, summarize_credibility
from ..analysis.features import compute_signals, detect_events
from ..analysis.pipeline import Analysis, Cancelled, analyze_video, video_key
from ..analysis.summary import describe_rules, fmt_t, summarize, summarize_speech
from ..briefing.engines import (CATEGORIES, FOCUS_MODES, OLLAMA_CLIP_CHARS, ClaudeEngine, EngineError, OllamaEngine,
                                RuleEngine, build_chat_system)
from ..sources import DownloadError, download_video, ffmpeg_exe, is_url, url_key
from . import theme
from .dialogs import ClipDialog, SettingsDialog
from .settings import ENGINE_LABELS, Settings
from .timeline import SPEECH_PID, Lane, TimelineLegend, TimelineWidget
from .video_view import VideoView

PALETTE = ["#38bdf8", "#f472b6", "#facc15", "#34d399", "#fb923c", "#a78bfa", "#a3e635", "#f87171",
           "#2dd4bf", "#fbbf24", "#818cf8", "#fda4af"]


def friendly_error(e: BaseException) -> str:
    """Fejltekst, der siger hvad der skete, og hvad man kan gøre."""
    if isinstance(e, DownloadError):
        return str(e)
    if isinstance(e, (urllib.error.URLError, ssl.SSLError)):
        return "Analysemodellerne kunne ikke hentes. Tjek internetforbindelsen, og prøv igen."
    if isinstance(e, IOError) and "Kan ikke åbne" in str(e):
        return ("Videoen kunne ikke åbnes. Formatet understøttes måske ikke. "
                "Eksportér den som MP4 (H.264), fx med QuickTime, og prøv igen.")
    return f"Analysen stoppede uventet ({e}). Prøv igen. Sker det igen, så send denne tekst til udvikleren."


# ---------------------------------------------------------------- baggrundsarbejde
class AnalysisWorker(QObject):
    progress = Signal(str, float)
    finished = Signal(object, object)
    failed = Signal(str)

    def __init__(self, source: str, folder: Path, fps: int, audio: bool, whisper: str,
                 existing: Analysis | None = None):
        super().__init__()
        self.source, self.folder, self.fps = source, folder, fps
        self.audio, self.whisper, self.existing = audio, whisper, existing
        self.cancel = threading.Event()
        self._last = -1.0
        self._stage = ""

    def _report(self, f: float):
        if f - self._last >= 0.005 or f >= 1.0 or f < self._last:
            self._last = f
            self.progress.emit(self._stage, f)

    def _set_stage(self, text: str):
        self._stage, self._last = text, -1.0
        self.progress.emit(text, 0.0)

    def run(self):
        try:
            a = self.existing
            title = None
            if a is None:
                video = Path(self.source)
                if is_url(self.source):
                    self._set_stage("Henter videoen…")
                    video, title = download_video(self.source, self.folder, self._report)
                self._set_stage("Gør analysemodellerne klar…")
                models = paths.ensure_models(lambda n, f: self._report(f))
                self._set_stage("Analyserer kropssprog og ansigtsudtryk…")
                a = analyze_video(video, models["pose_landmarker_full.task"], models["face_landmarker.task"],
                                  target_fps=self.fps, cancel=self.cancel, progress=self._report,
                                  embed_model=models["mobilenet_v3_large.tflite"],
                                  face_id_model=models.get(paths.FACE_ID_MODEL),
                                  expr_model=models.get("enet_b0_8_best_vgaf.onnx"),
                                  face_check_model=models.get("blaze_face_short_range.tflite"))
                a.meta["titel"] = title or video.name
                a.meta["kilde"] = self.source
            audio = None
            if self.audio:
                self._set_stage("Analyserer tale og lyd…")

                def ap(text, f):
                    if text != self._stage:
                        self._set_stage(text)
                    self._report(f)
                try:
                    audio = analyze_audio(Path(a.video_path), a, ffmpeg_exe(), self.whisper,
                                          paths.app_support_dir() / "whisper", ap)
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    audio = AudioResult(language=None, note=f"Lyden kunne ikke analyseres: {e}", version=0)  # prøves igen
            self.finished.emit(a, audio)
        except Cancelled:
            self.failed.emit("")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.failed.emit(friendly_error(e))


class StreamWorker(QObject):
    """Kører en tekstgenerator (briefing eller chat) i baggrunden."""
    chunk = Signal(str)
    finished = Signal()
    failed = Signal(str)

    def __init__(self, make_iter):
        super().__init__()
        self.make_iter = make_iter
        self.cancelled = False

    def run(self):
        try:
            for c in self.make_iter():
                if self.cancelled:      # en ny briefing er startet; denne stoppes
                    break
                self.chunk.emit(c)
            self.finished.emit()
        except EngineError as e:
            self.failed.emit(str(e))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.failed.emit(f"Der skete en uventet fejl ({e}). Prøv igen.")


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

    def read_at(self, t: float):
        target = int(round(t * self.fps))
        if self.count:
            target = min(max(target, 0), self.count - 1)
        if target != self.next_frame:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            self.next_frame = target
        return self.read_next()

    def read_next(self):
        ok, bgr = self.cap.read()
        if not ok:
            return None, self.next_frame / self.fps
        t = self.next_frame / self.fps
        self.next_frame += 1
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), t

    def close(self):
        self.cap.release()


# ---------------------------------------------------------------- små byggeklodser
def card(*widgets, spacing: int = 6) -> QFrame:
    f = QFrame()
    f.setObjectName("card")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(12, 10, 12, 12)
    lay.setSpacing(spacing)
    for w in widgets:
        if isinstance(w, QWidget):
            lay.addWidget(w)
        else:
            lay.addLayout(w)
    return f


def label(text: str = "", obj: str | None = None, wrap: bool = True) -> QLabel:
    lab = QLabel(text)
    if obj:
        lab.setObjectName(obj)
    lab.setWordWrap(wrap)
    return lab


def media_icon(kind: str) -> QIcon:
    """Afspil/pause-ikon i temaets tekstfarve, så det er synligt i både lyst og mørkt tema."""
    from PySide6.QtCore import QPointF, QRectF
    from PySide6.QtGui import QPainter
    pm = QPixmap(32, 32)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(theme.current().text))
    if kind == "play":
        p.drawPolygon([QPointF(11, 7), QPointF(26, 16), QPointF(11, 25)])
    else:
        p.drawRoundedRect(QRectF(9, 7, 5, 18), 1.5, 1.5)
        p.drawRoundedRect(QRectF(18, 7, 5, 18), 1.5, 1.5)
    p.end()
    return QIcon(pm)


def tabular(font: QFont) -> QFont:
    f = QFont(font)
    try:
        f.setFeature(QFont.Tag("tnum"), 1)
    except Exception:  # noqa: BLE001
        pass
    return f


def summary_html(s: dict) -> str:
    """Målingerne som læsbare tabeller i stedet for rå JSON."""
    t = theme.current()

    def val(v):
        if isinstance(v, float):
            return f"{v:.2f}"
        return "–" if v is None else html.escape(str(v))

    def table(rows, head):
        h = "".join(f"<th align='left' style='padding:3px 8px;color:{t.muted}'>{x}</th>" for x in head)
        body = "".join("<tr>" + "".join(f"<td style='padding:3px 8px'>{c}</td>" for c in r) + "</tr>" for r in rows)
        return f"<table cellspacing='0' width='100%'><tr>{h}</tr>{body}</table>"

    out = [f"<p><b>Interval {s['interval']['fra']}–{s['interval']['til']}</b> · {s['interval']['sekunder']} s · "
           f"ansigt målt {s['dækning']['ansigt_målt_pct']} %, krop {s['dækning']['krop_målt_pct']} %</p>"]
    cred = s.get("troværdighed")
    if cred:
        out.append("<h4>Troværdighed: steder værd at undersøge</h4>")
        if cred["hotspots"]:
            out.append(table([[time_link(h["tid"]), str(len(h["kanaler"])), html.escape("; ".join(x.split(": ", 1)[1] for x in h["signaler"][:5])),
                               html.escape(h["sagt"][:120])] for h in cred["hotspots"]],
                             ["Tid", "Kanaler", "Tegn", "Sagt"]))
        else:
            out.append("<p>Ingen steder, hvor flere kanaler afviger samtidig.</p>")
        for m in cred["modsætninger_mellem_ord_og_krop"]:
            out.append(f"<p>{html.escape(m['tid'])}: {html.escape(m['hvad'])}</p>")
    if s.get("krop"):
        out.append("<h4>Krop</h4>")
        out.append(table([[html.escape(k.replace('_', ' ')), val(v['interval']), val(v['hele_klippet'])]
                          for k, v in s["krop"].items()], ["Mål", "Interval", "Hele klippet"]))
    a = s.get("ansigt")
    if a:
        out.append("<h4>Ansigt: action units (0–1)</h4>")
        out.append(table([[html.escape(k), val(v['gns']), val(v['maks']), val(v['hele_klippet_gns'])]
                          for k, v in a["action_units (0-1)"].items()], ["AU", "Gns.", "Maks.", "Hele klippet"]))
        out.append("<h4>Følelseskomposit</h4>")
        out.append(table([[html.escape(k), html.escape(v['kombination']), val(v['gns']), val(v['maks']),
                           val(v['hele_klippet_gns'])]
                          for k, v in a["følelseskomposit (relative, sammenlign med hele klippet)"].items()],
                         ["Udtryk", "FACS", "Gns.", "Maks.", "Hele klippet"]))
        rows = []
        for k, v in a.items():
            if isinstance(v, dict) and "interval" in v:
                rows.append([html.escape(k.replace('_', ' ')), val(v['interval']), val(v['hele_klippet'])])
            elif not isinstance(v, dict):
                rows.append([html.escape(k.replace('_', ' ')), val(v), ""])
        out.append("<h4>Hoved, blik og blink</h4>")
        out.append(table(rows, ["Mål", "Interval", "Hele klippet"]))
    tale = s.get("tale")
    if tale and tale.get("personens_stemme"):
        st = tale["personens_stemme"]
        out.append("<h4>Stemme</h4>")
        out.append(table([[k.replace('_', ' '), val(st['interval'][k]), val(st['hele_klippet'][k])]
                          for k in st["interval"]], ["Mål", "Interval", "Hele klippet"]))
    if s.get("hændelser"):
        out.append("<h4>Hændelser</h4><ul>" + "".join(f"<li>{html.escape(e)}</li>" for e in s["hændelser"]) + "</ul>")
    return "".join(out)


_TIME_RE = re.compile(r"(?<![\w:.\[])(\d{1,3}):([0-5]\d)(?:\.(\d)\d?)?"
                      r"(?:\s*[–-]\s*(\d{1,3}):([0-5]\d)(?:\.(\d)\d?)?)?(?![\d:])")


def time_link(text: str) -> str:
    """Et tidsrum som HTML-link (til tabellerne under Målinger)."""
    md = linkify_times(text)
    m = re.fullmatch(r"\[(.+)\]\((tid:[^)]+)\)", md)
    return f"<nobr><a href='{m.group(2)}'>{html.escape(m.group(1))}</a></nobr>" if m else html.escape(text)


def linkify_times(md: str) -> str:
    """Gør tidspunkter (mm:ss eller mm:ss–mm:ss) til links, der springer til stedet i videoen."""
    def sec(m, i):
        return int(m.group(i)) * 60 + int(m.group(i + 1)) + (int(m.group(i + 2)) / 10 if m.group(i + 2) else 0)

    def rep(m):
        if re.search(r"\bkl\.?\s*$", m.string[max(0, m.start() - 5):m.start()], re.I):
            return m.group(0)  # et klokkeslæt, ikke et sted i klippet
        t0 = sec(m, 1)
        href = f"tid:{t0:.1f}" + (f"-{sec(m, 4):.1f}" if m.group(4) else "")
        return f"[{m.group(0)}]({href})"
    return _TIME_RE.sub(rep, md)


def compact_summary(s: dict) -> dict:
    """Kortere udgave af målingerne til chatten, så flere personer kan være med."""
    c = {k: s[k] for k in ("interval", "dækning", "krop", "hændelser_antal") if k in s}
    a = s.get("ansigt")
    if a:
        aus = {k: v for k, v in a["action_units (0-1)"].items() if (v["maks"] or 0) >= 0.15}
        c["ansigt"] = {**{k: v for k, v in a.items() if k != "action_units (0-1)"}, "action_units (kun aktive)": aus}
    c["hændelser"] = s.get("hændelser", [])[:25]
    return c


# ---------------------------------------------------------------- vindue
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Kropssprog")
        self.resize(1440, 900)
        self.setMinimumSize(1000, 640)
        self.settings = Settings()
        self.analysis: Analysis | None = None
        self.analysis_dir: Path | None = None
        self.audio: AudioResult | None = None
        self.video: VideoSource | None = None
        self.signals: dict = {}
        self._cred_cache: dict = {}
        self.events: dict = {}
        self.colors: dict = {}
        self.selected_pid: int | None = None
        self.position = 0.0
        self.play_end: float | None = None
        self._threads: list[QThread] = []
        self._briefing_text = ""
        self._last_summary: dict | None = None
        self.chat_history: list[dict] = []
        self._chat_reply = ""

        # --- værktøjslinje
        tb = QToolBar("Værktøjer")
        tb.setMovable(False)
        tb.setIconSize(QSize(16, 16))
        tb.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.addToolBar(tb)
        a_open = QAction("Åbn klip…", self)
        a_open.setShortcut(QKeySequence.Open)
        a_open.triggered.connect(self.open_clip)
        tb.addAction(a_open)
        self.recent_btn = QToolButton()
        self.recent_btn.setText("Seneste klip")
        self.recent_btn.setPopupMode(QToolButton.InstantPopup)
        self.recent_menu = QMenu(self)
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        self.recent_btn.setMenu(self.recent_menu)
        tb.addWidget(self.recent_btn)
        self.a_ctx = QAction("Rediger kontekst…", self)
        self.a_ctx.triggered.connect(self.edit_context)
        tb.addAction(self.a_ctx)
        tb.addSeparator()
        self.a_skel = QAction("Vis skelet", self, checkable=True, checked=True)
        self.a_skel.toggled.connect(self._toggle_overlays)
        self.a_face = QAction("Vis ansigtskontur", self, checkable=True, checked=True)
        self.a_face.toggled.connect(self._toggle_overlays)
        tb.addAction(self.a_skel)
        tb.addAction(self.a_face)
        tb.addSeparator()
        self.a_cred = QAction("Troværdighed", self, checkable=True, checked=False)
        self.a_cred.setToolTip("Find steder, hvor ord, stemme, ansigt og krop afviger fra personens normale niveau "
                               "samtidig (mulige tegn på løgn). Viser hvor man bør se nærmere, ikke om nogen lyver.")
        self.a_cred.toggled.connect(self._toggle_credibility)
        tb.addAction(self.a_cred)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        self.engine_label = label(obj="muted", wrap=False)
        tb.addWidget(self.engine_label)
        a_set = QAction("Indstillinger…", self)
        a_set.setShortcut(QKeySequence("Ctrl+,"))
        a_set.triggered.connect(self.open_settings)
        tb.addAction(a_set)
        self.a_delete = QAction("Slet analyse…", self)
        self.a_delete.triggered.connect(self.delete_analysis)
        tb.addAction(self.a_delete)

        # --- video eller tom tilstand
        self.view = VideoView()
        self.view.setAccessibleName("Video. Klik på en person for at vælge personen.")
        self.view.personClicked.connect(self.select_person)
        empty = QWidget()
        empty.setAutoFillBackground(True)
        pal = empty.palette()
        pal.setColor(empty.backgroundRole(), QColor("#111113"))
        empty.setPalette(pal)
        el = QVBoxLayout(empty)
        el.addStretch(1)
        et = label("Analysér kropssprog i et videoklip", "emptyTitle")
        et.setAlignment(Qt.AlignCenter)
        ex = label("Åbn en videofil eller indsæt et YouTube-link. Appen finder personerne\n"
                   "og måler krop, ansigt og tale, så du kan få en briefing om hver person.", "emptyText", wrap=False)
        ex.setAlignment(Qt.AlignCenter)
        eb = QPushButton("Åbn klip…")
        eb.setObjectName("primary")
        eb.clicked.connect(self.open_clip)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(eb)
        row.addStretch(1)
        el.addWidget(et)
        el.addWidget(ex, 0, Qt.AlignHCenter)
        el.addSpacing(8)
        el.addLayout(row)
        el.addStretch(1)
        self.stage = QStackedWidget()
        self.stage.addWidget(empty)
        self.stage.addWidget(self.view)

        # --- afspilning og tidslinje
        st = self.style()
        self.play_btn = QPushButton()
        self.play_btn.setIcon(media_icon("play"))
        self.play_btn.setAccessibleName("Afspil")
        self.play_btn.setToolTip("Afspil eller pause (mellemrum)")
        self.play_btn.clicked.connect(self.toggle_play)
        self.time_label = label("00:00.0 / 00:00.0", wrap=False)
        self.time_label.setFont(tabular(self.time_label.font()))
        self.speed = QComboBox()
        for txt, v in (("1× normal", 1.0), ("0,5× langsom", 0.5), ("0,25× slowmotion", 0.25), ("0,1× meget langsom", 0.1)):
            self.speed.addItem(txt, v)
        self.speed.setAccessibleName("Afspilningshastighed")
        self.speed.setToolTip("Afspilningshastighed. Slowmotion gør det lettere at se mikroudtryk. Genvej: S skifter hastighed.")
        self.speed.currentIndexChanged.connect(self._speed_changed)
        self.play_sel_btn = QPushButton("Afspil markering")
        self.play_sel_btn.clicked.connect(self.play_selection)
        self.in_btn = QPushButton("Markér start (I)")
        self.in_btn.clicked.connect(lambda: self._set_edge(True))
        self.out_btn = QPushButton("Markér slut (O)")
        self.out_btn.clicked.connect(lambda: self._set_edge(False))
        self.all_btn = QPushButton("Markér hele klippet")
        self.all_btn.clicked.connect(self.select_all)
        self.sel_label = label("Træk i tidslinjen for at markere et interval.", "muted", wrap=False)
        self.sel_label.setFont(tabular(self.sel_label.font()))
        ctl = QHBoxLayout()
        ctl.setSpacing(8)
        ctl.addWidget(self.play_btn)
        ctl.addWidget(self.time_label)
        ctl.addWidget(self.speed)
        ctl.addSpacing(12)
        for w in (self.play_sel_btn, self.in_btn, self.out_btn, self.all_btn):
            ctl.addWidget(w)
        ctl.addStretch(1)
        ctl.addWidget(self.sel_label)
        self.timeline = TimelineWidget()
        self.timeline.seekRequested.connect(self.seek)
        self.timeline.selectionChanged.connect(self._on_selection)
        self.timeline.personClicked.connect(self.select_person)
        self.legend = TimelineLegend()
        self.player_controls = QWidget()
        pcl = QVBoxLayout(self.player_controls)
        pcl.setContentsMargins(0, 0, 0, 0)
        pcl.setSpacing(6)
        pcl.addLayout(ctl)
        pcl.addWidget(self.timeline)
        pcl.addWidget(self.legend)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(12, 12, 6, 12)
        ll.setSpacing(10)
        ll.addWidget(self.stage, 1)
        ll.addWidget(self.player_controls)

        # --- højre panel
        self.clip_title = label("Intet klip åbnet", "title")
        self.clip_info = label(obj="muted")
        self.clip_info.setTextFormat(Qt.RichText)
        self.clip_info.setOpenExternalLinks(True)
        clip_card = card(self.clip_title, self.clip_info, spacing=4)

        self.person_list = QListWidget()
        self.person_list.setAccessibleName("Personer i klippet")
        self.person_list.setFixedHeight(36)
        self.person_list.currentItemChanged.connect(self._list_changed)
        self.person_list.itemDoubleClicked.connect(self.rename_person)
        rename_hint = label("Vælg en person i videoen eller listen. Dobbeltklik for at give personen et navn.", "muted")
        self.brief_btn = QPushButton("Lav briefing")
        self.brief_btn.setObjectName("primary")
        self.brief_btn.setEnabled(False)
        self.brief_btn.clicked.connect(self.make_briefing)
        people_card = card(label("Personer", "heading"), self.person_list, rename_hint, self.brief_btn)

        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(False)
        self.briefing = QTextBrowser()
        self.briefing.setOpenLinks(False)
        self.briefing.anchorClicked.connect(self._link_clicked)
        self.briefing.setPlaceholderText("Vælg en person og markér et interval i tidslinjen. Briefingen vises her.")
        self.tabs.addTab(self.briefing, "Briefing")

        chat_w = QWidget()
        cl = QVBoxLayout(chat_w)
        cl.setContentsMargins(0, 0, 0, 8)
        self.chat_view = QTextBrowser()
        self.chat_view.setOpenLinks(False)
        self.chat_view.anchorClicked.connect(self._link_clicked)
        self.chat_view.setPlaceholderText(
            "Stil spørgsmål om klippet. Svarene bygger på målingerne af krop, ansigt og tale i det markerede interval.")
        self.chat_input = QLineEdit()
        self.chat_input.setPlaceholderText("Fx: Hvordan reagerede hun, da lønnen blev nævnt?")
        self.chat_input.setAccessibleName("Spørgsmål til chatten")
        self.chat_input.returnPressed.connect(self.send_chat)
        self.chat_send = QPushButton("Send")
        self.chat_send.clicked.connect(self.send_chat)
        self.chat_clear = QPushButton("Ny samtale")
        self.chat_clear.clicked.connect(self.clear_chat)
        crow = QHBoxLayout()
        crow.setContentsMargins(8, 0, 8, 0)
        crow.addWidget(self.chat_input, 1)
        crow.addWidget(self.chat_send)
        crow.addWidget(self.chat_clear)
        cl.addWidget(self.chat_view, 1)
        cl.addLayout(crow)
        self.tabs.addTab(chat_w, "Chat")

        self.transcript = QListWidget()
        self.transcript.setAccessibleName("Udskrift af talen")
        self.transcript.setWordWrap(True)
        self.transcript.itemActivated.connect(self._transcript_seek)
        self.transcript.itemClicked.connect(self._transcript_seek)
        self.tabs.addTab(self.transcript, "Tale")

        self.measure = QTextBrowser()
        self.measure.setOpenLinks(False)
        self.measure.anchorClicked.connect(self._link_clicked)
        self.measure.setPlaceholderText("Vælg en person for at se de målte værdier.")
        self.tabs.addTab(self.measure, "Målinger")

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(6, 12, 12, 12)
        rl.setSpacing(12)
        rl.addWidget(clip_card)
        rl.addWidget(people_card)
        rl.addWidget(self.tabs, 1)

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([1000, 440])
        self.setCentralWidget(split)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._update_engine_label()
        self._set_loaded(False)

    def _set_loaded(self, loaded: bool):
        self.stage.setCurrentIndex(1 if loaded else 0)
        self.player_controls.setVisible(loaded)
        self.a_ctx.setEnabled(loaded)
        self.a_delete.setEnabled(loaded)
        self.a_cred.setEnabled(loaded)
        for w in (self.chat_input, self.chat_send, self.chat_clear):
            w.setEnabled(loaded)

    # ------------------------------------------------------------ åbn og analysér
    def open_clip(self):
        dlg = ClipDialog(self)
        if dlg.exec() != ClipDialog.Accepted:
            return
        src, category, context = dlg.values()
        self.load_clip(src, category, context, focus=dlg.focus_value())

    def load_clip(self, source, category: str = "andet", context: str = "", keep_meta: bool = False,
                  focus: str = "generel"):
        self._pending_focus = focus
        source = str(source)
        self.stop()
        folder = paths.analyses_dir() / (url_key(source) if is_url(source) else video_key(Path(source)))
        if (folder / "analyse.json").exists():
            try:
                a = Analysis.load(folder)
                if not keep_meta:
                    a.meta["kategori"] = category
                    a.meta["kontekst"] = context
                    a.meta["fokus"] = focus
                    a.save_meta(folder)
                audio = AudioResult.load(folder / "audio.json") if (folder / "audio.json").exists() else None
                self._set_analysis(a, folder, audio)
                # Ældre lydanalyser laves om, så talerne kobles med stemmegenkendelse.
                if (audio is None or audio.version < AUDIO_VERSION) and self.settings.analyze_audio:
                    self._run_worker(AnalysisWorker(source, folder, self.settings.analysis_fps, True,
                                                    self.settings.whisper_model, existing=a),
                                     folder, category, context, a.meta.get("titel", ""))
                return
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        worker = AnalysisWorker(source, folder, self.settings.analysis_fps, self.settings.analyze_audio,
                                self.settings.whisper_model)
        name = source if is_url(source) else Path(source).name
        self._run_worker(worker, folder, category, context, name)

    def _run_worker(self, worker: AnalysisWorker, folder: Path, category: str, context: str, name: str):
        prog = QProgressDialog("Forbereder…", "Annullér", 0, 1000, self)
        prog.setWindowTitle("Analyserer klip")
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        prog.setMinimumWidth(460)
        prog.setAutoClose(False)
        prog.setAutoReset(False)
        prog.canceled.connect(worker.cancel.set)
        self._job = {"prog": prog, "folder": folder, "name": name, "category": category, "context": context,
                     "audio_only": worker.existing is not None}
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

    def _analysis_done(self, a: Analysis, audio):
        self._job["prog"].close()
        self._analysis_thread.quit()
        folder = self._job["folder"]
        if not self._job["audio_only"]:
            a.meta.update({"kategori": self._job["category"], "kontekst": self._job["context"], "navne": {},
                           "fokus": getattr(self, "_pending_focus", "generel")})
            a.save(folder)
        if audio is not None:
            audio.save(folder / "audio.json")
        elif not self._job["audio_only"]:
            # En gammel lydanalyse hører til den gamle personnummerering.
            (folder / "audio.json").unlink(missing_ok=True)
        self._set_analysis(a, folder, audio)

    def _analysis_failed(self, msg: str):
        self._job["prog"].close()
        self._analysis_thread.quit()
        if msg:
            QMessageBox.warning(self, "Analysen kunne ikke gennemføres", msg)

    def _set_analysis(self, a: Analysis, folder: Path, audio: AudioResult | None):
        if self.video:
            self.video.close()
        try:
            self.video = VideoSource(a.video_path)
        except IOError:
            QMessageBox.warning(self, "Videoen kunne ikke åbnes",
                                f"Videoen findes ikke længere på {a.video_path}. Åbn klippet igen fra dets nye placering.")
            return
        self.analysis = a
        self.analysis_dir = folder
        self.audio = audio
        aspect = a.width / max(a.height, 1)
        self.signals = {pid: compute_signals(p, a.times, aspect) for pid, p in a.persons.items()}
        self.events = {pid: detect_events(s) for pid, s in self.signals.items()}
        self._cred_cache = {}
        self.a_cred.blockSignals(True)
        self.a_cred.setChecked(self.focus() == "troværdighed")
        self.a_cred.blockSignals(False)
        self.colors = {pid: QColor(PALETTE[(pid - 1) % len(PALETTE)]) for pid in a.persons}
        self.view.analysis = a
        self.view.colors = self.colors
        self.selected_pid = None
        self.view.selected_pid = None
        self._refresh_people()
        self._fill_transcript()
        self.timeline.set_duration(a.duration)
        self.timeline.sel = None
        self._set_loaded(True)
        self.select_all()
        self.seek(0.0)
        self._update_clip_info()
        self.briefing.clear()
        self.measure.clear()
        self.clear_chat()
        self.brief_btn.setEnabled(False)
        self.brief_btn.setText("Lav briefing")
        self.setWindowTitle(f"Kropssprog – {a.meta.get('titel') or Path(a.video_path).name}")
        if not a.persons:
            QMessageBox.information(self, "Ingen personer fundet",
                                    "Der blev ikke fundet personer i klippet. Prøv et klip, hvor personerne er tydeligt synlige.")

    def label(self, pid: int | None) -> str:
        if pid is None:
            return ""
        names = (self.analysis.meta.get("navne") or {}) if self.analysis else {}
        return names.get(str(pid)) or f"Person {pid}"

    def _labels(self) -> dict[int, str]:
        return {pid: self.label(pid) for pid in (self.analysis.persons if self.analysis else {})}

    def _refresh_people(self):
        a = self.analysis
        self.person_list.blockSignals(True)
        self.person_list.clear()
        lanes = []
        if self.audio and self.audio.segments:
            runs = [(s.start, s.end) for s in self.audio.segments]
            cols = [self.colors.get(s.speaker, QColor("#9ca3af")) for s in self.audio.segments]
            texts = [f"{self.label(s.speaker) if s.speaker else 'Ukendt taler'}: {s.text}" for s in self.audio.segments]
            lanes.append(Lane(pid=SPEECH_PID, label="Tale", color=QColor("#9ca3af"), runs=runs,
                              run_colors=cols, run_texts=texts))
        for pid, p in a.persons.items():
            lab = self.label(pid)
            pm = QPixmap(12, 12)
            pm.fill(self.colors[pid])
            secs = p.present.sum() / max(a.analysis_fps, 1e-6)
            it = QListWidgetItem(QIcon(pm), f"{lab}  ·  synlig {secs:.0f} s")
            it.setData(Qt.UserRole, pid)
            self.person_list.addItem(it)
            if pid == self.selected_pid:
                self.person_list.setCurrentItem(it)
            runs = []
            start = None
            pres = p.present
            for i, v in enumerate(pres):
                if v and start is None:
                    start = i
                if (not v or i == len(pres) - 1) and start is not None:
                    end = i if v else i - 1
                    runs.append((float(a.times[start]), float(a.times[end]) + 1 / a.analysis_fps))
                    start = None
            evs = [(e.t0, e.t1, e.kind, e.text) for e in self.events.get(pid, []) if e.kind != "blink"]
            if self.focus() == "troværdighed":
                for h in self.credibility(pid).hotspots:
                    evs.append((h["t0"], h["t1"], "hotspot",
                                "Sted værd at undersøge: " + "; ".join(x.split(": ", 1)[1] for x in h["signaler"][:4])))
            lanes.append(Lane(pid=pid, label=lab, color=self.colors[pid], runs=runs, events=evs))
        self.person_list.blockSignals(False)
        rows = max(self.person_list.count(), 1)
        self.person_list.setFixedHeight(min(rows * 30 + 6, 180))
        self.view.labels = self._labels()
        self.timeline.set_lanes(lanes)
        self.timeline.set_selected_pid(self.selected_pid)

    def _fill_transcript(self):
        self.transcript.clear()
        au = self.audio
        if au is None or not au.segments:
            if au is None:
                msg = ("Tale og lyd er slået fra under Indstillinger." if not self.settings.analyze_audio
                       else "Talen er ikke analyseret endnu.")
            else:
                msg = au.note or "Der blev ikke fundet tale i klippet."
            it = QListWidgetItem(msg)
            it.setFlags(Qt.NoItemFlags)
            self.transcript.addItem(it)
            return
        for s in au.segments:
            who = self.label(s.speaker) if s.speaker else "Ukendt taler"
            if s.speaker and not s.speaker_sure:
                who += " (?)"
            it = QListWidgetItem(f"{fmt_t(s.start)}  {who}: {s.text}")
            it.setData(Qt.UserRole, float(s.start))
            it.setToolTip("Klik for at hoppe til stedet i videoen")
            if s.speaker in self.colors:
                pm = QPixmap(10, 10)
                pm.fill(self.colors[s.speaker])
                it.setIcon(QIcon(pm))
            self.transcript.addItem(it)

    def _transcript_seek(self, it: QListWidgetItem):
        t = it.data(Qt.UserRole)
        if t is not None:
            self.seek(float(t))

    def _list_changed(self, it, _prev):
        if it is not None:
            self.select_person(it.data(Qt.UserRole), from_list=True)

    def rename_person(self, item: QListWidgetItem):
        pid = item.data(Qt.UserRole)
        name, ok = QInputDialog.getText(self, "Giv personen et navn", "Navn eller rolle, fx \u201dKandidat\u201d:",
                                        text=self.label(pid))
        if ok and self.analysis:
            new = name.strip() or f"Person {pid}"
            old = self.label(pid)
            if any(self.label(q) == new for q in self.analysis.persons if q != pid):
                QMessageBox.information(self, "Navnet er i brug",
                                        f"En anden person hedder allerede \u201d{new}\u201d. Vælg et andet navn, så personerne ikke blandes sammen.")
                return
            self.analysis.meta.setdefault("navne", {})[str(pid)] = new
            if self.chat_history and new != old:
                # Fortæl sprogmodellen om navneskiftet, så tidligere svar ikke blandes sammen.
                self.chat_history.append({"role": "user", "content": f"(Bemærk: {old} hedder nu {new}.)"})
                self.chat_history.append({"role": "assistant", "content": f"Forstået, {old} kaldes nu {new}."})
            self.analysis.save_meta(self.analysis_dir)
            self._refresh_people()
            self._fill_transcript()
            self._update_measurements()
            self.view.update()

    def edit_context(self):
        if not self.analysis:
            return
        m = self.analysis.meta
        dlg = ClipDialog(self, path=self.analysis.video_path, category=m.get("kategori", "andet"),
                         context=m.get("kontekst", ""), edit_only=True, focus=self.focus())
        if dlg.exec() == ClipDialog.Accepted:
            _p, m["kategori"], m["kontekst"] = dlg.values()
            self.set_focus(dlg.focus_value())
            self.analysis.save_meta(self.analysis_dir)
            self._update_clip_info()

    def _update_clip_info(self):
        a = self.analysis
        if not a:
            return
        t = theme.current()
        title = a.meta.get("titel") or Path(a.video_path).name
        self.clip_title.setText(title)
        self.clip_title.setToolTip(title)
        cat = CATEGORIES.get(a.meta.get("kategori", "andet"), "Andet")
        ctx = html.escape(a.meta.get("kontekst") or "") or "Ingen kontekst. Tilføj den under Rediger kontekst…"
        src = a.meta.get("kilde", "")
        link = f" · <a href='{html.escape(src)}' style='color:{t.link}'>Åbn på YouTube</a>" if is_url(src) else ""
        lang = f" · tale: {self.audio.language}" if self.audio and self.audio.language else ""
        foc = " · <b>troværdighedsanalyse</b>" if self.focus() == "troværdighed" else ""
        self.clip_info.setText(f"{fmt_t(a.duration)} · {html.escape(cat)}{foc}{lang}{link}"
                               f"<br><span style='color:{t.text}'>{ctx}</span>")

    # ------------------------------------------------------------ seneste og slet
    def _fill_recent(self):
        self.recent_menu.clear()
        items = []
        for f in paths.analyses_dir().glob("*/analyse.json"):
            try:
                info = json.loads(f.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            meta = info.get("meta", {})
            title = meta.get("titel") or Path(info.get("video_path", "")).name
            items.append((f.stat().st_mtime, title, meta.get("kilde") or info.get("video_path"), meta))
        if not items:
            act = self.recent_menu.addAction("Ingen analyserede klip endnu")
            act.setEnabled(False)
            return
        for _m, title, src, meta in sorted(items, key=lambda x: -x[0])[:15]:
            act = self.recent_menu.addAction(title)
            act.triggered.connect(lambda _=False, s=src, m=meta: self.load_clip(
                s, m.get("kategori", "andet"), m.get("kontekst", ""), keep_meta=True))

    def delete_analysis(self):
        if not self.analysis or not self.analysis_dir:
            return
        title = self.analysis.meta.get("titel") or Path(self.analysis.video_path).name
        downloaded = (self.analysis_dir / "video.mp4").exists()
        body = "Målinger, udskrift og navne på personer slettes fra din Mac."
        body += " Den hentede video slettes også." if downloaded else " Selve videofilen slettes ikke."
        box = QMessageBox(QMessageBox.Warning, f"Slet analysen af \u201d{title}\u201d?", body, parent=self)
        delete = box.addButton("Slet analyse", QMessageBox.DestructiveRole)
        cancel = box.addButton("Annullér", QMessageBox.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        if box.clickedButton() is not delete:
            return
        self.stop()
        if self.video:
            self.video.close()
            self.video = None
        shutil.rmtree(self.analysis_dir, ignore_errors=True)
        self.analysis = None
        self.analysis_dir = None
        self.audio = None
        self.view.analysis = None
        self.view.image = None
        self.person_list.clear()
        self.transcript.clear()
        self.briefing.clear()
        self.measure.clear()
        self.clear_chat()
        self.timeline.set_lanes([])
        self.clip_title.setText("Intet klip åbnet")
        self.clip_info.setText("")
        self.brief_btn.setEnabled(False)
        self.setWindowTitle("Kropssprog")
        self._set_loaded(False)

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
        self.timer.start(self._frame_ms())
        self.play_btn.setIcon(media_icon("pause"))
        self.play_btn.setAccessibleName("Pause")

    def _frame_ms(self) -> int:
        return max(1, int(round(1000 / (self.video.fps * (self.speed.currentData() or 1.0)))))

    def _speed_changed(self, _i=None):
        if self.timer.isActive() and self.video:
            self.timer.setInterval(self._frame_ms())

    def stop(self):
        self.timer.stop()
        self.play_btn.setIcon(media_icon("play"))
        self.play_btn.setAccessibleName("Afspil")

    def _tick(self):
        rgb, t = self.video.read_next()
        if rgb is None or (self.play_end is not None and t >= self.play_end):
            self.stop()
            return
        self._show(rgb, t)

    def keyPressEvent(self, e):
        if self.chat_input.hasFocus():
            return super().keyPressEvent(e)
        k = e.key()
        if k == Qt.Key_Space:
            self.toggle_play()
        elif k == Qt.Key_I:
            self._set_edge(True)
        elif k == Qt.Key_O:
            self._set_edge(False)
        elif k == Qt.Key_S:
            self.speed.setCurrentIndex((self.speed.currentIndex() + 1) % self.speed.count())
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
        self.sel_label.setText(f"Markeret {fmt_t(t0)}–{fmt_t(t1)} ({t1 - t0:.1f} s)")
        self._update_measurements()

    def select_person(self, pid: int, from_list: bool = False):
        if not self.analysis or pid not in self.analysis.persons:
            return
        self.selected_pid = pid
        self.view.selected_pid = pid
        self.view.update()
        self.timeline.set_selected_pid(pid)
        if not from_list:
            self.person_list.blockSignals(True)
            for i in range(self.person_list.count()):
                it = self.person_list.item(i)
                if it.data(Qt.UserRole) == pid:
                    self.person_list.setCurrentItem(it)
            self.person_list.blockSignals(False)
        self.brief_btn.setEnabled(True)
        self._update_measurements()
        self.make_briefing()

    def _interval(self) -> tuple[float, float]:
        return self.timeline.sel or (0.0, self.analysis.duration)

    def _summary_for(self, pid: int) -> dict:
        t0, t1 = self._interval()
        s = summarize(self.signals[pid], self.events[pid], t0, t1)
        tale = summarize_speech(self.audio, pid, t0, t1, self._labels())
        if tale:
            s["tale"] = tale
        s["placering"] = self.position_text(pid)
        if self.focus() == "troværdighed":
            s["troværdighed"] = summarize_credibility(self.credibility(pid), t0, t1)
        return s

    def _link_clicked(self, url: QUrl):
        """Klik på et tidspunkt i briefing, chat eller målinger: spring dertil og markér det."""
        if url.scheme() != "tid":
            QDesktopServices.openUrl(url)
            return
        parts = [float(x) for x in url.path().split("-") if x]
        if not parts or not self.analysis:
            return
        self.stop()
        t0 = min(max(0.0, parts[0]), self.analysis.duration)
        if len(parts) > 1 and parts[1] > t0:
            self.timeline.set_selection(t0, min(parts[1], self.analysis.duration))
        self.seek(t0)

    def position_text(self, pid: int) -> str:
        """Hvor personen typisk står i billedet, så sprogmodellen kan koble navne til brugerens beskrivelse."""
        p = self.analysis.persons[pid]
        t0, t1 = self._interval()
        t = self.analysis.times
        m = p.present & (t >= t0) & (t <= t1)
        if not m.any():
            m = p.present
        if not m.any():
            return "ukendt"
        cx = float(np.nanmedian((p.bbox[m, 0] + p.bbox[m, 2]) / 2))
        w = float(np.nanmedian(p.bbox[m, 2] - p.bbox[m, 0]))
        side = "til venstre" if cx < 0.4 else "til højre" if cx > 0.6 else "i midten"
        size = "fylder meget af billedet (nærbillede)" if w > 0.45 else "fylder lidt af billedet" if w < 0.2 else "mellemstor i billedet"
        secs = (p.present & (t >= t0) & (t <= t1)).sum() / max(self.analysis.analysis_fps, 1e-6)
        return f"typisk {side} i billedet, {size}, synlig {secs:.0f} s af intervallet"

    # ------------------------------------------------------------ troværdighed
    def focus(self) -> str:
        return (self.analysis.meta.get("fokus") if self.analysis else None) or "generel"

    def set_focus(self, focus: str):
        if not self.analysis or focus == self.focus():
            return
        self.analysis.meta["fokus"] = focus
        self.analysis.save_meta(self.analysis_dir)
        self.a_cred.blockSignals(True)
        self.a_cred.setChecked(focus == "troværdighed")
        self.a_cred.blockSignals(False)
        self._refresh_people()
        self._update_measurements()
        self._update_clip_info()

    def _toggle_credibility(self, on: bool):
        if not self.analysis:
            self.a_cred.setChecked(False)
            return
        self.set_focus("troværdighed" if on else "generel")

    def credibility(self, pid: int):
        key = (pid, id(self.audio))
        if key not in self._cred_cache:
            self._cred_cache[key] = analyze_credibility(self.signals[pid], self.events[pid], self.audio, pid,
                                                        self.analysis.duration)
        return self._cred_cache[key]

    def _current_summary(self) -> dict | None:
        if self.selected_pid is None or not self.analysis:
            return None
        return self._summary_for(self.selected_pid)

    def _update_measurements(self):
        s = self._current_summary()
        what = "troværdighedsanalyse af" if self.focus() == "troværdighed" else "briefing om"
        self.brief_btn.setText(f"Lav {what} {self.label(self.selected_pid)}" if s else "Lav briefing")
        if s:
            self.measure.setHtml(summary_html(s))
        else:
            self.measure.clear()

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
        name = self.label(self.selected_pid)
        header = f"### {name} · {s['interval']['fra']}–{s['interval']['til']}\n\n"
        self._brief_header = header
        if s["dækning"]["person_målt_pct"] == 0:
            self.briefing.setMarkdown(header + f"{name} er ikke synlig i det markerede interval. "
                                      "Markér et interval, hvor personen er med (de farvede felter i tidslinjen).")
            return
        try:
            engine = self._engine()
        except EngineError as e:
            self.briefing.setMarkdown(header + f"⚠︎ {e}\n\n---\n\n" + describe_rules(s))
            return
        self._cancel_briefing()
        self._last_summary = s
        self._briefing_text = ""
        self._autoscroll = not isinstance(engine, RuleEngine)
        self.briefing.setMarkdown(header + f"*Skriver briefing med {engine.name}…*")
        self.brief_btn.setEnabled(False)
        self.tabs.setCurrentIndex(0)
        m = self.analysis.meta
        cat, ctx = m.get("kategori", "andet"), m.get("kontekst", "")
        focus = self.focus()
        worker = StreamWorker(lambda: engine.stream(s, name, cat, ctx, focus))
        worker.chunk.connect(self._brief_chunk)
        worker.finished.connect(self._brief_done)
        worker.failed.connect(self._brief_failed)
        self._bworker = worker
        self._brief_thread = _start(worker, self)
        worker.finished.connect(self._brief_thread.quit)
        worker.failed.connect(self._brief_thread.quit)
        self._threads.append(self._brief_thread)

    def _cancel_briefing(self):
        """Stopper en igangværende briefing, så to briefinger ikke skriver i samme felt."""
        old = getattr(self, "_bworker", None)
        if old is None:
            return
        old.cancelled = True
        for sig, slot in ((old.chunk, self._brief_chunk), (old.finished, self._brief_done),
                          (old.failed, self._brief_failed)):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        self._bworker = None

    def _brief_chunk(self, c: str):
        self._briefing_text += c
        self.briefing.setMarkdown(linkify_times(self._brief_header + self._briefing_text))
        if self._autoscroll:
            sb = self.briefing.verticalScrollBar()
            sb.setValue(sb.maximum())

    def _brief_done(self):
        self._brief_thread.quit()
        self.brief_btn.setEnabled(True)

    def _brief_failed(self, msg: str):
        self._brief_thread.quit()
        self.brief_btn.setEnabled(True)
        extra = (describe_credibility(self._last_summary["troværdighed"]) + "\n\n---\n\n"
                 if self._last_summary.get("troværdighed") else "")
        self.briefing.setMarkdown(linkify_times(self._brief_header + f"⚠︎ {msg}\n\nIndtil da er her den regelbaserede beskrivelse:"
                                  "\n\n---\n\n" + extra + describe_rules(self._last_summary)))

    # ------------------------------------------------------------ chat
    def _clip_data(self) -> dict:
        a = self.analysis
        t0, t1 = self._interval()
        persons = {}
        for pid in a.persons:
            s = summarize(self.signals[pid], self.events[pid], t0, t1)
            if s["dækning"]["person_målt_pct"] > 0:
                persons[self.label(pid)] = {"placering": self.position_text(pid), **compact_summary(s)}
                if self.focus() == "troværdighed":
                    persons[self.label(pid)]["troværdighed"] = summarize_credibility(self.credibility(pid), t0, t1)
        data = {
            "klip": a.meta.get("titel") or Path(a.video_path).name,
            "situation": CATEGORIES.get(a.meta.get("kategori", "andet")),
            "analysefokus": FOCUS_MODES.get(self.focus()),
            "kontekst_fra_brugeren": a.meta.get("kontekst") or "(ingen)",
            "varighed": fmt_t(a.duration),
            "markeret_interval": f"{fmt_t(t0)}-{fmt_t(t1)}",
            "valgt_person": self.label(self.selected_pid) or "(ingen)",
            "personer_i_intervallet": persons,
        }
        tale = summarize_speech(self.audio, self.selected_pid or -1, t0, t1, self._labels())
        if tale:
            tale.pop("personens_stemme", None)
            data["tale"] = tale
        return data

    def _render_chat(self, pending: str | None = None):
        parts = []
        for m in self.chat_history:
            who = "Dig" if m["role"] == "user" else "Analyse"
            parts.append(f"**{who}**\n\n{m['content']}")
        if pending is not None:
            parts.append(f"**Analyse**\n\n{pending or '*Tænker…*'}")
        self.chat_view.setMarkdown(linkify_times("\n\n---\n\n".join(parts)))
        sb = self.chat_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def send_chat(self):
        q = self.chat_input.text().strip()
        if not q or not self.analysis or not self.chat_send.isEnabled():
            return
        try:
            engine = self._engine()
            if isinstance(engine, RuleEngine):
                engine.chat("", [])
            budget = OLLAMA_CLIP_CHARS if isinstance(engine, OllamaEngine) else 200_000
            system = build_chat_system(self._clip_data(), budget, self.focus())
        except EngineError as e:
            self._render_chat()
            self.chat_view.append(f"⚠︎ {e}")
            return
        self.tabs.setCurrentIndex(1)
        self.chat_input.clear()
        self.chat_history.append({"role": "user", "content": q})
        history = list(self.chat_history)
        self._chat_reply = ""
        self._render_chat(pending="")
        self.chat_send.setEnabled(False)
        worker = StreamWorker(lambda: engine.chat(system, history))
        worker.chunk.connect(self._chat_chunk)
        worker.finished.connect(self._chat_done)
        worker.failed.connect(self._chat_failed)
        self._cworker = worker
        self._chat_thread = _start(worker, self)
        self._threads.append(self._chat_thread)

    def _chat_chunk(self, c: str):
        self._chat_reply += c
        self._render_chat(pending=self._chat_reply)

    def _chat_done(self):
        self._chat_thread.quit()
        self.chat_history.append({"role": "assistant", "content": self._chat_reply.strip() or "(tomt svar)"})
        self._render_chat()
        self.chat_send.setEnabled(True)

    def _chat_failed(self, msg: str):
        self._chat_thread.quit()
        if self.chat_history and self.chat_history[-1]["role"] == "user":
            self.chat_input.setText(self.chat_history.pop()["content"])
        self._render_chat()
        self.chat_view.append(f"⚠︎ {msg} Dit spørgsmål står stadig i feltet, så du kan sende det igen.")
        self.chat_send.setEnabled(True)

    def clear_chat(self):
        self.chat_history = []
        self.chat_view.clear()

    # ------------------------------------------------------------ diverse
    def open_settings(self):
        if SettingsDialog(self.settings, self).exec():
            self._update_engine_label()

    def _update_engine_label(self):
        e = self.settings.engine
        extra = f" ({self.settings.ollama_model})" if e == "ollama" else ""
        self.engine_label.setText(f"AI: {ENGINE_LABELS[e].split(' – ')[0]}{extra}  ")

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
