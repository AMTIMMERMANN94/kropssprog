"""Farver og stil for appen i lyst og mørkt tema.

Kontrastforhold er målt (WCAG):
- tekst/baggrund: lys 15,5:1, mørk 12,5:1
- dæmpet tekst: lys #5f6368 på #f5f5f7 = 5,6:1, mørk #a1a1aa på #2c2c2e = 5,4:1
- hvid tekst på accent #2563eb = 5,2:1
- kant på felter og knapper: lys #86868b på #fff = 3,6:1, mørk #8e8e93 på #2c2c2e = 4,3:1
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QStyleFactory


@dataclass(frozen=True)
class Theme:
    dark: bool
    window: str
    surface: str
    text: str
    muted: str
    control_border: str
    divider: str
    accent: str
    accent_hover: str
    accent_tint: str
    link: str


LIGHT = Theme(False, "#f5f5f7", "#ffffff", "#1d1d1f", "#5f6368", "#86868b", "#e3e3e8",
              "#2563eb", "#1d4ed8", "#dbe7fe", "#1d4ed8")
DARK = Theme(True, "#1c1c1e", "#2c2c2e", "#f2f2f7", "#a1a1aa", "#8e8e93", "#3a3a3c",
             "#2563eb", "#1d4ed8", "#1e3a6e", "#93c5fd")

_current: Theme = LIGHT


def current() -> Theme:
    return _current


def _is_dark(app: QApplication) -> bool:
    try:
        return app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except AttributeError:
        return app.palette().window().color().lightness() < 128


def apply(app: QApplication) -> Theme:
    global _current
    t = DARK if _is_dark(app) else LIGHT
    _current = t
    app.setStyle(QStyleFactory.create("Fusion"))
    pal = QPalette()
    c = QColor
    pal.setColor(QPalette.Window, c(t.window))
    pal.setColor(QPalette.WindowText, c(t.text))
    pal.setColor(QPalette.Base, c(t.surface))
    pal.setColor(QPalette.AlternateBase, c(t.window))
    pal.setColor(QPalette.Text, c(t.text))
    pal.setColor(QPalette.Button, c(t.surface))
    pal.setColor(QPalette.ButtonText, c(t.text))
    pal.setColor(QPalette.Highlight, c(t.accent))
    pal.setColor(QPalette.HighlightedText, c("#ffffff"))
    pal.setColor(QPalette.PlaceholderText, c(t.muted))
    pal.setColor(QPalette.ToolTipBase, c(t.surface))
    pal.setColor(QPalette.ToolTipText, c(t.text))
    pal.setColor(QPalette.Link, c(t.link))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, c(t.muted))
    app.setPalette(pal)
    app.setStyleSheet(stylesheet(t))
    return t


def stylesheet(t: Theme) -> str:
    return f"""
QWidget {{ font-size: 13px; }}
QToolBar {{ background: {t.window}; border: none; border-bottom: 1px solid {t.divider}; padding: 6px 8px; spacing: 6px; }}
QToolBar QToolButton {{ padding: 5px 10px; border-radius: 6px; border: 1px solid transparent; }}
QToolBar QToolButton:hover {{ background: {t.divider}; }}
QToolBar QToolButton:checked {{ background: {t.accent_tint}; border-color: {t.accent}; }}
QToolBar QToolButton:focus {{ border: 2px solid {t.accent}; }}
QPushButton {{ background: {t.surface}; color: {t.text}; border: 1px solid {t.control_border};
              border-radius: 6px; padding: 5px 12px; min-height: 18px; }}
QPushButton:hover {{ background: {t.divider}; }}
QPushButton:focus {{ border: 2px solid {t.accent}; padding: 4px 11px; }}
QPushButton:disabled {{ color: {t.muted}; border-color: {t.divider}; }}
QPushButton#primary {{ background: {t.accent}; color: #ffffff; border: 1px solid {t.accent}; font-weight: 600; }}
QPushButton#primary:hover {{ background: {t.accent_hover}; }}
QPushButton#primary:focus {{ border: 2px solid {t.text}; }}
QPushButton#primary:disabled {{ background: {t.divider}; color: {t.muted}; border-color: {t.divider}; }}
QFrame#card {{ background: {t.surface}; border: 1px solid {t.divider}; border-radius: 10px; }}
QLabel#muted {{ color: {t.muted}; }}
QLabel#heading {{ font-size: 13px; font-weight: 600; }}
QLabel#title {{ font-size: 15px; font-weight: 600; }}
QLabel#emptyTitle {{ font-size: 20px; font-weight: 600; color: #f2f2f7; }}
QLabel#emptyText {{ color: #c7c7cc; }}
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox {{ background: {t.surface}; border: 1px solid {t.control_border};
              border-radius: 6px; padding: 4px 6px; }}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus {{ border: 2px solid {t.accent}; padding: 3px 5px; }}
QTextBrowser {{ background: {t.surface}; border: none; }}
QListWidget {{ background: {t.surface}; border: none; outline: 0; }}
QListWidget::item {{ padding: 5px 6px; border-radius: 6px; }}
QListWidget::item:selected {{ background: {t.accent_tint}; color: {t.text}; }}
QListWidget:focus {{ border: 2px solid {t.accent}; border-radius: 6px; }}
QTabWidget::pane {{ border: 1px solid {t.divider}; border-radius: 8px; background: {t.surface}; top: -1px; }}
QTabBar::tab {{ padding: 6px 10px; border: none; color: {t.muted}; }}
QTabBar::tab:selected {{ color: {t.text}; border-bottom: 2px solid {t.accent}; font-weight: 600; }}
QTabBar::tab:focus {{ color: {t.text}; text-decoration: underline; }}
QSplitter::handle {{ background: {t.divider}; width: 1px; }}
QToolTip {{ background: {t.surface}; color: {t.text}; border: 1px solid {t.control_border}; padding: 4px; }}
QProgressBar {{ border: 1px solid {t.control_border}; border-radius: 4px; text-align: center; height: 8px; }}
QProgressBar::chunk {{ background: {t.accent}; border-radius: 3px; }}
"""
