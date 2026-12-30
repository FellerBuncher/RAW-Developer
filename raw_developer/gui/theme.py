"""The look of the app: dark and neutral, so it does not influence how you judge colours."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPainterPath, QPalette, QPixmap
from PySide6.QtWidgets import QApplication

ACCENTS = {"Amber": "#f5a623", "Blue": "#4c9dff", "Teal": "#2bbfa4", "Violet": "#a78bfa", "Rose": "#f4718b", "Grey": "#b8bec9"}
BACKGROUNDS = {      # window, panel, card, hover, border
    "dark": ("#141518", "#1b1d21", "#24272d", "#2e323a", "#31353d"),
    "black": ("#000000", "#0c0c0e", "#17181b", "#222428", "#26282d"),
    "grey": ("#2b2b2b", "#353535", "#404040", "#4b4b4b", "#505050"),
}
TEXT, MUTED, OK, REJECT = "#e6e8eb", "#8f96a3", "#3fb950", "#e5484d"
AI = "#b794ff"                # everything the AI does has this colour


class Colours:
    """The colours in use; `apply_theme` changes them."""
    accent = ACCENTS["Amber"]
    window, panel, card, hover, border = BACKGROUNDS["dark"]


def _stylesheet() -> str:
    c = Colours
    return f"""
* {{ font-family: "Segoe UI", "Inter", sans-serif; font-size: 9.5pt; color: {TEXT}; }}
QMainWindow, QDialog {{ background: {c.window}; }}
QWidget#TopBar {{ background: {c.panel}; border-bottom: 1px solid {c.border}; }}
QWidget#SidePanel {{ background: {c.panel}; border-left: 1px solid {c.border}; }}
QWidget#InfoBar {{ background: {c.panel}; border-top: 1px solid {c.border}; }}
QScrollArea, QScrollArea > QWidget > QWidget#Panels {{ background: {c.panel}; border: none; }}
QLabel#Muted, QLabel#Group {{ color: {MUTED}; }}
QLabel#Group {{ font-size: 8pt; font-weight: 600; padding-top: 6px; }}
QLabel#Heading {{ font-size: 14pt; font-weight: 600; }}
QLabel#Welcome {{ font-size: 20pt; font-weight: 300; }}
QLabel#Scene {{ color: {AI}; font-weight: 600; }}
QPushButton, QToolButton {{ background: {c.card}; border: 1px solid {c.border}; border-radius: 6px; padding: 5px 11px; }}
QPushButton:hover, QToolButton:hover {{ background: {c.hover}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {c.border}; }}
QPushButton:disabled, QToolButton:disabled {{ color: #5c6370; }}
QPushButton:checked, QToolButton:checked {{ border-color: {c.accent}; color: {c.accent}; }}
QPushButton:focus, QToolButton:focus {{ border-color: {c.accent}; }}
QToolButton::menu-indicator {{ image: none; }}
QToolButton[popupMode="1"] {{ padding-right: 24px; }}
QToolButton::menu-button {{ border: none; border-left: 1px solid {c.border}; width: 18px; }}
QPushButton#Primary, QToolButton#Primary {{ background: {c.accent}; color: #15120a; border: none; font-weight: 600; padding: 6px 16px; }}
QPushButton#Primary:disabled {{ background: {c.hover}; color: {MUTED}; }}
QPushButton#Ai {{ background: #4b3a78; border: 1px solid #6b55a5; font-weight: 600; padding: 8px; font-size: 10.5pt; }}
QPushButton#Ai:hover {{ background: #5a4790; }}
QPushButton#Ai:disabled {{ background: {c.card}; border-color: {c.border}; }}
QToolButton#Auto {{ background: #4b3a78; border: 1px solid #6b55a5; font-weight: 600; }}
QToolButton#Auto:hover {{ background: #5a4790; }}
QToolButton#Spark {{ background: transparent; border: none; color: {AI}; padding: 0; border-radius: 4px; font-size: 10pt; }}
QToolButton#Spark:hover {{ background: #4b3a78; color: white; }}
QToolButton#Spark:disabled {{ color: #4a4d55; }}
QPushButton#PanelTitle, QPushButton#PanelTitle:checked {{ color: {TEXT};
    background: transparent; border: none; font-weight: 600; text-align: left; padding: 7px 4px; }}
QPushButton#PanelTitle:hover, QPushButton#PanelTitle:checked:hover {{ color: {c.accent}; }}
QFrame#Panel {{ border: none; border-top: 1px solid {c.border}; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: {c.card}; border: 1px solid {c.border}; border-radius: 6px;
    padding: 4px 8px; min-height: 19px; selection-background-color: {c.accent}; selection-color: #15120a; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {c.accent}; }}
QLineEdit#Value {{ background: transparent; border: 1px solid transparent; border-radius: 4px; padding: 0 3px; min-height: 16px; }}
QLineEdit#Value:hover {{ background: {c.card}; }}
QLineEdit#Value:focus {{ background: {c.card}; border-color: {c.accent}; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ border: none; width: 0; }}
QComboBox::drop-down {{ border: none; width: 16px; }}
QAbstractItemView {{ background: {c.card}; border: 1px solid {c.border}; outline: none; selection-background-color: {c.hover};
    selection-color: {TEXT}; }}
QListView#Grid {{ background: {c.window}; border: none; padding: 4px 8px; }}
QListView#Grid::item {{ border-radius: 5px; }}
QListView#Grid::item:hover {{ background: {c.card}; }}
QTreeView#Folders {{ background: {c.panel}; border: none; border-right: 1px solid {c.border}; padding: 6px 0; }}
QTreeView#Folders::item {{ padding: 3px 0; }}
QTreeView#Folders::item:selected {{ background: {c.hover}; color: {c.accent}; }}
QSplitter::handle {{ background: {c.border}; }}
QListView#Filmstrip {{ background: {c.window}; border: none; border-top: 1px solid {c.border}; }}
QHeaderView::section {{ background: {c.panel}; border: none; border-bottom: 1px solid {c.border}; padding: 5px; color: {MUTED}; }}
QTabWidget::pane {{ border: 1px solid {c.border}; border-radius: 6px; }}
QTabBar::tab {{ padding: 7px 14px; color: {MUTED}; border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {c.accent}; border-bottom: 2px solid {c.accent}; }}
QProgressBar {{ background: {c.card}; border: none; border-radius: 3px; max-height: 6px; color: transparent; }}
QProgressBar::chunk {{ background: {c.accent}; border-radius: 3px; }}
QSlider::groove:horizontal {{ height: 3px; background: {c.border}; border-radius: 1px; }}
QSlider::sub-page:horizontal {{ background: {c.accent}; border-radius: 1px; }}
QSlider::handle:horizontal {{ background: #d5d8de; width: 11px; margin: -4px 0; border-radius: 5px; }}
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus {{ background: {c.accent}; }}
QScrollBar:vertical {{ background: transparent; width: 9px; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; }}
QScrollBar::handle {{ background: {c.border}; border-radius: 4px; min-height: 30px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
QToolTip {{ background: {c.card}; color: {TEXT}; border: 1px solid {c.border}; padding: 5px; }}
QMenu {{ background: {c.card}; border: 1px solid {c.border}; padding: 4px; }}
QMenu::item {{ padding: 6px 22px; border-radius: 4px; }}
QMenu::item:selected {{ background: {c.hover}; }}
QMenu::item:disabled {{ color: #5c6370; }}
QMenu::separator {{ height: 1px; background: {c.border}; margin: 4px 8px; }}
"""


def apply_theme(app: QApplication, accent: str, background: str) -> None:
    Colours.accent = accent if QColor(accent).isValid() else ACCENTS["Amber"]
    Colours.window, Colours.panel, Colours.card, Colours.hover, Colours.border = BACKGROUNDS.get(background, BACKGROUNDS["dark"])
    app.setStyle("Fusion")
    palette = QPalette()
    role = QPalette.ColorRole
    for r, colour in ((role.Window, Colours.window), (role.Base, Colours.card), (role.AlternateBase, Colours.panel),
                      (role.Text, TEXT), (role.WindowText, TEXT), (role.Button, Colours.card), (role.ButtonText, TEXT),
                      (role.Highlight, Colours.accent), (role.HighlightedText, "#15120a"), (role.PlaceholderText, MUTED)):
        palette.setColor(r, QColor(colour))
    app.setPalette(palette)
    app.setStyleSheet(_stylesheet())


def app_pixmap(size: int) -> QPixmap:
    """A camera aperture opening onto a colour gradient."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    back = QLinearGradient(0, 0, 0, size)
    back.setColorAt(0, QColor("#3a2d63"))
    back.setColorAt(1, QColor("#15101f"))
    p.setBrush(back)
    p.drawRoundedRect(QRectF(0, 0, size, size), size * 0.22, size * 0.22)
    p.translate(size / 2, size / 2)
    r = size * 0.36
    for i, colour in enumerate(("#f5a623", "#f4718b", "#b794ff", "#4c9dff", "#2bbfa4", "#c9d64a")):
        p.save()
        p.rotate(i * 60)
        blade = QPainterPath(QPointF(-r * 0.05, -r))
        blade.arcTo(QRectF(-r, -r, 2 * r, 2 * r), 93, -63)
        blade.lineTo(QPointF(-r * 0.22, -r * 0.42))
        blade.closeSubpath()
        p.setBrush(QColor(colour))
        p.drawPath(blade)
        p.restore()
    p.end()
    return pm


def app_icon() -> QIcon:
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(app_pixmap(size))
    return icon
