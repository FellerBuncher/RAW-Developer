"""The panel on the right: histogram, the AI button and every adjustment."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..params import PANELS, PARAMS, Settings, in_panel
from ..store import Preferences
from ..suggest import Advice
from .dialogs import panel_order
from .graphs import CurveEditor, Histogram
from .looks_view import LooksView
from .sliders import SPARK, Panel, SliderRow

RATIOS = {"Free": None, "Original": "original", "1 : 1": 1.0, "5 : 4": 5 / 4, "4 : 3": 4 / 3, "3 : 2": 3 / 2,
          "16 : 9": 16 / 9, "2 : 1": 2.0, "4 : 5 portrait": 4 / 5, "2 : 3 portrait": 2 / 3, "9 : 16 portrait": 9 / 16}


class CropTools(QWidget):
    toggled = Signal(bool)
    ratio_changed = Signal(object)
    turn = Signal(bool)                         # clockwise?
    mirror = Signal()
    suggest = Signal()

    def __init__(self):
        super().__init__()
        self.crop = QPushButton("Crop")
        self.crop.setCheckable(True)
        self.crop.setToolTip("Crop (R)")
        self.crop.toggled.connect(self.toggled)
        self.crop.toggled.connect(lambda on: self.crop.setText("Done" if on else "Crop"))
        self.ratio = QComboBox()
        self.ratio.setAccessibleName("Crop proportions")
        for name, value in RATIOS.items():
            self.ratio.addItem(name, value)
        self.ratio.currentIndexChanged.connect(lambda _: self.ratio_changed.emit(self.ratio.currentData()))
        suggest = QPushButton(f"{SPARK} Suggest crop")
        suggest.setToolTip("Let the AI frame the subject")
        suggest.clicked.connect(self.suggest)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 4)
        first, second = QHBoxLayout(), QHBoxLayout()
        first.addWidget(self.crop, 1)
        first.addWidget(self.ratio, 1)
        second.addWidget(suggest, 1)
        for text, tip, action in (("⟲", "Turn left", lambda: self.turn.emit(False)), ("⟳", "Turn right", lambda: self.turn.emit(True)),
                                  ("⇋", "Mirror", self.mirror.emit)):
            b = QToolButton(text=text)
            b.setToolTip(tip)
            b.setAccessibleName(tip)
            b.clicked.connect(lambda _=False, a=action: a())
            second.addWidget(b)
        box.addLayout(first)
        box.addLayout(second)


class SidePanel(QWidget):
    changed = Signal(dict, bool)                # new values, finished?
    ask_ai = Signal(object)                     # list of sliders, or None for all
    reset = Signal(list)                        # setting names
    folded = Signal(str, bool)
    preset_menu = Signal(QMenu)                 # fill it, it is about to open
    copy = Signal()
    paste = Signal()

    def __init__(self, prefs: Preferences):
        super().__init__(objectName="SidePanel")
        self.setFixedWidth(338)
        self.histogram = Histogram()
        self.ai = QPushButton(objectName="Ai")
        self.ai.setToolTip("Let the AI set every slider, in your taste (A)")
        self.ai.clicked.connect(lambda: self.ask_ai.emit(None))
        self.set_count(1)
        self.scene = QLabel(" ", objectName="Scene")
        self.why = QLabel("", objectName="Muted")
        self.why.setWordWrap(True)
        presets = QToolButton(text="Presets ▾")
        menu = QMenu(presets)
        menu.setToolTipsVisible(True)
        menu.aboutToShow.connect(lambda: self.preset_menu.emit(menu))
        presets.setMenu(menu)
        presets.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        row = QHBoxLayout()
        row.setSpacing(5)
        row.addWidget(presets, 1)
        for text, tip, signal in (("Copy", "Copy these settings (Ctrl+C)", self.copy),
                                  ("Paste", "Paste onto the selected photos (Ctrl+V)", self.paste)):
            b = QToolButton(text=text)
            b.setToolTip(tip)
            b.clicked.connect(signal)
            row.addWidget(b, 1)
        clear = QToolButton(text="Reset")
        clear.setToolTip("Back to the undeveloped photo")
        clear.clicked.connect(lambda: self.reset.emit(["*"]))
        row.addWidget(clear, 1)
        for b in (presets, clear, *(row.itemAt(i).widget() for i in (1, 2))):
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        head = QVBoxLayout()
        head.setContentsMargins(12, 10, 12, 10)
        head.setSpacing(7)
        for w in (self.histogram, self.ai, self.scene, self.why):
            head.addWidget(w)
        head.addLayout(row)
        box.addLayout(head)
        box.addWidget(self.scroll, 1)
        self.build(prefs)

    def set_count(self, n: int) -> None:
        self.ai.setText(f"{SPARK}  Suggest all" + (f"  ·  {n} photos" if n > 1 else ""))

    # ------------------------------------------------------------------ panels
    def build(self, prefs: Preferences) -> None:
        """(Re)create the panels in the order and selection from the preferences."""
        self.rows: dict[str, SliderRow] = {}
        self.curve, self.looks, self.crop = CurveEditor(), LooksView(), CropTools()
        self.bw = QCheckBox("Black && white")
        self.bw.setToolTip("The luminance sliders of the colour mixer then set how bright each colour becomes")
        self.bw.toggled.connect(lambda on: self.changed.emit({"bw": on}, True))
        self.curve.changed.connect(lambda k, v, done: self.changed.emit({k: v}, done))
        self.looks.picked.connect(lambda look: self.changed.emit({"look": look}, True))
        extras = {"curve": self.curve, "looks": self.looks, "geometry": self.crop, "colour": self.bw}
        holder = QWidget(objectName="Panels")
        box = QVBoxLayout(holder)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        for key in panel_order(prefs):
            sliders = in_panel(key)
            panel = Panel(key, PANELS[key], key not in prefs.collapsed, any(p.ai for p in sliders))
            panel.toggled.connect(self.folded)
            panel.ask_ai.connect(lambda k: self.ask_ai.emit([p.key for p in in_panel(k)]))
            panel.reset.connect(lambda k: self.reset.emit(self._settings_of(k)))
            if key in extras:
                panel.add(extras[key])
            self._add_sliders(panel, sliders)
            panel.setVisible(key not in prefs.hidden_panels)
            box.addWidget(panel)
        box.addStretch()
        self.scroll.setWidget(holder)

    def _add_sliders(self, panel: Panel, sliders) -> None:
        group = ""
        for p in sliders:
            if p.group and p.group != group:
                group = p.group
                panel.add(QLabel(group, objectName="Group"))
            row = SliderRow(p)
            row.changed.connect(lambda k, v, done: self.changed.emit({k: v}, done))
            row.ask_ai.connect(lambda k: self.ask_ai.emit([k]))
            row.spark.setVisible(p.key != "look_amount")
            panel.add(row)
            self.rows[p.key] = row

    @staticmethod
    def _settings_of(panel: str) -> list[str]:
        extra = {"curve": ["curve", "curve_r", "curve_g", "curve_b"], "looks": ["look"], "colour": ["bw"],
                 "geometry": ["crop", "rotate", "flip"]}
        return [p.key for p in in_panel(panel)] + extra.get(panel, [])

    # ------------------------------------------------------------------ showing a photo
    def show_settings(self, s: Settings) -> None:
        for key, row in self.rows.items():
            if row.track.value != s[key]:
                row.set_value(s[key])
        self.curve.show_settings(s)
        self.looks.show_look(s["look"])
        self.bw.blockSignals(True)
        self.bw.setChecked(s["bw"])
        self.bw.blockSignals(False)

    def show_kelvin(self, kelvin: float | None) -> None:
        self.rows["temp"].set_kelvin(kelvin)

    def show_advice(self, advice: Advice) -> None:
        for key, row in self.rows.items():
            known = key in advice.values and (PARAMS[key].ai or key in advice.learned)
            row.set_suggestion(advice.values[key] if known else None, advice.reasons.get(key, ""))
