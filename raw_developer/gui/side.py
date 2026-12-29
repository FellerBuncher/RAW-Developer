"""The panel on the right: histogram, the AI button and every adjustment."""
from __future__ import annotations

import numpy as np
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

from .. import lens
from ..loader import Photo
from ..params import NO_AI, PANELS, PARAMS, Settings, in_panel
from ..store import Preferences
from ..suggest import Advice
from .dialogs import panel_order
from .graphs import CurveEditor, Histogram
from .local_view import LocalView
from .looks_view import ArtView, LooksView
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


class LensTools(QWidget):
    switched = Signal(bool)
    chosen = Signal()                           # another profile for this lens

    def __init__(self):
        super().__init__()
        self.optics: lens.Optics | None = None
        self.on = QCheckBox("Correct lens errors")
        self.on.setToolTip("Distortion, colour fringes and dark corners, as measured by the LensFun project")
        self.on.toggled.connect(self.switched)
        self.list = QComboBox()
        self.list.setAccessibleName("Lens profile")
        self.list.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.list.setToolTip("Your choice is remembered for every photo made with this lens")
        self.list.activated.connect(self._choose)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 4, 0, 4)
        box.addWidget(self.on)
        box.addWidget(self.list)

    def show_optics(self, optics: lens.Optics | None) -> None:
        self.optics = optics
        self.setVisible(optics is not None)
        self.list.clear()
        if not optics:
            return
        own = lens.exact(optics)
        self.list.addItem(own or f"No profile for {optics.lens or 'this lens'}: pick a similar one", None)
        self.list.addItem("None", "")
        for model in lens.similar(optics):
            if model != own:
                self.list.addItem(f"Similar: {model}", model)
        self.list.setCurrentIndex(max(0, self.list.findData(lens.chosen(optics))))

    def _choose(self) -> None:
        lens.choose(self.optics, self.list.currentData())
        self.chosen.emit()


class SidePanel(QWidget):
    changed = Signal(dict, bool)                # new values, finished?
    ask_ai = Signal(object)                     # list of sliders, or None for all
    reset = Signal(list)                        # setting names
    folded = Signal(str, bool)
    preset_menu = Signal(QMenu)                 # fill it, it is about to open
    version_menu = Signal(QMenu)
    copy = Signal()
    paste = Signal()
    overlays = Signal(bool, bool)               # show clipping, show focus points

    def __init__(self, prefs: Preferences):
        super().__init__(objectName="SidePanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)       # otherwise the style sheet's colour is not painted
        self.setFixedWidth(338)
        self.histogram = Histogram()
        self.clipping, self.focus = QCheckBox("Overexposure"), QCheckBox("Focus points")
        self.clipping.setToolTip("Red: burnt out, blue: solid black (O)")
        self.clipping.setChecked(prefs.show_clipping)
        self.focus.setChecked(prefs.show_focus)
        marks = QHBoxLayout()
        for check in (self.clipping, self.focus):
            check.toggled.connect(lambda _: self.overlays.emit(self.clipping.isChecked(), self.focus.isChecked()))
            marks.addWidget(check)
        self.ai = QPushButton(objectName="Ai")
        self.ai.setToolTip("Let the AI set every slider, in your taste (A)")
        self.ai.clicked.connect(lambda: self.ask_ai.emit(None))
        self.set_count(1)
        self.scene = QLabel(" ", objectName="Scene")
        self.why = QLabel("", objectName="Muted")
        self.why.setWordWrap(True)
        presets, self.versions = QToolButton(text="Presets ▾"), QToolButton(text="Versions ▾")
        self.versions.setToolTip("Several edits of the same photo, without copying the file")
        menus, row = QHBoxLayout(), QHBoxLayout()
        for button, signal in ((presets, self.preset_menu), (self.versions, self.version_menu)):
            menu = QMenu(button)
            menu.aboutToShow.connect(lambda menu=menu, signal=signal: signal.emit(menu))
            button.setMenu(menu)
            button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            menus.addWidget(button, 1)
        for line in (menus, row):
            line.setSpacing(5)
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
        for b in (presets, self.versions, *(row.itemAt(i).widget() for i in range(3))):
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
        head.insertLayout(1, marks)
        head.addLayout(menus)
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
        self.curve, self.looks, self.crop, self.lens, self.local, self.art = \
            CurveEditor(), LooksView(), CropTools(), LensTools(), LocalView(), ArtView()
        self.art.picked.connect(lambda name: self.changed.emit({"art": name}, True))
        self.lens.switched.connect(lambda on: self.changed.emit({"lens": on}, True))
        self.local.changed.connect(self.changed)
        self.bw = QCheckBox("Black && white")
        self.bw.setToolTip("The luminance sliders of the colour mixer then set how bright each colour becomes")
        self.bw.toggled.connect(lambda on: self.changed.emit({"bw": on}, True))
        self.curve.changed.connect(lambda k, v, done: self.changed.emit({k: v}, done))
        self.looks.picked.connect(lambda look: self.changed.emit({"look": look}, True))
        extras = {"curve": [self.curve], "looks": [self.looks], "geometry": [self.crop, self.lens], "colour": [self.bw],
                  "masks": [self.local], "art": [self.art]}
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
            for widget in extras.get(key, []):
                panel.add(widget)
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
            row.spark.setVisible(p.key not in NO_AI)
            panel.add(row)
            self.rows[p.key] = row

    @staticmethod
    def _settings_of(panel: str) -> list[str]:
        extra = {"curve": ["curve", "curve_r", "curve_g", "curve_b"], "looks": ["look"], "art": ["art"], "colour": ["bw"],
                 "geometry": ["crop", "rotate", "flip", "lens"], "masks": ["masks", "spots", "removed"]}
        return [p.key for p in in_panel(panel)] + extra.get(panel, [])

    # ------------------------------------------------------------------ showing a photo
    def show_settings(self, s: Settings) -> None:
        for key, row in self.rows.items():
            if row.track.value != s[key]:
                row.set_value(s[key])
        self.curve.show_settings(s)
        self.looks.show_choice(s["look"])
        self.art.show_choice(s["art"])
        self.local.show_settings(s)
        for box, key in ((self.bw, "bw"), (self.lens.on, "lens")):
            box.blockSignals(True)
            box.setChecked(s[key])
            box.blockSignals(False)

    def show_sample(self, rgb: np.ndarray) -> None:
        for view in (self.looks, self.art):
            view.show_sample(rgb)

    def show_photo(self, photo: Photo) -> None:
        self.rows["temp"].set_kelvin(photo.kelvin if photo.is_raw else None)
        self.lens.show_optics(photo.optics)
        self.local.photo = photo.full_size
        self.focus.setText("Focus points" if photo.focus else "Focus points: none")
        self.focus.setToolTip("Where the camera focused (P)" if photo.focus else
                              "This photo does not say where the camera focused; RAW files of Canon and mirrorless Nikon cameras do")

    def show_advice(self, advice: Advice) -> None:
        for key, row in self.rows.items():
            known = key in advice.values and (PARAMS[key].ai or key in advice.learned)
            row.set_suggestion(advice.values[key] if known else None, advice.reasons.get(key, ""))
