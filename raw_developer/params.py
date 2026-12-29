"""Every adjustment the app knows: one table drives the sliders, the AI, presets and the learning."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

COLOURS = ("red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta")


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    panel: str
    lo: float = -100
    hi: float = 100
    default: float = 0
    step: float = 1
    decimals: int = 0
    ai: bool = True          # the AI has an opinion of its own (all sliders can still be learned)
    group: str = ""          # sub-heading inside the panel
    tip: str = ""

    @property
    def span(self) -> float:
        return self.hi - self.lo

    def clamp(self, value: float) -> float:
        return round(min(self.hi, max(self.lo, float(value))), self.decimals)


PANELS = {
    "light": "Light", "colour": "Colour", "presence": "Presence", "masks": "Masks & healing",
    "looks": "Filters & LUTs", "art": "Artistic", "curve": "Tone curve",
    "mixer": "Colour mixer", "grading": "Colour grading", "detail": "Detail",
    "effects": "Effects", "geometry": "Crop & lens",
}

_MIXER = [Param(f"{part}_{c}", c.capitalize(), "mixer", ai=(part, c) in {("sat", "blue"), ("lum", "blue"), ("lum", "orange")},
                group=title)
          for part, title in (("hue", "Hue"), ("sat", "Saturation"), ("lum", "Luminance")) for c in COLOURS]

_GRADING = [p for zone in ("Shadows", "Midtones", "Highlights") for p in (
    Param(f"grade_{zone.lower()}_hue", "Hue", "grading", 0, 360, 0, ai=False, group=zone),
    Param(f"grade_{zone.lower()}_sat", "Amount", "grading", 0, 100, 0, ai=False, group=zone))]

PARAMS: dict[str, Param] = {p.key: p for p in [
    Param("look_amount", "Strength", "looks", 0, 100, 100, ai=False, tip="How strongly the filter or LUT applies"),
    Param("exposure", "Exposure", "light", -5, 5, 0, 0.05, 2, tip="Overall brightness, in stops"),
    Param("contrast", "Contrast", "light"),
    Param("highlights", "Highlights", "light", tip="Left: recover bright areas"),
    Param("shadows", "Shadows", "light", tip="Right: open up dark areas"),
    Param("whites", "Whites", "light", tip="Where the brightest tones end"),
    Param("blacks", "Blacks", "light", tip="Where the darkest tones end"),
    Param("temp", "Temperature", "colour", tip="Left: cooler, right: warmer"),
    Param("tint", "Tint", "colour", tip="Left: greener, right: more magenta"),
    Param("vibrance", "Vibrance", "colour", tip="Boosts muted colours, spares skin and strong colours"),
    Param("saturation", "Saturation", "colour"),
    Param("texture", "Texture", "presence", tip="Fine detail"),
    Param("clarity", "Clarity", "presence", tip="Local contrast"),
    Param("vapour", "Vapour", "presence", 0, 100, 0, ai=False,
          tip="Brings out condensation over wings, vortices, mist and smoke"),
    Param("dehaze", "Dehaze", "presence", tip="Right: cut through haze, left: add mist"),
    *_MIXER,
    *_GRADING,
    Param("grade_balance", "Balance", "grading", ai=False, group="Balance"),
    Param("sharpen", "Sharpening", "detail", 0, 150, 40, group="Unsharp mask", tip="Amount of the unsharp mask"),
    Param("sharpen_radius", "Radius", "detail", 0.5, 3, 1, 0.1, 1, ai=False, group="Unsharp mask",
          tip="In pixels. Small for fine detail, large for soft photos"),
    Param("sharpen_mask", "Threshold", "detail", 0, 100, 20, group="Unsharp mask",
          tip="Keeps smooth areas such as sky free of sharpening"),
    Param("noise_ai", "AI noise reduction", "detail", 0, 100, 0, ai=False, group="Noise",
          tip="Removes noise and keeps the detail. For high ISO; takes a minute or more per photo"),
    Param("noise", "Noise reduction", "detail", 0, 100, 0, group="Noise", tip="Quick smoothing"),
    Param("noise_colour", "Colour noise", "detail", 0, 100, 25, group="Noise"),
    Param("vignette", "Vignette", "effects", tip="Left: darker corners"),
    Param("grain", "Grain", "effects", 0, 100, 0, ai=False),
    Param("art_amount", "Style strength", "art", 0, 100, 100, ai=False),
    Param("art_detail", "Style detail", "art", 0, 100, 50, ai=False, tip="Left: broad strokes, right: fine ones"),
    Param("blur", "Lens blur", "art", 0, 100, 0, ai=False, group="Finishing",
          tip="Out of focus. In an inverted subject mask it blurs only the background"),
    Param("glow", "Glow", "art", 0, 100, 0, ai=False, tip="Dreamy light over the bright parts"),
    Param("halation", "Halation", "art", 0, 100, 0, ai=False, tip="The red edge film gives to lights"),
    Param("fade", "Fade", "art", 0, 100, 0, ai=False, tip="An old print without deep blacks"),
    Param("leak", "Light leak", "art", 0, 100, 0, ai=False),
    Param("border", "Border", "art", ai=False, tip="Left: black, right: white"),
    Param("angle", "Straighten", "geometry", -15, 15, 0, 0.1, 1, tip="In degrees"),
    Param("vertical", "Vertical", "geometry", group="Perspective", tip="Makes leaning buildings upright"),
    Param("horizontal", "Horizontal", "geometry", ai=False, group="Perspective", tip="Turns a wall you photographed from the side"),
    Param("distortion", "Distortion", "geometry", ai=False, group="Lens by hand", tip="Right: straighten lines that bulge out"),
    Param("lens_light", "Dark corners", "geometry", ai=False, group="Lens by hand", tip="Right: brighten the corners"),
]}

# Settings that are not sliders.
EXTRAS: dict[str, Any] = {
    "look": None, "art": None, "bw": False, "crop": None, "rotate": 0, "flip": False, "lens": True, "masks": None, "spots": None,
    "removed": None,
    "curve": None, "curve_r": None, "curve_g": None, "curve_b": None,
}
ONE_PHOTO = {"crop", "rotate", "flip", "angle", "vertical", "horizontal", "masks", "spots", "removed"}       # never copied to another photo
LENS = {"lens", "distortion", "lens_light"}         # copied, but not in presets
SHAPE = (ONE_PHOTO | LENS | {"noise_ai"}) - {"masks"}              # what happens before developing
NO_AI = {"look_amount", "vapour", "noise_ai", "horizontal", "distortion", "lens_light"} | {k for k, p in PARAMS.items() if p.panel == "art"}
# What a mask can change. Its sliders start at 0 and are added to those of the photo.
LOCAL = {k: replace(PARAMS[k], lo=-abs(PARAMS[k].hi), default=0) for k in (
    "exposure", "contrast", "highlights", "shadows", "whites", "blacks", "temp", "tint", "vibrance", "saturation",
    "texture", "clarity", "vapour", "dehaze", "sharpen", "noise", "blur", "glow")}

Settings = dict[str, Any]


def defaults() -> Settings:
    return {k: p.default for k, p in PARAMS.items()} | EXTRAS


def complete(partial: Settings) -> Settings:
    """Fill in defaults and drop anything unknown (settings saved by another version)."""
    out = defaults()
    out.update({k: v for k, v in partial.items() if k in out})
    return out


def changed(settings: Settings) -> Settings:
    """Only what differs from the defaults."""
    base = defaults()
    return {k: v for k, v in settings.items() if k in base and v != base[k]}


def in_panel(panel: str) -> list[Param]:
    return [p for p in PARAMS.values() if p.panel == panel]
