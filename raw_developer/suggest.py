"""The AI's opinion: a value for every slider, with the reason.

It first recognises the scene and the subject (vision.py), then develops a small copy of the photo again and again
to find the settings that bring it where a photo of that kind should be. What you changed in earlier photos
(learning.py) is added on top, so after a while the suggestions are yours.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import colour, pipeline, vision
from .loader import Photo
from .params import LOCAL, ONE_PHOTO, PARAMS, Settings, defaults

SMALL = 320            # long edge of the test renders
COLOUR = ("vibrance", "saturation", "lum_blue", "sat_blue", "hue_blue", "hue_green", "sat_green", "lum_orange")
TONE = ("exposure", "contrast", "highlights", "shadows", "whites", "blacks")


@dataclass(frozen=True)
class Goal:
    """How a finished photo of a kind of scene usually looks (lightness and colour in CIE Lab)."""
    light: tuple[float, float] = (44, 62)       # lightness of the subject
    colour: float = 22                          # average colourfulness
    contrast: float = 19                        # spread of the lightness
    balance: float = 0.5                        # how far a colour cast is corrected
    texture: float = 5
    clarity: float = 8
    vignette: float = 0
    sharpen: float = 50


GOALS = {
    "aviation": Goal((42, 62), 26, 15, 0.35, 14, 16, 0, 65),
    "birds": Goal((44, 62), 22, 16, 0.4, 14, 10, -6, 65),
    "wildlife": Goal((42, 60), 22, 17, 0.4, 10, 8, -8, 60),
    "portrait": Goal((60, 74), 20, 19, 0.45, -12, -4, -8, 35),
    "people": Goal((52, 68), 22, 20, 0.45, 0, 4, 0, 45),
    "landscape": Goal((44, 58), 28, 21, 0.4, 10, 14, -5, 55),
    "sunset": Goal((32, 52), 34, 22, 0.0, 4, 8, -6, 45),
    "night": Goal((16, 36), 22, 20, 0.15, 0, 8, 0, 35),
    "architecture": Goal((46, 62), 20, 22, 0.5, 10, 14, 0, 55),
    "macro": Goal((44, 60), 28, 18, 0.4, 14, 8, -10, 60),
    "flowers": Goal((46, 62), 32, 18, 0.4, 4, 4, -8, 50),
    "sport": Goal((46, 62), 25, 19, 0.45, 8, 10, -4, 60),
    "vehicles": Goal((42, 60), 25, 20, 0.45, 10, 14, -6, 55),
    "stage": Goal((24, 46), 28, 22, 0.0, 0, 8, 0, 35),
    "food": Goal((52, 68), 30, 18, 0.55, 6, 6, -6, 50),
    "general": Goal(),
}


@dataclass
class Advice:
    values: Settings = field(default_factory=dict)            # what the AI would set
    reasons: dict[str, str] = field(default_factory=dict)
    neutral: Settings = field(default_factory=dict)           # the same without your taste: what learning compares to
    learned: dict[str, int] = field(default_factory=dict)     # how many of your photos shaped a value


def subject_mask(lab: np.ndarray) -> tuple[np.ndarray, bool]:
    """Weights of what the photo is about: whatever differs from the colours along the frame, or else the centre."""
    h, w = lab.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    centre = np.exp(-(((x / w - 0.5) / 0.32) ** 2 + ((y / h - 0.5) / 0.32) ** 2) / 2)
    b = max(2, min(h, w) // 25)
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    cv2.setRNGSeed(1)
    _, _, centres = cv2.kmeans(border.astype(np.float32), 5, None, (3, 12, 1.0), 1, cv2.KMEANS_PP_CENTERS)
    distance = np.min([np.linalg.norm(lab - c, axis=2) for c in centres], axis=0)
    mask = cv2.morphologyEx((distance > 14).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    share = mask.mean()
    if 0.002 < share < 0.45:
        return mask.astype(np.float32), True
    return centre, False


class Advisor:
    """Looks at one photo once; `advise` then answers quickly, also for a single slider."""

    def __init__(self, photo: Photo, geometry: Settings | None = None):
        s = geometry or defaults()
        pixels = pipeline.geometry(photo, s)
        k = min(1.0, SMALL / max(pixels.shape[:2]))
        self.small = cv2.resize(pixels, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        self.photo = photo
        self.frame = pipeline.Frame((self.small.shape[1], self.small.shape[0]), scale=photo.scale * k)
        plain = pipeline.render(pixels, defaults(), photo.kelvin, photo.base_ev)
        self.seen = vision.look(plain)
        self.goal = GOALS[self.seen.scene]
        self.lab = self._lab({})
        self.mask, self.has_subject = subject_mask(self.lab)
        self._use_faces()
        self.geometry = s
        self._tilt: float | None = None

    @property
    def scene(self) -> str:
        return self.seen.scene

    def _use_faces(self) -> None:
        if not self.seen.faces or self.scene not in ("portrait", "people", "general", "sport"):
            return
        h, w = self.mask.shape
        mask = np.zeros((h, w), np.float32)
        for x0, y0, x1, y1 in self.seen.faces:
            mask[max(0, int(y0 * h)):int(y1 * h) + 1, max(0, int(x0 * w)):int(x1 * w) + 1] = 1
        if mask.any():
            self.mask, self.has_subject = mask, True

    # ------------------------------------------------------------------ measuring
    def _lab(self, s: Settings) -> np.ndarray:
        flat = {"sharpen": 0, "noise_colour": 0}
        rgb = pipeline.render(self.small, defaults() | flat | s, self.photo.kelvin, self.photo.base_ev, self.frame)
        return colour.to_lab(rgb.astype(np.float32) / 255)

    def _subject_light(self, lab: np.ndarray) -> float:
        light = lab[..., 0]
        subject = float((light * self.mask).sum() / self.mask.sum())
        return 0.7 * subject + 0.3 * float(np.median(light))

    @staticmethod
    def _solve(measure: Callable[[float], float], target: float, lo: float, hi: float, steps: int = 6) -> float:
        """The value between lo and hi whose render comes closest to the target (measure rises with the value)."""
        for _ in range(steps):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if measure(mid) < target else (lo, mid)
        return (lo + hi) / 2

    # ------------------------------------------------------------------ one group of sliders at a time
    def _exposure(self) -> tuple[float, str]:
        now = self._subject_light(self.lab)
        lo, hi = self.goal.light
        if lo <= now <= hi:
            return 0.0, "the subject already has the right brightness"
        target = lo if now < lo else hi
        ev = self._solve(lambda v: self._subject_light(self._lab({"exposure": v})), target, -2.5, 2.5)
        if ev > 0:                              # do not trade the highlights for it
            before = float((self.lab[..., 0] > 97).mean())
            while ev > 0.15 and float((self._lab({"exposure": ev})[..., 0] > 97).mean()) > before + 0.03:
                ev *= 0.75
        what = ("the face is" if self.seen.faces and self.scene in ("portrait", "people") else
                "the subject is" if self.has_subject else "the photo is")
        return ev * 0.85, f"{what} too {'dark' if ev > 0 else 'bright'}"

    def _tone(self, ev: float) -> dict[str, tuple[float, str]]:
        out: dict[str, tuple[float, str]] = {}
        base = {"exposure": ev}
        lab = self._lab(base)
        light = lab[..., 0]
        bright = float((light > 92).mean())
        out["highlights"] = (-min(75.0, bright * 420), f"{bright:.0%} of the photo is nearly white") if bright > 0.01 else \
            (0.0, "highlights are fine")
        night = self.scene in ("night", "stage", "sunset")
        inside = self.mask > 0.5 if self.has_subject else np.ones_like(light, bool)
        dark = float((light[inside] < 22).mean())
        out["shadows"] = (min(55.0, dark * 90) * (0.35 if night else 1),
                          f"{dark:.0%} of the {'subject' if self.has_subject else 'photo'} is in deep shadow") if dark > 0.05 \
            else (0.0, "shadows are open enough")
        base |= {k: v for k, (v, _) in out.items()}
        spread = float(self._lab(base)[..., 0].std())
        if self.scene in ("aviation", "birds"):                # a plain sky is not a lack of contrast
            contrast = 8.0
            why = "a little depth; a plain sky says nothing about contrast"
        else:
            contrast = float(np.clip((self.goal.contrast - spread) * 3, -18, 28))
            why = "the photo looks flat" if contrast > 4 else "the photo is harsh" if contrast < -4 else "contrast is good"
        out["contrast"] = (contrast, why)
        base["contrast"] = contrast
        for key, percentile, target, reach in (("whites", 99.7, 93.0, 28), ("blacks", 0.3, 5.0, 26)):
            if night and key == "whites":
                out[key] = (0.0, "the scene is meant to be dark")
                continue
            start = float(np.percentile(self._lab(base)[..., 0], percentile))
            if key == "blacks" and start < target + 1.5 or key == "whites" and abs(start - target) < 2:
                out[key] = (0.0, "the end of the range is used well")
                continue
            v = self._solve(lambda v: float(np.percentile(self._lab(base | {key: v})[..., 0], percentile)), target, -reach, reach, 5)
            out[key] = (v * 0.7, "uses the full range" if start < target or key == "blacks" else "keeps detail in the whites")
            base[key] = v * 0.7
        if self.has_subject and self.scene in ("aviation", "birds"):       # a dark subject must stay readable
            blacks, why = out["blacks"]
            out["blacks"] = (max(blacks, -10.0 + min(10.0, out["shadows"][0] / 4)), why)
        return out

    def _balance(self) -> dict[str, tuple[float, str]]:
        """Take out a colour cast, judged by the parts that should be neutral."""
        light, a, b = cv2.split(self.lab)
        chroma = np.hypot(a, b)
        neutral = (chroma < 14) & (light > 20) & (light < 92)
        if self.scene in ("aviation", "birds") and self.has_subject:
            neutral &= self.mask > 0.5                                        # not the haze in the sky
        if neutral.sum() < 60 or neutral.mean() < 0.003 or not self.goal.balance:
            return {k: (0.0, "keeps the mood of the light" if not self.goal.balance else "nothing neutral to judge by")
                    for k in ("temp", "tint")}
        cast = np.array([a[neutral].mean(), b[neutral].mean()])
        step = 12.0
        moves = []
        for key in ("temp", "tint"):
            lab = self._lab({key: step})
            moves.append([(lab[..., c][neutral].mean() - cast[c - 1]) / step for c in (1, 2)])
        fix = np.linalg.lstsq(np.array(moves).T, -cast, rcond=None)[0] * self.goal.balance
        temp, tint = np.clip(fix, -30, 30)
        return {"temp": (float(temp), "greys look cold" if temp > 1 else "greys look warm" if temp < -1 else "white balance is good"),
                "tint": (float(tint), "greys look green" if tint > 1 else "greys look magenta" if tint < -1 else "no colour cast")}

    def _colour(self) -> dict[str, tuple[float, str]]:
        light, a, b = cv2.split(self.lab)
        chroma = np.hypot(a, b)
        coloured = float((chroma > 6).mean())                 # a grey sky has no colour to bring out
        vib = float(np.clip((self.goal.colour - chroma.mean()) * 1.3, -10, 28)) * (0.4 + 0.6 * coloured)
        hue = np.degrees(np.arctan2(b, a)) % 360
        sky = float(((hue > 225) & (hue < 300) & (chroma > 12)).mean())
        out = {"vibrance": (vib, "colours are muted" if vib > 3 else "colours are strong already"),
               "saturation": (0.0, "vibrance does this more gently")}
        is_sky = sky > 0.2 and self.scene in ("aviation", "birds", "landscape", "architecture", "vehicles", "general")
        out["lum_blue"] = (-10.0, "deepens the blue sky") if is_sky else (0.0, "no blue sky")
        out["sat_blue"] = (6.0, "a slightly richer sky") if is_sky else (0.0, "no blue sky")
        blue = (hue > 215) & (hue < 305) & (chroma > 12)
        out["hue_blue"] = self._hue("hue_blue", blue, 256, 276, "the sky looks cyan", "the sky looks purple") if is_sky \
            else (0.0, "no blue sky")
        green = (hue > 95) & (hue < 170) & (chroma > 12) & (light > 10)
        nature = green.mean() > 0.08 and self.scene not in ("sunset", "night", "stage", "food")
        out["hue_green"] = self._hue("hue_green", green, 112, 145, "greens look yellow", "greens look blue") if nature \
            else (0.0, "not much green")
        strong = float(chroma[green].mean()) - 42 if nature else 0.0
        out["sat_green"] = (max(-25.0, -strong * 1.5), "greens are too loud") if strong > 0 else (0.0, "greens are fine")
        face = self.scene == "portrait" and bool(self.seen.faces)
        out["lum_orange"] = (8.0, "lifts the skin a little") if face else (0.0, "no skin to protect")
        return out

    def _hue(self, key: str, where: np.ndarray, lo: float, hi: float, low: str, high: str) -> tuple[float, str]:
        """The value of a hue slider that brings these pixels (at least most of the way) to a natural hue."""
        def mean(lab: np.ndarray) -> float:
            return float(np.degrees(np.arctan2(lab[..., 2][where].mean(), lab[..., 1][where].mean())) % 360)
        now = mean(self.lab)
        if lo <= now <= hi:
            return 0.0, "the hue is natural"
        per_step = (mean(self._lab({key: 20.0})) - now) / 20
        value = ((lo if now < lo else hi) - now) / per_step * 0.8 if abs(per_step) > 0.02 else 0.0
        return float(np.clip(value, -40, 40)), low if now < lo else high

    def _presence(self, ev: float) -> dict[str, tuple[float, str]]:
        light = self._lab({"exposure": ev})[..., 0]
        where = light[self.mask > 0.5] if self.has_subject else light
        darkest = float(np.percentile(where, 3)) if where.size > 50 else 0.0
        hazy = self.scene in ("landscape", "aviation", "architecture", "vehicles") and darkest > 18
        most = 12.0 if self.scene == "aviation" else 30.0        # dehazing turns distant aircraft into silhouettes
        dehaze = min(most, (darkest - 18) * 1.4) if hazy else 0.0
        label = vision.SCENE_LABELS[self.scene].lower()
        return {"dehaze": (dehaze, "there is haze in front of the subject" if hazy else "no haze"),
                "texture": (self.goal.texture, f"suits {label}" if self.goal.texture >= 0 else "softens skin a little"),
                "clarity": (self.goal.clarity, f"suits {label}")}

    def _detail(self) -> dict[str, tuple[float, str]]:
        iso, noise = self.photo.iso, self.photo.noise
        grainy = float(np.clip(np.log2(max(iso, 100) / 400) * 9, 0, 55)) if iso else float(np.clip((noise - 0.03) * 400, 0, 40))
        why = f"ISO {iso:.0f}" if iso else "measured noise"
        soft = self.goal.sharpen * (1 - grainy / 130)
        return {"noise": (grainy, f"{why}: {'some noise to remove' if grainy > 3 else 'clean'}"),
                "noise_colour": (25 + grainy * 0.5, why),
                "sharpen": (soft, "crisp, without sharpening the noise" if grainy > 3 else "brings out the detail"),
                "sharpen_mask": (min(80.0, 25 + grainy + (20 if self.scene in ("aviation", "birds", "portrait") else 0)),
                                 "keeps smooth areas such as sky and skin clean")}

    def tilt(self) -> tuple[float, str]:
        """Angle that levels the horizon, when there is a clear one."""
        if self._tilt is None:
            self._tilt = horizon_angle(self._as_taken()) if self.scene in (
                "landscape", "sunset", "architecture", "general", "night", "vehicles") else 0.0
        return self._tilt, "levels the horizon" if self._tilt else "no tilted horizon found"

    def _as_taken(self) -> np.ndarray:
        """The whole photo before straightening."""
        s = self.geometry | {"crop": None, "angle": 0, "vertical": 0, "horizontal": 0}
        return pipeline.render(pipeline.geometry(self.photo, s), defaults(), self.photo.kelvin, self.photo.base_ev)

    def lean(self) -> tuple[float, str]:
        """How far leaning walls must be put upright."""
        value = upright(self._as_taken(), self.tilt()[0]) if self.scene in ("architecture", "general", "landscape", "night") else 0.0
        return value, "puts the walls upright" if value else "no leaning walls found"

    # ------------------------------------------------------------------ the answer
    def advise(self, keys: Iterable[str] | None = None, current: Settings | None = None, strength: float = 1.0,
               taste=None) -> Advice:
        """Suggest `keys` (default: everything). The other sliders are taken as you set them in `current`."""
        wanted = set(keys) if keys is not None else {k for k in PARAMS if k not in ("look_amount",)}
        current = current or defaults()
        found: dict[str, tuple[float, str]] = {}
        if "exposure" in wanted:
            found["exposure"] = self._exposure()
        ev = found["exposure"][0] if "exposure" in found else current["exposure"]
        for group, make in ((TONE[1:], lambda: self._tone(ev)), (("temp", "tint"), self._balance),
                            (COLOUR, self._colour),
                            (("dehaze", "texture", "clarity"), lambda: self._presence(ev)),
                            (("noise", "noise_colour", "sharpen", "sharpen_mask"), self._detail)):
            if wanted.intersection(group):
                found |= make()
        if "vignette" in wanted:
            found["vignette"] = (self.goal.vignette, "draws the eye to the subject" if self.goal.vignette else "not needed")
        if "angle" in wanted:
            found["angle"] = self.tilt()
        if "vertical" in wanted:
            found["vertical"] = self.lean()

        advice = Advice()
        for key in wanted:
            p = PARAMS[key]
            value, why = found.get(key, (p.default, "the AI leaves this to you"))
            by_eye = key in ("angle", "vertical")                             # a wall is upright or it is not
            if not by_eye and abs(value - p.default) < p.span * 0.01:         # nobody sees that
                value = p.default
            scale = 1.0 if by_eye else strength
            advice.neutral[key] = p.clamp(p.default + (value - p.default) * scale)
            advice.reasons[key] = why[:1].upper() + why[1:]
        advice.values = dict(advice.neutral)
        if taste is not None:
            for key, (delta, n) in taste.corrections(self.seen, wanted).items():
                advice.values[key] = PARAMS[key].clamp(advice.neutral[key] + delta)
                advice.learned[key] = n
                advice.reasons[key] += f" · your taste: {delta:+.{PARAMS[key].decimals}f}, from {n} photo{'s' * (n != 1)}"
            advice.values |= taste.grading(self.seen, wanted, advice)
        return advice

    def match(self, settings: Settings, model: Advisor, wanted: Settings) -> Settings:
        """The look `wanted` of the photo `model` for this one: the same brightness and light, corrected for the differences."""
        out = settings | {k: v for k, v in wanted.items() if k not in ONE_PHOTO}
        kelvin = colour.temp_to_kelvin(wanted["temp"], model.photo.kelvin)
        out["temp"] = PARAMS["temp"].clamp(colour.kelvin_to_temp(kelvin, self.photo.kelvin))
        both = self.has_subject and model.has_subject

        def light(who: Advisor, s: Settings) -> float:
            lab = who._lab({k: v for k, v in s.items() if k not in ONE_PHOTO})
            return who._subject_light(lab) if both else float(np.median(lab[..., 0]))

        ev = self._solve(lambda v: light(self, out | {"exposure": v}), light(model, wanted),
                         max(-5, wanted["exposure"] - 2.5), min(5, wanted["exposure"] + 2.5), 7)
        out["exposure"] = PARAMS["exposure"].clamp(round(ev * 20) / 20)
        return out

    def crop(self, size: tuple[int, int]) -> list[float] | None:
        """A tighter crop around a small subject, in the photo's own proportions; None if it is fine as it is."""
        if not self.has_subject or self.seen.faces and self.scene != "portrait":
            return None
        ys, xs = np.nonzero(self.mask > 0.5)
        h, w = self.mask.shape
        x0, x1 = np.percentile(xs, [1, 99]) / w
        y0, y1 = np.percentile(ys, [1, 99]) / h
        side = max((x1 - x0), (y1 - y0)) / 0.6              # the subject fills about 60% of the frame
        if side > 0.85:
            return None
        side = max(side, 0.4)                               # keep enough pixels
        place = []
        for lo, hi in ((x0, x1), (y0, y1)):
            mid = (lo + hi) / 2
            start = mid - side * (0.5 + (mid - 0.5) * 0.25)  # stay a little off-centre, on the side it was
            place.append(float(np.clip(start, 0, 1 - side)))
        return [round(float(v), 4) for v in (place[0], place[1], place[0] + side, place[1] + side)]


def better_sky(rgb: np.ndarray, sky: np.ndarray) -> tuple[Settings, str]:
    """Slider changes for a mask of the sky, and what kind of sky it is. `rgb` is the photo as it looks now."""
    small = cv2.resize(rgb, sky.shape[::-1], interpolation=cv2.INTER_AREA)
    inside = sky >= min(0.6, float(sky.max()))
    light, a, b = colour.to_lab(small.astype(np.float32) / 255)[inside].T
    level, a, b = float(light.mean()), float(a.mean()), float(b.mean())
    chroma, hue = float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)) % 360)
    burnt = float((light > 94).mean())
    values = {"highlights": -20 - min(50, burnt * 200), "dehaze": 8.0, "clarity": 8.0}
    if chroma > 9 and 215 < hue < 310:
        kind = "blue sky: deeper and cleaner"
        values |= {"exposure": np.clip((54 - level) / 22, -0.7, 0), "saturation": np.clip((38 / chroma - 1) * 45, 0, 30),
                   "tint": np.clip((262 - hue) * 0.6, -14, 8)}
    elif chroma > 14 and (hue < 105 or hue > 320):
        kind = "warm sky: richer light"
        values |= {"exposure": np.clip((58 - level) / 25, -0.6, 0), "vibrance": 25.0, "contrast": 10.0}
    else:
        kind = "grey sky: more shape in the clouds"
        flat = float(light.std()) < 3                     # nothing in it to bring out but noise
        values |= {"exposure": np.clip((62 - level) / 25, -0.6, 0), "temp": -6.0, "contrast": 8.0 if flat else 22.0,
                   "clarity": 4.0 if flat else 24.0, "dehaze": 6.0 if flat else 18.0}
    values["noise"] = 15.0                                # all this would lift the grain as well
    return {k: LOCAL[k].clamp(float(v)) for k, v in values.items()}, kind


def _lines(rgb: np.ndarray, least: float) -> tuple[np.ndarray, tuple[int, int]]:
    """Straight lines [x0, y0, x1, y1] in a small version of the picture, and its size."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    k = 800 / max(grey.shape)
    grey = cv2.GaussianBlur(cv2.resize(grey, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (0, 0), 1.5)
    h, w = grey.shape
    lines = cv2.HoughLinesP(cv2.Canny(grey, 40, 110), 1, np.pi / 720, 60 if least < 0.2 else 80, minLineLength=w * least, maxLineGap=12)
    return (np.empty((0, 4)) if lines is None else lines.reshape(-1, 4).astype(float)), (w, h)


def upright(rgb: np.ndarray, angle: float = 0) -> float:
    """The value of the vertical perspective slider that puts leaning walls upright; 0 when there are none."""
    lines, (w, h) = _lines(rgb, 0.12)
    ends = lines.reshape(-1, 2, 2)
    dx, dy = (ends[:, 1] - ends[:, 0]).T
    steep = np.abs(dy) > 2.2 * np.abs(dx)
    ends, length = ends[steep], np.hypot(dx, dy)[steep]
    middle = ends[:, :, 0].mean(axis=1) / w
    if min(length[middle < 0.45].sum(), length[middle > 0.55].sum()) < 0.35 * h:      # it takes both sides to see perspective
        return 0.0

    def leaning(value: float) -> np.ndarray:
        """Degrees from the vertical."""
        at = np.dstack([ends, np.ones(ends.shape[:2])]) @ pipeline._turn(w, h, angle, value).T
        at = at[..., :2] / at[..., 2:]
        return np.degrees(np.arctan2(*(at[:, 1] - at[:, 0]).T)) % 180

    def off(value: float) -> float:
        """How far the lines are from upright; what stays crooked by itself (a tree, a crane) counts for little."""
        away = np.minimum(leaning(value), 180 - leaning(value))
        return float((np.minimum(away, 4) * length).sum() / length.sum())

    values = np.arange(-100, 101, 2.0)
    best = float(values[np.argmin([off(v) for v in values])])
    return best if off(best) < 1.2 and off(0) - off(best) > 0.4 else 0.0


def horizon_angle(rgb: np.ndarray) -> float:
    lines, (width, _) = _lines(rgb, 0.25)
    if not len(lines):
        return 0.0
    dx, dy = (lines[:, 2:] - lines[:, :2]).T
    angle, length = np.degrees(np.arctan2(dy, dx)), np.hypot(dx, dy)
    angle = np.where(angle > 90, angle - 180, np.where(angle < -90, angle + 180, angle))
    level = np.abs(angle) < 9
    if not level.any():
        return 0.0
    best = angle[level][np.argmax(length[level])]
    agree = level & (np.abs(angle - best) < 0.7)
    if length[agree].sum() < width * 0.45:
        return 0.0
    tilt = float(np.average(angle[agree], weights=length[agree]))
    return round(-tilt, 1) if abs(tilt) >= 0.3 else 0.0
