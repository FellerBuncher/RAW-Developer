"""Developing photos without anyone looking on: the sliders, the filter and the corrections the AI would suggest."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import local, looks, pipeline, sidecar, vision
from .learning import Taste
from .loader import Photo, load_photo
from .params import NO_AI, ONE_PHOTO, PARAMS, Settings, complete, defaults, in_panel
from .store import AutoOptions, Preferences, Store
from .suggest import Advice, Advisor, better_sky

ART = {"art", *(p.key for p in in_panel("art"))}


def small_render(photo: Photo, settings: Settings, edge: int) -> np.ndarray:
    """The finished photo as a thumbnail."""
    pixels = pipeline.geometry(photo, settings)
    k = edge / max(pixels.shape[:2])
    small = cv2.resize(pixels, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    frame = pipeline.Frame((small.shape[1], small.shape[0]), scale=photo.scale * k, photo=photo.full_size)
    return pipeline.render(small, settings, photo.kelvin, photo.base_ev, frame)


def useful(advice: Advice) -> Settings:
    """Only the sliders the AI (or your taste) really has something to say about."""
    return {k: v for k, v in advice.values.items() if PARAMS[k].ai or k in advice.learned}


def allowed(prefs: Preferences) -> list[str]:
    """The sliders the AI may set by itself."""
    return [k for k in PARAMS if k not in NO_AI and k not in prefs.ai_off]


def usual_filter(taste: Taste, advisor: Advisor, settings: Settings) -> Settings:
    """The filter you mostly choose for photos like this one, unless there is one already."""
    found = None if settings["look"] else taste.look(advisor.seen)
    return {"look": found[0], "look_amount": found[1]} if found and looks.table(found[0]) is not None else {}


def find_area(photo: Photo, settings: Settings, kind: str) -> tuple[Settings, str] | None:
    """A mask of the subject, the sky or the vapour around an aircraft; the last two also get slider values."""
    now = settings | {k: v for k, v in defaults().items() if k in ONE_PHOTO or k in ART}      # masks are for the uncropped photo
    rgb = small_render(photo, now, 1200)
    strength = {"subject": vision.outline, "sky": vision.sky, "vapour": vision.around}[kind](rgb)
    if strength is None:
        return None
    values, why = better_sky(rgb, strength) if kind == "sky" else \
        ({"vapour": 60.0, "clarity": 10.0}, "vapour brought out") if kind == "vapour" else ({}, "")
    return local.found_mask(strength) | {"values": values}, why


def starting_point(store: Store, path: Path) -> tuple[Settings, set[str], bool]:
    """Your saved edit, or else an exposure correction from RAW Sorter. The last value: is it an edit?"""
    saved = store.edit(path)
    if saved:
        return *saved, True
    ev = sidecar.read(path).exposure
    return complete({"exposure": PARAMS["exposure"].clamp(ev)} if ev else {}), set(), False


def suggest(path: Path, store: Store, prefs: Preferences, o: AutoOptions) -> tuple[Settings, set[str]]:
    """Everything the AI would do with this photo, and which sliders it set. Your own edits are not looked at."""
    photo, taste = load_photo(path), store.taste()
    ev = sidecar.read(path).exposure
    now = complete({"exposure": PARAMS["exposure"].clamp(ev)} if ev else {})
    advisor = Advisor(photo, now)
    values = useful(advisor.advise(allowed(prefs), now, prefs.ai_strength / 100, taste))
    now |= values
    if o.filter:
        now |= usual_filter(taste, advisor, now)
    masks = []
    for kind, wanted in (("sky", o.sky), ("vapour", o.vapour and advisor.scene == "aviation")):
        if wanted and (found := find_area(photo, now, kind)):
            masks.append({"kind": kind, "invert": False} | found[0])
    if masks:
        now["masks"] = masks
    if o.crop:
        w, h = photo.full_size
        now["crop"] = Advisor(photo, now).crop((w, h))
    return now, set(values)


def develop(path: Path, store: Store, prefs: Preferences, o: AutoOptions) -> Settings:
    """The settings for an automatic export. Photos you edited keep your edit; what the AI made earlier is made
    again, with what it learned since. The result is saved, so you can go on from there by hand."""
    store.follow([path])
    saved = store.edit(path)
    if saved and not store.is_automatic(path):
        return saved[0]
    settings, touched = suggest(path, store, prefs, o)
    store.save_automatic(path, settings, touched)
    return settings
