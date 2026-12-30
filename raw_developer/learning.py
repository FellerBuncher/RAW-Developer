"""Learning your taste: the difference between what the AI suggested and what you kept.

Every finished photo is one example. For a new photo, examples that look alike (CLIP fingerprint) and show the same
kind of scene count most, and recent ones count more than old ones. With few examples the correction stays small.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .params import PARAMS, Settings
from .vision import Seen

CAUTION = 1.5                  # examples' worth of doubt: one photo moves a slider 40% of the way
HALF_LIFE = 150                # photos after which an example counts half
ZONES = ("shadows", "midtones", "highlights")
SKIP = {"look", "look_amount", "angle"} | {f"grade_{z}_{part}" for z in ZONES for part in ("hue", "sat")}


@dataclass
class Example:
    scene: str
    embedding: np.ndarray | None
    neutral: Settings              # the AI's suggestion without your taste
    final: Settings                # what you kept; only sliders you or the AI touched


class Taste:
    def __init__(self, examples: list[Example]):
        """`examples` from old to new."""
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def _weights(self, seen: Seen) -> np.ndarray:
        age = np.arange(len(self.examples))[::-1]
        w = 0.5 ** (age / HALF_LIFE)
        for i, e in enumerate(self.examples):
            w[i] *= 1.0 if e.scene == seen.scene else 0.25
            if e.embedding is not None and seen.embedding is not None:
                w[i] *= min(1.0, float(np.exp(6 * (e.embedding @ seen.embedding - 0.85))))
        return w

    def corrections(self, seen: Seen, keys: Iterable[str]) -> dict[str, tuple[float, int]]:
        """Per slider: how much to add to the AI's value, and how many photos say so."""
        if not self.examples:
            return {}
        w, out = self._weights(seen), {}
        for key in set(keys) - SKIP:
            pairs = [(w[i], e.final[key] - e.neutral.get(key, PARAMS[key].default))
                     for i, e in enumerate(self.examples) if key in e.final]
            if not pairs:
                continue
            weight, delta = np.array(pairs, dtype=float).T
            value = float((weight * delta).sum() / (weight.sum() + CAUTION))
            if abs(value) >= PARAMS[key].span * 0.004:
                out[key] = value, int((weight > 0.1).sum())
        return out

    def look(self, seen: Seen) -> tuple[str, float] | None:
        """The filter you chose for most photos like this one, and how strong; it takes at least two."""
        if not self.examples:
            return None
        w, votes = self._weights(seen), {}
        for i, e in enumerate(self.examples):
            if "look" in e.final:                                             # not kept by older versions
                votes.setdefault(e.final["look"], []).append((w[i], e.final.get("look_amount", 100)))
        total = sum(weight for pairs in votes.values() for weight, _ in pairs)
        for look, pairs in votes.items():
            if look and len(pairs) > 1 and (mine := sum(weight for weight, _ in pairs)) >= 0.5 * (total + CAUTION):
                return look, PARAMS["look_amount"].clamp(sum(weight * amount for weight, amount in pairs) / mine)
        return None

    def grading(self, seen: Seen, keys: Iterable[str], advice) -> Settings:
        """Colour grading is a hue and an amount, which only mean something together: average them as arrows."""
        out: Settings = {}
        w = self._weights(seen) if self.examples else []
        for zone in ZONES:
            hue_key, sat_key = f"grade_{zone}_hue", f"grade_{zone}_sat"
            if not {hue_key, sat_key} & set(keys):
                continue
            arrows = [(w[i], e.final.get(sat_key, 0) * np.exp(1j * np.radians(e.final.get(hue_key, 0))))
                      for i, e in enumerate(self.examples) if sat_key in e.final or hue_key in e.final]
            if not arrows:
                continue
            mean = sum(a * b for a, b in arrows) / (sum(a for a, _ in arrows) + CAUTION)
            if abs(mean) >= 1:
                out[hue_key] = PARAMS[hue_key].clamp(np.degrees(np.angle(mean)) % 360)
                out[sat_key] = PARAMS[sat_key].clamp(abs(mean))
                advice.learned[hue_key] = advice.learned[sat_key] = len(arrows)
                advice.reasons[hue_key] = advice.reasons[sat_key] = f"Your taste, from {len(arrows)} photo{'s' * (len(arrows) != 1)}"
        return {k: v for k, v in out.items() if k in set(keys)}

    def summary(self) -> list[tuple[str, str, float, int]]:
        """(scene, slider, average change, photos) for everything you consistently do differently."""
        found: dict[tuple[str, str], list[float]] = {}
        for e in self.examples:
            for key in set(e.final) - SKIP:
                found.setdefault((e.scene, key), []).append(e.final[key] - e.neutral.get(key, PARAMS[key].default))
        rows = [(scene, key, float(np.mean(d)), len(d)) for (scene, key), d in found.items()]
        rows = [r for r in rows if abs(r[2]) >= PARAMS[r[1]].span * 0.01]
        return sorted(rows, key=lambda r: (r[0], -abs(r[2]) / PARAMS[r[1]].span))
