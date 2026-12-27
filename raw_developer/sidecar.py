"""XMP sidecars: reading stars, keywords and exposure (RAW Sorter, Lightroom, Bridge...), and writing our settings."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from html import escape, unescape
from pathlib import Path

from . import colour
from .params import COLOURS, Settings

RAW_SORTER = 'x:xmptk="RAW Sorter"'
OURS = 'x:xmptk="RAW Developer"'
EMPTY = f"""<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" {OURS}>
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""></rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"""
ADOBE = {                       # our slider -> Camera Raw's name for it
    "exposure": "Exposure2012", "contrast": "Contrast2012", "highlights": "Highlights2012", "shadows": "Shadows2012",
    "whites": "Whites2012", "blacks": "Blacks2012", "vibrance": "Vibrance", "saturation": "Saturation",
    "texture": "Texture", "clarity": "Clarity2012", "dehaze": "Dehaze", "sharpen": "Sharpness",
    "noise": "LuminanceSmoothing", "noise_colour": "ColorNoiseReduction", "vignette": "PostCropVignetteAmount",
    **{f"{ours}_{c}": f"{theirs}Adjustment{c.capitalize()}" for c in COLOURS
       for ours, theirs in (("hue", "Hue"), ("sat", "Saturation"), ("lum", "Luminance"))},
}


@dataclass
class Info:
    rating: int | None = None                      # -1 = rejected
    keywords: list[str] = field(default_factory=list)
    exposure: float | None = None


def find(photo: Path) -> Path | None:
    return next((p for p in (photo.with_suffix(".xmp"), Path(f"{photo}.xmp")) if p.exists()), None)


def read(photo: Path) -> Info:
    path = find(photo)
    try:
        text = path.read_text(encoding="utf-8", errors="replace") if path else ""
    except OSError:
        text = ""
    stars = re.search(r'xmp:Rating(?:="|>)\s*(-?\d)', text)
    exposure = re.search(r'crs:Exposure2012(?:="|>)\s*([+-]?[\d.]+)', text)
    subject = re.search(r"<dc:subject>(.*?)</dc:subject>", text, re.S)
    words = re.findall(r"<rdf:li[^>]*>(.*?)</rdf:li>", subject.group(1), re.S) if subject else []
    return Info(int(stars.group(1)) if stars else None, [unescape(w).strip() for w in words if w.strip()],
                float(exposure.group(1)) if exposure else None)


def write_settings(photo: Path, s: Settings, kelvin: float) -> None:
    """Put the sliders into the sidecar as Camera Raw settings; everything else in it stays as it was."""
    path = find(photo) or photo.with_suffix(".xmp")
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else EMPTY
    values = {name: f"{s[key]:+.2f}" if key == "exposure" else f"{s[key]:.0f}" for key, name in ADOBE.items()}
    values |= {"ProcessVersion": "11.0", "HasSettings": "True", "ConvertToGrayscale": str(bool(s["bw"]))}
    if s["temp"] or s["tint"]:
        values |= {"WhiteBalance": "Custom", "Temperature": f"{colour.temp_to_kelvin(s['temp'], kelvin):.0f}",
                   "Tint": f"{s['tint']:+.0f}"}
    else:
        values["WhiteBalance"] = "As Shot"
        text = _remove(_remove(text, "Temperature"), "Tint")
    for name in values:
        text = _remove(text, name)
    start = re.search(r"<rdf:Description\b", text)
    if not start:
        raise ValueError(f"{path.name} is not a valid sidecar")
    space = "" if "xmlns:crs=" in text else ' xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"'
    attributes = "".join(f'\n    crs:{k}="{v}"' for k, v in values.items())
    text = f"{text[:start.end()]}{space}{attributes}{text[start.end():]}"
    # RAW Sorter rewrites sidecars it recognises as its own; signing it makes it keep our settings.
    path.write_text(text.replace(RAW_SORTER, OURS), encoding="utf-8")


def _remove(text: str, name: str) -> str:
    text = re.sub(rf'\s+crs:{name}="[^"]*"', "", text)
    return re.sub(rf"\s*<crs:{name}>[^<]*</crs:{name}>", "", text)


def packet(info: Info) -> bytes:
    """Stars and keywords for inside an exported JPEG."""
    words = "".join(f"<rdf:li>{escape(k)}</rdf:li>" for k in info.keywords)
    subject = f"<dc:subject><rdf:Bag>{words}</rdf:Bag></dc:subject>" if words else ""
    stars = f' xmp:Rating="{info.rating}"' if info.rating is not None else ""
    return EMPTY.replace('rdf:about="">', 'rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"\n    '
                         f'xmlns:dc="http://purl.org/dc/elements/1.1/"{stars}>{subject}').encode()
