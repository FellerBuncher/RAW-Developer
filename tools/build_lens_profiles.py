"""Packs the current LensFun database (https://github.com/lensfun/lensfun, data/db) into models/lenses.xml.gz.

    python tools/build_lens_profiles.py <folder data/db>

lensfunpy contains an older database and reads format 1; this drops what only format 2 knows, like LensFun's own converter.
"""
import gzip
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from raw_developer.lens import PROFILES

root = ET.Element("lensdatabase", version="1")
for file in sorted(Path(sys.argv[1]).glob("*.xml")):
    root.extend(ET.parse(file).getroot())
for calibration in root.iter("calibration"):
    for item in [c for c in calibration if c.get("model") == "acm"]:
        calibration.remove(item)
    for item in calibration.findall("distortion"):
        if real := item.attrib.pop("real-focal", None):
            ET.SubElement(calibration, "real-focal-length", {"focal": item.get("focal"), "real-focal": real})
for thing in root:
    for tag in ("maker", "model"):                       # translations and marketing names
        for name in [n for n in thing.findall(tag) if n.get("lang")]:
            thing.remove(name)
for element in root.iter():
    element.text, element.tail = (element.text or "").strip() or None, None
PROFILES.write_bytes(gzip.compress(ET.tostring(root), 9, mtime=0))
print(PROFILES, PROFILES.stat().st_size, "bytes")
