"""Takes the list of Nikon lens numbers from ExifTool (https://exiftool.org, lib/Image/ExifTool/Nikon.pm) into models/nikon.json.gz.

    python tools/build_nikon_lenses.py <Nikon.pm>

A Nikon SLR writes down a lens as eight numbers, scrambled; "key" holds the two tables to read them with.
"""
import gzip
import json
import re
import sys
from pathlib import Path

from raw_developer.nikon import DATA

text = Path(sys.argv[1]).read_text("utf-8")
ids: dict[str, list[str]] = {}
for number, name in re.findall(r"^    '((?:[0-9A-F]{2} ){7}[0-9A-F]{2})(?:\.\d+)?' => '(.+?)',", text, re.M):
    ids.setdefault(number.replace(" ", ""), []).append(name.replace("\\'", "'"))
key = re.search(r"^my @xlat = \((.*?)^\);", text, re.M | re.S)[1]
key = "".join(re.findall(r"0x([0-9a-f]{2})", key))
assert len(key) == 1024 and len(ids) > 400
DATA.write_bytes(gzip.compress(json.dumps({"key": key, "lenses": ids}, separators=(",", ":")).encode(), 9, mtime=0))
print(len(ids), "lens numbers,", DATA.stat().st_size, "bytes")
