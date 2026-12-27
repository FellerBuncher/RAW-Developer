"""Packs film simulations (HaldCLUT pictures) into models/films.xz.

    python tools/build_film_looks.py <folder with the pictures>

Sources, both CC BY-SA 4.0: the RawTherapee Film Simulation Collection (Pat David, Pavlov Dmitry, Michael Ezra) and
PictureFX (Marc Roovers). The tables are made smaller: 21 steps per colour instead of 144.
"""
import json
import lzma
import re
import sys
from pathlib import Path

import numpy as np

from raw_developer import looks

GROUPS = {"Colour film": [], "Black & white film": [], "Instant film": [], "Creative": []}
grid = looks.lattice(np.linspace(0, 1, looks.FILM_GRID))
for file in sorted(Path(sys.argv[1]).rglob("*.png"), key=lambda f: f.stem.split("__")[-1].lower()):
    name = re.sub(r" \d$", "", file.stem.split("__")[-1])
    creative = "FX-" in name or "CreativePack" in str(file)
    if creative:
        name = re.sub(r"(?<=[a-z])(?=[A-Z0-9])", " ", re.sub(r"^\w+FX-", "", name)).replace("-", " ")
        name = name[0] + name[1:].lower().replace("b&w", "B&W").replace("infra red", "infrared")
    group = "Creative" if creative else "Instant film" if re.match(r"Polaroid|Fuji FP", name) else \
        "Black & white film" if "Black and White" in str(file) else "Colour film"
    GROUPS[group].append((name, np.round(looks.sample(looks.read_lut(file, full=True), grid) * 255).astype(np.uint8)))
tables = np.stack([t for looks_ in GROUPS.values() for _, t in looks_])
steps = np.diff(tables, axis=3, prepend=0).astype(np.uint8).transpose(0, 4, 1, 2, 3)          # differences compress far better
head = json.dumps({g: [n for n, _ in looks_] for g, looks_ in GROUPS.items()}).encode()
looks.FILMS.write_bytes(lzma.compress(head + b"\n" + steps.tobytes(), preset=9))
print(len(tables), "looks,", looks.FILMS.stat().st_size, "bytes")
