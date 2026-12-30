"""Command line: develop a folder without opening the window."""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from . import __version__, automatic, lens, looks, nikon, restore, vision
from .colour import SPACES
from .export import base_folder, export
from .loader import RAW_EXTENSIONS, LoadError, find_photos
from .params import complete
from .store import Store

COMMANDS = ("export", "check")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="RAWDeveloper", description="RAW to JPEG with AI suggestions that learn your taste.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    ex = commands.add_parser("export", help="develop photos: your saved edits, or else what the AI suggests")
    ex.add_argument("source", type=Path, nargs="+", help="photos or folders")
    ex.add_argument("-o", "--output", type=Path, help="destination folder (default: JPEG or TIFF next to the photos)")
    ex.add_argument("--for", dest="target", metavar="PRESET", help="one of your export presets, such as Instagram or Print")
    ex.add_argument("-r", "--recursive", action="store_true", help="include sub-folders")
    ex.add_argument("--flat", action="store_true", help="everything in one folder, without the sub-folders of the source")
    ex.add_argument("--existing", choices=("number", "replace", "skip"), help="if a file is there already: name-2, replace it or skip it")
    ex.add_argument("--include-jpeg", action="store_true", help="also JPEG, TIFF and PNG files")
    ex.add_argument("--no-ai", action="store_true", help="photos without edits: only the standard rendering")
    ex.add_argument("--preset", help="apply one of your presets instead")
    ex.add_argument("--tiff", action="store_true", help="16-bit TIFF instead of JPEG")
    ex.add_argument("--enlarge", action="store_true", help="twice as large, with AI")
    ex.add_argument("--quality", type=int, choices=range(1, 101), metavar="1-100")
    ex.add_argument("--long-edge", type=int, metavar="PIXELS")
    ex.add_argument("--space", choices=SPACES)
    commands.add_parser("check", help="test that every part of the app is present and works")
    return parser


def _settings(path: Path, store: Store, args) -> dict:
    if args.preset:
        return complete(store.presets()[args.preset])
    if args.no_ai:
        store.follow([path])
        return automatic.starting_point(store, path)[0]
    prefs = store.load_preferences()
    return automatic.develop(path, store, prefs, prefs.auto)


def _export(args) -> int:
    store = Store()
    if args.preset and args.preset not in store.presets():
        print(f"No preset named {args.preset!r}. Yours: {', '.join(store.presets()) or 'none'}", file=sys.stderr)
        return 2
    photos = [(p, s if s.is_dir() else None) for s in args.source
              for p in (find_photos(s, args.recursive, args.include_jpeg) if s.is_dir() else [s])]
    chosen = {"folder": str(args.output) if args.output else None, "quality": args.quality,
              "long_edge": args.long_edge, "space": args.space, "format": "TIFF" if args.tiff else None, "enlarge": args.enlarge or None,
              "tree": False if args.flat else None, "existing": args.existing}
    prefs = store.load_preferences()
    if args.target and args.target not in prefs.export_presets:
        print(f"No export preset named {args.target!r}. Yours: {', '.join(prefs.export_presets)}", file=sys.stderr)
        return 2
    options = replace(prefs.preset(args.target) if args.target else prefs.export, **{k: v for k, v in chosen.items() if v is not None})
    photos = [(p, root) for p, root in photos                            # not what it exported itself, in a folder inside the source
              if not root or p.suffix.lower() in RAW_EXTENSIONS or base_folder(options, root) not in p.parents]
    failed, taken = 0, set()
    for n, (path, root) in enumerate(photos, 1):
        try:
            made = export(path, lambda path=path: _settings(path, store, args), options, root=root, taken=taken)
            print(f"[{n}/{len(photos)}] {made or f'{path.name}: exists already'}", flush=True)
        except (LoadError, OSError, ValueError) as exc:
            failed += 1
            print(f"[{n}/{len(photos)}] {path.name}: {exc}", file=sys.stderr)
    return 1 if failed or not photos else 0


def _check() -> int:
    """Used by the build to prove that the installed program is complete."""
    import numpy as np
    picture = np.full((240, 320, 3), 120, np.uint8)
    picture[80:160, 100:220] = (200, 60, 40)
    seen = vision.look(picture)
    subject = vision.outline(picture)
    found = lens.exact(lens.Optics("Canon", "Canon EOS 7D", "EF50mm f/1.8 STM", 50, 2))
    fine = {"scene model": seen.embedding is not None, "subject model": subject.max() > 0.5, "sky model": vision.sky(picture) is not None,
            "removal model": vision.fill(picture, picture[..., 0] > 150).shape == picture.shape,
            "enlarging model": restore.enlarge(picture).shape == (480, 640, 3), "Nikon lenses": len(nikon._known()[1]) > 500,
            "lens profiles": bool(found), "film looks": len(looks.groups()["Colour film"]) > 0}
    print(f"RAW Developer {__version__}: " + ", ".join(f"{name} {'ok' if ok else 'MISSING'}" for name, ok in fine.items()))
    return 0 if all(fine.values()) else 1


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace") if hasattr(stream, "reconfigure") else None       # any file name can be printed
    args = _parser().parse_args(argv)
    return _export(args) if args.command == "export" else _check()
