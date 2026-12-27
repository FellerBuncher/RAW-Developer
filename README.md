# RAW Developer

Turns RAW photos into finished JPEGs. The AI suggests a value for **every slider**, you change what you like, and it
**learns your taste** from what you keep. It is the next step after
[RAW Sorter](https://github.com/FellerBuncher/RAW-Sorter), and works just as well on its own.

Your photos stay on your PC: no cloud, no account. The only connection is the update check with GitHub, which you can
turn off.

![RAW Developer](docs/screenshot.png)
<sub>Screenshot with synthetic test images.</sub>

## Install (Windows)

Download **`RAWDeveloper-Setup.exe`** from [Releases](https://github.com/FellerBuncher/RAW-Developer/releases/latest)
and run it. One file, no administrator rights, nothing else to install.

Windows may warn about an unknown publisher, because the installer is not code-signed: choose *More info → Run anyway*.

**It updates itself.** The app looks for a newer release on GitHub, downloads it in the background, checks its SHA-256
and installs it when you restart or close the app. Your edits, presets and learned taste stay.

## Developing

- **Suggest all** sets every slider for this photo, or for all photos you selected. The **AI button next to a slider**
  does only that one, and tells you why it chose the value.
- The AI recognises the scene (aviation, birds, portrait, landscape, night…), renders the photo and measures the result,
  so its suggestions suit the picture instead of being one fixed recipe.
- Every value is yours to change. Double-click a slider to reset it. Undo goes back as far as you like.
- Light, colour, presence, tone curves, colour mixer per hue, colour grading, sharpening and noise reduction, vignette
  and grain, crop, straighten, rotate and mirror.
- **Before / after** next to each other or with a split you can drag, zoom to 1:1, histogram with clipping warnings.

## It learns

When you export a photo or go to the next one, the app compares what you kept with what the AI had suggested, and remembers the
difference together with a fingerprint of the picture. The next suggestion leans towards your choices on *similar*
photos: what you like for jets does not change your portraits. In *Settings* you choose how strongly it suggests, which
sliders it may touch, and you can make it forget everything.

## Filters and LUTs

Eleven built-in filters with a live preview of your own photo and a strength slider. **Import LUT** adds your own:
`.cube` files (3D and 1D) and HaldCLUT images. LUTs are applied to the finished picture, as made for sRGB photos;
LUTs meant for log video will look too strong.

## Search by person, aircraft or anything else

The names RAW Sorter gave (people, aircraft types, birds, kind of scene) are searchable: type `phantom` or `anna`, or
pick one from the list, and choose a minimum number of stars. Words are combined, so `anna concert` finds Anna at
concerts. *Everywhere* also searches the folders you do not have open. The app reads the XMP files and RAW Sorter's own list; it changes neither.

RAW Sorter's *Develop* button opens the folder you are looking at, with the same photo selected.

## Export

JPEG with quality, size, sharpening, sRGB / Display P3 / Adobe RGB, file name pattern and folder. EXIF, stars and
keywords go along. RAW files are **never changed**; edits live in the app's own database, and optionally in XMP files
next to the photos.

## Command line

```
RAWDeveloper.exe export D:\Photos -o D:\Finished --long-edge 2560
RAWDeveloper.exe export --help
```

It uses your saved edits, and AI suggestions for photos you have not edited.

## What it does not do

No local adjustments (masks, healing) and no lens-profile corrections.

## Development

```
python -m pip install -e .[dev]
python -m raw_developer                 # run it
python -m pytest -n auto                # tests
python -m ruff check .                  # style
packaging\build.ps1                     # dist\RAWDeveloper-Setup.exe
```

To release: raise `__version__` in `raw_developer/__init__.py`, push, and push the tag `v<version>`. GitHub Actions
tests, builds, checks the installer and publishes it; installed apps then update themselves.

| Module | Task |
|---|---|
| `params.py` | every slider: name, range, panel |
| `loader.py`, `colour.py`, `pipeline.py` | RAW to picture, in linear Rec. 2020 floating point |
| `vision.py`, `suggest.py`, `learning.py` | what is in the photo, what suits it, what you like |
| `looks.py`, `export.py`, `metadata.py`, `sidecar.py`, `tags.py` | filters and LUTs, JPEG, EXIF, XMP, search |
| `store.py`, `updater.py`, `cli.py` | your data, updates, command line |
| `gui/` | the window |

## Licence and credits

MIT. Uses [LibRaw](https://www.libraw.org) through rawpy, OpenCV, ONNX Runtime and Qt (PySide6). The models are listed in
[raw_developer/models](raw_developer/models/README.md).
