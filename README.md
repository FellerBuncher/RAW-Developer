# RAW Developer

Turns RAW photos into finished JPEGs (or 16-bit TIFFs). The AI suggests a value for **every slider**, you change what you like, and it
**learns your taste** from what you keep.

> ### Use both tools together
> 1. [**RAW Sorter**](https://github.com/FellerBuncher/RAW-Sorter) recognises and rates your photos and sorts them into folders.
> 2. **RAW Developer** (this one) turns the best ones into finished JPEGs or TIFFs.
>
> They are made to be used in conjunction: *Develop* in RAW Sorter opens your photos here, and the stars, names and exposure
> corrections you gave there come along. RAW Developer also works on its own.
> Get the other one here: **<https://github.com/FellerBuncher/RAW-Sorter>**

Your photos stay on your PC: no cloud, no account. The only connections are the update check with GitHub, which you can
turn off, and one download if you choose to use AI noise reduction.

![RAW Developer](docs/screenshot.png)
<sub>Screenshot with synthetic test images.</sub>

## Install (Windows)

Download **`RAWDeveloper-Setup.exe`** from [Releases](https://github.com/FellerBuncher/RAW-Developer/releases/latest)
and run it. One file, no administrator rights, nothing else to install.

Windows may warn about an unknown publisher, because the installer is not code-signed: choose *More info → Run anyway*.

**It updates itself.** The app looks for a newer release on GitHub, downloads it in the background, checks its SHA-256
and installs it when you restart or close the app. Your edits, presets and learned taste stay.

## Browsing folders

**Browse** (`G`) shows the folders of your PC with thumbnails: a tree on the left, tiles of the folders inside the one you are in, and
the photos with their name and stars. Search, stars and everything under *Photos* work there too, also on several photos at once.
Double-click a photo (or press `Enter`) to develop it; `G` brings you back.

## Developing

- **Suggest all** sets every slider for this photo, or for all photos you selected. The **AI button next to a slider**
  does only that one, and tells you why it chose the value.
- The AI recognises the scene (aviation, birds, portrait, landscape, night…), renders the photo and measures the result,
  so its suggestions suit the picture instead of being one fixed recipe.
- Every value is yours to change. Double-click a slider to reset it. Undo goes back as far as you like.
- Light, colour, presence, tone curves, colour mixer per hue, colour grading, **unsharp mask** (amount, radius, threshold),
  noise reduction, vignette and grain, crop, straighten, rotate and mirror.
- **AI noise reduction** for high ISO: takes the grain away and keeps rivets and markings. It runs on the graphics card if there
  is one, otherwise on the processor; count on one to several minutes per photo. The first time it downloads its model (54 MB).
- **Perspective**: puts leaning buildings upright, by hand or with the AI button.
- **Versions**: several edits of one photo, without copying the file.
- **Paper** (`S`) previews a print on glossy or matte paper, canvas or newspaper, or with the ICC profile of your print shop.
- **Before / after** next to each other or with a split you can drag, zoom to 1:1, histogram.
- Two checkboxes show **overexposure** (red on the photo, blue for solid black; `O`) and the **focus points** the camera used (`P`;
  Canon, and Nikon mirrorless or live view).

### Keys

RAW Sorter uses the same keys for the same things.

| Key | Both tools |
|---|---|
| `←` `→` or `PgUp` `PgDn` | previous / next photo (the arrows move a slider while you are using it) |
| `F`, `F11` or `Enter` | full screen, `Esc` to leave it |
| `Z` | 100% / whole photo |
| `O` / `P` | overexposure / focus points |
| `Ctrl+Z` | undo |
| `Ctrl+O` / `Ctrl+,` | open a folder / preferences |

| Key | Only here |
|---|---|
| `A` | let the AI set every slider |
| `\` / `Y` | before / before and after |
| `R` / `H` / `E` | crop / heal / remove (erase) |
| `S` | print preview |
| `G` | folders and thumbnails / the photo |
| `Ctrl+C` / `Ctrl+V` | copy / paste the settings |
| `Ctrl+Y` | redo |
| `Ctrl+F` / `Ctrl+E` | search / export |
| `Ctrl+Shift+E` | export the whole folder automatically |
| `Del` | delete (to the Recycle Bin) |

## Everything automatically

**✦ Auto** (`Ctrl+Shift+E`) develops and exports the whole folder, with or without its sub-folders:

1. The AI sets every slider for every photo, uses the filter you usually choose for such photos, and improves the sky. It can also crop and
   bring out vapour. Photos you edited yourself keep your edit.
2. When it is ready the exported photos open. Select what you do not like and press `Del`: it goes to the Recycle Bin, the RAW file stays.
3. In RAW Sorter, **Develop ▾ → RAW files without an export** (`C`) finds the RAW files that belong to what you deleted, copies or moves them to
   another folder and opens them here, to adjust by hand. They start from what the AI made.
4. What you change is learned, so the next automatic export suits you better.

*Stop* finishes the photo it is working on and leaves the rest; the next time it goes on with the photos that have no export yet.

## It learns

When you export a photo or go to the next one, the app compares what you kept with what the AI had suggested, and remembers the
difference together with a fingerprint of the picture. The next suggestion leans towards your choices on *similar*
photos: what you like for jets does not change your portraits. In the preferences (⚙) you choose how strongly it suggests, which
sliders it may touch, and you can make it forget everything. It also learns which filter you like for which photos. An automatic export
teaches it nothing by itself: only what you change does.

## Several photos at once

Select photos in the strip or in the folder browser and open **Photos** (or right-click the strip):

- **Match a series**: edit one photo and the others get the same look. Not a copy of the sliders: exposure and white balance are worked
  out for every photo, so the brightness and colour come out the same.
- **Find and heal dust**: finds the dark spots that dust on the sensor leaves in skies. With several photos it only counts spots that
  return in the same place, so smoke and birds are left alone.
- **Merge to HDR**: photos with different exposures become one with detail in the sky and in the shadows. Things that moved are taken
  from one photo.
- **Merge to panorama**: photos that overlap become one wide photo.

A merge is saved as a new DNG next to the photos, which you develop like any other RAW file.

## Filters and LUTs

Eleven filters and 131 film looks (colour, black and white and instant film, creative), all previewed on your own photo, with
a strength slider. **Import LUT** adds your own: `.cube` files (3D and 1D) and HaldCLUT images. LUTs for log video work
too: the app recognises S-Log3, V-Log, C-Log3, LogC3, F-Log, F-Log2 and D-Log by name and converts your photo first.
Right-click a LUT to change what it was made for.

## Artistic

Ten styles: oil paint, watercolour, pencil, coloured pencil, ink, comic, print dots, poster, engraving and mosaic, with
strength and detail. Also lens blur, glow, halation, fade, light leak and borders. The export has the same brush strokes as
the preview.

## Masks, removing and healing

- **Remove** (`E`): paint over something and the AI takes it out, on your own PC. Painting a part is enough: it finds the
  whole object. Right-click the place to bring it back.
- **Better sky**: the AI finds the sky, sees whether it is blue, grey or a sunset, and improves it. The aircraft in front stays
  as it is.
- **Vapour**: brings out condensation over the wings and at the wingtips. The AI looks for the aircraft and works only
  around it. It strengthens what is there and does not invent any.
- **Masks**: subject and sky (found by the AI), brush, circle, gradient, **brightness and colour** (click the photo to pick), each
  with its own set of sliders. Invert the subject and add lens blur for a soft background.
- **Heal** (`H`): click a dust spot; drag its source if you know a better one.

## Cameras and lens corrections

RAW files of the common cameras, with Canon (CR2, CR3) and Nikon (NEF; D, Z and Coolpix) first. Support for Sony cameras is
**not planned**.

Distortion, colour fringes and dark corners are corrected with the measurements of [Lensfun](https://lensfun.github.io):
more than 1500 lenses, including most Canon EF and EF-S, Nikon F and Z, and Sigma lenses for both. Nikon
SLRs do not write the name of the lens; the app works it out from the code they do write. If your lens has not been measured, choose a similar one once
(the app remembers it) or use the sliders.

**Other brands of lenses will be added on request**: [ask for yours](https://github.com/FellerBuncher/RAW-Developer/issues) and
mention the full name of the lens and your camera.

## Search by person, aircraft or anything else

The names RAW Sorter gave (people, aircraft types, birds, kind of scene) are searchable: type `phantom` or `anna`, or
pick one from the list, and choose a minimum number of stars. Words are combined, so `anna concert` finds Anna at
concerts. *Everywhere* also searches the folders you do not have open. The app reads the XMP files and RAW Sorter's own list; it changes neither.

RAW Sorter's *Develop* button opens the photos you selected there, or the whole folder.

## Export

The exported photo keeps its **file name**, and the export folder gets the same **sub-folders** as the folder you opened. If a file is
there already you choose: keep both, replace it or leave it.

JPEG or 16-bit TIFF with size, sharpening, sRGB / Display P3 / Adobe RGB, file name pattern and folder. EXIF, stars and
keywords go along. The arrow on the Export button exports at once with a **preset**: Full size, Instagram, Print, Web, or your own.
**Twice as large with AI** helps hard crops. It makes up fine detail, so check small text.

RAW files are **never changed**; edits live in the app's own database, and optionally in XMP files next to the photos.

## Command line

```
RAWDeveloper.exe export D:\Photos -o D:\Finished --long-edge 2560
RAWDeveloper.exe export D:\Photos -r -o D:\Finished --existing skip
RAWDeveloper.exe export D:\Photos\IMG_1.CR2 --for Print
RAWDeveloper.exe export --help
```

It uses your saved edits, and for photos you have not edited what **✦ Auto** would do. `-r` includes the sub-folders and keeps them in the
export folder; `--flat` puts everything in one folder.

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
| `vision.py`, `suggest.py`, `learning.py`, `automatic.py` | what is in the photo, what suits it, what you like, all of it at once |
| `lens.py`, `nikon.py`, `local.py`, `art.py` | lens corrections, Nikon's own data, masks and removing, artistic styles |
| `restore.py`, `merge.py`, `paper.py` | AI noise reduction and enlarging, HDR and panorama, print preview |
| `looks.py`, `export.py`, `tiff.py`, `metadata.py`, `sidecar.py`, `tags.py` | filters and LUTs, JPEG, TIFF and DNG, EXIF, XMP, search |
| `store.py`, `updater.py`, `cli.py` | your data, updates, command line |
| `gui/` | the window |

## Licence and credits

Free to use, but not to change: see [LICENSE](LICENSE). Uses [LibRaw](https://www.libraw.org) through rawpy, [Lensfun](https://lensfun.github.io) (LGPL-3.0) through lensfunpy,
OpenCV, ONNX Runtime and Qt (PySide6). The AI models, lens measurements and film looks have their own licences, listed in
[raw_developer/models](raw_developer/models/README.md). Names of films, cameras and lenses are trademarks of their owners and
only say what a look or profile resembles; this project is not connected to them.
