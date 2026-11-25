# Dot Map

*This fork of SeedSigner adds Dot Maps. They are not part of upstream SeedSigner.*

A **Dot Map** is a BIP-39 seed drawn as a grid of dots, for example beads on a
board or dots punched or painted on a card. Each **row is one seed word**:

* 11 dots per row = the word's 11-bit BIP-39 wordlist index, most significant bit on the **left**
* a **black / filled** dot is a `1`, a **white / empty** dot is a `0`
* 24-word seed → 24 rows × 11 columns; 12-word seed → 12 rows × 11 columns
* row 1 (top) is word 1

```
word 1  "zoo"     = 2047 = 11111111111  ●●●●●●●●●●●
word 2  "abandon" =    0 = 00000000000  ○○○○○○○○○○○
word 3  "about"   =    3 = 00000000011  ○○○○○○○○○●●
```

The last row contains the BIP-39 checksum (8 bits for 24 words, 4 bits for
12 words), so almost every misread or mistranscribed grid is detected.

## Menus

```
Home ─ Scan ─┬─ Scan SeedQR     (the regular QR scanner: SeedQRs, PSBTs, descriptors, ...)
             └─ Scan Dot Map    (camera reads the grid → seed is loaded)

Seeds ─ <seed> ─ Backup Seed ─┬─ View seed words
                               ├─ Export as SeedQR
                               └─ Export Dot Map ─ Transcribe Dots (whole map, "Begin Dot Map")
                                                    └─ zoomed in, 4 rows at a time
                                                        └─ Confirm Dot Map? ─ scan it back / Done
```

### Scan Dot Map

The camera preview shows the **whole** camera frame, so you can see when the
complete grid is in view. While a grid is being read, it gets an outline:

* **green, "Hold steady"**: a valid seed was read; it's accepted once the
  same seed has been read twice in a row
* **yellow, "Checking dot map"**: a grid is visible but its checksum doesn't
  match (yet)

Each read is checked against the BIP-39 checksum as seen. **If that fails,
the grid is turned upside down and checked again**, in case the card is held
the wrong way around. A grid that fails both ways, three times in a row,
shows *Invalid checksum* with **Scan again**.
A grid with a row count other than 12 or 24 (for example 23 rows, when one
row is out of view) shows *Not a seed* instead.

About 1 in 16 12-word maps and 1 in 256 24-word maps are a valid seed **both**
ways up. For those the scanner never guesses: it shows *Which way up?* with
the first word of each reading, and you pick how the card was held.

A valid read continues like a scanned SeedQR: Finalize Seed, or the
passphrase entry if passphrases are set to *Required*.

If the preview is upside down or sideways on your hardware, set
**Settings → Advanced → Camera rotation**. The Dot Map scanner uses it too.

### Export Dot Map

If the seed's Dot Map is also a valid seed upside down, a *Mark the top!*
warning comes first: mark row 1 on the card so it is always scanned the
right way up.

1. **Transcribe Dots** shows the whole Dot Map, with **<** (back) at the top
   left and **Begin Dot Map** at the bottom, like *Transcribe SeedQR*.
2. **Begin Dot Map** zooms in. Four rows are highlighted at a time, with row
   (word) numbers on the left and column numbers 1–11 above. Move between
   rows with the joystick **up/down** (or left/right); **click** to finish.
3. **Confirm Dot Map?**: optionally scan the finished card. The result is
   *Success*, *does not match your original seed*, or *invalid checksum*;
   after either error you return to the zoomed-in view to fix it.

## Implementation

| File | What |
|---|---|
| `src/seedsigner/models/dot_map.py` | words ↔ rows, BIP-39 checksum, 180° retry, `DotMapScanTracker` (when to accept or report a read). Pure Python, no numpy. |
| `src/seedsigner/helpers/gridreader/` | grid detection in a camera frame (numpy + OpenCV), vendored unchanged from the `grid-pattern-recognition` project |
| `src/seedsigner/gui/screens/scan_screens.py` | `DotMapScanScreen`: live preview + detection |
| `src/seedsigner/gui/screens/seed_screens.py` | `SeedTranscribeDotMap*Screen`: whole, zoomed-in, confirm prompt |
| `src/seedsigner/views/scan_views.py` | `ScanMenuView`, `ScanDotMapView`, `ScanDotMapInvalidView`, `ScanDotMapOrientationView` |
| `src/seedsigner/views/seed_views.py` | `SeedBackupView` *Export Dot Map* and the `SeedTranscribeDotMap*View` flow |

### Dependencies

Scanning needs **OpenCV** (`cv2`) and numpy. They are imported only when a Dot
Map scan starts; everything else, including *Export Dot Map*, works without
OpenCV.

* Desktop / tests: `pip install opencv-python-headless`
* SeedSigner OS has no OpenCV. The `seedsigner-gridscan` project builds a
  `cv2` module for it (Python 3.12, armv7, NumPy 1.25).

### Running it on a SeedSigner

SeedSigner OS keeps its system inside the kernel image, so the fork is added as
an extra boot-time archive with the `seedsigner-gridscan` builder. That builder
also supplies OpenCV:

```bash
cd ../seedsigner-gridscan
python3 build_sdcard.py build <SeedSigner SD files> -o dist/seedsigner-dotmap-sdcard \
        --seedsigner-fork ../seedsigner-dotmap
```

Copy the folder's contents to a FAT32 microSD card. To include the
non-English translations, run `python setup.py compile_catalog` in this
repository before building.

### Tests

```bash
pytest tests/test_dot_map.py tests/test_flows_dot_map.py   # model + menu flows
pytest tests/test_dot_map_camera.py                        # real OpenCV detection, synthetic camera frames
```

`test_dot_map_camera.py` runs `tests/dot_map_camera_check.py` in a separate
process, because the regular suite replaces numpy with a mock. It feeds tilted
photos of Dot Map cards through `DotMapScanScreen._run()` as sideways camera
frames: 24 words, camera rotation 0° and 180°, a 12-word card held upside
down, a card with an invalid checksum, and a frame with no grid. It is
skipped if OpenCV is not installed.
