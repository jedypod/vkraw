# Input formats and sequences

vkraw reads individual RAW stills, numbered image sequences and cinema RAW
clips. You can add files and folders to the desktop queue or pass their
paths on the command line.

## Input discovery and output folders

On the command line, specify files, folders or quoted filename patterns
such as `'shots/*.DNG'`. vkraw searches folders recursively, resolves paths,
removes duplicates and sorts filenames in natural order. It follows a
symbolic link if you specify it directly, but skips links to directories
during a folder search.

For a folder or a quoted pattern, vkraw reproduces the folder hierarchy
under the output directory, including the top-level folder. If you leave
a pattern unquoted and your shell expands it into individual filenames,
vkraw writes the files directly into the output directory.

```mermaid
flowchart LR
    subgraph Inputs
        F1["shoot/A001.MLV"]
        F2["shoot/A002/A002_0001.dng ..."]
        F3["stills/IMG_0010.CR3"]
    end
    subgraph Default["Default ({name}/{name}.%05d)"]
        O1["out/shoot/A001/A001.01001.exr"]
        O2["out/shoot/A002/A002.01001.exr"]
        O3["out/stills/IMG_0010.exr"]
    end
    subgraph Flat["Flat ({name}.%05d)"]
        L1["out/shoot/A001.01001.exr"]
        L2["out/shoot/A002.01001.exr"]
        L3["out/stills/IMG_0010.exr"]
    end
    F1 --> O1
    F2 --> O2
    F3 --> O3
    F1 -.-> L1
    F2 -.-> L2
    F3 -.-> L3
```

*Output paths with the default sequence template and a template that puts all frames in one folder.*

Use `-o` (`--output`) to choose a destination. For a single still you can
specify a filename. For multiple inputs or a clip, specify a directory.
The default is the current directory. vkraw treats an existing directory,
a path ending in a separator or a new path without an extension as a directory.

By default, vkraw skips existing files. Use `-O` (`--overwrite`) to replace
them. Before creating folders, vkraw checks whether an output would overwrite
a source or whether two inputs would write to the same file without `-O`.

## Still RAW formats

vkraw uses `rawler` to decode DNG, CR3, CR2, NEF, ARW, RAF (Bayer and
Fujifilm X-Trans), RW2, ORF, PEF, IIQ and other camera formats.
Canon sRAW, Canon mRAW and linear DNG files already contain RGB data,
so vkraw skips demosaicing.

## Cinema RAW clips

A clip contains many frames. When you import one, vkraw reads the headers
and builds the frame index as needed.

### Magic Lantern MLV

vkraw uses `mlvio` to decode uncompressed or losslessly compressed
(LJ92) `.MLV` clips at 10, 12 or 14 bits. For a split recording, open
the `.MLV` file. vkraw finds `.M00`, `.M01` and subsequent parts automatically.
You cannot open those parts individually.

Black and white levels, CFA layout, active area, colour matrix, and as-shot
white balance (`WBAL`) come from the clip headers. vkraw copies camera and lens details,
ISO, shutter speed and recording time into the EXR metadata under `mlv/*`.
If a `DISO` block identifies a Dual ISO recording, vkraw issues a warning
and processes the mosaic without combining the two exposures.

### Apple ProRes RAW

vkraw uses `proresraw_rs` to decode QuickTime video tracks with the codec
identifier `aprn` or `aprh`. It supports bitstream versions 0 and 1, all
Bayer layouts and the linearization curve in the header. During a folder
scan, vkraw skips movies in other formats such as ProRes 422. If you open
one directly, the error message identifies the codec.

ProRes RAW already includes white balance, so the as-shot gains are all 1.
The camera-to-XYZ (D65) matrix in the header supplies the camera profile. The header
gain is recorded as `prores-raw/gain` and `prores-raw/baseline-exposure-ev` and
applied when `--exposure metadata` is active. Track display matrices rotate or
mirror frames automatically unless `--ignore-orientation` is set.

With `--backend auto` or `--backend gpu`, vkraw keeps the full-resolution
mosaic on the GPU for demosaicing when GPU decoding is available.

### Blackmagic RAW

Blackmagic RAW stores luma and colour differences. The `braw_rs` decoder
reconstructs linear camera RGB and applies the crop recorded in the clip.

The decoder includes sensor calibration for Blackmagic cameras and for
supported Canon, Fujifilm, Leica, Nikon, Panasonic, SIGMA and Z CAM cameras
connected to Blackmagic recorders. vkraw uses the calibration data to derive
the DNG colour and forward matrices.

With `bmdwg5`, the camera-to-Blackmagic Wide Gamut matrix matches the one in
DaVinci Resolve. This conversion excludes Resolve's tone curves, 3D LUTs,
highlight recovery and gamut compression. GPU decoding supports both full
and reduced resolutions.

## Decoder downscale levels

ProRes RAW and Blackmagic RAW clips can decode at reduced resolution straight
from the bitstream using `--decoder-downscale 1|2|3` (default `full`), avoiding
the cost of a full decode and demosaic when creating proxies or dailies.

| Clip layout | Level 1 | Level 2 | Level 3 |
| --- | --- | --- | --- |
| ProRes RAW | 1/2 | 1/4 | 1/8 |
| Blackmagic RAW classic (most cameras) | 1/2 | 1/4 | 1/8 |
| Blackmagic RAW banded and four-colour (URSA Mini Pro 12K) | 1/2 | 1/4 | 1/4 |
| Blackmagic RAW large-block (URSA Cine 12K LF, 17K) | 2/3 | 1/3 | 1/6 |

At any downscale level, frames arrive as RGB so hot-pixel repair and the
demosaic algorithm are skipped. Highlight reconstruction (using decoder clip
levels), the lowpass/sharpen post-filter, lateral and axial CA, white balance,
clip exposure, and output gamut still apply. MLV clips, still files, and `--cfa`
exports ignore `--decoder-downscale`.

## Sequence detection and naming

Each clip forms a sequence. To group stills, vkraw looks for files in the
same folder with a common prefix, a frame number at the end of the name
and the same extension. It needs at least two files and at least 80% of the
frames between the first and last numbers. Widely spaced files such as `IMG_0012`, `IMG_0047`, and
`IMG_0103` remain individual stills. Pass `--no-sequences` to disable still
sequence grouping.

Sequence frames follow `--sequence-name` (default `{name}/{name}.%05d`), with
the output format adding `.exr` or `.jpg`.

| Token | Value |
| --- | --- |
| `{name}` | Clip stem, or still sequence prefix without trailing separators |
| `{dir}` | Folder holding the clip or frames |
| `{width}`, `{height}` | Recorded frame dimensions |
| `%05d`, `%d`, `#####` | Frame number with zero padding (`#` per digit) |

`--start-frame N` renumbers each sequence from `N` (default `1001`).
`--start-frame auto` preserves still sequences' original frame numbers and
starts clips at `1001`.

## Pixel aspect ratio, orientation, and timestamps

Pixels are never resampled unless you request resizing or `--square-pixels`
([Crop and resize](../processing/framing.md)). `--pixel-aspect auto` (default)
carries the source's recorded pixel aspect ratio into EXR `pixelAspectRatio`,
ProRes `pasp`, and JPEG JFIF density metadata.

| Source | Recorded pixel aspect ratio |
| --- | --- |
| Blackmagic RAW | Clip `anamorphic` squeeze (`2x` gives `2`, `1.33x` gives `1.33`) |
| DNG | `DefaultScale` tag (50718) horizontal over vertical scale |
| MLV | `RAWC` sensor readout column-to-row ratio (`1/3` for 1x3 modes) |
| ProRes RAW and other RAW | `1` (square) |

Pass `--pixel-aspect RATIO` (`0.1` to `10`, such as `2` or `1.33`) for
anamorphic footage that does not declare its squeeze. Quarter-turn orientations
automatically invert the ratio to match the rotated output.

vkraw rotates or mirrors the image according to its EXIF or QuickTime
orientation before processing it. Use `--ignore-orientation` to keep the
sensor orientation.

Output file modification times default to the source's recorded capture time
(interpreted as local time, or the first frame's capture time for a movie). Pass
`--ignore-capture-time` to keep the write time instead.
