# ProRes movies and JPEG files

ProRes and JPEG exports use the gamut and log curve you select with
`--colorspace`. Without a LUT, the output retains the camera log encoding.
For a display-ready image, supply a 3D lookup table (LUT) that converts the selected log colour space to
the target display.

## Camera log colour spaces

`--colorspace` selects both the working gamut (replacing `-g` / `--gamut`) and
the log transfer curve that encodes scene-linear values before optional LUT
evaluation. Primaries and curves follow `mucolor` and the vendor specifications
it cites.

| `--colorspace` | Gamut and log transfer |
| --- | --- |
| `egamut2-tlog` (default) | FilmLight E-Gamut 2 / T-Log |
| `egamut2-tloge` | FilmLight E-Gamut 2 / T-LogE |
| `egamut-tlog` | FilmLight E-Gamut / T-Log |
| `acescct` | ACEScct (AP1) |
| `acescc` | ACEScc (AP1) |
| `dwg-di` | DaVinci Wide Gamut / DaVinci Intermediate |
| `awg3-logc3` | ARRI Wide Gamut 3 / LogC3 (EI 800) |
| `awg4-logc4` | ARRI Wide Gamut 4 / LogC4 |
| `sgamut3-slog3` | Sony S-Gamut3 / S-Log3 |
| `sgamut3cine-slog3` | Sony S-Gamut3.Cine / S-Log3 |
| `rwg-log3g10` | REDWideGamutRGB / Log3G10 |
| `cgamut-clog2` | Canon Cinema Gamut / C-Log2 |
| `cgamut-clog3` | Canon Cinema Gamut / C-Log3 |
| `vgamut-vlog` | Panasonic V-Gamut / V-Log |
| `fgamut-flog` | Fujifilm F-Gamut / F-Log |
| `fgamut-flog2` | Fujifilm F-Gamut / F-Log2 |
| `rec2020-nlog` | Nikon Rec.2020 / N-Log |
| `dgamut-dlog` | DJI D-Gamut / D-Log |
| `bmdwg5-film5` | Blackmagic Wide Gamut / Film Gen 5 |

## Optional 3D LUT

Use `--lut FILE` to apply a 3D `.cube` LUT to the log-encoded image.
vkraw uses tetrahedral interpolation and honours `DOMAIN_MIN` and
`DOMAIN_MAX`. It rejects one-dimensional LUTs.

For grading, omit `--lut` to keep the log encoding. For dailies or JPEG
previews, use a LUT designed for the selected input gamut and log curve.

In the desktop application, drop a `.cube` file onto the window to preview
it in the viewer. Enable **Apply LUT** to include the transform in ProRes
or JPEG exports.

## ProRes QuickTime movies

Use `--format prores` to write one QuickTime movie per clip or image
sequence. vkraw skips individual stills and reports which ones it skipped.
The movie takes its name from the clip or sequence prefix. For example,
a sequence starting with `A002_998_000001.dng` produces `A002_998.mov`
in place of the sequence folder.

If the destination would overwrite a source movie, vkraw refuses to write
the file. Use a separate output directory when converting ProRes RAW clips.

```sh
# Scene-referred camera log ProRes 4444
vkraw A001.braw -o log_masters --format prores --colorspace bmdwg5-film5 --prores-profile 4444

# Display-referred review ProRes 422 HQ with a baked Rec.709 LUT
vkraw A001.MLV -o dailies --format prores --colorspace egamut2-tlog --lut show_709.cube --lut-output rec709
```

| Option | Values and behaviour |
| --- | --- |
| `--prores-profile` | `proxy`, `lt`, `standard`, `hq` (default, 10-bit 4:2:2 YCbCr), or `4444`, `4444xq` (12-bit 4:4:4) |
| `--fps` | Frame rate for still sequences and clips without a recorded rate (default `24`, accepts `23.976`, `29.97`, or exact ratios like `24000/1001`) |
| `--ignore-clip-fps` | Force every movie to use `--fps` instead of the clip's recorded frame rate |
| `--lut-output` | QuickTime colour tags when a LUT is baked: `rec709` (default), `srgb`, `display-p3`, `rec2100-pq`, `rec2100-hlg` (BT.2020 matrix), or `unspecified` |

Without a baked LUT, ProRes movies are tagged with unspecified primaries and
transfer because they contain scene-referred camera log codes. Pixel aspect ratio
is written to the QuickTime `pasp` atom.

vkraw processes frames in parallel and writes each one to the QuickTime
`mdat` section as it finishes. Only the sample table needs to stay in
memory. To preserve timing, vkraw inserts black frames for gaps or failed
frames and reports any failures.

If you use the GPU without resizing, vkraw converts RGB to Y′CbCr on the GPU.
Only the resulting video planes need to return to system memory.

## JPEG stills

`--format jpeg` writes one 8-bit `.jpg` per frame using the same naming rules as
EXR output. The encoder limits values to `0..1` and rounds them to 8 bits. JPEG
files carry no embedded ICC profile, so many viewers assume sRGB. Supply a
LUT targeting sRGB when exporting display-referred JPEGs.

```sh
vkraw frame.DNG -o review --format jpeg --colorspace acescct --lut show_srgb.cube --jpeg-quality 92
```

| Option | Values and behaviour |
| --- | --- |
| `--jpeg-quality` | Quantization quality from `1` to `100` (default `95`) |
| `--jpeg-subsampling` | `444` (default, full chroma), `422`, or `420` |
| `--jpeg-progressive` | Encode progressive scans instead of a single baseline scan (runs on one thread) |
| `--jpeg-optimize-huffman` | Fit per-frame Huffman tables for smaller files on one thread (off by default because `zune-jpeg 0.5` misreads some optimized baseline files) |

Baseline JPEGs without optimized Huffman tables encode across parallel
horizontal strips joined with standard restart markers (`DRI`/`RSTn`), producing
output readable by every standard JPEG decoder.
