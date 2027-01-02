# Command-line options

When you pass a file or folder to `vkraw`, processing starts immediately. Use `gui` to
inspect them interactively or `recompress` to write DNG files. Run
`vkraw --version` to identify your build and append `--help` to any command
to see which options your build supports.

```sh
vkraw [OPTIONS] [INPUT]...
vkraw gui [OPTIONS] [PATH]...
vkraw recompress [OPTIONS] [INPUT]...
```

## Desktop launch

With a display available, `vkraw` alone opens the [desktop application](../usage/gui.md).
Use `vkraw gui shot.vkraw` to open one project, or pass files and folders
to start a new queue. Neither starts an export.

| Option | Effect |
| --- | --- |
| `--output DIR` | Set the destination folder |
| `--view FILE` | Add a file and open it in the viewer |
| `--no-sequences` | Disable grouping for this launch |
| `--wayland` | Use native Wayland on Linux, which disables file drag and drop |

## Output and naming

These flags control destination paths, overwrite behaviour, sequence templates,
and output framing metadata.

| Option | Default | Effect |
| --- | --- | --- |
| `-o`, `--output <PATH>` | Current directory | Output file path (single input) or directory path |
| `-O`, `--overwrite` | off | Atomically replace existing outputs instead of skipping them |
| `--no-sequences` | off | Treat numbered stills as individual images |
| `--sequence-name <TEMPLATE>` | `{name}/{name}.%05d` | Output path template for sequence frames (`{name}`, `{dir}`, `{width}`, `{height}`, `%05d` or `#####`) |
| `--start-frame <N\|auto>` | `1001` | First frame number for sequences (`auto` keeps still numbers and starts clips at `1001`) |
| `--ignore-capture-time` | off | Use the time the output was written as its modification time |
| `-c`, `--crop <CROP>` | `active` | Area to retain after applying the recorded orientation: `none`, `active`, or `default` |
| `--ignore-orientation` | off | Keep pixels in sensor storage order without rotation or mirroring |
| `--pixel-aspect <auto\|RATIO>` | `auto` | Stored pixel width over height (`0.1` to `10`), written to EXR `pixelAspectRatio`, ProRes `pasp`, and JPEG density |

## Crop and size

Use these options to change the framing or dimensions of EXR, ProRes and
JPEG exports.

| Option | Default | Effect |
| --- | --- | --- |
| `--crop-aspect <RATIO>` | off | Crop around the centre to the specified display aspect ratio (`0.1` to `10`) |
| `--square-pixels` | off | Stretch anamorphic frames to displayed shape and record square pixels |
| `--resize <SCALE\|PIXELS>` | off | Scale factor ($\le 4$) or long edge in pixels ($> 4$) |
| `--resize-filter <FILTER>` | `lanczos2` | Separable resampling kernel: `lanczos2` or `blackman-harris` |

## Demosaic and post-filter

These flags choose the demosaic algorithm, clip downscale level, and post-filter
strength.

| Option | Default | Effect |
| --- | --- | --- |
| `-a`, `--algorithm <SPEC>` | `dmod` | Demosaic method and settings (`NAME:key=value`): `dmod` (`diag=on`), `dwi`, `gdwi`, `mhc`, `ri`, `mlri`, `half`, `halfcd` |
| `--decoder-downscale <LEVEL>` | `full` | Decoding resolution for ProRes RAW and Blackmagic RAW: `full`, `1`, `2`, or `3` |
| `--lowpass <true\|false>` | `true` | Apply the 9-tap Bayer-grid lowpass and sharpen post-filter |
| `--sharpen <K>` | `0.1` | Strength of the sharpening filter (`0` to `1`, GUI slider `0` to `0.5`) |

## Pre-demosaic and optical corrections

All pre-demosaic and chromatic aberration corrections default to off.

| Option | Default | Effect |
| --- | --- | --- |
| `--hot-pixels` | off | Repair isolated hot and cold sensor photosites |
| `--hot-pixel-threshold <VALUE>` | `0.02` | Detection threshold after taking the square root of normalized sensor values |
| `--hot-pixel-color-difference <BOOL>` | `true` | Use green gradients to protect red and blue detail during hot-pixel repair |
| `--lateral-ca [<MODE>]` | `off` | Radial lateral CA correction: `off`, `auto`, `sequence`, or `fixed` (bare `--lateral-ca` selects `auto`) |
| `--lateral-ca-model <MODEL>` | none | Ten correction coefficients (`k0 k1 k2 tx ty` for red then blue) or `@FILE` for `--lateral-ca fixed` |
| `--lateral-ca-solve` | off | Measure lateral CA on each input and print the correction coefficients without writing an image |
| `--axial-ca` | off | Reduce purple and green halos and sharpen edges in the softer channels |
| `--axial-ca-radius <PX>` | `4` | Half-width of the widest axial CA halo to correct (`1` to `16` px) |
| `--axial-ca-mode <MODE>` | `both` | Axial CA passes: `both`, `transfer`, or `spill` |
| `--axial-ca-sharp-gate` | off | Correct red or blue on Bayer images only where that channel is softer than green |

## Highlight reconstruction and colour

These options control highlight reconstruction, white balance, clip exposure, and
scene-linear output gamuts.

| Option | Default | Effect |
| --- | --- | --- |
| `-h`, `--highlight <METHOD>` | `rhi` | Highlight reconstruction method: `rhi`, `gainmatch`, or `off` |
| `--rhi-threshold <FRACTION>` | `0.95` | Threshold for repair as a fraction of each channel’s clipping level (`0.5` to `1.0`) |
| `--rhi-extrapolate <STOPS>` | `0` | Maximum increase in brightness above clipping, in stops, where all channels have saturated (`0` disables) |
| `--rhi-color-spread <STOPS>` | `0.1` | Brightness difference in stops that controls how far colour spreads across edges |
| `--rhi-neutralize <DIST>` | `0` | Reduce colour casts caused by clipping after white balance (`0` disables, `0.5` to `1` typical) |
| `--rhi-prevent-descent <BOOL>` | `false` | Keeps repaired photosites at or above their measured value |
| `--rhi-iterations <N>` | `10` | Maximum multigrid-PCG iterations per colour field |
| `--rhi-tolerance <TOL>` | `0.001` | Stop the RHI solver when the normalized residual falls below this value |
| `-w`, `--white-balance <WB>` | `camera` | `camera`, `none`, gains `'R G B'` / `R,G,B`, or Kelvin `2000` to `50000` (`5600k`) |
| `-t`, `--tint <TINT>` | `0` | Signed CIE 1960 $\Delta uv$ tint for Kelvin white balance (positive is greener) |
| `--exposure <metadata\|off\|STOPS>` | `metadata` | Set exposure in stops (`-6` to `6`), use the recorded value (`metadata`) or leave exposure unchanged (`off`) |
| `-g`, `--gamut <GAMUT>` | `native` | Scene-linear output gamut (`native`, 16 named gamuts, 8 xy chromaticities, or 9 RGB-to-XYZ matrix values) |

## Output format, EXR, ProRes, and JPEG

`--format` selects the output container. EXR options apply to EXR and CFA
exports. Colour space and LUT options apply to ProRes and JPEG exports.

| Option | Default | Effect |
| --- | --- | --- |
| `--format <FORMAT>` | `exr` | Output format: `exr`, `prores`, or `jpeg` |
| `--cfa [<N>]` | off | Save the sensor mosaic in an RGB EXR without demosaicing (`N` from `1` to `4`, default `2`) |
| `--cfa-layout <LAYOUT>` | none | Trim up to 1 photosite per edge to enforce `RGGB`, `GRBG`, `GBRG`, or `BGGR` |
| `--cfa-clip-normalize` | off | Divide levels 2 to 4 CFA exports by the lowest estimated sensor clip level |
| `--compression <CODEC>` | `zips` | EXR codec: `zips`, `zip`, `piz`, `htj2k32`, `htj2k256`, `dwaa`, `dwab`, or `lj2k` |
| `--dwa-level <LEVEL>` | `45` | Compression level for `dwaa` and `dwab` |
| `--lj2k-quality <1-150>` | `110` | Quality level for `lj2k` |
| `--sample-type <TYPE>` | `half` | EXR channel precision: `half` (`fp16`) or `float` (`fp32`) |
| `--colorspace <CS>` | `egamut2-tlog` | Camera log encoding for ProRes and JPEG (19 built-in spaces) |
| `--lut <FILE>` | none | Apply a 3D `.cube` LUT after log encoding |
| `--prores-profile <PROFILE>` | `hq` | ProRes profile: `proxy`, `lt`, `standard`, `hq`, `4444`, or `4444xq` |
| `--fps <RATE>` | `24` | Frame rate for still sequences and clips without a rate (accepts ratios like `24000/1001`) |
| `--ignore-clip-fps` | off | Override recorded clip frame rates with `--fps` |
| `--lut-output <TAG>` | `rec709` | QuickTime colour tags when a LUT is baked: `rec709`, `srgb`, `display-p3`, `rec2100-pq`, `rec2100-hlg`, or `unspecified` |
| `--jpeg-quality <1-100>` | `95` | JPEG quantization quality |
| `--jpeg-subsampling <MODE>` | `444` | JPEG chroma subsampling: `444`, `422`, or `420` |
| `--jpeg-progressive` | off | Write progressive JPEG scans on one thread |
| `--jpeg-optimize-huffman` | off | Fit per-frame Huffman tables on one thread |

## Performance and diagnostics

These options control hardware backends, thread pools, memory caps, and tracing.

| Option | Default | Effect |
| --- | --- | --- |
| `--backend <BACKEND>` | `auto` | Compute backend: `auto`, `gpu`, or `cpu` |
| `-p`, `--parallel <N>` | `4` | Maximum number of frames in progress at once |
| `--threads <N>` | All logical cores | Size of the shared CPU worker pool |
| `--memory-limit <SIZE>` | `auto` | Host memory cap (`auto` or byte size such as `8G`, `4GiB`) |
| `--gpu-memory-limit <SIZE>` | `auto` | GPU buffer and readback cap (`auto` or byte size such as `2G`) |
| `--trace` | off | Print per-frame stage execution backend, wall times, GPU detail, and fallback reasons |

## Recompress subcommand (`vkraw recompress`)

`vkraw recompress` accepts positional RAW files, clips (MLV, ProRes RAW),
directories, and quoted globs.

| Option | Default | Effect |
| --- | --- | --- |
| `-o`, `--output <PATH>` | Current directory | Output DNG file or directory |
| `-O`, `--overwrite` | off | Overwrite existing DNGs and sidecars |
| `--copy-sidecars <BOOL>` | `true` | Copy `.wav`, `.xmp`, `.gcsv`, `.json`, `.pp3`, `.cube`, and `.txt` sidecars |
| `--no-sequences` | off | Disable still image sequence grouping |
| `--sequence-name <TEMPLATE>` | Preserve DNG names | Rename sequence frames using a template |
| `--start-frame <N\|auto>` | `1001` | First output frame number when renaming sequences |
| `--ignore-capture-time` | off | Keep write time instead of source capture time |
| `-c`, `--compression <CODEC>` | `lj92` | DNG codec: `lj92`, `jxl`, or `uncompressed` |
| `-b`, `--bit-depth <BITS>` | `source` | Target bit depth: `source`, `16`, `14`, `12`, or `10` |
| `--linearization <MODE>` | `log` | `log` (`XLog Lin Ext` when reducing depth), `linear`, or `source` |
| `--predictor <1..7>` | `7` | Lossless JPEG-92 predictor |
| `--jxl-distance <DIST>` | `0` | JPEG XL Butteraugli distance (`0` lossless modular, `> 0` lossy 16-bit XYB) |
| `--jxl-effort <1..9>` | `3` | JPEG XL encoder effort |
| `--jxl-decode-speed <1..4>` | `4` | JPEG XL decoding speed tier for lossy output |
| `--baseline-exposure <EV>` | Source tag | Set DNG `BaselineExposure` (tag 50730) to an absolute EV offset |
| `--thumbnail` | off | Write an embedded RGB thumbnail in IFD0 |
| `--preview` | off | Write a JPEG preview SubIFD |
| `-p`, `--parallel <N>` | `4` | Maximum frames in flight |
| `--threads <N>` | All logical cores | Compute thread count |
| `--memory-limit <SIZE>` | `auto` | Host memory cap |
