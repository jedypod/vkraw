# Scene-linear EXR output

OpenEXR (`--format exr`, the default) writes one scene-linear image file per
developed frame. Negative noise values and highlight headroom pass through
unchanged without tone curves or clamping.

## Sample precision

vkraw processes RGB values in 32-bit floating point. `--sample-type`
controls the precision of the values stored in the EXR.

Use `--sample-type half` (the default) for smaller files. Half precision
(`fp16`) stores values up to `65504`. The encoder rounds to the nearest
representable value, choosing the even value on a tie. It reports an error
for overflow or nonfinite values.

Use `--sample-type float` (`fp32`) to compare algorithms, keep a reference
image or store values above `65504`.

```sh
vkraw frame.DNG -o frame_half.exr --sample-type half
vkraw frame.DNG -o frame_float.exr --sample-type float --compression piz
```

## Compression codecs

Use `--compression` to choose how vkraw compresses EXR scanlines. Worker
threads encode groups of 32 scanlines in parallel. vkraw writes a temporary
file and renames it once encoding succeeds.

| `--compression` | Type | Properties |
| --- | --- | --- |
| `zips` (default) | Lossless | Single-scanline deflate, fast random scanline reads in compositors |
| `zip` | Lossless | 16-scanline deflate, slightly smaller than `zips` |
| `piz` | Lossless | Lossless wavelet compression, often effective on noisy images |
| `htj2k32` | Lossless | High-Throughput JPEG 2000 in 32-scanline blocks |
| `htj2k256` | Lossless | High-Throughput JPEG 2000 in 256-scanline blocks |
| `dwaa` | Lossy | DCT lossy compression in 32-scanline blocks, controlled by `--dwa-level` (default `45`) |
| `dwab` | Lossy | DCT lossy compression in 256-scanline blocks, controlled by `--dwa-level` (default `45`) |
| `lj2k` | Lossy | Lossy JPEG 2000 compression, controlled by `--lj2k-quality` (`1` to `150`, default `110`) |

Lossy codecs (`dwaa`, `dwab`, `lj2k`) can alter sensor grain and fine high-contrast
detail. Use `zips`, `piz`, `zip`, or `htj2k32`/`htj2k256` when exact pixel
reproducibility is required.

## Raw CFA export

Use `--cfa [N]` to export the colour filter array (CFA) as a three-channel
EXR without demosaicing. At levels 1 to 3, each photosite contributes to
its own colour channel only. For example, a red photosite has zero green
and blue values. Level 4 converts the sample to the output gamut, so it
can contribute to all three channels.

Crop and orientation apply as for developed output, and `vkraw/cfa-pattern`
records the resulting CFA phase. Highlight reconstruction, demosaic algorithm,
interpolation transfer, and clip exposure conflict with `--cfa`, and no GPU
device is initialized.

| Level `N` | Pipeline stages applied |
| --- | --- |
| `1` | Decoded sensor samples divided by the largest white level (black level kept, divisor recorded in `vkraw/raw-linearization`) |
| `2` (default) | Black-subtracted and normalized so sensor white equals `1.0` |
| `3` | Level 2 plus white balance (`-w`, default `camera`, with `--tint` for Kelvin) |
| `4` | Level 3 plus output gamut conversion (`-g`), writing each site as its channel column of the `camera-to-output` matrix |

When placing `--cfa` before input paths on the command line, write `--cfa=2` so
the following path is not parsed as `N`.

```sh
vkraw frame.DNG --cfa 2 -o cfa_norm.exr
vkraw frame.DNG --cfa 3 -w 5600k --cfa-layout RGGB -o cfa_rggb.exr
vkraw frame.DNG --cfa 2 --cfa-clip-normalize -o cfa_clipnorm.exr
```

`--cfa-layout RGGB|GRBG|GBRG|BGGR` trims at most one photosite from each edge
after orientation and crop so every exported mosaic begins on the requested
Bayer phase without resampling or shifting samples.

`--cfa-clip-normalize` (levels 2 to 4) divides the mosaic by the lowest colour
clip level estimated by the spatial plateau detector so the first channel to
clip reaches `1.0` while preserving colour ratios.

Sources that already contain RGB data (such as Blackmagic RAW, Canon sRAW, or linear
DNG) have no mosaic and export their RGB channels with a warning.
