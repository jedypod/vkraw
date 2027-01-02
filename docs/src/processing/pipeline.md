# Processing pipeline

vkraw develops a sensor mosaic or a decoded RGB image in 32-bit floating
point. Processing preserves negative values and highlight detail above
1.0 so you can adjust exposure and contrast later.

## Pipeline stages

Each frame moves through decode, pre-demosaic sensor cleanup, highlight
reconstruction, demosaicing, linear colour processing, framing, and output
encoding. The `recompress` subcommand and `--cfa` export branch off early
without demosaicing.

```mermaid
flowchart LR
    IN["RAW / MLV / ProRes RAW / BRAW"] --> DEC["Decode, normalize, orient"]
    DEC -- "vkraw recompress" --> DNG["Quantize and write DNG"]
    DEC --> PRE["Hot pixels, lateral CA, axial CA"]
    PRE -- "--cfa" --> CFA["Crop and write CFA EXR"]
    PRE --> HL["Highlight reconstruction (RHI)"]
    HL --> TF["Forward log transfer"]
    TF --> DM["Demosaic (DMOD) + post-filter"]
    DM --> ITF["Inverse log transfer"]
    ITF --> COL["White balance, clip exposure, gamut"]
    COL --> EXR["Crop, resize, write EXR"]
    COL --> LOG["Camera log curve (+ optional 3D LUT)"]
    LOG --> MOV["Encode ProRes or JPEG"]

    classDef cpu fill:#303030,stroke:#76b8ff,color:#eeeeee
    classDef either fill:#303030,stroke:#62dfaa,color:#eeeeee
    classDef branch fill:#303030,stroke:#f8c664,color:#eeeeee
    class IN,DEC,EXR,CFA,DNG cpu
    class PRE,HL,TF,DM,ITF,COL,LOG,MOV either
```

*End-to-end processing paths in `vkraw`. Stages outlined in blue run on the CPU. Stages outlined in green run on the GPU when available or fall back to the CPU.*

| # | Stage | Operation | Backend |
| --- | --- | --- | --- |
| 1 | Decode | Unpacks sensor samples from still RAW (`rawler`), `.MLV` (`mlvio`), ProRes RAW (`proresraw_rs`), or Blackmagic RAW (`braw_rs`) | CPU (GPU for full-size ProRes RAW mosaic and Blackmagic RAW) |
| 2 | Normalize and orient | Subtracts optical black, scales white to `1.0`, and rotates or mirrors into recorded EXIF or QuickTime orientation | CPU |
| 3 | Hot-pixel repair | Replaces isolated stuck-bright or stuck-dark photosites when `--hot-pixels` is set | CPU |
| 4 | Lateral CA and clipping | Measures radial red/blue shift (`--lateral-ca`), estimates actual per-channel clip plateaus, and warps the Bayer mosaic | CPU (warp fuses into GPU demosaic when highlights and axial CA are off) |
| 5 | Axial CA | Removes longitudinal purple and green edge halos on the Bayer mosaic when `--axial-ca` is set | GPU or CPU |
| 6 | Highlight reconstruction | Repairs clipped photosites on linear sensor data using `rhi` (default) or `gainmatch` | CPU builds graph, GPU or CPU solves |
| 7 | Forward transfer | Maps normalized linear values onto the signed log curve (`s = 0.004`) | GPU or CPU |
| 8 | Demosaic and post-filter | Reconstructs missing colour channels (`dmod` default) and applies the 9-tap lowpass/sharpen post-filter | GPU or CPU |
| 9 | Inverse transfer | Inverts stage 7 back to scene-linear camera RGB | GPU or CPU |
| 10 | Colour and exposure | Applies white balance, clip exposure gain (`2^EV`), and the `camera-to-output` matrix | CPU or GPU, before copying the result to system memory |
| 11 | Crop, resize, encode | Applies sensor crop, `--crop-aspect`, `--square-pixels`, `--resize`, optional log curve and 3D LUT, and atomic file output | CPU (the GPU can convert to Y′CbCr for ProRes when resizing is off) |

## Sensor mosaics and crop order

A Bayer sensor arranges red, green, and blue filters in a repeating 2×2 tile. A
Fujifilm X-Trans sensor repeats a 6×6 tile. Because normalization applies the
recorded orientation at stage 2, every later stage works in output orientation.

<figure>
  <img src="../assets/sensor-crop-layout.svg" alt="Bayer and X-Trans sensor mosaics and nested crop regions">
  <figcaption>The 2×2 Bayer mosaic, 6×6 X-Trans mosaic, and nested crop rectangles applied after demosaicing.</figcaption>
</figure>

vkraw uses samples beyond the crop boundary to interpolate pixels along
the edge of the image. It applies the crop after colour processing.

## Sources decoded as RGB

Blackmagic RAW, Canon sRAW and mRAW, linear DNG and ProRes RAW decoded at
reduced resolution (`--decoder-downscale`) already contain RGB values when they reach the processing
pipeline. vkraw skips hot-pixel repair and demosaicing for these sources.

Highlight reconstruction works directly on the RGB pixels. You can still
apply the post-filter, correct chromatic aberration, adjust white balance
and exposure, and convert to the output gamut.

## Processing precision

Both backends use 32-bit floating point for pixel processing. The CPU uses
64-bit precision to prepare colour matrices and for calculations that
accumulate rounding errors across many samples.

For mosaics, vkraw reconstructs highlights in linear light before
demosaicing. It applies the selected transfer curve for interpolation
and filtering, then converts the result back to linear light for colour
processing.

When writing a half-precision EXR, vkraw reports an error if a value is
nonfinite or exceeds the range of `fp16`. See [EXR sample precision](../usage/exr.md#sample-precision).
