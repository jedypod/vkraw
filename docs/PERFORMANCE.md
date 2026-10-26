# Performance records

Processing uses float32 image buffers and fixed float32 GPU pipelines. Wider
CPU guided-filter statistics and colour-matrix preparation remain where required.
EXR sample type is independently selectable and defaults to half-float.

These existing measurements describe particular machines and datasets; they are
not new measurements of this simplification revision:

- [Colour processing](COLOR_PERFORMANCE.md): fused CPU white balance, highlights,
  gamut conversion and finite checks, with preserved image results.
- [Pipeline overlap](PIPELINE_PERFORMANCE.md): bounded RAW decode/process/encode
  overlap with shared workspace accounting and mixed camera formats.

Earlier experimental algorithm/precision comparisons are retained in the local
supporting archive `ai/review/production-simplifications/prior-docs/`. They are
excluded from current usage documentation because their selectable modes and
algorithm names no longer describe this CLI. Validate current throughput on the
intended camera frames and device.

## Workgroup-tiled stencils (2026-10-26)

GDWI, DWI and the MLRI separable passes read their stencils from workgroup
memory. Each 16x16 workgroup loads its tile plus the reflected halo once,
through the same `index()` the untiled shaders used per tap, so output is
bit-identical: every byte of DWI, GDWI, MLRI and RI output matched the untiled
shaders for all four Bayer phases on all 36 frame sizes with sides 2, 3, 5,
17, 33 and 1023, and on the full Sigma fp frame below. GDWI's chroma
accumulation is written as an explicit `fma`: the driver had contracted it in
the untiled shader but not after tiling, which changed up to 3 ULPs.

| Pass | Cache | Workgroup memory |
|---|---|---|
| GDWI `green_pass`, DWI `dwi_green_pass` | 24x24 mosaic tile (halo 4) | 2.25 KiB |
| GDWI/DWI `diagonal_pass` | mosaic and green tiles | 4.5 KiB |
| GDWI/DWI `axial_pass` | green and both diagonal-chroma tiles | 6.75 KiB |
| MLRI `moments_horizontal` | guide/sample and energy rows, (16+2r)x16 vec4 | 13 KiB at r=5 |
| MLRI `models_horizontal` | model rows | 6.5 KiB |
| MLRI `evaluate` | model columns, 16x(16+2r) vec4 | 6.5 KiB |

All stay inside the 16 KiB portable `max_compute_workgroup_storage_size`.

Measured on an NVIDIA GeForce RTX 3060 with the 7 981 056-pixel Sigma fp DNG
`A002_947_20261003_000216.DNG`, best of three interleaved runs of each build.
Pass times are GPU timestamps around each dispatch (warm, five repetitions per
run; the per-dispatch stage markers were a local measurement patch, since these
dispatches are not profiled stages); MLRI pass times are summed over its ten guided filters. "Example" is the
benchmark example's warm frame (`--gpu-only --profile`); "CLI" is the
`demosaic` stage reported by `vkraw --backend gpu -O`.

| Algorithm | Pass | Before ms | After ms |
|---|---|---:|---:|
| GDWI | `green_pass` | 12.24 | 2.07 |
| DWI | `dwi_green_pass` | 4.78 | 0.97 |
| GDWI/DWI | `diagonal_pass` | 7.62 | 0.91 |
| GDWI/DWI | `axial_pass` | 10.60 | 1.54 |
| MLRI | `moments_horizontal` | 20.48 | 16.30 |
| MLRI | `models_horizontal` | 10.19 | 9.30 |
| MLRI | `evaluate` | 15.17 | 12.25 |

| Algorithm | GPU execution ms | Example frame ms | CLI demosaic ms |
|---|---|---|---|
| DWI | 23.0 → 3.4 | 97 → 79 | 131 → 107 |
| GDWI | 30.5 → 4.5 | 103 → 77 | 133 → 108 |
| MLRI | 182.3 → 173.9 | 263 → 261 | 328 → 334 (noise) |

Most of the untiled GDWI and DWI time went to per-tap border reflection (two
integer remainders per read) and repeated loads rather than DRAM traffic; their
remaining frame time is upload and readback. MLRI's tiled passes move 32 bytes
per pixel in and out, so they gain less; `fit_models` (88 ms, which already
caches its residual window) dominates MLRI, and the whole-frame MLRI change is
within run-to-run noise. RI's separable passes already used workgroup caches.
