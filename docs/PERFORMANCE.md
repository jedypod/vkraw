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

## Overlapped GPU develop (2026-10-26)

One frame's download is copied out of GPU memory while the next frame
uploads, records and computes in a second workspace
([ARCHITECTURE.md](ARCHITECTURE.md#the-gpu-path)). Measured on the Sigma fp
DNG `A002_947_20261003_000216.DNG` (3464x2304, 8 MP), RTX 3060, 32 threads,
on a machine shared with other work (load average 10-20), so single runs
vary by roughly ±15%. Every GPU command ran under one lock file so runs did
not share the device.

Where a warm `dwi` frame's time went before the change (`benchmark dwi
<DNG> 5 --profile --gpu-only`, float readback): upload about 25 ms, GPU
compute 23 ms, device copies 27 ms, waiting for the mapping about 67 ms in
all, host copy 20-50 ms; about 115-150 ms per frame, all under the device
lock.

Develop stage alone (`benchmark <algorithms> <DNG> 16 --lanes 2`: 16 half
develops with the colour epilogue from one thread, then from two; median of
three rounds). Before, two threads only queue on the device lock:

| Algorithm | One thread | Two threads, before | Two threads, after | Throughput |
|---|---:|---:|---:|---:|
| `dwi` | 2268 ms | 2335 ms | 1334 ms | 1.70x |
| `gdwi` | 2479 ms | 2541 ms | 1434 ms | 1.73x |
| `dmod` | 2261 ms | 2366 ms | 1283 ms | 1.76x |
| `mlri` | 5193 ms | 5131 ms | 3834 ms | 1.35x |

Whole batches (`vkraw <8 copies> -o <dir> --backend gpu -a <alg>
--sample-type half -O`, wall time from the summary, best of three; two
interleaved rounds):

| Algorithm | Before | After | Change | Second round: before, after, change |
|---|---:|---:|---:|---|
| `dwi` | 2579 ms | 2399 ms | -7.0% | 2450, 2207, -9.9% |
| `gdwi` | 2781 ms | 2394 ms | -13.9% | 2607, 2340, -10.2% |
| `dmod` | 2718 ms | 2437 ms | -10.3% | 2531, 2414, -4.6% |
| `mlri` | 4068 ms | 3136 ms | -22.9% | 3998, 3411, -14.7% |

The batch gains much less than the develop stage because the fast
algorithms are then limited by EXR encoding: one encoder thread compresses
each half-float ZIPS frame in about 270 ms here, about as long as a frame
spent developing before. The summed per-frame encode time (which also
counts the final sync) is close to the batch wall time, and with overlap
the later frames enter development one encode apart. `mlri` develops longer than it encodes, so
it gains most. Per-frame `demosaic` times rise slightly in overlapped
batches, because each frame's timer also covers the other frame's GPU
work; they measure latency, not throughput.

No regression without overlap. One frame (`dwi`, best of six):
before 769 ms, after 718 ms; `gdwi` 675 ms, 660 ms. Previews through the
scheduler's preview path (`benchmark <algorithms> <DNG> 5 --preview`,
decode and develop, median of five, three rounds): `dwi` 179-193 ms before,
178-183 ms after; `mlri` 350-367 ms before, 353-372 ms after.
