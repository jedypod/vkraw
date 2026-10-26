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
