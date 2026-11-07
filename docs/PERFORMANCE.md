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

## Encoder lanes (2026-10-26)

A batch now runs one EXR encoder per frame in flight (`--parallel`), all on
the shared pool ([ARCHITECTURE.md](ARCHITECTURE.md#processing-many-frames-at-once)).
Same machine, DNG and lock file as above; the machine was shared (load
average 12-22), so single runs vary by roughly ±15%.

Where one half-float ZIPS frame's encode went (8-frame `dwi` batch, local
timestamps around each phase, not committed): building the cropped output
image under 1 ms (pixels are read in place, not copied); the finite/range
scan 8-13 ms; temporary file and header under 1 ms; compression about 60 ms
in four batches of 1024 one-line blocks, with every write hidden behind
the next batch; final flush under 1 ms. That is about 75 ms when the pool is
free. In a batch the same encode took 70-450 ms on the GPU path and up to
1.9 s on the CPU path, almost all of it the scan and compression waiting for
workers busy with decode and develop work, even though the pool averaged
about 7 of 32 cores busy on the GPU path. Nothing serial inside one frame's
encode was worth changing.

Whole batches (`vkraw <8 copies> -o <dir> --backend <b> -a <alg>
--sample-type half -O`, wall time from the summary; before and after runs
interleaved, five each):

| Algorithm | Backend | Before best / median | After best / median | Median change |
|---|---|---:|---:|---:|
| `dwi` | gpu | 1212 / 1293 ms | 1059 / 1192 ms | -7.8% |
| `gdwi` | gpu | 1152 / 1274 ms | 1137 / 1199 ms | -5.9% |
| `dmod` | gpu | 1412 / 1511 ms | 1153 / 1284 ms | -15.0% |
| `mlri` | gpu | 2717 / 2732 ms | 2106 / 2194 ms | -19.7% |
| `dwi` | cpu | 2307 / 3110 ms | 2315 / 2630 ms | -15% (best unchanged) |

`--parallel` sweep, `dwi` on the GPU (lanes follow it; peak reservation from
the batch summary is identical before and after at each setting):

| `--parallel` | Before best | After best / median | Peak reserved |
|---:|---:|---:|---:|
| 1 | 1525 ms | 1515 / 1538 ms | 1.03 GiB |
| 2 | 1307 ms | 1133 / 1224 ms | 2.06 GiB |
| 3 | | 1091 / 1155 ms | 2.79 GiB |
| 4 | 1212 ms | 1059 / 1192 ms | 3.53 GiB |
| 8 | 1187 ms | 1026 / 1109 ms | 6.46 GiB |

Most of the gain comes from the second lane; three or more lanes help a
little more, within run-to-run noise. Lanes are not capped below
`--parallel`: memory is already bounded by it, and extra lanes cost only
an idle thread. The CPU path keeps the pool busy with demosaic work, so a
second encode there mostly competes for the same workers and the best run
did not change. `mlri` gained most here, probably because its frames spend longest
developing, so its encodes meet the most pool contention; they no longer queue behind one another.

## ProRes RAW frames developed whole on the GPU (2026-11-05)

*Removed 2026-11-06 with ProRes RAW's decoder demosaic (decoder downscale plan
v2); kept as the record, and the reference, f97f702, for the decoder-agnostic
GPU-resident route planned to replace it.*

With `--decoder-demosaic full --highlight off` on a GPU backend, a ProRes RAW
frame is decoded, converted, coloured, oriented and rounded to half floats in
one GPU submission, and only the output (6 bytes per pixel) is read back
([ARCHITECTURE.md](ARCHITECTURE.md)); before, the three f32 planes (12 bytes
per pixel) came back and the colour step ran on the CPU. Measured on 48-frame
excerpts (`--compression piz --parallel 3 --backend gpu --trace -O`), RTX
3060, 32 threads, on a machine heavily loaded by other work (load average
14-47), two interleaved runs each (ranges are over the runs):

| Clip | Decode + develop, before | After | CPU per frame, before | After | Wall per frame, before | After | Peak RSS, before | After |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FX6 3872x2192 | 177-308 ms | 73-112 ms | 1552-2212 ms | 1041-1154 ms | 151-231 ms | 114-173 ms | 1.5 GiB | 1.0 GiB |
| a7S III 4264x2408 | 246-358 ms | 97-119 ms | 2426-3580 ms | 1610-1746 ms | 200-286 ms | 145-174 ms | 1.8 GiB | 1.2 GiB |
| iPhone 17 4224x3024 (turned) | 199-218 ms | 81-83 ms | 1910-1960 ms | 1236-1264 ms | 170-178 ms | 129-131 ms | 1.6 GiB | 1.0 GiB |
| S5 5888x3312 | 400-463 ms | 166-173 ms | 3762-3835 ms | 2301-2464 ms | 307-358 ms | 235-245 ms | 2.4-2.7 GiB | 1.3 GiB |

One FX6 run with the new route was an outlier (wall 284 ms, CPU 2606 ms per
frame, its half copy delayed by encoders saturating the CPU); the table
leaves it out. With RHI on (the default) the planes come back for it as
before, and the same exports ran within the noise of the old build.

**Two develop lanes.** Packets then took two develop lanes when two
resident develops fit the GPU memory limit, so one frame computes while
another copies its output. Same exports with `--highlight off
--decoder-demosaic full`, one lane (280f130) against two (5487e12), three
interleaved runs each, load average 14-44:

| Clip | Wall per frame, one lane | Two lanes | CPU per frame, one lane | Two lanes | Peak RSS, one lane | Two lanes |
|---|---:|---:|---:|---:|---:|---:|
| FX6 3872x2192 | 107-117 ms | 93 ms | 932-1043 ms | 950-967 ms | 1.0 GiB | 1.1 GiB |
| S5 5888x3312 | 215-250 ms | 206-212 ms | 1991-2246 ms | 2040-2248 ms | 1.3 GiB | 1.5-1.6 GiB |

Every pair was faster with two lanes: FX6 by 13-20 %, S5 by 4-15 %. CPU per
frame is unchanged. Each frame's own develop step takes longer (FX6 66-71 ->
86-93 ms, S5 141-167 -> 193-210 ms) because it shares the GPU and the copy
bandwidth with the other lane, but two run at once. A first round at load
13-69, with output copies slowed from about 30 ms to 100-200 ms by a
saturated CPU, was inconclusive and is left out.

## Blackmagic RAW decodes on the CPU (2026-11-06)

A Blackmagic RAW frame is decoded by braw_rs (entropy decode and inverse
transform), interpolated to three f32 planes of the coded picture,
converted into three planes of the clip's crop, and normalized by vkraw's
RGB seam; all of it runs on the CPU, braw_rs's tiles and rows on the shared
pool. Single-frame decodes through `source::decode`, medians of 12 frames
(frames 1 to 12, each decoded alone), release build, 32 threads, load
average 11-16; full decodes over two runs (ranges are over the runs), reduced
ones from the second:

| Clip (codec layout) | Full | Half | Quarter |
|---|---:|---:|---:|
| Pocket Cinema Camera 4K 4096x2160 (classic) | 96-105 ms | 33 ms | 19 ms |
| Cinema Camera 6K 6048x4032 (banded) | 292-312 ms | 134 ms | 30 ms |
| URSA Mini Pro 12K 7680x4320 (four-colour) | 441-448 ms | 126 ms | 40 ms |
| URSA Cine 17K 65 11680x5360 (four-colour) | 776-791 ms | 194 ms | 55 ms |
| URSA Cine 12K LF 12288x8040 (large-block) | 1209-1246 ms | (none) | (none) |

The large-block layout's reduced decodes are 2/3, 1/3 and 1/6 of the size.
When this was measured vkraw could not name them, so its frames always decoded
in full; since 2026-11-06 they are decoder downscale levels 1 to 3 (not
measured here). Of a
full decode, braw_rs's own stages take (medians of 8): Pocket 4K 20 ms decode,
32 ms interpolation, 13 ms conversion; URSA Mini Pro 12K 67-76, 176-177 and
51-52 ms; URSA Cine 12K LF 284-285, 421-447 and 144-160 ms. The rest is
reading the sample, allocating the output planes, freeing braw_rs's
interpolated planes (about 210 ms for the 12K LF's 1.2 GB) and the seam's
in-place normalization and finite check.

Before two seam changes (normalizing unturned planes in place instead of
copying them, and checking for non-finite samples in parallel), the same
full decodes took 136-142, 415, 606-610, 1103-1108 and 1628-1674 ms; ProRes
RAW's decoder RGB shares the finite check.

### On the GPU

With `--backend auto` or `gpu`, a full-size frame's coefficients are
entropy-decoded on the CPU and the rest (inverse transforms, deblocking,
reconstruction of the crop) runs on the GPU, the planes read back
(`crates/vulkan/src/braw.rs`). Single-frame decodes through `source::decode_on`
on the RTX 3060, medians of frames 1 to 6 after one warm-up frame, release
build, load average 18-26; CPU is the process's user and system time during
the decode:

| Clip (codec layout) | CPU backend wall / CPU | GPU route wall / CPU |
|---|---:|---:|
| Pocket Cinema Camera 4K 4096x2160 (classic) | 102 / 1310 ms | 86 / 730 ms |
| Cinema Camera 6K 6048x4032 (banded) | 258 / 4030 ms | 251 / 2160 ms |
| URSA Mini Pro 12K 7680x4320 (four-colour) | 451 / 5270 ms | 346 / 2980 ms |
| URSA Cine 17K 65 11680x5360 (four-colour) | 753 / 9390 ms | 630 / 5580 ms |
| URSA Cine 12K LF 12288x8040 (large-block) | 1162 / 15510 ms | 1030 / 8320 ms |
| URSA Cine 17K 65 17520x8040 (large-block) | 1833 / 23570 ms | 1376 / 10880 ms |

The GPU route takes about half the CPU time on every layout and 3-25 % less
wall time per frame decoded alone; an export decoding several frames at once
gains from the freed threads. Per GPU frame (12K LF / 17K large-block): the
entropy decode alone 87 / 114 ms, the upload step 226 / 304 ms for 299 / 426 MB
of coefficients, GPU execution 389 / 504 ms, waiting for it 483 / 622 ms and
copying the planes out 120 / 174 ms; no GPU lock waits. The upload is the
largest host cost left: braw_rs's `record_decode` stages the coefficients in a
new buffer mapped at creation for every frame, so the host zero-fills a few
hundred megabytes before its parallel copy. A staging buffer the caller keeps
(a braw_rs API change) would remove most of it. GPU execution here is above
braw_rs's own figures (140 + 114 ms for a 12K large-block frame), the GPU being
shared with other work during the run.

### Decoded and developed on the GPU in one go (2026-11-06)

With `--highlight off` a full-size Blackmagic RAW frame is decoded,
normalized, coloured and rounded to half floats in one GPU submission, and
only the output comes back ([ARCHITECTURE.md](ARCHITECTURE.md)); before, the
three f32 planes came back and the colour step ran on the CPU. Decode and
develop (no encode) of the first 12 frames of the URSA Cine 17K 65 clip
`A001_02161654_C155.braw` (17520x8040, large-block), one frame at a time, auto
backend, RTX 3060, release build, two rounds on a machine at load average
11-17:

| Route | Per frame |
|---|---:|
| GPU decode, planes read back, CPU develop | 1769-2013 ms |
| Deferred: decode and develop on the GPU | 1200-1212 ms |

RHI (the default) still needs the planes on the CPU, so such exports keep
the readback route until RHI runs on the GPU.

## ProRes RAW mosaics decoded on the GPU (2026-11-06)

A full-size ProRes RAW frame is decoded on the GPU, read back once for the
host stages and parked, and its demosaic claims the parked mosaic instead of
uploading it ([ARCHITECTURE.md](ARCHITECTURE.md)); before, the CPU decoded,
linearized and normalized it and the demosaic uploaded it. Decode and develop
(no encode) of the first 12 frames at the default settings (RHI on, half
output), one frame at a time, auto backend, RTX 3060, release build, two
rounds on a machine at load average 12-17:

| Clip | Wall per frame, CPU decode | GPU decode | CPU per frame, CPU decode | GPU decode |
|---|---:|---:|---:|---:|
| a7S III 4264x2408 | 153-216 ms | 143-167 ms | 988-1047 ms | 477-486 ms |
| Lumix S5 5888x3312 | 272-298 ms | 257-258 ms | 1601-1665 ms | 828-892 ms |
| iPhone 17 4224x3024 (turned) | 192-210 ms | 177-185 ms | 1143-1165 ms | 567-618 ms |

CPU time per frame halves; wall time drops 5-25 % for a frame decoded alone,
and an export decoding several frames at once gains from the freed threads.
Every frame's demosaic claimed its parked mosaic.

