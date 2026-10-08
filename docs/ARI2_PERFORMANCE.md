# ARI2 performance and precision

The historical reduced-precision measurements below predate the 2026-10-08
[float32 compensation correction](ARI2_AUDIT.md). That audit records the corrected
quality gates and matched timing cost; use it for the current FP32 behavior.

The FP32 GPU default reduces warm 24.5 MP ARI2 processing from about 37 seconds
to 8.6 seconds on the tested RTX 3060. Optimized FP64 takes about 21.5 seconds.
Selective half is available for every algorithm, but adds little ARI2 speed on
this device. The below-five-second objective was not achieved. Further FP64
tuning was stopped at the user's requested limit; reduced precision is an
explicit quality/performance tradeoff.

## Matched camera measurements, 2026-10-07

AMD EPYC 7302P, 32 workers, NVIDIA GeForce RTX 3060 12 GiB, driver 595.104.02.
The user stopped the dataset conversion and dedicated GPU compute to this work;
the desktop still consumes VRAM. Release builds use the pinned Cargo lockfile.
Each table entry contains two matched rounds, each with five warm repetitions.
No other GPU tests or conversions ran during these measurements.

| Input | Original FP64 | Optimized FP64 | FP32 default | Selective half |
|---|---:|---:|---:|---:|
| 3464×2304, 8.0 MP | 11.988 / 12.066 s | 6.925 / 7.031 s | 2.809 / 2.833 s | 2.772 / 2.796 s |
| 6064×4042, 24.5 MP | 36.782 / 37.222 s | 21.321 / 21.630 s | 8.523 / 8.719 s | 8.509 / 8.620 s |
| 7128×4732, 33.7 MP | 50.777 / 51.291 s | 29.620 / 29.659 s | 11.789 / 11.982 s | 11.765 / 11.890 s |

Inputs are `A002_947_20261003_000216.DNG`, `alley-east-van.dng` and
`a-hummingbird.cr3`. The timed interpolation includes upload, GPU execution,
readback and host RGB materialization. Decode, transfer encode/decode, colour
development and EXR encoding are excluded. CLI demosaic times include transfers.
GPU-only repeat errors check determinism, not CPU accuracy.

First 8 MP cold calls, including lazy shader compilation, took 9.881 seconds
in optimized FP64, 4.886 in FP32 and 5.000 in half. Subsequent fresh-process cold
24.5 MP calls took 21.492 / 21.908 seconds, 8.901 / 8.936 seconds and
8.779 / 8.886 seconds respectively. Driver shader caches affect cold times.

| 24.5 MP mode | Warm GPU execution | Observed peak process RSS | Observed total VRAM |
|---|---:|---:|---:|
| Original FP64 | 35.880 / 36.427 s | 1408 MiB | 7320 / 7442 MiB |
| Optimized FP64 | 20.868 / 21.153 s | 1424 / 1430 MiB | 7439 / 7317 MiB |
| FP32 | 8.056 / 8.255 s | 1430 / 1431 MiB | 7371 / 7385 MiB |
| Half | 8.043 / 8.139 s | 1431 MiB | 7637 / 7526 MiB |

RSS and VRAM were sampled independently of admission estimates. VRAM includes
desktop/driver allocations and sampling can miss transient peaks. Every optimized
warm call reported zero new workspace allocations. All modes conservatively
reserve the full workspace estimate; half does not halve ARI2's allocation.

## Where the time goes

Warm 24.5 MP stage timestamps put green reconstruction at 15.874 seconds in
optimized FP64 and 6.811 seconds in FP32. Diagonal/cardinal chroma each take about
2.5 seconds in FP64 and 0.6 seconds in FP32. Within FP32 green, fitting takes
2.172 seconds, moments 1.719, evaluation 1.376 and model averaging 1.151.
Thus the remaining cost is largely compensated fitting and repeated green
reductions. Upload/readback/allocation alone cannot remove it. Half prediction
storage changes little of that arithmetic and was not a substantial speed gain.

Further experiments could specialize fixed radii, fuse more independent passes,
use faster centered statistics or reduce iterations/windows. The latter choices
change behavior; centered-statistic and half-guide prototypes failed the tested
accuracy/artifact gates. They were rejected rather than retained. A new algorithmic
quality tradeoff needs its own validation. GPU execution remains serialized;
larger numbers of in-flight frames overlap host stages, not this demosaic kernel.

## Numerical and photographic results

Lossless scene-linear full-frame RGB dumps were compared with the original GPU
FP64 output. Scaled error is `abs(new-reference)/max(1,abs(reference))`.

| Mode | 8 MP max / RMS | 24.5 MP max / RMS | 33.7 MP max / RMS |
|---|---:|---:|---:|
| Optimized FP64 | 3.07e-5 / 1.03e-8 | 5.03e-6 / 8.04e-10 | 8.23e-6 / 9.82e-10 |
| FP32 | 0.01337 / 6.77e-5 | 0.03322 / 2.79e-5 | 0.07637 / 3.23e-5 |
| Half | 0.02273 / 1.41e-4 | 0.02988 / 6.69e-5 | 0.07831 / 6.97e-5 |

No compared full-frame output contained nonfinite samples. FP64 meets the original
3e-4 scene gate. Reduced modes exceed it at some pixels: FP32 had 240878, 85981
and 17454 samples above it; half had 912612, 553153 and 308760. Small statistic
changes can alter nearly tied directional choices. A small RMS does not rule out
isolated visible errors. Measured photosites retain the 1e-6 round-trip gate in
every mode; reduced scene/stress tests use RMS 0.03 and tighter flat-field maxima.
See [GPU precision](GPU_PRECISION.md) and [TESTING.md](../TESTING.md).

The final corpus has 624 output records: six photographic crops and seven synthetic
scenes, four CFAs, linear/signed-sRGB transfers, ARI/ARI2, and three precisions.
Across photographic cases, MSE relative to optimized FP64 changed by
−0.113% to +0.0594% in FP32, and −0.269% to +0.460% in half. Maximum absolute
photographic differences were 0.13359 and 0.13490; synthetic maxima reached
1.17199 and 1.21744. Contact sheets of all six photographic crops showed similar
overall reconstruction, with sparse differences in the heat maps. High-contrast
synthetics show larger changes and are a material limitation of reduced modes.

The constructed checkerboard already produces a chroma artifact in the original
GPU implementation. Optimized FP64 and original GPU outputs were byte-identical
on that case, while original GPU versus CPU differs by up to 0.32329 for ARI and
0.15055 for ARI2. This existing discrepancy is recorded, not fixed by this audit.
The corpus is an adapted raw comparison, not a published benchmark reproduction.

## Memory, reuse and tiling

Host and GPU memory limits default to automatic sizing; explicit positive numeric
limits remain hard caps. Host sizing observes available RAM and Linux cgroup
limits, reserves 20% headroom, and rechecks pressure before commitments. NVIDIA
GPU sizing uses a safe optional NVML wrapper and reserves 10% of total VRAM as
headroom. Without reliable telemetry it retains the conservative 4 GiB fallback.
Admission distinguishes queued host images from one shared GPU workspace and its
retained cache. Compatible frames reuse scratch, upload/readback, uniforms and
bindings; incompatible/growing replacements release the old workspace first.
State formerly dependent on fresh zeroed allocations is reset explicitly.
The cache also tracks extended-row capacity separately from image pixels: the
128×128 to 512×30 regression reproduces a larger padded-row requirement despite
a smaller frame and reservation. It now replaces that incompatible workspace.

wgpu's native allocation-budget guard is enabled on integrated/software adapters.
On this discrete adapter the pinned implementation checked the small PCI BAR heap
as well as device-local heaps, rejecting a 196 MiB allocation while VRAM was free.
Discrete devices therefore use telemetry admission and bounded OOM retries. Cache
eviction and CPU fallback release retained storage. GPU work remains serialized.

Full frames are preferred. Constrained layouts minimize clamped halo work instead
of starting with a fixed 2048-pixel ceiling. The original 24.5 MP full/tiled FP64
runs took 36.852 / 52.423 seconds at a forced 2 GiB GPU cap, with 40.3% extra
pixels. The new geometry uses four 1516×4042 interiors and a 320-pixel halo,
processing 31.7% extra pixels. Single cold CLI demosaic measurements were
10.736 / 12.120 seconds for FP32 full/tiled and 10.000 / 12.082 for half.
These are correctness runs including transfer and cold setup, not matched warm
performance rounds. Automatic memory admitted the complete frame.

Lossless float/PIZ EXRs, WB/highlights disabled and camera gamut, were decoded by
native OpenEXR. Both reduced-mode tiled outputs were exactly identical to their
full-frame outputs, including eight-pixel seam strips; all samples were finite.
The optimized full FP64 EXR matched the original within max scaled 5.03e-6,
RMS 8.04e-10. Committed small-image tests additionally cover full/tiled reference
output for every CFA, constrained admission, changing shapes/algorithms/precisions,
cache reset/eviction, unavailable telemetry and CPU fallback. See
[tiling and admission](TILING.md).

Raw logs, immutable benchmark binaries, scene-linear dumps, EXRs, corpus metrics
and contact sheets are retained in `../ai/benchmarks/ari2-audit`, `../ai/tmp` and
`../ai/benchmarks/ari2-quality`. Summary files are
`final-matched-performance-and-accuracy.json`, `final-general-performance.json`,
`final-estimate-quality-summary.json` and `final-exr-comparison.json`. Camera data
and rendered outputs are intentionally outside the production repository.

## Other algorithms

Two matched rounds of five warm 8 MP repetitions, including host output:

| Algorithm | Original | FP32 default | Half |
|---|---:|---:|---:|
| MHC | 136 / 143 ms | 142 / 145 ms | 146 / 146 ms |
| DWI | 195 / 197 ms | 152 / 154 ms | 159 / 163 ms |
| GDWI | 131 / 139 ms | 93 / 88 ms | 99 / 99 ms |
| RI | 451 / 433 ms | 183 / 192 ms | 199 / 198 ms |
| MLRI | 297 / 293 ms | 206 / 206 ms | 201 / 200 ms |

Shared workspace reuse and FP32 fitting help these algorithms too. MHC did not
improve in these rounds; transfers/host copying dominate its sub-millisecond
stencil, and the observed increase is several milliseconds. Half is not uniformly
faster; select it based on device and image measurements.

## Quality-preserving shader changes

The optimized reference path retains eleven green refinements, two diagonal and
two cardinal chroma refinements, signed/HDR samples and measured photosites.
It uses native f64 statistics with paired-f32 materialization between passes.
The numerical gates remain unchanged; floating reductions can change rounding.

Green moments, fitting, model averaging and evaluation process four adjacent
outputs per invocation. A shared reflected-source tile is loaded before a
barrier, then a box sum slides by subtracting outgoing and adding incoming terms.
This removes repeated overlapping reductions without an additional image buffer.
RI specializes to five moment fields; MLRI needs nine. Workgroup zero initialization
is disabled only where every consumed shared entry is explicitly written before
the barrier. Read-only storage declarations match each stage's access pattern.

The green evaluation pass also generates errors after the second color's estimate
plane is materialized. Its auxiliary buffer is distinct from the evaluation input
rows. This removes 44 dispatches without reading estimates across a missing
barrier or changing the f32 estimate boundary.

ARI2 chroma fitting and model averaging use separable window reductions.
Intermediate centers extend six pixels in both dimensions: the first pass
reflects original samples at real borders, and the second reads those extended
centers. Reflecting intermediate sums would produce different border results.
The row buffers reuse dead green scratch; persistent chroma state, best candidates
and accumulated weights remain distinct. Diagonal fitting skips masked green
sites. The diagonal Gaussian mask normalization is the Bayer-phase constant.

The resulting frame has 642 dispatches, compared with the previous 622: extra
separable chroma dispatches outweigh the fused green dispatches, but replace
expensive two-dimensional scans. Dispatch count alone does not predict time.
ARI2 device/readback storage is 236 bytes/pixel plus
`64 * (6 * (width + height) + 36)` padded-row bytes and fixed uniforms.
The previous implementation needed 220 bytes/pixel. At 6064x4042 this is about
5.39 GiB rather than 5.02 GiB, before driver overhead.

Use the opt-in benchmark stage timestamps to compare complete frames, including
upload, readback and host RGB materialization. The benchmark excludes raw decode,
colour development and transfer encoding/decoding from its timed interpolation.
GPU-only repeat errors check determinism; they do not establish CPU parity.
For numerical checks use the committed required-device and independent reference
fixtures in [TESTING.md](../TESTING.md). Compare lossless scene-linear float output
against the original reference, including tile seams, before accepting changes.
