# MHC stage audit, 2026-10-08

The CLI's `demosaic` interval includes the transfer wrapper, backend allocation,
validation, upload/readback, host copy and input release. Batch decode, development
and EXR encoding share Rayon workers and memory bandwidth. A one-second frame
interval does not mean the MHC stencil takes one second.

The retained `eb17dd5` release reproduced the reported Vulkan slowdown: 904 ms
for hummingbird and 830 ms for alley in a five-frame batch. The CPU MHC equations
and signed-sRGB transfer were unchanged since introduction. Pipeline overlap
raises contention and can increase individual frame latency while improving
throughput. The avoidable costs were CPU FP64 transfer and serial mapped RGB copy.

## Shared implementation

Every Vulkan algorithm now uses **one Bayer upload, forward transfer, demosaic,
inverse transfer and one linear RGB readback**, in one command submission per
frame/tile. Transfer is in-place and adds only a 16-byte uniform. Paired curve
expressions and coefficients are defined once in core and evaluated on CPU or
rendered into GPU code; see [demosaic transfer](DEMOSAIC_TRANSFER.md).

Transfer defaults to FP32, including half demosaic. Explicit float64 selects
FP64 transfer, including CPU/fallback. MHC's original GPU stencil remains.
CPU MHC uses fixed five-row windows in the interior and the original reflected
borders/arithmetic order. Large mapped RGB planes copy in disjoint 1 MiB chunks
on the caller's shared Rayon pool, retaining the same three owned output planes.
An earlier parallel upload prototype was rejected because its gain was inconsistent.

## Repeated stage measurements

AMD EPYC 7302P, 32 workers, RTX 3060, PCIe 3 x16. Two raw frames, three rotated
rounds, one cold run and five warm runs per process; table entries are medians of
each round's warm median. Loading and the input snapshot are outside timing.
Desktop applications remained active. Runs were sequential, without compilation
or tests. Baseline uses its former implicit FP64 CPU transfer; final uses the
user-requested FP32 transfer. This comparison includes that intended change.

| Frame | Pixels | Full CPU stage before / after | Full Vulkan stage before / after | Mapped host copy before / after |
| --- | ---: | ---: | ---: | ---: |
| alley-east-van | 24.51 MP | 169 / 109 ms | 565 / 248 ms | 235 / 32 ms |
| a-hummingbird | 33.73 MP | 209 / 147 ms | 733 / 326 ms | 323 / 40 ms |

The MHC stencil takes **1.44 / 2.02 ms** on GPU. Forward and inverse transfer
together take **2.55 / 3.54 ms**; total GPU computation is **4.00 / 5.56 ms**.
The remaining cost is transport and host work: output-copy timestamps are
81 / 110 ms, mapping/wait 132 / 176 ms, upload/preparation 51 / 68 ms, and
host input release about 19 / 22 ms. Mapping/wait includes GPU completion;
these intervals overlap and cannot be added twice. GPU remains slower than CPU
for these isolated full stages despite its fast computation.

The CPU kernel takes 42.5 / 64.8 ms before and 39.0 / 52.0 ms after. Its full-stage
gain is primarily FP32 transfer: forward plus inverse/input release decreases
from 128 / 144 ms to 68 / 92 ms. Earlier precision-preserving measurements found
only a small CPU kernel improvement and little full-stage improvement.

## Matched batches

Five inputs: hummingbird CR3, A002 DNG, alley DNG, baby-beach DNG and barn-swallow
NEF. MHC, EGamut 2, 32 workers, 16 GiB budget and eight in flight, with one-in-flight
controls. Three rotated rounds per variant; wall time includes process startup,
decode, color and encoding. Independent native OpenEXR reads validate outputs.

| Backend/output | Baseline | Final | Median change |
| --- | ---: | ---: | ---: |
| Vulkan half/DWAA | 4.583 s | 3.530 s | 23% faster |
| CPU half/DWAA | 3.335 s | 3.274 s | 2% faster |
| Vulkan float/PIZ | 7.039 s | 6.802 s | 3% faster |
| CPU float/PIZ | 5.941 s | 6.183 s | 4% slower |

Normal Vulkan throughput improves clearly; CPU normal throughput changes little.
The lossless configurations are dominated by encoding and overlap. The observed
CPU float/PIZ median is slightly slower despite a faster measured demosaic stage;
these results do **not** establish an overall CPU throughput improvement.
Per-round timing varies, and output file sizes change by less than 0.001%, so
compression size does not explain that difference. No universal backend speed
claim follows from these measurements.

Normal Vulkan summed demosaic time decreases from 3.036 to 1.592 seconds;
CPU normal decreases from 1.729 to 1.365 seconds. These stages overlap other
work and cannot be added into process wall time. One-in-flight controls take
4.876 / 3.474 seconds for GPU/CPU half/DWAA and 7.945 / 6.739 seconds for
GPU/CPU float/PIZ, giving lower throughput than eight in flight.

## Numerical and memory validation

Changing transfer precision intentionally changes some pixels. Lossless float/PIZ
comparisons against the retained same-backend release have maximum absolute
scene-linear error **3.10e-6**, maximum scaled error **2.12e-6**, and maximum
per-image RMS **1.34e-7** across 20 CPU/Vulkan lossless comparisons and one/eight-in-flight candidates.
All pixels are finite and shape/type/processing metadata agree. These are the
processing accuracy measurements; the former bit-equality result applied only
to the initial readback/CPU-loop changes before the authorized precision change.

Half/DWAA also passes the declared lossy gates. Across CPU/GPU, 20 lossy comparisons pass; GPU comparisons reach **0.00977**
maximum absolute error and **7.60e-5** per-image RMS because half rounding and
DWA quantization amplify tiny processing differences. Use float/PIZ to assess
arithmetic, rather than treating lossy codec differences as demosaic error.

Direct device forward/inverse tests cover over 100,000 signed values and both
piecewise boundaries. FP32 maximum scaled error is **8.24e-7** against CPU FP32;
explicit FP64 results match stored CPU FP32 values exactly on this sample set.
The latter uses FP64 log/exp arithmetic because a native double-Pow shader
crashed the tested driver. Signed zero, HDR photosites, reflected borders,
all CFA patterns, real halo seams for every algorithm, custom CPU curves,
original-input fallback and requested precision retention are tested.

Adaptive decisions can amplify small transfer rounding differences: a synthetic
ARI2 FP32 comparison with CPU transfer plus the same GPU kernel reaches **0.00798**
maximum scaled error and **1.86e-4** RMS. Existing algorithm quality/stress gates
remain. The suite exposed tiny ARI2 half instability after FP32 transfer; frames
with either axis below 32 pixels now use GPU FP32, retaining the original RMS
gate instead of increasing it.

The final stack passed **138 release tests** with required actual Vulkan and
native OpenEXR, strict Clippy, formatting and CPU-only compilation. The logical
GPU reservation adds 16 bytes; image-sized host/device allocations are unchanged.
Across the five-frame batches, peak reservations remain 8451.8 MiB (Vulkan)
and 7551.1 MiB (CPU), with five frames active. Peak RSS for Vulkan half/DWAA
changes from 1871.8 to 2061.4 MiB; CPU half/DWAA from 1485.6 to 1586.1 MiB.
Float/PIZ peaks are 2338.2 / 2337.0 MiB (GPU) and 1763.8 / 1767.2 MiB (CPU).
Faster processing changes allocation overlap; logical reservations remain the
bound and are separate from actual RSS or external driver overhead.

The user's full 69-file Vulkan command was also exercised at 16 GiB/eight in
flight: all **64 supported Bayer files** produced EXRs; five X-Trans RAF files
were rejected as unsupported CFA. The retained baseline rejects those same five
files before demosaic. The candidate run took 36.8 seconds including startup,
with 36.22 seconds reported internally, peak reservation 16384.0 MiB/eight
frames and peak RSS 3804.7 MiB. Its exit status is 1 because of those existing
format exclusions; this is not a successful 69-image run or a matched full-dataset
throughput claim.

## Reproduction

```sh
cargo run --release --locked -p vkdemosaic-vulkan --example mhc_stages -- cpu /path/to/frame.DNG 5 32 srgb
cargo run --release --locked -p vkdemosaic-vulkan --example mhc_stages -- vulkan /path/to/frame.DNG 5 32 srgb
```

Vulkan defaults to device transfer. Append `host float32` to isolate CPU transfer
with matched precision, or `device float64` for explicit FP64. `linear` bypasses
the curve and changes interpolation results. GPU transfer timestamps separate
forward/stencil/inverse; the host `inverse_ms` column includes only input release
with device transfer. Round zero is cold; normal CLI processing has no profiling
resources. Individual column medians need not sum to the total median.

`tests/benchmark_batch.py` defaults to exact pixel equality and explicit Vulkan.
For the intended precision change, the lossless runs set absolute/scaled/RMS
limits to `5e-5 / 1e-5 / 1e-6`; lossy runs use `0.02 / 0.02 / 0.001`.
It records binary hashes, commands, stage times, process wall time, peak RSS,
reservations and actual pixel errors. See [TESTING.md](../TESTING.md).
Raw evidence and retained executables stay under `../ai/benchmarks/mhc-audit`
and `../ai/tmp/mhc-audit`; camera data and rendered images stay outside Git.
