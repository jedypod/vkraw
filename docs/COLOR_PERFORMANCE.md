# Color-stage investigation, 2026-10-07

This report records the earlier ART Blend configuration. Current default
highlights are minrest, with a separate Bayer-stage timer; see [HIGHLIGHTS.md](HIGHLIGHTS.md).


Historical measurements: ARI here refers to the retired 2015 implementation.
The current `ari` is the extended Sensors 2017 algorithm. The color optimization
remains shared by every algorithm. Device-resident transfer has since been added;
the discussion of a separate GPU pass records the pipeline at measurement time.

The `color` timer covers white balance, ART Blend highlight reconstruction,
gamut transformation, finite-value validation and metadata construction. It does
not measure just the 3×3 transform. Matrix construction/inversion/composition
already uses FP64 in `color::camera` and `color::matrix`, before demosaic timing.
Final matrix coefficients are converted once to FP32 for pixel calculations.
White balance, ART Blend and gamut pixels already use FP32 on the CPU; this
optimization changes neither arithmetic precision nor the constructed matrices.
These historical timings predate the fixed float32 transfer; transfer work is
charged to `demosaic`, not `color`.

## Measured cost and retained changes

AMD EPYC 7302P, 32 Rayon workers, release mode, the same retained scene-linear
ARI outputs used in the demosaic audit. Camera metadata supplies as-shot gains
and clipping, with EGamut 2 output and the default ART Blend. Matrix preparation,
input/reset copying, metadata and EXR encoding are outside this isolated timer.
Each value below is the median of five warm repetitions, in two rounds.

| Frame | Original staged CPU | Fused CPU |
|---|---:|---:|
| 3464×2304, 8 MP | 35.03 / 33.33 ms | 9.26 / 9.24 ms |
| 6064×4042, 24.5 MP | 114.27 / 105.90 ms | 25.49 / 23.42 ms |
| 7128×4732, 33.7 MP | 142.59 / 132.13 ms | 32.98 / 31.49 ms |

The original 24.5 MP finite scan alone takes 48.29 / 48.44 ms and runs serially.
White balance, highlights and the matrix each take about 18–20 ms. Separate passes
repeatedly read/write the three large planes. Parallel finite validation alone
reduces complete-stage time to 60.32 / 49.39 ms in the screening runs.

The retained path applies gains, the existing ART pixel function, the FP32 matrix
and finite checks in one traversal, using bounded parallel chunks and no image
scratch. It preserves the original FP32 gain/highlight rounding boundaries and
sum order. Gains are not folded into the matrix. The `blend` and `off` modes
provide an optional pointwise program; custom/image-wide methods retain the
original complete-image sequence through the trait's default fallback. Names
are not used to select that capability. Global RGB finite checks are also
parallel, benefiting CPU/Vulkan readback validation outside the color stage.

The later `opposed` highlight method runs a full-image Bayer estimator before
demosaicing. Its time is included in `color`; downstream white balance and gamut
still use the fused `off` program. The measurements here cover `blend`, rather
than this additional estimator. See [HIGHLIGHTS.md](HIGHLIGHTS.md).

Additional 8 MP thread-count checks also improved: one-worker original/fused
medians were 188.74 / 188.71 ms versus 177.77 / 178.12 ms; eight-worker medians
were 49.51 / 51.24 ms versus 31.42 / 28.65 ms. These are two five-warm-run
screening rounds, not a universal scaling guarantee.

The full 8/24.5/33.7 MP color outputs are byte-for-byte identical to the staged
outputs, including signed values and headroom. Committed tests compare the
materialized stages bit-for-bit across odd/tiny/chunk-crossing sizes, matrix/gain
combinations and clipping transitions. They also cover custom image-wide
highlight fallback and nonfinite values late in every plane. Existing independent
ART C++ golden pixels and FP64 NumPy matrix fixtures pass unchanged.

A separate end-to-end CLI check on `alley-east-van.dng` (24.5 MP, Vulkan ARI,
32 workers, 16 GiB host limit, EGamut 2, default WB/Blend, float PIZ EXR) measured
**111.128 ms before and 20.326 ms after** for the reported color stage. Native
OpenEXR comparison confirmed bit-identical FP32 pixels, identical metadata and
zero nonfinite samples. These are single CLI runs; the matched repeated isolated
measurements above are the performance qualification. Differences in other
stage times are not attributed to the color change.

All 117 workspace tests passed locally, with Vulkan required and independent
native OpenEXR checks enabled. Formatting, strict workspace/all-target Clippy,
CPU-only compilation and the release build also passed. The color optimization
applies to every demosaic algorithm and both backends.

## Why a separate GPU pass was rejected

The demosaic backend currently returns encoded host RGB. Core then applies the
inverse transfer on the CPU before color processing. A separate GPU color stage
would upload three RGB planes and read them back again for EXR encoding.

A warm Vulkan transfer-only probe, using retained buffers and the same native
wgpu device/memory settings on the RTX 3060, measured **532.27 / 534.77 ms** for
the 24.5 MP RGB roundtrip. It ran no shader: this is a lower bound for that
particular standalone offload path. Host submission/staging took about 148 ms,
GPU completion/mapping 152–159 ms, and mapped RGB host copying about 226–227 ms.
Every transferred plane matched its source. There was no concurrent dataset
converter or correctness run during this probe; desktop GPU clients remained.
It does not establish the performance of a device-resident color pipeline.

GPU color would need to run before the existing readback to avoid the extra
roundtrip. That also requires moving inverse transfer onto the device or changing
the backend's domain/processing contract. Such a path must preserve signed/HDR
transfer behavior, measured-sample roundtrips, tiling, fallback and custom-method
behavior. No GPU color implementation is retained here. The verified CPU fusion
solves the current extra passes without altering reference output; integrated
GPU transfer/color remains a separate design opportunity.

Support inputs, immutable benchmark binaries, per-stage CSVs and equality hashes
are retained outside Git under `../ai/benchmarks/color-audit` and `../ai/tmp`.
The helper sources are under `../ai/tools/color-benchmark`. See
[TESTING.md](../TESTING.md) for durable local checks.
