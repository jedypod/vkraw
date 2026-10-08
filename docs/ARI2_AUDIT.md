# ARI2 paper audit and float32 correction

Checked 2026-10-08 against the local Jin/Guo/Morel/Facciolo PDF and the
[official IPOL 2021 article and source](https://www.ipol.im/pub/art/2021/358/).
Baseline: `f2c3182301634877801c874d9b1ebdf14cd20c44`.
Downloaded Python 3.9 reference archive SHA256:
`1b50cc7855bdf1f06254145007fd4716249daa74f29db08d3b6aa07a2c547269`.

## Paper and transfer

The CPU reconstruction matches a separate NumPy/OpenCV evaluation of the
adapted equations: exact agreement on the specified bright-window tree crop,
and maximum difference 2.98e-7 across six synthetic scenes. The production
adaptations remain those documented in [ARI2](ARI2.md): corrected masks,
symmetric chroma criteria, separate evolving/selected estimates, signed/HDR
samples, scaled regularization, and Bayer-preserving reflected borders.

Paper equation (61) and Algorithm 11 specify inverse mean squared error. Both
official Python and supplied MATLAB implementations take the square root and
use inverse RMS; production follows those executable references. Production
`eps=1e-4/255²` is one million times the rescaled source `1e-10/255²`.
These are explicit choices, not literal agreement with every printed equation.
The source epsilon and inverse-MSE ablations did not establish an improvement
on the reported artifact, so neither parameter was changed by this fix.

RI, ARI and ARI2 use the same transfer wrapper: normalized camera-native Bayer
-> signed extended sRGB encode -> demosaic -> inverse transfer -> white balance
-> highlight reconstruction -> output gamut. There is one encode and one
inverse; ARI2 has no extra internal color conversion. Linear bypass omits both.
Shared required-device transfer tests exercise every algorithm and Bayer phase.

## Float32 defect and correction

Compensated pairs store a high component and its rounding residual. Driver
contraction across their arithmetic erased required rounding boundaries. A
constant guide of 0.03 produced false variance -4.3772e-11 and covariance
-9.0152e-11, enough to change nearly singular fits and iterative selection.
An integer identity using the admitted width's clear high bit now materializes
the FP32 high component before subsequent arithmetic. The same constant-guide
variance falls to -1.7347e-18 and covariance to -6.9389e-18.

The residual refinement shader also narrowed native double helper bodies to
scalar FP32 and lost their low components. It now uses the compensated FP32
helpers for criteria, weights and accumulation. RI and legacy chroma use the
same helper source as ARI green and extended chroma, avoiding divergent copies.
Float64 retains its native reference helpers. Float32 executes no FP64
instructions; storage layouts, iteration counts, parameters and admission
estimates are unchanged. Half uses the corrected FP32 fitting while retaining
its existing estimate quantization, so its pixels can also change.

RTX 3060, neutral antialiased fine line, 128x96, sRGB device transfer,
scene-linear camera RGB, interior excluding 16 pixels:

| ARI2 Bayer pattern | Before max CPU error | After max CPU error | After RMS |
| --- | ---: | ---: | ---: |
| RGGB / BGGR | 0.0193872 | 7.1526e-7 | 3.7309e-8 |
| GRBG / GBRG | 0.0381834 | 9.5367e-7 | 3.6413e-8 |

Linear RGGB maximum falls from 0.0169622 to 2.3842e-7. Shallow-line and
neutral/color edge scenes also improve. These measurements do not guarantee
universal per-pixel equivalence: a linear sinusoid still has a 4.8399e-5 local
selection difference. Half remains a separate quality tradeoff.

## The bright-window tree

The requested coordinates use Nuke's bottom-left origin. On the 5920x3950 RAW,
(x3307,y1484)..(x3654,y1692) maps to sensor x3307..3654, y2258..2466.
Decode the full RAW, retain a 320-pixel halo (987x848 at sensor 2987,1938),
shift RGGB to GRBG, and evaluate only the central 347x208 rectangle.
Comparison data is uncompressed FP32 before white balance and gamut conversion.

| ARI2 float32 versus CPU | Before max | Before RMS | After max | After RMS |
| --- | ---: | ---: | ---: | ---: |
| sRGB | 9.9274e-4 | 6.9217e-6 | 6.6636e-5 | 1.8748e-7 |
| Linear | 3.2160e-4 | 1.8740e-6 | 9.3132e-8 | 2.2308e-9 |

The remaining sRGB difference is also present with native float64 (max
6.6631e-5, RMS 1.8715e-7); tiny forward-transfer changes can affect selection.
The extra tree zigzag relative to RI persists in CPU, corrected float32,
float64, and linear-bypass output. ARI and ARI2 share the identical green plane,
which already contains the zigzag. Unmodified official IPOL code also shows it.
This numerical fix does not claim to remove that algorithm behavior.

## Performance and validation

RTX 3060, identical 1024x768 synthetic Bayer input, host sRGB encode outside the
timer, eight shared workers, profiling enabled. Alternating baseline/fix/fix/
baseline runs each have one cold dispatch and five warm repetitions. The
benchmark's GPU-only option measures repeatability; CPU quality is established
by the separate tests and comparisons above.

| Algorithm | Baseline warm invocation medians, ms | Corrected warm invocation medians, ms | Baseline GPU kernel median, ms | Corrected GPU kernel median, ms |
| --- | --- | --- | ---: | ---: |
| RI | 23.703 / 21.656 | 21.628 / 21.755 | 10.732 | 11.239 |
| ARI | 244.366 / 238.372 | 265.902 / 261.390 | 222.450 | 243.581 |
| ARI2 | 284.763 / 282.098 | 304.015 / 304.173 | 258.598 | 280.091 |

Invocation time includes upload, command recording, wait, readback and host
copy, but excludes RAW decode, transfer, color processing and EXR encoding.
Kernel medians pool ten warm timestamp measurements per implementation. ARI's
invocation cost increases about 9%; ARI2's about 7%, with kernel increases of
9.5% and 8.3%. RI's invocation variation is comparable to its arithmetic cost.
Admitted workspace bytes remain exactly 116662288 / 179601424 / 199198992 for
RI / ARI / ARI2. This is the measured cost of preserving compensation rather
than allowing inaccurate contractions.

```sh
RAYON_NUM_THREADS=8 cargo run -p vkdemosaic-vulkan --example benchmark --release --locked -- ri,ari,ari2 synthetic 5 --profile --gpu-only --gpu-precision float32
```

Local validation passed 109 CPU/CLI tests and 31 required-device Vulkan tests,
including full/tiled parity, memory/fallback, all precision modes and shared
transfers. Formatting and workspace/all-target strict Clippy passed. The new
fine-line regression was also run on the unmodified baseline and failed with
maximum error 0.01696223 on its first linear ARI case. Across its 128 corrected
path/scene combinations, the largest full-image error is 1.7248e-6 and largest
RMS 3.5633e-8. No GitHub Actions run is needed for this retained draft.

## Reproduction

The retained tests generate their scenes; no camera datasets or rendered images
are committed. Run the focused checks with an actual Vulkan device:

```sh
VKDEMOSAIC_REQUIRE_VULKAN=1 cargo test -p vkdemosaic-vulkan --lib --release --locked paired_flat_guide_statistics -- --nocapture
VKDEMOSAIC_REQUIRE_VULKAN=1 cargo test -p vkdemosaic-vulkan --test parity --release --locked float32_ari_fine_lines -- --nocapture
```

The arithmetic test requests a device without shader-f64 and checks means,
variance and covariance for constant signed/HDR guides. The image test checks
ARI and ARI2, steep and shallow antialiased lines, four CFA phases, even/odd
sizes, linear/sRGB, and host/device transfer paths. It requires maximum CPU
error <1e-5 and RMS <1e-6 over the full image, plus preserved measured samples
and reported float32 execution. These gates catch the defect missed by the
previous broad scene-RMS tests. See [TESTING](../TESTING.md) for the full suite.

Local supporting programs, raw crops, upstream archive, ablations and figures
are retained under `/work/dev/image/vkdemosaic/ai/review/ari2-paper-audit` and
`/work/dev/image/vkdemosaic/ai/tools/ari2-paper-audit`.
