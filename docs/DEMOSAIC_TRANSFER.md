# Demosaic transfer

The default signed extended sRGB curve changes the interpolation domain without
changing camera primaries or clamping signed/HDR values. The developed RGB
returns to linear before white balance, highlights and gamut conversion.

Vulkan processes every supported algorithm as follows, for a full frame or each
halo tile:

```text
upload linear Bayer once
  -> forward transfer, in-place on Bayer
  -> MHC / DWI / GDWI / MLRI / RI / ARI / ARI2
  -> inverse transfer, in-place on the three RGB planes
read back linear RGB once
```

The passes share one command encoder and submission. Transfer adds one 16-byte
uniform, no image-sized buffer and no intermediate host transfer. Linear bypass
needs no transfer dispatch. The existing shared Rayon pool copies mapped RGB
into the same three owned output planes.

Transfer arithmetic is FP32 by default, including half demosaic mode. Explicit
`--gpu-precision float64` selects FP64 transfer arithmetic, also for CPU execution
and automatic CPU fallback. Image storage remains FP32. Tiny ARI2 frames (either axis below 32 pixels)
also use GPU FP32 for demosaic when half is requested, to avoid half rounding
instability on its direct diagonal path. This changes the former
implicit FP64 CPU transfer default; native CPU/GPU power functions can differ
slightly. The output metadata includes `demosaic-transfer-precision`.

Native SPIR-V double `Pow` crashed the tested NVIDIA driver. The explicit FP64
transfer uses range-reduced logarithm/exponential series in double arithmetic.
This avoids that instruction and preserves reference accuracy; it is slower
than default FP32. Dense actual-device tests compare both directions with CPU
references on signed samples and piecewise boundaries, including signed zero.

## One formula definition

`crates/core/src/transfer/formula.rs` defines the paired scalar expressions and
all curve coefficients once. Its scalar evaluator runs those expressions on
CPU with FP32 or FP64. Its expression renderer generates the GPU functions from
the same definitions. The WGSL files beside it provide generic dispatch and
power support, with no duplicated sRGB formulas in the Vulkan crate.

To add a built-in curve, add its paired expressions and CPU evaluators in core,
register the curve and its `BuiltinTransfer` identity, and provide its generated
program and linear half-input safeguard in that identity. Vulkan caches programs
by curve and arithmetic precision; each algorithm and the shared tiler already
use the generic transfer operation. Keep numerical boundary, signed/HDR,
round-trip and scene-linear image validation beside the existing tests.

Custom transfers without a built-in GPU identity keep their CPU implementations.
Their trait defaults preserve existing implementations. Automatic fallback
retains the original linear host Bayer until GPU completion; failed tiles are
discarded before the ordinary host wrapper runs. Frame/tile admission and bounded
allocation retries include the transfer uniform and retain the requested
transfer precision during fallback.
