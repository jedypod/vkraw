# Demosaic transfer

The signed log curve changes the interpolation domain without changing camera
primaries or clamping signed/HDR values. RGB returns to linear before white
balance, highlights and gamut conversion. Linear bypass performs no dispatch.

```text
one linear Bayer upload
  -> float32 forward transfer, in-place
  -> MHC / DWI / GDWI / MLRI / RI / ARI
  -> float32 inverse transfer, in-place on RGB
one linear RGB readback
```

## Curve

f(x) = s0·ln(x + s) + o1 with s = 0.004, s0 = 1/ln(1/s + 1) and o1 = 1 − s0·ln(1 + s),
so f(0) = 0 and f(1) = 1, applied odd-symmetrically: sign(x)·f(|x|). It is evaluated
on log2/exp2 with pre-multiplied float32 constants (`crates/core/src/transfer/formula.rs`):
encode = (1/log2 251)·log2(1 + |x|·250), decode = 0.004·(exp2(|y|·log2 251) − 1), one log2
or exp2 plus a multiply-add and a multiply each. Both are exactly zero at zero on any
log2/exp2 implementation, so measured black photosites survive bit-exactly on CPU and GPU.

The toe s = 0.004 is 16 DN of a 12-bit sensor, about two read-noise sigmas of a
base-ISO frame: stored as 12-bit integers the curve spends about 514 codes per stop
over 8 stops, its quantisation step at clip stays under half the shot noise of any
12-bit sensor, and the downward bias from averaging noisy values in the encoded
domain stays under 0.05 σ. Smaller toes spend codes on noise and bias the shadows
(0.002 was tried first and judged too strong); the previous signed extended sRGB
curve went linear 6.6 stops below white.

One float32 ulp of an encoded value is amplified about 8× (log2 251) by the decode
exponent, so round trips are validated at 4e-6·max(1, |x|). Encoded values beyond
±2 decode past float32 range and are not used.

Passes share one encoder/submission. Transfer adds a 16-byte uniform, without
image-sized buffers or intermediate host transfers. CPU transfer evaluation also
uses float32. Dense hardware tests compare both directions against CPU on signed
samples, the toe and signed zero.

`crates/core/src/transfer/formula.rs` defines the scalar expressions and coefficients
once. Its CPU evaluator and WGSL renderer share those definitions. GPU programs
are cached by built-in curve. New curves add paired expressions and a registry
identity; retain toe, signed/HDR, round-trip and scene-linear validation.

Custom curves without a GPU identity use their CPU implementations. Automatic
fallback retains the original linear host Bayer until GPU completion; failed
tiles are discarded before the host wrapper runs. Frame/tile admission and
bounded allocation retries include the transfer uniform.
