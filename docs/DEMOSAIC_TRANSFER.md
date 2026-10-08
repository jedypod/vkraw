# Demosaic transfer

The signed extended sRGB curve changes the interpolation domain without changing
camera primaries or clamping signed/HDR values. RGB returns to linear before
white balance, highlights and gamut conversion. Linear bypass performs no dispatch.

```text
one linear Bayer upload
  -> float32 forward transfer, in-place
  -> MHC / DWI / GDWI / MLRI / RI / ARI
  -> float32 inverse transfer, in-place on RGB
one linear RGB readback
```

Passes share one encoder/submission. Transfer adds a 16-byte uniform, without
image-sized buffers or intermediate host transfers. CPU transfer evaluation also
uses float32. Dense hardware tests compare both directions against CPU on signed
samples, piecewise boundaries and signed zero.

`crates/core/src/transfer/formula.rs` defines the scalar expressions and coefficients
once. Its CPU evaluator and WGSL renderer share those definitions. GPU programs
are cached by built-in curve. New curves add paired expressions and a registry
identity; retain boundary, signed/HDR, round-trip and scene-linear validation.

Custom curves without a GPU identity use their CPU implementations. Automatic
fallback retains the original linear host Bayer until GPU completion; failed
tiles are discarded before the host wrapper runs. Frame/tile admission and
bounded allocation retries include the transfer uniform.
