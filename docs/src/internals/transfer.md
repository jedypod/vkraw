# Demosaic transfer curve

By default, vkraw applies a signed logarithmic curve before demosaicing
and the nine-tap post-filter. The curve compresses large differences in
brightness while preserving the sign of samples below black. After
interpolation, vkraw converts the result back to linear camera RGB before
white balance, exposure and gamut conversion.

## Formula

For normalized linear sensor value $x$ (where optical black is `0` and sensor
white is `1`), the forward transfer $f(x)$ with toe $s = 0.004$ is:

$$f(x) = \operatorname{sign}(x) \cdot \frac{\log_2(1 + 250\,|x|)}{\log_2(251)}$$

The inverse transfer $f^{-1}(y)$ is:

$$f^{-1}(y) = \operatorname{sign}(y) \cdot 0.004 \cdot \left(2^{|y| \log_2(251)} - 1\right)$$

Here $s = 0.004 = 1/250$ controls the transition from linear slope near zero to
logarithmic spacing across midtones and highlights. The curve maps black to 0 and sensor
white to 1. The inverse curve preserves both endpoints.

<figure>
  <img src="../assets/demosaic-transfer.svg" alt="Signed log demosaic transfer curve and linear toe around zero">
  <figcaption>The odd-symmetric signed log transfer (`s = 0.004`) versus linear across [-0.2, 1.2] (left) and zoomed around the linear toe at zero (right).</figcaption>
</figure>

## Choice of toe (`s = 0.004`)

On a 12-bit sensor, `s = 0.004` corresponds to about 16 digital counts.
Across the eight stops below white, the curve assigns roughly 514 codes
per stop on a 12-bit scale. This describes the spacing of the curve.
The processing pipeline still uses floating-point samples.

A smaller value such as `0.002` gives more weight to fluctuations near
black. Averaging those values in log space can bias dark areas towards
lower brightness.

## Execution and precision

`crates/core/src/transfer/formula.rs` defines the scalar expressions and
constants once and emits both the Rust CPU evaluator and the WGSL GPU shader
from that single source. On the GPU, forward and inverse transfers run in place
inside the same command submission as the demosaic, adding only a 16-byte
uniform buffer and no image-sized scratch.

During the inverse transfer, a rounding error of one unit in the last
place of an encoded `f32` value can grow by a factor of about
$\log_2(251) \approx 8$. Tests check that the error after applying both
curves stays within $4 \times 10^{-6} \cdot \max(1, |x|)$.

Use `--demosaic-transfer linear` to compare results with published
algorithms that interpolate in linear light. This hidden option skips
both curves. On the GPU, it also skips the corresponding shader passes.
