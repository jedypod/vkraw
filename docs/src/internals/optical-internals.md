# Axial CA and hot-pixel internals

The optical corrections use green as a reference when estimating blur
and displacement in red and blue. Hot-pixel repair uses nearby samples
to identify isolated sensor defects.

## Axial chromatic aberration

A lens can focus different wavelengths at different distances. A channel
that is in focus on one side of the focal plane can be the blurriest
channel on the other. At an edge, blur spreads light from the bright side
to the dark side. This creates a coloured halo and reduces brightness on
the opposite side of the edge.

### Coarse-scale edge transfer

In log space, a change in channel gain becomes an offset. Within a small
window around an edge, the model approximates the softer channel $C$ by
scaling, shifting and blurring a sharper reference channel $S$.

$$C \approx h \circledast (a \cdot S + b)$$

Here $h$ is a normalized blur kernel, $a$ is the local slope, and $b$ is the
local log offset. Because blur preserves plateau levels and the zeroth moment,
$a$ and $b$ are estimated on versions of $C$ and $S$ blurred in linear light
well past the fringe radius (where the channels' own blur mismatch vanishes),
then applied to $S$ at full resolution: $C' = a \cdot S + b$. This closed-form
cross-channel prior (He, Sun & Tang 2010, Heide et al. 2013, Sun, Peng &
Heidrich 2017) copies $S$'s edge sharpness while preserving $C$'s plateau
colours without assuming any fixed fringe hue.

- Each window weights its correction by fit $R^2$, reference variance above the
  noise floor (leaving flat regions untouched), unclipped sample share, and
  (when `--axial-ca-sharp-gate` is enabled or on demosaiced sources) the
  reference being at least as sharp as $C$.
- Clipped samples take no part in the fit and are never rewritten.
- Two IRLS reweighting rounds exclude minority differently coloured objects
  inside a window.
- Any net change at twice the fringe scale is removed as a multiplicative gain
  in linear light so large-scale colour never shifts and dark branches beside a
  bright sky keep their own light share.
- Two scales run at half `--axial-ca-radius` and full radius (adding a third
  stage at quarter radius when radius exceeds `8` px).

### Morphological spill removal

Where thin branches cross a bright sky, a single slope and offset may
describe the edge poorly. In the log ratio $\log_2 C - \log_2 G$, light
spilling into the dark side appears as a narrow positive peak.

To estimate the underlying ratio, vkraw erodes and then dilates the ratio
image using a square of side $2r+1$, where $r$ is the correction radius.
It smooths this result with a box filter of radius $r/2$. This sequence
of erosion and dilation is called a morphological opening.

The spill pass can only lower a channel. It removes the excess above the
smoothed ratio, leaving the transfer pass to restore missing light on the
bright side. Two measurements control how much correction to apply.

- The root mean square gradient of green measures edge strength. The
  correction increases between `0.1` and `0.3` stops per pixel.
- The amount of light removed, $C(1 - 2^{-\text{excess}})$ in linear
  units, must exceed the noise. The correction increases from zero to
  full strength between two and four times the channel noise.

### Mosaic and RGB processing

On Bayer mosaics, red and blue each form a half-resolution image. At
each red or blue site, vkraw estimates green by averaging the four green
neighbours above, below, left and right. It applies half the requested
radius on this grid before highlight reconstruction. RHI can then use
the corrected samples to estimate clipped values.

At radius `4`, the GPU implementation uses about 220 shader dispatches
and 46 bytes of GPU memory per input pixel. It uses pairs of floating-point
values to reduce rounding error in variance calculations. In one test,
an RTX 3060 took about 15 ms per megapixel and a 32-thread CPU took
80 ms per megapixel. The mean difference on a 52.7 MP frame was
`6e-6` stops.

For X-Trans and RGB images, the CPU applies the correction between the
low-pass filter and sharpening. It checks that the channel is softer
than green before applying the correction.

## Lateral chromatic aberration

`crates/core/src/lateral_ca.rs` models radial displacement $d(p)$ satisfying
$C(p + d(p)) = G(p)$ with green held fixed.

1. Downsamples the analysis rectangle by `2` with a tent filter (averaging one
   Bayer period), encodes through a toe log (`toe = 1/4096`), and blurs with a
   5-tap binomial `[1, 4, 6, 4, 1]/16`.
2. Normalizes per-tile channel levels over unclipped sites.
3. Evaluates one symmetric-gradient Lucas-Kanade step per tile (`100` analysis
   pixels) restricted along the radial vector from the sensor centre.
4. Fits three odd radial powers (`k0`, `k1`, `k2` for $r, r^3, r^5$) plus
   translation (`tx`, `ty`) per channel using four Huber-reweighted IRLS passes.
5. Resamples red and blue using 6-tap Lanczos-3 (tabulated at `1024` phases) in
   the signed log domain. On Bayer mosaics ahead of highlight reconstruction,
   clipped sets warp as a set (nearest-neighbour inside, bilinear beside) so
   Lanczos ringing does not contaminate RHI donors. On X-Trans and RGB sources,
   only the low spatial band is warped (`C' = C - low(C) + warp(low(C))`).

## Hot and cold pixel repair

Hot/cold pixel repair implements `HotPixel4_Guided` on the normalized scalar
mosaic after orientation and before clipping analysis.

### Bayer neighbourhoods

Bayer hot-pixel repair checks eight same-colour neighbours around each site.

- Green photosites compare against their 4 nearest diagonal greens and 4 axial
  greens at distance 2.
- Red and blue photosites compare against their 8 same-colour neighbours at
  distance 2. With `--hot-pixel-color-difference true` (default), bounds widen
  using local green gradients with $R/G$ or $B/G$ clamped to `[0, 4]`.
- A photosite flags hot when $\sqrt{v} > \sqrt{\max(b_{\text{hi}}, 0)} + \text{threshold}$
  (and cold by the symmetric lower-bound check), clamping flagged values to the
  bound without median smoothing.
- Border offsets reflect across the site to preserve CFA parity. When cropped
  (`active` or `default`), filtering bounds to the active area so dark masked
  border pixels cannot hide cold defects in the first two active rows or
  columns.

### X-Trans neighbourhoods

Because an X-Trans red or blue photosite has only one same-colour neighbour
within distance 2 and asymmetric offsets across the 6×6 tile, X-Trans uses
per-phase lookup tables (`crates/core/src/hot_pixels/xtrans.rs`):

- Red and blue gather 9 neighbours within a 7×7 window (sites within $\sqrt{5}$
  plus the nearest same-colour photosite within 3 steps on each side along `0`,
  `45`, `90`, and `135` degrees). Green gathers 8 neighbours.
- The directional green guide tests each of the four line directions separately
  with $k = \operatorname{clamp}(\sum R_n / \sum G_n, 0, 4)$ so exact
  one-photosite bright or dark lines survive at every tile phase and angle.
- Out-of-bounds offsets shift inward by one full 6-pixel tile to preserve phase.

Both Bayer and X-Trans repair run in parallel by row on the CPU (roughly
`39 ms` for Bayer and `43 ms` for X-Trans on a 26 MP mosaic across 32 threads),
because clipping analysis immediately reads the repaired host mosaic afterwards.
