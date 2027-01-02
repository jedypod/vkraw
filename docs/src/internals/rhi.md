# RHI solver and clipping estimator

[Ratio Harmonic Infill](../processing/highlights.md) estimates missing
colour ratios from nearby unclipped samples. The solver uses changes
in brightness to limit how far colour spreads across edges.

## Bayer mosaic model

RHI works directly on normalized, linear sensor samples before the
interpolation transfer, demosaicing and white balance. It needs neither
a full RGB image nor a padded copy of the mosaic.

1. **Aligned `MINRGB`.** At each photosite, align the four Bayer phase lattices
   using direct samples, two-sample averages, and four-sample averages
   (clamping within each phase lattice at borders). Average the two aligned
   greens and freeze $m = \max(0, \min(R, G, B))$.
2. **Vertex classification.** For each colour field, samples in
   $[0,\, \text{threshold} \cdot c_k]$ (where $c_k$ is the colour's estimated
   clip level and `--rhi-threshold` defaults to `0.95`, capped at `0.99` times
   the channel's saturation plateau) with $m > 10^{-6}$ become fixed donors
   carrying $q = \text{raw} / m$. Higher samples with usable $m$ become
   unknowns. Negative samples and nonpositive $m$ are excluded from the graph,
   and donor-free components stay raw.
3. **Graph and conductance.** Red and blue connect to two-pixel axial
   neighbours (degree 4). Both Bayer greens (`Gr` and `Gb`) share diagonal
   neighbours on one quincunx lattice (degree 4). With guide
   $g = \log_2(1 + m / 0.1)$, edge conductance is:

   $$w_{ij} = 0.003 + 0.997 \exp\!\left(-\frac{1}{2}\left(\frac{g_i - g_j}{\sigma}\right)^2\right)$$

   Here $g_i$ and $g_j$ are guide levels in approximate stops of `MINRGB`,
   $\sigma$ is `--rhi-color-spread` (default `0.1`), and `0.003` is the fixed
   conductance floor keeping every component touching a donor solvable.
4. **Harmonic solve.** Connected components with at most `256` unknowns solve
   exactly using dense `f64` Cholesky factorization. All larger components in a
   colour field share one symmetric Galerkin multigrid-PCG solve in `f32`,
   initialized at each component's own donor-contact mean (accumulated in
   `f64`), with two weighted-Jacobi sweeps before and after coarse correction
   and an exact small terminal solve. Default budget is `10` iterations and
   normalized residual tolerance `0.001`. When capped, true residuals are
   recomputed and the best finite iterate is returned.
5. **Prediction and blend.** Each unknown predicts $p = m \cdot \max(q, 0)$ and
   blends via $\text{raw} + \operatorname{smoothstep}(\text{threshold} \cdot c_k, c_k, \text{raw}) \cdot (p - \text{raw})$.
   Samples at or below `threshold * c_k` stay bit-identical. With
   `--rhi-prevent-descent true`, the blend uses $\max(p - \text{raw}, 0)$ so
   repaired samples never drop below recorded sensor values.
6. **Optional neutralize.** With `--rhi-neutralize` $> 0$, each repaired site
   forms its aligned RGB from repaired values, applies white balance, and
   measures the max-norm log2 chromaticity distance $d$ from the white-balanced
   clip tint ($c_k \cdot g_{\text{wb},k}$). Within $d < \text{setting}$, weight
   $1 - \operatorname{smoothstep}(d / \text{setting})$ pulls the sample toward
   neutral at the balanced RMS $\sqrt{(r^2 + g^2 + b^2)/3}$, scaled by the
   step-5 blend weight so unrepaired photosites never change.

## Tone dome (`--rhi-extrapolate`)

Where all three channels clip, $m$ levels off at the
lowest clip level. Setting `--rhi-extrapolate STOPS` $> 0$ continues the outward
slope of $\log_2 m$ upward into fully clipped cores (photosites clipped
themselves whose $m$ reaches threshold times the lowest channel clip):

$$u = H[u_{\text{ring}}] + H\!\left[\frac{s}{\tau}\right] \cdot \tau$$

Here $\tau$ is the torsion function of the core ($-\nabla^2 \tau = 1$, zero on
the one-pixel boundary ring), $H[\cdot]$ is harmonic interpolation from the
ring, and $s$ is the outward slope of $\log_2 m$ over the two pixels outside
the ring. On a circular disc this reproduces the biharmonic profile
$a + b r^2$. Any core whose peak exceeds `STOPS` above clip scales down as a
whole so its peak equals `STOPS` smoothly with no flat cap. The dome multiplies
$m$ only during final prediction, leaving the graph, guide, and donors
unchanged.

## Windowed assembly and GPU solver

A parallel scan of the mosaic finds the smallest rectangle containing
the clipped samples in each channel. A second pass marks tiles containing
clipped samples and adds a one-tile border. Each tile spans 32 photosites
per side. Only the marked tiles need classification and `MINRGB` values.
This limits temporary storage when small lights are scattered across a frame.

Connected components are found by a parallel lock-free union-find ordered by
each component's first scan-order candidate, making vertex numbering independent
of CPU thread count. The generic `laplacian` module stores every multigrid level
in a flat structure-of-arrays layout shared directly by CPU and Vulkan. Vulkan
records all PCG stages in a single compute pass and one submission per colour
field, fusing reductions into the residual, final smoothing, and $A p$ kernels.
The three colour fields are independent so assembling one field overlaps solving
the previous one.

## Spatial clipping plateau estimator

On Bayer images, `spatial-plateau-v1` checks whether each channel saturates
above the white level in the metadata. The detector scans the active area
and uses a `128 KiB` histogram. It applies the tests below before RHI runs.

- Samples all four Bayer phases every 8 photosites and checks 3×3 same-phase
  patches (flat when patch range $\le 0.003$ times declared reference).
- Searches candidates between `1.005` and `2.0` times the declared reference. A
  9-bin window in a 2048-bin histogram must hold at least `64` samples, `32`
  flat patches, at least half its samples supported by flat patches, at least
  `2%` of samples at or above the search floor, and at least four times the
  population of the 16-bin lower shoulder.
- Allows up to `25%` nearby compression overshoot within `0.03` times reference
  while capping flat samples above the cluster at `2%`.
- Requires both green phases to agree within `0.5%` (using the lower estimate).
  Dark images, unsupported plateaus, and disagreeing greens keep the declared
  references unchanged.

## X-Trans adaptations

Fujifilm's 6×6 tile has irregular same-colour neighbourhoods, requiring four
adaptations while keeping the rest of the RHI solver identical.

- `MINRGB` uses a normalized 3×3 tent average per colour (weights `1` centre,
  `1/2` axial, `1/4` diagonal), which equals Bayer aligned `MINRGB` on Bayer
  interiors.
- Red and blue connect to five same-colour neighbours within $\sqrt{5}$ (block
  partner at distance 2 plus four knight moves). Green connects to four greens
  within $\sqrt{2}$. Coordinates $(x/2, y/2)$ for R/B and $(x, y)$ for G map
  every edge onto a distinct king move across 8 Laplacian slots so 2×2 Galerkin
  coarsening stays symmetric positive definite.
- A tile-periodic notch filter removes up to $\pm 0.01$ stops of 6×6 sensor
  phase response from $\log_2 m$ (high-passed by a 13×13 mean and averaged over
  matching phases within $\pm 3$ tiles) to prevent a repeating six-pixel pattern
  in reconstructed skies.
- Each channel's blend ceiling ends at its measured saturation plateau (the 5%
  quantile of samples within `0.6%` of the trimmed channel maximum when supported
  above `0.98` times reference) so channels saturating below `1.0` receive full
  repair.

## Demosaiced RGB sources

For Blackmagic RAW, reduced-resolution ProRes RAW, Canon sRAW and linear
DNG, RHI operates on linear RGB pixels before white balance
(`highlight-stage=linear-rgb`). Each pixel uses $m = \min(R, G, B)$
and connects to its four horizontal and vertical neighbours in each channel.

If the decoder supplies saturation levels, RHI uses them directly. Otherwise,
`rgb-plateau-v1` searches the brightest 40% of each channel’s range for
the lowest flat region that indicates clipping. It leaves unclipped channels
unchanged.

## GainMatch equations

`-h gainmatch` removes the white-balance colour cast from clipped near-neutral
highlights on the CPU before demosaicing (or in place on RGB sources). Working
in samples normalized by each channel's clip reference with effective gains
$G_k = c_k \cdot g_{\text{wb},k}$, let `lead` be the channel with maximum $G_k$
(ties break to red, then green) and `ref` be green when red leads or red
otherwise:

1. Estimate the two missing channels at each mosaic photosite via in-bounds 3×3
   same-colour means (RGB sources use the pixel's own three channels).
2. Compute $w_k = \text{raw}_k \cdot G_k$,
   $\text{overshoot} = \max(0, w_{\text{lead}} - w_{\text{ref}})$, and
   $\text{ratio} = \text{overshoot} / (G_{\text{lead}} - G_{\text{ref}})$ (zero
   for equal gains).
3. Form repaired value
   $\max(0, w - \text{overshoot}\cdot e_{\text{lead}} + \text{ratio} \cdot \text{lift})$,
   where $\text{lift}_k = G_{\text{lead}} - G_k + (G_{\text{lead}} - G_{\text{ref}})\cdot e_{\text{lead},k}$.
   Clipped white maps to $G_{\text{lead}}$ in every channel.
4. Blend using
   $\operatorname{clamp}(\min \cdot \operatorname{smoothstep}(0.4, 1, \max) \cdot \operatorname{smoothstep}(0, 0.4, \min/\max))$
   on the unbalanced estimate, keeping only the photosite's own channel divided
   by its gain. Samples outside the mask remain bit-identical.
