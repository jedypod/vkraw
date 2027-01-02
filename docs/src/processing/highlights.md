# Highlight reconstruction and RHI

Highlight reconstruction estimates sensor values lost to clipping. By default,
vkraw uses Ratio Harmonic Infill (RHI) before demosaicing.

## Why clipped highlights change colour

Many sensors record a stronger signal in green than in red or blue. White
balance compensates by boosting red and blue. If green clips first, the
recorded ratios between channels change. Even when all three channels clip
at the same value, applying those gains can turn a white highlight magenta.

Demosaicing can spread the colour error to neighbouring pixels, leaving a
jagged fringe around the highlight. Reconstructing the clipped samples
first helps preserve colour along the edge.

![Gain match makes the clipped centre neutral while RHI retains a warm channel ratio](../assets/lamp.svg)

The plots show scene-linear RGB values sampled along a horizontal line
through a synthetic warm light source. Green clips first, then red and
finally blue. Until blue clips, it still records changes in brightness.
Where all three channels clip, RHI has to rely on surrounding pixels.
Gain match makes the centre neutral. RHI estimates its colour from the rim.

On a coloured lamp, check that the transition into the core keeps the
lamp's hue. On a white reflection, look for colour leaking from a nearby
surface. Lower the viewer exposure until you can see differences
between the channels in the brightest areas.

## How RHI works

Ratio Harmonic Infill (`-h rhi`) separates luminance structure from colour
ratios on the linear Bayer or X-Trans mosaic before the demosaic transfer.

1. **Aligned `MINRGB` field.** At every photosite, RHI aligns the four Bayer
   phase lattices (or computes a normalized 3×3 tent on X-Trans), averages the
   two greens, and freezes $m = \max(0, \min(R, G, B))$. Because `MINRGB` tracks
   the lowest (least-clipped) channel, it preserves spatial luminance structure
   where one or two channels have saturated.
2. **Donors and unknowns.** In each colour field, photosites at or below
   `--rhi-threshold` times their estimated channel clip (default `0.95`) with
   $m > 10^{-6}$ become fixed donors carrying their measured colour ratio
   $q = \text{raw} / m$. The solver estimates the ratios for brighter samples
   and leaves the donor values unchanged.
3. **Compact colour-field graphs.** The solver works only on samples with unknown
   ratios and the donors next to them. Red and blue connect to their four same-colour
   axial neighbours two pixels away. Both Bayer green phases (`Gr` and `Gb`)
   share one diagonal quincunx lattice so the two greens never diverge inside a
   highlight.
4. **Edge-guided harmonic solve.** Each edge between neighbouring vertices $i$
   and $j$ gets conductance based on how much the log `MINRGB` guide
   $g = \log_2(1 + m / 0.1)$ changes across the edge:

   $$w_{ij} = 0.003 + 0.997 \exp\!\left(-\frac{1}{2}\left(\frac{g_i - g_j}{\sigma}\right)^2\right)$$

   Here $g_i$ and $g_j$ are guide levels in approximate stops of `MINRGB`,
   $\sigma$ is `--rhi-color-spread` (default `0.1` stops), and `0.003` is the
   minimum conductance between neighbouring samples.
   Small clipped regions ($\le 256$ unknowns) are solved exactly with dense
   double-precision Cholesky. Larger regions start at each region's own donor
   mean and run a symmetric Galerkin multigrid-PCG solver on the CPU or GPU.
5. **Smoothstep blend.** Each unknown predicts $m \cdot \max(q, 0)$ and blends
   smoothly from the measured photosite at `threshold * clip` to the full
   prediction at `clip`.

<figure>
  <img src="../assets/rhi-lattice.svg" alt="RHI axial red/blue graph and shared diagonal quincunx green lattice">
  <figcaption>Compact RHI graphs on a Bayer mosaic: 2-pixel axial neighbours for red and blue (left) and the shared diagonal quincunx lattice for both green phases (right).</figcaption>
</figure>

<figure>
  <img src="../assets/rhi-conductance.svg" alt="RHI edge conductance and smoothstep repair blend curves">
  <figcaption>Edge conductance versus guide step for four `--rhi-color-spread` values (left) and the smoothstep repair blend weight (right).</figcaption>
</figure>

## RHI controls

Start with the defaults. If you see a colour cast, a flat centre or colour
bleeding across an edge, use the table to choose which setting to adjust.

| Option | Default | Effect and when to adjust |
| --- | --- | --- |
| `--rhi-threshold` | `0.95` | Fraction of each channel's clip above which photosites are repaired (`0.5` to `1.0`). Lower to `0.8` or `0.85` when sensor non-linearity turns highlights pale or pink before reaching full clip |
| `--rhi-extrapolate` | `0` (off) | Limits how many stops the estimated brightness can rise above clipping. Try this on a light source with a flat white centre |
| `--rhi-color-spread` | `0.1` | Controls how far colour spreads across changes in brightness. Try `0.2` if colour fades too early in a smooth gradient. Reduce it if colour crosses a sharp edge |
| `--rhi-neutralize` | `0` (off) | Pulls repaired colours near the white-balanced clip tint toward neutral (`0.5` to `1.0` removes stubborn magenta bleed from purple fringing or noisy donors, but also neutralizes genuinely magenta clipped light) |
| `--rhi-prevent-descent` | `false` | Clamps repaired samples at or above the measured photosite value. Enable to stop darkening on sharp clipped colour edges. Leave off on smooth skies around the sun to avoid a flat ring at the clip level |
| `--rhi-iterations` | `10` | Maximum multigrid-PCG iterations per colour field (`0` returns the per-region donor mean) |
| `--rhi-tolerance` | `0.001` | Normalized residual at which the solver stops early. Lower (for example `0.00001` with `--rhi-iterations 24`) for tighter convergence on huge clipped areas |

![Extrapolation gives the clipped centre a rounded profile above the plateau](../assets/dome.svg)

For the same light, the default leaves a flat centre. Allowing two stops
of extrapolation raises the centre green value from 2.32 to 4.77.
The curve estimates a plausible shape. Texture lost to clipping remains
unknown.

```sh
vkraw sunset.CR2 -o sunset.exr
vkraw sunset.CR2 --rhi-threshold 0.85 --rhi-extrapolate 2 -o sunset_dome.exr
vkraw neon.DNG --rhi-prevent-descent true --rhi-color-spread 0.05 -o neon.exr
vkraw sky.NEF --rhi-neutralize 0.7 -o sky_neutral.exr
```

## Automatic clipping plateau estimation

Some sensors saturate above the white level recorded in the metadata.
For example, several Canon cameras clip near `1.016` after normalization.
Before RHI runs, vkraw looks for regions of nearly constant brightness
in the active image. It raises the estimated clipping level only when
enough nearby samples support the higher value.

On X-Trans images, RHI filters `MINRGB` to suppress the repeating 6×6
pattern that can appear in reconstructed skies. Each channel reaches
full correction at its measured saturation level.

For images decoded as RGB, RHI uses the four horizontal and vertical
neighbours of each pixel. It uses the decoder’s clipping levels when
available and estimates them from the image otherwise. See
[RHI solver and clipping estimator](../internals/rhi.md) for the complete math
and GPU solver design.

## Alternative highlight methods

Use `--highlight` to choose how vkraw treats clipped samples.

- Use `-h gainmatch` when you want fast, neutral white-point recovery on clipped
  highlights without solving a global colour-ratio field. `gainmatch` runs on
  the CPU before demosaicing (or in place on RGB sources), lifting non-leading
  channels in bright near-neutral regions toward the lead channel's gain so
  clipped white renders neutral instead of magenta. It cannot recover saturated
  colour inside a clipped region.
- Use `-h off` when you want raw sensor clipping preserved untouched for
  calibration checks, reference comparisons, or external highlight tools.
