# Optical corrections and hot pixels

Hot-pixel repair corrects isolated sensor defects. Lateral chromatic
aberration (CA) correction aligns the colour channels. Axial CA correction
reduces coloured halos caused by differences in focus. All three are
off by default.

## Hot and cold pixel repair

Use `--hot-pixels` if you see isolated bright or dark dots, especially
in long exposures. Before highlight reconstruction and demosaicing, vkraw
limits each suspect value to the range estimated from nearby samples.
Check small stars and pinpoint reflections at 100%. The filter can
mistake them for defective pixels and dim them.

- `--hot-pixel-threshold VALUE` sets the detection threshold in square-root
  normalized sensor values (default `0.02`, where white is `1.0`). Lower values
  repair more sites and risk softening fine points. Higher values are more
  conservative.
- `--hot-pixel-color-difference true|false` (default `true`) widens red and
  blue bounds using neighbouring green gradients so genuine small coloured
  features survive repair. Set `false` to use same-colour neighbours only when
  defects in adjacent planes hide cold photosites from the green guide.

```sh
vkraw frame.DNG --hot-pixels --hot-pixel-threshold 0.02 -o cleaned.exr
```

Hot-pixel repair runs on the CPU on both Bayer and X-Trans mosaics, applies to
normalized `--cfa` exports (levels 2 to 4), and skips images decoded
as RGB. See [Axial CA and hot-pixel internals](../internals/optical-internals.md)
for neighbour geometry and X-Trans rules.

## Lateral chromatic aberration

Lateral chromatic aberration occurs when a lens images red, green, and blue at
slightly different magnifications, producing opposite colour fringes toward the
frame corners along radial lines from the optical centre.

`--lateral-ca [MODE]` measures how far red and blue sit from green along lines
to the image centre, fits a radial Brown-style polynomial plus translation
(`k0 k1 k2 tx ty` per channel), and resamples red and blue to align with green.
Green is the reference and never moves.

| `--lateral-ca` mode | Behaviour |
| --- | --- |
| `off` (default) | Disables lateral CA correction |
| `auto` | Measures and corrects every frame independently (also used for bare `--lateral-ca`) |
| `sequence` | Measures the first frame of each clip or image sequence and applies the same correction to every frame to avoid flicker |
| `fixed` | Applies the ten correction coefficients supplied by `--lateral-ca-model` to every frame |

On Bayer mosaics, vkraw corrects lateral CA before axial CA, highlight
reconstruction and demosaicing. This means `--cfa` exports include the
correction. Before highlight reconstruction, vkraw shifts clipped regions
as a whole to avoid ringing in the neighbouring samples used for repair.
If you turn off both highlight reconstruction and axial CA, the GPU can
correct lateral CA as part of demosaicing.

On X-Trans and RGB sources, vkraw corrects lateral CA between the lowpass
and sharpening passes. It resamples only the low frequencies because fine
detail already follows the green channel.

Use `--lateral-ca-solve` to measure the correction once without writing an
image. Save the result to reuse it on footage from the same lens.

```sh
vkraw chart.DNG --lateral-ca-solve > lens_solve.txt
vkraw 'shoot/*.DNG' -o renders --lateral-ca fixed --lateral-ca-model @lens_solve.txt
```

With **Correct lateral CA** enabled, vkraw measures the correction on the
first frame of each sequence. To use a different frame, open it in the
viewer and click **Solve current frame**. The correction applies to the
whole clip. **Copy solve** copies the `--lateral-ca fixed` and
`--lateral-ca-model` arguments for use on the command line.

[Save the project](../usage/projects.md#what-a-project-contains) to keep
the measured correction with its sequence. An automatic measurement alone
does not mark the project as modified.

## Axial chromatic aberration

Axial (longitudinal) chromatic aberration occurs when a lens focuses different
wavelengths at different depths, leaving purple or green halos on high-contrast
edges and bokeh transitions anywhere in the frame.

`--axial-ca` removes these halos in both colour and luminance and restores the
softer channel's edge width to match green. On Bayer mosaics it runs on the
half-resolution red and blue planes before highlight reconstruction (on GPU or
CPU) so RHI fills clipped areas from defringed donors. On X-Trans and RGB
sources it runs on the CPU after demosaicing.

![Spill reduces excess colour on the dark side. Transfer also restores the bright side.](../assets/axial-edge.svg)

This synthetic neutral edge has softer red and blue channels than green.
The plots show scene-linear RGB values across the edge with correction off
and with each axial CA mode at the default radius.

Four pixels left of centre, spill alone reduces red from 0.114 to 0.030.
Four pixels to the right, red stays near 0.667 with spill alone. Adding
transfer raises it to 0.739, closer to green at 0.776. Check nearby coloured
detail for unwanted desaturation when choosing a mode.

| Option | Default | Effect |
| --- | --- | --- |
| `--axial-ca` | off | Enables axial chromatic aberration correction |
| `--axial-ca-radius PX` | `4` | Half-width of the widest halo to correct (`1` to `16` px). Values from `3` to `6` cover most lenses. Larger radii reach wider bokeh fringes but begin mixing fine coloured detail |
| `--axial-ca-mode` | `both` | `transfer` rewrites red and blue near edges as a locally affine function of green. `spill` lowers positive red/blue edge spill in dense foliage or beside clipped highlights. `both` runs `transfer` followed by `spill` |
| `--axial-ca-sharp-gate` | off (Bayer), always on (X-Trans/RGB) | Corrects a channel only where it is measurably softer than green, protecting fine coloured detail at the cost of missing fringes on very fine edges |

```sh
vkraw backlit.DNG --axial-ca --axial-ca-radius 5 -o defringed.exr
vkraw foliage.DNG --axial-ca --axial-ca-mode spill -o defringed_spill.exr
```

See [Axial CA and hot-pixel internals](../internals/optical-internals.md) for
the coarse-scale guided-filter transfer and morphological spill-removal model.
