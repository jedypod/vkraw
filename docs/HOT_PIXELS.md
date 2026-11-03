# Hot and cold pixel repair

Off by default. Enable with `--hot-pixels`; change the default threshold of
0.02 with `--hot-pixel-threshold 0.03`. This can be useful for older sensors
with hot pixels. Lower thresholds repair more sites and can remove fine detail.
Bayer and X-Trans sensors are supported; X-Trans uses its own neighbourhoods
([below](#x-trans)). The filter also repairs isolated cold pixels. Very small
stars, sharp glints and saturated coloured points can resemble defective
photosites.

**Use color difference** is enabled by default when repair is on. Disable it
in the GUI or with `--hot-pixel-color-difference false` to use only same-colour
neighbour bounds for red and blue. This can repair nearby cold photosites when
defects in other planes mislead the green guide. It can also remove genuine
small coloured features that the guide would preserve. Green repair is
unchanged. This option applies to Bayer and X-Trans, and to CPU and Vulkan
processing (both use the shared CPU sensor-cleanup pass).

This is the tested `HotPixel4_Guided` algorithm from the highlight-reconstruction
experiments (`experiments/hot-pixel/HotPixelFilter_v4.cpp`, `hot_pixel_v3.h`):

- Green uses the four nearest diagonals and four axial neighbours at distance 2.
- Red/blue use eight same-colour neighbours at distance 2. A colour-difference
  guide widens their bounds using nearby green gradients, preserving supported
  detail. The local R/G or B/G ratio is clamped to [0, 4].
- A pixel is hot when `sqrt(value) > sqrt(max(bound, 0)) + threshold`, and cold
  when the inverse lower-bound test passes. Repair clamps to the bound, without
  median smoothing. The implementation uses the prototype's squared tests.
- Border offsets that leave the image use the opposite neighbour across the
  current site, preserving CFA parity. Images smaller than 8x8 pass through.
- When the output is cropped (active area or camera default crop), only the
  active area is filtered and its edges are the borders above. The masked
  border is dark and discarded, so it must not set the lower bound of the
  active sites beside it; otherwise cold defects in the first two rows and
  columns survive. `--crop none` filters the whole decoded mosaic.

## X-Trans

The same test, threshold and clamp, over per-tile-phase tables built from the
frame's 6x6 layout (`crates/core/src/hot_pixels/xtrans.rs`). The Bayer
neighbourhoods do not carry over: an X-Trans red or blue photosite has one
same-colour site within distance 2, neighbourhoods are not point-symmetric, and
along one axis the nearest same-colour photosite is 6 away.

- Neighbours: red/blue use the same-colour sites within distance √5 (the 3x3
  block partner and four knight's moves); greens on a block corner use the six
  greens within distance 2; the green at a block centre its four diagonals.
  Every site also takes the nearest same-colour photosite on each side along 0,
  90, 45 and 135 degrees, within 3 steps, so a one-photosite line through it
  always reaches a neighbour. That gives 9 neighbours per red/blue site and 8 per
  green, all within a 7x7 window.
- Guide (red/blue candidates only): for each of the four directions, green at a
  site is interpolated from its nearest green on each side along that direction.
  With k = clamp(sum R_n / sum G_n, 0, 4), every neighbour predicts
  R_n + k (G_centre − G_n) along that one direction, and the bounds widen to all
  the predictions. Testing one direction at a time keeps exact one-photosite
  lines, bright or dark, unrepaired at every tile phase in every direction.
- Borders: an offset that leaves the image moves one tile (6) inwards, which
  keeps the tile phase and never reaches the site itself.

The method came from a port study (`demosaic-research/demosaic-dev/xtrans`).
On identical synthetic scenes the comparison with the Bayer filter is as follows.
It finds as many planted hot defects on smooth content. It removes less of
small white and blue spots, about the same of saturated red ones, and none of
grey one-photosite lines in any direction. It makes fewer false repairs in fine
texture. In return, it finds fewer cold defects inside fine texture, and 93% of
cold red/blue defects on smooth noisy content against 98%. A saturated
coloured line along an X-Trans axis can still lose part of its red or blue
peak, as a saturated coloured point can on either sensor. The Python reference
generates `crates/core/tests/data/hot-pixels-xtrans.csv` through
`crates/core/tests/reference/generate_hot_pixels_xtrans.py`.

## Pipeline

The scalar sensor plane carries the decoded CFA layout; there is no Nuke
channel routing or assumption about RGGB. Filtering reads the original samples
and writes one new plane, after normalization and before clipping analysis,
highlight reconstruction, white balance or demosaicing. Normalized CFA exports
include it when enabled. Raw CFA exports and already demosaiced sources bypass
it. Output metadata records the filter and threshold. Its time is included in
the sensor preparation/decode timing.

Rust runs rows in parallel and calculates the red/blue guide only when the
initial neighbour test flags a candidate. The prepass always runs on the CPU,
whatever the demosaic backend: clipping analysis needs the host plane
immediately afterwards, and on a 24.5 MP frame the CPU filter took about 32 ms
where a device pass with its upload and readback took about 350 ms. It fits
within the existing decoder peak. The X-Trans form runs each row as six stride-6
passes, one per tile column, so every pass has fixed neighbour offsets. On a
26 MP mosaic with about 2,000 repairs per megapixel, Bayer took 39 ms and
X-Trans 43 ms on all threads (320 ms and 410 ms on one).

## GUI integration

This feature branch is based on `dev`, which has no GUI. The ongoing GUI
checkout is deliberately untouched. Bind the GUI's enable checkbox and threshold
control to the shared processing API:

```rust
options.hot_pixels = enabled.then_some(vkraw_core::hot_pixels::Settings {
    threshold, // Settings::default().threshold is 0.02
});
```

Use `vkraw_core::hot_pixels::TOOLTIP` on the checkbox and
`vkraw_core::hot_pixels::THRESHOLD_TOOLTIP` on the numeric control. Disable the
threshold control while the checkbox is off; retain its value for re-enabling.
Validate settings with `Settings::validate()`. The neighbourhoods and the R/B
guide are fixed features of this method on both sensors, so they need no
additional GUI controls.

Defect, phase, border, line, threshold, reference, ordering and export checks
live in `crates/core/tests/hot_pixels.rs`.
