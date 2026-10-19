# Hot and cold pixel repair

Off by default. Enable with `--hot-pixels`; change the default threshold of
0.02 with `--hot-pixel-threshold 0.03`. This can be useful for older sensors
with hot pixels. Lower thresholds repair more sites and can remove fine detail.
The filter also repairs isolated cold pixels. Very small stars, sharp glints
and saturated coloured points can resemble defective photosites.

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

The scalar sensor plane carries the decoded Bayer layout; there is no Nuke
channel routing or assumption about RGGB. Filtering reads the original samples
and writes one new plane, after normalization and before clipping analysis,
highlight reconstruction, white balance or demosaicing. Normalized CFA exports
include it when enabled. Raw CFA exports and already demosaiced sources bypass
it. Output metadata records the filter and threshold. Its time is included in
the sensor preparation/decode timing.

Rust runs rows in parallel and calculates the red/blue guide only when the
initial neighbour test flags a candidate. Vulkan uses one compute pass, with
the same early rejection and no extra green-estimate plane. The prepass shares
the backend's serialization lock. When binding, dispatch or device-memory
limits prevent the prepass, CPU repair leaves the demosaic backend available.
Automatic backend selection uses CPU cleanup: clipping analysis needs the host
plane immediately afterwards, making a separate upload/readback costly. Explicit
`--backend gpu` uses the Vulkan prepass when it fits. The scheduler reserves the
transient prepass peak before preparing the sensor; CPU cleanup fits within the
existing decoder peak.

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
Validate settings with `Settings::validate()`. Quincunx green and the R/B guide
are fixed features of this method, so they need no additional GUI controls.

CPU defect, phase, border, threshold and export checks live in
`crates/core/tests/hot_pixels.rs`; actual device parity and memory-limit fallback
are tested in `crates/vulkan/src/hot_pixels.rs`. Set `VKRAW_REQUIRE_VULKAN=1`
when running device tests to require a Vulkan adapter rather than allow a skip.
