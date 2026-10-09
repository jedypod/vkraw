# Highlight reconstruction

`--highlight blend` (default) applies ART Blend after demosaicing, inverse
demosaic transfer and white balance. `--highlight off` disables reconstruction.
`--highlight opposed` applies darktable's normal RAW **inpaint opposed** method
to the full linear Bayer image, before either CPU or Vulkan demosaicing:

```sh
vkdemosaic frame.DNG --highlight opposed -o frame.exr
```

Opposed uses the selected white-balance gains for estimation. Each channel clips
at `0.987 * (sensor clipping * gain)`, preserving darktable's threshold margin.
For each clipped photosite, it averages each color in the original local 3x3
neighborhood, takes cube roots, averages the two opposing channels and cubes
the result. A global per-channel chrominance offset comes from unclipped samples
above 20% of their threshold near clipped areas. Coarse 3x3-cell masks use
darktable's radius-three dilation footprint (the four outer corners excluded),
with the original undilated border. More than 100 qualifying photosites are
required for a nonzero channel offset. The reconstructed value is at least the
original value.

Only repaired samples are divided by their gain to return to camera space.
Unclipped samples, including negative values and signed zero, remain bit-identical.
The regular demosaic transfer, demosaic, inverse transfer, white balance and
output-gamut stages follow. RGB reconstruction is bypassed for this method.
EXR metadata records `highlight=opposed` and `highlight-stage=linear-bayer`.
Bayer export continues to bypass reconstruction.

This is the supplied darktable 5.6.2 CPU high-quality Bayer implementation,
ported from `src/iop/hlreconstruct/opposed.c` and
`segbased.c::_calc_refavg`. It preserves the reference stencil's half-open bounds,
including omission of the final sensor row/column from neighborhood means.
Three integration differences are intentional:

- Coarse masks use ceiling dimensions and include partial edge cells. Upstream's
  floor stride aliases cells for some odd sizes and omits the last coarse row
  and column. Unsigned border guards are replaced with safe comparisons.
- Fixed-chunk FP64 chrominance accumulation replaces OpenMP FP32 reduction.
  It makes results independent of worker count. Per-sample estimation remains
  FP32, with a `5e-6 * max(1, abs(reference))` oracle tolerance.
- Darktable's D65/as-shot late-correction factor is one: this pipeline uses the
  selected gains directly and has no separate D65 white-balance stage or cache.

The retained C oracle includes the same mask safety changes, with the original
separate channel masks and FP32 statistics. Its 36 cases cover all four Bayer
patterns, small/odd/narrow dimensions, border clipping, threshold transitions,
HDR, negative samples and global chrominance. The initial measured maximum
absolute difference was `2.3841858e-7` across 23,992 photosites. The four
63x57 chrominance fixtures also match the unmodified upstream raw mask loops
exactly (14,364 photosites). The C oracle passes address/undefined-behavior
sanitizers; signed dilation pointer offsets replace upstream unsigned offsets.

The estimator runs once for the full sensor image, before demosaic tiling or
output cropping. Its global offset cannot be estimated independently per tile.
Scratch is reserved at four bytes per sensor pixel. Bit-packed channel masks
and fixed-chunk statistics are released before allocating a separate f32 output
mosaic; all references read the original input. No RGB-sized scratch is needed.
CPU execution is parallel; this change adds no Vulkan highlight shader.

This method raises clipped samples and keeps scene-linear values above one.
It cannot infer the original color when every channel is saturated, and global
chrominance can produce color casts under mixed illumination or unsuitable
white balance. Numerical reference parity does not establish superior image
quality; choose the method by inspecting your footage.

Source attribution and GPL-3.0-or-later notices are retained in the Rust module,
C oracle and [THIRD_PARTY.md](../THIRD_PARTY.md).
