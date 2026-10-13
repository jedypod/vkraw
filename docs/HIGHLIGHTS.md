# Minrest: minimum exposure restore

`--highlight minrest` is the default, based on the accepted **BayerSharedGreen_v1**
Nuke prototype. It runs on camera-space linear Bayer data before the demosaic
transfer, demosaicing and white balance. Only the measured scalar CFA is needed;
no sparse RGB conversion, WB pass, dilated mask or padded processing canvas.

1. Align the four Bayer phase lattices at each photosite. Integer positions need
   only direct samples, two-sample averages and four-sample averages. Average
   the two aligned greens, take `m=max(0,min(R,G,B))`, and freeze this MINRGB field.
   Borders clamp within each phase lattice, including odd dimensions.
2. In each color field, samples from zero through `0.96 * sensor_clipping[color]`
   with `m > 1e-6` are fixed donors, with ratio `q=raw/m`. Higher samples with
   usable MIN are unknowns. Negative samples and nonpositive MIN are absent
   graph vertices, not fabricated donors. Donor-free components remain raw.
3. Red/blue use two-pixel axial neighbors; both greens share diagonal neighbors
   on one quincunx. Guide `g=log2(1+m/0.1)` gives conductance
   `w=.02+.98*exp(-.5*((g_i-g_j)/.1)^2)`. Solve the fixed-donor weighted harmonic
   equation on compact unknowns only. No RGB guided filter is involved.
4. Use symmetric Galerkin multigrid-PCG, global contact-mean initialization per
   color field, two weighted-Jacobi sweeps before/after coarse correction, and an
   exact small terminal solve. Defaults: **8 iterations per color field**,
   normalized residual tolerance **0.0001**. Recompute true residuals and return
   the best finite iterate when capped; reaching the budget is not an error.
5. Predict `m*max(q,0)` and blend with the measured photosite via
   `smoothstep(.96*clip,clip,raw)`. Samples at/below the threshold remain
   bit-identical. No lower bound prevents a repaired value becoming lower than
   its measurement: that clamp suppressed useful detail in prototype testing.

For normalized clipping levels `[1,1,1]`, these are the exact captured Nuke
settings. Per-channel declared clipping levels are respected without scaling
MIN by WB gains or normalizing by the observed frame maximum. The method
cannot invent tone when every channel is saturated; it extends available color
and retains the accepted MIN-based tonality model.

## Budgets and backend

```sh
vkdemosaic frame.CR2                         # minrest, 8 steps, .0001
vkdemosaic frame.CR2 --highlight-iterations 24 --highlight-tolerance 0.00001
vkdemosaic frame.CR2 --backend cpu            # same model, f64 CPU solve
vkdemosaic frame.CR2 -h blend                 # previous ART behavior
```

Library callers set `DevelopOptions.highlight_settings` (`minrest::Settings`).
The registered method is `highlight::MINREST`. Budgets are the only exposed
minrest controls; median, dilation, donor rejection, interior attraction and
independent-green paths are intentionally absent.

CPU prepares each compact matrix/hierarchy once. Vulkan rounds those data to
f32, submits all PCG stages without iteration-by-iteration CPU readbacks, and
downloads the final scalar ratios once per field. Unknown-only guide caching
avoids a full-frame logarithm buffer. CPU fallback remains available for an
unavailable/limited device; strict Vulkan propagates device/resource failures.
Changing the iteration budget can affect both output and solve time; tighter
tolerance does not guarantee convergence within that budget or below GPU f32
precision. The documented .0001 default is unchanged.

This is global infill and must run before output crop or demosaic tiling.
The scheduler conservatively reserves 192 scratch bytes per original pixel,
covering compact graph/hierarchy and solve/upload work in the worst case. Actual
storage depends strongly on the number of clipped sites. No-clip frames avoid
MIN/graph allocation, but admission remains conservative; this larger reservation
can reduce frame concurrency under a fixed memory limit.

The per-frame `highlights` time includes MIN preparation, graph/hierarchy
assembly, CPU/GPU solve, transfers and CFA writeback. It is separate from
`demosaic` and `color`; totals include it once. ART's fused RGB operation has no
independent duration without adding another traversal, so its value is displayed
as `fused/bypass`. EXR metadata records `highlight=minrest`,
`highlight-stage=linear-bayer`, `highlight-iterations` and `highlight-tolerance`.
All CFA export modes bypass reconstruction.

## Validation and reference

Retained synthetic C++ fixtures cover every Bayer layout, odd/small borders,
texture, clipping and negative samples. CPU matches these and six full-frame
prototype camera captures; the six camera outputs were bit-for-bit identical
to accepted C++ CPU output. Actual-device tests cover 0/1/8/20 iterations and
all layouts. The six camera GPU captures differed by at most 2.47e-5 normalized
error from C++; fixed donors remain bit-identical. These are numerical port
checks, not new ground-truth reconstruction-quality claims.

On the local RTX 3060, a warmed complete IMG_9624 restore was approximately
0.65 s on Vulkan versus 1.12 s on CPU (32 CPU workers). Smaller cases gained
less; the sunset capture was .18 s GPU versus .16 s CPU. These are two-run
verification samples, not universal performance estimates. Source, retained
tests and comments explain why the capped multigrid model is preserved rather
than replaced with the rejected local-average/interior-bias experiments.

Original numerical model: weighted discrete Laplace/Dirichlet interpolation;
the MINRGB/Bayer adaptation and shared-green design are project experiments,
not a claimed reproduction of an external highlight-reconstruction paper.

# Highlight reconstruction

`--highlight blend` applies ART Blend after demosaicing, inverse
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
