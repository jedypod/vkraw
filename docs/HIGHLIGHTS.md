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
   `w=edge_floor+(1-edge_floor)*exp(-.5*((g_i-g_j)/.1)^2)`. Solve the fixed-donor weighted harmonic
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

The production edge floor defaults to **0.01**, as requested after testing;
the captured Nuke reference uses 0.02. Set `--highlight-edge-floor 0.02` to
compare with those original settings. Per-channel reconstruction clipping levels are respected without scaling
MIN by WB gains or normalizing by the observed frame maximum. The method
cannot invent tone when every channel is saturated; it extends available color
and retains the accepted MIN-based tonality model.

## Spatial clipping references

Before reconstruction, development estimates upper clipping plateaus from the
normalized, linear CFA inside the active sensor area. This changes only the
references passed to highlight methods. Normalization, measured samples,
white balance and CFA exports retain their existing behavior. `--highlight off`
and `--cfa` skip the estimator.

The conservative v1 detector only **raises** normalization-derived references.
It samples all four Bayer phases every eight sensor pixels and checks 3x3
same-phase neighborhoods (a five-pixel sensor footprint). Candidate samples
must lie between 1.02 and 2 times their declared reference. A nine-bin window
in each 2048-bin histogram must contain at least 64 samples and 32 spatially
flat patches, with at least half its samples supported by flat patches. A
patch is flat when its range is at most 0.003 times the declared reference.
The cluster must dominate the nearby lower shoulder, with at least four
shoulder samples and 32 samples below the candidate search range.
The cluster must also contain at least 2% of samples in/above the search range
and at least four times the nearby shoulder population.

Nearby compression overshoots may contain up to 25% of the cluster's sample
count within about 0.03 times the declared reference above its histogram
window. Spatially flat samples above the cluster and more distant samples
must each remain at or below 2% of the corresponding cluster support. This
keeps isolated compression overshoots from determining the reference while
rejecting substantial evidence of higher scene values. Both green phases must
independently agree within 0.5%; the lower estimate supplies shared green.
Red and blue fall back independently when evidence is insufficient.

Dark images, unsupported/small plateaus, disagreeing greens and uniformly flat
images without a lower shoulder keep the original references exactly. V1 does
not detect clipping below the declared reference, very small highlights,
wide/noisy plateaus, or references outside its search interval. It is a scene
estimate, not an absolute sensor calibration: a spatially uniform bright
surface above incorrect metadata can remain ambiguous.

The detector needs a fixed 128 KiB histogram buffer and no full-resolution
mask, sorting, connected-component map or GPU readback. The scheduler prepares
it once before measuring minrest scratch and reuses those exact references
for reconstruction. Analysis time is included in the `highlights` timer;
fused RGB reconstruction remains included in `color` time.

EXR metadata keeps `sensor-clipping` for normalization-derived references and
records `highlight-clipping`, `highlight-clipping-source` (R G B),
`highlight-clipping-estimator=spatial-plateau-v1` and
`highlight-clipping-phase-evidence` separately. Phase evidence is in uncropped
sensor-coordinate order (0,0), (1,0), (0,1), (1,1); crop/orientation do not alter
the analysis. Timing is excluded from EXR metadata to keep it reproducible.

## Budgets and backend

```sh
vkdemosaic frame.CR2                         # minrest, 8 steps, .0001
vkdemosaic frame.CR2 --highlight-iterations 24 --highlight-tolerance 0.00001
vkdemosaic frame.CR2 --highlight-edge-floor 0.02
vkdemosaic frame.CR2 --backend cpu            # same model, float32 CPU solve
vkdemosaic frame.CR2 -h blend                 # previous ART behavior
```

Library callers set `DevelopOptions.highlight` to
`Arc::new(Minrest { settings })` (`minrest::Settings`); `highlight::lookup`
returns registered methods with default settings. Methods record their own
settings in EXR metadata. Iteration cap, tolerance and minimum edge
conductance are exposed minrest controls; median, dilation, donor rejection,
interior attraction and independent-green paths are intentionally absent.

MIN preparation, guides, compact matrices, hierarchy, CPU PCG and Vulkan PCG
all use **float32**; only the global contact mean accumulates in f64. The
tolerance option is parsed as f64, validated for float32 representability and
converted once; it does not select processing precision.

One parallel CFA pass finds each color's clipped extent. MIN and field
classification run only inside that rectangle grown by the two-pixel lattice
reach: no repair vertex or donor contact exists outside it, so this is exactly
the full-frame result without the marking cost of the rejected sparse support
evaluation. Interior MIN sites skip lattice clamps but keep the same operand
order. Rows classify in parallel; component discovery stays sequential so
vertex numbering is unchanged. Edge weights are evaluated per row in parallel
(both ends of an edge compute identical values), and the Galerkin hierarchy
uses a dense coarse-cell lookup with per-row parallel accumulation in fine
order. Pre-smoothing starts from zero, so its first sweep needs no product.

The solver is the generic `laplacian` module: every level shares one flat,
globally indexed structure-of-arrays layout, which the CPU solver uses
directly and Vulkan uploads unchanged (right-hand side only; the device seeds
the iterate). CPU vector operations are parallel; dot products use fixed
float32 chunks, so results do not depend on worker count. Vulkan records all
PCG stages in one compute pass and one submission, fuses its reductions into
the residual, final smoothing and `A p` kernels, and downloads the final
ratios once per field. Its buffers are pooled across solves and counted as
retained device storage; a retained demosaic workspace is released only when
the solve would not otherwise fit. The three color fields are independent:
one field's solve overlaps the next field's assembly. CPU fallback remains
available for an unavailable/limited device; strict Vulkan propagates
device/resource failures.
Changing the iteration budget can affect both output and solve time; tighter
tolerance does not guarantee convergence within that budget or below GPU f32
precision. The documented .0001 default is unchanged.

This is global infill and must run before output crop or demosaic tiling.
Known-size frames initially reserve decoder/demosaic/codec storage. After decoding,
the scheduler scans the original CFA for samples above the repair threshold and
bounds the compact graph at every aggregate level using their counts and spatial
extent. It then resizes the existing lease **before** any MIN/graph allocation,
waiting for earlier processing/encoding frames to finish if necessary. The CFA
remains covered while waiting. Unknown-size decodes retain exclusive admission.
The bound includes windowed MIN/index storage, container capacity growth, graph
assembly, the coarse-cell lookup, solver work and upload staging; because one
solve overlaps the next assembly, the two largest fields are charged. Unclipped frames need no reconstruction scratch. Public
size-only `scheduling::estimate` retains its conservative 192-byte-per-pixel
allowance because it has no CFA samples; live minrest admission uses the decoded
bound. Neither host nor GPU memory limits are disabled by this refinement.

The per-frame `highlights` time includes MIN preparation, graph/hierarchy
assembly, CPU/GPU solve, transfers and CFA writeback. It is separate from
`demosaic` and `color`; totals include it once. ART's fused RGB operation has no
independent duration without adding another traversal, so its value is displayed
as `fused/bypass`. EXR metadata records `highlight=minrest`,
`highlight-stage=linear-bayer`, `highlight-iterations`, `highlight-tolerance` and `highlight-edge-floor`.
All CFA export modes bypass reconstruction.

## Validation and reference

Retained synthetic C++ fixtures cover every Bayer layout, odd/small borders,
texture, clipping and negative samples. The initial float64 CPU port matched six full-frame prototype captures bit for
bit. The float32 CPU revision uses numerical tolerances against this retained
reference; it no longer promises bit-for-bit float64 parity. Actual-device tests cover 0/1/8/20 iterations and
all layouts. The six camera GPU captures differed by at most 2.47e-5 normalized
error from C++; fixed donors remain bit-identical. These are numerical port
checks, not new ground-truth reconstruction-quality claims.

On the local RTX 3060 (32 CPU workers, a busy host), the warmed 20 MP signature
restore fell from 0.76 s to 0.37 s on Vulkan and from 1.26 s to 0.44 s on CPU
after the windowed/parallel preparation and solver changes; the sunset capture
fell from 0.21 s to 0.04 s (Vulkan) and 0.22 s to 0.09 s (CPU). Every default
camera solve used all eight iterations. These are two-run verification
samples, not universal performance estimates. Source, retained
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

## GainMatch

`--highlight gainmatch` removes the white-balance cast from clipped highlights
on the linear Bayer image, before the demosaic transfer and demosaicing. It is
the accepted GainMatchCFA Nuke prototype. Minrest remains the default.

White balance turns a clipped neutral into the colour of the gains: the
channel with the largest effective gain (the *lead*, `sensor clipping * gain`;
ties prefer red, then green) overshoots. Work in samples normalized by each
channel's clipping reference, with effective gains `G = clipping * gains`:

1. At each photosite, estimate the two missing colours as the mean of that
   colour's sites in the in-bounds 3x3 window (bilinear); keep the measured
   value for the photosite's own colour.
2. The reference channel is green when red leads, otherwise red. With
   `wb = raw * G`, `overshoot = max(0, wb[lead] - wb[reference])` and
   `ratio = overshoot / (G[lead] - G[reference])` (zero for equal gains).
3. Repair `max(0, wb - overshoot*[lead] + ratio*lift)`, where
   `lift = G[lead] - G + (G[lead] - G[reference])*[lead]`. The lead channel is
   unchanged; the others rise toward the lead gain. Clipped white becomes
   `G[lead]` in every channel.
4. Blend by `clamp(min * smoothstep(lum, 1, max) * smoothstep(0, chroma, min/max))`
   of the unbalanced estimate, so only bright, near-neutral photosites change.
   Both thresholds default to **0.4** and are not yet command-line options.

Each photosite keeps only its own channel and is divided by its gain to return
to camera space. Samples with zero mask, including dark, negative and
saturated-colour samples, remain bit-identical. The regular demosaic transfer,
demosaic, inverse transfer, white balance and output-gamut stages follow; RGB
reconstruction is bypassed. EXR metadata records `highlight=gainmatch`,
`highlight-stage=linear-bayer` and both thresholds. Bayer export bypasses it.

Repairing before demosaicing keeps the demosaicer from interpolating across
inconsistent clipped channels, which leaves green/cyan photosites and yellow
fringes on fine clip edges that an RGB-stage repair rejects as chromatic.
Where the 3x3 window straddles a clip edge, a faint warm fringe can remain.
GainMatch cannot recover the original colour of a fully saturated region: it
renders it as the white point at the lead channel's level. CPU only, parallel
by row, four bytes of scratch per sensor pixel (one output mosaic).

## Batch completion report

The CLI prints encoded, failed and skipped counts; elapsed wall time and wall
seconds per encoded frame; average summed processing, encoding and highlight
work per successful frame; peak host memory **reservation** versus its budget;
and peak frames in flight. Reservations are admission estimates, not measured
RSS or GPU usage. Stage work can overlap across frames, so it differs from wall
throughput. Failed input paths and full error chains are repeated together at
the end, and any failures still produce a nonzero exit status. Tiling is silent.
