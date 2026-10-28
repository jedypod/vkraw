# RHI: Ratio Harmonic Infill

`--highlight rhi` (formerly `minrest`) is the default, based on the accepted **BayerSharedGreen_v1**
Nuke prototype. It runs on camera-space linear Bayer or X-Trans data before the
demosaic transfer, demosaicing and white balance. The steps below are the Bayer
model; [X-Trans](#x-trans) replaces only MIN, the graph and its lattice, and
adds a tile notch and a measured blend ceiling. Only the measured scalar CFA is
needed; no sparse RGB conversion, WB pass, dilated mask or padded processing canvas.
Sources stored demosaiced run the same model on the pixel grid; see
[Demosaiced sources](#demosaiced-sources).

1. Align the four Bayer phase lattices at each photosite. Integer positions need
   only direct samples, two-sample averages and four-sample averages. Average
   the two aligned greens, take `m=max(0,min(R,G,B))`, and freeze this MINRGB field.
   Borders clamp within each phase lattice, including odd dimensions.
2. In each color field, samples from zero through `threshold * sensor_clipping[color]`
   (`--rhi-threshold`, default **0.95**, range 0.5–1, capped at 0.99 times the
   colour's saturation level: its reference, or on X-Trans its measured
   plateau) with `m > 1e-6`
   are fixed donors, with ratio `q=raw/m`. Higher samples with
   usable MIN are unknowns. Negative samples and nonpositive MIN are absent
   graph vertices, not fabricated donors. Donor-free components remain raw.
3. Red/blue use two-pixel axial neighbors; both greens share diagonal neighbors
   on one quincunx. Guide `g=log2(1+m/0.1)` gives conductance
   `w=.003+(1-.003)*exp(-.5*((g_i-g_j)/sigma)^2)`, with colour spread
   `sigma` (`--rhi-color-spread`, default 0.1; `g` is roughly stops of MIN
   in highlights, so sigma is roughly the change in highlight level, in stops, that colour
   crosses freely). The 0.003 floor keeps every
   region that touches a donor solvable. Solve the fixed-donor weighted harmonic
   equation on compact unknowns only. No RGB guided filter is involved.
4. Connected clipped regions with at most **256** unknowns are solved exactly
   (dense double-precision Cholesky). The rest share one symmetric Galerkin
   multigrid-PCG per color field: each region **starts at the mean of its own
   donor contacts**, then two weighted-Jacobi sweeps before/after coarse
   correction and an exact small terminal solve. Defaults: **10 iterations per
   color field**, normalized residual tolerance **0.001**. Recompute true
   residuals and return the best finite iterate when capped; reaching the budget
   is not an error.
5. Predict `m*max(q,0)` and blend with the measured photosite via
   `raw + smoothstep(threshold*clip,clip,raw)*(prediction-raw)`. Samples
   at/below the threshold remain bit-identical. Prevent descent
   (`--rhi-prevent-descent`, default off; advanced) blends
   `max(prediction-raw,0)` instead, so a repaired sample is never lower than
   its measurement: a clipped sample only underestimates the scene. Without
   that bound, a prediction below the clip (MIN and ratio donors taken across
   a sharp color edge) can darken clip edges into a Bayer-aliased dashed line.
   With it, a prediction just below the clip in a smooth gradient holds a flat
   shelf at the clip, seen as a ring with a kink at each end: a harmonic ratio
   cannot follow a colour that keeps changing toward a light, and distant
   donors pull it lower (the sky around a setting sun). The shelf is the more
   common problem, so the bound is off by default.
6. Neutralize (`--rhi-neutralize`, default 0, off; advanced). A clip records
   raw white, which white balance turns into the gains' colour (magenta on
   most cameras); donors beside a clip often carry it too (clipped taps in
   their aligned colours, purple fringing), so the repair inherits it. After
   every colour field is repaired, each repaired photosite takes its aligned
   colours (step 1's tent, now repaired), white-balances them and compares
   their log2 chromaticity (mean removed) with the clip colour's
   (`sensor_clipping` times the gains). Within max-norm distance `d` of the
   setting, weight `s=1-smoothstep(d/setting)` moves the sample toward
   neutral at the balanced RMS, `sqrt((r^2+g^2+b^2)/3)`, scaled by its step-5
   blend weight, so unrepaired photosites never change. One local colour
   decides all three colours at a site; red and blue may come down. Two
   donor-side variants were rejected: raising donor ratios toward their
   brightest balanced colour brightened cores by about 0.6 stops and left
   hard-edged patches, and lowering toward the RMS turned clouds green,
   because each colour field has its own donors and the fields were
   neutralized by different amounts.

Step 4's start and exact regions change only where the iteration cap stops:
both converge to the same answer as the original model's single field-wide start. With one field-wide start, a frame
holding differently colored highlights started every region at a compromise
color, and 8 iterations did not fully correct it (a white lamp next to blue and
red ones stayed tinted). On five clipped camera frames, the mean distance of the
8-iteration result from a converged solve fell by up to 3x (tommytusberg1:
0.023 → 0.007 stops, maximum 0.72 → 0.09). Both are fixed; the original model
is no longer selectable. The default budget is 10 iterations with tolerance
0.001; the tolerance still stops earlier where it is met.

**Extrapolate** (`--rhi-extrapolate STOPS`, a tone dome; default 0, off). Where every channel
clipped, MIN itself is flat at the clip level and so is the reconstruction. The
dome continues log2 MIN's outward slope into such cores: `u = H[u_ring] + H[s/τ]·τ`,
with `τ` the torsion function of the core (`−∇²τ = 1`, zero on its one-pixel
ring), `H[·]` harmonic interpolation from the ring and `s` the slope of log2 MIN
over the two pixels outside the ring. On a disc this is the biharmonic solution
`a + b·r²`. Each core keeps this natural shape; a core whose dome would rise
higher than STOPS above the clip is scaled down as a whole so its peak is exactly
STOPS, so the dome stays smooth (no flat top). The rise multiplies MIN for the
prediction only; graph, guide and donors keep plain MIN, so colors are unchanged. A core is
a photosite whose MIN reaches the threshold times the lowest clipping level and which is
itself clipped. Its three Poisson/Laplace solves run on the same backend as the
fields, without the ratio solves' divergence guard. The dome invents tone: it
suits rounded light sources; on hard-edged flat lights it follows the Bayer-softened
edge of MIN.

The edge floor is fixed at **0.003** (it was a 0.01 setting; the captured Nuke
reference used 0.02). Per-channel reconstruction clipping levels are respected without scaling
MIN by WB gains or normalizing by the observed frame maximum. The method
cannot invent tone when every channel is saturated; it extends available color
and retains the accepted MIN-based tonality model.

## Spatial clipping references

Before reconstruction, development estimates upper clipping plateaus from the
normalized, linear CFA inside the active sensor area. This changes only the
references passed to highlight methods. Normalization, measured samples,
white balance and CFA exports retain their existing behavior. `--highlight off`
and `--cfa` skip the estimator, except that `--cfa --cfa-clip-normalize` runs it
to divide the export by the lowest estimated reference.

The conservative v1 detector only **raises** normalization-derived references.
It samples all four Bayer phases every eight sensor pixels and checks 3x3
same-phase neighborhoods (a five-pixel sensor footprint). Candidate samples
must lie between 1.005 and 2 times their declared reference: on 49 clipped
Bayer frames, sensors clip either exactly at the declared level (within 0.01%)
or at least 1.45% above it (several Canon bodies clip at about 1.016). A
nine-bin window in each 2048-bin histogram must contain at least 64 samples and
32 spatially flat patches, with at least half its samples supported by flat
patches. A patch is flat when its range is at most 0.003 times the declared
reference. The cluster must dominate the nearby lower shoulder, the 16 bins
below it (which may reach under 1.005, so a plateau near the floor is judged
like any other), with at least four shoulder samples and 32 samples below the
candidate search range.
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
it once before measuring RHI scratch and reuses those exact references
for reconstruction. Analysis time is included in the `highlights` timer.

EXR metadata keeps `sensor-clipping` for normalization-derived references and
records `highlight-clipping`, `highlight-clipping-source` (R G B),
`highlight-clipping-estimator=spatial-plateau-v1` and
`highlight-clipping-phase-evidence` separately. Phase evidence is in uncropped
frame-coordinate order (0,0), (1,0), (0,1), (1,1), after the orientation applied
at decode; crop does not alter the analysis. Timing is excluded from EXR metadata to keep it reproducible.

## Budgets and backend

```sh
vkraw frame.CR2                         # rhi, up to 10 steps, .001
vkraw frame.CR2 --rhi-iterations 24 --rhi-tolerance 0.00001
vkraw frame.CR2 --rhi-threshold 0.8   # repair from 80% of each clip
vkraw frame.CR2 --rhi-color-spread 0.2
vkraw frame.CR2 --rhi-extrapolate 2       # tone dome in fully clipped cores, peak at most 2 stops
vkraw frame.CR2 --backend cpu            # same model, float32 CPU solve
```

Library callers set `DevelopOptions.highlight` to
`Arc::new(Rhi { settings })` (`rhi::Settings`); `highlight::lookup`
returns registered methods with default settings. Methods record their own
settings in EXR metadata under the same names as their `--rhi-*` options
(`rhi-extrapolate`, `rhi-threshold`, `rhi-prevent-descent`,
`rhi-color-spread`, `rhi-neutralize`, `rhi-iterations`, `rhi-tolerance`).
Extrapolate, threshold, prevent descent, colour spread, neutralize, iteration
cap and tolerance are exposed RHI controls, in that order; extrapolate and threshold are shown by default, the rest are advanced.
The edge floor (0.003), per-region start and exact region size (256) are fixed. Median, dilation, donor rejection, interior attraction,
independent-green and edge-aware MIN paths are intentionally absent (edge-gated
MIN interpolation was prototyped and rejected after photographic testing).

MIN preparation, guides, compact matrices, hierarchy, CPU PCG and Vulkan PCG
all use **float32**; only the contact means accumulate in f64 and the exact
small-region solves run in f64. The
tolerance option is parsed as f64, validated for float32 representability and
converted once; it does not select processing precision.

One parallel CFA pass finds each color's clipped extent. A second pass over
that rectangle marks 32-photosite tiles holding a clipped sample, grown by one
tile. Field classification, and on Bayer also MIN, run only in those tiles
inside the rectangle grown by the two-pixel lattice reach: every repair
vertex, donor contact and dome sample lies within a tile of a clipped sample,
so this is exactly the full-frame result. Scattered lights no longer cost
their bounding rectangle. X-Trans MIN stays dense for its notch filter.
Interior MIN sites skip lattice clamps but keep the same operand order. Rows
classify in parallel; components are found by a parallel lock-free
union-find whose roots are each component's first candidate in scan order.
Vertices are numbered by component in that order, members in scan order, so
numbering does not depend on worker count. Edge weights are evaluated per row in parallel
(both ends of an edge compute identical values), and the Galerkin hierarchy
uses a dense coarse-cell lookup with per-row parallel accumulation in fine
order. Pre-smoothing starts from zero, so its first sweep needs no product.

The solver is the generic `laplacian` module: every level shares one flat,
globally indexed structure-of-arrays layout, which the CPU solver uses
directly and Vulkan uploads unchanged (the right-hand side, and the per-row
start when set; otherwise the device seeds the iterate). CPU vector operations are parallel; dot products use fixed
float32 chunks, so results do not depend on worker count. Vulkan records all
PCG stages in one compute pass and one submission, fuses its reductions into
the residual, final smoothing and `A p` kernels, and downloads the final
ratios once per field. X-Trans hierarchies upload four more neighbor slots per
row and use a second pipeline set whose row product reads them; Bayer solves
keep their shader and bindings. Its buffers are pooled across solves and counted as
retained device storage; a retained demosaic workspace is released only when
the solve would not otherwise fit, and a reusable pool is kept. The three color fields are independent:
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
solve overlaps the next assembly, the two largest fields are charged. Per-row
starts add 4 bytes per unknown, exact solves one `N²` double matrix per worker,
and the dome its own hierarchy over the clipped photosites plus a second
windowed MIN (it runs before the fields, so the larger of the two is charged).
Unclipped frames need no reconstruction scratch. Public
size-only `scheduling::estimate` retains its conservative 192-byte-per-pixel
allowance because it has no CFA samples; live RHI admission uses the decoded
bound. Neither host nor GPU memory limits are disabled by this refinement.

The per-frame `highlights` time includes MIN preparation, graph/hierarchy
assembly, CPU/GPU solve, transfers and CFA writeback. It is separate from
`demosaic` and `color`; totals include it once. Frames without a Bayer stage
show `fused/bypass`. EXR metadata records `highlight=rhi`,
`highlight-stage=linear-bayer` (`linear-xtrans`) and the `rhi-*` settings; X-Trans frames also record
`highlight-saturation`, the level each colour's blend ends at.
All CFA export modes bypass reconstruction.

## Validation and reference

The initial float64 CPU port matched six full-frame prototype captures bit for
bit, and the float32 revision matched retained synthetic C++ fixtures within
1e-4. Those fixtures froze the original model (field-wide start, no exact
regions, 0.02 edge floor) and were retired once its settings were removed.
Actual-device tests cover 0/1/8/20 iterations and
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

## X-Trans

The 6x6 Fujifilm tile (8 red, 20 green, 8 blue) has no aligned phase lattices,
and its same-colour neighbourhoods are irregular and not point-symmetric. The
model is otherwise Bayer's: frozen MIN, fixed-donor ratio solve, guide
conductance, exact small regions and capped multigrid-PCG, tone dome and the
blend (with optional prevent descent), with the same settings and defaults.

- **MIN.** Per colour, the normalized 3x3 tent average of that colour's
  samples (weights 1 at the site, 1/2 axial, 1/4 diagonal), then
  `max(0, min(R,G,B))`. On Bayer interiors this rule is exactly the aligned
  MIN above. Every X-Trans 3x3 window holds all three colours; borders drop
  outside taps and renormalize.
- **Graph.** Red/blue connect to the same-colour sites within sqrt(5): the
  block partner at distance 2 and four knight moves (degree 5; the offsets sum
  to zero). Green connects to the greens within sqrt(2): the 2x2 cluster and
  the diagonals (degree 4). X-Trans has one green class, so one green field
  already avoids separate-green disagreement. Conductance is unchanged (a 1/d²
  distance factor changed nothing measurable).
- **Lattice.** Coordinates (x/2, y/2) for red/blue and (x, y) for green are
  injective at every tile phase and orientation, and turn every edge into a
  distinct king move. The Laplacian rows then have eight slots, one per step
  direction; 2x2 aggregation keeps every coarse edge a king move (`|a/2 - b/2|
  <= 1` whenever `|a - b| <= 1`) and recomputes its slot, so the Galerkin
  hierarchy stays symmetric positive definite. A coarse edge sums up to four
  fine edges; both of its rows add them in the same (fine edge) order, so the
  coarse matrices are exactly symmetric. Both are checked when the
  layout's tables are built; a layout that fails is an error, not a silent
  fallback. Field indices are compact: per window row, each tile holds as many
  slots as the colour's busiest tile row (2 red, 4 green, 2 blue).
- **Tile notch.** X-Trans sites see irregular neighbourhoods, so equal light
  gives samples that differ by tile phase: in smooth unclipped areas, 0.010 to
  0.013 stops peak-to-peak between green phases on X-T1, X-T2 and X-T20, and
  0.011 between red phases on the X-T1 (Bayer G1/G2: 0.0025). MIN, which
  weights a site's own sample most, copied that 6x6 pattern into every
  repaired photosite (the ratio solve itself is smooth). In log2, MIN is
  high-passed by its 13x13 mean; each phase's high-pass is averaged over the
  same phase within ±3 tiles; the tile mean of that average is subtracted; the
  result, clamped to ±0.01 stops so that larger periodic content (scene
  texture) is kept, is divided out of MIN. MIN at or below 1e-6 (no vertex
  reads it) carries no weight in these means and is left unchanged. It runs only near samples above
  their threshold, the only places MIN is read, with its context taken from the
  whole frame, so its values do not depend on the window or other highlights.
- **Blend ceiling.** X-T1 frames saturate over a ~0.5% spread across and
  within phases, and blue below the normalization reference (about 0.984 to
  0.989). A blend ending at the reference left such samples part-way between
  measurement and prediction, phase by phase. Each colour's blend now ends at
  its measured plateau: the 5% quantile of the samples within 0.6% of the
  colour's maximum, when they hold at least half (and 64) of the samples above
  `0.96 * reference`, never above the reference and only from `0.98 * reference`
  up (a flat unclipped area just below the clip stays measured); otherwise
  the reference. The
  maximum skips the highest 1% of those samples, so hot pixels and a sparse
  tail above the plateau do not hide it. The plateau is a sensor property, so
  it is measured over this fixed band whatever the threshold; donors and
  unknowns are split, and the blend starts, at `threshold * reference`, but
  never above 0.99 times the plateau: a threshold at or above a plateau that
  sits under the reference would leave that colour unrepaired. The maximum and
  a histogram come from the same pass that finds the clipped extents; a capped
  threshold recounts the clipped samples.

Measured on six clipped X-T1/X-T2/X-T20 frames and a same-scene study (six
unclipped Bayer frames, clipped through both mosaics; `xtrans-rhi` research
notes):

- Same scenes: X-Trans repairs are as accurate as Bayer, mean error within
  0.015 stops per scene at about 2% clipping and within 0.03 stops at 10-66%.
  The notch and ceiling change the synthetic error by at most 0.0003 stops.
- Real frames: magenta casts become neutral (window frames, skies) or the
  scene colour (pink fabric where only green clipped, which GainMatch cannot
  restore). No 6-pixel pattern is visible at 8x. In CLDN4465's flat sky the
  developed tile-periodic luminance fell from 0.0167 stops (without notch and
  ceiling) to 0.0069; this camera's own unclipped smooth sky develops at
  0.0070, and G and B reach the highlights-off level (0.0047 vs 0.0042). The
  rest is unclipped red's own phase response through demosaicing.
- 16 iterations stay as close to a converged solve as on Bayer
  (mean 0.0004-0.004 stops); the default is now 10 iterations.
- Vulkan matches the CPU to 6e-5 relative on directional fields; measured
  samples below the threshold stay bit-identical.
- On the local RTX 3060 (32 CPU workers, a busy host), the highlights stage of
  the six 24-26 MP frames took 0.08-1.2 s on the CPU and 0.12-0.64 s with
  Vulkan (best of five). The notch costs about 40-50 ms on a 4-5 MP MIN
  window; the ceiling's histogram shares the clipped-extent pass.

Limits:

- The ceiling changes colour where a channel saturates below its reference:
  such samples now receive the full prediction instead of about 78% of it (on
  CLDN4465 the sky's blue). The rule was tuned on six frames; too few clipped
  samples, a spread cluster or more than 1% of them past 1.25 times the
  reference leave the reference.
- The notch removes at most 0.01 stops of genuine tile-periodic texture from
  MIN.
- The spatial clipping estimator reads Bayer phases; X-Trans frames use the
  normalization references for the donor threshold.
- Rows carry eight slots: hierarchy rows store 32 more bytes and assembly 80
  more per unknown than on Bayer. Admission charges these, the compact index
  and the notch's context buffers; measured peaks on the six frames stayed
  1.5-1.9x below the bound on one worker thread (Bayer frames 1.6-2.0x).

# Other methods

`--highlight off` disables reconstruction.

## GainMatch

`--highlight gainmatch` removes the white-balance cast from clipped highlights
on the linear Bayer or X-Trans image, before the demosaic transfer and
demosaicing. It is the accepted GainMatchCFA Nuke prototype. RHI remains the
default.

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
`highlight-stage=linear-bayer` (or `linear-xtrans`) and both thresholds. CFA
export bypasses it.

**X-Trans.** Every 3x3 window of the 6x6 X-Trans tile holds all three colours:
a green sees two red and two blue, red and blue see five green and three of the
other. So the same window means apply with no layout tables. They are less
centred than on Bayer: for 32 of the 36 tile phases (the greens that do not sit
at a block centre) the red and blue means lie half a photosite off the site,
which matters only on edges inside the mask. A frame-corner window can lack a
colour (a green 2x2 block); that photosite keeps its recorded value. The
spatial clipping estimator reads Bayer phases, so X-Trans frames use the
normalization references. On clipped X-T1/X-T2/X-T20 frames the magenta cast
became neutral with no tile pattern at 8x; the clip-edge fringe is the one the
frame has with highlights off.

Repairing before demosaicing keeps the demosaicer from interpolating across
inconsistent clipped channels, which leaves green/cyan photosites and yellow
fringes on fine clip edges that an RGB-stage repair rejects as chromatic.
Where the 3x3 window straddles a clip edge, a faint warm fringe can remain.
GainMatch cannot recover the original colour of a fully saturated region: it
renders it as the white point at the lead channel's level. CPU only, parallel
by row, four bytes of scratch per sensor pixel (one output mosaic).

**Sources stored demosaiced.** Canon sRAW/mRAW and linear DNGs carry RGB at
every pixel, so GainMatch repairs each pixel's three channels in place with no
window means and no scratch, in camera space before white balance
(`highlight-stage=linear-rgb`). It needs a clip in every channel; a frame with
an unclipped channel is left as recorded. See *Demosaiced sources* below.

# Demosaiced sources

Sources stored demosaiced do not clip at their declared white level. Canon
sRAW is demosaiced in camera, stored as subsampled YCbCr and converted back
with per-frame coefficients, so each combination of clipped sensor channels
lands on its own colour (a 60D: all three clipped at (0.79, 1.43, 0.81) of
white). Phone DNGs can clip at a fraction of white (a Galaxy S21 at 1/16: 12-bit
data under a 16-bit white level). Each frame's clips are measured instead
(`highlight-clipping-estimator=rgb-plateau-v1`): a channel clips at its lowest
plateau, a band holding most of the spatially flat pixels within 3% of its
level, in the top 40% of the channel. Samples vote only where the 0.3% flatness
tolerance spans four codes, or at the channel maximum, where 8- and 10-bit
sources clip. A channel without a plateau is unclipped and is not repaired.
`highlight-clipping` records the levels, `None` for unclipped channels.

Over 532 frames of a 60D sRAW sunset the levels stay within 0.02% wherever the
sun clips, and no plateau is found on unclipped frames. Limits: sRAW partial
clips around a full one (red and green clipped, blue not) are thin rings
spread over a few codes and are usually not found, so that channel clips at
the full clip's level; clipped features a few pixels wide are averaged below
the clip by sRAW's downscaling and cannot be found. Measurements:
`ai/benchmarks/rgb-clip-b0`.

**RHI** runs the CFA model on the pixel grid, in camera space before white
balance (`highlight-stage=linear-rgb`): MIN is `min(R,G,B)` of the pixel
itself, every pixel is a site of every colour, and each colour's graph links a
pixel to its four axial neighbours. Thresholds, the blend to each clip, exact
small regions, the capped multigrid solve, the dome, neutralize and prevent
descent are unchanged; a channel without a measured clip is not repaired, and
neutralizing needs all three clips (the clip colour). Admission measures the
graphs after decode, as for a mosaic. Bayer and X-Trans output is unchanged.

On the 60D sRAW sunset, RHI at its defaults turns the sun's core pink, where
GainMatch renders it neutral. The partial-clip ring around the core is not
detected (above), so its green, clipped at 1.18 of white below green's
threshold of 0.95 x 1.43, is taken as a donor and carries the clip's cast into
the core. Lowering `--rhi-threshold` to 0.8 flags the ring and fills the core
from the warm sky instead. Phone DNGs clip in every channel at once, where RHI
has no donor colour to restore and leaves them as recorded.

## Batch completion report

The CLI prints encoded, failed and skipped counts; elapsed wall time and wall
seconds per encoded frame; average summed processing, encoding and highlight
work per successful frame; peak host memory **reservation** versus its budget;
and peak frames in flight. Reservations are admission estimates, not measured
RSS or GPU usage. Stage work can overlap across frames, so it differs from wall
throughput. Failed input paths and full error chains are repeated together at
the end, and any failures still produce a nonzero exit status. Tiling is silent.
