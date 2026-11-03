# Axial chromatic aberration correction

Off by default. Enable with `--axial-ca`. `--axial-ca-radius` (default 4 px, up
to 16) is the half-width of the widest halo to correct; 3 to 6 covers most
lenses, larger values reach wider bokeh fringes but start to mix fine coloured
detail. Above 8 px a third, finer transfer stage runs ahead of the other two.
`--axial-ca-mode both|transfer|spill` (default `both`) picks the passes. The
edge transfer rewrites red and blue near edges as a locally affine function of
green, removing the halo in colour and luminance and giving the softer channel
the sharper edge, where one such relation describes the edge. The spill removal
only lowers red or blue where they bulge above the surrounding levels next to an
edge, never raises them, and works in dense texture and next to clipped
highlights where the transfer finds no fit. `both` runs the transfer and then
the spill removal. `--axial-ca-sharp-gate` corrects a channel only where it is
measurably softer than green (Bayer mosaic route; always on for demosaiced
sources), protecting coloured fine detail at the cost of fringes on edges too
fine for the measurement. In the GUI the same settings are in the Sensor group.
The applied settings are recorded in the `axial-ca` metadata key.

## The problem

A lens focuses each wavelength at a different depth, so the three colour
channels are the same scene seen through three different blur kernels. Where
one channel is blurrier than the others, a high-contrast edge gets a saturated
halo on one side (the blurrier channel's spill, purple or green on most lenses)
and the opposite colour on the other, with a luminance component: the spilled
light is light. The kernel widths vary across the field and with defocus, and
their order flips through the focal plane. Lateral aberration, a per-channel
magnification, is a different problem.

## The method

Inside a window that straddles an edge, in a log domain where a channel gain is
an offset, a blurry channel `C` is to first order a blurred affine function of a
sharper channel `S`: `C ≈ h ⊛ (a·S + b)`, `h` a normalised blur. Blur preserves
plateau values and the zeroth moment, so `a` and `b` are the same before and
after it. They are measured on versions of both channels blurred (in linear
light) well past the fringe width, where the difference between the channels'
own blurs no longer matters, and applied to `S` at full resolution:
`C' = a·S + b`. `C'` has `S`'s edge shape and `C`'s own levels on both sides.
The halo disappears in chroma and luminance at once, the blurrier channel's
edge is restored to the sharper one's width, and a coloured object keeps its
colour, since its level is in `b` (a coloured thin line keeps its zeroth moment
through `a`). The method has no notion of what colour a fringe is.

This is the local linear model of the guided filter (He, Sun & Tang, 2010)
with its coefficients estimated at a coarse scale, used as a closed-form
cross-channel prior (Heide et al. 2013; Sun, Peng & Heidrich 2017).

The correction is weighted per window by the fit's R², by the reference's
coarse-scale variation against what noise alone would give (flat regions are
never touched), by the reference being at least as sharp as the channel it
corrects (demosaiced route, or `--axial-ca-sharp-gate` on the mosaic route),
and by the window's share of unclipped samples. Clipped samples of either
channel take no part in the fit and are never rewritten, so an edge next to a
clipped sky is still corrected from the samples the window does have. Two
robust rounds exclude samples that a single affine relation cannot describe (a
differently coloured object sharing the window) and leave them alone. The
change's component at twice the fringe scale is removed in linear light, since
a blur mismatch moves no light across that scale: a region's colour is held
whatever the fit did. The removal is a gain, not an offset, so a dark pixel
next to a bright edge gives back its own share of the light and not the
edge's (as an offset it halved the blue of a branch thirty times darker than
the sky behind it, and the branch turned green). Two stages run, at half the radius and at the radius; a
third at a quarter of it above 8 px.

## Spill removal

The transfer needs a window that one affine relation describes. Leaves
interleaved with sky, or a dark branch inside a clipped sky, give it none, and
there the purple stays. Spill removal needs no fit. In the log ratio
`r = log C − log G` of a channel against green, a spill is a positive bump on
the dark side of an edge narrower than the fringe width: the softer channel's
light reaching where green's does not. A morphological opening (erosion then
dilation over a `(2r+1)²` element, smoothed by a box of `r/2` so the element's
shape stays out of the result) gives the level the ratio returns to on both
sides, and the channel is lowered by the excess over it. The pass is
one-signed: it never raises a channel, so a green halo, which is a deficit of
red and blue, is left for the transfer, and coloured objects wider than the
element keep their colour. It is gated by an RMS gradient of green over the
window of at least 0.1 to 0.3 stops per pixel, and by the light the excess
amounts to, `C·(1 − 2^−excess)`, clearing two to four times the channel's
noise. Spill is light that bled across an edge, so it has to be a measurable
amount of light: in dark or noisy regions the opening of a noisy ratio field
sits below its mean, and a gate in stops let that bias lower red on every
shadowed branch. Clipped samples are not rewritten; a
clipped green sample stays in the opening as a conservative bound, since its
ratio is inflated. With `--axial-ca-mode both` it runs after the transfer.

## Where it runs

**Bayer mosaics, before demosaicing.** The red photosites are a half-resolution
plane of the scene and so are the blue ones; green at a red or blue site is the
mean of its four axial green neighbours. The two plane pairs are corrected with
half the radius, green photosites are untouched, and the demosaic then builds
red's and blue's detail from green on corrected rather than fringed samples.
The pass runs at the start of the highlight stage, after the clip estimate
and the lateral CA warp and before the reconstruction, which then fills
clipped photosites from defringed donors instead of carrying the fringe into
its infill; afterwards the infill would count as clipped and keep its tint.
Lateral CA aligns the channels' edges before the axial fit reads them, and
its warp happens on the host too rather than in the GPU's demosaic submit.
Clipped photosites are those at the estimated clip levels. CFA exports
(`--cfa 2` and above) carry it too and the GPU demosaic route is otherwise
unchanged.

On the host it takes about 80 ms per megapixel of the mosaic at the default
radius (32-thread EPYC 7302P; the demosaiced route below takes about 390).
The window sums of a group share one multi-lane box filter pass and the
buffers are reused between operations.

With the GPU backend the pass runs on the GPU instead, as a standalone call
like the highlight stage's Laplacian solve: the mosaic is uploaded, red and
blue are corrected on their half-resolution grids, and the mosaic comes back.
The passes are the host's, in the host's order (about 220 dispatches at the
default radius), with the window sums that feed a variance kept in
compensated pairs so that `E[k²] − E[k]²` on log values near 10 does not
cancel; the measured noise stays a host scalar, and the spill pass's noise,
which is that of the transfer's result, comes from a small download between
the two. It takes about 15 ms per megapixel on an RTX 3060 (0.37 s at 24 MP,
0.73 s at 52.7 MP), about half of it the upload and download, and holds 46
bytes of GPU memory per mosaic pixel, leased from the GPU memory arena and
kept there between frames until something else needs the room. The result differs
from the host pass by 6e-6 stops on average over the active area of a real
52.7 MP frame and 0.07 at the worst sample; where fit windows are
noise-dominated the host itself moves by such amounts when its input changes
in the seventh digit. X-Trans and
RGB sources, a mosaic the GPU cannot hold, and any frame the GPU declines or
fails on take the host pass, which is also the CPU backend's only route. A plain Lanczos warp ahead of
the reconstruction rang above clip plateaus and smeared their edges into the
reconstruction's donor band, which left colour blotches and a sky 0.04 stops
less red on the Sigma frame; the warp therefore keeps the clipped set as a
set when a highlight method follows (nearest-neighbour inside it, bilinear
beside it; see `lateral_ca::mosaic`).

**X-Trans and RGB sources, after demosaicing.** Green is the reference, and the
transfer always applies the sharpness gate. The pass sits between the lowpass
and the sharpen term of the post-filter and keeps the frame on the host route.

## Limits

One affine relation per window: where a coloured thin structure crosses a
strong neutral edge inside one window, the minority structure is partly pulled
toward the majority. Fine coloured texture under a strong luminance edge can
change slightly. Sharpness is restored to the reference's width, not beyond:
the reference's edge is copied, not deconvolved. On X-Trans and RGB sources
highlight reconstruction runs first, so reconstructed values above the clip
level count as clipped and are left alone.

## Validation

`crates/core/tests/axial_ca_reference.rs` checks both routes against the numpy
prototype on a 128×128 synthetic scene (mean difference under 0.01 stops); the
GPU route's tests (`crates/vulkan/src/axial_ca.rs`) hold it to the same fixture
and to the host pass. On
the prototype's synthetic scene with channels blurred by σ = 1.8 / 0.8 / 2.6,
the RMSE against the target in which every channel carries the sharpest
channel's blur falls from 0.60 to 0.26 stops at edges, disc interiors change by
0.01 stops and flat sky by 0.004. On real frames the fringe energy at strong
edges falls by a half to two thirds with no zipper, maze or blotch artefacts
from the mosaic route.
