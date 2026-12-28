# Demosaic algorithms in vkraw

A Bayer sensor measures one color at each pixel: red, green, or blue. Half of
the pixels measure green; a quarter each measure red and blue. Demosaicing
estimates the two missing colors so that every pixel has a complete RGB value.
All six full-resolution methods here retain the measured color samples during
demosaicing; the post-filter that follows them by default does not (see below).
Later white balance and color processing can change those values.

The methods below are for Bayer sensors. A Fujifilm X-Trans sensor repeats a
6×6 tile instead; its frames run DMOD's X-Trans form (below) with the
configured post-filter, whatever `-a` selects, except that `half` and `halfcd`
run half's own X-Trans form. Neither has settings, so DMOD's `diag` does not apply to X-Trans
frames.

An edge is a sudden brightness or color change. Averaging across it can blur
detail or invent colors. Directional methods give more weight to neighbors
along an edge. A gradient measures local change; a small gradient usually
suggests a safer interpolation direction. Color-difference methods interpolate
R-G and B-G, which can vary more smoothly than the individual color channels.

Residual methods first predict missing colors using a guide image, then
interpolate the prediction errors at measured pixels and add that correction
back. A guided filter fits a local relationship between the guide and a color
channel. A Laplacian measures changes in slope: reducing it makes a signal
smoother and potentially easier to interpolate.

## dmod — Demodulation of the colour difference (default)

Approach: along any row or column of a Bayer mosaic the colours alternate, so
the colour difference between the line's chroma colour and green rides on the
Nyquist carrier (−1)^x. Low-passing with a 7-tap binomial whose even and odd
taps each sum to one yields matched-bandwidth (C_lp, G_lp) along rows and down
columns. Near and below the log transfer's linear toe (or in the dark minor
channel of a saturated colour), a 9×9 sublattice-matched channel slope from
φ(u) = u / √(u² + 0.15²) + 0.03 (bounded to [1/2.2, 2.2]) scales the
high-frequency difference so C / G stays steady on thin high-contrast shadow
features while returning to 1 above the knee; horizontal passes pair R with Gb
and B with Gr (same columns) and vertical passes pair R with Gr and B with Gb
(same rows), keeping 1-D Nyquist gratings alias-free.
At each red and blue photosite, four one-sided triangular runs
(towards N, S, W and E over five pixels) form green candidates,
weighted by the inverse square of their roughness, the sum of absolute first
differences over the run: a side that crosses an edge of any kind is rough and
loses its vote. Four diagonal candidates (the `diag` setting, on by default)
follow lines near 45° that both the row and column estimates straddle. Each is
green alone at the half-pixel point on its side, interpolated along the
diagonal of greens with a six-tap half-sample filter, so red and blue
misregistration (lateral chromatic aberration) does not bead lines. A texture
prior, the relative pixel-scale contrast in a 9×9 window, holds them back where
dense texture would alias through them; the contrast is scaled by the squared
fine ratio (pixel-pitch energy over two-pixel-step energy), which relaxes the
prior on edges and lines a few pixels wide and tightens it on pitch-scale
texture. Red and blue are completed from their immediate own-colour neighbours
with the same local sublattice slopes, so all of their high frequencies are
green's.

Advantages: zipper and false colour are treated at their source, the leak of
luminance near Nyquist through the demodulation filter, instead of being
repaired afterwards; the one-sided runs let a pixel beside an edge take the side
that does not cross it. Every stage is separable or pointwise, so it is about as
fast as DWI on both CPU and GPU with a small working set.

Limitations: the diagonals can bead very dense periodic texture near the Bayer
pitch when the texture prior does not catch it (`-a dmod:diag=0` disables them);
chroma edges sharper than the five-pixel runs are blurred slightly. Fixed
constants: SPAN 4, 7 taps, roughness power 2, diagonal span 1 (roughness), texture
prior 0.02 under the log transfer, fine exponent 2, toe knee 0.15 (floor 0.03,
ratio cap 2.2).

Source: this project's method (demosaic-dev/DMOD_v1), ported from its
Python reference; `crates/core/tests/data/dmod-linear.csv` freezes that reference.

## dwi — Directional weighted interpolation

Approach: estimate green from four axial directions, favoring directions with
smaller local changes. Reconstruct red and blue using directional color
differences relative to green.

Advantages: a compact, local method with small working buffers; a useful
starting point for general images and large batches.

Limitations: fine repeated patterns and diagonal detail can produce false
colors or jagged edges. This implementation uses the interpolation stage only
(equations 1–13); it omits the paper's adaptive median post-processing.

Source: Wenmiao Lu and Yap-Peng Tan, "Color Filter Array Demosaicking: New
Method and Performance Measures," IEEE Transactions on Image Processing,
2003. [Paper](https://doi.org/10.1109/TIP.2003.816004).

## gdwi — Gradient directional weighted interpolation

Approach: combine eight green estimates, including diagonals, using gradient
weights, then reconstruct red and blue with Lu–Tan directional color differences.
GDWI is this project's combination of two methods; it does not use the guided
red/blue reconstruction from the Wang–Jeon paper.

Advantages: diagonal directions provide more choices around oblique edges,
while working buffers remain small.

Limitations: diagonal estimates can overshoot around fine lines or interact
poorly with repeated textures. More directions do not guarantee a better image.
No median post-processing is applied.

Sources: Lei Wang and Gwanggil Jeon, "Bayer Pattern CFA Demosaicking Based
on Multi-Directional Weighted Interpolation and Guided Filter," IEEE Signal
Processing Letters, 2015. [Paper](https://doi.org/10.1109/LSP.2015.2458934).
Red/blue interpolation follows the Lu–Tan 2003 paper cited above.

## mhc — Malvar–He–Cutler interpolation

Approach: fixed 5×5 filters combine a neighborhood average with a correction
from the measured color's local curvature. Filter coefficients depend on the
Bayer position, rather than on an estimated edge direction.

Advantages: simple arithmetic and no working storage beyond the output. It is
the cheapest full-resolution method here on both CPU and GPU, which makes it
the choice for playback of smaller raws.

Limitations: fixed filters cannot adapt to each edge, so it is lower in
quality than DWI. Sharp boundaries can show ringing (light/dark ripples), and
fine textures can develop false colors. The coefficients here are alpha=1/2,
beta=5/8, gamma=3/4.

Source: Henrique S. Malvar, Li-wei He and Ross Cutler, "High-quality Linear
Interpolation for Demosaicing of Bayer-patterned Color Images," ICASSP, 2004.
[Paper](https://www.microsoft.com/en-us/research/publication/high-quality-linear-interpolation-for-demosaicing-of-bayer-patterned-color-images/).

## ri — Residual interpolation

Approach: fit tentative color estimates to a guide, interpolate the residual
errors, and combine horizontal and vertical estimates using local gradients.
Reconstructed green then guides red and blue.

Advantages: local color relationships can handle edges where simple color
differences are insufficient. A useful reference for exploring residual methods.

Limitations: guide errors can propagate into other channels; noisy samples and
very fine patterns can undermine the local model. Guided filtering needs more
working memory and computation than the compact stencil methods.

Source: Daisuke Kiku, Yusuke Monno, Masayuki Tanaka and Masatoshi Okutomi,
"Residual Interpolation for Color Image Demosaicking," ICIP, 2013.
[Paper](https://doi.org/10.1109/ICIP.2013.6738475).

## mlri — Weighted minimized-Laplacian residual interpolation

Approach: choose tentative estimates so their residuals have less local
curvature, then reconstruct the missing values by residual interpolation.
This implementation uses the weighted MLRI2 variant, sigma=1, directional
radius=3 and chroma radius=5.

Advantages: smoother prediction errors can improve interpolation when color
differences or ordinary residual fits miss local structure.

Limitations: optimizing residual smoothness can alter thin lines or repetitive
detail. It retains the larger working-memory needs of guided filtering, and
its result is not uniformly better than RI.

Source: Daisuke Kiku, Yusuke Monno, Masayuki Tanaka and Masatoshi Okutomi,
"Beyond Color Difference: Residual Interpolation for Color Image Demosaicking,"
IEEE Transactions on Image Processing, 2016.
[Paper](https://doi.org/10.1109/TIP.2016.2518082).

## half — Half-size blocks

Each 2×2 block of photosites becomes one output pixel: the mean of each
colour's samples in it, in scene-linear values (the interpolation transfer is
bypassed). On Bayer that is the red and blue photosites and the mean of the
two greens. Nothing is interpolated on Bayer, so it is the fastest method and
never invents detail, but the EXR is half the width and height of the sensor
(rounded up; an odd last row or column reads the block one photosite back).
Crops are rounded outward to whole blocks and the EXR records `output-scale` =
1/2. It runs on the CPU at about memory speed and is never tiled. Useful for
previews, proxies and dailies.

X-Trans frames use the same 2×2 blocks, as dcraw and LibRaw do. In every phase
of the 6×6 tile a block holds either one red, two greens and one blue, like
Bayer, or four greens (one block in nine). The blocks two photosites to either
side of an all-green block hold red and blue, so it takes the mean of theirs:
the one place half size interpolates. dcraw keeps one sample of each colour per block and leaves edge columns
unfilled; vkraw averages duplicate greens and fills edge blocks from their one
in-frame side.

Source: [vkdt half-size demosaic](https://github.com/hanatos/vkdt/blob/master/src/pipe/modules/demosaic/halfsize.comp)
(Bayer branch); X-Trans after dcraw's `half_size` and `pre_interpolate`
(also in LibRaw), reimplemented from their description.

## halfcd — Half-size blocks, colour difference

The same half-size output as `half` (labelled HalfCD), with every colour centred
on its output pixel. In a 2×2 Bayer block the two greens sit on a diagonal, so
their mean lies at the block centre, but the red and blue photosites sit half a
photosite from it in x and y, on opposite corners. `half` takes them as they
are, so its red and blue describe points one sensor pixel apart along both
axes: edges get a red fringe on one side and a blue one on the other, and red
and blue detail above the output's Nyquist frequency aliases unattenuated.

Moving red and blue to the centre by plain interpolation would register them
but leave them soft: one sample per output pixel keeps only about half its
response near the output Nyquist frequency, where green keeps most of it.
`halfcd` interpolates them as colour differences instead, the idea behind
MHC-style demosaics. At each red site it takes red less half the mean of the
four adjacent greens, interpolates that to the block centre from the four
nearest red sites (bilinear: 9/16, 3/16, 3/16, 1/16), and adds half the block's
green back. Blue is the same. Colour differences vary much more slowly than the
colours, so red and blue take green's detail and stay registered. The fraction
is fixed at one half because the adjacent-green estimate is itself soft: the
full difference would make red and blue sharper than green.

Unlike `half` it runs in the interpolation transfer (signed log by default),
where a colour difference is a ratio. A linear difference overshoots at edges
between dark and bright surfaces and can go negative there;
`--demosaic-transfer linear` is not recommended with it. The lowpass/sharpen
post-filter then also runs in log. It costs the transfer's encode and decode,
which the full-resolution methods pay too; the interpolation itself is one pass
over a 5×5 neighbourhood per output pixel, on the CPU, never tiled. Saturated
colour edges, where colour differences change abruptly, gain little. Size,
odd-edge handling, crops and `output-scale` are as for `half`. It is Bayer
only: X-Trans frames run half's X-Trans form.

Compare the two on a high-contrast edge or fine text at 100% with
`--lowpass off`: `half` shows opposite red and blue fringes, `halfcd` keeps the
edge neutral.

## DMOD on X-Trans sensors

Approach: an X-Trans row or column repeats every six pixels in one of two kinds
of line, with both chroma colours in every line, so no single colour difference
rides on one carrier. Within a seven-pixel window the mosaic is fitted by
weighted least squares as a quadratic green plus one offset at every red
photosite (R − G) and one at every blue (B − G); the fit is a fixed pair of
7-tap filters per line kind and phase, giving both colour differences at every
pixel along rows and down columns. As in DMOD, four one-sided runs blend into
green at each red and blue photosite, weighted by the inverse square of the
run's roughness over both differences. A fifth candidate that sees the tile in
2-D joins the blend: the same fit over the 7×7 window. DMOD's diagonal
candidates have no X-Trans counterpart. Red and blue are green plus the colour
difference: the sides' directional estimate, the 2-D candidate's share from an
isotropic fill, smoothed by a 3×3 triangle, exact at the photosites.

Advantages: every pass is a fixed filter or pointwise, with no data-dependent
branching, so it tiles and runs on the GPU too: the Vulkan kernel uses the
CPU's tables, summation order and phase-preserving borders and agrees with it
within 2e-5 relative after the inverse transfer.

Limitations: saturated colour edges without a green edge are the weak point of
every colour-difference method, and Markesteijn's homogeneity vote stays ahead
there. Fine grey detail at the tile's chroma carriers (1/3 cycle per pixel on
the axes and diagonals) can show green-and-magenta moiré: the research
reference's multi-carrier candidate (`fdc=1`) removes it, but was left out
because it did not visibly help on real images and cost about two thirds of the
time. The post-filter's notch is the Bayer grid frequency, which works well
enough on X-Trans. Fixed constants: SPAN 4, window 7, polynomial degree 2, 2-D
roughness scale 4, roughness power 2.

Source: this project's method (demosaic-dev/XTRANS_v1 `dmodx` with
`cand2d=1, fdc=0`, 2026-10-25), ported from its Python reference;
`crates/core/tests/data/dmodx-linear.csv` freezes that reference.

## Post-filter: lowpass and sharpen

Every method is followed by default by a separable 9-tap
lowpass/sharpen filter on each channel, applied in the interpolation transfer
domain before the inverse transfer. It is the sum of two parts: a raised-cosine
low-pass flat to 0.25 cycles/pixel and zero at 0.5, the 2×2 Bayer-grid frequency
where zipper and maze artifacts live, plus `sharpen` (0 to 0.5, default 0.15; 0 is
the low-pass alone) times a zero-sum second difference over the two-pixel
same-colour pitch that gives the mid band back. Measured photosites change when
it is on; `--lowpass off` gives the unfiltered reconstruction and `--sharpen K`
sets the strength (there is no sharpening without the low-pass). The filter adds
4 pixels to the algorithm's tiling halo and one plane to its working set. On
`half` output it runs at the output's resolution, in linear values since half
bypasses the transfer (`halfcd` runs in the transfer, so its filter does too): there is no Bayer-grid frequency to remove there, so the
low-pass softens the top octave of real detail (half-size pixels) and the
sharpen term works over four photosites. Designed with DMOD and
available to every algorithm here, in demosaic-py and in dcraw_dmod.

Sources that arrive as RGB (Blackmagic RAW, ProRes RAW at a decoder downscale
level, Canon sRAW, linear DNG) are not demosaiced, but get the same filter
with the same settings: after highlight reconstruction and before the CA
corrections, encoded to the interpolation transfer (`--demosaic-transfer`,
signed log by default), filtered and decoded. Their RGB has no Bayer-grid
frequency left, so the low-pass softens the top octave a little and the sharpen
term restores the mid band, as on `half` output. Frames decoded on the GPU are
filtered there, on the host otherwise; both give the same values within float
rounding. The EXR's `post-filter` and `demosaic-transfer` metadata record it.

## Choosing and comparing

Start with dmod. Try dwi or gdwi for the plain directional interpolations, and
compare ri and mlri on difficult detail. Use mhc when speed matters more than
quality, such as playback of smaller raws. Compare with the post-filter off (`--lowpass off`) to see each method's
own reconstruction. These are qualitative tradeoffs, not measured speed or
quality rankings. Runtime depends on image size, CPU/GPU, memory caps and tiling.
The six full-resolution methods and DMOD's X-Trans form support CPU and Vulkan;
use half when a half-resolution image is enough.

Inspect fabric, foliage, thin lines and high-contrast edges at 100% in the same
color-managed viewer. Look for false colors, zippering (alternating edge pixels),
moire (invented repeated patterns), blur and ringing. No method can reliably
recover detail the sensor did not sample, and these methods are not dedicated
denoisers. Keep white balance, highlights, output gamut and display settings
the same when comparing algorithms.

The default signed log demosaic transfer changes interpolation values and is
inverted before linear color processing. Use --demosaic-transfer linear when
comparing the implementation with paper equations. EXRs remain scene-linear.
Float storage and lossless compression help isolate demosaic differences:

    vkraw frame.DNG -a dmod -o dmod.exr --sample-type float
    vkraw frame.DNG -a dmod:diag=0 --lowpass off -o dmod-plain.exr --sample-type float
    vkraw frame.DNG -a ri -o ri.exr --sample-type float
    vkraw frame.DNG -a mlri -o mlri-linear.exr --sample-type float \
      --demosaic-transfer linear --highlight off -w none --lowpass off

All commands above use the default lossless ZIPS compression.
