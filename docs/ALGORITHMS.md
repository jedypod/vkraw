# Demosaic algorithms in vkraw

A Bayer sensor measures one color at each pixel: red, green, or blue. Half of
the pixels measure green; a quarter each measure red and blue. Demosaicing
estimates the two missing colors so that every pixel has a complete RGB value.
All seven full-resolution methods here retain the measured color samples during
demosaicing; the post-filter that follows them by default does not (see below).
Later white balance and color processing can change those values.

Each algorithm demosaics one kind of colour filter array. The methods below are
for Bayer sensors; a Fujifilm X-Trans sensor repeats a 6×6 tile instead, and its
frames are demosaiced by the registered X-Trans algorithm regardless of `-a`.
Choosing an X-Trans algorithm with `-a` makes Bayer frames an error.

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
Nyquist carrier (−1)^x. Multiplying by the carrier and low-passing with a 7-tap
binomial recovers that difference at every pixel, along rows and down columns.
At each red and blue photosite, four one-sided triangular means of the
difference (towards N, S, W and E over five pixels) are green candidates,
weighted by the inverse square of their roughness, the sum of absolute first
differences over the run: a side that crosses an edge of any kind is rough and
loses its vote. Four diagonal candidates (the `diag` setting, on by default)
follow thin lines near 45° that both the row and column estimates straddle; a
texture prior, the relative pixel-scale contrast in a 9×9 window, holds them
back where dense texture would alias through them. Red and blue are green plus
the colour difference interpolated linearly on its own lattice, so all of their
high frequencies are green's.

Advantages: zipper and false colour are treated at their source, the leak of
luminance near Nyquist through the demodulation filter, instead of being
repaired afterwards; the one-sided runs let a pixel beside an edge take the side
that does not cross it. Every stage is separable or pointwise, so it is about as
fast as DWI on both CPU and GPU with a small working set.

Limitations: the diagonals can bead very dense periodic texture near the Bayer
pitch when the texture prior does not catch it (`-a dmod:diag=0` disables them);
chroma edges sharper than the five-pixel runs are blurred slightly. Fixed
constants: SPAN 4, 7 taps, roughness power 2, diagonal span 1, texture prior
0.02 under the log transfer.

Source: this project's method (demosaic-dev/SCD_v1, 2026-10-23), ported from its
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

Advantages: simple arithmetic, very small working storage, and a useful
baseline when computational cost matters.

Limitations: fixed filters cannot adapt to each edge. Sharp boundaries can
show ringing (light/dark ripples), and fine textures can develop false colors.
The coefficients here are alpha=1/2, beta=5/8, gamma=3/4.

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

## ari — Adaptive residual interpolation

Approach: iterate both RI and MLRI with growing neighborhoods, selecting an
iteration and blending the methods separately at each pixel. The extended
2017 variant here uses eleven green iterations, two diagonal chroma refinements
and two axial chroma refinements.

Advantages: local choices allow different image regions to use different
neighborhoods and residual models, rather than one fixed setting everywhere.

Limitations: multiple model fits increase computation and working storage;
large neighborhoods also increase tiling overhead. Local selection can still
misinterpret fine textures or aliasing. ARI is not a universal quality winner.

Source: Yusuke Monno, Daisuke Kiku, Masayuki Tanaka and Masatoshi Okutomi,
"Adaptive Residual Interpolation for Color and Multispectral Image Demosaicking,"
Sensors, 2017. [Paper](https://doi.org/10.3390/s17122787).
Implementation analysis: Qiyu Jin, Yu Guo, Jean-Michel Morel and Gabriele
Facciolo, "A Mathematical Analysis and Implementation of Residual Interpolation
Demosaicking Algorithms," IPOL, 2021.
[Analysis and code](https://www.ipol.im/pub/art/2021/358/).

## half — Half-size Bayer blocks

Each 2×2 Bayer block becomes one output pixel: its red and blue photosites
and the mean of its two greens, in scene-linear values (the interpolation
transfer is bypassed). Nothing is interpolated, so it is the fastest method
and never invents detail or colour fringes, but the EXR is half the width and
height of the sensor (rounded up; an odd last row or column reuses the
same-colour photosite two sites back). Crops are rounded outward to whole
blocks and the EXR records `output-scale` = 1/2. It runs on the CPU at about
memory speed and is never tiled. Useful for previews, proxies and dailies.

Source: [vkdt half-size demosaic](https://github.com/hanatos/vkdt/blob/master/src/pipe/modules/demosaic/halfsize.comp) (Bayer branch).

## dmodx — DMOD-X, demodulation for X-Trans (X-Trans default)

Approach: an X-Trans row or column repeats every six pixels in one of two kinds
of line, with both chroma colours in every line, so no single colour difference
rides on one carrier. Within a seven-pixel window the mosaic is fitted by
weighted least squares as a quadratic green plus one offset at every red
photosite (R − G) and one at every blue (B − G); the fit is a fixed pair of
7-tap filters per line kind and phase, giving both colour differences at every
pixel along rows and down columns. As in DMOD, four one-sided runs blend into
green at each red and blue photosite, weighted by the inverse square of the
run's roughness over both differences. Two candidates that see the tile in 2-D
join the blend: the same fit over the 7×7 window, and a multi-carrier
demultiplexer that demodulates each of the tile's chroma carriers (green
against magenta at 1/3 cycle per pixel on the axes and diagonals, red against
blue near Nyquist) separately and trusts the carriers luminance has not
invaded, which removes the green-and-magenta moiré every one-dimensional
estimate leaves on fine grey detail. That candidate costs about two thirds of
the method's time; the `hq` setting (on by default; `-a dmodx:hq=0` turns it
off) leaves it out for speed, at the price of that moiré. Red and blue are green plus the colour
difference: the sides' directional estimate, the extra candidates' share from
an isotropic fill, smoothed by a 3×3 triangle, exact at the photosites.

Advantages: about two decibels above three-pass Markesteijn on the Kodak set in
the research notebooks and clean on grey detail at the array's carrier
frequencies, where Markesteijn and the one-dimensional estimates show colour
moiré; every pass is a fixed filter or pointwise, with no data-dependent
branching, so it tiles and runs on the GPU too: the Vulkan kernel uses the
CPU's tables, summation order and phase-preserving borders and agrees with it
within 2e-5 relative after the inverse transfer.

Limitations: saturated colour edges without a green edge are the weak point of
every colour-difference method, and Markesteijn's homogeneity vote stays ahead
there (about half a decibel on McMaster); the lowpass post-filter, whose
notch is the Bayer grid frequency, does not apply. Fixed constants: SPAN 4,
window 7, polynomial degree 2, 2-D roughness scale 4, multi-carrier Gaussians
σ 2 and 3, roughness power 2.

Source: this project's method (demosaic-dev/XTRANS_v1, 2026-10-25), ported from
its Python reference; `crates/core/tests/data/dmodx-linear.csv` freezes that
reference.

## Post-filter: lowpass and sharpen

Every full-resolution method is followed by default by a separable 9-tap
lowpass/sharpen filter on each channel, applied in the interpolation transfer
domain before the inverse transfer. It is the sum of two parts: a raised-cosine
low-pass flat to 0.25 cycles/pixel and zero at 0.5, the 2×2 Bayer-grid frequency
where zipper and maze artifacts live, plus `sharpen` (0 to 0.5, default 0.15; 0 is
the low-pass alone) times a zero-sum second difference over the two-pixel
same-colour pitch that gives the mid band back. Measured photosites change when
it is on; `--lowpass off` gives the unfiltered reconstruction and `--sharpen K`
sets the strength (there is no sharpening without the low-pass). The filter adds
4 pixels to the algorithm's tiling halo and one plane to its working set. `half`
output has no Bayer-grid frequency and is never filtered. Designed with DMOD and
available to every algorithm here, in demosaic-py and in dcraw_dmod.

## Choosing and comparing

Start with dmod. Try dwi or gdwi for the plain directional interpolations, and
compare ri, mlri and ari on difficult detail. Use mhc as a compact fixed-filter
baseline. Compare with the post-filter off (`--lowpass off`) to see each method's
own reconstruction. These are qualitative tradeoffs, not measured speed or
quality rankings. Runtime depends on image size, CPU/GPU, memory caps and tiling.
The eight full-resolution methods, dmodx included, support CPU and Vulkan;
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
    vkraw frame.DNG -a ari -o ari-linear.exr --sample-type float \
      --demosaic-transfer linear --highlight off -w none --lowpass off

All commands above use the default lossless ZIPS compression.
