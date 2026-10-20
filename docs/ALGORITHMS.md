# Demosaic algorithms in vkraw

A Bayer sensor measures one color at each pixel: red, green, or blue. Half of
the pixels measure green; a quarter each measure red and blue. Demosaicing
estimates the two missing colors so that every pixel has a complete RGB value.
All six methods here retain the measured color samples during demosaicing.
Later white balance and color processing can change those values.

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

## dwi — Directional weighted interpolation (default)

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

## Choosing and comparing

Start with dwi. Try gdwi around oblique edges, and compare ri, mlri and ari
on difficult detail. Use mhc as a compact fixed-filter baseline. These are
qualitative tradeoffs, not measured speed or quality rankings. Runtime depends
on image size, CPU/GPU, memory caps and tiling. The seven full-resolution
methods support CPU and Vulkan; use half when a half-resolution image is enough.

Inspect fabric, foliage, thin lines and high-contrast edges at 100% in the same
color-managed viewer. Look for false colors, zippering (alternating edge pixels),
moire (invented repeated patterns), blur and ringing. No method can reliably
recover detail the sensor did not sample, and these methods are not dedicated
denoisers. Keep white balance, highlights, output gamut and display settings
the same when comparing algorithms.

The default signed sRGB demosaic transfer changes interpolation values and is
inverted before linear color processing. Use --demosaic-transfer linear when
comparing the implementation with paper equations. EXRs remain scene-linear.
Float storage and lossless compression help isolate demosaic differences:

    vkraw frame.DNG -a dwi -o dwi.exr --sample-type float
    vkraw frame.DNG -a ri -o ri.exr --sample-type float
    vkraw frame.DNG -a ari -o ari-linear.exr --sample-type float \
      --demosaic-transfer linear --highlight off -w none

All commands above use the default lossless ZIPS compression.
