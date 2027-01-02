# Demosaic algorithms

Demosaicing estimates the two missing colour channels at every sensor photosite
to form a full three-channel RGB image. All six full-resolution methods preserve
measured photosites during interpolation, before the optional lowpass and
sharpen post-filter runs.

Select an algorithm with `-a` (`--algorithm`). Pass algorithm-specific settings
as `NAME:key=value`, such as `-a dmod:diag=0`. On Fujifilm X-Trans frames,
`half` and `halfcd` run half-size X-Trans extraction, and every other algorithm
runs DMOD's X-Trans form.

![Red, green and blue profiles diverge most strongly at the edge with MHC](../assets/demosaic-edge.svg)

The plots show scene-linear RGB values across the same neutral diagonal
edge with the post-filter disabled. On a neutral edge, the three curves
should coincide. Where they separate, the image shows false colour.
The result can change with the angle of the edge and its position relative
to the Bayer pattern.

## Algorithm summary

Choose an algorithm based on image content, resolution, and speed requirements.

| Algorithm | Resolution | GPU support | When to use |
| --- | --- | --- | --- |
| `dmod` (default) | Full | Yes (Bayer and X-Trans) | Start here for stills and footage with fine edges |
| `dwi` | Full | Yes | Compare interpolation along four directions using little memory |
| `gdwi` | Full | Yes | Use when comparing eight-direction gradient weighting against `dmod` |
| `mhc` | Full | Yes | Use when maximum full-resolution speed matters more than edge quality |
| `ri` | Full | Yes | Use on difficult textures where guided residual fits outperform colour-difference methods |
| `mlri` | Full | Yes | Use when testing minimized-Laplacian residual fits on hard detail |
| `half` | Half | Yes (Bayer only) | Make proxies quickly by combining each 2×2 block into one pixel |
| `halfcd` | Half | Yes (Bayer only) | Reduce red and blue fringes along high-contrast edges in half-size proxies |

## Inspect a difficult shot

Use [Snapshot](../usage/gui.md#snapshot-comparison) to hold the current result,
then change one setting at a time. Check the full-quality preview at 100%.

| Subject | What to inspect |
| --- | --- |
| Fabric, roof tiles or a fence | Compare DMOD with and without the lowpass. Look for repeating colour bands and lost weave. |
| Foliage or hair | Compare DMOD and MLRI on fine gaps between strands. Check a second frame for flicker. |
| A backlit diagonal edge | Look for alternating bright and dark steps. Compare with diagonal candidates disabled. |
| Underexposed shadows | Set sharpen to zero before judging how much texture comes from sensor noise. |
| Editorial proxies | Compare `half` and `halfcd` on thin dark lines against the sky. |

## dmod

Reconstructs green from horizontal, vertical and diagonal estimates. DMOD
then uses green to recover detail in red and blue. It is the default for
Bayer and X-Trans images. See [DMOD demosaic and post-filter](dmod.md) for
the filter design and a comparison with diagonal estimates disabled.

## dwi

Estimates green from four axial directions weighted by local gradients, then
reconstructs red and blue using directional colour differences relative to
green. `dwi` needs little working memory. Fine repeating patterns and oblique lines can show false colour or jagged edges.
This implementation runs equations 1 to 13 of the paper without its adaptive
median post-filter.

Source: Wenmiao Lu and Yap-Peng Tan, "Color Filter Array Demosaicking: New
Method and Performance Measures," IEEE Transactions on Image Processing, 2003
([DOI](https://doi.org/10.1109/TIP.2003.816004)).

## gdwi

Combines eight directional green estimates (axial and diagonal) using gradient
weights, then reconstructs red and blue with Lu–Tan directional colour
differences. The extra diagonal directions help the interpolation follow
slanted edges. Look for overshoot on thin lines and false colour in
dense textures. `gdwi` omits the guided red/blue stage of Wang–Jeon and
applies no median post-filter.

Sources: Lei Wang and Gwanggil Jeon, "Bayer Pattern CFA Demosaicking Based on
Multi-Directional Weighted Interpolation and Guided Filter," IEEE Signal
Processing Letters, 2015 ([DOI](https://doi.org/10.1109/LSP.2015.2458934)), with
Lu–Tan (2003) chroma reconstruction.

## mhc

Applies fixed 5×5 linear filters that combine a local neighbourhood average with
a curvature correction from the measured channel (`alpha = 1/2`, `beta = 5/8`,
`gamma = 3/4`). Because the stencil is fixed and requires zero scratch memory
beyond the output planes, `mhc` is the fastest full-resolution algorithm on both
CPU and GPU. Because it does not adapt to edges, sharp transitions show ringing
and fine textures develop false colour.

Source: Henrique S. Malvar, Li-wei He, and Ross Cutler, "High-quality Linear
Interpolation for Demosaicing of Bayer-patterned Color Images," ICASSP, 2004
([Paper](https://www.microsoft.com/en-us/research/publication/high-quality-linear-interpolation-for-demosaicing-of-bayer-patterned-color-images/)).

## ri

Fits tentative green and chroma estimates with a guided filter, interpolates the
prediction residuals at measured photosites, and combines horizontal and
vertical estimates by local gradients. Residual interpolation handles edges
where colour-difference constancy breaks down, at the cost of much larger
working memory (224 B/px CPU scratch, 28 px tiling halo) and heavier compute.
Noisy frames and fine periodic patterns can mislead the local guided fit.

Source: Daisuke Kiku, Yusuke Monno, Masayuki Tanaka, and Masatoshi Okutomi,
"Residual Interpolation for Color Image Demosaicking," ICIP, 2013
([DOI](https://doi.org/10.1109/ICIP.2013.6738475)).

## mlri

Selects tentative guided-filter estimates that minimize the Laplacian
(curvature) of the prediction residuals, making the residual signal smoother to
interpolate. `vkraw` implements weighted MLRI2 with `sigma = 1`, directional
radius `3`, and chroma radius `5`. Like `ri`, `mlri` uses a large working set
(224 B/px CPU scratch, 27 px tiling halo) and benefits heavily from GPU
execution. Results are not uniformly better than `ri` or `dmod` on thin lines or
repetitive textures.

Source: Daisuke Kiku, Yusuke Monno, Masayuki Tanaka, and Masatoshi Okutomi,
"Beyond Color Difference: Residual Interpolation for Color Image Demosaicking,"
IEEE Transactions on Image Processing, 2016
([DOI](https://doi.org/10.1109/TIP.2016.2518082)).

## half

Packs each 2×2 block of photosites directly into one half-resolution linear RGB
pixel by keeping the red and blue photosites and averaging the two greens. On
Bayer sensors nothing is interpolated and the demosaic transfer is bypassed, so
`half` runs at memory speed on GPU or CPU and never invents detail. Crops round
outward to whole 2×2 blocks and `vkraw/output-scale` records `1/2`.

On X-Trans sensors, `half` runs on the CPU using 2×2 blocks, filling the one
all-green block in every nine from the mean of neighbouring red and blue blocks.

## halfcd

Reduces red and blue fringes in half-size Bayer images. Like `half`,
`halfcd` produces one pixel per 2×2 block. It estimates red and blue at
the block centre so both channels describe the same position as green.

At each red or blue site, `halfcd` subtracts half the mean of the four adjacent
greens, bilinearly interpolates that colour difference to the block centre
(`9/16`, `3/16`, `3/16`, `1/16`), and adds half the block green back.
Each red or blue estimate uses a 5×5 neighbourhood. At saturated colour
boundaries the differences can change abruptly, so centring helps less.

Bayer frames run on the CPU or GPU without tiling. The default log
transfer limits overshoot at high-contrast edges. You can select
`--demosaic-transfer linear` to compare linear interpolation, which can produce
negative values at those edges. X-Trans frames use the CPU version of `half`.

## Compare algorithms fairly

Keep white balance, highlight reconstruction, output gamut and display
settings fixed. Save each result as a 32-bit floating-point EXR with
lossless compression. Compare the same area at 100% magnification.
Foliage, fabric, fine diagonal lines and high-contrast edges reveal
different interpolation errors.

Use `--lowpass off` to isolate demosaicing. When reproducing a published
method that operates in linear light, also use `--demosaic-transfer linear`.

```sh
vkraw frame.DNG -a dmod -o dmod.exr --sample-type float
vkraw frame.DNG -a dmod:diag=0 --lowpass off -o dmod_plain.exr --sample-type float
vkraw frame.DNG -a ri --lowpass off -o ri_plain.exr --sample-type float
vkraw frame.DNG -a mlri --lowpass off --demosaic-transfer linear \
  --highlight off -w none -o mlri_paper.exr --sample-type float
```
