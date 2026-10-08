# Extended ARI 2017

`ari2` implements Monno, Kiku, Tanaka and Okutomi's extended adaptive residual
interpolation (Sensors 2017, 17(12), 2787). `ari` retains the original ICIP 2015
chroma reconstruction. DWI remains the default. ARI2 uses the corrected
eleven-iteration ARI green stage, two iterations along both diagonals to recover
red at blue sites and blue at red sites, then two iterations along both cardinal
axes to recover chroma at green sites. Each stage selects the minimum-criterion
iteration per pixel and blends RI and MLRI estimates in both directions.

References: [Sensors paper](https://doi.org/10.3390/s17122787),
[Jin, Guo and Morel, IPOL 2021](https://www.ipol.im/pub/art/2021/358/), Algorithms
7–10; the supplied MATLAB `Benchmark/algorithms/ARI2` and official IPOL Python
implementation. The independent NumPy oracle in `crates/core/tests/reference`
uses direct stencil sums and independently implements the complete reconstruction.

## Documented corrections and floating-raw conventions

- Preserve the existing ARI correction to the vertical red-line mask.
- Sum the original red and blue absolute errors (and gradients) symmetrically.
  The supplied chroma code updates the red sum before adding it to blue,
  inadvertently computing red + 2×blue for the blue criterion. Algorithms
  9/10's shared directional criterion is used for both chroma channels.
- Store selected estimates separately from the evolving iteration states. The
  supplied MATLAB variables holding selected estimates are overwritten with the
  next iteration before the criterion comparison. The paper's per-pixel minimum
  criterion selection is retained across both iterations.
- Keep signed values and highlight headroom; omit the original 0–255 clipping.
  Every measured sample is restored exactly.
- Use `eps = 1e-4/255²` for floating raw, as in existing ARI, rather than the
  reference's `1e-10` in the 0–255 domain. This is one million times the
  rescaled source regularization. Weight models by inverse RMS, with
  RMS floor `1e-3/255`, weight-sum guard `1e-4×255`, criterion guard
  `1e-10/255³`, and blend guard `1e-32×255³`. The paper Eq. (61)/Algorithm
  11 prints inverse MSE; inverse RMS follows the official executable sources.
- Reflect about the outermost photosite without repeating that site, preserving
  Bayer parity. MATLAB's replicated borders and IPOL's truncated box windows
  have different edge behavior. Diagonal sums reflect the original source at
  each composite offset, rather than reflecting an intermediate window sum.
- Keep image states and tentative estimates in f32, regression and model
  averaging in f64. The oracle materializes the same image arithmetic boundaries.

## CPU storage and verification

Rectangular and rotated-diagonal window sums use independent 128-row bands.
Diagonal recurrences rebase every 64 columns. RI guide value moments for the
two radii are shared between both directions and both chroma channels. MLRI
guide statistics and both slope-mask energies live for one iteration and are
shared by red and blue. Release the RI cache before MLRI processing. Images
with either dimension below 32 use direct diagonal stencils, avoiding a halo
cache larger than the source. Rust Bayer inputs require at least 2×2 pixels;
the Nuke ToolSet independently handles 1×1 images. The stages execute sequentially; their workspace stays
below the existing green-stage scratch admission of 384 bytes/pixel.

Regenerate fixtures with `python3 crates/core/tests/reference/ari2.py
crates/core/tests/data/ari2-linear.csv` (NumPy required). Run `cargo test -p
vkdemosaic-core --test ari2_reference`. Fixtures cover all patterns, tiny and odd
images, band/cache boundaries, constant and nearly constant guides, ramps,
diagonal edges, checkerboards and signed/HDR values. The absolute CPU error gate
is `2e-5`; measured samples must match exactly.

## Vulkan storage and fallback

ARI2 appends both chroma stages to the corrected green command stream. All
intermediates remain on device, with one Bayer upload and one RGB readback.
Reciprocal green fits share nine regression moments, including both masked
Laplacian slope statistics. Chroma fits share fixed-green value statistics
between red and blue in each window. Tiny chroma windows use direct sums; the
larger green windows use cooperative separable caches. Fitting and weighted
model averaging use native shader f64, with paired-f32 storage between passes.

Stage-specific layouts use at most eight storage bindings. Every binding stays
within sixteen bytes per pixel. ARI2 reuses the green scratch buffers; its frame
buffers and readback total 220 bytes/pixel (ARI: 212, RI: 132). Admission includes
uniform arenas, host Bayer/RGB storage and the larger sequential CPU fallback
workspace. The retained MHC frame is released before incompatible admission or
fallback. No shader-f64 support, a binding/dispatch limit, or runtime failure
selects CPU automatically; explicit Vulkan requests report an error.

Run `VKDEMOSAIC_REQUIRE_VULKAN=1 cargo test -p vkdemosaic-vulkan`. ARI2's full
parity gate is `3e-4 * max(1, |reference|)`; stress cases use `1e-4` absolute.
The existing algorithms retain their stricter tolerances. GPU timestamps are
available through the opt-in benchmark example documented in `TESTING.md`.

The [2026-10-08 audit](ARI2_AUDIT.md) records the paper/source distinctions,
shared transfer verification, float32 correction and bright-window comparison.
