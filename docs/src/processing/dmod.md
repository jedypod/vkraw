# DMOD demosaic and post-filter

DMOD (`-a dmod`) reconstructs RGB from a Bayer or Fujifilm X-Trans mosaic.
It is the default demosaicing method in vkraw. Both the CPU and GPU can
process a whole frame or work in [tiles](../performance/memory.md).

## Zipper artefacts and false colour

Along a Bayer row or column, green alternates with either red or blue.
The signal contains a local average and a colour difference whose sign
alternates at each position $x$. The factor $(-1)^x$ describes this
alternation at the Nyquist frequency.

Fine patterns and sharp edges can vary just as quickly. If the demosaicer
mistakes changes in brightness for changes in colour, an edge can acquire
alternating light and dark pixels (a zipper pattern) or coloured bands.

DMOD estimates brightness and colour differences over matching frequency
ranges. It compares samples from several directions to avoid interpolating
across an edge. A final filter suppresses any remaining pattern at the
Bayer grid frequency.

## Bayer DMOD algorithm

By default, DMOD works on [log-encoded samples](../internals/transfer.md).
With diagonal estimates enabled, it first sums rows to measure local texture.
It then estimates green at red and blue photosites and fills in the missing
red and blue samples.

<figure>
  <img src="../assets/dmod-mechanism.svg" alt="DMOD carrier demodulation and eight green candidates">
  <figcaption>1-D 7-tap binomial carrier demodulation (left) and the eight directional green candidates around a red photosite (right).</figcaption>
</figure>

### Matched-bandwidth carrier demodulation

Along each row and column, DMOD filters the alternating mosaic with a 7-tap
binomial kernel:

$$g_7 = \frac{1}{32}\,[1,\; 6,\; 15,\; 20,\; 15,\; 6,\; 1]$$

The even-indexed taps (`1 + 15 + 15 + 1 = 32`) and odd-indexed taps
(`6 + 20 + 6 = 32`) each sum to `1.0`. Applying $g_7$ produces a
matched-bandwidth low-pass chroma estimate $C_{\text{lp}}$ and green estimate
$G_{\text{lp}}$ along the line, giving the colour difference
$\Delta = C_{\text{lp}} - G_{\text{lp}}$ without phase mismatch.

Near and below the signed log transfer's linear toe (or in the weakest
channel of a saturated colour), a difference in log space stops behaving like a
constant ratio. DMOD computes a 9×9 sublattice-matched channel slope from:

$$\phi(u) = \frac{u}{\sqrt{u^2 + 0.15^2}} + 0.03$$

Here $u$ is the local sublattice mean and the slope ratio $\phi(C)/\phi(G)$ is
clamped to $[1/2.2,\, 2.2]$. Horizontal passes pair `R` with `Gb` and `B` with
`Gr` (same columns), while vertical passes pair `R` with `Gr` and `B` with `Gb`
(same rows). This keeps 1-D Nyquist gratings alias-free while holding $C/G$
steady across thin high-contrast shadow features.

### Four one-sided axial runs

At every red and blue photosite, DMOD forms four one-sided green candidates
pointing North, South, West, and East over 5 pixels (`SPAN = 4`). Each run
averages the demodulated colour difference outward from the pixel with
triangular weights:

$$w_{\text{tri}} = \frac{1}{15}\,[5,\; 4,\; 3,\; 2,\; 1]$$

Each candidate is weighted by the inverse square of its roughness (the sum of
absolute first differences along that 5-pixel run). Each estimate uses samples from only one side of the photosite.
Near an edge, the estimates that stay on the same side of the edge
usually vary less and receive more weight.

### Four diagonal green candidates

With `diag` enabled (the default), DMOD adds four diagonal green candidates
(`NE`, `NW`, `SE`, `SW`) to track thin lines near 45 degrees that both
horizontal and vertical estimates straddle. Each diagonal candidate interpolates
green alone at the half-pixel point along the neighbouring diagonal of green
photosites using a 6-tap Lagrange half-sample filter:

$$h_6 = \frac{1}{256}\,[3,\; -25,\; 150,\; 150,\; -25,\; 3]$$

Using green alone prevents lateral chromatic aberration (red and blue
misregistration) from beading diagonal lines.

On dense periodic texture near the Bayer pitch, diagonal candidates can alias.
A 9×9 texture prior measures relative pixel-scale contrast around the site
(halving diagonal weight at `0.02`), scaled by the squared ratio of single-pixel
energy to two-pixel energy. That fine ratio relaxes the prior on clean edges and
thin lines a few pixels wide while holding the diagonals back on pitch-scale
texture.

Pass `-a dmod:diag=0` (or uncheck **Diagonal candidates** in the desktop application) to
disable the diagonal candidates if dense fine fabric still shows diagonal
beading.

### Chroma completion

To estimate a missing red value, DMOD uses nearby red samples and the
change in green between those samples and the target position. It repeats
the calculation for blue. The reconstructed green channel supplies the fine
detail in both channels.

## X-Trans DMOD

Each row and column of the 6×6 X-Trans pattern contains both red and blue.
The Bayer model of one alternating colour difference per line no longer
applies. For full-resolution X-Trans images, vkraw uses `dmodx` on both
CPU and GPU regardless of the Bayer algorithm you select with `-a`.

1. Along each row and column, DMOD fits a quadratic curve to green and
   constant offsets for $R-G$ and $B-G$. A weighted least-squares fit
   gives a seven-tap filter for each position in the repeating pattern.
2. It combines four directional estimates from five samples each with
   a fifth estimate from the surrounding 7×7 pixels. Smoother colour
   differences give a direction more weight.
3. It blends the directional colour differences with a two-dimensional
   estimate smoothed by a 3×3 triangular filter. The measured samples
   remain unchanged until the post-filter runs.

X-Trans has no `diag` option because green samples along the diagonals
have uneven spacing.

## Lowpass and sharpen post-filter

By default, vkraw filters each channel after demosaicing, before converting
the interpolated values back to linear light. The nine-tap filter combines
a low-pass filter with adjustable sharpening.

The 1-D filter is the sum of two terms, applied across rows and then down
columns with phase-preserving reflected borders:

1. A raised-cosine low-pass filter flat from `0` to `0.25` cycles/pixel and
   rolling smoothly to exact zero at `0.5` cycles/pixel (the 2×2 Bayer grid
   Nyquist frequency where zipper, maze, and green-imbalance checkerboards
   live).
2. A zero-sum two-pixel second-difference sharpen term scaled by `k`
   (`--sharpen`, default `0.1`, range `0` to `1`, GUI slider `0` to `0.5`),
   contributing `(-k/4, +k/2, -k/4)` at offsets `(-2, 0, +2)`. Its frequency
   response is $k \sin^2(2\pi f)$, which peaks at `0.25` cycles/pixel and equals
   `0` at both DC (`0`) and the Bayer grid frequency (`0.5`).

<figure>
  <img src="../assets/postfilter-response.svg" alt="Frequency response of the 9-tap lowpass and sharpen post-filter">
  <figcaption>Exact magnitude response of the 9-tap post-filter from DC to 0.5 cycles/pixel across four `--sharpen` settings.</figcaption>
</figure>

Because the sharpen term vanishes at `0.5` cycles/pixel, raising `--sharpen`
restores crisp mid-band detail around `0.25` cycles/pixel without re-introducing
Bayer checkerboard artefacts. Setting `--sharpen 0` runs the pure raised-cosine
low-pass alone.

![Lowpass and sharpening change the slope and peak at a diagonal edge](../assets/lowpass-edge.svg)

The plots show scene-linear RGB values across the [same neutral edge](demosaic.md).
Sharpening raises the peak on the bright side. If you see a bright outline,
set `--sharpen 0` before trying `--lowpass off`.

Because the post-filter modifies measured photosites, pass `--lowpass off` when
you need exact measured photosites preserved or when comparing raw demosaic
reconstructions against published paper implementations. There is no sharpening
when `--lowpass off` is set.

```sh
vkraw frame.DNG -a dmod --sharpen 0.1 -o default.exr
vkraw frame.DNG -a dmod --sharpen 0 -o lowpass_only.exr
vkraw frame.DNG -a dmod --lowpass off -o unfiltered.exr
vkraw frame.DNG -a dmod:diag=0 -o no_diag.exr
```

### Post-filter on RGB and half-size sources

Sources that arrive already demosaiced (Blackmagic RAW, ProRes RAW or Blackmagic
RAW at a decoder downscale level, Canon sRAW, linear DNG) and half-size
demosaics (`half`, `halfcd`) also run the post-filter when `--lowpass true` is
active. Because those images have no remaining 2×2 Bayer grid carrier, the
low-pass attenuates the top octave of detail slightly and the sharpen term lifts
the mid band. On `half`, the filter runs in linear light because `half` bypasses
the demosaic transfer. On `halfcd` and RGB sources, it runs inside the
configured interpolation transfer.

## Fixed constants and reference

Bayer DMOD fixes `SPAN = 4`, 7-tap demodulation, roughness power `2`, diagonal
roughness span `1`, texture prior `0.02` (under the log transfer), fine exponent
`2`, and toe parameters `0.15`, `0.03`, and cap `2.2`. X-Trans DMOD fixes
`SPAN = 4`, window `7`, polynomial degree `2`, 2-D roughness scale `4`, and
roughness power `2`. Regression tests compare both implementations with the
project's Python references in `crates/core/tests/data/dmod-linear.csv` and
`crates/core/tests/data/dmodx-linear.csv`.
