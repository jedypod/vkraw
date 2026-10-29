//! DMOD: demosaicing by carrier demodulation of the colour difference. Port of
//! this project's reference, demosaic-dev/SCD_v1/src/demosaic_dmod/dmod.py
//! (2026-10-23), with its measured constants; float32, phase-preserving
//! reflected borders, all Bayer layouts. The lowpass/sharpen post-filter the
//! reference applies by default is the generic [`crate::postfilter`] step.
//! X-Trans frames run DMOD's X-Trans form ([`super::dmodx`]) instead.
//!
//! Along any row or column of a Bayer mosaic the colours alternate, so the
//! colour difference C − G between the line's chroma colour and green rides on
//! the Nyquist carrier (−1)^x. Demodulating it (multiply by the carrier,
//! low-pass with a 7-tap binomial whose even and odd taps each sum to one)
//! gives ΔH and ΔV, the colour difference at every pixel along rows and down
//! columns. At each red/blue photosite, four one-sided triangular means of Δ
//! over five pixels (N, S, W, E) are green candidates C − Δ, weighted by the
//! inverse square of their roughness (the sum of |first differences| over the
//! run). Four diagonal candidates, green alone interpolated along the diagonal
//! of greens beside the site, follow lines near 45°, held back on dense
//! texture by a prior from the relative pixel-scale contrast around the pixel,
//! relaxed on edges and lines by the fine ratio. Red and blue are green plus the colour difference interpolated
//! linearly on its own lattice, so all of their high frequencies are green's.
//!
//! Three passes, identical on CPU and GPU: texture row sums (diag only), green
//! at the chroma sites, chroma. ΔH and ΔV are recomputed where they are needed
//! (eleven values per side at a quarter of the pixels) rather than stored:
//! fewer bytes than two planes on either device. The 9x9 texture box is a row
//! sum pass and a column sum in the green pass, not a summed-area table: in
//! float32 a frame-wide table loses the precision these small sums need.
use crate::{
    backend::{
        Algorithm, DemosaicAlgorithm, Descriptor, DeviceKernel, DeviceLayout, Setting, SettingKind,
    },
    image::{
        BayerPattern, CfaImage, CfaKind, Interpolation, Plane, RgbImage, Size, extend_row, reflect,
    },
};
use anyhow::{Context, Result};
use rayon::prelude::*;
use std::sync::Arc;

#[derive(Debug, Clone, Copy)]
pub struct Dmod {
    /// The four diagonal green candidates (clean thin lines near 45°; held
    /// back on busy texture by the texture prior).
    pub diag: bool,
}
pub static DMOD: Dmod = Dmod { diag: true };
static SETTINGS: [Setting; 1] = [Setting {
    id: "diag",
    label: "Diagonal candidates",
    help: "Four more green candidates along the diagonals, which follow thin lines near 45° that the row and column estimates straddle; a texture prior holds them back where dense texture would alias through them. Bayer sensors only: X-Trans frames run DMOD without them.",
    kind: SettingKind::Bool,
    default: 1.,
    unit: "",
    slider: None,
}];

/// Demodulation low-pass [1 6 15 20 15 6 1]/32 with alternating signs: the
/// carrier (+1 at chroma sites, −1 at greens) folded into the taps, so the
/// filter runs on the mosaic itself. At a chroma site the demodulated value
/// `o` pixels away carries the carrier sign (−1)^o.
const DEMOD: [f32; 7] = [
    -1. / 32.,
    6. / 32.,
    -15. / 32.,
    20. / 32.,
    -15. / 32.,
    6. / 32.,
    -1. / 32.,
];
/// One-sided triangular mean over SPAN + 1 = 5 pixels, from the pixel outwards.
pub(super) const TRI: [f32; 5] = [5. / 15., 4. / 15., 3. / 15., 2. / 15., 1. / 15.];
/// Half-sample interpolator along a line of greens (6-tap Lagrange): the
/// diagonal candidates.
const HALF6: [f32; 6] = [
    3. / 256.,
    -25. / 256.,
    150. / 256.,
    150. / 256.,
    -25. / 256.,
    3. / 256.,
];
/// Guards the weights' division where every roughness is exactly zero.
const EPS: f32 = 1e-6;
/// Texture prior: the diagonals' weight halves at this relative pixel-scale
/// contrast (tuned under the log transfer; 0.03 under sRGB).
const DTEX: f32 = 0.02;
/// Half-width of the texture-density window.
const DTEXR: usize = 4;
/// Texture prior: the density times fine_ratio^FINE, so edges and lines a few
/// pixels wide relax it.
const FINE: i32 = 2;
/// Guards the fine ratio's division.
const FINE_EPS: f32 = 1e-12;
/// Green photosites in any 9x9 window centred on a chroma site, times the
/// reference's level floor 1e-4 per site (reflection keeps the Bayer phase, so
/// the count is exact at every border).
const LEVEL_FLOOR: f32 = 1e-4 * 40.;
/// Mosaic window the green pass reads: demodulation 3 + one-sided reach 5.
const REACH: usize = 8;
/// Rows per parallel band; each band pads its rows once.
const BAND: usize = 16;

impl DemosaicAlgorithm for Dmod {
    fn name(&self) -> &'static str {
        "dmod"
    }
    fn label(&self) -> &'static str {
        "DMOD"
    }
    fn description(&self) -> &'static str {
        "Carrier demodulation of the colour difference with a coherent blend of four sides and four diagonals; this project's method. X-Trans frames run its X-Trans form, a least-squares demodulation of both colour differences."
    }
    fn settings(&self) -> &'static [Setting] {
        &SETTINGS
    }
    fn setting_values(&self) -> Vec<f64> {
        vec![f64::from(u8::from(self.diag))]
    }
    fn configure(&self, values: &[f64]) -> Result<Algorithm> {
        crate::backend::check_settings(&SETTINGS, values)?;
        Ok(Arc::new(Dmod {
            diag: values[0] != 0.,
        }))
    }
    fn descriptor(&self) -> Descriptor {
        // Green at a chroma site reads the mosaic within 8 (demodulation 3,
        // one-sided reach 5; the diagonals and texture window reach 4 and 6);
        // red and blue read green at ±1: 9.
        Descriptor {
            halo: Some(9),
            // Texture row sums: three planes.
            scratch_bytes_per_pixel: 12,
            cfa: CfaKind::Bayer,
            device: Some(DeviceLayout {
                // Mosaic, two texture planes (the third reuses the red
                // plane, unwritten until the chroma pass), RGB and the readback.
                kernel: DeviceKernel::Dmod,
                bytes_per_pixel: 36,
                fixed_bytes: 32,
                padding: None,
            }),
            downsample: 1,
            linear: false,
        }
    }
    fn run_cpu(&self, input: &CfaImage<Interpolation>) -> Result<RgbImage<Interpolation>> {
        let mosaic = &input.plane;
        let phase = Phase::of(input.pattern.bayer().context("dmod needs a Bayer sensor")?);
        let texture = self.diag.then(|| texture_rows(mosaic, phase));
        let green = green_plane(mosaic, phase, texture.as_ref());
        drop(texture);
        let (red, blue) = chroma_planes(mosaic, &green, phase);
        RgbImage::from_planes([red, green, blue])
    }
}

/// Bayer phase as parities: a pixel is green when the parity of x + y equals
/// `green`; a chroma site is red when the parity of y equals `red_row`.
#[derive(Clone, Copy)]
struct Phase {
    green: usize,
    red_row: usize,
}
impl Phase {
    fn of(pattern: BayerPattern) -> Self {
        let green = (0..2)
            .flat_map(|y| (0..2).map(move |x| (x, y)))
            .find(|&(x, y)| pattern.channel(x, y) == 1)
            .map(|(x, y)| (x + y) & 1)
            .expect("Bayer green");
        let red_row = (0..2)
            .find(|&y| (0..2).any(|x| pattern.channel(x, y) == 0))
            .expect("red row");
        Self { green, red_row }
    }
    fn is_green(self, x: isize, y: isize) -> bool {
        ((x + y) & 1) as usize == self.green
    }
}

/// Rows `y0..y1` of `plane` with `ry` mirrored rows above and below and `rx`
/// mirrored columns on each side, as one buffer of stride `width + 2rx`.
/// Reflection has period 2(n − 1), so the Bayer phase continues outward.
fn band(plane: &Plane, y0: usize, y1: usize, ry: usize, rx: usize) -> (Vec<f32>, usize) {
    let Size {
        width: w,
        height: h,
    } = plane.size();
    let stride = w + 2 * rx;
    let mut out = vec![0f32; stride * (y1 - y0 + 2 * ry)];
    for (i, row) in out.chunks_exact_mut(stride).enumerate() {
        let sy = reflect((y0 + i) as isize - ry as isize, h);
        extend_row(&plane.data()[sy * w..(sy + 1) * w], rx, row);
    }
    (out, stride)
}
/// Band starts for a plane of `height` rows.
fn bands(height: usize) -> impl IndexedParallelIterator<Item = (usize, usize)> {
    (0..height.div_ceil(BAND))
        .into_par_iter()
        .map(move |b| (b * BAND, ((b + 1) * BAND).min(height)))
}

/// Pass 1 (diag only): at every pixel the 9-wide row sums of the texture
/// Laplacian |G − mean of the four diagonal greens|, of |G| and of the
/// two-pixel green steps (|G(2,0) − G(−2,0)| + |G(0,2) − G(0,−2)|)/4, all zero
/// at chroma sites, so a flat colour has no texture and the CFA's own chroma
/// modulation does not count. The green pass finishes the 9x9 box down columns.
fn texture_rows(mosaic: &Plane, phase: Phase) -> [Plane; 3] {
    let size = mosaic.size();
    let w = size.width;
    let r = DTEXR + 2;
    let mut lap_sum = vec![0f32; size.pixels()];
    let mut lvl_sum = vec![0f32; size.pixels()];
    let mut mid_sum = vec![0f32; size.pixels()];
    lap_sum
        .par_chunks_mut(w * BAND)
        .zip(lvl_sum.par_chunks_mut(w * BAND))
        .zip(mid_sum.par_chunks_mut(w * BAND))
        .zip(bands(size.height))
        .for_each(|(((lap_out, lvl_out), mid_out), (y0, y1))| {
            let (m, stride) = band(mosaic, y0, y1, 2, r);
            let span = w + 2 * DTEXR;
            let mut lap = vec![0f32; span];
            let mut lvl = vec![0f32; span];
            let mut mid = vec![0f32; span];
            for (i, ((lap_row, lvl_row), mid_row)) in lap_out
                .chunks_exact_mut(w)
                .zip(lvl_out.chunks_exact_mut(w))
                .zip(mid_out.chunks_exact_mut(w))
                .enumerate()
            {
                let y = y0 + i;
                let row = &m[(i + 2) * stride..(i + 3) * stride];
                let (above, below) = (&m[(i + 1) * stride..], &m[(i + 3) * stride..]);
                let (above2, below2) = (&m[i * stride..], &m[(i + 4) * stride..]);
                for (j, ((l, v), n)) in lap
                    .iter_mut()
                    .zip(lvl.iter_mut())
                    .zip(mid.iter_mut())
                    .enumerate()
                {
                    // Padded column j is image column j - DTEXR; in `row` it is j + 2.
                    let x = j as isize - DTEXR as isize;
                    let p = j + 2;
                    if phase.is_green(x, y as isize) {
                        let g = row[p];
                        let d = (above[p - 1] + above[p + 1] + below[p - 1] + below[p + 1]) / 4.;
                        *l = (g - d).abs();
                        *v = g.abs();
                        *n = ((row[p + 2] - row[p - 2]).abs() + (below2[p] - above2[p]).abs()) / 4.;
                    } else {
                        *l = 0.;
                        *v = 0.;
                        *n = 0.;
                    }
                }
                for x in 0..w {
                    lap_row[x] = lap[x..x + 2 * DTEXR + 1].iter().sum();
                    lvl_row[x] = lvl[x..x + 2 * DTEXR + 1].iter().sum();
                    mid_row[x] = mid[x..x + 2 * DTEXR + 1].iter().sum();
                }
            }
        });
    [
        Plane::new(size, lap_sum).expect("texture plane"),
        Plane::new(size, lvl_sum).expect("texture plane"),
        Plane::new(size, mid_sum).expect("texture plane"),
    ]
}

/// Pass 2: green everywhere; measured at green sites, blended at chroma sites.
fn green_plane(mosaic: &Plane, phase: Phase, texture: Option<&[Plane; 3]>) -> Plane {
    let size = mosaic.size();
    let (w, h) = (size.width, size.height);
    let mut green = vec![0f32; size.pixels()];
    green
        .par_chunks_mut(w * BAND)
        .zip(bands(h))
        .for_each(|(out, (y0, y1))| {
            let (m, stride) = band(mosaic, y0, y1, REACH, REACH);
            for (i, row) in out.chunks_exact_mut(w).enumerate() {
                let y = y0 + i;
                for (x, g) in row.iter_mut().enumerate() {
                    if phase.is_green(x as isize, y as isize) {
                        *g = mosaic.get(x, y);
                        continue;
                    }
                    let window = Window {
                        m: &m,
                        stride,
                        origin: (i + REACH) * stride + x + REACH,
                    };
                    let prior = texture.map(|[lap, lvl, mid]| {
                        let mut lap_sum = 0.;
                        let mut lvl_sum = 0.;
                        let mut mid_sum = 0.;
                        for dy in -(DTEXR as isize)..=DTEXR as isize {
                            let sy = reflect(y as isize + dy, h);
                            lap_sum += lap.get(x, sy);
                            lvl_sum += lvl.get(x, sy);
                            mid_sum += mid.get(x, sy);
                        }
                        let fine = lap_sum / (mid_sum + FINE_EPS);
                        let density = lap_sum / (lvl_sum + LEVEL_FLOOR) * fine.powi(FINE);
                        1. / (1. + (density / DTEX) * (density / DTEX))
                    });
                    // The 3x3 roughness mean reads the roughness of real
                    // neighbours (the reference mirrors that plane), so the
                    // neighbours' coordinates reflect, not the mosaic around them.
                    let neighbours = |i: usize, n: usize| -> [isize; 3] {
                        [-1, 0, 1].map(|d| reflect(i as isize + d, n) as isize - i as isize)
                    };
                    *g = green_at(window, prior, neighbours(x, w), neighbours(y, h));
                }
            }
        });
    Plane::new(size, green).expect("green plane")
}
/// The padded mosaic around one chroma site.
#[derive(Clone, Copy)]
struct Window<'a> {
    m: &'a [f32],
    stride: usize,
    origin: usize,
}
impl Window<'_> {
    #[inline]
    fn at(self, dx: isize, dy: isize) -> f32 {
        self.m[(self.origin as isize + dy * self.stride as isize + dx) as usize]
    }
    /// ΔH at `o` pixels along the row: the demodulated colour difference.
    #[inline]
    fn dh(self, o: isize) -> f32 {
        let mut d = 0.;
        for (k, t) in DEMOD.iter().enumerate() {
            d += t * self.at(o + k as isize - 3, 0);
        }
        if o & 1 == 0 { d } else { -d }
    }
    #[inline]
    fn dv(self, o: isize) -> f32 {
        let mut d = 0.;
        for (k, t) in DEMOD.iter().enumerate() {
            d += t * self.at(0, o + k as isize - 3);
        }
        if o & 1 == 0 { d } else { -d }
    }
}
/// Green at a chroma site: the roughness-weighted blend of the four one-sided
/// candidates and, with a texture `prior`, the four diagonal ones.
fn green_at(win: Window<'_>, prior: Option<f32>, nx: [isize; 3], ny: [isize; 3]) -> f32 {
    let c = win.at(0, 0);
    let mut est = [0f32; 8];
    let mut rough = [0f32; 8];
    // Sides N, S, W, E: one-sided triangular mean of Δ outwards along the
    // side and the sum of |first differences| over the same run.
    for (d, (vertical, sign)) in [(true, -1), (true, 1), (false, -1), (false, 1)]
        .into_iter()
        .enumerate()
    {
        let (e, z) = if vertical {
            one_sided(|o| win.dv(o), sign)
        } else {
            one_sided(|o| win.dh(o), sign)
        };
        est[d] = c - e;
        rough[d] = z;
    }
    let mut count = 4;
    // The diagonals' weight factor; the sides' is 1.
    let mut priors = [1f32; 8];
    if let Some(prior) = prior {
        // Diagonals NW, NE, SW, SE: along the diagonal through a chroma site
        // there is no green; the green diagonal beside it crosses at the
        // half-pixel point, where HALF6 along that line of greens (the two
        // nearest are one in the row, one in the column) gives green alone.
        // The roughness is in the sides' colour-difference terms: two
        // own-colour sites, two pixels apart, and the single difference
        // between their Δ, averaged over the 3x3 neighbourhood.
        for (d, (sx, sy)) in [(-1, -1), (1, -1), (-1, 1), (1, 1)].into_iter().enumerate() {
            let deltas = |ox: isize, oy: isize| {
                let d0 = win.at(ox, oy) - (win.at(ox + sx, oy) + win.at(ox, oy + sy)) / 2.;
                let (px, py) = (ox + 2 * sx, oy + 2 * sy);
                let d1 = win.at(px, py) - (win.at(px + sx, py) + win.at(px, py + sy)) / 2.;
                (d0, d1)
            };
            // t = 0 is (sx, 0), t = 1 is (0, sy): the line runs (sx, 0) + t·(−sx, sy).
            est[4 + d] = HALF6
                .iter()
                .enumerate()
                .map(|(k, h)| {
                    let t = k as isize - 2;
                    h * win.at(sx - t * sx, t * sy)
                })
                .sum();
            let mut z = 0.;
            for dx in nx {
                let mut column = 0.;
                for dy in ny {
                    let (a, b) = deltas(dx, dy);
                    column += (b - a).abs();
                }
                z += column;
            }
            rough[4 + d] = z / 9.;
        }
        count = 8;
        priors[4..].fill(prior);
    }
    // w_d ∝ prior_d / (z_d + ε)², as the bounded ratio ((z_min + ε)/(z_d + ε))².
    // A prior of exactly 1 leaves the product's bits unchanged.
    let zmin = rough[..count].iter().copied().fold(f32::INFINITY, f32::min);
    let (mut sum, mut total) = (0., 0.);
    for d in 0..count {
        let ratio = (zmin + EPS) / (rough[d] + EPS);
        let w = priors[d] * (ratio * ratio);
        sum += w * est[d];
        total += w;
    }
    sum / total
}

/// A one-sided run of a Δ given by `at(offset)` towards `sign`: the [`TRI`]
/// mean over five pixels outwards and the sum of |first differences|.
#[inline]
pub(super) fn one_sided(at: impl Fn(isize) -> f32, sign: isize) -> (f32, f32) {
    let mut here = at(0);
    let (mut estimate, mut rough) = (0., 0.);
    for (j, t) in TRI.iter().enumerate() {
        let next = at(sign * (j as isize + 1));
        estimate += t * here;
        rough += (next - here).abs();
        here = next;
    }
    (estimate, rough)
}

/// Pass 3: red and blue from the mosaic and green. The colour difference is
/// exact at own photosites; the greens between them along the own rows take
/// the mean of their two row neighbours, and every other row the mean of the
/// rows above and below (the four diagonal own sites at the opposite chroma).
fn chroma_planes(mosaic: &Plane, green: &Plane, phase: Phase) -> (Plane, Plane) {
    let size = mosaic.size();
    let (w, h) = (size.width, size.height);
    let mut red = vec![0f32; size.pixels()];
    let mut blue = vec![0f32; size.pixels()];
    red.par_chunks_mut(w * BAND)
        .zip(blue.par_chunks_mut(w * BAND))
        .zip(bands(h))
        .for_each(|((red_out, blue_out), (y0, y1))| {
            let (m, stride) = band(mosaic, y0, y1, 1, 1);
            let (g, _) = band(green, y0, y1, 1, 1);
            let diff = |p: usize| m[p] - g[p];
            for (i, (red_row, blue_row)) in red_out
                .chunks_exact_mut(w)
                .zip(blue_out.chunks_exact_mut(w))
                .enumerate()
            {
                let y = y0 + i;
                let red_row_here = (y & 1) == phase.red_row;
                for (x, (r, b)) in red_row.iter_mut().zip(blue_row.iter_mut()).enumerate() {
                    let p = (i + 1) * stride + x + 1;
                    let (same_row, other_row);
                    if phase.is_green(x as isize, y as isize) {
                        // Along the own row from the two row neighbours;
                        // across rows from the sites directly above and below.
                        let along = g[p] + (diff(p - 1) + diff(p + 1)) / 2.;
                        let across = g[p] + (diff(p - stride) + diff(p + stride)) / 2.;
                        (same_row, other_row) = (along, across);
                    } else {
                        // Own site: measured. Opposite site: the four diagonals.
                        let corners = g[p]
                            + ((diff(p - stride - 1) + diff(p - stride + 1)) / 2.
                                + (diff(p + stride - 1) + diff(p + stride + 1)) / 2.)
                                / 2.;
                        (same_row, other_row) = (m[p], corners);
                    }
                    if red_row_here {
                        *r = same_row;
                        *b = other_row;
                    } else {
                        *r = other_row;
                        *b = same_row;
                    }
                }
            }
        });
    (
        Plane::new(size, red).expect("red plane"),
        Plane::new(size, blue).expect("blue plane"),
    )
}
