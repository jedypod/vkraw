//! Axial (longitudinal) chromatic aberration correction by cross-channel
//! edge transfer.
//!
//! A lens focuses each wavelength at a different depth, so the three colour
//! channels are the same scene seen through three different blur kernels. At
//! a high-contrast edge the blurrier channel spills into the dark side and
//! falls short on the bright side: a saturated halo on one side, its
//! complement on the other, with a luminance component. Nothing in a scene
//! has that signature. Inside a window that straddles an edge, in a log
//! domain where a gain is an offset, a blurry channel `C` is to first order a
//! blurred affine function of a sharper channel `S`:
//!
//! ```text
//! C ≈ h ⊛ (a·S + b)      h a normalised blur, a and b constant over the window
//! ```
//!
//! Convolution with a normalised kernel preserves plateau values and the
//! zeroth moment, so `a` and `b` can be measured on versions of both channels
//! blurred well past the fringe width, where the difference between the
//! channels' own blurs no longer matters, and applied to `S` at full
//! resolution: `C' = a·S + b`. `C'` has `S`'s edge shape and `C`'s own levels
//! on both sides; the fringe disappears in chroma and luminance at once and
//! the blurrier channel's edge is restored to the sharper one's width. A
//! coloured object keeps its colour (its plateau is in `b`), a coloured thin
//! line too (its zeroth moment is in `a`).
//!
//! This is the local linear model of the guided filter (He, Sun & Tang 2010)
//! with the coefficients estimated at a coarse scale, used as a closed-form
//! cross-channel prior (Heide et al. 2013; Sun, Peng & Heidrich 2017).
//!
//! Specifics of this implementation:
//!
//! - Blur acts in linear light, so the coarse planes are `log(blur(linear))`;
//!   the fit and the transfer are affine in log.
//! - Per-window confidence: the fit's R², the reference's coarse standard
//!   deviation as a multiple of what noise alone gives, the reference being
//!   at least as sharp as the channel it corrects (post-demosaic only), and
//!   no clipped reference sample in the window. Coefficients are averaged over
//!   the windows containing a pixel, weighted by that confidence.
//! - Two robust rounds: samples whose first-round coarse residual is large
//!   against the window's own residual level, or whose linear residual is
//!   one-signed over twice the scale (a blur mismatch integrates to zero),
//!   are down-weighted in the second fit and left alone themselves.
//! - The change is fine-scale by construction: its component at twice the
//!   scale is removed in linear light, so a region's colour is held whatever
//!   the fit did.
//! - Two stages, radius/2 then radius: thin lines first, wide fringes after.
//!
//! [`correct_mosaic`] runs on a Bayer mosaic before demosaicing: the red and
//! blue photosites are half-resolution planes, green at those sites is the
//! mean of the four axial green neighbours, green sites are untouched.
//! [`correct`] runs on demosaiced RGB (X-Trans, RGB sources).
use crate::{
    image::{CfaImage, Interpolation, Linear, Plane, RgbImage, Size},
    transfer::DemosaicTransfer,
};
use anyhow::{Result, ensure};
use rayon::prelude::*;

pub const TOOLTIP: &str = "Correct axial (longitudinal) chromatic aberration: the purple and green \
    halos that a channel focused less sharply than the others leaves on high-contrast edges. Bayer \
    frames are corrected on the mosaic before highlight reconstruction and demosaicing; X-Trans and \
    RGB sources after the demosaic, between the lowpass and the sharpen term.";
pub const RADIUS_TOOLTIP: &str = "Widest fringe to correct, in pixels (half-width of the halo). \
    The correction runs at finer scales first and then at this one. 3 to 6 covers most lenses; \
    larger values reach wider bokeh fringes but start to mix fine coloured detail.";
pub const MODE_TOOLTIP: &str = "Edge transfer rewrites red and blue near edges as a locally affine \
    function of green, which removes the halo in colour and luminance on both sides of the edge and \
    gives the softer channel the sharper edge; it needs an edge that one such relation describes. \
    Spill removal only lowers red or blue where they bulge above the surrounding levels next to an \
    edge (purple, magenta or red halos on the dark side), never raises them, and works in dense \
    texture and next to clipped highlights where the transfer finds no fit. Both runs the transfer \
    and then the spill removal.";
pub const SHARP_GATE_TOOLTIP: &str = "Correct a channel only where it is measurably softer than \
    green (Bayer mosaic route; always on for demosaiced sources). Protects coloured fine detail on \
    frames where red and blue are as sharp as green, at the cost of missing fringes on edges too \
    fine for the measurement.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Transfer,
    Spill,
    Both,
}
impl Mode {
    pub const ALL: [Self; 3] = [Self::Both, Self::Transfer, Self::Spill];
    pub fn id(self) -> &'static str {
        match self {
            Self::Transfer => "transfer",
            Self::Spill => "spill",
            Self::Both => "both",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Transfer => "Edge transfer",
            Self::Spill => "Spill removal",
            Self::Both => "Both",
        }
    }
    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|m| m.id() == id)
    }
    pub fn transfer(self) -> bool {
        self != Self::Spill
    }
    pub fn spill(self) -> bool {
        self != Self::Transfer
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Widest fringe half-width, in full-resolution pixels.
    pub radius: f32,
    pub mode: Mode,
    /// Gate the mosaic route's transfer on the channel being softer than green.
    pub sharp_gate: bool,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            radius: 4.,
            mode: Mode::Both,
            sharp_gate: false,
        }
    }
}
impl Settings {
    pub const MAX_RADIUS: f32 = 16.;
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.radius.is_finite() && (1. ..=Self::MAX_RADIUS).contains(&self.radius),
            "axial CA radius must be between 1 and {} pixels",
            Self::MAX_RADIUS
        );
        Ok(())
    }
    /// The value recorded in output metadata.
    pub fn describe(&self) -> String {
        format!(
            "radius={}; mode={}; sharp-gate={}",
            crate::backend::widen(self.radius),
            self.mode.id(),
            self.sharp_gate
        )
    }
    /// The transfer stages, as multiples of the radius, fine to coarse: a
    /// third, finer stage keeps thin lines ahead of wide windows.
    pub fn stages(&self) -> &'static [f32] {
        if self.radius > 8. {
            &[0.25, 0.5, 1.0]
        } else {
            &[0.5, 1.0]
        }
    }
}

/// Edge presence: the reference's coarse standard deviation in the window,
/// in multiples of what white noise gives, that starts (fully) trusting it.
pub const EDGE_LO: f32 = 4.;
pub const EDGE_HI: f32 = 12.;
/// R² of the coarse fit that starts (fully) trusting a window.
pub const FIT_LO: f32 = 0.3;
pub const FIT_HI: f32 = 0.8;
/// One-signedness of the linear residual over the test scale that starts
/// (fully) rejecting a sample.
pub const OUTLIER_LO: f32 = 0.3;
pub const OUTLIER_HI: f32 = 0.7;
/// The residual tests and the fine-scale constraint use this multiple of sigma.
pub const TEST_SCALE: f32 = 2.;
/// Cauchy scale of the per-window robust reweighting, in window residual levels.
pub const ROBUST: f32 = 2.5;
/// Samples at or above this fraction of the clip level count as clipped.
pub const CLIP_FRACTION: f32 = 0.98;
/// Unclipped share of a window's samples that starts (fully) trusting its fit.
pub const VALID_LO: f32 = 0.3;
pub const VALID_HI: f32 = 0.6;
/// Spill removal: RMS gradient of the reference over the window, in stops
/// per pixel, that starts (fully) counting as an edge.
pub const SPILL_EDGE_LO: f32 = 0.1;
pub const SPILL_EDGE_HI: f32 = 0.3;
/// Spill removal: the light the excess over the plateau bound amounts to
/// starts (fully) counting at this multiple of the plane's noise.
pub const SPILL_SNR_LO: f32 = 2.;
pub const SPILL_SNR_HI: f32 = 4.;
pub const TOE: f32 = 1. / 1024.;
pub const EPS: f32 = 1e-6;

#[derive(Clone, Copy)]
struct Grid {
    w: usize,
    h: usize,
}
impl Grid {
    fn n(self) -> usize {
        self.w * self.h
    }
}

// ----------------------------------------------------------------- primitives

#[inline(always)]
fn toe_log(x: f32) -> f32 {
    x.signum() * (1. + x.abs() / TOE).log2()
}
#[inline(always)]
fn toe_exp(y: f32) -> f32 {
    y.signum() * (y.abs().exp2() - 1.) * TOE
}
#[inline(always)]
fn smoothstep(x: f32, lo: f32, hi: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn map(a: &[f32], f: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
    a.par_iter().map(|&x| f(x)).collect()
}
fn zip2(a: &[f32], b: &[f32], f: impl Fn(f32, f32) -> f32 + Sync) -> Vec<f32> {
    a.par_iter().zip(b).map(|(&x, &y)| f(x, y)).collect()
}

/// Mean over a (2r+1)² window, edges replicated. Separable; sums in f64.
fn box_mean(src: &[f32], g: Grid, r: usize) -> Vec<f32> {
    box_lanes::<1>(g, r, rows(src.as_chunks().0, g.w)).into_flattened()
}
/// [`box_mean`] of `C` planes at once, interleaved: `fill(y, row)` writes row
/// `y` of the planes, so products of planes need no plane of their own.
fn box_lanes<const C: usize>(
    g: Grid,
    r: usize,
    fill: impl Fn(usize, &mut [[f32; C]]) + Sync,
) -> Vec<[f32; C]> {
    let mut out = Vec::new();
    box_lanes_into(g, r, fill, &mut Vec::new(), &mut out);
    out
}
/// [`box_lanes`] into `out`, with `tmp` for the horizontal pass: both are
/// resized to the grid, so buffers passed again are reused.
fn box_lanes_into<const C: usize>(
    g: Grid,
    r: usize,
    fill: impl Fn(usize, &mut [[f32; C]]) + Sync,
    tmp: &mut Vec<[f32; C]>,
    out: &mut Vec<[f32; C]>,
) {
    let (w, h, r) = (g.w, g.h, r as isize);
    let inv = 1. / (2 * r + 1) as f64;
    // Horizontal pass.
    tmp.resize(g.n(), [0.; C]);
    tmp.par_chunks_mut(w).enumerate().for_each_init(
        || vec![[0f32; C]; w],
        |row, (y, dst)| {
            fill(y, row);
            let at = |x: isize| row[x.clamp(0, w as isize - 1) as usize];
            let mut sum = [0f64; C];
            for x in -r..=r {
                for (s, v) in sum.iter_mut().zip(at(x)) {
                    *s += v as f64;
                }
            }
            for (x, d) in dst.iter_mut().enumerate() {
                let x = x as isize;
                let (after, leaving) = (at(x + r + 1), at(x - r));
                for c in 0..C {
                    d[c] = (sum[c] * inv) as f32;
                    sum[c] += after[c] as f64 - leaving[c] as f64;
                }
            }
        },
    );
    // Vertical pass over row bands: each band starts its running sum from the
    // rows around its first row and then slides down, a whole row at a time.
    // The lanes are interleaved, so a row is `w·C` independent sums.
    const BAND: usize = 64;
    let wc = w * C;
    let tmp = tmp.as_flattened();
    let row = |y: isize| {
        let y = y.clamp(0, h as isize - 1) as usize;
        &tmp[y * wc..(y + 1) * wc]
    };
    out.resize(g.n(), [0.; C]);
    out.as_flattened_mut()
        .par_chunks_mut(wc * BAND)
        .enumerate()
        .for_each(|(band, dst)| {
            let y0 = (band * BAND) as isize;
            let mut sum = vec![0f64; wc];
            for y in y0 - r..=y0 + r {
                for (s, v) in sum.iter_mut().zip(row(y)) {
                    *s += *v as f64;
                }
            }
            for (dy, dst) in dst.chunks_mut(wc).enumerate() {
                let y = y0 + dy as isize;
                let (after, leaving) = (row(y + r + 1), row(y - r));
                for i in 0..wc {
                    dst[i] = (sum[i] * inv) as f32;
                    sum[i] += after[i] as f64 - leaving[i] as f64;
                }
            }
        });
}
/// A fill for [`box_lanes`] that copies rows of interleaved planes.
fn rows<const C: usize>(src: &[[f32; C]], w: usize) -> impl Fn(usize, &mut [[f32; C]]) + Sync {
    move |y, row| row.copy_from_slice(&src[y * w..(y + 1) * w])
}

/// Radius of each of the three box passes that approximate a Gaussian of sigma.
pub fn box_radius(sigma: f32) -> usize {
    (((sigma * sigma * 12. / 3. + 1.).sqrt() / 2. - 0.5)
        .round()
        .max(1.)) as usize
}
/// Approximate Gaussian blur of `C` interleaved planes, filled as in
/// [`box_lanes`]: three box passes.
fn blur<const C: usize>(
    g: Grid,
    sigma: f32,
    fill: impl Fn(usize, &mut [[f32; C]]) + Sync,
) -> Vec<[f32; C]> {
    let r = box_radius(sigma);
    let (mut tmp, mut a, mut b) = (Vec::new(), Vec::new(), Vec::new());
    box_lanes_into(g, r, fill, &mut tmp, &mut a);
    box_lanes_into(g, r, rows(&a, g.w), &mut tmp, &mut b);
    box_lanes_into(g, r, rows(&b, g.w), &mut tmp, &mut a);
    a
}

/// Standard deviation that unit white noise shows in the window-variance
/// estimate after the coarse blur and a (2r+1)² window: `c(0)² − m²` with
/// `c` the 1-D autocovariance of the blurred noise and `m = Σ_d t(d) c(d)`,
/// `t(d) = (2r+1−|d|)/(2r+1)²` the fraction of sample pairs at lag d.
pub fn coarse_noise_factor(sigma: f32, r: usize) -> f32 {
    let b = box_radius(sigma);
    let box1 = vec![1f64 / (2 * b + 1) as f64; 2 * b + 1];
    let conv = |p: &[f64], q: &[f64]| {
        let mut out = vec![0f64; p.len() + q.len() - 1];
        for (i, x) in p.iter().enumerate() {
            for (j, y) in q.iter().enumerate() {
                out[i + j] += x * y;
            }
        }
        out
    };
    let k = conv(&conv(&box1, &box1), &box1);
    let c = conv(&k, &k); // symmetric, so no reversal needed
    let l = k.len() - 1;
    let n = (2 * r + 1) as isize;
    let mut m = 0f64;
    for d in -(n - 1)..n {
        if d.unsigned_abs() <= l {
            let t = (n - d.abs()) as f64 / (n * n) as f64;
            m += t * c[(l as isize + d) as usize];
        }
    }
    (c[l] * c[l] - m * m).max(0.).sqrt() as f32
}

/// Noise scale for the edge and residual gates on both CPU and GPU.
/// Flat regions can give a zero median absolute deviation even in a frame
/// with edges. Floor the scaled noise so the edge band has positive width
/// and a perfect fit never divides a zero residual by zero.
pub fn transfer_noise(noise_g: f32, sigma: f32, r: usize) -> f32 {
    (noise_g * coarse_noise_factor(sigma, r)).max(EPS)
}

/// Noise standard deviation of a log-domain plane: 1.4826 × the MAD of the
/// fine high-pass (plane minus its 3×3 mean) over a 4× subsample.
fn noise_level(l: &[f32], g: Grid) -> f32 {
    let sg = subsample_grid(g);
    let sub: Vec<f32> = (0..sg.h)
        .flat_map(|y| (0..sg.w).map(move |x| (x, y)))
        .map(|(x, y)| l[4 * y * g.w + 4 * x])
        .collect();
    subsample_noise(sub, sg)
}
fn subsample_grid(g: Grid) -> Grid {
    Grid {
        w: g.w.div_ceil(4),
        h: g.h.div_ceil(4),
    }
}
fn subsample_noise(sub: Vec<f32>, sg: Grid) -> f32 {
    let mean = box_mean(&sub, sg, 1);
    let mut hp: Vec<f32> = sub.iter().zip(&mean).map(|(a, b)| a - b).collect();
    let med = median(&mut hp);
    let mut dev: Vec<f32> = hp.iter().map(|v| (v - med).abs()).collect();
    1.4826 * median(&mut dev) * (9f32 / 8.).sqrt()
}
/// [`noise_level`] of a plane of `width` × `height` from its 4× subsample
/// alone, as a GPU pass gathers it: `sub` holds `ceil(width/4)` ×
/// `ceil(height/4)` samples, row by row.
pub fn noise_of_subsample(sub: Vec<f32>, width: usize, height: usize) -> Result<f32> {
    let sg = subsample_grid(Grid {
        w: width,
        h: height,
    });
    ensure!(
        sub.len() == sg.n() && sg.n() > 0,
        "noise subsample has {} samples, expected {}",
        sub.len(),
        sg.n()
    );
    Ok(subsample_noise(sub, sg))
}
/// The [`noise_level`] of `toe_log` of green at the sites of the colour at
/// offset (`ox`, `oy`) of a Bayer mosaic, which [`correct_mosaic`] measures on
/// the whole half-resolution plane, from the samples it reads only.
pub fn green_noise(mosaic: &[f32], size: Size, ox: usize, oy: usize) -> f32 {
    let (w, h) = (size.width, size.height);
    let g = half_grid(size, ox, oy);
    let sg = subsample_grid(g);
    let sub: Vec<f32> = (0..sg.h)
        .flat_map(|j| (0..sg.w).map(move |i| (i, j)))
        .map(|(i, j)| {
            let n = green_neighbours(mosaic, w, h, ox + 8 * i, oy + 8 * j);
            toe_log((n[0] + n[1] + n[2] + n[3]) * 0.25)
        })
        .collect();
    subsample_noise(sub, sg)
}
fn median(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.;
    }
    let mid = v.len() / 2;
    let (_, m, _) = v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    *m
}

/// Squared central-difference gradient magnitude of a plane.
fn gradient_energy(l: &[f32], g: Grid) -> Vec<f32> {
    let (w, h) = (g.w, g.h);
    let mut g2 = vec![0f32; g.n()];
    g2.par_chunks_mut(w).enumerate().for_each(|(y, dst)| {
        let row = &l[y * w..(y + 1) * w];
        let up = &l[y.saturating_sub(1) * w..];
        let down = &l[(y + 1).min(h - 1) * w..];
        for x in 0..w {
            let dx = if x == 0 {
                row[1.min(w - 1)] - row[0]
            } else if x == w - 1 {
                row[x] - row[x - 1]
            } else {
                (row[x + 1] - row[x - 1]) * 0.5
            };
            let dy = if y == 0 || y == h - 1 {
                down[x] - up[x]
            } else {
                (down[x] - up[x]) * 0.5
            };
            dst[x] = dx * dx + dy * dy;
        }
    });
    g2
}

/// Gradient energy over variance in a window: about 1/width² of the edges,
/// independent of contrast.
fn sharpness(l: &[f32], g: Grid, r: usize) -> Vec<f32> {
    let e = gradient_energy(l, g);
    box_lanes::<3>(g, r, |y, row| {
        let span = y * g.w..(y + 1) * g.w;
        for ((d, &e), &v) in row.iter_mut().zip(&e[span.clone()]).zip(&l[span]) {
            *d = [e, v, v * v];
        }
    })
    .par_iter()
    .map(|&[e, m, m2]| e / ((m2 - m * m).max(0.) + 1e-4))
    .collect()
}

/// Separable min (erode) or max (dilate) over a (2r+1)² window, edges
/// replicated.
fn minmax(src: &[f32], g: Grid, r: usize, dilate: bool) -> Vec<f32> {
    let (w, h) = (g.w, g.h);
    let pick = if dilate { f32::max } else { f32::min };
    let mut tmp = vec![0f32; g.n()];
    tmp.par_chunks_mut(w)
        .zip(src.par_chunks(w))
        .for_each(|(dst, row)| {
            for (x, d) in dst.iter_mut().enumerate() {
                let lo = x.saturating_sub(r);
                let hi = (x + r).min(w - 1);
                *d = row[lo..=hi].iter().copied().fold(row[x], pick);
            }
        });
    let mut out = vec![0f32; g.n()];
    out.par_chunks_mut(w).enumerate().for_each(|(y, dst)| {
        let lo = y.saturating_sub(r);
        let hi = (y + r).min(h - 1);
        dst.copy_from_slice(&tmp[y * w..(y + 1) * w]);
        for yy in lo..=hi {
            for (d, &v) in dst.iter_mut().zip(&tmp[yy * w..(yy + 1) * w]) {
                *d = pick(*d, v);
            }
        }
    });
    out
}

/// Remove a channel's spill: where `r = log k − log g` bulges above the
/// levels on both sides of an edge by less than the structuring element's
/// width, the bulge is a halo of the softer channel on the dark side (purple,
/// magenta or red), and `k` is lowered to the bound. A morphological opening
/// of the ratio gives the bound; it is smoothed so the element's shape stays
/// out of the result. One-signed: `k` is never raised, so a green halo (a
/// deficit) is left alone. Needs no fit, so it works in dense texture and
/// next to clipped areas; a clipped reference sample bounds conservatively,
/// since its ratio is inflated. `radius` in the planes' own pixels.
fn spill(
    lin_k: &[f32],
    lin_g: &[f32],
    g: Grid,
    radius: f32,
    clipped_k: Option<&[bool]>,
    clipped_g: Option<&[bool]>,
) -> Vec<f32> {
    let rad = (radius.round() as usize).max(1);
    let rw = ((2. * radius).round() as usize).max(1);
    let l_k = map(lin_k, toe_log);
    let l_g = map(lin_g, toe_log);
    let r = zip2(&l_k, &l_g, |k, g| k - g);
    let rs = box_mean(&r, g, 1);
    let bound = box_mean(
        &minmax(&minmax(&rs, g, rad, false), g, rad, true),
        g,
        (rad / 2).max(1),
    );
    let edge = map(&box_mean(&gradient_energy(&l_g, g), g, rw), |e| {
        // Sliding sums can drift just below zero after an edge leaves the window.
        smoothstep(e.max(0.).sqrt(), SPILL_EDGE_LO, SPILL_EDGE_HI)
    });
    // Spill is light that bled across the edge, so the excess has to be a
    // measurable amount of light: gate it against the plane's noise.
    let noise_k = noise_level(lin_k, g);
    (0..g.n())
        .into_par_iter()
        .map(|i| {
            let clipped = |c: Option<&[bool]>| c.is_some_and(|c| c[i]);
            if clipped(clipped_k) || clipped(clipped_g) {
                return lin_k[i];
            }
            let excess = (r[i] - bound[i]).max(0.);
            let light = lin_k[i] * (1. - (-excess).exp2());
            let gate = smoothstep(light / (noise_k + EPS), SPILL_SNR_LO, SPILL_SNR_HI);
            toe_exp(l_k[i] - excess * gate * edge[i])
        })
        .collect()
}

/// Weighted window means, variances and covariance of two planes.
#[derive(Clone, Copy)]
struct Moments {
    mk: f32,
    mg: f32,
    vk: f32,
    vg: f32,
    ckg: f32,
}
/// The [`Moments`] of `k` and `gp` weighted by `s`, from the six weighted
/// window sums taken in one pass.
fn weighted_stats(k: &[f32], gp: &[f32], s: &[f32], g: Grid, r: usize) -> Vec<Moments> {
    box_lanes::<6>(g, r, |y, row| {
        let span = y * g.w..(y + 1) * g.w;
        for (((d, &k), &gv), &s) in row
            .iter_mut()
            .zip(&k[span.clone()])
            .zip(&gp[span.clone()])
            .zip(&s[span])
        {
            *d = [s, s * k, s * gv, s * (k * k), s * (gv * gv), s * (k * gv)];
        }
    })
    .par_iter()
    .map(|&[n, sk, sg, skk, sgg, skg]| {
        let n = n + EPS;
        let (mk, mg) = (sk / n, sg / n);
        Moments {
            mk,
            mg,
            vk: (skk / n - mk * mk).max(0.),
            vg: (sgg / n - mg * mg).max(0.),
            ckg: skg / n - mk * mg,
        }
    })
    .collect()
}

/// Rewrite linear plane `lin_k` as a locally affine (in log) function of the
/// sharper plane `lin_g`. `radius` in the planes' own pixels; `noise_g` the
/// reference's log-domain noise. Returns the corrected linear plane.
#[allow(clippy::too_many_arguments)]
fn transfer(
    lin_k: &[f32],
    lin_g: &[f32],
    g: Grid,
    radius: f32,
    noise_g: f32,
    clipped_k: Option<&[bool]>,
    clipped_g: Option<&[bool]>,
    sharp_gate: bool,
) -> Vec<f32> {
    let sigma = radius;
    let rw = ((2. * radius).round() as usize).max(1);
    let ts = sigma * TEST_SCALE;
    let l_k = map(lin_k, toe_log);
    let l_g = map(lin_g, toe_log);
    let coarse_lin = blur::<2>(g, sigma, |y, row| {
        let span = y * g.w..(y + 1) * g.w;
        for ((d, &k), &gv) in row.iter_mut().zip(&lin_k[span.clone()]).zip(&lin_g[span]) {
            *d = [k, gv];
        }
    });
    let (lkc, lgc): (Vec<f32>, Vec<f32>) = coarse_lin
        .par_iter()
        .map(|&[k, gv]| (toe_log(k), toe_log(gv)))
        .unzip();
    drop(coarse_lin);
    let noise_c = transfer_noise(noise_g, sigma, rw);
    let g_sharp = sharp_gate.then(|| {
        let sg = sharpness(&l_g, g, rw);
        let sk = sharpness(&l_k, g, rw);
        zip2(&sg, &sk, |a, b| smoothstep(a / (b + EPS), 0.8, 1.2))
    });
    // Clipped samples of either plane take no part in the fit and are not
    // rewritten themselves; a window is trusted in proportion to its unclipped
    // share, so edges next to a clipped area are still corrected from the
    // samples the window does have.
    let valid = |i: usize| {
        let clipped = |c: Option<&[bool]>| c.is_some_and(|c| c[i]);
        if clipped(clipped_k) || clipped(clipped_g) {
            0.
        } else {
            1.
        }
    };
    let mut s: Vec<f32> = (0..g.n()).into_par_iter().map(valid).collect();
    let g_clip = (clipped_k.is_some() || clipped_g.is_some())
        .then(|| map(&box_mean(&s, g, rw), |f| smoothstep(f, VALID_LO, VALID_HI)));
    // The averaged coefficients and their weight: [a, b, Σw].
    let mut coef = Vec::new();
    for round in 0..2 {
        let st = weighted_stats(&lkc, &lgc, &s, g, rw);
        // Each window's fit and confidence, averaged over the windows
        // containing a pixel in one pass: [Σw, Σw·a, Σw·b].
        let fit = box_lanes::<3>(g, rw, |y, row| {
            for (x, d) in row.iter_mut().enumerate() {
                let i = y * g.w + x;
                let m = st[i];
                let a = m.ckg / (m.vg + EPS);
                let b = m.mk - a * m.mg;
                let r2 = m.ckg * m.ckg / ((m.vg + EPS) * (m.vk + EPS));
                let mut w = smoothstep(r2, FIT_LO, FIT_HI)
                    * smoothstep(m.vg.sqrt(), EDGE_LO * noise_c, EDGE_HI * noise_c);
                if let Some(gs) = &g_sharp {
                    w *= gs[i];
                }
                if let Some(gc) = &g_clip {
                    w *= gc[i];
                }
                *d = [w, w * a, w * b];
            }
        });
        coef = fit
            .par_iter()
            .map(|&[n, wa, wb]| [wa / (n + EPS), wb / (n + EPS), n])
            .collect();
        if round == 0 {
            // One-signedness of the linear residual over the test scale: a blur
            // mismatch integrates to zero, a structure the model cannot
            // describe does not.
            let nt = transfer_noise(noise_g, ts, rw);
            let q: Vec<f32> = blur::<2>(g, ts, |y, row| {
                for (x, d) in row.iter_mut().enumerate() {
                    let i = y * g.w + x;
                    let [a, b, _] = coef[i];
                    let r = valid(i) * (lin_k[i] - toe_exp(a * l_g[i] + b));
                    *d = [r, r.abs()];
                }
            })
            .par_iter()
            .map(|&[num, den]| num.abs() / (den + EPS) * smoothstep(den / (nt * 4.), 0., 1.))
            .collect();
            // Per-window robust reweighting against the window's own residual level.
            let rc: Vec<f32> = lkc
                .par_iter()
                .zip(&lgc)
                .zip(&coef)
                .map(|((&k, &gv), &[a, b, _])| k - a * gv - b)
                .collect();
            let level = map(&box_mean(&map(&rc, f32::abs), g, rw), |v| v + noise_c);
            s = q
                .par_iter()
                .zip(&rc)
                .zip(&level)
                .enumerate()
                .map(|(i, ((&q, &rc), &lv))| {
                    let s = 1. - smoothstep(q, OUTLIER_LO, OUTLIER_HI);
                    let t = rc / (ROBUST * lv);
                    valid(i) * s / (1. + t * t)
                })
                .collect();
        }
    }
    // A blur mismatch moves no light across the test scale, so the coarse
    // part of the change is never fringe: remove it. The removal is a gain,
    // not an offset, so that a dark pixel next to a bright edge gives back
    // its share of the light and not the edge's.
    let delta: Vec<f32> = coef
        .par_iter()
        .zip(&s)
        .enumerate()
        .map(|(i, (&[a, b, n], &s))| {
            let (l, w) = (l_k[i], n * s * valid(i));
            toe_exp(l + w * (a * l_g[i] + b - l)) - lin_k[i]
        })
        .collect();
    let ratio: Vec<f32> = blur::<2>(g, ts, |y, row| {
        let span = y * g.w..(y + 1) * g.w;
        for ((d, &dv), &k) in row.iter_mut().zip(&delta[span.clone()]).zip(&lin_k[span]) {
            *d = [dv, k];
        }
    })
    .par_iter()
    .map(|&[d, k]| d / (k + EPS))
    .collect();
    lin_k
        .par_iter()
        .zip(&delta)
        .zip(&ratio)
        .map(|((&k, &d), &c)| k + d - k * c)
        .collect()
}

// ----------------------------------------------------------- pre-demosaic

/// A channel's half-resolution plane and green at its sites.
struct HalfPlanes {
    ox: usize,
    oy: usize,
    grid: Grid,
    sites: Vec<f32>,
    green: Vec<f32>,
    /// The brightest of the four green neighbours: green at the site counts as
    /// clipped when any of them is.
    green_max: Vec<f32>,
}
/// The half-resolution grid of the photosites at (`ox`, `oy`) of a mosaic.
fn half_grid(size: Size, ox: usize, oy: usize) -> Grid {
    Grid {
        w: (size.width - ox).div_ceil(2),
        h: (size.height - oy).div_ceil(2),
    }
}
/// Index `i` of `n` samples with the edge sample's neighbour mirrored.
fn reflect(i: isize, n: usize) -> usize {
    if i < 0 {
        (-i) as usize
    } else if i >= n as isize {
        2 * n - 2 - i as usize
    } else {
        i as usize
    }
}
/// The four axial neighbours of the sample at (`x`, `y`): left, right, up, down.
fn green_neighbours(plane: &[f32], w: usize, h: usize, x: usize, y: usize) -> [f32; 4] {
    let up = reflect(y as isize - 1, h);
    let down = reflect(y as isize + 1, h);
    let left = reflect(x as isize - 1, w);
    let right = reflect(x as isize + 1, w);
    [
        plane[y * w + left],
        plane[y * w + right],
        plane[up * w + x],
        plane[down * w + x],
    ]
}
fn half_planes(plane: &[f32], size: Size, ox: usize, oy: usize) -> HalfPlanes {
    let w = size.width;
    let grid = half_grid(size, ox, oy);
    let mut sites = vec![0f32; grid.n()];
    let mut green = vec![0f32; grid.n()];
    let mut green_max = vec![0f32; grid.n()];
    sites
        .par_chunks_mut(grid.w)
        .zip(green.par_chunks_mut(grid.w))
        .zip(green_max.par_chunks_mut(grid.w))
        .enumerate()
        .for_each(|(j, ((s, gr), gm))| {
            let y = oy + 2 * j;
            for (i, ((s, gr), gm)) in s
                .iter_mut()
                .zip(gr.iter_mut())
                .zip(gm.iter_mut())
                .enumerate()
            {
                let x = ox + 2 * i;
                *s = plane[y * w + x];
                let n = green_neighbours(plane, w, size.height, x, y);
                *gr = (n[0] + n[1] + n[2] + n[3]) * 0.25;
                *gm = n[0].max(n[1]).max(n[2]).max(n[3]);
            }
        });
    HalfPlanes {
        ox,
        oy,
        grid,
        sites,
        green,
        green_max,
    }
}

/// Correct axial CA on a Bayer mosaic: red and blue photosites are rewritten
/// against green at their sites, green photosites are untouched.
/// `clipping` is the per-channel (R, G, B) clip level of the samples.
pub fn correct_mosaic(
    mosaic: &CfaImage<Linear>,
    clipping: [f32; 3],
    settings: &Settings,
) -> Result<Plane> {
    settings.validate()?;
    let pattern = mosaic
        .pattern
        .bayer()
        .ok_or_else(|| anyhow::anyhow!("axial CA mosaic correction needs a Bayer mosaic"))?;
    let size = mosaic.size();
    ensure!(
        size.width >= 16 && size.height >= 16,
        "mosaic too small for axial CA"
    );
    let mut out = mosaic.samples().to_vec();
    let offset = |colour: usize| {
        (0..2)
            .flat_map(|y| (0..2).map(move |x| (x, y)))
            .find(|&(x, y)| pattern.channel(x, y) == colour)
            .expect("Bayer pattern has every colour")
    };
    for colour in [0usize, 2] {
        let (ox, oy) = offset(colour);
        let hp = half_planes(mosaic.samples(), size, ox, oy);
        let g = hp.grid;
        let l_g = map(&hp.green, toe_log);
        let noise_g = noise_level(&l_g, g);
        let clip_k = clipping[colour] * CLIP_FRACTION;
        let clip_g = clipping[1] * CLIP_FRACTION;
        let clipped_k: Vec<bool> = hp.sites.iter().map(|&v| v >= clip_k).collect();
        let clipped_g: Vec<bool> = hp.green_max.iter().map(|&v| v >= clip_g).collect();
        let mut ck = hp.sites.clone();
        if settings.mode.transfer() {
            for &stage in settings.stages() {
                ck = transfer(
                    &ck,
                    &hp.green,
                    g,
                    settings.radius / 2. * stage,
                    noise_g,
                    Some(&clipped_k),
                    Some(&clipped_g),
                    settings.sharp_gate,
                );
            }
        }
        if settings.mode.spill() {
            ck = spill(
                &ck,
                &hp.green,
                g,
                settings.radius / 2.,
                Some(&clipped_k),
                Some(&clipped_g),
            );
        }
        for j in 0..g.h {
            let y = hp.oy + 2 * j;
            for i in 0..g.w {
                out[y * size.width + hp.ox + 2 * i] = ck[j * g.w + i];
            }
        }
    }
    Plane::new(size, out)
}

// ---------------------------------------------------------- post-demosaic

/// Correct axial CA on demosaiced RGB in the demosaic transfer domain.
/// `clipping` is the per-channel linear clip level, or None for 1.0.
pub fn correct(
    rgb: RgbImage<Interpolation>,
    transfer_curve: &dyn DemosaicTransfer,
    clipping: Option<[f32; 3]>,
    settings: &Settings,
) -> Result<RgbImage<Interpolation>> {
    settings.validate()?;
    let size = rgb.size();
    let g = Grid {
        w: size.width,
        h: size.height,
    };
    ensure!(g.w >= 16 && g.h >= 16, "image too small for axial CA");
    let clipping = clipping.unwrap_or([1.; 3]);
    let mut planes: [Vec<f32>; 3] = rgb.into_planes().map(|p| p.into_data());
    for p in planes.iter_mut() {
        transfer_curve.inverse(p);
    }
    let clipped: [Vec<bool>; 3] = std::array::from_fn(|k| {
        let c = clipping[k] * CLIP_FRACTION;
        planes[k].iter().map(|&v| v >= c).collect()
    });
    let logs: [Vec<f32>; 3] = std::array::from_fn(|k| map(&planes[k], toe_log));
    let noise: [f32; 3] = std::array::from_fn(|k| noise_level(&logs[k], g));
    if settings.mode.transfer() {
        // Green is never rewritten, so each channel reads its own plane and
        // green as they were at the start of the stage without a copy.
        for &stage in settings.stages() {
            for k in [0, 2] {
                planes[k] = transfer(
                    &planes[k],
                    &planes[1],
                    g,
                    settings.radius * stage,
                    noise[1],
                    Some(&clipped[k]),
                    Some(&clipped[1]),
                    true,
                );
            }
        }
    }
    if settings.mode.spill() {
        for k in [0, 2] {
            planes[k] = spill(
                &planes[k],
                &planes[1],
                g,
                settings.radius,
                Some(&clipped[k]),
                Some(&clipped[1]),
            );
        }
    }
    for p in planes.iter_mut() {
        transfer_curve.forward(p);
    }
    let [r, g2, b] = planes;
    RgbImage::from_planes([
        Plane::new(size, r)?,
        Plane::new(size, g2)?,
        Plane::new(size, b)?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toe_log_round_trips() {
        for x in [-0.01f32, 0., 1e-5, 0.3, 1., 7.] {
            assert!((toe_exp(toe_log(x)) - x).abs() <= 1e-6 * x.abs().max(1.));
        }
    }

    #[test]
    fn box_mean_is_a_window_average_with_replicated_edges() {
        let g = Grid { w: 5, h: 1 };
        let out = box_mean(&[1., 2., 3., 4., 5.], g, 1);
        let want = [(1. + 1. + 2.) / 3., 2., 3., 4., (4. + 5. + 5.) / 3.];
        for (o, w) in out.iter().zip(want) {
            assert!((o - w).abs() < 1e-6, "{out:?}");
        }
    }

    /// A bright plateau beside a dark one, red carrying a purple spill
    /// (an excess bump) on the dark side and a green deficit on the bright
    /// side. Spill removal takes the excess down and leaves the deficit and
    /// both plateaus alone.
    #[test]
    fn spill_removal_is_one_signed_and_holds_plateaus() {
        let g = Grid { w: 64, h: 32 };
        let mut green = vec![0f32; g.n()];
        let mut red = vec![0f32; g.n()];
        for y in 0..g.h {
            for x in 0..g.w {
                let bright = x >= 32;
                let gv = if bright { 0.8 } else { 0.05 };
                let mut rv = gv * 0.5;
                if (28..32).contains(&x) {
                    rv *= 3.; // spill: red bulges on the dark side
                }
                if (32..36).contains(&x) {
                    rv *= 0.5; // deficit on the bright side
                }
                green[y * g.w + x] = gv;
                red[y * g.w + x] = rv;
            }
        }
        let out = spill(&red, &green, g, 3., None, None);
        let at = |x: usize| out[16 * g.w + x];
        assert!(
            at(30) < red[16 * g.w + 30] * 0.6,
            "spill not removed: {}",
            at(30)
        );
        assert!(
            (at(34) - red[16 * g.w + 34]).abs() < 1e-6,
            "deficit changed"
        );
        assert!(
            (at(10) - red[16 * g.w + 10]).abs() < 1e-6,
            "dark plateau changed"
        );
        assert!(
            (at(50) - red[16 * g.w + 50]).abs() < 1e-6,
            "bright plateau changed"
        );
    }

    #[test]
    fn minmax_is_a_window_min_or_max() {
        let g = Grid { w: 5, h: 1 };
        let a = [3., 1., 4., 1., 5.];
        assert_eq!(minmax(&a, g, 1, false), vec![1., 1., 1., 1., 1.]);
        assert_eq!(minmax(&a, g, 1, true), vec![3., 4., 4., 5., 5.]);
    }

    /// The GPU route measures noise from samples it gathers, not from the
    /// half-resolution planes: the numbers must be the same.
    #[test]
    fn subsampled_noise_matches_the_plane_noise() {
        let size = Size::new(70, 54).unwrap();
        let plane: Vec<f32> = (0..size.pixels())
            .map(|i| {
                let h = (i as u32).wrapping_mul(0x9E37_79B1);
                0.2 + 0.1 * ((h >> 8) as f32 / (1 << 24) as f32)
            })
            .collect();
        for (ox, oy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let hp = half_planes(&plane, size, ox, oy);
            let l_g = map(&hp.green, toe_log);
            let want = noise_level(&l_g, hp.grid);
            assert!(want > 0.);
            assert_eq!(green_noise(&plane, size, ox, oy), want, "({ox}, {oy})");
            let (sw, sh) = (hp.grid.w.div_ceil(4), hp.grid.h.div_ceil(4));
            let sub = (0..sh)
                .flat_map(|y| (0..sw).map(move |x| (x, y)))
                .map(|(x, y)| hp.sites[4 * y * hp.grid.w + 4 * x])
                .collect();
            let want = noise_level(&hp.sites, hp.grid);
            assert_eq!(noise_of_subsample(sub, hp.grid.w, hp.grid.h).unwrap(), want);
        }
    }

    #[test]
    fn coarse_noise_factor_matches_the_prototype() {
        // Values printed by proto/axial_ca.py coarse_noise_factor.
        assert!((coarse_noise_factor(2., 4) - 0.08146).abs() < 2e-4);
        assert!((coarse_noise_factor(4., 8) - 0.04554).abs() < 2e-4);
        assert!((coarse_noise_factor(1., 2) - 0.13663).abs() < 2e-4);
    }
}
