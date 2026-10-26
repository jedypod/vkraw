//! DMODX: colour-difference demodulation for the Fujifilm X-Trans colour
//! filter array. Port of this project's reference, demosaic-dev/XTRANS_v1
//! (`demosaic_xtrans/algorithms/dmodx.py` with `fdc.py`, 2026-10-25), with its
//! default parameters and measured constants only; float32, phase-preserving
//! reflected borders, any X-Trans layout.
//!
//! Along an X-Trans row or column the colours repeat every six pixels in one
//! of two kinds of line, four greens in six (`G B G G R G`) or two
//! (`R G R B G B`), and both chroma colours occur in every line at irregular
//! places: there is no single colour difference riding on one carrier as on a
//! Bayer line. Within a 7-pixel window the mosaic is modelled as a quadratic
//! (the green) plus one offset at every red photosite (R − G) and one at every
//! blue (B − G). The weighted least-squares fit (triangle weights) is linear
//! in the samples, so for each line kind and phase it is a fixed pair of
//! 7-tap filters, computed once per layout. Run along rows and down columns
//! they give four dense planes ΔR, ΔB per axis: both colour differences at
//! every pixel. As in DMOD, four one-sided runs (N, S, W, E) of the pixel's
//! own Δ over five pixels are green candidates m − Δ, each with a roughness
//! (the sum of |first differences| of both colours' Δ along the run), blended
//! with weights ∝ 1/roughness² so the run that does not cross an edge wins.
//!
//! The four sides share a blind spot. The tile's green-against-magenta chroma
//! sits on carriers at 1/3 cycle per pixel along each axis and on both
//! diagonals; grey detail there is, to a 1-D demodulator, a smooth colour
//! difference of the same sign in R − G and B − G, invisible to the roughness,
//! and becomes green/magenta moiré. Two candidates that see the tile in 2-D
//! join the blend: the same least-squares fit over the 7x7 window with a 2-D
//! quadratic green (36 phase pairs of 7x7 filters; roughness 4 × the 3x3
//! variation, half the sum of |differences| to the eight neighbours, of its
//! two difference planes), and a multi-carrier demultiplexer
//! (FDC-X): each of the tile's unique chroma carriers (read off the 6x6 DFT of
//! the red and blue masks: four for C1 = R + B − 2G, two for C2 = R − B) is
//! demodulated on its own with a Gaussian of σ 2, the carriers of one chroma
//! are blended by inverse local energy (smoothed by a Gaussian of σ 3), so the
//! carriers luminance has invaded are discounted; luminance is the mosaic minus
//! the remodulated chroma and green = L − 2·C1/9. Its candidate is the colour
//! difference m − G it implies, with the 3x3 variation of that as roughness.
//!
//! The multi-carrier candidate costs about two thirds of the time; the `hq`
//! setting (on by default) can leave it out, five candidates in the blend.
//!
//! Chroma: R − G and B − G are exact at their own photosites. Elsewhere each
//! is the blend of the four sides' one-sided estimates with the green's own
//! weights, so it follows the direction the green chose; the share of the
//! weight the extra candidates took goes to the isotropic normalised
//! triangle fill (radius 2) of the exact differences. The result is smoothed
//! by the 3x3 triangle against the demodulation leak (exact differences kept),
//! and R = G + (R − G), B = G + (B − G); measured samples are kept.
//!
//! Passes, each over the rows of the padded mosaic in parallel (1 and 2 with
//! `hq` only): (1) the carrier energies, horizontally smoothed, one plane per carrier; (2) the
//! FDC-X colour difference (vertical energy smoothing, weights, remodulation;
//! the demodulated rows are recomputed rather than stored); (3) the four 1-D
//! and (4) the two 2-D Δ planes; (5) the blend: green, the sides' directional
//! R − G and B − G and the sides' share; (6) the chroma differences with the
//! fill; (7) the 3x3 smoothing and RGB, cropped. Carriers take six values per
//! axis (2πk/6): their phases come from tables, never per-pixel cosines.
//!
//! Borders: the mosaic is padded once by [`PAD`] with phase-preserving
//! mirrored indices (so the padded mosaic has the same layout) and every
//! plane is computed on the padded domain with plain mirroring at its edges.
//! [`PAD`] ≥ [`HALO`], so no output pixel sees those edges: the result is that
//! of the mosaic extended to infinity by phase-preserving reflection, as in
//! the reference, which pads by its reach.
//!
//! Memory: twelve float32 planes of the padded domain at the peak (the blend:
//! mosaic, six Δ, the FDC-X difference and four outputs); eleven without FDC-X.
use crate::{
    backend::{
        Algorithm, DemosaicAlgorithm, Descriptor, DeviceKernel, DeviceLayout, Padding, Setting,
        SettingKind,
    },
    image::{
        CfaImage, CfaKind, CfaPattern, Interpolation, Plane, RgbImage, Size, XTransPattern,
        reflect, reflect_phase,
    },
};
use anyhow::{Result, bail, ensure};
use rayon::prelude::*;
use std::{f64::consts::PI, sync::Arc};

/// Dependency radius of an output pixel on the mosaic. FDC-X: demodulation
/// lowpass 7 and energy smoothing 10 (17), its 3x3 variation 1 (18); hence the
/// blend weights and green 18 (the sides reach 3 + 5 = 8, the 2-D candidate
/// 3 + 1 = 4); the chroma fill 2 (20) and the 3x3 smoothing 1: 21.
pub const HALO: usize = 21;
/// Without the FDC-X candidate: the green 8 (the sides), the chroma fill 2
/// and the 3x3 smoothing 1: 11.
pub const FAST_HALO: usize = 11;
/// Transient bytes per pixel of the padded domain, (w + 48)(h + 48): twelve
/// float32 planes at the peak.
pub const SCRATCH_BYTES_PER_PIXEL: usize = 48;
/// Mosaic padding: the multiple of the tile period at or above [`HALO`].
const PAD: usize = HALO.div_ceil(PERIOD) * PERIOD;
const PERIOD: usize = XTransPattern::PERIOD;

/// Half-width of the demodulation window: 7 taps, every window holds both chromas.
const WIN: usize = 3;
const TAPS: usize = 2 * WIN + 1;
const AREA: usize = TAPS * TAPS;
/// One-sided reach of the side estimates.
const SPAN: usize = 4;
/// One-sided triangular mean over SPAN + 1 pixels, from the pixel outwards.
const SIDE: [f32; SPAN + 1] = [5. / 15., 4. / 15., 3. / 15., 2. / 15., 1. / 15.];
/// The sides N, S, W, E: (vertical, sign).
const SIDES: [(bool, isize); 4] = [(true, -1), (true, 1), (false, -1), (false, 1)];
/// Guards the blend's division where every roughness is exactly zero.
const EPS: f32 = 1e-6;
/// Roughness scale of the 2-D candidate.
const Z2D: f32 = 4.;
/// Roughness scale of the FDC-X candidate.
const ZFDC: f32 = 1.;
/// FDC-X chroma lowpass and energy smoothing (pixels).
const SIGMA: f64 = 2.;
const ESIG: f64 = 3.;
/// Guards the FDC-X energy weights (exponent p/2 = 1).
const FDC_EPS: f32 = 1e-9;
/// Radius of the isotropic chroma fill and of the chroma smoothing.
const FILL: usize = 2;
const SMOOTH: usize = 1;
const RED: usize = 0;
const GREEN: usize = 1;
const BLUE: usize = 2;

/// DMODX, this project's X-Trans demosaic.
#[derive(Debug, Clone, Copy)]
pub struct Dmodx {
    /// The multi-carrier (FDC-X) candidate in the blend.
    pub hq: bool,
}
pub static DMODX: Dmodx = Dmodx { hq: true };
static SETTINGS: [Setting; 1] = [Setting {
    id: "hq",
    label: "High quality",
    help: "The multi-carrier candidate, which removes the green/magenta moiré on fine grey detail at one third of a cycle per pixel and costs about half of the method's time; off trades that for speed.",
    kind: SettingKind::Bool,
    default: 1.,
    unit: "",
    slider: None,
}];
impl DemosaicAlgorithm for Dmodx {
    fn name(&self) -> &'static str {
        "dmodx"
    }
    fn label(&self) -> &'static str {
        "DMODX"
    }
    fn description(&self) -> &'static str {
        "The DMOD algorithm adapted to X-Trans sensors: least-squares demodulation of both colour differences, a multi-carrier candidate against the tile's colour moiré, and DMOD's roughness blend. X-Trans sensors only."
    }
    fn settings(&self) -> &'static [Setting] {
        &SETTINGS
    }
    fn setting_values(&self) -> Vec<f64> {
        vec![f64::from(u8::from(self.hq))]
    }
    fn configure(&self, values: &[f64]) -> Result<Algorithm> {
        crate::backend::check_settings(&SETTINGS, values)?;
        Ok(Arc::new(Dmodx {
            hq: values[0] != 0.,
        }))
    }
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            halo: Some(if self.hq { HALO } else { FAST_HALO }),
            // Twelve planes of the padded domain: 48 B per padded pixel, which
            // the halo makes a little more per pixel of a small tile.
            scratch_bytes_per_pixel: SCRATCH_BYTES_PER_PIXEL + 16,
            cfa: CfaKind::XTrans,
            device: Some(DeviceLayout {
                // Per pixel: the mosaic (whose buffer later takes blue) and
                // the RGB readback. Per padded pixel: the padded mosaic and
                // seven planes at the FDC-X peak (two complex demodulated
                // rows, the energy and four accumulators), five without it.
                kernel: DeviceKernel::Dmodx,
                bytes_per_pixel: 16 + self.padded_device_bytes(),
                // The tables and one parameter block per carrier.
                fixed_bytes: 4 * DeviceTables::LEN + 32 * DeviceTables::MAX_CARRIERS,
                padding: Some(Padding {
                    border: PAD,
                    bytes_per_pixel: self.padded_device_bytes(),
                }),
            }),
            downsample: 1,
            linear: false,
        }
    }
    fn run_cpu(&self, input: &CfaImage<Interpolation>) -> Result<RgbImage<Interpolation>> {
        match input.pattern {
            CfaPattern::XTrans(pattern) => run(&input.plane, pattern, self.hq),
            CfaPattern::Bayer(_) => bail!("dmodx needs an X-Trans sensor"),
        }
    }
}

impl Dmodx {
    /// Device bytes per pixel of the padded domain: float32 planes.
    fn padded_device_bytes(&self) -> usize {
        if self.hq { 32 } else { 24 }
    }
}

/// Demosaic an X-Trans mosaic whose origin has layout `pattern`, with the
/// FDC-X candidate when `hq`.
pub fn run(mosaic: &Plane, pattern: XTransPattern, hq: bool) -> Result<RgbImage<Interpolation>> {
    let size = mosaic.size();
    ensure!(
        size.width >= PERIOD && size.height >= PERIOD,
        "DMODX needs at least {PERIOD}x{PERIOD} pixels"
    );
    let t = Tables::new(pattern)?;
    let m = pad_mosaic(mosaic);
    let dfd = hq.then(|| fdc_difference(&m, &t));
    let lines = demodulate_lines(&m, &t);
    let window = demodulate_window(&m, &t);
    let [green, dr, db, share] = blend(&m, &t, &lines, &window, dfd.as_ref());
    drop((lines, window, dfd));
    let differences = chroma_differences(&m, &t, &green, [&dr, &db], &share);
    drop((dr, db, share));
    let [red, green, blue] = assemble(&m, &t, &green, &differences, size);
    RgbImage::from_planes([
        Plane::new(size, red.data)?,
        Plane::new(size, green.data)?,
        Plane::new(size, blue.data)?,
    ])
}

/// A pair of filters giving the red (R − G) and blue (B − G) offsets.
#[derive(Clone, Copy)]
struct Pair<const N: usize> {
    r: [f32; N],
    b: [f32; N],
}

/// A chroma carrier e^{2πi(ky·y + kx·x)/6} of the tile.
struct Carrier {
    ky: usize,
    kx: usize,
    /// 0 for C1 = R + B − 2G, 1 for C2 = R − B.
    kind: usize,
    /// 1/ρ, ρ the red mask's Fourier coefficient: C = Re(lowpass / ρ).
    inv_rho: (f32, f32),
    /// 2 Re(ρ e^{iφ}) at each tile phase [y][x]: the remodulation.
    remod: [[f32; PERIOD]; PERIOD],
}

/// Everything that depends only on the layout, built in f64 and stored as f32.
struct Tables {
    pattern: XTransPattern,
    /// Row filters [py][px]: the line kind of tile row py, phase px along it.
    rows: [[Pair<TAPS>; PERIOD]; PERIOD],
    /// Column filters [py][px]: the line kind of tile column px, phase py.
    columns: [[Pair<TAPS>; PERIOD]; PERIOD],
    /// 2-D window filters [py][px], taps row by row.
    window: Box<[[Pair<AREA>; PERIOD]; PERIOD]>,
    carriers: Vec<Carrier>,
    /// e^{2πik/6} as (cos, sin).
    unit: [(f32, f32); PERIOD],
    lowpass: Vec<f32>,
    energy: Vec<f32>,
    fill: Vec<f32>,
    smooth: Vec<f32>,
    /// Denominator of the normalised fill for red and blue at each phase [py][px].
    fill_den: [[[f32; PERIOD]; PERIOD]; 2],
}
impl Tables {
    fn new(pattern: XTransPattern) -> Result<Self> {
        let zero = Pair {
            r: [0.; TAPS],
            b: [0.; TAPS],
        };
        let mut rows = [[zero; PERIOD]; PERIOD];
        let mut columns = [[zero; PERIOD]; PERIOD];
        for i in 0..PERIOD {
            rows[i] = line_filters(std::array::from_fn(|x| pattern.channel(x, i)))?;
            // Tile column i at phase py is the filter for pixel (i, py).
            let along_column = line_filters(std::array::from_fn(|y| pattern.channel(i, y)))?;
            for (row, pair) in columns.iter_mut().zip(along_column) {
                row[i] = pair;
            }
        }
        let carriers = carriers(pattern);
        ensure!(!carriers.is_empty(), "X-Trans tile without chroma carriers");
        let fill = triangle_taps(FILL);
        let fill_den = [RED, BLUE].map(|c| {
            std::array::from_fn(|py| {
                std::array::from_fn(|px| {
                    let mut den = 0f64;
                    for (v, tv) in fill.iter().enumerate() {
                        for (u, tu) in fill.iter().enumerate() {
                            if pattern.channel(px + u + PERIOD - FILL, py + v + PERIOD - FILL) == c
                            {
                                den += tu * tv;
                            }
                        }
                    }
                    den as f32
                })
            })
        });
        Ok(Self {
            pattern,
            rows,
            columns,
            window: window_filters(pattern)?,
            carriers,
            unit: std::array::from_fn(|k| {
                let (sin, cos) = (2. * PI * k as f64 / PERIOD as f64).sin_cos();
                (cos as f32, sin as f32)
            }),
            lowpass: gaussian_taps(SIGMA),
            energy: gaussian_taps(ESIG),
            fill: to_f32(&fill),
            smooth: to_f32(&triangle_taps(SMOOTH)),
            fill_den,
        })
    }
    /// The channels along tile row `y`, by phase.
    fn channels(&self, y: usize) -> [usize; PERIOD] {
        std::array::from_fn(|x| self.pattern.channel(x, y))
    }
}

fn to_f32(taps: &[f64]) -> Vec<f32> {
    taps.iter().map(|&t| t as f32).collect()
}
/// The layout tables flattened into one float32 array for a device kernel,
/// built by the same f64 code as the CPU's. Offsets, in floats, are those of
/// [`DeviceTables::LAYOUT`]; filters and carrier phases are indexed by tile
/// phase [py][px] like the CPU's, carriers in the CPU's order.
pub struct DeviceTables {
    pub data: Vec<f32>,
    /// The number of chroma carriers in use, at most [`Self::MAX_CARRIERS`].
    pub carriers: usize,
}
impl DeviceTables {
    /// The mosaic padding on each side, as the CPU's.
    pub const PAD: usize = PAD;
    /// The unique carriers of a 6x6 tile: 35 non-DC frequencies, 16 conjugate
    /// pairs and three that are their own conjugates.
    pub const MAX_CARRIERS: usize = 19;
    /// Per carrier: ky, kx, kind, 1/ρ (re, im) and the 6x6 remodulation.
    pub const CARRIER_STRIDE: usize = 5 + PERIOD * PERIOD;
    const LOWPASS_TAPS: usize = 2 * (3. * SIGMA) as usize + 3;
    const ENERGY_TAPS: usize = 2 * (3. * ESIG) as usize + 3;
    const PHASES: usize = PERIOD * PERIOD;
    const ROWS: usize = 0;
    const COLUMNS: usize = Self::ROWS + Self::PHASES * 2 * TAPS;
    const WINDOW: usize = Self::COLUMNS + Self::PHASES * 2 * TAPS;
    const FILL_DEN: usize = Self::WINDOW + Self::PHASES * 2 * AREA;
    const LOWPASS: usize = Self::FILL_DEN + 2 * Self::PHASES;
    const ENERGY: usize = Self::LOWPASS + Self::LOWPASS_TAPS;
    const FILL: usize = Self::ENERGY + Self::ENERGY_TAPS;
    const SMOOTH: usize = Self::FILL + 2 * FILL + 1;
    /// cos(2πk/6), then sin.
    const UNIT: usize = Self::SMOOTH + 2 * SMOOTH + 1;
    /// The channel (0 red, 1 green, 2 blue) at each tile phase.
    const CHANNEL: usize = Self::UNIT + 2 * PERIOD;
    const CARRIERS: usize = Self::CHANNEL + Self::PHASES;
    /// Floats in [`Self::data`], whatever the carrier count.
    pub const LEN: usize = Self::CARRIERS + Self::MAX_CARRIERS * Self::CARRIER_STRIDE;
    /// Every offset and size a device kernel needs, by name: filters
    /// [py][px][r, b][taps]; fill denominators [r, b][py][px].
    pub const LAYOUT: [(&'static str, usize); 18] = [
        ("PAD", PAD),
        ("TAPS", TAPS),
        ("AREA", AREA),
        ("ROWS", Self::ROWS),
        ("COLUMNS", Self::COLUMNS),
        ("WINDOW", Self::WINDOW),
        ("FILL_DEN", Self::FILL_DEN),
        ("LOWPASS", Self::LOWPASS),
        ("LOWPASS_TAPS", Self::LOWPASS_TAPS),
        ("ENERGY", Self::ENERGY),
        ("ENERGY_TAPS", Self::ENERGY_TAPS),
        ("FILL", Self::FILL),
        ("FILL_TAPS", 2 * FILL + 1),
        ("SMOOTH", Self::SMOOTH),
        ("UNIT", Self::UNIT),
        ("CHANNEL", Self::CHANNEL),
        ("CARRIERS", Self::CARRIERS),
        ("CARRIER_STRIDE", Self::CARRIER_STRIDE),
    ];
    /// The offset of carrier `k`'s entry.
    pub const fn carrier(k: usize) -> usize {
        Self::CARRIERS + k * Self::CARRIER_STRIDE
    }
    /// The tables of `pattern`.
    pub fn new(pattern: XTransPattern) -> Result<Self> {
        let t = Tables::new(pattern)?;
        ensure!(
            t.carriers.len() <= Self::MAX_CARRIERS,
            "X-Trans tile with {} carriers",
            t.carriers.len()
        );
        let mut data = Vec::with_capacity(Self::LEN);
        for filters in [&t.rows, &t.columns] {
            for pair in filters.iter().flatten() {
                data.extend(pair.r.iter().chain(&pair.b));
            }
        }
        for pair in t.window.iter().flatten() {
            data.extend(pair.r.iter().chain(&pair.b));
        }
        data.extend(t.fill_den.iter().flatten().flatten());
        for taps in [&t.lowpass, &t.energy, &t.fill, &t.smooth] {
            data.extend(taps);
        }
        data.extend(t.unit.iter().map(|u| u.0));
        data.extend(t.unit.iter().map(|u| u.1));
        data.extend((0..Self::PHASES).map(|i| pattern.channel(i % PERIOD, i / PERIOD) as f32));
        ensure!(data.len() == Self::CARRIERS, "DMOD-X device table layout");
        for c in &t.carriers {
            data.extend([
                c.ky as f32,
                c.kx as f32,
                c.kind as f32,
                c.inv_rho.0,
                c.inv_rho.1,
            ]);
            data.extend(c.remod.iter().flatten());
        }
        data.resize(Self::LEN, 0.);
        Ok(Self {
            data,
            carriers: t.carriers.len(),
        })
    }
}

/// Normalised Gaussian of `sigma` over radius int(3σ) + 1.
fn gaussian_taps(sigma: f64) -> Vec<f32> {
    let r = (3. * sigma) as isize + 1;
    let k: Vec<f64> = (-r..=r)
        .map(|u| (-0.5 * (u as f64 / sigma).powi(2)).exp())
        .collect();
    let sum: f64 = k.iter().sum();
    k.iter().map(|v| (v / sum) as f32).collect()
}
/// Normalised triangle 1, 2, .., radius + 1, .., 2, 1.
fn triangle_taps(radius: usize) -> Vec<f64> {
    let k: Vec<f64> = (0..=2 * radius)
        .map(|i| (radius + 1 - i.abs_diff(radius)) as f64)
        .collect();
    let sum: f64 = k.iter().sum();
    k.iter().map(|v| v / sum).collect()
}

/// The 1-D demodulation filters of one line kind (`line`: the six channels
/// along it), one pair per phase of the centre pixel: the weighted
/// least-squares red and blue offsets over u = −3..3 with green 1, u, u² and
/// triangle weights 1 − |u|/4.
fn line_filters(line: [usize; PERIOD]) -> Result<[Pair<TAPS>; PERIOD]> {
    let weights: [f64; TAPS] =
        std::array::from_fn(|k| 1. - k.abs_diff(WIN) as f64 / (WIN + 1) as f64);
    let mut out = [Pair {
        r: [0.; TAPS],
        b: [0.; TAPS],
    }; PERIOD];
    for (p, pair) in out.iter_mut().enumerate() {
        let design: [[f64; 5]; TAPS] = std::array::from_fn(|k| {
            let u = k as f64 - WIN as f64;
            let c = line[(p + k + PERIOD - WIN) % PERIOD];
            [1., u, u * u, indicator(c == RED), indicator(c == BLUE)]
        });
        *pair = offset_filters(&design, &weights)?;
    }
    Ok(out)
}
/// The 2-D counterpart of [`line_filters`]: for every tile phase, the 7x7
/// window with green a 2-D polynomial of total degree 2 and separable
/// triangle weights.
fn window_filters(pattern: XTransPattern) -> Result<Box<[[Pair<AREA>; PERIOD]; PERIOD]>> {
    let offset = |k: usize| k as f64 - WIN as f64;
    let weights: [f64; AREA] = std::array::from_fn(|s| {
        let tri = |k: usize| 1. - k.abs_diff(WIN) as f64 / (WIN + 1) as f64;
        tri(s % TAPS) * tri(s / TAPS)
    });
    let mut out = Box::new(
        [[Pair {
            r: [0.; AREA],
            b: [0.; AREA],
        }; PERIOD]; PERIOD],
    );
    for (py, row) in out.iter_mut().enumerate() {
        for (px, pair) in row.iter_mut().enumerate() {
            let design: [[f64; 8]; AREA] = std::array::from_fn(|s| {
                let (i, j) = (s % TAPS, s / TAPS);
                let (ux, uy) = (offset(i), offset(j));
                let c = pattern.channel(px + i + PERIOD - WIN, py + j + PERIOD - WIN);
                [
                    1.,
                    uy,
                    uy * uy,
                    ux,
                    ux * uy,
                    ux * ux,
                    indicator(c == RED),
                    indicator(c == BLUE),
                ]
            });
            *pair = offset_filters(&design, &weights)?;
        }
    }
    Ok(out)
}
fn indicator(b: bool) -> f64 {
    if b { 1. } else { 0. }
}
/// The weighted least-squares estimates of the last two parameters (the red
/// and blue offsets) as filters on the samples: rows N − 2 and N − 1 of
/// (XᵀWX)⁻¹XᵀW. The normal matrix is symmetric, so row k of its inverse is
/// the solution of (XᵀWX) z = e_k.
fn offset_filters<const N: usize, const S: usize>(
    design: &[[f64; N]; S],
    weights: &[f64; S],
) -> Result<Pair<S>> {
    let mut normal = [[0f64; N]; N];
    for (x, w) in design.iter().zip(weights) {
        for (row, xi) in normal.iter_mut().zip(x) {
            for (a, xj) in row.iter_mut().zip(x) {
                *a += w * xi * xj;
            }
        }
    }
    let filter = |k: usize| -> Result<[f32; S]> {
        let z = solve(normal, std::array::from_fn(|i| indicator(i == k)))?;
        Ok(std::array::from_fn(|s| {
            let x: f64 = design[s].iter().zip(&z).map(|(x, z)| x * z).sum();
            (weights[s] * x) as f32
        }))
    };
    Ok(Pair {
        r: filter(N - 2)?,
        b: filter(N - 1)?,
    })
}
/// Gaussian elimination with partial pivoting.
fn solve<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Result<[f64; N]> {
    let scale = a.iter().flatten().fold(0f64, |m, v| m.max(v.abs()));
    for col in 0..N {
        let pivot = (col..N)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .unwrap_or(col);
        ensure!(
            a[pivot][col].abs() > 1e-12 * scale,
            "singular X-Trans least-squares system"
        );
        a.swap(col, pivot);
        b.swap(col, pivot);
        let (pivot_row, pivot_b) = (a[col], b[col]);
        for (row, bi) in a.iter_mut().zip(b.iter_mut()).skip(col + 1) {
            let f = row[col] / pivot_row[col];
            for (v, p) in row.iter_mut().zip(pivot_row).skip(col) {
                *v -= f * p;
            }
            *bi -= f * pivot_b;
        }
    }
    let mut x = [0f64; N];
    for row in (0..N).rev() {
        let s: f64 = (row + 1..N).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - s) / a[row][row];
    }
    Ok(x)
}

/// The unique chroma carriers of the tile, read off the 6x6 DFT of its red and
/// blue masks: one of each conjugate pair, scanned in (ky, kx) order, DC and
/// (numerically) empty frequencies skipped. A carrier is C1 when the red and
/// blue coefficients agree (Re(ρ_R·conj ρ_B) > 0), C2 when they oppose.
fn carriers(pattern: XTransPattern) -> Vec<Carrier> {
    let phase = |k: usize| 2. * PI * (k % PERIOD) as f64 / PERIOD as f64;
    let coefficient = |c: usize, ky: usize, kx: usize| {
        let (mut re, mut im) = (0f64, 0f64);
        for y in 0..PERIOD {
            for x in 0..PERIOD {
                if pattern.channel(x, y) == c {
                    let (sin, cos) = phase(ky * y + kx * x).sin_cos();
                    re += cos;
                    im -= sin;
                }
            }
        }
        let n = (PERIOD * PERIOD) as f64;
        (re / n, im / n)
    };
    let mut seen = [[false; PERIOD]; PERIOD];
    let mut out = Vec::new();
    for ky in 0..PERIOD {
        for kx in 0..PERIOD {
            let rho = coefficient(RED, ky, kx);
            if (ky, kx) == (0, 0) || seen[ky][kx] || rho.0.hypot(rho.1) < 1e-12 {
                continue;
            }
            seen[ky][kx] = true;
            seen[(PERIOD - ky) % PERIOD][(PERIOD - kx) % PERIOD] = true;
            let blue = coefficient(BLUE, ky, kx);
            let kind = usize::from(rho.0 * blue.0 + rho.1 * blue.1 <= 0.);
            let norm = rho.0 * rho.0 + rho.1 * rho.1;
            out.push(Carrier {
                ky,
                kx,
                kind,
                inv_rho: ((rho.0 / norm) as f32, (-rho.1 / norm) as f32),
                remod: std::array::from_fn(|y| {
                    std::array::from_fn(|x| {
                        let (sin, cos) = phase(ky * y + kx * x).sin_cos();
                        (2. * (rho.0 * cos - rho.1 * sin)) as f32
                    })
                }),
            });
        }
    }
    out
}

/// A float32 plane of the padded domain, row-major.
struct Grid {
    width: usize,
    height: usize,
    data: Vec<f32>,
}
impl Grid {
    fn row(&self, y: usize) -> &[f32] {
        &self.data[y * self.width..][..self.width]
    }
    /// Row `y`, mirrored into the grid.
    fn row_at(&self, y: isize) -> &[f32] {
        self.row(reflect(y, self.height))
    }
}
/// `N` grids of `width` x `height`, filled row by row in parallel:
/// `fill(y, rows)` writes row `y` of each.
fn grids<const N: usize>(
    width: usize,
    height: usize,
    fill: impl Fn(usize, [&mut [f32]; N]) + Sync,
) -> [Grid; N] {
    let mut data: [Vec<f32>; N] = std::array::from_fn(|_| vec![0.; width * height]);
    let mut chunks = data.each_mut().map(|d| d.chunks_mut(width));
    let rows: Vec<[&mut [f32]; N]> = (0..height)
        .map(|_| chunks.each_mut().map(|c| c.next().unwrap_or_default()))
        .collect();
    rows.into_par_iter()
        .enumerate()
        .for_each(|(y, rows)| fill(y, rows));
    data.map(|data| Grid {
        width,
        height,
        data,
    })
}
/// `row` extended by `r` mirrored samples on each side.
fn extended(row: &[f32], r: usize) -> Vec<f32> {
    let n = row.len();
    (0..n + 2 * r)
        .map(|i| row[reflect(i as isize - r as isize, n)])
        .collect()
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
/// `out[x] = Σ taps[k]·ext[x + k]`: a centred filter on a row extended by its
/// radius, accumulated tap by tap so it vectorises along the row.
fn correlate(ext: &[f32], taps: &[f32], out: &mut [f32]) {
    out.fill(0.);
    for (k, t) in taps.iter().enumerate() {
        for (o, s) in out.iter_mut().zip(&ext[k..]) {
            *o += t * s;
        }
    }
}
/// `out = Σ taps[k]·grid row (y + k − r)`: a centred filter down the columns.
fn correlate_rows(grid: &Grid, y: usize, taps: &[f32], out: &mut [f32]) {
    let r = (taps.len() / 2) as isize;
    out.fill(0.);
    for (k, t) in taps.iter().enumerate() {
        let src = grid.row_at(y as isize + k as isize - r);
        for (o, s) in out.iter_mut().zip(src) {
            *o += t * s;
        }
    }
}

/// The mosaic padded by [`PAD`] with phase-preserving mirrored indices: a
/// mosaic of the same layout.
fn pad_mosaic(mosaic: &Plane) -> Grid {
    let Size {
        width: w,
        height: h,
    } = mosaic.size();
    let columns: Vec<usize> = (0..w + 2 * PAD)
        .map(|x| reflect_phase(x as isize - PAD as isize, w, PERIOD))
        .collect();
    let [m] = grids(w + 2 * PAD, h + 2 * PAD, |y, [row]| {
        let sy = reflect_phase(y as isize - PAD as isize, h, PERIOD);
        let src = &mosaic.data()[sy * w..][..w];
        for (o, &x) in row.iter_mut().zip(&columns) {
            *o = src[x];
        }
    });
    m
}

/// Row `y` of every carrier's demodulated band, Gaussian(σ 2)(m·e^{−ik·x}),
/// as (re, im): down the columns with the row phase e^{−i ky y} (once per
/// distinct ky), then along the row with e^{−i kx x}.
fn demodulated(m: &Grid, y: usize, t: &Tables) -> Vec<[Vec<f32>; 2]> {
    let w = m.width;
    let r = (t.lowpass.len() / 2) as isize;
    let mut vertical: [Option<[Vec<f32>; 2]>; PERIOD] = Default::default();
    t.carriers
        .iter()
        .map(|c| {
            let [vr, vi] = vertical[c.ky].get_or_insert_with(|| {
                let (mut re, mut im) = (vec![0f32; w], vec![0f32; w]);
                for (k, g) in t.lowpass.iter().enumerate() {
                    let sy = reflect(y as isize + k as isize - r, m.height);
                    let (cos, sin) = t.unit[(c.ky * sy) % PERIOD];
                    let (a, b) = (g * cos, -g * sin);
                    for ((re, im), s) in re.iter_mut().zip(im.iter_mut()).zip(m.row(sy)) {
                        *re += a * s;
                        *im += b * s;
                    }
                }
                [re, im]
            });
            // V·e^{−i kx x} = (vr cos + vi sin) + i (vi cos − vr sin).
            let phases: [(f32, f32); PERIOD] = std::array::from_fn(|x| t.unit[(c.kx * x) % PERIOD]);
            let (pr, pi): (Vec<f32>, Vec<f32>) = vr
                .iter()
                .zip(vi.iter())
                .zip(phases.iter().cycle())
                .map(|((&a, &b), &(cos, sin))| (a * cos + b * sin, b * cos - a * sin))
                .unzip();
            let (mut re, mut im) = (vec![0f32; w], vec![0f32; w]);
            correlate(&extended(&pr, r as usize), &t.lowpass, &mut re);
            correlate(&extended(&pi, r as usize), &t.lowpass, &mut im);
            [re, im]
        })
        .collect()
}

/// FDC-X's colour difference m − G: each carrier demodulated on its own, the
/// carriers of one chroma blended by inverse local energy, G = m − (the
/// remodulated chroma) − 2·C1/9.
fn fdc_difference(m: &Grid, t: &Tables) -> Grid {
    let (w, h) = (m.width, m.height);
    let n = t.carriers.len();
    let re = t.energy.len() / 2;
    // Pass 1: |band|², smoothed along the rows; carrier k at columns k·w.. of a row.
    let [energy] = grids(n * w, h, |y, [row]| {
        for ([lr, li], out) in demodulated(m, y, t).iter().zip(row.chunks_mut(w)) {
            let e: Vec<f32> = lr.iter().zip(li).map(|(a, b)| a * a + b * b).collect();
            correlate(&extended(&e, re), &t.energy, out);
        }
    });
    // Pass 2: smoothed down the columns, weights, chroma, remodulation.
    let [dfd] = grids(w, h, |y, [row]| {
        let bands = demodulated(m, y, t);
        let mut e = vec![0f32; n * w];
        correlate_rows(&energy, y, &t.energy, &mut e);
        let remod: Vec<&[f32; PERIOD]> = t.carriers.iter().map(|c| &c.remod[y % PERIOD]).collect();
        for (x, out) in row.iter_mut().enumerate() {
            let mut sums = [(0f32, 0f32); 2];
            for (k, (c, [lr, li])) in t.carriers.iter().zip(&bands).enumerate() {
                let weight = 1. / (e[k * w + x] + FDC_EPS);
                let estimate = lr[x] * c.inv_rho.0 - li[x] * c.inv_rho.1;
                sums[c.kind].0 += weight * estimate;
                sums[c.kind].1 += weight;
            }
            let chroma = sums.map(|(s, total)| if total > 0. { s / total } else { 0. });
            let modulated: f32 = t
                .carriers
                .iter()
                .zip(&remod)
                .map(|(c, r)| r[x % PERIOD] * chroma[c.kind])
                .sum();
            *out = modulated + 2. * chroma[0] / 9.;
        }
    });
    dfd
}

/// The four 1-D Δ planes: ΔR, ΔB along the rows, then down the columns.
fn demodulate_lines(m: &Grid, t: &Tables) -> [Grid; 4] {
    let (w, h) = (m.width, m.height);
    let [dr_h, db_h] = grids(w, h, |y, [dr, db]| {
        let ext = extended(m.row(y), WIN);
        let filters = t.rows[y % PERIOD].iter().cycle();
        for (((dr, db), window), f) in dr
            .iter_mut()
            .zip(db.iter_mut())
            .zip(ext.windows(TAPS))
            .zip(filters)
        {
            *dr = dot(&f.r, window);
            *db = dot(&f.b, window);
        }
    });
    let [dr_v, db_v] = grids(w, h, |y, [dr, db]| {
        for k in 0..TAPS {
            let src = m.row_at(y as isize + k as isize - WIN as isize);
            let filters = t.columns[y % PERIOD].iter().cycle();
            for (((dr, db), s), f) in dr.iter_mut().zip(db.iter_mut()).zip(src).zip(filters) {
                *dr += f.r[k] * s;
                *db += f.b[k] * s;
            }
        }
    });
    [dr_h, db_h, dr_v, db_v]
}

/// The two 2-D Δ planes from the 7x7 window regression.
fn demodulate_window(m: &Grid, t: &Tables) -> [Grid; 2] {
    grids(m.width, m.height, |y, [dr, db]| {
        for j in 0..TAPS {
            let ext = extended(m.row_at(y as isize + j as isize - WIN as isize), WIN);
            let filters = t.window[y % PERIOD].iter().cycle();
            for (((dr, db), window), f) in dr
                .iter_mut()
                .zip(db.iter_mut())
                .zip(ext.windows(TAPS))
                .zip(filters)
            {
                *dr += dot(&f.r[j * TAPS..][..TAPS], window);
                *db += dot(&f.b[j * TAPS..][..TAPS], window);
            }
        }
    })
}

/// A one-sided run (from DMOD) of a Δ given by `at(offset)`: the triangular
/// mean over SPAN + 1 pixels outwards and the sum of |first differences|.
#[inline]
fn one_sided(at: impl Fn(isize) -> f32, sign: isize) -> (f32, f32) {
    let (mut estimate, mut rough) = (0., 0.);
    for (j, t) in SIDE.iter().enumerate() {
        let o = sign * j as isize;
        let here = at(o);
        estimate += t * here;
        rough += (at(o + sign) - here).abs();
    }
    (estimate, rough)
}
/// Half the sum of |d(neighbour) − d| over the eight neighbours of the 3x3
/// window, symmetric under the image's flips and rotations so the result does
/// not depend on the sensor's orientation; `rows` are the rows above, at and
/// below, extended by one.
#[inline]
fn variation(rows: &[Vec<f32>; 3], x: usize) -> f32 {
    let [above, here, below] = rows;
    let d = here[x + 1];
    let total: f32 = [above, here, below]
        .iter()
        .flat_map(|row| row[x..x + 3].iter())
        .map(|v| (v - d).abs())
        .sum();
    total / 2.
}

/// The roughness blend of the green candidates (sides N, S, W, E, the 2-D
/// window, FDC-X when `dfd` is given) with w ∝ ((z_min + ε)/(z + ε))²,
/// normalised. Returns the green (measured at green sites), the sides'
/// weighted R − G and B − G and the sides' share of the weight.
fn blend(
    m: &Grid,
    t: &Tables,
    lines: &[Grid; 4],
    window: &[Grid; 2],
    dfd: Option<&Grid>,
) -> [Grid; 4] {
    let [dr_h, db_h, dr_v, db_v] = lines;
    let reach = SPAN + 1;
    grids(m.width, m.height, |y, [green, dr, db, share]| {
        let yi = y as isize;
        let along = [dr_h, db_h].map(|g| extended(g.row(y), reach));
        let down = [dr_v, db_v].map(|g| {
            (-(reach as isize)..=reach as isize)
                .map(|d| g.row_at(yi + d))
                .collect::<Vec<_>>()
        });
        let rows3 = |g: &Grid| [-1, 0, 1].map(|d| extended(g.row_at(yi + d), 1));
        let (wr, wb, fd) = (rows3(&window[0]), rows3(&window[1]), dfd.map(rows3));
        let channels = t.channels(y);
        let pixels = green
            .iter_mut()
            .zip(dr.iter_mut())
            .zip(db.iter_mut())
            .zip(share.iter_mut())
            .zip(m.row(y))
            .enumerate();
        for (x, ((((green, dr), db), share), &mv)) in pixels {
            let channel = channels[x % PERIOD];
            let own = usize::from(channel == BLUE);
            // Per candidate: (R − G, B − G) estimates and roughness.
            let mut est = [[0f32; 2]; 6];
            let mut z = [0f32; 6];
            for (d, &(vertical, sign)) in SIDES.iter().enumerate() {
                for colour in 0..2 {
                    let (e, rough) = if vertical {
                        one_sided(|o| down[colour][(o + reach as isize) as usize][x], sign)
                    } else {
                        one_sided(
                            |o| along[colour][(x as isize + reach as isize + o) as usize],
                            sign,
                        )
                    };
                    est[d][colour] = e;
                    z[d] += rough;
                }
            }
            est[4] = [wr[1][x + 1], wb[1][x + 1]];
            z[4] = Z2D * (variation(&wr, x) + variation(&wb, x));
            let n = match &fd {
                Some(fd) => {
                    est[5] = [fd[1][x + 1]; 2];
                    z[5] = ZFDC * variation(fd, x);
                    6
                }
                None => 5,
            };
            let (est, z) = (&est[..n], &z[..n]);
            let zmin = z.iter().copied().fold(f32::INFINITY, f32::min);
            let mut w = [0f32; 6];
            for (w, z) in w.iter_mut().zip(z) {
                let ratio = (zmin + EPS) / (z + EPS);
                *w = ratio * ratio;
            }
            let total: f32 = w.iter().sum();
            w.iter_mut().for_each(|w| *w /= total);
            *green = if channel == GREEN {
                mv
            } else {
                w.iter().zip(est).map(|(w, e)| w * (mv - e[own])).sum()
            };
            *dr = w[..4].iter().zip(est).map(|(w, e)| w * e[0]).sum();
            *db = w[..4].iter().zip(est).map(|(w, e)| w * e[1]).sum();
            *share = w[..4].iter().sum();
        }
    })
}

/// R − G and B − G before smoothing: the sides' directional estimate plus the
/// extra candidates' share of the normalised triangle fill (radius 2) of the
/// exact differences; the exact difference itself at the own photosites.
fn chroma_differences(
    m: &Grid,
    t: &Tables,
    green: &Grid,
    sides: [&Grid; 2],
    share: &Grid,
) -> [Grid; 2] {
    let w = m.width;
    grids(w, m.height, |y, [dr, db]| {
        // The masked exact differences summed down the columns, then along the row.
        let mut columns = [vec![0f32; w], vec![0f32; w]];
        for (k, tap) in t.fill.iter().enumerate() {
            let sy = reflect(y as isize + k as isize - FILL as isize, m.height);
            let channels = t.channels(sy);
            for (x, (mv, gv)) in m.row(sy).iter().zip(green.row(sy)).enumerate() {
                match channels[x % PERIOD] {
                    RED => columns[0][x] += tap * (mv - gv),
                    BLUE => columns[1][x] += tap * (mv - gv),
                    _ => {}
                }
            }
        }
        let channels = t.channels(y);
        for (c, (out, column)) in [dr, db].into_iter().zip(&columns).enumerate() {
            let mut fill = vec![0f32; w];
            correlate(&extended(column, FILL), &t.fill, &mut fill);
            let colour = [RED, BLUE][c];
            let den = &t.fill_den[c][y % PERIOD];
            let pixels = out
                .iter_mut()
                .zip(&fill)
                .zip(sides[c].row(y))
                .zip(share.row(y))
                .zip(m.row(y).iter().zip(green.row(y)))
                .enumerate();
            for (x, ((((out, num), side), share), (mv, gv))) in pixels {
                let fill = if channels[x % PERIOD] == colour {
                    mv - gv
                } else {
                    num / den[x % PERIOD].max(1e-12)
                };
                *out = side + (1. - share) * fill;
            }
        }
    })
}

/// RGB cropped to the input: R = G + the 3x3 triangle of R − G, likewise B,
/// with the measured samples kept.
fn assemble(m: &Grid, t: &Tables, green: &Grid, differences: &[Grid; 2], size: Size) -> [Grid; 3] {
    grids(size.width, size.height, |oy, [r, g, b]| {
        let y = oy + PAD;
        let smooth = differences.each_ref().map(|d| {
            let mut column = vec![0f32; d.width];
            correlate_rows(d, y, &t.smooth, &mut column);
            let mut out = vec![0f32; size.width];
            correlate(&column[PAD - SMOOTH..], &t.smooth, &mut out);
            out
        });
        let channels = t.channels(y);
        let (mrow, grow) = (&m.row(y)[PAD..], &green.row(y)[PAD..]);
        for (x, ((r, g), b)) in r.iter_mut().zip(g.iter_mut()).zip(b.iter_mut()).enumerate() {
            let channel = channels[(x + PAD) % PERIOD];
            *g = grow[x];
            *r = if channel == RED {
                mrow[x]
            } else {
                grow[x] + smooth[0][x]
            };
            *b = if channel == BLUE {
                mrow[x]
            } else {
                grow[x] + smooth[1][x]
            };
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const FUJI: &str = "GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG";

    fn close(actual: &[f32], expected: &[f64]) {
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (f64::from(*a) - e).abs() < 1e-7,
                "{actual:?} vs {expected:?}"
            );
        }
    }
    #[test]
    fn least_squares_filters_match_numpy() {
        // demod_filters / demod2d_filters of the reference (numpy pinv, float64).
        let t = Tables::new(XTransPattern::from_name(FUJI).unwrap()).unwrap();
        close(
            &t.rows[0][0].r,
            &[
                -0.449_612_403_100_775_05,
                1.,
                -0.441_860_465_116_279_13,
                -0.201_550_387_596_899_44,
                0.,
                0.069_767_441_860_465,
                0.023_255_813_953_488_337,
            ],
        );
        close(
            &t.rows[0][0].b,
            &[
                0.131_782_945_736_433_65,
                0.,
                -0.232_558_139_534_884,
                -0.527_131_782_945_737,
                1.,
                -0.279_069_767_441_860_85,
                -0.093_023_255_813_954,
            ],
        );
        // Tile column 1, phase 4.
        close(
            &t.columns[4][1].r,
            &[
                -0.055_555_555_555_555_54,
                0.,
                0.5,
                -0.888_888_888_888_886,
                0.5,
                0.,
                -0.055_555_555_555_555_87,
            ],
        );
        // Phase (row 2, column 3), window row 3; phase (5, 0), window row 0.
        close(
            &t.window[2][3].r[3 * TAPS..][..TAPS],
            &[
                -0.029_430_197_744_607_51,
                -0.003_863_150_834_686_64,
                -0.087_926_430_711_873,
                -0.115_375_775_266_159_36,
                0.216_691_166_352_811_96,
                -0.054_211_731_281_703_35,
                -0.025_832_653_885_914_68,
            ],
        );
        close(
            &t.window[5][0].b[..TAPS],
            &[
                -0.006_164_427_740_697_03,
                0.000_851_288_915_601_98,
                -0.019_696_291_954_356_24,
                -0.025_832_653_885_914_61,
                0.056_817_861_697_684_35,
                -0.011_256_183_681_659_8,
                -0.004_905_287_390_154_57,
            ],
        );
    }
    #[test]
    fn the_tile_has_four_c1_and_two_c2_carriers() {
        let carriers = carriers(XTransPattern::from_name(FUJI).unwrap());
        let found: Vec<_> = carriers.iter().map(|c| (c.ky, c.kx, c.kind)).collect();
        assert_eq!(
            found,
            [
                (0, 2, 0),
                (1, 3, 1),
                (2, 0, 0),
                (2, 2, 0),
                (2, 4, 0),
                (3, 1, 1)
            ]
        );
        // ρ(0, 2) = −0.0278 − 0.0481i: 1/ρ = −9 + 15.59i.
        let (re, im) = carriers[0].inv_rho;
        assert!((re + 9.).abs() < 1e-4 && (im - 15.588_457).abs() < 1e-4);
    }
}
