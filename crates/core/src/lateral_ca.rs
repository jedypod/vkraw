//! Lateral chromatic aberration correction on demosaiced camera RGB.
//!
//! A lens images each wavelength at a slightly different magnification, so
//! red and blue are the green image at slightly different scales about the
//! optical axis. This module measures, per channel, a displacement field
//! `d(p)` with `C(p + d(p)) = G(p)` and resamples red and blue with it. Green
//! is the reference and never changes.
//!
//! The measurement is one Lucas–Kanade least-squares step (Lucas & Kanade
//! 1981; Baker & Matthews 2004 for the symmetric-gradient form) restricted to
//! one degree of freedom along the line to the image centre, taken per tile
//! of a downsampled log analysis image, and fitted to a Brown-style radial
//! polynomial plus a translation. Only the low band of red and blue is
//! resampled: their high band comes from green during demosaicing and is
//! already aligned.
//!
//! Stages:
//! 1. Analysis: the analysis rectangle is downsampled by an even factor with a
//!    tent, encoded through a toe log (so a gain is an offset) and blurred.
//! 2. Tile levels: each tile's mean per channel over unclipped sites lifts
//!    every channel to the brightest, interpolated per site.
//! 3. Tile estimates: with `r = u·∇((G+C)/2)` and `Δ = G − C` smoothed like
//!    the gradient stencil, accumulate `ΣΔr`, `Σr²` and `Σr²·b` for each
//!    model basis function `b`.
//! 4. Fit: weighted least squares of `ΣΔr/Σr²` on `Σr²b/Σr²`, Huber
//!    reweighted, per channel.
//! 5. Warp: `C' = C − low(C) + warp(low(C))` in the signed log domain with
//!    Lanczos-3. Nothing is clipped.
//!
//! A device can run the downsample of stage 1 and the warp itself, leaving
//! the host [`estimate_from_downsampled`]; [`correct`] runs every stage here.
//! Bayer frames are corrected before demosaicing instead, by [`mosaic`].
pub mod mosaic;

use crate::{
    image::{Interpolation, Plane, Rect, RgbImage, Size},
    transfer::{self, BuiltinTransfer, DemosaicTransfer},
};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
};

pub const TOOLTIP: &str = "Correct lateral chromatic aberration: measure how far red and blue \
    sit from green along the line to the image centre, fit a radial model, and resample them to \
    align. Bayer frames are corrected on the mosaic before demosaicing, so CFA exports carry it \
    too; X-Trans frames after demosaicing, between the lowpass and the sharpen term.";

/// Peak bytes per site of the analysis rectangle beyond the RGB planes: the
/// analysis planes (3 planes at a quarter of the sites) and one low-band plane.
pub(crate) const BYTES_PER_PIXEL: usize = 8;
/// Peak bytes per site of the analysis rectangle that
/// [`estimate_from_downsampled`] holds: its three planes and the blur's two.
pub(crate) const MEASUREMENT_BYTES_PER_PIXEL: usize = 5;

const MIN_SIDE: usize = 32;
const ANALYSIS_MARGIN: usize = 8;
/// The analysis image's downsample. Two averages exactly one Bayer period,
/// and keeps the measurement in the band the warp moves.
pub const ANALYSIS_SCALE: usize = 2;
const TOE: f32 = 1. / 4096.;
const CLIP_LEVEL: f32 = 0.98;
const BLACK_LEVEL: f32 = 0.;
const FULL_COVERAGE: f64 = 0.95;
const COVERAGE_EPSILON: f64 = 1e-8;
const MIN_EVIDENCE: f64 = 1e-6;
/// Odd radial powers in the model: 1, 3, 5.
const TERMS: usize = 3;
/// Radial terms plus a translation.
const PARAMS: usize = TERMS + 2;
const IRLS_PASSES: usize = 4;
const HUBER: f64 = 1.5;
/// Sigma-1 binomial: the analysis blur and the band split of the warp.
const BINOMIAL: [f32; 5] = [1. / 16., 4. / 16., 6. / 16., 4. / 16., 1. / 16.];
const LANCZOS_LOBES: usize = 3;
pub const LANCZOS_TAPS: usize = 2 * LANCZOS_LOBES;
/// Fractions of a pixel the warp's taps are tabulated at; a source position
/// uses the nearest.
pub const LANCZOS_PHASES: usize = 1024;

/// Where a frame's model comes from. Every mode resamples the same way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// Measure every frame.
    #[default]
    Auto,
    /// Measure once per image sequence and reuse the solve for its frames:
    /// one lens, one field, and no frame-to-frame jitter of the correction.
    Sequence,
    /// A given solve.
    Fixed,
}

impl Mode {
    pub const ALL: [Self; 3] = [Self::Auto, Self::Sequence, Self::Fixed];
    pub fn id(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Sequence => "sequence",
            Self::Fixed => "fixed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    pub mode: Mode,
    /// Target tile side in analysis pixels.
    pub tile_size: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            mode: Mode::Auto,
            tile_size: 100,
        }
    }
}

impl Settings {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.tile_size >= 16,
            "lateral CA tile size must be at least 16"
        );
        Ok(())
    }

    pub fn describe(self) -> String {
        format!("{}; radial; tile={}", self.mode.id(), self.tile_size)
    }
}

/// A lens's field as ten dimensionless numbers, so one solve serves every
/// frame shot with the lens whatever the crop or output scale: per channel
/// `[k0, k1, k2, tx / R, ty / R]` of a [`Model`] about the sensor's centre
/// with `R` half its diagonal.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Solve {
    pub coeff: [[f64; PARAMS]; 2],
}

impl Solve {
    pub fn from_model(model: &Model) -> Self {
        let mut coeff = model.coeff;
        for c in &mut coeff {
            c[TERMS] /= model.radius as f64;
            c[TERMS + 1] /= model.radius as f64;
        }
        Self { coeff }
    }

    /// The model about `centre` with `radius`, in whatever pixels they are in.
    pub fn model(&self, centre: [f32; 2], radius: f32) -> Model {
        let mut coeff = self.coeff;
        for c in &mut coeff {
            c[TERMS] *= radius as f64;
            c[TERMS + 1] *= radius as f64;
        }
        Model {
            centre,
            radius,
            coeff,
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.coeff.iter().flatten().all(|v| v.is_finite()),
            "lateral CA model has a value that is not a number"
        );
        Ok(())
    }

    /// The ten numbers in a row: red's five, then blue's.
    pub fn numbers(&self) -> [f64; 2 * PARAMS] {
        std::array::from_fn(|i| self.coeff[i / PARAMS][i % PARAMS])
    }

    pub fn from_numbers(numbers: &[f64]) -> Result<Self> {
        ensure!(
            numbers.len() == 2 * PARAMS,
            "a lateral CA model is {} numbers, not {}",
            2 * PARAMS,
            numbers.len()
        );
        let solve = Self {
            coeff: std::array::from_fn(|c| std::array::from_fn(|j| numbers[c * PARAMS + j])),
        };
        solve.validate()?;
        Ok(solve)
    }
}

impl std::fmt::Display for Solve {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, v) in self.numbers().iter().enumerate() {
            if i > 0 {
                f.write_str(" ")?;
            }
            write!(f, "{v}")?;
        }
        Ok(())
    }
}

impl std::str::FromStr for Solve {
    type Err = anyhow::Error;
    /// Ten numbers separated by spaces or commas.
    fn from_str(s: &str) -> Result<Self> {
        let numbers = s
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|t| !t.is_empty())
            .map(|t| {
                t.parse::<f64>()
                    .map_err(|_| anyhow::anyhow!("'{t}' is not a number"))
            })
            .collect::<Result<Vec<f64>>>()?;
        Self::from_numbers(&numbers)
    }
}

/// A slot that the first frame of a sequence to measure fills, and every
/// frame after reads.
pub type Shared = Arc<OnceLock<Solve>>;

/// Where a frame's solve comes from.
#[derive(Clone, Default)]
pub enum Source {
    /// Measure the frame.
    #[default]
    Measure,
    Fixed(Solve),
    /// Measure unless another frame has, then use its solve.
    Shared(Shared),
    /// Frames keyed to the slot their sequence shares; a frame without a key
    /// is measured on its own.
    Keyed(Arc<Keyed>),
}

impl std::fmt::Debug for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Measure => f.write_str("Measure"),
            Self::Fixed(s) => write!(f, "Fixed({s})"),
            Self::Shared(s) => write!(f, "Shared({:?})", s.get()),
            Self::Keyed(_) => f.write_str("Keyed"),
        }
    }
}

impl PartialEq for Source {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Measure, Self::Measure) => true,
            (Self::Fixed(a), Self::Fixed(b)) => a == b,
            (Self::Shared(a), Self::Shared(b)) => Arc::ptr_eq(a, b),
            (Self::Keyed(a), Self::Keyed(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl Source {
    /// The frame's solve: `measure` runs only when nothing provides one.
    /// Frames sharing a slot all use the first solve stored in it.
    pub fn solve(&self, measure: impl FnOnce() -> Solve) -> Solve {
        match self {
            Self::Measure | Self::Keyed(_) => measure(),
            Self::Fixed(solve) => solve.clone(),
            Self::Shared(slot) => match slot.get() {
                Some(solve) => solve.clone(),
                // Measured without holding the slot: a pool worker waiting
                // inside one frame's measurement can take up another frame of
                // the sequence, which would then wait forever on the slot its
                // own thread holds. Frames that start together each measure,
                // and the first to finish sets the solve.
                None => {
                    let solve = measure();
                    slot.get_or_init(|| solve).clone()
                }
            },
        }
    }

    /// The solve this source already holds, if any.
    pub fn known(&self) -> Option<&Solve> {
        match self {
            Self::Fixed(solve) => Some(solve),
            Self::Shared(slot) => slot.get(),
            Self::Measure | Self::Keyed(_) => None,
        }
    }

    /// This source for one frame: a keyed source becomes that frame's
    /// sequence slot, or a measurement when it has none.
    pub fn for_frame(&self, input: &crate::source::FrameSource) -> Self {
        match self {
            Self::Keyed(keyed) => match (keyed.key)(input) {
                Some(key) => Self::Shared(keyed.slot(key)),
                None => Self::Measure,
            },
            other => other.clone(),
        }
    }
}

/// A frame's sequence key: None for a frame outside every sequence.
type Key = dyn Fn(&crate::source::FrameSource) -> Option<u64> + Send + Sync;

/// Sequence slots by key, made as frames arrive.
pub struct Keyed {
    key: Box<Key>,
    slots: Mutex<HashMap<u64, Shared>>,
}

impl Keyed {
    pub fn new(
        key: impl Fn(&crate::source::FrameSource) -> Option<u64> + Send + Sync + 'static,
    ) -> Self {
        Self::with_slots(key, HashMap::new())
    }

    /// Keyed to `slots` already held, such as a session's per-clip solves:
    /// a slot filled here stays filled for its holder, and a key without one
    /// gets a fresh slot.
    pub fn with_slots(
        key: impl Fn(&crate::source::FrameSource) -> Option<u64> + Send + Sync + 'static,
        slots: HashMap<u64, Shared>,
    ) -> Self {
        Self {
            key: Box::new(key),
            slots: Mutex::new(slots),
        }
    }

    fn slot(&self, key: u64) -> Shared {
        self.slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(key)
            .or_default()
            .clone()
    }
}

/// A frame's correction as a develop route runs it: [`correct`]'s area and
/// the sensor's centre and radius, in output pixels; the settings; and
/// where the solve comes from.
#[derive(Debug, Clone, PartialEq)]
pub struct Correction {
    pub area: Rect,
    /// The sensor's centre and half diagonal in the same pixels as `area`,
    /// which a [`Solve`] is about.
    pub centre: [f32; 2],
    pub radius: f32,
    pub settings: Settings,
    pub source: Source,
}

impl Correction {
    /// The model local to the analysis rectangle `rect`: the source's solve,
    /// or `measure` run about the sensor centre in `rect`'s pixels.
    pub fn resolve(&self, rect: Rect, measure: impl FnOnce([f32; 2], f32) -> Model) -> Model {
        let centre = self.local_centre(rect);
        self.source
            .solve(|| Solve::from_model(&measure(centre, self.radius)))
            .model(centre, self.radius)
    }
    /// [`Self::resolve`]'s model when the source already has a solve, so
    /// nothing needs measuring; None otherwise.
    pub fn known_model(&self, rect: Rect) -> Option<Model> {
        let centre = self.local_centre(rect);
        Some(self.source.known()?.model(centre, self.radius))
    }
    /// The sensor centre in `rect`'s pixels.
    fn local_centre(&self, rect: Rect) -> [f32; 2] {
        [
            self.centre[0] - rect.x as f32,
            self.centre[1] - rect.y as f32,
        ]
    }
}

/// Align red and blue with green inside the correction's area. Green and
/// everything outside the area stay as they are, though the analysis also
/// reads a margin around it.
pub fn correct(
    rgb: RgbImage<Interpolation>,
    transfer: &dyn DemosaicTransfer,
    correction: &Correction,
) -> Result<RgbImage<Interpolation>> {
    match local_model(&rgb, transfer, correction)? {
        Some(model) => resample(rgb, transfer, correction.area, &model),
        None => Ok(rgb),
    }
}

/// The first half of [`correct`] alone: the solve it would apply, measured
/// or taken from the correction's source (a shared source is filled with
/// it). None when the area is too small to measure.
pub fn measure(
    rgb: &RgbImage<Interpolation>,
    transfer: &dyn DemosaicTransfer,
    correction: &Correction,
) -> Result<Option<Solve>> {
    Ok(local_model(rgb, transfer, correction)?.map(|model| Solve::from_model(&model)))
}

/// The model [`correct`] resamples by, local to [`analysis`]'s rectangle.
fn local_model(
    rgb: &RgbImage<Interpolation>,
    transfer: &dyn DemosaicTransfer,
    correction: &Correction,
) -> Result<Option<Model>> {
    correction.settings.validate()?;
    let Some(rect) = analysis(correction.area, rgb.size())? else {
        return Ok(None);
    };
    Ok(Some(correction.resolve(rect, |centre, radius| {
        let planes = rgb
            .planes
            .each_ref()
            .map(|plane| downsample(plane, rect, ANALYSIS_SCALE, transfer));
        estimate_from_downsampled(planes, rect, correction.settings, centre, radius)
    })))
}

/// The rectangle `area` is measured over in an image of `size`, or None when
/// it is too small to measure and correction leaves the image as it is.
pub fn analysis(area: Rect, size: Size) -> Result<Option<Rect>> {
    let rect = analysis_rect(area.validate(size)?, size);
    Ok((rect.width >= MIN_SIDE && rect.height >= MIN_SIDE).then_some(rect))
}

/// Resample red and blue inside `area` by `model`, whose coordinates are
/// local to [`analysis`]'s rectangle: the second half of [`correct`].
pub fn resample(
    mut rgb: RgbImage<Interpolation>,
    transfer: &dyn DemosaicTransfer,
    area: Rect,
    model: &Model,
) -> Result<RgbImage<Interpolation>> {
    let Some(analysis) = analysis(area, rgb.size())? else {
        return Ok(rgb);
    };
    let native_log = transfer.builtin() == Some(BuiltinTransfer::Log);
    let table = lanczos_table();
    for (plane, channel) in [(0, 0), (2, 1)] {
        let low = low_band(&rgb.planes[plane], analysis, transfer);
        let warp = Warp {
            low: &low,
            w: analysis.width,
            h: analysis.height,
            model,
            channel,
            table: &table,
        };
        let stride = rgb.planes[plane].size().width;
        rgb.planes[plane]
            .data_mut()
            .par_chunks_mut(stride)
            .skip(area.y)
            .take(area.height)
            .enumerate()
            .for_each(|(y, row)| {
                let row = &mut row[area.x..area.x + area.width];
                if !native_log {
                    transfer.inverse_chunk(row);
                    transfer::LOG.forward(row);
                }
                warp.row([area.x - analysis.x, area.y - analysis.y + y], row);
                if !native_log {
                    transfer::LOG.inverse(row);
                    transfer.forward(row);
                }
            });
    }
    Ok(rgb)
}

/// `area` grown by the analysis margin, within the image.
fn analysis_rect(area: Rect, size: Size) -> Rect {
    let x = area.x.saturating_sub(ANALYSIS_MARGIN);
    let y = area.y.saturating_sub(ANALYSIS_MARGIN);
    Rect {
        x,
        y,
        width: (area.x + area.width + ANALYSIS_MARGIN).min(size.width) - x,
        height: (area.y + area.height + ANALYSIS_MARGIN).min(size.height) - y,
    }
}

/// Centre of analysis pixel `p` in rectangle-local output pixels.
fn analysis_to_full(p: f32, scale: usize) -> f32 {
    p * scale as f32 + (scale - 1) as f32 / 2.
}

/// Log with a toe, odd about black so negatives stay ordered below it.
fn toe_log(x: f32) -> f32 {
    let log = (TOE + x.abs()).log2();
    if x < 0. { 2. * TOE.log2() - log } else { log }
}

/// Analysis rows per band of the downsample and rows per band of the
/// low-band blur: enough rows that a band's halo is a small fraction of it.
const BAND_ROWS: usize = 32;

/// `rect` decoded to linear and downsampled by `scale` with a tent of width
/// `2·scale` centred on each block. Bands of analysis rows run in parallel;
/// each decodes and tents every source row it touches once, including the
/// `scale − 1` rows it shares with each neighbouring band.
fn downsample(
    plane: &Plane,
    rect: Rect,
    scale: usize,
    transfer: &dyn DemosaicTransfer,
) -> Vec<f32> {
    let (sw, sh) = (rect.width / scale, rect.height / scale);
    let stride = plane.size().width;
    let taps = tent(scale);
    let half = scale / 2;
    let source = |p: usize, k: usize, n: usize| (p * scale + k).saturating_sub(half).min(n - 1);
    let mut out = vec![0f32; sw * sh];
    out.par_chunks_mut(sw * BAND_ROWS)
        .enumerate()
        .for_each_init(
            || (vec![0f32; rect.width], Vec::new()),
            |(row, tents), (band, out)| {
                let first = band * BAND_ROWS;
                let rows = out.len() / sw;
                // Source rows `base..base + count`, clamped as `source` clamps.
                let base = (first * scale).saturating_sub(half);
                let count = source(first + rows - 1, 2 * scale - 1, rect.height) + 1 - base;
                tents.resize(count * sw, 0.);
                for (r, tent) in tents.chunks_mut(sw).enumerate() {
                    let y = rect.y + base + r;
                    row.copy_from_slice(
                        &plane.data()[y * stride + rect.x..y * stride + rect.x + rect.width],
                    );
                    transfer.inverse_chunk(row);
                    for (i, t) in tent.iter_mut().enumerate() {
                        *t = taps
                            .iter()
                            .enumerate()
                            .map(|(kx, &tx)| tx * row[source(i, kx, rect.width)])
                            .sum();
                    }
                }
                for (j, out) in out.chunks_mut(sw).enumerate() {
                    for (k, &tap) in taps.iter().enumerate() {
                        let r = source(first + j, k, rect.height) - base;
                        for (o, t) in out.iter_mut().zip(&tents[r * sw..(r + 1) * sw]) {
                            *o += tap * t;
                        }
                    }
                }
            },
        );
    out
}

/// The downsample's tent taps for `scale`, `2·scale` of them summing to one.
pub fn tent(scale: usize) -> Vec<f32> {
    (1..=scale)
        .chain((1..=scale).rev())
        .map(|t| t as f32 / (scale * (scale + 1)) as f32)
        .collect()
}

/// Separable 5-tap binomial blur with repeated edges.
fn blur5(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut rows = vec![0f32; w * h];
    rows.par_chunks_mut(w)
        .zip(src.par_chunks(w))
        .for_each(|(out, row)| blur5_row(row, out));
    let mut out = vec![0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
        for (k, &tap) in BINOMIAL.iter().enumerate() {
            let r = (y + k).saturating_sub(2).min(h - 1);
            for (o, s) in out.iter_mut().zip(&rows[r * w..(r + 1) * w]) {
                *o += tap * s;
            }
        }
    });
    out
}

fn blur5_row(row: &[f32], out: &mut [f32]) {
    let n = row.len();
    for (x, o) in out.iter_mut().enumerate() {
        *o = BINOMIAL
            .iter()
            .enumerate()
            .map(|(k, &tap)| tap * row[(x + k).saturating_sub(2).min(n - 1)])
            .sum();
    }
}

/// `start..end` cut into tiles. Spare pixels go alternately to the first and
/// last tiles still without one.
fn tile_boundaries(start: usize, end: usize, target: usize) -> Vec<usize> {
    let range = end - start;
    let n = match range {
        0..4 => 1,
        4..16 => 2,
        _ => (range / target).max(2),
    };
    let mut sizes = vec![range / n; n];
    for k in 0..range % n {
        let tile = if k % 2 == 0 { k / 2 } else { n - 1 - k / 2 };
        sizes[tile] += 1;
    }
    let mut bounds = vec![start];
    for size in sizes {
        bounds.push(bounds[bounds.len() - 1] + size);
    }
    bounds
}

/// Each tile's mean analysis colour over sites none of `planes` clips, and
/// the fraction of its sites that are. Planes not listed read as zero.
fn tile_statistics(
    analysis: &[Vec<f32>; 3],
    planes: &[usize],
    w: usize,
    xs: &[usize],
    ys: &[usize],
    high: f32,
) -> (Vec<[f64; 3]>, Vec<f64>) {
    let nx = xs.len() - 1;
    let tiles: Vec<([f64; 3], f64)> = (0..nx * (ys.len() - 1))
        .into_par_iter()
        .map(|tile| {
            let (tx, ty) = (tile % nx, tile / nx);
            let mut sum = [0f64; 3];
            let mut count = 0u64;
            for y in ys[ty]..ys[ty + 1] {
                for x in xs[tx]..xs[tx + 1] {
                    let i = y * w + x;
                    if planes.iter().all(|&p| analysis[p][i] < high) {
                        for &p in planes {
                            sum[p] += analysis[p][i] as f64;
                        }
                        count += 1;
                    }
                }
            }
            let sites = (xs[tx + 1] - xs[tx]) * (ys[ty + 1] - ys[ty]);
            (
                sum.map(|s| s / (count as f64).max(1e-8)),
                (count as f64 / sites as f64).min(1.),
            )
        })
        .collect();
    tiles.into_iter().unzip()
}

/// Pull the mean of a partly clipped tile toward its neighbours, in proportion
/// to the sites it lacks.
fn fill_uncovered(means: &mut [[f64; 3]], coverage: &[f64], nx: usize, ny: usize) {
    let original = means.to_vec();
    for ty in 0..ny {
        for tx in 0..nx {
            let tile = ty * nx + tx;
            if coverage[tile] >= FULL_COVERAGE {
                continue;
            }
            let mut sum = [0f64; 3];
            let mut weight = 0f64;
            for ny_ in ty.saturating_sub(1)..=(ty + 1).min(ny - 1) {
                for nx_ in tx.saturating_sub(1)..=(tx + 1).min(nx - 1) {
                    let other = ny_ * nx + nx_;
                    if other != tile {
                        let c = coverage[other];
                        sum.iter_mut()
                            .zip(original[other])
                            .for_each(|(s, m)| *s += m * c);
                        weight += c;
                    }
                }
            }
            let scale = (1. + COVERAGE_EPSILON) / (weight + COVERAGE_EPSILON);
            means[tile] = std::array::from_fn(|c| {
                let average = sum[c] * scale;
                average + coverage[tile] * (original[tile][c] - average)
            });
        }
    }
}

/// The two tiles a coordinate's level interpolates between, and how far
/// along. Nodes sit at tile centres; outside the outer centres a coordinate
/// holds to the last one.
fn node_weights(bounds: &[usize]) -> Vec<(usize, usize, f32)> {
    let last = bounds.len() - 2;
    let centres: Vec<usize> = bounds
        .windows(2)
        .map(|b| (b[0] + b[1]).div_ceil(2))
        .collect();
    (bounds[0]..bounds[bounds.len() - 1])
        .map(|p| {
            if p < centres[0] {
                return (0, 0, 0.);
            }
            if p >= centres[last] {
                return (last, last, 0.);
            }
            let i = centres.partition_point(|&c| c <= p) - 1;
            let span = (centres[i + 1] - centres[i]) as f32;
            (i, i + 1, (p - centres[i]) as f32 / span)
        })
        .collect()
}

/// Per channel, `d(p) = (p − c)·(k0 + k1 ρ² + k2 ρ⁴) + t` with `ρ = |p − c| / R`,
/// in rectangle-local output pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct Model {
    pub centre: [f32; 2],
    pub radius: f32,
    /// `[red, blue]` of `[k0, k1, k2, tx, ty]`.
    pub coeff: [[f64; PARAMS]; 2],
}

impl Model {
    /// Basis of the scalar shift along the unit vector toward the centre at
    /// `(x, y)`: `[−r, −r ρ², −r ρ⁴, ux, uy]`. The unit vector is returned
    /// with it.
    fn basis(&self, x: f32, y: f32) -> ([f32; PARAMS], [f32; 2]) {
        let (dx, dy) = (x - self.centre[0], y - self.centre[1]);
        let r = dx.hypot(dy);
        let unit = if r > 0. { [-dx / r, -dy / r] } else { [0., 0.] };
        let rho2 = (r / self.radius).powi(2);
        ([-r, -r * rho2, -r * rho2 * rho2, unit[0], unit[1]], unit)
    }

    /// Where channel `channel` (0 red, 1 blue) at `(x, y)` is read from,
    /// relative to `(x, y)`.
    pub fn shift(&self, channel: usize, x: f32, y: f32) -> [f32; 2] {
        let k = &self.coeff[channel];
        let (dx, dy) = (x - self.centre[0], y - self.centre[1]);
        let rho2 = ((dx * dx + dy * dy) / (self.radius * self.radius)) as f64;
        let g = (k[0] + rho2 * (k[1] + rho2 * k[2])) as f32;
        [dx * g + k[3] as f32, dy * g + k[4] as f32]
    }
}

/// Per tile and channel: `ΣΔr`, `Σr²`, and `Σr²·b` for each basis function.
type TileSums = [[f64; 2 + PARAMS]; 2];

/// The model about `centre` with `radius`, in rectangle-local pixels, from
/// `rect`'s linear RGB downsampled by [`ANALYSIS_SCALE`] with [`tent`],
/// centred on each block and clamped at the rectangle's edges: each plane is
/// toe-log encoded and blurred so edges are at least about two analysis
/// pixels wide, then measured and fitted. A device can produce the planes
/// and leave only this to the host.
pub fn estimate_from_downsampled(
    planes: [Vec<f32>; 3],
    rect: Rect,
    settings: Settings,
    centre: [f32; 2],
    radius: f32,
) -> Model {
    let scale = ANALYSIS_SCALE;
    let (w, h) = (rect.width / scale, rect.height / scale);
    let analysis = planes.map(|mut plane| {
        plane.par_iter_mut().for_each(|v| *v = toe_log(*v));
        blur5(&plane, w, h)
    });
    let mut model = Model {
        centre,
        radius,
        coeff: [[0.; PARAMS]; 2],
    };
    let grid = Grid {
        w,
        h,
        scale,
        origin: [0., 0.],
        high: toe_log(CLIP_LEVEL),
        tile_size: settings.tile_size,
    };
    fit_planes(&analysis, &[(0, 0), (2, 1)], &grid, &mut model);
    model
}

/// How an analysis image maps to the model's coordinates: site `(x, y)` is
/// at `origin + analysis_to_full((x, y), scale)`; and its clip level and
/// tile size.
struct Grid {
    w: usize,
    h: usize,
    scale: usize,
    origin: [f32; 2],
    high: f32,
    tile_size: usize,
}

/// Measure each `(plane, channel)` of `analysis` against plane 1 over the
/// grid's tiles and fit `model.coeff[channel]`.
fn fit_planes(
    analysis: &[Vec<f32>; 3],
    channels: &[(usize, usize)],
    grid: &Grid,
    model: &mut Model,
) {
    let (xs, ys) = (
        tile_boundaries(0, grid.w, grid.tile_size),
        tile_boundaries(0, grid.h, grid.tile_size),
    );
    let (nx, ny) = (xs.len() - 1, ys.len() - 1);
    let planes: Vec<usize> = channels.iter().map(|&(p, _)| p).chain([1]).collect();
    let (mut means, coverage) = tile_statistics(analysis, &planes, grid.w, &xs, &ys, grid.high);
    fill_uncovered(&mut means, &coverage, nx, ny);
    let offsets: Vec<[f32; 3]> = means
        .iter()
        .map(|mean| {
            let top = planes.iter().map(|&p| mean[p]).fold(f64::MIN, f64::max);
            mean.map(|m| (top - m) as f32)
        })
        .collect();
    let region = Region {
        xs: &xs,
        ys: &ys,
        offsets: &offsets,
        low: toe_log(BLACK_LEVEL),
        high: grid.high,
        scale: grid.scale,
        origin: grid.origin,
    };
    let sums = accumulate(analysis, grid.w, &region, model, &planes[..channels.len()]);
    for (k, &(_, channel)) in channels.iter().enumerate() {
        let observations: Vec<Observation> = sums
            .iter()
            .map(|t| {
                let s = t[k];
                let evidence = s[1];
                let safe = if evidence > MIN_EVIDENCE {
                    evidence
                } else {
                    1.
                };
                Observation {
                    shift: if evidence > MIN_EVIDENCE {
                        s[0] / evidence * grid.scale as f64
                    } else {
                        0.
                    },
                    evidence,
                    design: std::array::from_fn(|j| s[2 + j] / safe),
                }
            })
            .collect();
        model.coeff[channel] = fit(&observations);
    }
}

struct Region<'a> {
    xs: &'a [usize],
    ys: &'a [usize],
    offsets: &'a [[f32; 3]],
    low: f32,
    high: f32,
    scale: usize,
    origin: [f32; 2],
}

/// The per-site sums of each tile for each of `planes` against plane 1. Rows
/// run in parallel, each with its own three rows of level-corrected
/// differences per plane.
fn accumulate(
    analysis: &[Vec<f32>; 3],
    w: usize,
    region: &Region,
    model: &Model,
    planes: &[usize],
) -> Vec<TileSums> {
    let Region { xs, ys, .. } = *region;
    let h = analysis[0].len() / w;
    let nx = xs.len() - 1;
    let tiles = nx * (ys.len() - 1);
    let across = node_weights(xs);
    let down = node_weights(ys);
    let tile_of_x: Vec<usize> = (0..w)
        .map(|x| xs.partition_point(|&b| b <= x) - 1)
        .collect();
    let tile_of_y: Vec<usize> = (0..h)
        .map(|y| ys.partition_point(|&b| b <= y) - 1)
        .collect();
    // Level-corrected value of channel `c` at a site.
    let value = |c: usize, x: usize, y: usize| {
        let (i0, i1, wx) = across[x];
        let (j0, j1, wy) = down[y];
        let at = |j: usize, i: usize| region.offsets[j * nx + i][c];
        let top = at(j0, i0) + wx * (at(j0, i1) - at(j0, i0));
        let bottom = at(j1, i0) + wx * (at(j1, i1) - at(j1, i0));
        analysis[c][y * w + x] + top + wy * (bottom - top)
    };
    (0..h)
        .into_par_iter()
        .fold(
            || (vec![[[0f64; 2 + PARAMS]; 2]; tiles], vec![0f32; 3 * w * 2]),
            |(mut totals, mut diff), y| {
                let rows = [y.saturating_sub(1), y, (y + 1).min(h - 1)];
                // Three rows of Δ per channel, for the 3x3 smoothing.
                for (k, &plane) in planes.iter().enumerate() {
                    for (r, &yy) in rows.iter().enumerate() {
                        let row = &mut diff[(k * 3 + r) * w..(k * 3 + r + 1) * w];
                        for (x, d) in row.iter_mut().enumerate() {
                            *d = value(1, x, yy) - value(plane, x, yy);
                        }
                    }
                }
                for (x, &tile_x) in tile_of_x.iter().enumerate() {
                    let (basis, unit) = model.basis(
                        region.origin[0] + analysis_to_full(x as f32, region.scale),
                        region.origin[1] + analysis_to_full(y as f32, region.scale),
                    );
                    let tile = tile_of_y[y] * nx + tile_x;
                    let cols = [x.saturating_sub(1), x, (x + 1).min(w - 1)];
                    for (k, &plane) in planes.iter().enumerate() {
                        let g = value(1, x, y);
                        let c = value(plane, x, y);
                        if !((region.low..=region.high).contains(&g)
                            && (region.low..=region.high).contains(&c))
                        {
                            continue;
                        }
                        let smoothed = {
                            let d = &diff[k * 3 * w..(k * 3 + 3) * w];
                            let mut s = 0.;
                            for (r, wr) in [0.25f32, 0.5, 0.25].into_iter().enumerate() {
                                let row = &d[r * w..(r + 1) * w];
                                s += wr
                                    * (0.25 * row[cols[0]]
                                        + 0.5 * row[cols[1]]
                                        + 0.25 * row[cols[2]]);
                            }
                            s
                        };
                        let r = {
                            let mean = |yy: usize, xx: usize| {
                                0.5 * (analysis[1][yy * w + xx] + analysis[plane][yy * w + xx])
                            };
                            let across = 0.125 * (mean(rows[0], cols[2]) - mean(rows[0], cols[0]))
                                + 0.25 * (mean(rows[1], cols[2]) - mean(rows[1], cols[0]))
                                + 0.125 * (mean(rows[2], cols[2]) - mean(rows[2], cols[0]));
                            let down = 0.125 * (mean(rows[2], cols[0]) - mean(rows[0], cols[0]))
                                + 0.25 * (mean(rows[2], cols[1]) - mean(rows[0], cols[1]))
                                + 0.125 * (mean(rows[2], cols[2]) - mean(rows[0], cols[2]));
                            unit[0] * across + unit[1] * down
                        };
                        let den = (r * r) as f64;
                        let t = &mut totals[tile][k];
                        t[0] += (smoothed * r) as f64;
                        t[1] += den;
                        for (j, b) in basis.iter().enumerate() {
                            t[2 + j] += den * *b as f64;
                        }
                    }
                }
                (totals, diff)
            },
        )
        .map(|(totals, _)| totals)
        .reduce(
            || vec![[[0f64; 2 + PARAMS]; 2]; tiles],
            |mut a, b| {
                for (a, b) in a.iter_mut().zip(b) {
                    for (a, b) in a.iter_mut().zip(b) {
                        a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                    }
                }
                a
            },
        )
}

struct Observation {
    /// The tile's evidence-weighted mean shift, output pixels.
    shift: f64,
    evidence: f64,
    /// The same mean of the basis.
    design: [f64; PARAMS],
}

/// Weighted least squares of the observations, Huber-reweighted. Zero when
/// there is too little evidence.
fn fit(observations: &[Observation]) -> [f64; PARAMS] {
    let weight: Vec<f64> = observations
        .iter()
        .map(|o| {
            if o.evidence > MIN_EVIDENCE {
                o.evidence
            } else {
                0.
            }
        })
        .collect();
    if weight.iter().filter(|&&w| w > 0.).count() < PARAMS + 2 {
        return [0.; PARAMS];
    }
    let mut robust = vec![1f64; observations.len()];
    let mut coeff = [0.; PARAMS];
    for _ in 0..IRLS_PASSES {
        let mut a = [[0f64; PARAMS]; PARAMS];
        let mut b = [0f64; PARAMS];
        for ((o, &w), &r) in observations.iter().zip(&weight).zip(&robust) {
            let w = w * r;
            if w == 0. {
                continue;
            }
            for ((row, b), &di) in a.iter_mut().zip(&mut b).zip(&o.design) {
                *b += w * di * o.shift;
                for (a, &dj) in row.iter_mut().zip(&o.design) {
                    *a += w * di * dj;
                }
            }
        }
        let Some(solved) = solve(a, b) else {
            return [0.; PARAMS];
        };
        coeff = solved;
        let residual: Vec<f64> = observations
            .iter()
            .map(|o| o.shift - o.design.iter().zip(&coeff).map(|(d, c)| d * c).sum::<f64>())
            .collect();
        let mut used: Vec<f64> = (0..residual.len())
            .filter(|&i| weight[i] * robust[i] > 0.)
            .map(|i| residual[i])
            .collect();
        let centre = median(&mut used);
        let mut deviations: Vec<f64> = used.iter().map(|e| (e - centre).abs()).collect();
        let mad = median(&mut deviations) * 1.4826 + 1e-6;
        for (r, &e) in robust.iter_mut().zip(&residual) {
            let t = e.abs() / (HUBER * mad);
            *r = if t <= 1. { 1. } else { 1. / t };
        }
    }
    coeff
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

/// Gaussian elimination with partial pivoting; None when singular.
fn solve(mut a: [[f64; PARAMS]; PARAMS], mut b: [f64; PARAMS]) -> Option<[f64; PARAMS]> {
    for col in 0..PARAMS {
        let pivot = (col..PARAMS).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() < 1e-300 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        let (upper, lower) = a.split_at_mut(col + 1);
        let lead = &upper[col];
        let b_lead = b[col];
        for (row, b_row) in lower.iter_mut().zip(&mut b[col + 1..]) {
            let f = row[col] / lead[col];
            for (r, &l) in row.iter_mut().zip(lead).skip(col) {
                *r -= f * l;
            }
            *b_row -= f * b_lead;
        }
    }
    let mut x = [0.; PARAMS];
    for row in (0..PARAMS).rev() {
        let s: f64 = (row + 1..PARAMS).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - s) / a[row][row];
    }
    Some(x)
}

/// The low band of `rect` of a plane in the signed log domain: a sigma-1
/// binomial blur. Rows decode and blur across in parallel; the pass down runs
/// in place, in parallel over bands of rows, each band through a ring of five
/// rows with private copies of the two rows beyond each end taken before any
/// band writes.
fn low_band(plane: &Plane, rect: Rect, transfer: &dyn DemosaicTransfer) -> Vec<f32> {
    let (w, h) = (rect.width, rect.height);
    let stride = plane.size().width;
    let native_log = transfer.builtin() == Some(BuiltinTransfer::Log);
    let mut low = vec![0f32; w * h];
    low.par_chunks_mut(w).enumerate().for_each_init(
        || vec![0f32; w],
        |row, (y, out)| {
            let start = (rect.y + y) * stride + rect.x;
            row.copy_from_slice(&plane.data()[start..start + w]);
            if !native_log {
                transfer.inverse_chunk(row);
                transfer::LOG.forward(row);
            }
            blur5_row(row, out);
        },
    );
    let band = BAND_ROWS;
    // Halo rows of each band: `first − 2`, `first − 1`, `end`, `end + 1`,
    // clamped to the image.
    let halos: Vec<[Vec<f32>; 4]> = low
        .par_chunks(w * band)
        .enumerate()
        .map(|(b, _)| {
            let (first, end) = (b * band, ((b + 1) * band).min(h));
            [
                first.saturating_sub(2),
                first.saturating_sub(1),
                end.min(h - 1),
                (end + 1).min(h - 1),
            ]
            .map(|r| low[r * w..(r + 1) * w].to_vec())
        })
        .collect();
    low.par_chunks_mut(w * band)
        .zip(halos)
        .enumerate()
        .for_each(|(b, (rows, halo))| {
            let first = b * band;
            let end = first + rows.len() / w;
            // Row `r` of the image: a band row (unblurred while below the
            // row being written) or a halo copy.
            fn fetch<'a>(
                rows: &'a [f32],
                halo: &'a [Vec<f32>; 4],
                (first, end, w): (usize, usize, usize),
                r: usize,
            ) -> &'a [f32] {
                if r < first {
                    &halo[if r + 2 == first { 0 } else { 1 }]
                } else if r >= end {
                    &halo[if r == end { 2 } else { 3 }]
                } else {
                    &rows[(r - first) * w..(r - first + 1) * w]
                }
            }
            let span = (first, end, w);
            // ring[k] holds row y + k − 2 (clamped) for the row y being
            // written; rows above y are already written, rows below are
            // still unblurred.
            let mut ring: Vec<Vec<f32>> = (0..5usize)
                .map(|k| {
                    fetch(rows, &halo, span, (first + k).saturating_sub(2).min(h - 1)).to_vec()
                })
                .collect();
            for y in first..end {
                let out = &mut rows[(y - first) * w..(y - first + 1) * w];
                for (x, o) in out.iter_mut().enumerate() {
                    *o = BINOMIAL
                        .iter()
                        .zip(&ring)
                        .map(|(tap, row)| tap * row[x])
                        .sum();
                }
                let next = (y + 3).min(h - 1);
                ring.rotate_left(1);
                if next > y {
                    ring[4].copy_from_slice(fetch(rows, &halo, span, next));
                }
            }
        });
    low
}

fn lanczos(x: f32) -> f32 {
    let sinc = |x: f32| {
        if x == 0. {
            1.
        } else {
            let x = std::f32::consts::PI * x;
            x.sin() / x
        }
    };
    sinc(x) * sinc(x / LANCZOS_LOBES as f32)
}

/// Unit-sum Lanczos taps for each fraction of a pixel from 0 to 1 inclusive.
pub fn lanczos_table() -> Vec<[f32; LANCZOS_TAPS]> {
    (0..=LANCZOS_PHASES)
        .map(|phase| {
            let t = phase as f32 / LANCZOS_PHASES as f32;
            let mut taps: [f32; LANCZOS_TAPS] =
                std::array::from_fn(|i| lanczos(i as f32 + 1. - LANCZOS_LOBES as f32 - t));
            let sum: f32 = taps.iter().sum();
            taps.iter_mut().for_each(|tap| *tap /= sum);
            taps
        })
        .collect()
}

/// One channel's band-split resampling: each output site keeps its high band
/// and reads the low band at its own position plus the model's shift, since
/// `C(p + d) = G(p)`.
struct Warp<'a> {
    low: &'a [f32],
    w: usize,
    h: usize,
    model: &'a Model,
    channel: usize,
    table: &'a [[f32; LANCZOS_TAPS]],
}

impl Warp<'_> {
    /// Rewrite `row`, log-encoded, whose first site is `origin` in the analysis
    /// rectangle.
    fn row(&self, origin: [usize; 2], row: &mut [f32]) {
        let y = origin[1] as f32;
        let low = &self.low[origin[1] * self.w..(origin[1] + 1) * self.w];
        for (x, out) in row.iter_mut().enumerate() {
            let xf = (origin[0] + x) as f32;
            let [dx, dy] = self.model.shift(self.channel, xf, y);
            let sx = (xf + dx).clamp(0., (self.w - 1) as f32);
            let sy = (y + dy).clamp(0., (self.h - 1) as f32);
            *out += self.sample(sx, sy) - low[origin[0] + x];
        }
    }

    #[inline]
    fn sample(&self, x: f32, y: f32) -> f32 {
        let taps = |p: f32| {
            let floor = p.floor();
            let phase = ((p - floor) * LANCZOS_PHASES as f32).round() as usize;
            (floor as isize, &self.table[phase])
        };
        let ((x0, across), (y0, down)) = (taps(x), taps(y));
        let first = 1 - LANCZOS_LOBES as isize;
        let mut sum = 0.;
        for (i, weight) in down.iter().enumerate() {
            let row = (y0 + first + i as isize).clamp(0, self.h as isize - 1) as usize * self.w;
            let mut line = 0.;
            for (j, tap) in across.iter().enumerate() {
                let col = (x0 + first + j as isize).clamp(0, self.w as isize - 1) as usize;
                line += tap * self.low[row + col];
            }
            sum += weight * line;
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{image::Size, transfer};

    const W: usize = 1600;
    const H: usize = 1200;

    /// Two families of soft edges plus texture.
    fn scene(x: f32, y: f32) -> f32 {
        let texture = (x / 7.3).sin() * (y / 5.1).sin();
        let e1 = ((x / 23. + y / 31.).sin() * 6.).tanh();
        let e2 = ((x / 29. - y / 19.).sin() * 6.).tanh();
        0.42 + 0.06 * texture + 0.12 * e1 + 0.12 * e2
    }

    /// Green shows the scene; red and blue show it scaled about the centre.
    fn aberrated(red: f32, blue: f32, gains: [f32; 2]) -> RgbImage<Interpolation> {
        let (cx, cy) = ((W - 1) as f32 / 2., (H - 1) as f32 / 2.);
        let plane = |scale: f32, gain: f32| {
            let data = (0..W * H)
                .map(|i| {
                    let (x, y) = ((i % W) as f32, (i / W) as f32);
                    gain * scene(cx + (x - cx) * scale, cy + (y - cy) * scale)
                })
                .collect();
            Plane::new(Size::new(W, H).unwrap(), data).unwrap()
        };
        RgbImage::from_planes([plane(red, gains[0]), plane(1., 1.), plane(blue, gains[1])]).unwrap()
    }

    /// RMS difference from green away from the frame edge, undoing the gain.
    fn error(rgb: &RgbImage<Interpolation>, plane: usize, gain: f32) -> f32 {
        let mut sum = 0f64;
        let mut n = 0f64;
        for y in (64..H - 64).step_by(3) {
            for x in (64..W - 64).step_by(3) {
                let [c, g] = [rgb.planes[plane].get(x, y) / gain, rgb.planes[1].get(x, y)];
                sum += ((c - g) as f64).powi(2);
                n += 1.;
            }
        }
        (sum / n).sqrt() as f32
    }

    fn estimate(
        rgb: &RgbImage<Interpolation>,
        transfer: &dyn DemosaicTransfer,
        rect: Rect,
        settings: Settings,
    ) -> Model {
        let planes = rgb
            .planes
            .each_ref()
            .map(|plane| downsample(plane, rect, ANALYSIS_SCALE, transfer));
        let centre = [(rect.width - 1) as f32 / 2., (rect.height - 1) as f32 / 2.];
        let radius = (rect.width as f32 / 2.).hypot(rect.height as f32 / 2.);
        estimate_from_downsampled(planes, rect, settings, centre, radius)
    }

    /// A correction of `area` of a `size` image, measured about its centre.
    fn correction(area: Rect, size: Size) -> Correction {
        Correction {
            area,
            centre: [(size.width - 1) as f32 / 2., (size.height - 1) as f32 / 2.],
            radius: (size.width as f32 / 2.).hypot(size.height as f32 / 2.),
            settings: Settings::default(),
            source: Source::Measure,
        }
    }

    /// A known solve gives the model `resolve` gives without measuring; a
    /// source still to measure has none.
    #[test]
    fn known_models_are_resolved_without_measuring() {
        let size = Size::new(200, 120).unwrap();
        let rect = Rect {
            x: 10,
            y: 6,
            width: 150,
            height: 90,
        };
        let solve: Solve = "0.001 0.0002 0 0.3 -0.1 -0.001 0 0.0001 0 0.2"
            .parse()
            .unwrap();
        let shared = Shared::default();
        let _ = shared.set(solve.clone());
        for source in [Source::Fixed(solve), Source::Shared(shared)] {
            let c = Correction {
                source,
                ..correction(Rect::full(size), size)
            };
            let known = c.known_model(rect).expect("a known solve");
            assert_eq!(known, c.resolve(rect, |_, _| unreachable!("measured")));
        }
        for source in [Source::Measure, Source::Shared(Shared::default())] {
            let c = Correction {
                source,
                ..correction(Rect::full(size), size)
            };
            assert_eq!(c.known_model(rect), None);
        }
    }

    fn corrected(rgb: RgbImage<Interpolation>) -> RgbImage<Interpolation> {
        let c = correction(Rect::full(rgb.size()), rgb.size());
        correct(rgb, &transfer::LINEAR, &c).unwrap()
    }

    /// The model's linear term against the true scale difference, at the
    /// frame's half width.
    fn fitted_gain(model: &Model, channel: usize, scale: f32) -> f32 {
        let truth = (1. / scale - 1.) * (W as f32 / 2.);
        let [dx, _] = model.shift(channel, model.centre[0] + W as f32 / 2., model.centre[1]);
        dx / truth
    }

    #[test]
    fn the_model_recovers_a_known_magnification() {
        // The one-step estimate is within 1 % at 1.2 px of shift and within
        // 4 % at 3.2 px (the first-order expansion's own limit).
        for (red, blue, tolerance) in [
            (1.0015, 0.9985, 0.01),
            (0.9985, 1.0015, 0.01),
            (1.004, 0.998, 0.04),
        ] {
            let image = aberrated(red, blue, [0.6, 0.8]);
            let rect = Rect::full(image.size());
            let model = estimate(&image, &transfer::LINEAR, rect, Settings::default());
            for (channel, scale) in [(0, red), (1, blue)] {
                let gain = fitted_gain(&model, channel, scale);
                assert!(
                    (gain - 1.).abs() < tolerance,
                    "{red}/{blue} channel {channel}: gain {gain}"
                );
            }
        }
    }

    #[test]
    fn radial_aberration_is_removed_in_the_right_direction() {
        for (red, blue) in [(1.0015, 0.9985), (0.9985, 1.0015)] {
            let gains = [0.6, 0.8];
            let image = aberrated(red, blue, gains);
            let before = [error(&image, 0, gains[0]), error(&image, 2, gains[1])];
            let after = corrected(image);
            let after = [error(&after, 0, gains[0]), error(&after, 2, gains[1])];
            for (before, after) in before.into_iter().zip(after) {
                assert!(
                    after < before / 3.,
                    "scales {red}/{blue}: error {before} became {after}"
                );
            }
        }
    }

    #[test]
    fn log_encoded_input_is_warped_in_place_and_stays_aligned() {
        let gains = [0.6, 0.8];
        let image = aberrated(1.0015, 0.9985, gains);
        let before = error(&image, 0, gains[0]);
        let encoded: RgbImage<Interpolation> =
            RgbImage::from_planes(image.into_planes().map(|mut plane| {
                transfer::LOG.forward(plane.data_mut());
                plane
            }))
            .unwrap();
        let c = correction(Rect::full(encoded.size()), encoded.size());
        let out = correct(encoded, &transfer::LOG, &c).unwrap();
        let decoded: RgbImage<Interpolation> =
            RgbImage::from_planes(out.into_planes().map(|mut plane| {
                transfer::LOG.inverse(plane.data_mut());
                plane
            }))
            .unwrap();
        let after = error(&decoded, 0, gains[0]);
        assert!(after < before / 3., "error {before} became {after}");
    }

    #[test]
    fn values_outside_zero_to_one_survive() {
        let image = aberrated(1.0015, 0.9985, [0.6, 0.8]);
        let [r, g, b] = image.into_planes().map(|plane| {
            let size = plane.size();
            let data = plane.into_data().into_iter();
            Plane::new(size, data.map(|v| 4. * v - 0.5).collect()).unwrap()
        });
        let image: RgbImage<Interpolation> = RgbImage::from_planes([r, g, b]).unwrap();
        let out = corrected(image);
        for plane in [0, 2] {
            let data = out.planes[plane].data();
            assert!(
                data.iter().any(|&v| v < -0.05),
                "plane {plane} lost negatives"
            );
            assert!(
                data.iter().any(|&v| v > 1.2),
                "plane {plane} lost highlights"
            );
        }
    }

    #[test]
    fn lanczos_taps_sum_to_one_and_are_exact_on_a_sample() {
        let table = lanczos_table();
        assert!(
            table
                .iter()
                .all(|t| (t.iter().sum::<f32>() - 1.).abs() < 1e-5)
        );
        let on_sample = [0., 0., 1., 0., 0., 0.];
        assert!(
            table[0]
                .iter()
                .zip(on_sample)
                .all(|(a, b)| (a - b).abs() < 1e-6)
        );
        assert!((table[LANCZOS_PHASES][3] - 1.).abs() < 1e-6);
    }

    #[test]
    fn aligned_channels_stay_put() {
        let image = aberrated(1., 1., [0.7, 0.9]);
        let original = image.clone();
        let out = corrected(image);
        for plane in [0, 2] {
            let moved = (0..W * H)
                .map(|i| (out.planes[plane].data()[i] - original.planes[plane].data()[i]).abs())
                .fold(0f32, f32::max);
            assert!(moved < 0.005, "plane {plane} moved by {moved}");
        }
    }

    #[test]
    fn green_and_small_images_are_untouched() {
        let image = aberrated(1.002, 0.998, [1., 1.]);
        let green = image.planes[1].data().to_vec();
        assert_eq!(corrected(image).planes[1].data(), &green[..]);

        let size = Size::new(31, 64).unwrap();
        let plane = Plane::new(size, vec![0.5; size.pixels()]).unwrap();
        let small: RgbImage<Interpolation> =
            RgbImage::from_planes([plane.clone(), plane.clone(), plane]).unwrap();
        let out = corrected(small.clone());
        assert_eq!(out.planes[0].data(), small.planes[0].data());
    }

    #[test]
    fn the_analysis_margin_stays_inside_the_image() {
        let size = Size::new(100, 80).unwrap();
        let rect = |x, y, width, height| Rect {
            x,
            y,
            width,
            height,
        };
        assert_eq!(
            analysis_rect(rect(20, 20, 40, 30), size),
            rect(12, 12, 56, 46)
        );
        assert_eq!(analysis_rect(rect(3, 0, 95, 80), size), rect(0, 0, 100, 80));
        assert_eq!(analysis_rect(Rect::full(size), size), Rect::full(size));
    }

    #[test]
    fn a_cropped_area_is_corrected_and_nothing_outside_it_changes() {
        let image = aberrated(1.0015, 0.9985, [0.6, 0.8]);
        let original = image.clone();
        let area = Rect {
            x: 200,
            y: 150,
            width: 1200,
            height: 900,
        };
        let c = correction(area, image.size());
        let out = correct(image, &transfer::LINEAR, &c).unwrap();
        let (outer, inner) = ((10, 10), (800, 300));
        assert_eq!(
            out.planes[0].get(outer.0, outer.1),
            original.planes[0].get(outer.0, outer.1)
        );
        assert_ne!(
            out.planes[0].get(inner.0, inner.1),
            original.planes[0].get(inner.0, inner.1)
        );
    }

    #[test]
    fn tile_boundaries_share_spare_pixels_from_both_ends() {
        assert_eq!(tile_boundaries(8, 1008, 200), [8, 208, 408, 608, 808, 1008]);
        assert_eq!(tile_boundaries(0, 100, 200), [0, 50, 100]);
        let bounds = tile_boundaries(0, 1203, 200);
        let sizes: Vec<_> = bounds.windows(2).map(|b| b[1] - b[0]).collect();
        assert_eq!(sizes, [201, 201, 200, 200, 200, 201]);
    }

    #[test]
    fn the_tent_downsample_is_centred_on_each_block() {
        let size = Size::new(64, 8).unwrap();
        let ramp = Plane::from_fn(size, |x, _| x as f32);
        for scale in [2, 4] {
            let analysis = downsample(&ramp, Rect::full(size), scale, &transfer::LINEAR);
            let w = 64 / scale;
            for (i, &value) in analysis.iter().enumerate().take(w - 2).skip(2) {
                let expected = analysis_to_full(i as f32, scale);
                assert!(
                    (value - expected).abs() < 1e-3,
                    "scale {scale} at {i}: {value} vs {expected}"
                );
            }
        }
    }

    /// Deterministic texture with content at every scale.
    fn noisy(x: usize, y: usize) -> f32 {
        let h = (x as u32).wrapping_mul(2654435761) ^ (y as u32).wrapping_mul(40503);
        0.3 + 0.4 * ((h >> 8) & 0xffff) as f32 / 65535. + 0.1 * ((x + 2 * y) as f32 / 9.).sin()
    }

    #[test]
    fn the_banded_low_band_matches_a_whole_image_blur() {
        // Several bands, a partial last band, and a rectangle inside the plane.
        let size = Size::new(240, 5 * BAND_ROWS + 7).unwrap();
        let plane = Plane::from_fn(size, noisy);
        let rect = Rect {
            x: 3,
            y: 5,
            width: 230,
            height: 5 * BAND_ROWS - 1,
        };
        for transfer in [&transfer::LINEAR as &dyn DemosaicTransfer, &transfer::LOG] {
            let low = low_band(&plane, rect, transfer);
            let mut encoded = vec![0f32; rect.width * rect.height];
            for (y, row) in encoded.chunks_mut(rect.width).enumerate() {
                let start = (rect.y + y) * size.width + rect.x;
                row.copy_from_slice(&plane.data()[start..start + rect.width]);
                if transfer.builtin() != Some(BuiltinTransfer::Log) {
                    transfer.inverse_chunk(row);
                    transfer::LOG.forward(row);
                }
            }
            let reference = blur5(&encoded, rect.width, rect.height);
            let worst = low
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst < 1e-6, "{} differs by {worst}", transfer.name());
        }
    }

    #[test]
    fn the_banded_downsample_matches_a_per_row_tent() {
        let size = Size::new(200, 300).unwrap();
        let plane = Plane::from_fn(size, noisy);
        let rect = Rect {
            x: 1,
            y: 2,
            width: 197,
            height: 2 * (3 * BAND_ROWS + 5),
        };
        for scale in [2, 4] {
            let out = downsample(&plane, rect, scale, &transfer::LINEAR);
            let (sw, sh) = (rect.width / scale, rect.height / scale);
            let taps: Vec<f32> = (1..=scale)
                .chain((1..=scale).rev())
                .map(|t| t as f32 / (scale * (scale + 1)) as f32)
                .collect();
            let half = scale / 2;
            let source =
                |p: usize, k: usize, n: usize| (p * scale + k).saturating_sub(half).min(n - 1);
            let mut worst = 0f32;
            for j in 0..sh {
                for i in 0..sw {
                    let mut expected = 0.;
                    for (ky, &ty) in taps.iter().enumerate() {
                        for (kx, &tx) in taps.iter().enumerate() {
                            let (x, y) = (
                                rect.x + source(i, kx, rect.width),
                                rect.y + source(j, ky, rect.height),
                            );
                            expected += ty * tx * plane.get(x, y);
                        }
                    }
                    worst = worst.max((out[j * sw + i] - expected).abs());
                }
            }
            assert!(worst < 1e-5, "scale {scale} differs by {worst}");
        }
    }

    #[test]
    fn nodes_interpolate_between_centres_and_hold_outside() {
        let weights = node_weights(&[0, 100, 200]);
        assert_eq!(weights[10], (0, 0, 0.));
        assert_eq!(weights[100], (0, 1, 0.5));
        assert_eq!(weights[199], (1, 1, 0.));
    }

    #[test]
    fn covered_tiles_keep_their_mean_and_others_blend() {
        let mut means = vec![[0.5; 3], [0.1; 3], [0.5; 3], [0.5; 3]];
        let coverage = [1., 0.25, 1., 1.];
        fill_uncovered(&mut means, &coverage, 2, 2);
        assert_eq!(means[0], [0.5; 3]);
        assert!((means[1][0] - (0.5 + 0.25 * (0.1 - 0.5))).abs() < 1e-6);
    }

    #[test]
    fn the_fit_recovers_coefficients_and_ignores_an_outlier() {
        let truth = [-0.002, 0.0003, -0.0001, 0.4, -0.2];
        let model = Model {
            centre: [800., 600.],
            radius: 1000.,
            coeff: [truth, [0.; PARAMS]],
        };
        let mut observations: Vec<Observation> = (0..200)
            .map(|i| {
                let (x, y) = ((i % 20) as f32 * 80. + 40., (i / 20) as f32 * 120. + 60.);
                let (basis, _) = model.basis(x, y);
                let design = basis.map(f64::from);
                Observation {
                    shift: design.iter().zip(&truth).map(|(d, c)| d * c).sum(),
                    evidence: 100.,
                    design,
                }
            })
            .collect();
        observations[57].shift += 30.;
        let fitted = fit(&observations);
        for (f, t) in fitted.iter().zip(&truth) {
            assert!(
                (f - t).abs() < 1e-3 * t.abs().max(1e-3),
                "{fitted:?} vs {truth:?}"
            );
        }
    }

    #[test]
    fn a_solve_round_trips_through_text_and_any_frame_geometry() {
        let model = Model {
            centre: [800., 600.],
            radius: 1000.,
            coeff: [
                [-0.002, 0.0003, -0.0001, 0.4, -0.2],
                [0.0011, -0.0002, 0.00005, -0.3, 0.1],
            ],
        };
        let solve = Solve::from_model(&model);
        assert_eq!(solve.coeff[0][3], 0.0004);
        let text = solve.to_string();
        assert_eq!(text.split(' ').count(), 10);
        let parsed: Solve = text.parse().unwrap();
        assert_eq!(parsed, solve);
        let parsed: Solve = text.replace(' ', ", ").parse().unwrap();
        assert_eq!(parsed, solve);
        // Half-size output: the same field in half the pixels.
        let half = solve.model([399.75, 299.75], 500.);
        let [dx, dy] = model.shift(0, 1400., 900.);
        let [hx, hy] = half.shift(0, 699.75, 449.75);
        assert!((hx * 2. - dx).abs() < 1e-3 && (hy * 2. - dy).abs() < 1e-3);
        assert!("1 2 3".parse::<Solve>().is_err());
        assert!("1 2 3 4 5 6 7 8 9 nan".parse::<Solve>().is_err());
    }

    #[test]
    fn a_shared_source_measures_once() {
        let slot = Shared::default();
        let source = Source::Shared(slot.clone());
        let mut measured = 0;
        let mut measure = || {
            measured += 1;
            Solve::from_numbers(&[1., 0., 0., 0., 0., 2., 0., 0., 0., 0.]).unwrap()
        };
        let first = source.solve(&mut measure);
        let second = source.solve(&mut measure);
        assert_eq!(measured, 1);
        assert_eq!(first, second);
        assert_eq!(source.known(), Some(&first));
        assert_eq!(Source::Measure.known(), None);
        assert_eq!(
            Source::Fixed(first.clone()).solve(|| panic!("measured")),
            first
        );
    }

    #[test]
    fn a_correction_resolves_its_model_about_the_sensor_centre() {
        let solve =
            Solve::from_numbers(&[0.001, 0., 0., 0.01, 0., -0.001, 0., 0., 0., 0.]).unwrap();
        let correction = Correction {
            area: Rect {
                x: 100,
                y: 50,
                width: 800,
                height: 600,
            },
            centre: [500., 350.],
            radius: 1000.,
            settings: Settings::default(),
            source: Source::Fixed(solve),
        };
        let rect = Rect {
            x: 92,
            y: 42,
            width: 816,
            height: 616,
        };
        let model = correction.resolve(rect, |_, _| panic!("measured"));
        assert_eq!(model.centre, [408., 308.]);
        assert_eq!(model.radius, 1000.);
        assert!((model.coeff[0][3] - 10.).abs() < 1e-9);
    }

    #[test]
    fn the_toe_log_is_odd_about_black_and_has_no_upper_limit() {
        let black = toe_log(0.);
        assert_eq!(black, -12.);
        for x in [1e-4, 0.5, 8.] {
            let (above, below) = (toe_log(x), toe_log(-x));
            assert!((above + below - 2. * black).abs() < 1e-4);
        }
        assert!(toe_log(16.) > toe_log(8.) + 0.99);
    }
}
