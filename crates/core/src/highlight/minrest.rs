//! Minimum exposure restore (`minrest`), the accepted BayerSharedGreen_v1 model.
//!
//! Work before demosaicing and white balance: saturation belongs to measured
//! photosites, not interpolated RGB. Independent aligned MIN supplies tone;
//! guided harmonic raw/MIN ratios supply color. Both green phases share one
//! quincunx graph, avoiding separate-green disagreement on flat clipped areas.
//!
//! This deliberately retains the tested global-per-field initialization and
//! Galerkin-PCG preconditioner: with an eight-step cap, replacing either by a
//! local mean or Jacobi is an algorithm change, not a harmless optimization.
//! No donor rejection/bias, mask dilation or MIN median is present: those
//! experiments altered useful color or suppressed detail. A repaired photosite
//! never goes below its measurement: a clipped sample only underestimates the
//! scene, and predictions below it (from MIN or ratio donors across a sharp
//! color edge) darkened clip edges into a Bayer-aliased line.
use super::HighlightReconstruction;
use crate::{
    backend::{ComputeBackend, Requirements},
    image::{BayerImage, BayerPattern, Linear, RgbImage},
    laplacian::{self, Hierarchy, Row},
};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

/// The accepted defaults are budgets, not a promise of full convergence.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub max_iterations: usize,
    pub tolerance: f64,
    /// Minimum neighbor conductance; positive values keep fixed donors coupled.
    pub edge_floor: f32,
}
impl Settings {
    pub const DEFAULT: Self = Self {
        max_iterations: 8,
        tolerance: 0.0001,
        edge_floor: 0.01,
    };
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.max_iterations <= u32::MAX as usize,
            "minrest iteration budget exceeds u32"
        );
        ensure!(
            (self.tolerance as f32).is_finite() && (self.tolerance as f32) > 0.,
            "minrest tolerance must be finite and positive"
        );
        ensure!(
            self.edge_floor.is_finite() && self.edge_floor > 0. && self.edge_floor <= 1.,
            "minrest edge floor must be finite and in (0, 1]"
        );
        Ok(())
    }
    /// The tolerance is parsed as f64 and converted once; it does not select
    /// processing precision.
    pub fn budget(self) -> laplacian::Budget {
        laplacian::Budget {
            max_iterations: self.max_iterations as u32,
            tolerance: self.tolerance as f32,
        }
    }
}
impl Default for Settings {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Minrest {
    pub settings: Settings,
}
pub static MINREST: Minrest = Minrest {
    settings: Settings::DEFAULT,
};
const START: f32 = 0.96;
const MINIMUM: f32 = 1e-6;
const GUIDE_SCALE: f32 = 0.1;
const EDGE_SIGMA: f32 = 0.1;
/// Lattice step: every neighbor of a repair vertex lies within two pixels.
const REACH: usize = 2;
impl HighlightReconstruction for Minrest {
    fn name(&self) -> &'static str {
        "minrest"
    }
    fn requirements(&self) -> Requirements {
        // Compact graphs are image-wide. Never tile: a crop changes their
        // boundary conditions, global initialization and capped solution.
        Requirements {
            radius: 0,
            local: false,
            // Fallback for size-only callers. Live scheduler scans decoded
            // samples and uses scratch_bytes() instead of this dense allowance.
            scratch_bytes_per_pixel: 192,
            patterns: &BayerPattern::ALL,
        }
    }
    fn apply(&self, _: &mut RgbImage<Linear>, _: [f32; 3]) -> Result<()> {
        anyhow::bail!("minrest requires linear Bayer input before demosaicing")
    }
    fn apply_bayer(
        &self,
        image: &mut BayerImage<Linear>,
        clipping: [f32; 3],
        _: [f32; 3],
        backend: &dyn ComputeBackend,
    ) -> Result<bool> {
        restore(image, clipping, backend, self.settings)?;
        Ok(true)
    }
    fn measures_scratch(&self) -> bool {
        true
    }
    fn rgb_identity(&self) -> bool {
        true
    }
    fn scratch_bytes(&self, image: &BayerImage<Linear>, clipping: [f32; 3]) -> Result<usize> {
        scratch_bytes(image, clipping)
    }
    fn metadata(&self) -> Vec<(String, String)> {
        vec![
            (
                "highlight-edge-floor".into(),
                self.settings.edge_floor.to_string(),
            ),
            (
                "highlight-iterations".into(),
                self.settings.max_iterations.to_string(),
            ),
            (
                "highlight-tolerance".into(),
                self.settings.tolerance.to_string(),
            ),
        ]
    }
}

// Keep Nuke's lower-left traversal/aggregation convention without copying or
// flipping the scalar CFA. BayerPattern is still specified at image top-left.
// This matters for numerical parity of a deliberately capped multigrid solve:
// it fixes 2x2 aggregation parity and vertex order. All (x, y) here are in this
// lower-left frame; only `pixel` maps them to storage.
struct View<'a> {
    raw: &'a [f32],
    w: usize,
    h: usize,
    /// Color of each lower-left phase, `phase[y & 1][x & 1]`.
    phase: [[usize; 2]; 2],
}
impl<'a> View<'a> {
    fn new(image: &'a BayerImage<Linear>) -> Self {
        let size = image.size();
        let h = size.height;
        Self {
            raw: image.samples(),
            w: size.width,
            h,
            // Storage row h - 1 - y has parity (h - 1) ^ y.
            phase: std::array::from_fn(|y| {
                std::array::from_fn(|x| image.pattern.channel(x, ((h - 1) & 1) ^ y))
            }),
        }
    }
}
impl View<'_> {
    fn pixel(&self, x: usize, y: usize) -> usize {
        (self.h - 1 - y) * self.w + x
    }
    fn raw(&self, x: usize, y: usize) -> f32 {
        self.raw[self.pixel(x, y)]
    }
    fn color(&self, x: usize, y: usize) -> usize {
        self.phase[y & 1][x & 1]
    }
    fn neighbor(&self, x: usize, y: usize, dx: isize, dy: isize) -> Option<(usize, usize)> {
        let xx = x.checked_add_signed(dx)?;
        let yy = y.checked_add_signed(dy)?;
        (xx < self.w && yy < self.h).then_some((xx, yy))
    }
    fn minimum(&self, x: usize, y: usize) -> f32 {
        // Same-phase interpolation: at integer photosites weights are only
        // 0, 1/2 or 1/4. Averaging the two aligned greens is intentional.
        // Clamp within each lattice; reflecting arbitrary pixels changes CFA.
        let mut rgb = [0f32; 3];
        for sy in 0..2 {
            for sx in 0..2 {
                let c = self.phase[sy][sx];
                let rx = self.w - 1 - ((self.w - 1 - sx) & 1);
                let ty = self.h - 1 - ((self.h - 1 - sy) & 1);
                let same_x = (x & 1) == sx;
                let same_y = (y & 1) == sy;
                let x0 = if same_x {
                    x
                } else {
                    x.saturating_sub(1).clamp(sx, rx)
                };
                let x1 = if same_x { x } else { (x + 1).clamp(sx, rx) };
                let y0 = if same_y {
                    y
                } else {
                    y.saturating_sub(1).clamp(sy, ty)
                };
                let y1 = if same_y { y } else { (y + 1).clamp(sy, ty) };
                // Integer CFA positions need no floating coordinates/floors.
                // Power-of-two averages reproduce bilinear phase alignment,
                // including duplicate clamped samples at the sensor border.
                let v = match (same_x, same_y) {
                    (true, true) => self.raw(x, y),
                    (true, false) => (self.raw(x, y0) + self.raw(x, y1)) * 0.5,
                    (false, true) => (self.raw(x0, y) + self.raw(x1, y)) * 0.5,
                    (false, false) => {
                        (self.raw(x0, y0) + self.raw(x1, y0) + self.raw(x0, y1) + self.raw(x1, y1))
                            * 0.25
                    }
                };
                rgb[c] += v;
            }
        }
        // Bayer has two green phases. Halving is exact, as is division by 2.
        rgb[1] *= 0.5;
        rgb.into_iter().fold(f32::INFINITY, f32::min).max(0.)
    }
    /// MIN for one lower-left row, `x` in `x0..x0 + out.len()`. Interior sites
    /// need no lattice clamps; their sums keep `minimum`'s operand order.
    fn minimum_row(&self, y: usize, x0: usize, out: &mut [f32]) {
        let interior_y = y > 0 && y + 1 < self.h;
        let (prev, row, next) = if interior_y {
            let row = |y: usize| &self.raw[self.pixel(0, y)..][..self.w];
            (row(y - 1), row(y), row(y + 1))
        } else {
            (&[][..], &[][..], &[][..])
        };
        for (i, out) in out.iter_mut().enumerate() {
            let x = x0 + i;
            if !interior_y || x == 0 || x + 1 >= self.w {
                *out = self.minimum(x, y);
                continue;
            }
            let mut rgb = [0f32; 3];
            for sy in 0..2 {
                for sx in 0..2 {
                    let v = match ((x & 1) == sx, (y & 1) == sy) {
                        (true, true) => row[x],
                        (true, false) => (prev[x] + next[x]) * 0.5,
                        (false, true) => (row[x - 1] + row[x + 1]) * 0.5,
                        (false, false) => {
                            (prev[x - 1] + prev[x + 1] + next[x - 1] + next[x + 1]) * 0.25
                        }
                    };
                    rgb[self.phase[sy][sx]] += v;
                }
            }
            rgb[1] *= 0.5;
            *out = rgb.into_iter().fold(f32::INFINITY, f32::min).max(0.);
        }
    }
}

/// Inclusive lower-left rectangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rect {
    x: [usize; 2],
    y: [usize; 2],
}
impl Rect {
    fn union(self, other: Self) -> Self {
        Self {
            x: [self.x[0].min(other.x[0]), self.x[1].max(other.x[1])],
            y: [self.y[0].min(other.y[0]), self.y[1].max(other.y[1])],
        }
    }
    fn grow(self, by: usize, w: usize, h: usize) -> Self {
        Self {
            x: [self.x[0].saturating_sub(by), (self.x[1] + by).min(w - 1)],
            y: [self.y[0].saturating_sub(by), (self.y[1] + by).min(h - 1)],
        }
    }
    fn width(self) -> usize {
        self.x[1] - self.x[0] + 1
    }
    fn height(self) -> usize {
        self.y[1] - self.y[0] + 1
    }
    fn contains(self, x: usize, y: usize) -> bool {
        (self.x[0]..=self.x[1]).contains(&x) && (self.y[0]..=self.y[1]).contains(&y)
    }
}

/// Samples above each color's repair threshold: count and extent.
#[derive(Clone, Copy, Debug, Default)]
struct Clipped {
    count: usize,
    extent: Option<Rect>,
}
impl Clipped {
    fn add(&mut self, x: usize, y: usize) {
        self.count += 1;
        let point = Rect {
            x: [x, x],
            y: [y, y],
        };
        self.extent = Some(self.extent.map_or(point, |r| r.union(point)));
    }
    fn merge(self, other: Self) -> Self {
        Self {
            count: self.count + other.count,
            extent: match (self.extent, other.extent) {
                (Some(a), Some(b)) => Some(a.union(b)),
                (a, b) => a.or(b),
            },
        }
    }
}
/// One parallel CFA pass shared by admission and restore.
fn summarize(view: &View<'_>, thresholds: [f32; 3]) -> [Clipped; 3] {
    (0..view.h)
        .into_par_iter()
        .fold(
            || [Clipped::default(); 3],
            |mut acc, y| {
                let row = &view.raw[view.pixel(0, y)..][..view.w];
                for (x, &v) in row.iter().enumerate() {
                    // NaN is not a donor: like any sample above the
                    // threshold, it may become a repair vertex.
                    let c = view.color(x, y);
                    if v > thresholds[c] || v.is_nan() {
                        acc[c].add(x, y);
                    }
                }
                acc
            },
        )
        .reduce(
            || [Clipped::default(); 3],
            |a, b| std::array::from_fn(|c| a[c].merge(b[c])),
        )
}

/// MIN over a lower-left window; outside it no repair vertex or donor exists.
struct Minimum {
    window: Rect,
    data: Vec<f32>,
}
impl Minimum {
    fn new(view: &View<'_>, window: Rect) -> Self {
        let w = window.width();
        let mut data = vec![0.; w * window.height()];
        data.par_chunks_mut(w)
            .enumerate()
            .for_each(|(i, row)| view.minimum_row(window.y[0] + i, window.x[0], row));
        Self { window, data }
    }
    fn at(&self, x: usize, y: usize) -> f32 {
        self.data[(y - self.window.y[0]) * self.window.width() + x - self.window.x[0]]
    }
}

/// One color field's sites inside its repair window, in lower-left scan order.
struct Lattice {
    green: bool,
    window: Rect,
    /// First lattice column/row inside the window (red/blue only).
    origin: [usize; 2],
    pitch: usize,
    rows: usize,
}
impl Lattice {
    fn new(v: &View<'_>, color: usize, window: Rect) -> Self {
        let green = color == 1;
        let (sx, sy) = (0..2)
            .flat_map(|y| (0..2).map(move |x| (x, y)))
            .find(|&(x, y)| v.color(x, y) == color)
            .unwrap();
        let first = |start: usize, phase: usize| start + ((start & 1) ^ phase);
        let origin = [first(window.x[0], sx), first(window.y[0], sy)];
        let (pitch, rows) = if green {
            (window.width().div_ceil(2), window.height())
        } else {
            (
                (window.x[1] + 2).saturating_sub(origin[0]) / 2,
                (window.y[1] + 2).saturating_sub(origin[1]) / 2,
            )
        };
        Self {
            green,
            window,
            origin,
            pitch,
            rows,
        }
    }
    fn slot(&self, x: usize, y: usize) -> Option<usize> {
        if !self.window.contains(x, y) {
            return None;
        }
        let row = if self.green {
            y - self.window.y[0]
        } else {
            (y - self.origin[1]) / 2
        };
        Some(row * self.pitch + self.column(x))
    }
    fn column(&self, x: usize) -> usize {
        (x - if self.green {
            self.window.x[0]
        } else {
            self.origin[0]
        }) / 2
    }
    /// The lower-left `y` of lattice row `row`; rows ascend in `y`.
    fn y(&self, row: usize) -> usize {
        if self.green {
            self.window.y[0] + row
        } else {
            self.origin[1] + 2 * row
        }
    }
    /// This field's sites on lower-left row `y`, ascending.
    fn xs(&self, v: &View<'_>, y: usize) -> std::iter::StepBy<std::ops::RangeInclusive<usize>> {
        let start = if self.green {
            let phase = usize::from(v.color(0, y) != 1);
            self.window.x[0] + ((self.window.x[0] & 1) ^ phase)
        } else {
            self.origin[0]
        };
        (start..=self.window.x[1]).step_by(2)
    }
}

/// A color field's prepared solve and the storage indices it repairs.
struct Field {
    color: usize,
    pixels: Vec<usize>,
    system: Hierarchy,
}

fn restore(
    image: &mut BayerImage<Linear>,
    clipping: [f32; 3],
    backend: &dyn ComputeBackend,
    settings: Settings,
) -> Result<()> {
    settings.validate()?;
    ensure!(
        clipping.iter().all(|v| v.is_finite() && *v > 0.),
        "invalid minrest sensor clipping levels"
    );
    let clips = clipping;
    let thresholds = clips.map(|v| START * v);
    let view = View::new(image);
    let clipped = summarize(&view, thresholds);
    // Cheap no-op: do not allocate guide/maps for ordinary unclipped frames.
    let Some(union) = clipped.iter().filter_map(|c| c.extent).reduce(Rect::union) else {
        return Ok(());
    };
    let (w, h) = (view.w, view.h);
    let windows = clipped.map(|c| c.extent.map(|r| r.grow(REACH, w, h)));
    // Keep the full parallel stencil, but only inside the clipped extent: a
    // rectangle costs no marking, unlike rejected sparse support evaluation.
    let minimum = Minimum::new(&view, union.grow(REACH, w, h));
    let budget = settings.budget();
    let edge_floor = settings.edge_floor;
    let field = |view: &View<'_>, color: usize| -> Result<Option<Field>> {
        windows[color].map_or(Ok(None), |window| {
            assemble(view, &minimum, thresholds, color, edge_floor, window)
        })
    };
    // Color fields are independent: each reads and writes only its own
    // photosites, and MIN is frozen. Overlap one field's solve with the next
    // field's assembly; admission reserves the two largest fields.
    let order = [0, 2, 1];
    let mut pending = field(&view, order[0])?;
    for next in order[1..].iter().copied().map(Some).chain([None]) {
        let view = View::new(image);
        let (solved, assembled) = rayon::join(
            || {
                pending
                    .take()
                    .map(|f| backend.solve_laplacian(&f.system, budget).map(|q| (f, q)))
                    .transpose()
            },
            || next.map_or(Ok(None), |color| field(&view, color)),
        );
        if let Some((f, ratios)) = solved? {
            write(image, &minimum, &f, &ratios, thresholds, clips)?;
        }
        pending = assembled?;
    }
    Ok(())
}

fn write(
    image: &mut BayerImage<Linear>,
    minimum: &Minimum,
    field: &Field,
    ratios: &[f32],
    thresholds: [f32; 3],
    clips: [f32; 3],
) -> Result<()> {
    ensure!(
        ratios.len() == field.pixels.len(),
        "invalid minrest solve length"
    );
    let (w, h) = (image.size().width, image.size().height);
    let raw = image.plane.data_mut();
    let (low, high) = (thresholds[field.color], clips[field.color]);
    let results: Vec<f32> = field
        .pixels
        .par_iter()
        .zip(ratios)
        .map(|(&p, &q)| {
            let measured = raw[p];
            let prediction = q.max(0.) * minimum.at(p % w, h - 1 - p / w);
            let t = ((measured - low) / (high - low)).clamp(0., 1.);
            // Lower bound: raise a sample, never lower it.
            measured + t * t * (3. - 2. * t) * (prediction - measured).max(0.)
        })
        .collect();
    ensure!(
        results.par_iter().all(|v| v.is_finite()),
        "nonfinite minrest reconstructed sample"
    );
    for (&p, v) in field.pixels.iter().zip(results) {
        raw[p] = v;
    }
    Ok(())
}

fn assemble(
    v: &View<'_>,
    minimum: &Minimum,
    thresholds: [f32; 3],
    color: usize,
    edge_floor: f32,
    window: Rect,
) -> Result<Option<Field>> {
    let lattice = Lattice::new(v, color, window);
    let green = lattice.green;
    // Fixed donors -2, unknown candidates -1, visited -4, absent -3.
    // Rows classify independently; candidates keep lower-left scan order.
    let mut index = vec![-3i32; lattice.pitch * lattice.rows];
    let candidates: Vec<(usize, usize)> = index
        .par_chunks_mut(lattice.pitch.max(1))
        .enumerate()
        .flat_map_iter(|(row, slots)| {
            let y = lattice.y(row);
            let mut found = Vec::new();
            for x in lattice.xs(v, y) {
                let s = v.raw(x, y);
                if s < 0. || minimum.at(x, y) <= MINIMUM {
                    continue;
                }
                let slot = &mut slots[lattice.column(x)];
                if s <= thresholds[color] {
                    *slot = -2;
                } else {
                    *slot = -1;
                    found.push((x, y));
                }
            }
            found
        })
        .collect();
    let steps = if green {
        [(-1, -1), (1, -1), (-1, 1), (1, 1)]
    } else {
        [(-2, 0), (2, 0), (0, -2), (0, 2)]
    };
    let neighbors = |x: usize, y: usize| {
        steps.map(|(dx, dy)| {
            v.neighbor(x, y, dx, dy)
                .and_then(|(xx, yy)| Some((xx, yy, lattice.slot(xx, yy)?)))
        })
    };
    let mut points = Vec::new();
    let mut queue = Vec::new();
    // Drop components without any measured donor. They are singular Neumann
    // systems and contain no information to restore; leave raw unchanged.
    for (x, y) in candidates {
        let slot = lattice.slot(x, y).unwrap();
        if index[slot] != -1 {
            continue;
        }
        queue.clear();
        queue.push((x, y, slot));
        index[slot] = -4;
        let mut anchor = false;
        let mut i = 0;
        while i < queue.len() {
            let (x, y, _) = queue[i];
            i += 1;
            for (xx, yy, j) in neighbors(x, y).into_iter().flatten() {
                if index[j] == -2 {
                    anchor = true;
                } else if index[j] == -1 {
                    index[j] = -4;
                    queue.push((xx, yy, j));
                }
            }
        }
        for &(x, y, slot) in &queue {
            if anchor {
                index[slot] = i32::try_from(points.len())?;
                points.push((x, y));
            } else {
                index[slot] = -3;
            }
        }
    }
    if points.is_empty() {
        return Ok(None);
    }
    let coords: Vec<[i32; 2]> = points
        .iter()
        .map(|&(x, y)| {
            if green {
                [(x + y) as i32 / 2, (x as i32 - y as i32 + v.h as i32) / 2]
            } else {
                [(x / 2) as i32, (y / 2) as i32]
            }
        })
        .collect();
    let left = coords.iter().map(|p| p[0]).min().unwrap();
    let bottom = coords.iter().map(|p| p[1]).min().unwrap();
    let coords: Vec<_> = coords
        .into_iter()
        .map(|p| [p[0] - left, p[1] - bottom])
        .collect();
    let guide = |x: usize, y: usize| (1. + minimum.at(x, y) / GUIDE_SCALE).log2();
    // Only repair vertices need a cached guide. Evaluate fixed-donor guides
    // only at boundary contacts: no logarithm over the whole window.
    let guides: Vec<f32> = points.par_iter().map(|&(x, y)| guide(x, y)).collect();
    // Rows are independent. Each symmetric edge is evaluated from both ends:
    // (a-b)^2 == (b-a)^2 exactly, so both rows receive identical weights.
    struct Assembled {
        row: Row,
        rhs: f32,
        ratios: [f32; 4],
        contacts: usize,
    }
    let rows: Vec<Assembled> = points
        .par_iter()
        .enumerate()
        .map(|(i, &(x, y))| {
            let mut a = Assembled {
                row: Row::default(),
                rhs: 0.,
                ratios: [0.; 4],
                contacts: 0,
            };
            for (k, neighbor) in neighbors(x, y).into_iter().enumerate() {
                let Some((xx, yy, slot)) = neighbor else {
                    continue;
                };
                let j = index[slot];
                if j < -2 {
                    continue;
                }
                let g = if j == -2 {
                    guide(xx, yy)
                } else {
                    guides[j as usize]
                };
                let d = (guides[i] - g) / EDGE_SIGMA;
                let weight = edge_floor + (1. - edge_floor) * (-0.5 * d * d).exp();
                a.row.diagonal += weight;
                if j == -2 {
                    let ratio = v.raw(xx, yy) / minimum.at(xx, yy);
                    a.rhs += weight * ratio;
                    a.ratios[a.contacts] = ratio;
                    a.contacts += 1;
                } else {
                    a.row.column[k] = j;
                    a.row.weight[k] = weight;
                }
            }
            a
        })
        .collect();
    // Contact statistics in vertex order: deterministic for any worker count.
    // The global mean initializes every unknown; a float32 running sum over
    // millions of contacts would lose low-order bits, so accumulate in f64.
    let mut mean = 0f64;
    let mut scale = 0f32;
    let mut contacts = 0usize;
    for a in &rows {
        for &ratio in &a.ratios[..a.contacts] {
            mean += f64::from(ratio);
            scale = scale.max(ratio.abs());
            contacts += 1;
        }
    }
    let rhs = rows.iter().map(|a| a.rhs).collect();
    let rows = rows.into_iter().map(|a| a.row).collect();
    let initial = (mean / contacts as f64) as f32;
    let system = Hierarchy::new(rows, coords, rhs, initial, scale)?;
    let pixels = points.iter().map(|&(x, y)| v.pixel(x, y)).collect();
    Ok(Some(Field {
        color,
        pixels,
        system,
    }))
}

/// Admission bound for the decoded CFA, before allocating MIN or any graph.
/// Only samples above the repair threshold can become unknowns. Missing MIN or
/// missing donors can remove vertices, so counting them all is conservative.
/// Each aggregate level has at most U vertices and at most the number of cells
/// in its bounding box. This handles sparse, disconnected highlights without
/// pretending that their hierarchy shrinks by four at every level.
///
/// Per unknown, 192 bytes cover assembly's candidate, BFS, coordinate, guide,
/// row and pixel storage with Vec growth; per hierarchy row on every level,
/// 80 bytes cover the stored row, children, right-hand side and solver
/// vectors. Measured against peak allocations over 42 real frames, the bound
/// keeps at least 14% headroom (median 1.7x). Dense window storage is exact:
/// MIN covers the clipped extent plus its two-pixel reach, and each field's
/// phase index covers its lattice (red and blue halve both axes). One field's
/// solve overlaps the next field's assembly, so reserve the two largest
/// fields. This is host reservation accounting; the Vulkan backend also
/// enforces its GPU cap.
pub(crate) fn scratch_bytes(image: &BayerImage<Linear>, clipping: [f32; 3]) -> Result<usize> {
    ensure!(
        clipping.iter().all(|v| v.is_finite() && *v > 0.),
        "invalid minrest sensor clipping levels"
    );
    let view = View::new(image);
    let (w, h) = (view.w, view.h);
    let clipped = summarize(&view, clipping.map(|v| START * v));
    let Some(union) = clipped.iter().filter_map(|c| c.extent).reduce(Rect::union) else {
        return Ok(0);
    };
    let mut fields = [0usize; 3];
    for (c, clipped) in clipped.iter().enumerate() {
        let Some(extent) = clipped.extent else {
            continue;
        };
        let u = clipped.count;
        let window = extent.grow(REACH, w, h);
        // Lattice bounding box: red/blue halve both axes; green's rotated
        // coordinates span half the window's width plus height on each axis.
        let (mut lw, mut lh) = if c == 1 {
            let span = (window.width() + window.height()).div_ceil(2) + 1;
            (span, span)
        } else {
            (window.width().div_ceil(2), window.height().div_ceil(2))
        };
        let grid = Hierarchy::grid_cells(lw, lh)
            .checked_mul(4)
            .context("minrest hierarchy bound overflow")?;
        let mut n = u;
        let mut levels = n;
        while n > laplacian::TERMINAL_ROWS {
            lw = lw.div_ceil(2);
            lh = lh.div_ceil(2);
            n = u.min(
                lw.checked_mul(lh)
                    .context("minrest hierarchy bound overflow")?,
            );
            levels = levels
                .checked_add(n)
                .context("minrest hierarchy bound overflow")?;
        }
        // The phase index covers this field's lattice at four bytes per site.
        let rows = if c == 1 {
            window.height()
        } else {
            window.height().div_ceil(2)
        };
        let index = window.width().div_ceil(2) * rows * 4;
        fields[c] = levels
            .checked_mul(80)
            .and_then(|v| v.checked_add(u.checked_mul(192)?))
            .and_then(|v| v.checked_add(grid))
            .and_then(|v| v.checked_add(index))
            .context("minrest scratch overflow")?;
    }
    fields.sort_unstable();
    let window = union.grow(REACH, w, h);
    // MIN is 4 bytes per windowed pixel. Small terminal matrices fit in 1 MiB.
    (window.width() * window.height())
        .checked_mul(4)
        .and_then(|v| v.checked_add(fields[1]))
        .and_then(|v| v.checked_add(fields[2]))
        .and_then(|v| v.checked_add(1024 * 1024))
        .context("minrest scratch overflow")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{Plane, Size};
    fn sparse(size: Size, pattern: BayerPattern) -> BayerImage<Linear> {
        BayerImage::<Linear>::new(
            Plane::from_fn(size, |x, y| if x % 31 < 5 && y % 29 < 5 { 1. } else { 0.5 }),
            pattern,
        )
        .unwrap()
    }
    #[test]
    fn sparse_disconnected_highlights_have_a_bounded_hierarchy_and_no_clip_is_free() {
        let size = Size::new(513, 389).unwrap();
        for pattern in BayerPattern::ALL {
            let clean = BayerImage::<Linear>::new(
                Plane::new(size, vec![0.5; size.pixels()]).unwrap(),
                pattern,
            )
            .unwrap();
            assert_eq!(scratch_bytes(&clean, [1.; 3]).unwrap(), 0);
            let sparse = sparse(size, pattern);
            let bound = scratch_bytes(&sparse, [1.; 3]).unwrap();
            assert!(bound < size.pixels() * 192);
            // Both resident hierarchies and MIN must fit the admission bound
            // even when sparse levels shrink slowly.
            assert!(resident(&sparse) < bound);
            // A dense clipped block: vertices, not windows, dominate.
            let block = BayerImage::<Linear>::new(
                Plane::from_fn(size, |x, y| {
                    if (100..400).contains(&x) && (80..300).contains(&y) {
                        1.
                    } else {
                        0.5
                    }
                }),
                pattern,
            )
            .unwrap();
            let bound = scratch_bytes(&block, [1.; 3]).unwrap();
            let resident = resident(&block);
            assert!(
                resident < bound && bound < 3 * resident,
                "{resident} {bound}"
            );
        }
    }
    /// MIN, each field's phase index and its hierarchy at the documented
    /// per-row costs, for the two largest fields.
    fn resident(image: &BayerImage<Linear>) -> usize {
        let view = View::new(image);
        let full = Rect {
            x: [0, view.w - 1],
            y: [0, view.h - 1],
        };
        let minimum = Minimum::new(&view, full);
        let mut fields: Vec<usize> = (0..3)
            .map(|color| {
                let Some(field) = assemble(&view, &minimum, [0.96; 3], color, 0.01, full).unwrap()
                else {
                    return 0;
                };
                let lattice = Lattice::new(&view, color, full);
                let h = &field.system;
                80 * h.rows() + 192 * h.rhs.len() + 4 * lattice.pitch * lattice.rows
            })
            .collect();
        fields.sort_unstable();
        4 * view.w * view.h + fields[1] + fields[2]
    }
    #[test]
    fn windowed_min_and_fields_match_full_frame_evaluation() {
        for pattern in BayerPattern::ALL {
            for (w, h) in [(7, 5), (8, 6), (64, 41), (65, 40)] {
                let size = Size::new(w, h).unwrap();
                let image = BayerImage::<Linear>::new(
                    Plane::from_fn(size, |x, y| {
                        let r = (x * 7 + y * 13) % 17;
                        if (w / 3..w * 2 / 3).contains(&x) && (h / 4..h * 3 / 4).contains(&y) {
                            1.2 - 0.01 * r as f32
                        } else {
                            0.05 * r as f32 - 0.1
                        }
                    }),
                    pattern,
                )
                .unwrap();
                let view = View::new(&image);
                let full = Rect {
                    x: [0, w - 1],
                    y: [0, h - 1],
                };
                let dense = Minimum::new(&view, full);
                for y in 0..h {
                    for x in 0..w {
                        assert_eq!(
                            dense.at(x, y).to_bits(),
                            view.minimum(x, y).to_bits(),
                            "{pattern:?} {w}x{h} ({x},{y})"
                        );
                        assert_eq!(
                            view.color(x, y),
                            pattern.channel(x, h - 1 - y),
                            "{pattern:?}"
                        );
                    }
                }
                let thresholds = [0.96; 3];
                let clipped = summarize(&view, thresholds);
                let union = clipped.iter().filter_map(|c| c.extent).reduce(Rect::union);
                let windowed = Minimum::new(&view, union.unwrap().grow(REACH, w, h));
                for (color, clipped) in clipped.iter().enumerate() {
                    let window = clipped.extent.unwrap().grow(REACH, w, h);
                    let a = assemble(&view, &dense, thresholds, color, 0.01, full).unwrap();
                    let b = assemble(&view, &windowed, thresholds, color, 0.01, window).unwrap();
                    let (Some(a), Some(b)) = (a, b) else {
                        panic!("{pattern:?} {w}x{h} color {color} has no field");
                    };
                    assert_eq!(a.pixels, b.pixels);
                    assert_eq!(a.system.offsets, b.system.offsets);
                    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&a.system.diagonal), bits(&b.system.diagonal));
                    assert_eq!(bits(&a.system.rhs), bits(&b.system.rhs));
                    assert_eq!(a.system.column, b.system.column);
                    assert_eq!(a.system.initial.to_bits(), b.system.initial.to_bits());
                }
            }
        }
    }
}
