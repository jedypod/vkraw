//! Ratio Harmonic Infill (`rhi`), the accepted BayerSharedGreen_v1 model.
//!
//! Work before demosaicing and white balance: saturation belongs to measured
//! photosites, not interpolated RGB. Independent aligned MIN supplies tone;
//! guided harmonic raw/MIN ratios supply color. Both green phases share one
//! quincunx graph, avoiding separate-green disagreement on flat clipped areas.
//!
//! Each clipped region's capped Galerkin-PCG solve starts at the mean of its
//! own donor contacts, so it is not pulled toward other highlights' colors;
//! regions of at most [`EXACT_MAX`] unknowns are solved exactly instead. No
//! donor bias, mask dilation or MIN median is present: those experiments
//! altered useful color or suppressed detail. Prevent descent (off by
//! default) keeps a repaired photosite at or above its measurement: a clipped
//! sample only underestimates the scene, and predictions below it (from MIN
//! or ratio donors across a sharp color edge) can darken clip edges into a
//! Bayer-aliased line. But where a smooth gradient's prediction dips just
//! below the clip, that bound holds a flat shelf at the clip instead.
//!
//! X-Trans sensors use the same model with their own MIN, graph and lattice
//! coordinates, a tile notch on MIN and a measured saturation plateau for the
//! blend (see [`xtrans`]).
use super::{HighlightReconstruction, Repair};
use crate::{
    image::{self, CfaImage, CfaKind, Linear, RgbImage},
    laplacian::{self, Hierarchy, Row, SLOTS},
};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
mod xtrans;

/// The accepted defaults are budgets, not a promise of full convergence.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub max_iterations: usize,
    pub tolerance: f64,
    /// Color spread: MIN guide differences, roughly stops of MIN, below
    /// about this width are smoothed over; larger ones are tone edges.
    pub guide_sigma: f32,
    /// Samples above this fraction of their channel clip are repaired,
    /// blending in up to the clip; samples at or below it are donors. Capped
    /// at [`HEADROOM`] times each colour's saturation level.
    pub threshold: f32,
    /// Neutralize: repaired colors within this chrominance distance of the
    /// clip color (clip times white-balance gains, magenta on most cameras)
    /// are moved toward neutral after the solve; 0 is off. See [`Tint`].
    pub neutralize: f32,
    /// Prevent descent: a repaired sample never goes below its measurement.
    /// Off follows a prediction below a clipped sample, avoiding a flat
    /// shelf at the clip in smooth gradients; on protects sharp color edges.
    pub prevent_descent: bool,
    /// Extrapolation (tone dome) peak in stops above the clip; 0 disables. In cores where
    /// MIN itself is clipped, MIN's outward slope continues inward instead of
    /// a flat plateau; each core keeps that natural shape, scaled down as a
    /// whole if it would rise higher than this. Invents tone: opt-in.
    pub dome_peak: f32,
}
impl Settings {
    pub const DEFAULT: Self = Self {
        max_iterations: 10,
        tolerance: 0.001,
        guide_sigma: 0.1,
        threshold: 0.95,
        neutralize: 0.,
        prevent_descent: false,
        dome_peak: 0.,
    };
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.max_iterations <= u32::MAX as usize,
            "rhi iteration budget exceeds u32"
        );
        ensure!(
            (self.tolerance as f32).is_finite() && (self.tolerance as f32) > 0.,
            "rhi tolerance must be finite and positive"
        );
        ensure!(
            self.guide_sigma.is_finite() && self.guide_sigma > 0.,
            "rhi color spread must be finite and positive"
        );
        ensure!(
            self.threshold.is_finite() && (0.5..=1.).contains(&self.threshold),
            "rhi threshold must be in [.5, 1]"
        );
        ensure!(
            self.neutralize.is_finite() && (0. ..=2.).contains(&self.neutralize),
            "rhi neutralize must be finite and in [0, 2]"
        );
        ensure!(
            self.dome_peak.is_finite() && (0. ..=8.).contains(&self.dome_peak),
            "rhi dome peak must be finite and in [0, 8] stops"
        );
        Ok(())
    }
    /// The tolerance is parsed as f64 and converted once; it does not select
    /// processing precision.
    pub fn budget(self) -> laplacian::Budget {
        laplacian::Budget {
            max_iterations: self.max_iterations as u32,
            tolerance: self.tolerance as f32,
            guard: true,
        }
    }
}
impl Default for Settings {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Rhi {
    pub settings: Settings,
}
pub static RHI: Rhi = Rhi {
    settings: Settings::DEFAULT,
};
/// Highest threshold, times a colour's saturation level: just below it, so
/// a colour that saturates under its reference is still repaired.
const HEADROOM: f32 = 0.99;
/// Clipped regions with at most this many unknowns are solved exactly (dense
/// Cholesky, n^3/3) instead of by capped multigrid-PCG.
const EXACT_MAX: usize = 256;
/// Minimum neighbor conductance: keeps every region touching a donor
/// positive definite while letting little color cross tone edges.
const EDGE_FLOOR: f32 = 0.003;
/// Dome: the ring and the two-pixel slope sample lie within three pixels of a core.
const DOME_REACH: usize = 3;
/// Dome Poisson/Laplace solves start from zero or the ring mean, far from
/// their answer; give them their own budget and no divergence guard.
const DOME_BUDGET: laplacian::Budget = laplacian::Budget {
    max_iterations: 64,
    tolerance: 1e-5,
    guard: false,
};
/// Smallest usable minimum-channel estimate; also the floor of its logarithm.
const MINIMUM: f32 = 1e-6;
/// Narrowest blend from the threshold to the ceiling, relative to the threshold.
const MIN_BLEND_WIDTH: f32 = 1e-3;
/// Floor of the dome's exit-time solve where the slope is divided by it.
const MIN_EXIT_TIME: f32 = 1e-9;
const GUIDE_SCALE: f32 = 0.1;
/// Lattice step: every neighbor of a repair vertex lies within two pixels.
const REACH: usize = 2;
static SETTINGS: [crate::backend::Setting; 7] = {
    use crate::backend::{Setting, SettingKind};
    [
        Setting {
            id: "extrapolate",
            label: "Extrapolate",
            help: "Continues the highlight gradient around fully clipped areas upward instead of leaving a flat clip, rising at most this many stops above it. Invents tone: suits rounded light sources. 0 is off.",
            kind: SettingKind::Float {
                min: 0.,
                max: 8.,
                min_exclusive: false,
                log: false,
            },
            default: 0.,
            unit: "stops",
            slider: Some((0., 8.)),
        },
        Setting {
            id: "threshold",
            label: "Threshold",
            help: "Samples above this fraction of their channel clip are repaired, blending in up to the clip; samples at or below it are donors. Never above 99% of where each channel actually saturates. Lower it when colors already converge toward white below the clip.",
            kind: SettingKind::Float {
                min: 0.5,
                max: 1.,
                min_exclusive: false,
                log: false,
            },
            default: 0.95,
            unit: "",
            slider: Some((0.5, 1.)),
        },
        Setting {
            id: "prevent-descent",
            label: "Prevent descent",
            help: "Repaired values never go below what the photosite recorded. A clipped photosite only underestimates the scene, so this keeps reconstruction from darkening clip edges where colors change sharply. In smooth gradients, such as sky around the sun, it can instead hold a flat ring at the clip where reconstruction dips below the recorded value. Off follows the reconstruction there.",
            kind: SettingKind::Bool,
            default: 0.,
            unit: "",
            slider: None,
        },
        Setting {
            id: "color-spread",
            label: "Color spread",
            help: "How far restored color spreads across changes in highlight level inside a clipped region: changes smaller than about this many stops are crossed freely, larger ones act as edges. Raise it if color stops short at soft gradients; lower it if color leaks across hard edges.",
            kind: SettingKind::Float {
                min: 0.,
                max: f32::MAX as f64,
                min_exclusive: true,
                log: true,
            },
            default: 0.1,
            unit: "stops",
            slider: Some((0.01, 1.)),
        },
        Setting {
            id: "neutralize",
            label: "Neutralize",
            help: "Removes the white-balance tint of clipped highlights. A clipped photosite records raw white, which white balance turns into a tint (magenta on most cameras), and reconstruction can carry it into the repaired area. After reconstruction, repaired colors within this chrominance distance of that tint are moved toward neutral: fully at the tint itself, fading out toward the edge of the range. Colors further away and unrepaired photosites are unchanged. Also neutralizes genuinely magenta clipped light. 0 is off; 0.5 to 1 removes the tint on typical frames.",
            kind: SettingKind::Float {
                min: 0.,
                max: 2.,
                min_exclusive: false,
                log: false,
            },
            default: 0.,
            unit: "",
            slider: Some((0., 1.)),
        },
        Setting {
            id: "iterations",
            label: "Iterations",
            help: "Maximum solver iterations per color field. 0 returns the initialization.",
            kind: SettingKind::Integer {
                min: 0,
                max: u32::MAX as u64,
            },
            default: Settings::DEFAULT.max_iterations as f64,
            unit: "",
            slider: Some((0., 64.)),
        },
        Setting {
            id: "tolerance",
            label: "Residual tolerance",
            help: "Normalized residual at which a solve stops early. Smaller values iterate longer.",
            kind: SettingKind::Float {
                min: 0.,
                max: f32::MAX as f64,
                min_exclusive: true,
                log: true,
            },
            default: Settings::DEFAULT.tolerance,
            unit: "",
            slider: Some((1e-7, 1e-1)),
        },
    ]
};
impl HighlightReconstruction for Rhi {
    fn name(&self) -> &'static str {
        "rhi"
    }
    fn label(&self) -> &'static str {
        "RHI"
    }
    fn description(&self) -> &'static str {
        "Ratio harmonic infill: restores clipped Bayer and X-Trans samples from unclipped neighbors before demosaicing, and clipped channels of sources stored demosaiced."
    }
    /// Only neutralize reads the gains: the solve itself works in camera space.
    fn uses_white_balance(&self) -> bool {
        self.settings.neutralize > 0.
    }
    /// Samples above the threshold are unknowns the solve rewrites.
    fn cfa_clip_fraction(&self) -> Option<f32> {
        Some(self.settings.threshold)
    }
    fn settings(&self) -> &'static [crate::backend::Setting] {
        &SETTINGS
    }
    fn setting_values(&self) -> Vec<f64> {
        let s = self.settings;
        vec![
            crate::backend::widen(s.dome_peak),
            crate::backend::widen(s.threshold),
            f64::from(u8::from(s.prevent_descent)),
            crate::backend::widen(s.guide_sigma),
            crate::backend::widen(s.neutralize),
            s.max_iterations as f64,
            s.tolerance,
        ]
    }
    fn configure(&self, values: &[f64]) -> Result<super::Method> {
        crate::backend::check_settings(&SETTINGS, values)?;
        let settings = Settings {
            dome_peak: values[0] as f32,
            threshold: values[1] as f32,
            prevent_descent: values[2] != 0.,
            guide_sigma: values[3] as f32,
            neutralize: values[4] as f32,
            max_iterations: values[5] as usize,
            tolerance: values[6],
        };
        settings.validate()?;
        Ok(std::sync::Arc::new(Rhi { settings }))
    }
    fn supports(&self, kind: CfaKind) -> bool {
        matches!(kind, CfaKind::Bayer | CfaKind::XTrans)
    }
    fn scratch_bytes_per_pixel(&self) -> usize {
        // Fallback for size-only callers. Live scheduler scans decoded
        // samples and uses scratch_bytes() instead of this dense allowance.
        // Compact graphs are image-wide. Never tile: a crop changes their
        // boundary conditions, global initialization and capped solution.
        192
    }
    fn apply_cfa(
        &self,
        image: &mut CfaImage<Linear>,
        area: image::Rect,
        clipping: [f32; 3],
        gains: [f32; 3],
        solver: &super::Solver<'_>,
    ) -> Result<Option<Vec<(String, String)>>> {
        let levels = restore(image, area, clipping, gains, solver, self.settings)?;
        Ok(Some(level_metadata(image, levels)))
    }
    /// Only the tint depends on what [`Self::finish_cfa`] receives.
    fn solve_cfa(
        &self,
        image: &mut CfaImage<Linear>,
        area: image::Rect,
        clipping: [f32; 3],
        solver: &super::Solver<'_>,
    ) -> Result<Option<Repair>> {
        solve(image, area, clipping, solver, self.settings, true).map(Some)
    }
    fn finish_cfa(
        &self,
        image: &mut CfaImage<Linear>,
        area: image::Rect,
        clipping: [f32; 3],
        gains: [f32; 3],
        repair: &Repair,
    ) -> Result<Option<Vec<(String, String)>>> {
        let tint = Tint::new(clipping, gains, self.settings.neutralize)?;
        settle(image, area, tint.as_ref(), repair.sites())?;
        Ok(Some(level_metadata(image, repair.levels())))
    }
    fn apply_rgb(
        &self,
        image: &mut RgbImage<Linear>,
        area: image::Rect,
        clipping: [Option<f32>; 3],
        gains: [f32; 3],
        solver: &super::Solver<'_>,
    ) -> Result<Option<Vec<(String, String)>>> {
        restore_rgb(image, area, clipping, gains, solver, self.settings, None)?;
        Ok(Some(Vec::new()))
    }
    /// Its tiles are [`TILE`] square and grow by one, and its reads reach at
    /// most [`DOME_REACH`] pixels beyond them: two tiles cover both.
    fn sparse_rgb_fraction(&self) -> Option<f32> {
        Some(self.settings.threshold.min(HEADROOM))
    }
    fn apply_rgb_recorded(
        &self,
        image: &mut RgbImage<Linear>,
        area: image::Rect,
        clipping: [Option<f32>; 3],
        gains: [f32; 3],
        solver: &super::Solver<'_>,
        sites: &mut Vec<usize>,
    ) -> Result<Option<Vec<(String, String)>>> {
        restore_rgb(
            image,
            area,
            clipping,
            gains,
            solver,
            self.settings,
            Some(sites),
        )?;
        Ok(Some(Vec::new()))
    }
    fn measures_scratch(&self) -> bool {
        true
    }
    fn scratch_bytes_rgb(
        &self,
        image: &RgbImage<Linear>,
        area: image::Rect,
        clipping: [Option<f32>; 3],
    ) -> Result<usize> {
        scratch_bytes_rgb(image, area, clipping, self.settings)
    }
    fn scratch_bytes(
        &self,
        image: &CfaImage<Linear>,
        area: image::Rect,
        clipping: [f32; 3],
    ) -> Result<usize> {
        scratch_bytes(image, area, clipping, self.settings)
    }
    fn metadata(&self) -> Vec<(String, String)> {
        vec![
            (
                "rhi-iterations".into(),
                self.settings.max_iterations.to_string(),
            ),
            ("rhi-tolerance".into(), self.settings.tolerance.to_string()),
            (
                "rhi-color-spread".into(),
                self.settings.guide_sigma.to_string(),
            ),
            ("rhi-threshold".into(), self.settings.threshold.to_string()),
            (
                "rhi-neutralize".into(),
                self.settings.neutralize.to_string(),
            ),
            (
                "rhi-prevent-descent".into(),
                self.settings.prevent_descent.to_string(),
            ),
            (
                "rhi-extrapolate".into(),
                self.settings.dome_peak.to_string(),
            ),
        ]
    }
}

// Keep Nuke's lower-left traversal/aggregation convention without copying or
// flipping the scalar CFA. BayerPattern is still specified at image top-left.
// This matters for numerical parity of a deliberately capped multigrid solve:
// it fixes 2x2 aggregation parity and vertex order. All (x, y) here are in this
// lower-left frame of the image area; only `pixel` maps them to storage.
//
// The area is the sensor's active area. Photosites outside it are not image:
// on some cameras they are a saturated strip, which would join every
// highlight on that edge into one region and pull its color toward the strip.
struct View<'a> {
    raw: &'a [f32],
    /// Storage row length and the area's top-left storage position.
    stride: usize,
    left: usize,
    top: usize,
    w: usize,
    h: usize,
    /// Color of each lower-left phase, `phase[y & 1][x & 1]` (Bayer).
    phase: [[usize; 2]; 2],
    /// X-Trans: color of each lower-left tile phase, `[y % 6][x % 6]`.
    xtrans: Option<[[u8; 6]; 6]>,
    /// A source stored as RGB: its three planes. `raw` is one colour's plane,
    /// every pixel is a site of that colour, and MIN reads the pixel itself.
    planes: Option<[&'a [f32]; 3]>,
}
impl<'a> View<'a> {
    fn new(image: &'a CfaImage<Linear>, area: image::Rect) -> Self {
        let (left, top, h) = (area.x, area.y, area.height);
        Self {
            raw: image.samples(),
            stride: image.size().width,
            left,
            top,
            w: area.width,
            h,
            // Storage row top + h - 1 - y has parity (top + h - 1) ^ y.
            phase: std::array::from_fn(|y| {
                std::array::from_fn(|x| image.pattern.channel(left + x, ((top + h - 1) & 1) ^ y))
            }),
            // Storage row top + h - 1 - y; + 6 keeps it nonnegative mod 6.
            xtrans: (image.pattern.kind() == CfaKind::XTrans).then(|| {
                std::array::from_fn(|y| {
                    std::array::from_fn(|x| image.pattern.channel(left + x, top + h + 5 - y) as u8)
                })
            }),
            planes: None,
        }
    }
    /// Colour `color` of an RGB image.
    fn rgb_field(image: &'a RgbImage<Linear>, area: image::Rect, color: usize) -> Self {
        let planes = image.planes().each_ref().map(|p| p.data());
        Self {
            raw: planes[color],
            stride: image.size().width,
            left: area.x,
            top: area.y,
            w: area.width,
            h: area.height,
            phase: [[color; 2]; 2],
            xtrans: None,
            planes: Some(planes),
        }
    }
}
impl View<'_> {
    fn pixel(&self, x: usize, y: usize) -> usize {
        (self.top + self.h - 1 - y) * self.stride + self.left + x
    }
    /// Inverse of `pixel`.
    fn position(&self, p: usize) -> (usize, usize) {
        (
            p % self.stride - self.left,
            self.top + self.h - 1 - p / self.stride,
        )
    }
    fn raw(&self, x: usize, y: usize) -> f32 {
        self.raw[self.pixel(x, y)]
    }
    fn color(&self, x: usize, y: usize) -> usize {
        match &self.xtrans {
            Some(t) => usize::from(t[y % 6][x % 6]),
            None => self.phase[y & 1][x & 1],
        }
    }
    /// Whether the site is above its colour's threshold; on RGB, every colour.
    fn clipped(&self, x: usize, y: usize, thresholds: [f32; 3]) -> bool {
        match self.planes {
            Some(_) => {
                let rgb = self.rgb(x, y);
                (0..3).all(|c| rgb[c] > thresholds[c])
            }
            None => self.raw(x, y) > thresholds[self.color(x, y)],
        }
    }
    fn neighbor(&self, x: usize, y: usize, dx: isize, dy: isize) -> Option<(usize, usize)> {
        let xx = x.checked_add_signed(dx)?;
        let yy = y.checked_add_signed(dy)?;
        (xx < self.w && yy < self.h).then_some((xx, yy))
    }
    fn minimum(&self, x: usize, y: usize) -> f32 {
        self.rgb(x, y)
            .into_iter()
            .fold(f32::INFINITY, f32::min)
            .max(0.)
    }
    /// The aligned per-colour samples MIN is the minimum of; X-Trans colours
    /// absent from a border neighbourhood are infinite.
    fn rgb(&self, x: usize, y: usize) -> [f32; 3] {
        if let Some(planes) = self.planes {
            let i = self.pixel(x, y);
            return planes.map(|p| p[i]);
        }
        if self.xtrans.is_some() {
            return xtrans::rgb(self, x, y);
        }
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
        rgb
    }
    /// MIN for one lower-left row, `x` in `x0..x0 + out.len()`. Interior sites
    /// need no lattice clamps; their sums keep `minimum`'s operand order.
    fn minimum_row(&self, y: usize, x0: usize, out: &mut [f32]) {
        if self.xtrans.is_some() || self.planes.is_some() {
            for (i, out) in out.iter_mut().enumerate() {
                *out = self.minimum(x0 + i, y);
            }
            return;
        }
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
    fn index(&self, x: usize, y: usize) -> usize {
        (y - self.window.y[0]) * self.window.width() + x - self.window.x[0]
    }
    fn at(&self, x: usize, y: usize) -> f32 {
        self.data[self.index(x, y)]
    }
}

impl Minimum {
    /// MIN only inside `tiles`; elsewhere 0. Nothing reads it there: every
    /// repair vertex, donor and dome sample lies within a hot tile's margin.
    fn sparse(view: &View<'_>, window: Rect, tiles: &Tiles) -> Self {
        let w = window.width();
        let mut data = vec![0.; w * window.height()];
        data.par_chunks_mut(w).enumerate().for_each(|(i, row)| {
            let y = window.y[0] + i;
            for (lo, hi) in tiles.spans(None, y, window) {
                view.minimum_row(y, lo, &mut row[lo - window.x[0]..=hi - window.x[0]]);
            }
        });
        Self { window, data }
    }
}

/// Side of a [`Tiles`] cell, in photosites. At least every lattice step and
/// [`DOME_REACH`], so one tile of margin holds every sample a vertex reads.
const TILE: usize = 32;
/// Tiles holding a sample above its colour's threshold (or NaN), grown by
/// one tile. Scattered highlights span the frame; their tiles do not.
struct Tiles {
    columns: usize,
    hot: Vec<[bool; 3]>,
}
impl Tiles {
    fn new(view: &View<'_>, thresholds: [f32; 3], extent: Rect) -> Self {
        let (columns, rows) = (view.w.div_ceil(TILE), view.h.div_ceil(TILE));
        let mut seed = vec![[false; 3]; columns * rows];
        seed.par_chunks_mut(columns)
            .enumerate()
            .for_each(|(ty, tiles)| {
                let y0 = (ty * TILE).max(extent.y[0]);
                let y1 = ((ty + 1) * TILE - 1).min(extent.y[1]);
                for y in y0..=y1 {
                    for x in extent.x[0]..=extent.x[1] {
                        let s = view.raw(x, y);
                        let c = view.color(x, y);
                        if s > thresholds[c] || s.is_nan() {
                            tiles[x / TILE][c] = true;
                        }
                    }
                }
            });
        let hot = (0..columns * rows)
            .into_par_iter()
            .map(|t| {
                let (tx, ty) = (t % columns, t / columns);
                let mut any = [false; 3];
                for yy in ty.saturating_sub(1)..=(ty + 1).min(rows - 1) {
                    for xx in tx.saturating_sub(1)..=(tx + 1).min(columns - 1) {
                        let s = seed[yy * columns + xx];
                        any = std::array::from_fn(|c| any[c] || s[c]);
                    }
                }
                any
            })
            .collect();
        Self { columns, hot }
    }
    /// Inclusive `x` spans of hot tiles (of `color`, or any) on row `y`,
    /// clipped to `window`.
    fn spans(&self, color: Option<usize>, y: usize, window: Rect) -> Vec<(usize, usize)> {
        let row = &self.hot[y / TILE * self.columns..][..self.columns];
        let hot = |t: [bool; 3]| color.map_or(t.iter().any(|&h| h), |c| t[c]);
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let first = window.x[0] / TILE;
        for (tx, &tile) in row
            .iter()
            .enumerate()
            .take(window.x[1] / TILE + 1)
            .skip(first)
        {
            if !hot(tile) {
                continue;
            }
            let lo = (tx * TILE).max(window.x[0]);
            let hi = ((tx + 1) * TILE - 1).min(window.x[1]);
            match spans.last_mut() {
                Some(last) if last.1 + 1 == lo => last.1 = hi,
                _ => spans.push((lo, hi)),
            }
        }
        spans
    }
}

/// One color field's sites inside its repair window, in lower-left scan order.
struct Lattice {
    kind: Kind,
    color: usize,
    window: Rect,
    /// First lattice column/row inside the window (Bayer red/blue only).
    origin: [usize; 2],
    pitch: usize,
    rows: usize,
}
/// The lattice a colour's sites form. One per field solve, so the X-Trans
/// tables stay inline.
#[allow(clippy::large_enum_variant)]
enum Kind {
    /// Bayer green: a quincunx, indexed by window row and every other column.
    BayerGreen,
    /// Bayer red or blue: every other row and column from `origin`.
    BayerChroma,
    XTrans(XTransLattice),
    /// RGB: every pixel of the window, indexed by window row and column.
    Rgb,
}
/// X-Trans: compact index rows are window rows; within a row, each tile
/// holds `per_row` slots, one per site of the colour in that tile row.
struct XTransLattice {
    /// Tile-aligned lower-left `x` of the first index column.
    base: usize,
    per_row: usize,
    rank: [u8; 36],
    steps: xtrans::Steps,
}
impl Lattice {
    fn new(v: &View<'_>, color: usize, window: Rect, tables: Option<&xtrans::Tables>) -> Self {
        if v.planes.is_some() {
            return Self {
                kind: Kind::Rgb,
                color,
                window,
                origin: [window.x[0], window.y[0]],
                pitch: window.width(),
                rows: window.height(),
            };
        }
        let green = color == 1;
        if let Some(t) = tables {
            let base = window.x[0] - window.x[0] % 6;
            let per_row = t.per_row[color];
            return Self {
                kind: Kind::XTrans(XTransLattice {
                    base,
                    per_row,
                    rank: t.rank[color],
                    steps: t.steps[color],
                }),
                color,
                window,
                origin: [window.x[0], window.y[0]],
                pitch: ((window.x[1] - base) / 6 + 1) * per_row,
                rows: window.height(),
            };
        }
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
            kind: if green {
                Kind::BayerGreen
            } else {
                Kind::BayerChroma
            },
            color,
            window,
            origin,
            pitch,
            rows,
        }
    }
    /// Index of a site of this colour, or None outside the window.
    fn slot(&self, x: usize, y: usize) -> Option<usize> {
        if !self.window.contains(x, y) {
            return None;
        }
        let row = match self.kind {
            Kind::BayerChroma => (y - self.origin[1]) / 2,
            Kind::BayerGreen | Kind::XTrans(_) | Kind::Rgb => y - self.window.y[0],
        };
        Some(row * self.pitch + self.column(x, y))
    }
    fn column(&self, x: usize, y: usize) -> usize {
        match &self.kind {
            Kind::XTrans(t) => {
                (x - t.base) / 6 * t.per_row + usize::from(t.rank[(y % 6) * 6 + x % 6])
            }
            Kind::BayerGreen => (x - self.window.x[0]) / 2,
            Kind::BayerChroma => (x - self.origin[0]) / 2,
            Kind::Rgb => x - self.window.x[0],
        }
    }
    /// The lower-left `y` of lattice row `row`; rows ascend in `y`.
    fn y(&self, row: usize) -> usize {
        match self.kind {
            Kind::BayerChroma => self.origin[1] + 2 * row,
            Kind::BayerGreen | Kind::XTrans(_) | Kind::Rgb => self.window.y[0] + row,
        }
    }
    /// This field's sites on lower-left row `y` within `lo..=hi`, ascending.
    fn xs<'a>(
        &'a self,
        v: &'a View<'_>,
        y: usize,
        lo: usize,
        hi: usize,
    ) -> impl Iterator<Item = usize> + 'a {
        let (start, step) = match self.kind {
            Kind::XTrans(_) | Kind::Rgb => (lo, 1),
            Kind::BayerGreen => {
                let phase = usize::from(v.color(0, y) != 1);
                (lo + ((lo & 1) ^ phase), 2)
            }
            Kind::BayerChroma => (lo + ((lo ^ self.origin[0]) & 1), 2),
        };
        let all = !matches!(self.kind, Kind::XTrans(_));
        (start..=hi)
            .step_by(step)
            .filter(move |&x| all || v.color(x, y) == self.color)
    }
    /// Neighbor steps of a site, by slot.
    fn steps<const N: usize>(&self, x: usize, y: usize) -> [Option<(isize, isize)>; N] {
        let bayer = |steps: [(isize, isize); 4]| std::array::from_fn(|k| steps.get(k).copied());
        match &self.kind {
            Kind::XTrans(t) => {
                let steps = &t.steps[(y % 6) * 6 + x % 6];
                std::array::from_fn(|k| steps[k])
            }
            Kind::BayerGreen => bayer([(-1, -1), (1, -1), (-1, 1), (1, 1)]),
            Kind::BayerChroma => bayer([(-2, 0), (2, 0), (0, -2), (0, 2)]),
            Kind::Rgb => bayer([(-1, 0), (1, 0), (0, -1), (0, 1)]),
        }
    }
}

/// A color field's prepared solve and the storage indices it repairs.
struct Field {
    color: usize,
    /// Storage indices of the multigrid rows, in vertex order.
    pixels: Vec<usize>,
    /// None when every region was small enough to solve exactly.
    system: Option<Hierarchy>,
    /// Small regions, already solved: storage index and ratio.
    exact: Vec<(usize, f32)>,
}

/// Per colour: the samples above its threshold, the threshold and where the
/// blend ends (Bayer, the reference; X-Trans, the measured saturation
/// plateau). The threshold stays at most [`HEADROOM`] times that level.
fn levels(view: &View<'_>, clips: [f32; 3], threshold: f32) -> ([Clipped; 3], [f32; 3], [f32; 3]) {
    if view.xtrans.is_none() {
        let thresholds = clips.map(|v| threshold.min(HEADROOM) * v);
        return (summarize(view, thresholds), thresholds, clips);
    }
    let requested = clips.map(|v| threshold * v);
    let saturation = xtrans::summarize(view, requested, clips);
    let highs = saturation.levels(clips);
    let thresholds: [f32; 3] = std::array::from_fn(|c| requested[c].min(HEADROOM * highs[c]));
    let clipped = if thresholds == requested {
        saturation.clipped
    } else {
        summarize(view, thresholds)
    };
    (clipped, thresholds, highs)
}

/// Where each X-Trans colour's blend ends; Bayer ends at the references.
fn level_metadata(image: &CfaImage<Linear>, levels: [f32; 3]) -> Vec<(String, String)> {
    if image.pattern.kind() == CfaKind::XTrans {
        vec![("highlight-saturation".into(), format!("{levels:?}"))]
    } else {
        Vec::new()
    }
}

/// Clip tint removal after the solve. A clip records raw white, which white
/// balance turns into the gains' color (magenta on most cameras); donors
/// beside a clip often carry it too, through clipped taps in their aligned
/// colors or purple fringing, so the repair inherits it. After every color
/// is repaired, a repaired photosite whose aligned colors' white-balanced
/// log2 chromaticity lies within `tolerance` (max norm) of the clip's moves
/// toward neutral at their RMS, `sqrt((r^2 + g^2 + b^2) / 3)`, by its repair
/// blend weight: fully at the clip color, with a smoothstep falloff to the
/// edge. One local color decides all three colors at a site, and red and
/// blue may come down. Neutralizing donors instead was rejected: each color
/// field has its own donors, so colors were neutralized by different
/// amounts and disagreed.
struct Tint {
    gains: [f32; 3],
    /// The clip color's mean-free log2 chromaticity.
    clip: [f32; 3],
    tolerance: f32,
}
impl Tint {
    fn new(clips: [f32; 3], gains: [f32; 3], tolerance: f32) -> Result<Option<Self>> {
        if tolerance <= 0. {
            return Ok(None);
        }
        ensure!(
            gains.iter().all(|g| g.is_finite() && *g > 0.),
            "rhi neutralize needs finite positive white-balance gains"
        );
        Ok(Some(Self {
            gains,
            clip: Self::chroma(std::array::from_fn(|c| clips[c] * gains[c])),
            tolerance,
        }))
    }
    fn chroma(balanced: [f32; 3]) -> [f32; 3] {
        let l = balanced.map(f32::log2);
        let mean = (l[0] + l[1] + l[2]) / 3.;
        l.map(|v| v - mean)
    }
    /// Factor on a sample of `color`, given the aligned colors at it.
    fn factor(&self, rgb: [f32; 3], color: usize) -> f32 {
        let balanced: [f32; 3] = std::array::from_fn(|c| rgb[c] * self.gains[c]);
        if !balanced.iter().all(|v| v.is_finite() && *v > MINIMUM) {
            return 1.;
        }
        let chroma = Self::chroma(balanced);
        let d = (0..3).fold(0f32, |d, c| d.max((chroma[c] - self.clip[c]).abs()));
        if d >= self.tolerance {
            return 1.;
        }
        let t = d / self.tolerance;
        let s = 1. - t * t * (3. - 2. * t);
        let level = (balanced.iter().map(|v| v * v).sum::<f32>() / 3.).sqrt();
        1. + s * (level / balanced[color] - 1.)
    }
}

/// Repair `image` in place. Returns where each colour's blend ends: the
/// references, or on X-Trans the measured saturation plateaus.
fn restore(
    image: &mut CfaImage<Linear>,
    area: image::Rect,
    clipping: [f32; 3],
    gains: [f32; 3],
    solver: &super::Solver<'_>,
    settings: Settings,
) -> Result<[f32; 3]> {
    let tint = Tint::new(clipping, gains, settings.neutralize)?;
    let repair = solve(image, area, clipping, solver, settings, tint.is_some())?;
    settle(image, area, tint.as_ref(), repair.sites())?;
    Ok(repair.levels())
}

/// Move the repaired `sites` toward neutral. Every color is repaired: each
/// site's aligned colors are final.
fn settle(
    image: &mut CfaImage<Linear>,
    area: image::Rect,
    tint: Option<&Tint>,
    sites: &[(usize, f32)],
) -> Result<()> {
    let Some(tint) = tint else {
        return Ok(());
    };
    let view = View::new(image, area);
    let settled: Vec<(usize, f32)> = sites
        .par_iter()
        .map(|&(p, blend)| {
            let (x, y) = view.position(p);
            let factor = tint.factor(view.rgb(x, y), view.color(x, y));
            (p, view.raw[p] * (1. + blend * (factor - 1.)))
        })
        .collect();
    ensure!(
        settled.par_iter().all(|(_, v)| v.is_finite()),
        "nonfinite rhi neutralized sample"
    );
    let raw = image.plane.data_mut();
    for (p, v) in settled {
        raw[p] = v;
    }
    Ok(())
}

/// The solve of [`restore`], in camera space. `record` keeps the repaired
/// sites and their blend weights for [`settle`].
fn solve(
    image: &mut CfaImage<Linear>,
    area: image::Rect,
    clipping: [f32; 3],
    solver: &super::Solver<'_>,
    settings: Settings,
    record: bool,
) -> Result<Repair> {
    settings.validate()?;
    ensure!(
        matches!(image.pattern.kind(), CfaKind::Bayer | CfaKind::XTrans),
        "rhi needs a Bayer or X-Trans sensor"
    );
    ensure!(
        clipping.iter().all(|v| v.is_finite() && *v > 0.),
        "invalid rhi sensor clipping levels"
    );
    area.validate(image.size())?;
    let clips = clipping;
    let view = View::new(image, area);
    let tables = view.xtrans.as_ref().map(xtrans::Tables::new).transpose()?;
    let (clipped, thresholds, highs) = levels(&view, clips, settings.threshold);
    // Cheap no-op: do not allocate guide/maps for ordinary unclipped frames.
    let Some(union) = clipped.iter().filter_map(|c| c.extent).reduce(Rect::union) else {
        return Ok(Repair::new(highs, Vec::new()));
    };
    let (w, h) = (view.w, view.h);
    let windows = clipped.map(|c| c.extent.map(|r| r.grow(REACH, w, h)));
    // Keep the full parallel stencil, but only inside the clipped extent: a
    // rectangle costs no marking, unlike rejected sparse support evaluation.
    // The dome also reads its ring and slope sample, one pixel further out.
    let reach = if settings.dome_peak > 0. {
        DOME_REACH
    } else {
        REACH
    };
    let tiles = Tiles::new(&view, thresholds, union);
    // X-Trans notching filters MIN beyond the tiles' margin: keep it dense.
    let mut minimum = if tables.is_some() {
        Minimum::new(&view, union.grow(reach, w, h))
    } else {
        Minimum::sparse(&view, union.grow(reach, w, h), &tiles)
    };
    if tables.is_some() {
        xtrans::notch(&view, &mut minimum, thresholds);
    }
    // MIN for the prediction only; graph, guide and donors keep plain MIN.
    let predict = dome(&view, &minimum, thresholds, settings, solver)?;
    let budget = settings.budget();
    let field = |view: &View<'_>, color: usize| -> Result<Option<Field>> {
        windows[color].map_or(Ok(None), |window| match &tables {
            Some(t) => assemble::<SLOTS>(
                view,
                &minimum,
                &tiles,
                thresholds,
                color,
                settings,
                EXACT_MAX,
                window,
                Some(t),
            ),
            None => assemble::<4>(
                view, &minimum, &tiles, thresholds, color, settings, EXACT_MAX, window, None,
            ),
        })
    };
    // Color fields are independent: each reads and writes only its own
    // photosites, and MIN is frozen. Overlap one field's solve with the next
    // field's assembly; admission reserves the two largest fields.
    let order = [0, 2, 1];
    // Repaired sites and their blend weights, for neutralizing after the solve.
    let mut blended: Vec<(usize, f32)> = Vec::new();
    let mut pending = field(&view, order[0])?;
    for next in order[1..].iter().copied().map(Some).chain([None]) {
        let view = View::new(image, area);
        let (solved, assembled) = rayon::join(
            || {
                pending
                    .take()
                    .map(|f| match &f.system {
                        Some(system) => solver.solve(system, budget).map(|q| (f, q)),
                        None => Ok((f, Vec::new())),
                    })
                    .transpose()
            },
            || next.map_or(Ok(None), |color| field(&view, color)),
        );
        if let Some((f, ratios)) = solved? {
            let repaired = repair(
                &view,
                &minimum,
                predict.as_deref(),
                &f,
                &ratios,
                thresholds,
                highs,
                settings.prevent_descent,
            )?;
            let raw = image.plane.data_mut();
            for &(p, v, blend) in &repaired {
                raw[p] = v;
                if record {
                    blended.push((p, blend));
                }
            }
        }
        pending = assembled?;
    }
    Ok(Repair::new(highs, blended))
}

/// Per colour of an RGB source: the threshold and where the blend ends, at
/// most [`HEADROOM`] times the measured clip; infinite where unclipped.
fn rgb_levels(clipping: [Option<f32>; 3], threshold: f32) -> ([f32; 3], [f32; 3]) {
    let thresholds = clipping.map(|c| c.map_or(f32::INFINITY, |v| threshold.min(HEADROOM) * v));
    (thresholds, clipping.map(|c| c.unwrap_or(f32::INFINITY)))
}

/// Each colour's samples above its threshold, and their tiles.
fn rgb_clipped(image: &RgbImage<Linear>, area: image::Rect, thresholds: [f32; 3]) -> [Clipped; 3] {
    std::array::from_fn(|c| summarize(&View::rgb_field(image, area, c), thresholds)[c])
}

/// Repair a source stored as RGB in place: the CFA model on the pixel grid
/// ([`View::rgb_field`]), every pixel a site of every colour. `clipping` is
/// each channel's measured clip; a channel without one is not repaired, and
/// neutralizing needs all three (the clip colour). Each sample written is
/// added to `sites`, when given, as `color * pixels + index`.
fn restore_rgb(
    image: &mut RgbImage<Linear>,
    area: image::Rect,
    clipping: [Option<f32>; 3],
    gains: [f32; 3],
    solver: &super::Solver<'_>,
    settings: Settings,
    mut sites: Option<&mut Vec<usize>>,
) -> Result<()> {
    let pixels = image.size().pixels();
    settings.validate()?;
    ensure!(
        clipping.iter().flatten().all(|v| v.is_finite() && *v > 0.),
        "invalid rhi clipping levels"
    );
    area.validate(image.size())?;
    let (thresholds, highs) = rgb_levels(clipping, settings.threshold);
    let clipped = rgb_clipped(image, area, thresholds);
    let Some(union) = clipped.iter().filter_map(|c| c.extent).reduce(Rect::union) else {
        return Ok(());
    };
    let tint = match clipping {
        [Some(r), Some(g), Some(b)] => Tint::new([r, g, b], gains, settings.neutralize)?,
        _ => None,
    };
    let (w, h) = (area.width, area.height);
    let windows = clipped.map(|c| c.extent.map(|r| r.grow(REACH, w, h)));
    let reach = if settings.dome_peak > 0. {
        DOME_REACH
    } else {
        REACH
    };
    // Tiles hot in any colour; each colour's view marks its own.
    let mut tiles = Tiles::new(&View::rgb_field(image, area, 0), thresholds, union);
    for c in 1..3 {
        let more = Tiles::new(&View::rgb_field(image, area, c), thresholds, union);
        for (hot, more) in tiles.hot.iter_mut().zip(more.hot) {
            *hot = std::array::from_fn(|k| hot[k] || more[k]);
        }
    }
    let view = View::rgb_field(image, area, 0);
    let minimum = Minimum::sparse(&view, union.grow(reach, w, h), &tiles);
    let predict = dome(&view, &minimum, thresholds, settings, solver)?;
    let budget = settings.budget();
    let field = |image: &RgbImage<Linear>, color: usize| -> Result<Option<Field>> {
        windows[color].map_or(Ok(None), |window| {
            let view = View::rgb_field(image, area, color);
            assemble::<4>(
                &view, &minimum, &tiles, thresholds, color, settings, EXACT_MAX, window, None,
            )
        })
    };
    // As on a CFA: one colour's solve overlaps the next one's assembly.
    let order = [0, 2, 1];
    let mut blended: Vec<(usize, usize, f32)> = Vec::new();
    let mut pending = field(image, order[0])?;
    for next in order[1..].iter().copied().map(Some).chain([None]) {
        let (solved, assembled) = rayon::join(
            || {
                pending
                    .take()
                    .map(|f| match &f.system {
                        Some(system) => solver.solve(system, budget).map(|q| (f, q)),
                        None => Ok((f, Vec::new())),
                    })
                    .transpose()
            },
            || next.map_or(Ok(None), |color| field(image, color)),
        );
        if let Some((f, ratios)) = solved? {
            let repaired = repair(
                &View::rgb_field(image, area, f.color),
                &minimum,
                predict.as_deref(),
                &f,
                &ratios,
                thresholds,
                highs,
                settings.prevent_descent,
            )?;
            let plane = image.planes[f.color].data_mut();
            if let Some(sites) = sites.as_deref_mut() {
                sites.extend(repaired.iter().map(|&(p, ..)| f.color * pixels + p));
            }
            for &(p, v, blend) in &repaired {
                plane[p] = v;
                if tint.is_some() {
                    blended.push((f.color, p, blend));
                }
            }
        }
        pending = assembled?;
    }
    if let Some(tint) = &tint {
        // Every colour is repaired: each pixel's colours are final.
        let view = View::rgb_field(image, area, 0);
        let settled: Vec<(usize, usize, f32)> = blended
            .par_iter()
            .map(|&(c, p, blend)| {
                let (x, y) = view.position(p);
                let rgb = view.rgb(x, y);
                (c, p, rgb[c] * (1. + blend * (tint.factor(rgb, c) - 1.)))
            })
            .collect();
        ensure!(
            settled.par_iter().all(|(_, _, v)| v.is_finite()),
            "nonfinite rhi neutralized sample"
        );
        // Each settled sample was repaired, so is recorded already.
        for (c, p, v) in settled {
            image.planes[c].data_mut()[p] = v;
        }
    }
    Ok(())
}

/// Each solved photosite's storage index, repaired value and blend weight.
#[allow(clippy::too_many_arguments)]
fn repair(
    view: &View<'_>,
    minimum: &Minimum,
    predict: Option<&[f32]>,
    field: &Field,
    ratios: &[f32],
    thresholds: [f32; 3],
    ceilings: [f32; 3],
    prevent_descent: bool,
) -> Result<Vec<(usize, f32, f32)>> {
    ensure!(
        ratios.len() == field.pixels.len(),
        "invalid rhi solve length"
    );
    let low = thresholds[field.color];
    // Where the blend ends: Bayer, the reference; X-Trans, the measured
    // plateau, kept above the threshold.
    let high = ceilings[field.color].max(low + MIN_BLEND_WIDTH * low);
    let results: Vec<(usize, f32, f32)> = field
        .pixels
        .par_iter()
        .copied()
        .zip(ratios.par_iter().copied())
        .chain(field.exact.par_iter().copied())
        .map(|(p, q)| {
            let measured = view.raw[p];
            let (x, y) = view.position(p);
            let m = predict.map_or_else(|| minimum.at(x, y), |d| d[minimum.index(x, y)]);
            let prediction = q.max(0.) * m;
            let t = ((measured - low) / (high - low)).clamp(0., 1.);
            let blend = t * t * (3. - 2. * t);
            // Prevent descent: raise a sample, never lower it.
            let change = prediction - measured;
            let change = if prevent_descent {
                change.max(0.)
            } else {
                change
            };
            (p, measured + blend * change, blend)
        })
        .collect();
    ensure!(
        results.par_iter().all(|(_, v, _)| v.is_finite()),
        "nonfinite rhi reconstructed sample"
    );
    Ok(results)
}

/// One color field's graph and solve. `N` neighbor slots: 4 for Bayer's
/// structured lattices, [`SLOTS`] for X-Trans (`tables`). Regions of at most
/// `exact_max` unknowns are solved exactly: [`EXACT_MAX`], or 0 in tests
/// that inspect the capped solve's hierarchy.
#[allow(clippy::too_many_arguments)]
fn assemble<const N: usize>(
    v: &View<'_>,
    minimum: &Minimum,
    tiles: &Tiles,
    thresholds: [f32; 3],
    color: usize,
    settings: Settings,
    exact_max: usize,
    window: Rect,
    tables: Option<&xtrans::Tables>,
) -> Result<Option<Field>> {
    ensure!(
        N == if tables.is_some() { SLOTS } else { 4 },
        "rhi field slot count does not match its sensor"
    );
    let lattice = Lattice::new(v, color, window, tables);
    // Fixed donors -2, absent -3; candidates hold their scan-order rank, then
    // their vertex number. Rows classify independently, only in hot tiles: a
    // donor matters only next to a candidate.
    let mut index = vec![-3i32; lattice.pitch * lattice.rows];
    let pitch = lattice.pitch.max(1);
    let found: Vec<Vec<(usize, usize)>> = index
        .par_chunks_mut(pitch)
        .enumerate()
        .map(|(row, slots)| {
            let y = lattice.y(row);
            let mut found = Vec::new();
            let spans = tiles.spans(Some(color), y, window);
            for x in spans
                .into_iter()
                .flat_map(|(lo, hi)| lattice.xs(v, y, lo, hi))
            {
                let s = v.raw(x, y);
                if s < 0. || minimum.at(x, y) <= MINIMUM {
                    continue;
                }
                if s <= thresholds[color] {
                    slots[lattice.column(x, y)] = -2;
                } else {
                    found.push((x, y));
                }
            }
            found
        })
        .collect();
    let mut first = Vec::with_capacity(found.len());
    let mut n = 0usize;
    for row in &found {
        first.push(n);
        n += row.len();
    }
    ensure!(
        i32::try_from(n).is_ok(),
        "rhi field has too many repair candidates"
    );
    index
        .par_chunks_mut(pitch)
        .zip(found.par_iter().zip(&first))
        .for_each(|(slots, (row, &first))| {
            for (k, &(x, y)) in row.iter().enumerate() {
                slots[lattice.column(x, y)] = (first + k) as i32;
            }
        });
    let candidates: Vec<(usize, usize)> = found.into_par_iter().flatten().collect();
    let neighbors = |x: usize, y: usize| {
        lattice.steps::<N>(x, y).map(|d| {
            d.and_then(|(dx, dy)| v.neighbor(x, y, dx, dy))
                .and_then(|(xx, yy)| Some((xx, yy, lattice.slot(xx, yy)?)))
        })
    };
    // Lock-free union-find over ranks. Links always point to a lower rank,
    // so each root is its component's first candidate in scan order.
    let parent: Vec<AtomicU32> = (0..n as u32).into_par_iter().map(AtomicU32::new).collect();
    let find = |mut i: u32| loop {
        let p = parent[i as usize].load(Relaxed);
        if p == i {
            break i;
        }
        // Path halving: a non-root only ever moves to another ancestor.
        let g = parent[p as usize].load(Relaxed);
        if g != p {
            parent[i as usize].store(g, Relaxed);
        }
        i = p;
    };
    let anchored: Vec<AtomicBool> = (0..n)
        .into_par_iter()
        .map(|_| AtomicBool::new(false))
        .collect();
    candidates.par_iter().enumerate().for_each(|(i, &(x, y))| {
        for (_, _, slot) in neighbors(x, y).into_iter().flatten() {
            let j = index[slot];
            if j == -2 {
                anchored[i].store(true, Relaxed);
            } else if j >= 0 {
                let (mut a, mut b) = (find(i as u32), find(j as u32));
                while a != b {
                    let (high, low) = (a.max(b), a.min(b));
                    match parent[high as usize].compare_exchange(high, low, Relaxed, Relaxed) {
                        Ok(_) => break,
                        Err(_) => (a, b) = (find(high), find(low)),
                    }
                }
            }
        }
    });
    let root: Vec<u32> = (0..n as u32).into_par_iter().map(find).collect();
    (0..n).into_par_iter().for_each(|i| {
        if anchored[i].load(Relaxed) {
            anchored[root[i] as usize].store(true, Relaxed);
        }
    });
    // Anchored components occupy contiguous vertex ranges, in order of their
    // first candidate; members keep scan order. Drop components without any
    // measured donor. They are singular Neumann systems and contain no
    // information to restore; leave raw unchanged.
    let mut component = vec![u32::MAX; n];
    let mut sizes: Vec<usize> = Vec::new();
    for i in 0..n {
        let r = root[i] as usize;
        if r == i && anchored[i].load(Relaxed) {
            component[i] = sizes.len() as u32;
            sizes.push(0);
        }
        if let Some(size) = sizes.get_mut(component[r] as usize) {
            *size += 1;
        }
    }
    let mut components: Vec<std::ops::Range<usize>> = Vec::with_capacity(sizes.len());
    let mut next = Vec::with_capacity(sizes.len());
    for size in sizes {
        let start = components.last().map_or(0, |r| r.end);
        next.push(start);
        components.push(start..start + size);
    }
    let mut points = vec![(0, 0); components.last().map_or(0, |r| r.end)];
    for (i, &(x, y)) in candidates.iter().enumerate() {
        let slot = lattice.slot(x, y).unwrap();
        index[slot] = match next.get_mut(component[root[i] as usize] as usize) {
            Some(k) => {
                points[*k] = (x, y);
                *k += 1;
                (*k - 1) as i32
            }
            None => -3,
        };
    }
    drop((candidates, parent, anchored, root, component));
    if points.is_empty() {
        return Ok(None);
    }
    let coords: Vec<[i32; 2]> = points
        .iter()
        .map(|&(x, y)| match lattice.kind {
            Kind::XTrans(_) => xtrans::coordinate(color == 1, x, y),
            Kind::BayerGreen => [(x + y) as i32 / 2, (x as i32 - y as i32 + v.h as i32) / 2],
            Kind::BayerChroma => [(x / 2) as i32, (y / 2) as i32],
            Kind::Rgb => [x as i32, y as i32],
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
    struct Assembled<const N: usize> {
        row: Row<N>,
        rhs: f32,
        ratios: [f32; N],
        contacts: usize,
    }
    let rows: Vec<Assembled<N>> = points
        .par_iter()
        .enumerate()
        .map(|(i, &(x, y))| {
            let mut a = Assembled {
                row: Row::default(),
                rhs: 0.,
                ratios: [0.; N],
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
                let d = (guides[i] - g) / settings.guide_sigma;
                let weight = EDGE_FLOOR + (1. - EDGE_FLOOR) * (-0.5 * d * d).exp();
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
    // The global mean starts regions without contacts; a float32 running sum over
    // millions of contacts would lose low-order bits, so accumulate in f64.
    // Components are contiguous in vertex order, so per-component sums visit
    // contacts in the same order.
    let mut mean = 0f64;
    let mut scale = 0f32;
    let mut contacts = 0usize;
    let mut sums = vec![(0f64, 0usize); components.len()];
    for (c, range) in components.iter().enumerate() {
        for a in &rows[range.clone()] {
            for &ratio in &a.ratios[..a.contacts] {
                mean += f64::from(ratio);
                scale = scale.max(ratio.abs());
                contacts += 1;
                sums[c].0 += f64::from(ratio);
                sums[c].1 += 1;
            }
        }
    }
    let rhs: Vec<f32> = rows.iter().map(|a| a.rhs).collect();
    let rows: Vec<Row<N>> = rows.into_iter().map(|a| a.row).collect();
    let initial = (mean / contacts as f64) as f32;
    let component_start = |c: usize| {
        let (sum, count) = sums[c];
        if count > 0 {
            (sum / count as f64) as f32
        } else {
            initial
        }
    };
    // Small regions: exact, independent dense solves.
    let small = |r: &std::ops::Range<usize>| r.len() <= exact_max;
    let exact: Vec<(usize, f32)> = components
        .par_iter()
        .filter(|r| small(r))
        .map(|r| {
            let q = solve_dense(&rows, &rhs, r.clone())?;
            Ok(r.clone()
                .zip(q)
                .map(|(i, q)| (v.pixel(points[i].0, points[i].1), q))
                .collect::<Vec<_>>())
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    // The other regions share one capped multigrid solve. Without small
    // regions this is exactly the original system, in the original order.
    let kept: Vec<usize> = if exact.is_empty() {
        (0..points.len()).collect()
    } else {
        components
            .iter()
            .filter(|r| !small(r))
            .flat_map(|r| r.clone())
            .collect()
    };
    let system = if kept.is_empty() {
        None
    } else {
        let (rows, coords, rhs) = if kept.len() == points.len() {
            (rows, coords, rhs)
        } else {
            let mut map = vec![-1i32; points.len()];
            for (k, &i) in kept.iter().enumerate() {
                map[i] = i32::try_from(k)?;
            }
            let rows = kept
                .iter()
                .map(|&i| {
                    let mut row = rows[i].clone();
                    for c in &mut row.column {
                        if *c >= 0 {
                            *c = map[*c as usize];
                        }
                    }
                    row
                })
                .collect();
            (
                rows,
                kept.iter().map(|&i| coords[i]).collect(),
                kept.iter().map(|&i| rhs[i]).collect(),
            )
        };
        let mut start = Vec::with_capacity(kept.len());
        for (c, range) in components.iter().enumerate() {
            if !small(range) {
                start.extend(std::iter::repeat_n(component_start(c), range.len()));
            }
        }
        Some(Hierarchy::from_rows(rows, coords, rhs, initial, scale)?.with_start(start)?)
    };
    let pixels = kept
        .iter()
        .map(|&i| v.pixel(points[i].0, points[i].1))
        .collect();
    Ok(Some(Field {
        color,
        pixels,
        system,
        exact,
    }))
}

/// Exact solve of one small component: rows `range` of the field, whose
/// columns all lie inside it. Double-precision Cholesky of its SPD matrix.
fn solve_dense<const N: usize>(
    rows: &[Row<N>],
    rhs: &[f32],
    range: std::ops::Range<usize>,
) -> Result<Vec<f32>> {
    let n = range.len();
    let base = range.start;
    let mut a = vec![0f64; n * n];
    let mut b: Vec<f64> = rhs[range.clone()].iter().map(|&v| f64::from(v)).collect();
    for (i, row) in rows[range].iter().enumerate() {
        a[i * n + i] = f64::from(row.diagonal);
        for k in 0..N {
            let c = row.column[k];
            if c >= 0 {
                let j = c as usize - base;
                ensure!(j < n, "rhi component row leaves its component");
                a[i * n + j] -= f64::from(row.weight[k]);
            }
        }
    }
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                ensure!(
                    s > 0. && s.is_finite(),
                    "rhi small component is not positive definite"
                );
                a[i * n + i] = s.sqrt();
            } else {
                a[i * n + j] = s / a[j * n + j];
            }
        }
    }
    for i in 0..n {
        for k in 0..i {
            b[i] -= a[i * n + k] * b[k];
        }
        b[i] /= a[i * n + i];
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            b[i] -= a[k * n + i] * b[k];
        }
        b[i] /= a[i * n + i];
    }
    Ok(b.into_iter().map(|v| v as f32).collect())
}

/// Tone dome. In cores where every channel clipped, MIN is flat at the clip
/// level and so is the prediction. Continue log2 MIN's outward slope inward:
/// `u = H[u_ring] + H[s / tau] * tau`, where `tau` solves `-Laplacian(tau) = 1`
/// in the core (0 on its one-pixel ring), `H[.]` is harmonic interpolation from
/// the ring, and `s` is the inward slope of log2 MIN over the two pixels
/// outside the ring. On a disc this is the biharmonic solution `a + b r^2`.
/// The rise above the plateau, scaled by the strength and capped, multiplies
/// MIN for the prediction only. Returns that MIN over the window, or None.
fn dome(
    v: &View<'_>,
    minimum: &Minimum,
    thresholds: [f32; 3],
    settings: Settings,
    solver: &super::Solver<'_>,
) -> Result<Option<Vec<f32>>> {
    if settings.dome_peak <= 0. {
        return Ok(None);
    }
    let window = minimum.window;
    let level = thresholds.into_iter().fold(f32::INFINITY, f32::min);
    // A core photosite has MIN at the lowest clip threshold and is itself
    // clipped, so every core lies inside the clipped extent, at least
    // DOME_REACH inside the window (or at the sensor border).
    let is_core = |x: usize, y: usize| minimum.at(x, y) >= level && v.clipped(x, y, thresholds);
    let steps: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    // -1: not core; -2: core, unvisited; >= 0: row of a kept core.
    let mut index = vec![-1i32; minimum.data.len()];
    index
        .par_chunks_mut(window.width())
        .enumerate()
        .for_each(|(i, row)| {
            let y = window.y[0] + i;
            for (j, slot) in row.iter_mut().enumerate() {
                if is_core(window.x[0] + j, y) {
                    *slot = -2;
                }
            }
        });
    let mut points: Vec<(usize, usize)> = Vec::new();
    // Each kept core occupies a contiguous range of points.
    let mut cores: Vec<std::ops::Range<usize>> = Vec::new();
    let mut queue = Vec::new();
    for y in window.y[0]..=window.y[1] {
        for x in window.x[0]..=window.x[1] {
            if index[minimum.index(x, y)] != -2 {
                continue;
            }
            queue.clear();
            queue.push((x, y));
            index[minimum.index(x, y)] = -3;
            let mut ring = false;
            let mut i = 0;
            while i < queue.len() {
                let (x, y) = queue[i];
                i += 1;
                for &(dx, dy) in &steps {
                    let Some((xx, yy)) = v.neighbor(x, y, dx, dy) else {
                        continue;
                    };
                    let j = minimum.index(xx, yy);
                    match index[j] {
                        -1 => ring = true,
                        -2 => {
                            index[j] = -3;
                            queue.push((xx, yy));
                        }
                        _ => {}
                    }
                }
            }
            // A core without a ring (the whole frame clipped) has no slope.
            let first = points.len();
            for &(x, y) in &queue {
                index[minimum.index(x, y)] = if ring {
                    points.push((x, y));
                    i32::try_from(points.len() - 1)?
                } else {
                    -4
                };
            }
            if ring {
                cores.push(first..points.len());
            }
        }
    }
    if points.is_empty() {
        return Ok(None);
    }
    let u = |x: usize, y: usize| minimum.at(x, y).max(MINIMUM).log2();
    struct Contact {
        row: usize,
        ring: (usize, usize),
        outer: Option<(usize, usize)>,
    }
    let mut rows = Vec::with_capacity(points.len());
    let mut ring_rhs = vec![0f32; points.len()];
    let mut contacts = Vec::new();
    for (i, &(x, y)) in points.iter().enumerate() {
        let mut row: Row = Row::default();
        for (k, &(dx, dy)) in steps.iter().enumerate() {
            // Neumann at the sensor border: no neighbor, no conductance.
            let Some((xx, yy)) = v.neighbor(x, y, dx, dy) else {
                continue;
            };
            row.diagonal += 1.;
            let j = index[minimum.index(xx, yy)];
            if j >= 0 {
                row.column[k] = j;
                row.weight[k] = 1.;
                continue;
            }
            ring_rhs[i] += u(xx, yy);
            let outer = v
                .neighbor(xx, yy, 2 * dx, 2 * dy)
                .filter(|&(ox, oy)| window.contains(ox, oy) && index[minimum.index(ox, oy)] < 0);
            contacts.push(Contact {
                row: i,
                ring: (xx, yy),
                outer,
            });
        }
        rows.push(row);
    }
    let coords = points
        .iter()
        .map(|&(x, y)| [(x - window.x[0]) as i32, (y - window.y[0]) as i32])
        .collect();
    let ring_mean = contacts
        .iter()
        .map(|c| f64::from(u(c.ring.0, c.ring.1)))
        .sum::<f64>()
        / contacts.len().max(1) as f64;
    let mut system = Hierarchy::from_rows(rows, coords, vec![1.; points.len()], 0., 1.)?;
    let tau = solver.solve(&system, DOME_BUDGET)?;
    system.rhs = ring_rhs;
    system.initial = ring_mean as f32;
    let hu = solver.solve(&system, DOME_BUDGET)?;
    let mut slope_rhs = vec![0f32; points.len()];
    for c in &contacts {
        if let Some((ox, oy)) = c.outer {
            let slope = ((u(c.ring.0, c.ring.1) - u(ox, oy)) / 2.).max(0.);
            slope_rhs[c.row] += slope / tau[c.row].max(MIN_EXIT_TIME);
        }
    }
    system.rhs = slope_rhs;
    system.initial = 0.;
    let hk = solver.solve(&system, DOME_BUDGET)?;
    // Natural dome per core, scaled as a whole so its peak is at most
    // `dome_peak`: smooth everywhere, no flat top.
    let natural: Vec<f32> = points
        .iter()
        .enumerate()
        .map(|(i, &(x, y))| (hu[i] + hk[i] * tau[i] - u(x, y)).max(0.))
        .collect();
    let mut predict = minimum.data.clone();
    for core in &cores {
        let top = natural[core.clone()].iter().copied().fold(0f32, f32::max);
        let scale = if top > settings.dome_peak {
            settings.dome_peak / top
        } else {
            1.
        };
        for i in core.clone() {
            let (x, y) = points[i];
            let j = minimum.index(x, y);
            predict[j] = minimum.data[j] * (natural[i] * scale).exp2();
        }
    }
    ensure!(
        predict.par_iter().all(|v| v.is_finite()),
        "nonfinite rhi tone dome"
    );
    Ok(Some(predict))
}

/// Admission bound for the decoded CFA, before allocating MIN or any graph.
/// Only samples above the threshold can become unknowns. Missing MIN or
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
///
/// Also: a per-row start (4 bytes per unknown); concurrent dense exact
/// solves (one [`EXACT_MAX`]^2 f64 matrix per worker); and, when enabled, the
/// dome, which runs before the fields and keeps a second windowed MIN for the
/// prediction. Its core photosites are all clipped, so their count is bounded by the
/// clipped samples, and its hierarchy by the same per-level rule on the
/// full-resolution window.
pub(crate) fn scratch_bytes(
    image: &CfaImage<Linear>,
    area: image::Rect,
    clipping: [f32; 3],
    settings: Settings,
) -> Result<usize> {
    ensure!(
        matches!(image.pattern.kind(), CfaKind::Bayer | CfaKind::XTrans),
        "rhi needs a Bayer or X-Trans sensor"
    );
    ensure!(
        clipping.iter().all(|v| v.is_finite() && *v > 0.),
        "invalid rhi sensor clipping levels"
    );
    area.validate(image.size())?;
    let view = View::new(image, area);
    let tables = view.xtrans.as_ref().map(xtrans::Tables::new).transpose()?;
    let (clipped, _, _) = levels(&view, clipping, settings.threshold);
    graph_scratch(&view, tables.as_ref(), &clipped, settings)
}

/// [`scratch_bytes`] for a source stored as RGB: each colour's graph is the
/// pixel grid of its window.
pub(crate) fn scratch_bytes_rgb(
    image: &RgbImage<Linear>,
    area: image::Rect,
    clipping: [Option<f32>; 3],
    settings: Settings,
) -> Result<usize> {
    area.validate(image.size())?;
    let (thresholds, _) = rgb_levels(clipping, settings.threshold);
    let clipped = rgb_clipped(image, area, thresholds);
    graph_scratch(&View::rgb_field(image, area, 0), None, &clipped, settings)
}

/// The bound of [`scratch_bytes`] from each colour's samples above its
/// threshold.
fn graph_scratch(
    view: &View<'_>,
    tables: Option<&xtrans::Tables>,
    clipped: &[Clipped; 3],
    settings: Settings,
) -> Result<usize> {
    let (w, h) = (view.w, view.h);
    let Some(union) = clipped.iter().filter_map(|c| c.extent).reduce(Rect::union) else {
        return Ok(0);
    };
    // The per-row start.
    let start = 4;
    let mut fields = [0usize; 3];
    for (c, clipped) in clipped.iter().enumerate() {
        let Some(extent) = clipped.extent else {
            continue;
        };
        let u = clipped.count;
        let window = extent.grow(REACH, w, h);
        // Lattice bounding box: red/blue halve both axes; green's rotated
        // coordinates span half the window's width plus height on each axis.
        // X-Trans: red/blue (x/2, y/2), green (x, y). RGB: the window.
        let (mut lw, mut lh) = if view.planes.is_some() {
            (window.width(), window.height())
        } else if tables.is_some() {
            if c == 1 {
                (window.width(), window.height())
            } else {
                (window.width() / 2 + 2, window.height() / 2 + 2)
            }
        } else if c == 1 {
            let span = (window.width() + window.height()).div_ceil(2) + 1;
            (span, span)
        } else {
            (window.width().div_ceil(2), window.height().div_ceil(2))
        };
        let grid = Hierarchy::grid_cells(lw, lh)
            .checked_mul(4)
            .context("rhi hierarchy bound overflow")?;
        let mut n = u;
        let mut levels = n;
        while n > laplacian::TERMINAL_ROWS {
            lw = lw.div_ceil(2);
            lh = lh.div_ceil(2);
            n = u.min(lw.checked_mul(lh).context("rhi hierarchy bound overflow")?);
            levels = levels
                .checked_add(n)
                .context("rhi hierarchy bound overflow")?;
        }
        // The phase index covers this field's lattice at four bytes per site.
        let rows = if c == 1 || view.planes.is_some() {
            window.height()
        } else {
            window.height().div_ceil(2)
        };
        // X-Trans: window rows of `per_row` slots per tile. Its rows carry 8
        // slots: hierarchy rows store 32 more bytes, and assembly's rows,
        // contact ratios and their copies 80 more per unknown.
        let (index, per_level, per_unknown) = match tables {
            _ if view.planes.is_some() => (window.width() * rows * 4, 80, 192),
            Some(t) => {
                let base = window.x[0] - window.x[0] % 6;
                let pitch = ((window.x[1] - base) / 6 + 1) * t.per_row[c];
                (window.height() * pitch * 4, 112, 272)
            }
            None => (window.width().div_ceil(2) * rows * 4, 80, 192),
        };
        fields[c] = levels
            .checked_mul(per_level)
            .and_then(|v| v.checked_add(u.checked_mul(per_unknown + start)?))
            .and_then(|v| v.checked_add(grid))
            .and_then(|v| v.checked_add(index))
            .context("rhi scratch overflow")?;
    }
    fields.sort_unstable();
    let dome = settings.dome_peak > 0.;
    let window = union.grow(if dome { DOME_REACH } else { REACH }, w, h);
    let area = window.width() * window.height();
    let mut solve = fields[1]
        .checked_add(fields[2])
        .context("rhi scratch overflow")?;
    if dome {
        // Index map over the window, plus per core photosite: point, guide
        // contacts, three solutions and rows, as for a field's unknowns.
        let core: usize = clipped.iter().map(|c| c.count).sum();
        let (mut lw, mut lh) = (window.width(), window.height());
        let mut n = core;
        let mut levels = n;
        while n > laplacian::TERMINAL_ROWS {
            lw = lw.div_ceil(2);
            lh = lh.div_ceil(2);
            n = core.min(lw.checked_mul(lh).context("rhi dome bound overflow")?);
            levels = levels.checked_add(n).context("rhi dome bound overflow")?;
        }
        let dome = levels
            .checked_mul(80)
            .and_then(|v| v.checked_add(core.checked_mul(192)?))
            .and_then(|v| v.checked_add(area.checked_mul(4)?))
            .and_then(|v| {
                v.checked_add(
                    Hierarchy::grid_cells(window.width(), window.height()).checked_mul(4)?,
                )
            })
            .context("rhi dome bound overflow")?;
        // The dome finishes before the fields start; its predicted MIN stays.
        solve = solve
            .max(dome)
            .checked_add(area * 4)
            .context("rhi scratch overflow")?;
    }
    if tables.is_some() {
        // The notch runs before the dome and fields: five f32 buffers over
        // its context, the window grown by the notch's reach.
        let context = window.grow(xtrans::NOTCH_REACH, w, h);
        let notch = (context.width() * context.height())
            .checked_mul(20)
            .context("rhi scratch overflow")?;
        solve = solve.max(notch);
    }
    let exact = rayon::current_num_threads()
        .checked_mul(EXACT_MAX * EXACT_MAX * 8)
        .context("rhi scratch overflow")?;
    // MIN is 4 bytes per windowed pixel. Small terminal matrices fit in 1 MiB.
    area.checked_mul(4)
        .and_then(|v| v.checked_add(solve))
        .and_then(|v| v.checked_add(exact))
        .and_then(|v| v.checked_add(1024 * 1024))
        .context("rhi scratch overflow")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::CpuBackend;
    use crate::image::{BayerPattern, CfaPattern, Plane, Size, XTransPattern};

    /// A smooth blue bump under green at 1.5x and red at 1.1x, green
    /// recorded clipped at 1 where it would exceed it (a disc of `radius`).
    fn rgb_bump(size: Size, radius: f32) -> (RgbImage<Linear>, Vec<f32>) {
        let (cx, cy) = (size.width as f32 / 2., size.height as f32 / 2.);
        // Green reaches exactly 1 at `radius`.
        let blue = |x: usize, y: usize| {
            let d2 = (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2);
            0.8 * (-(d2 - radius * radius) / (8. * radius * radius)).exp() / 1.2
        };
        let truth: Vec<f32> = (0..size.pixels())
            .map(|i| 1.5 * blue(i % size.width, i / size.width))
            .collect();
        let planes = [1.1, 1.5, 1.].map(|k| Plane::from_fn(size, |x, y| (k * blue(x, y)).min(1.)));
        (RgbImage::from_planes(planes).unwrap(), truth)
    }

    #[test]
    fn rgb_clipped_channel_is_rebuilt_from_neighbouring_ratios() {
        let size = Size::new(48, 40).unwrap();
        let (mut image, truth) = rgb_bump(size, 5.);
        let before = image.planes().clone();
        let clipped = before[1].data().iter().filter(|&&v| v >= 1.).count();
        assert!((20..=EXACT_MAX).contains(&clipped), "{clipped}");
        let area = image::Rect::full(size);
        RHI.apply_rgb(
            &mut image,
            area,
            [Some(1.); 3],
            [1.; 3],
            &crate::highlight::Solver::new(&CpuBackend),
        )
        .unwrap();
        let after = image.planes();
        // Red and blue stay below their thresholds: untouched.
        assert_eq!(after[0].data(), before[0].data());
        assert_eq!(after[2].data(), before[2].data());
        // Green's ratio to MIN (blue) is 1.5 at every donor: the clipped disc
        // is rebuilt to the unclipped bump.
        for (i, (&g, &t)) in after[1].data().iter().zip(&truth).enumerate() {
            assert!(g.is_finite());
            assert!((g - t).abs() <= 1e-4 * t, "{i}: {g} vs {t}");
        }
        assert!(after[1].data().iter().any(|&g| g > 1.05));
    }

    /// Clipped blobs of different sizes and colours over a textured ground,
    /// clipped at 1 in every channel.
    fn rgb_blobs(size: Size) -> RgbImage<Linear> {
        let blobs = [
            (40., 30., 6., [1.4, 1.2, 0.9]),
            (150., 60., 11., [1.1, 1.6, 1.3]),
            (230., 170., 4., [2., 1.5, 1.2]),
            (95., 150., 16., [1.3, 1.3, 1.3]),
            (286., 20., 5., [0.9, 1.4, 1.1]),
        ];
        let planes = [0, 1, 2].map(|c| {
            Plane::from_fn(size, |x, y| {
                let (fx, fy) = (x as f32, y as f32);
                let ground = 0.2
                    + 0.1 * (fx * 0.21 + c as f32).sin() * (fy * 0.17).cos()
                    + ((x * 7919 + y * 104_729 + c * 31) % 89) as f32 * 2e-4;
                let lift: f32 = blobs
                    .iter()
                    .map(|&(bx, by, r, peak)| {
                        let d2 = (fx - bx).powi(2) + (fy - by).powi(2);
                        peak[c] * (-d2 / (2. * r * r)).exp()
                    })
                    .sum();
                (ground + lift).min(1.)
            })
        });
        RgbImage::from_planes(planes).unwrap()
    }

    /// RGB RHI reads only the 32-pixel tiles holding samples above its
    /// thresholds, grown by two: on a frame holding only those tiles
    /// (zeros elsewhere), as a parked frame's gather brings back, it writes
    /// what it writes on the whole frame, and records every sample it
    /// writes. By default, neutralizing with descent prevented, and with the
    /// dome extrapolation (the widest reach); the active area at the origin
    /// or inset off the tile grid.
    #[test]
    fn rgb_repair_of_the_gathered_tiles_equals_the_whole_frame_repair() {
        let size = Size::new(301, 223).unwrap();
        let image = rgb_blobs(size);
        let inset = image::Rect {
            x: 13,
            y: 9,
            width: 280,
            height: 205,
        };
        let neutral = Rhi {
            settings: Settings {
                neutralize: 0.6,
                prevent_descent: true,
                ..Settings::DEFAULT
            },
        };
        let dome = Rhi {
            settings: Settings {
                dome_peak: 1.,
                ..Settings::DEFAULT
            },
        };
        for (method, area) in [
            (&RHI, image::Rect::full(size)),
            (&RHI, inset),
            (&neutral, image::Rect::full(size)),
            (&dome, inset),
        ] {
            let clipping = [Some(1.); 3];
            let gains = [1.9, 1., 1.4];
            let solver = crate::highlight::Solver::new(&CpuBackend);
            let fraction = method.sparse_rgb_fraction().unwrap();
            let tiles = crate::backend::RgbHotTiles {
                size,
                tile: 32,
                thresholds: [fraction * 0.999; 3],
                grow: 2,
            };
            let mut whole = image.clone();
            method
                .apply_rgb(&mut whole, area, clipping, gains, &solver)
                .unwrap();
            let mut sparse = tiles.gather(&image).unwrap();
            let gathered = sparse.clone();
            let mut sites = Vec::new();
            method
                .apply_rgb_recorded(&mut sparse, area, clipping, gains, &solver, &mut sites)
                .unwrap();
            let pixels = size.pixels();
            let value = |image: &RgbImage<Linear>, site: usize| {
                image.planes()[site / pixels].data()[site % pixels]
            };
            let mut changed = 0;
            for site in 0..3 * pixels {
                let (before, after) = (value(&image, site), value(&whole, site));
                if before.to_bits() != after.to_bits() {
                    changed += 1;
                    // Inside the gathered tiles, so the sparse frame had it.
                    assert_eq!(value(&gathered, site).to_bits(), before.to_bits());
                }
            }
            assert!(changed > 100, "{changed} samples repaired");
            let recorded: std::collections::BTreeSet<usize> = sites.iter().copied().collect();
            for site in 0..3 * pixels {
                let (whole, sparse) = (value(&whole, site), value(&sparse, site));
                if recorded.contains(&site) {
                    assert_eq!(sparse.to_bits(), whole.to_bits(), "site {site}");
                } else {
                    // Unwritten: the whole frame's sample is the original.
                    assert_eq!(
                        whole.to_bits(),
                        value(&image, site).to_bits(),
                        "site {site}"
                    );
                    assert_eq!(sparse.to_bits(), value(&gathered, site).to_bits());
                }
            }
        }
    }

    #[test]
    fn rgb_channels_without_a_clip_are_not_repaired() {
        let size = Size::new(48, 40).unwrap();
        let (mut image, _) = rgb_bump(size, 5.);
        let before = image.planes().clone();
        let area = image::Rect::full(size);
        RHI.apply_rgb(
            &mut image,
            area,
            [Some(1.), None, Some(1.)],
            [1.; 3],
            &crate::highlight::Solver::new(&CpuBackend),
        )
        .unwrap();
        for (after, before) in image.planes().iter().zip(&before) {
            assert_eq!(after.data(), before.data());
        }
        // Nothing clipped: no scratch.
        let none = scratch_bytes_rgb(&image, area, [None; 3], Settings::DEFAULT).unwrap();
        assert_eq!(none, 0);
        assert!(scratch_bytes_rgb(&image, area, [Some(1.); 3], Settings::DEFAULT).unwrap() > 0);
    }
    const FUJI: &str = "GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG";
    /// The Fujifilm layout seen from each of its 36 tile phases.
    /// Tiles that visit the whole frame, as before tiling.
    fn every_tile(view: &View<'_>) -> Tiles {
        let columns = view.w.div_ceil(TILE);
        Tiles {
            columns,
            hot: vec![[true; 3]; columns * view.h.div_ceil(TILE)],
        }
    }
    fn xtrans_layouts() -> Vec<XTransPattern> {
        let fuji = XTransPattern::from_name(FUJI).unwrap();
        (0..36).map(|p| fuji.shifted(p % 6, p / 6)).collect()
    }
    fn sparse(size: Size, pattern: impl Into<CfaPattern>) -> CfaImage<Linear> {
        CfaImage::<Linear>::new(
            Plane::from_fn(size, |x, y| if x % 31 < 5 && y % 29 < 5 { 1. } else { 0.5 }),
            pattern,
        )
        .unwrap()
    }
    #[test]
    fn sparse_disconnected_highlights_have_a_bounded_hierarchy_and_no_clip_is_free() {
        let size = Size::new(513, 389).unwrap();
        for pattern in BayerPattern::ALL {
            let clean = CfaImage::<Linear>::new(
                Plane::new(size, vec![0.5; size.pixels()]).unwrap(),
                pattern,
            )
            .unwrap();
            assert_eq!(
                scratch_bytes(&clean, image::Rect::full(size), [1.; 3], NO_DOME).unwrap(),
                0
            );
            let sparse = sparse(size, pattern);
            let bound = scratch_bytes(&sparse, image::Rect::full(size), [1.; 3], NO_DOME).unwrap();
            assert!(bound < size.pixels() * 192);
            // Both resident hierarchies and MIN must fit the admission bound
            // even when sparse levels shrink slowly.
            assert!(resident(&sparse) < bound);
            // A dense clipped block: vertices, not windows, dominate.
            let block = CfaImage::<Linear>::new(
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
            let bound = scratch_bytes(&block, image::Rect::full(size), [1.; 3], NO_DOME).unwrap();
            let resident = resident(&block);
            assert!(
                resident < bound && bound < 3 * resident,
                "{resident} {bound}"
            );
        }
    }
    /// MIN, each field's phase index and its hierarchy at the documented
    /// per-row costs, for the two largest fields (X-Trans: or the notch).
    fn resident(image: &CfaImage<Linear>) -> usize {
        let view = View::new(image, image::Rect::full(image.size()));
        let tables = view
            .xtrans
            .as_ref()
            .map(|c| xtrans::Tables::new(c).unwrap());
        let full = Rect {
            x: [0, view.w - 1],
            y: [0, view.h - 1],
        };
        let minimum = Minimum::new(&view, full);
        let (per_level, per_unknown) = if tables.is_some() {
            (112, 272)
        } else {
            (80, 192)
        };
        let mut fields: Vec<usize> = (0..3)
            .map(|color| {
                let settings = NO_DOME;
                let field = match &tables {
                    Some(t) => assemble::<SLOTS>(
                        &view,
                        &minimum,
                        &every_tile(&view),
                        [0.96; 3],
                        color,
                        settings,
                        0,
                        full,
                        Some(t),
                    ),
                    None => assemble::<4>(
                        &view,
                        &minimum,
                        &every_tile(&view),
                        [0.96; 3],
                        color,
                        settings,
                        0,
                        full,
                        None,
                    ),
                };
                let Some(field) = field.unwrap() else {
                    return 0;
                };
                let lattice = Lattice::new(&view, color, full, tables.as_ref());
                let h = field.system.as_ref().unwrap();
                per_level * h.rows() + per_unknown * h.rhs.len() + 4 * lattice.pitch * lattice.rows
            })
            .collect();
        fields.sort_unstable();
        let notch = if tables.is_some() {
            20 * view.w * view.h
        } else {
            0
        };
        4 * view.w * view.h + (fields[1] + fields[2]).max(notch)
    }
    #[test]
    fn xtrans_admission_bounds_resident_storage() {
        let size = Size::new(513, 389).unwrap();
        for layout in xtrans_layouts().into_iter().step_by(7) {
            let sparse = sparse(size, layout);
            let bound = scratch_bytes(&sparse, image::Rect::full(size), [1.; 3], NO_DOME).unwrap();
            assert!(resident(&sparse) < bound);
            let block = CfaImage::<Linear>::new(
                Plane::from_fn(size, |x, y| {
                    if (100..400).contains(&x) && (80..300).contains(&y) {
                        1.
                    } else {
                        0.5
                    }
                }),
                layout,
            )
            .unwrap();
            let bound = scratch_bytes(&block, image::Rect::full(size), [1.; 3], NO_DOME).unwrap();
            let resident = resident(&block);
            assert!(
                resident < bound && bound < 3 * resident,
                "{resident} {bound}"
            );
        }
    }
    /// Colored, varying background; many small clipped lights of different
    /// colors and one large one.
    fn lights(size: Size, pattern: impl Into<CfaPattern>) -> CfaImage<Linear> {
        let pattern = pattern.into();
        CfaImage::<Linear>::new(
            Plane::from_fn(size, |x, y| {
                let c = pattern.channel(x, y);
                let (fx, fy) = (x as f32, y as f32);
                let base = 0.25 + 0.12 * (0.07 * fx + c as f32).sin() * (0.05 * fy).cos();
                let tint = [1., 0.8, 0.6][c] + 0.3 * ((fx / 37.).floor() + c as f32).sin().abs();
                let small = x % 37 < 7 && y % 31 < 6;
                let large = (60..130).contains(&x) && (50..95).contains(&y);
                let gain = if small || large { 6. } else { 1. };
                (base * tint * gain).min(1.)
            }),
            pattern,
        )
        .unwrap()
    }
    fn develop(image: &CfaImage<Linear>, settings: Settings) -> Vec<f32> {
        let mut out = CfaImage::<Linear>::new(
            Plane::new(image.size(), image.samples().to_vec()).unwrap(),
            image.pattern,
        )
        .unwrap();
        let area = image::Rect::full(out.size());
        restore(
            &mut out,
            area,
            [1.; 3],
            [1.; 3],
            &crate::highlight::Solver::new(&crate::backend::CpuBackend),
            settings,
        )
        .unwrap();
        out.samples().to_vec()
    }
    fn relative(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs() / b.abs().max(1e-3))
            .fold(0f32, f32::max)
    }
    const NO_DOME: Settings = Settings {
        dome_peak: 0.,
        ..Settings::DEFAULT
    };
    #[test]
    fn dense_solves_match_a_converged_iterative_solve() {
        // A guided chain with donors at both ends and one edge at the floor.
        let n = 40;
        let weight = |i: usize| if i == 20 { EDGE_FLOOR } else { 1. };
        let mut rhs = vec![0f32; n];
        let rows: Vec<Row<4>> = (0..n)
            .map(|i| {
                let mut row = Row::<4>::default();
                if i > 0 {
                    row.column[0] = i as i32 - 1;
                    row.weight[0] = weight(i);
                    row.diagonal += weight(i);
                }
                if i + 1 < n {
                    row.column[1] = i as i32 + 1;
                    row.weight[1] = weight(i + 1);
                    row.diagonal += weight(i + 1);
                }
                if i == 0 || i + 1 == n {
                    row.diagonal += 1.;
                    rhs[i] = if i == 0 { 2. } else { 0.5 };
                }
                row
            })
            .collect();
        let dense = solve_dense(&rows, &rhs, 0..n).unwrap();
        let xy = (0..n as i32).map(|i| [i, 0]).collect();
        let iterative = Hierarchy::from_rows(rows, xy, rhs, 1., 2.)
            .unwrap()
            .solve_cpu(laplacian::Budget {
                max_iterations: 500,
                tolerance: 1e-7,
                guard: false,
            })
            .unwrap();
        assert!(
            relative(&dense, &iterative) < 1e-4,
            "{dense:?} {iterative:?}"
        );
    }
    #[test]
    fn capped_solves_approach_the_converged_answer() {
        let size = Size::new(211, 157).unwrap();
        for pattern in BayerPattern::ALL {
            let image = lights(size, pattern);
            let converged = develop(
                &image,
                Settings {
                    max_iterations: 500,
                    tolerance: 1e-7,
                    ..NO_DOME
                },
            );
            let error = |max_iterations: usize| {
                let out = develop(
                    &image,
                    Settings {
                        max_iterations,
                        ..NO_DOME
                    },
                );
                out.iter()
                    .zip(&converged)
                    .map(|(a, b)| f64::from((a - b).abs()))
                    .sum::<f64>()
            };
            let (one, default) = (error(1), error(Settings::DEFAULT.max_iterations));
            assert!(default < one, "{pattern:?}: {default} >= {one}");
            // Measured samples below the threshold are never touched.
            for (a, b) in image
                .samples()
                .iter()
                .zip(develop(&image, Settings::DEFAULT))
            {
                if *a <= Settings::DEFAULT.threshold {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }
    }
    #[test]
    fn neutralize_moves_clip_colored_samples_to_neutral_and_leaves_others() {
        let gains = [2., 1., 1.6];
        assert!(Tint::new([1.; 3], gains, 0.).unwrap().is_none());
        assert!(Tint::new([1.; 3], [2., 0., 1.6], 0.5).is_err());
        let tint = Tint::new([1.; 3], gains, 0.5).unwrap().unwrap();
        let balanced = |rgb: [f32; 3]| -> [f32; 3] {
            std::array::from_fn(|c| rgb[c] * tint.factor(rgb, c) * gains[c])
        };
        // Raw white at any level, the clip color itself, becomes neutral at
        // its balanced RMS: red and blue come down, green rises.
        let rms = ((4. + 1. + 1.6f32 * 1.6) / 3.).sqrt();
        for level in [0.2, 0.9] {
            let out = balanced([level; 3]);
            for v in out {
                assert!((v - rms * level).abs() < 1e-5 * level, "{out:?}");
            }
        }
        // Neutral and saturated green samples are far from the clip color.
        for rgb in [[0.5, 1., 0.625], [0.1, 1., 0.1]] {
            for c in 0..3 {
                assert_eq!(tint.factor(rgb, c), 1.);
            }
        }
        // Partway: green rises, but stays short of neutral.
        let near = [1., 1.1, 1.];
        let g = near[1] * tint.factor(near, 1);
        assert!(g > near[1] && g < rms, "{g}");
        // Missing X-Trans colors or zero samples are left alone.
        assert_eq!(tint.factor([f32::INFINITY, 1., 1.], 1), 1.);
        assert_eq!(tint.factor([0., 1., 1.], 1), 1.);
    }
    #[test]
    fn the_threshold_stays_below_each_colours_saturation() {
        let full = Settings {
            threshold: 1.,
            ..NO_DOME
        };
        let image = |size: Size, pattern: CfaPattern, inside: [f32; 3]| {
            let (cx, cy) = (size.width / 2, size.height / 2);
            CfaImage::<Linear>::new(
                Plane::from_fn(size, |x, y| {
                    let c = pattern.channel(x, y);
                    if x.abs_diff(cx) < 20 && y.abs_diff(cy) < 20 {
                        inside[c]
                    } else {
                        [0.3, 0.4, 0.6][c]
                    }
                }),
                pattern,
            )
            .unwrap()
        };
        // Bayer: samples exactly at the clip are repaired at threshold 1.
        let bayer = image(
            Size::new(64, 64).unwrap(),
            BayerPattern::Rggb.into(),
            [1.; 3],
        );
        assert!(develop(&bayer, full).iter().any(|&v| v > 1.5));
        // X-Trans: blue saturates at 0.985, under its reference, and is
        // still repaired.
        let pattern: CfaPattern = xtrans_layouts().remove(0).into();
        let size = Size::new(97, 89).unwrap();
        let xtrans = image(size, pattern, [1., 1., 0.985]);
        let out = develop(&xtrans, full);
        let raised = xtrans
            .samples()
            .iter()
            .zip(&out)
            .enumerate()
            .filter(|&(i, (a, b))| pattern.channel(i % size.width, i / size.width) == 2 && b > a)
            .count();
        assert!(raised > 100, "{raised}");
    }
    #[test]
    fn tone_dome_continues_the_slope_of_a_clipped_disc_and_scales_to_its_peak() {
        // A neutral light, log2 brightness 1 - (r / 20)^2: every channel clips
        // inside r = 20, where the truth rises to 2 at the centre.
        let size = Size::new(96, 80).unwrap();
        let (cx, cy) = (47.5, 39.5);
        let truth = |x: usize, y: usize| {
            let r2 = (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2);
            (1. - r2 / 400.).exp2()
        };
        // The scaling checks assume the narrow 0.96 blend band.
        let base = Settings {
            threshold: 0.96,
            ..Settings::DEFAULT
        };
        for pattern in BayerPattern::ALL {
            let image =
                CfaImage::<Linear>::new(Plane::from_fn(size, |x, y| truth(x, y).min(1.)), pattern)
                    .unwrap();
            let off = Settings {
                dome_peak: 0.,
                ..base
            };
            let plain = develop(&image, off);
            // A 2-stop peak leaves this disc's natural dome (about 1 stop) unscaled.
            let domed = develop(
                &image,
                Settings {
                    dome_peak: 2.,
                    ..base
                },
            );
            let centre = |v: &[f32]| v[40 * 96 + 48];
            assert!(
                (centre(&plain) - 1.).abs() < 0.02,
                "{pattern:?} {}",
                centre(&plain)
            );
            let rise = centre(&domed).log2();
            assert!((0.8..1.25).contains(&rise), "{pattern:?} rise {rise}");
            for (i, (a, b)) in plain.iter().zip(&domed).enumerate() {
                // Never lowers, and only changes fully clipped photosites.
                assert!(b >= a, "{pattern:?} {i}");
                if b > a {
                    assert!(image.samples()[i] > 0.96, "{pattern:?} {i}");
                }
            }
            // A 0.25-stop peak scales the whole dome: its top lifts by exactly
            // 0.25 stops, and every photosite by the same fraction of its rise.
            let scaled = develop(
                &image,
                Settings {
                    dome_peak: 0.25,
                    ..base
                },
            );
            let lift = |v: &[f32]| -> Vec<f32> {
                v.iter().zip(&plain).map(|(a, p)| (a / p).log2()).collect()
            };
            let (full, small) = (lift(&domed), lift(&scaled));
            let top = small.iter().copied().fold(0f32, f32::max);
            assert!((top - 0.25).abs() < 0.01, "{pattern:?} top {top}");
            let fraction = 0.25 / full.iter().copied().fold(0f32, f32::max);
            for (f, s) in full.iter().zip(&small) {
                assert!((s - f * fraction).abs() < 0.01, "{pattern:?} {f} {s}");
            }
            // The dome is off by default.
            assert_eq!(Settings::DEFAULT.dome_peak, 0.);
            assert_eq!(develop(&image, base), plain);
        }
    }
    #[test]
    fn windowed_min_and_fields_match_full_frame_evaluation() {
        for pattern in BayerPattern::ALL {
            for (w, h) in [(7, 5), (8, 6), (64, 41), (65, 40)] {
                let size = Size::new(w, h).unwrap();
                let image = CfaImage::<Linear>::new(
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
                let view = View::new(&image, image::Rect::full(size));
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
                let tiles = Tiles::new(&view, thresholds, union.unwrap());
                let windowed = Minimum::sparse(&view, union.unwrap().grow(REACH, w, h), &tiles);
                for (color, clipped) in clipped.iter().enumerate() {
                    let window = clipped.extent.unwrap().grow(REACH, w, h);
                    let a = assemble::<4>(
                        &view,
                        &dense,
                        &every_tile(&view),
                        thresholds,
                        color,
                        NO_DOME,
                        0,
                        full,
                        None,
                    )
                    .unwrap();
                    let b = assemble::<4>(
                        &view, &windowed, &tiles, thresholds, color, NO_DOME, 0, window, None,
                    )
                    .unwrap();
                    let (Some(a), Some(b)) = (a, b) else {
                        panic!("{pattern:?} {w}x{h} color {color} has no field");
                    };
                    assert_eq!(a.pixels, b.pixels);
                    let (a, b) = (a.system.unwrap(), b.system.unwrap());
                    assert_eq!(a.offsets, b.offsets);
                    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&a.diagonal), bits(&b.diagonal));
                    assert_eq!(bits(&a.rhs), bits(&b.rhs));
                    assert_eq!(a.column, b.column);
                    assert_eq!(a.initial.to_bits(), b.initial.to_bits());
                }
            }
        }
    }
    #[test]
    fn xtrans_repairs_at_every_tile_phase_and_odd_border() {
        for (i, layout) in xtrans_layouts().into_iter().enumerate() {
            // Odd and even sizes; lights touch every border.
            let size = Size::new(150 + i % 2, 101 + (i / 6) % 2).unwrap();
            let image = lights(size, layout);
            // With the dome, which also runs on X-Trans; prevent descent
            // makes every repaired sample at least its measurement.
            let out = develop(
                &image,
                Settings {
                    dome_peak: 1.,
                    prevent_descent: true,
                    ..Settings::DEFAULT
                },
            );
            let mut raised = 0;
            for (a, b) in image.samples().iter().zip(&out) {
                assert!(b.is_finite() && b >= a, "{i}: {a} {b}");
                if *a <= Settings::DEFAULT.threshold {
                    assert_eq!(a.to_bits(), b.to_bits(), "{i}");
                }
                raised += usize::from(*b > 1.01);
            }
            assert!(raised > 1000, "{i}: {raised}");
            // The capped solve moves toward the converged answer.
            if i % 6 == 0 {
                let converged = develop(
                    &image,
                    Settings {
                        max_iterations: 500,
                        tolerance: 1e-7,
                        ..Settings::DEFAULT
                    },
                );
                let error = |max_iterations| {
                    let out = develop(
                        &image,
                        Settings {
                            max_iterations,
                            ..Settings::DEFAULT
                        },
                    );
                    relative(&out, &converged)
                };
                assert!(error(Settings::DEFAULT.max_iterations) <= error(1), "{i}");
            }
        }
    }
    #[test]
    fn small_xtrans_frames_repair_without_reading_outside() {
        // Narrower than the notch's reach and the graph's window.
        for layout in xtrans_layouts().into_iter().step_by(5) {
            for (w, h) in [(6, 6), (7, 9), (13, 11), (19, 23), (40, 7)] {
                let image = lights(Size::new(w, h).unwrap(), layout);
                for prevent_descent in [false, true] {
                    let settings = Settings {
                        prevent_descent,
                        ..Settings::DEFAULT
                    };
                    let out = develop(&image, settings);
                    for (a, b) in image.samples().iter().zip(&out) {
                        assert!(b.is_finite(), "{w}x{h}");
                        assert!(!prevent_descent || b >= a, "{w}x{h}");
                    }
                }
            }
        }
    }
    #[test]
    fn xtrans_windowed_fields_match_full_frame_evaluation() {
        for (i, layout) in xtrans_layouts().into_iter().enumerate() {
            let (w, h) = (61 + i % 2, 47 + (i / 6) % 2);
            let size = Size::new(w, h).unwrap();
            let image = CfaImage::<Linear>::new(
                Plane::from_fn(size, |x, y| {
                    let r = (x * 7 + y * 13) % 17;
                    if (w / 3..w * 2 / 3).contains(&x) && (h / 4..h * 3 / 4).contains(&y) {
                        1.2 - 0.01 * r as f32
                    } else {
                        0.05 * r as f32 - 0.1
                    }
                }),
                layout,
            )
            .unwrap();
            let view = View::new(&image, image::Rect::full(size));
            let tables = xtrans::Tables::new(view.xtrans.as_ref().unwrap()).unwrap();
            for y in 0..h {
                for x in 0..w {
                    assert_eq!(view.color(x, y), layout.channel(x, h - 1 - y), "{i}");
                }
            }
            let full = Rect {
                x: [0, w - 1],
                y: [0, h - 1],
            };
            let dense = Minimum::new(&view, full);
            let thresholds = [0.96; 3];
            let clipped = summarize(&view, thresholds);
            let union = clipped.iter().filter_map(|c| c.extent).reduce(Rect::union);
            let windowed = Minimum::new(&view, union.unwrap().grow(REACH, w, h));
            for (color, clipped) in clipped.iter().enumerate() {
                let window = clipped.extent.unwrap().grow(REACH, w, h);
                let tiles = Tiles::new(&view, thresholds, union.unwrap());
                let field = |minimum: &Minimum, tiles: &Tiles, window: Rect| {
                    assemble::<SLOTS>(
                        &view,
                        minimum,
                        tiles,
                        thresholds,
                        color,
                        NO_DOME,
                        0,
                        window,
                        Some(&tables),
                    )
                    .unwrap()
                    .unwrap()
                };
                let (a, b) = (
                    field(&dense, &every_tile(&view), full),
                    field(&windowed, &tiles, window),
                );
                assert_eq!(a.pixels, b.pixels, "{i}");
                let (a, b) = (a.system.unwrap(), b.system.unwrap());
                assert!(a.directional());
                assert_eq!(a.offsets, b.offsets);
                let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&a.diagonal), bits(&b.diagonal));
                assert_eq!(bits(&a.rhs), bits(&b.rhs));
                assert_eq!(a.column, b.column);
                assert_eq!(a.column_hi, b.column_hi);
                // Symmetric: every fine edge appears from both ends with
                // the same weight.
                let n = a.offsets[1];
                for i in 0..n {
                    for k in 0..SLOTS {
                        let (j, wt) = a.slot(i, k);
                        if j >= 0 {
                            let back = (0..SLOTS).find(|&kk| a.slot(j as usize, kk).0 == i as i32);
                            let back = back.expect("edge seen from both ends");
                            assert_eq!(a.slot(j as usize, back).1.to_bits(), wt.to_bits());
                        }
                    }
                }
            }
        }
    }
}
