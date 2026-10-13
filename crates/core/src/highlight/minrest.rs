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
//! No donor rejection/bias, mask dilation, MIN median, or lower-bound clamp is
//! present. Those experiments altered useful color or suppressed detail.
use super::HighlightReconstruction;
use crate::{
    backend::{ComputeBackend, CpuBackend, Requirements},
    image::{BayerImage, BayerPattern, Linear, RgbImage},
};
use anyhow::{Result, ensure};
use rayon::prelude::*;
pub mod solver;
pub use solver::Settings;
use solver::{Row, System};

pub struct Minrest;
pub static MINREST: Minrest = Minrest;
const START: f32 = 0.96;
const MINIMUM: f32 = 1e-6;
const GUIDE_SCALE: f32 = 0.1;
const EDGE_SIGMA: f32 = 0.1;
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
    ) -> Result<bool> {
        restore(image, clipping, &CpuBackend, Settings::default())?;
        Ok(true)
    }
    fn apply_bayer_with_backend(
        &self,
        image: &mut BayerImage<Linear>,
        clipping: [f32; 3],
        _: [f32; 3],
        backend: &dyn ComputeBackend,
        settings: Settings,
    ) -> Result<bool> {
        restore(image, clipping, backend, settings)?;
        Ok(true)
    }
}

// Keep Nuke's lower-left traversal/aggregation convention without copying or
// flipping the scalar CFA. BayerPattern is still specified at image top-left.
// This matters for numerical parity of a deliberately capped multigrid solve.
struct View<'a> {
    raw: &'a [f32],
    w: usize,
    h: usize,
    pattern: BayerPattern,
}
impl View<'_> {
    fn pixel(&self, x: usize, y: usize) -> usize {
        (self.h - 1 - y) * self.w + x
    }
    fn raw(&self, x: usize, y: usize) -> f32 {
        self.raw[self.pixel(x, y)]
    }
    fn color(&self, x: usize, y: usize) -> usize {
        self.pattern.channel(x, self.h - 1 - y)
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
        let mut greens = 0;
        for sy in 0..2 {
            for sx in 0..2 {
                let c = self.color(sx, sy);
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
                if c == 1 {
                    greens += 1;
                }
            }
        }
        rgb[1] /= greens as f32;
        rgb.into_iter().fold(f32::INFINITY, f32::min).max(0.)
    }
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
    let size = image.size();
    let pattern = image.pattern;
    let clips = clipping;
    let thresholds = clips.map(|v| START * v);
    // Cheap no-op: do not allocate guide/maps for ordinary unclipped frames.
    if !image
        .samples()
        .par_iter()
        .enumerate()
        .any(|(p, &v)| v > thresholds[pattern.channel(p % size.width, p / size.width)])
    {
        return Ok(());
    }
    let view = View {
        raw: image.samples(),
        w: size.width,
        h: size.height,
        pattern,
    };
    // Keep the full parallel stencil. Sparse support marking was bit-exact,
    // but its extra scan/marking and adaptive-count overhead regressed dense
    // CPU frames in paired measurements. Prefer this simpler predictable path.
    let minimum: Vec<f32> = (0..size.pixels())
        .into_par_iter()
        .map(|p| view.minimum(p % view.w, view.h - 1 - p / view.w))
        .collect();
    for color in [0, 2, 1] {
        let view = View {
            raw: image.samples(),
            w: size.width,
            h: size.height,
            pattern,
        };
        let system = assemble(&view, &minimum, thresholds, color, settings.edge_floor)?;
        if system.rhs.is_empty() {
            continue;
        }
        let ratios = backend.solve_minrest(&system, settings)?;
        ensure!(
            ratios.len() == system.pixels.len(),
            "invalid minrest solve length"
        );
        let raw = image.plane.data_mut();
        for (&p, &q) in system.pixels.iter().zip(&ratios) {
            ensure!(q.is_finite(), "nonfinite minrest ratio");
            let measured = raw[p];
            let prediction = (q.max(0.)) * minimum[p];
            let t =
                ((measured - thresholds[color]) / (clips[color] - thresholds[color])).clamp(0., 1.);
            let result = measured + t * t * (3. - 2. * t) * (prediction - measured);
            ensure!(result.is_finite(), "nonfinite minrest reconstructed sample");
            raw[p] = result;
        }
    }
    Ok(())
}

fn assemble(
    v: &View<'_>,
    minimum: &[f32],
    thresholds: [f32; 3],
    color: usize,
    edge_floor: f32,
) -> Result<System> {
    let green = color == 1;
    let (sx, sy) = (0..2)
        .flat_map(|y| (0..2).map(move |x| (x, y)))
        .find(|&(x, y)| v.color(x, y) == color)
        .unwrap();
    let pitch = if green {
        v.w.div_ceil(2)
    } else {
        (v.w - sx).div_ceil(2)
    };
    let rows = if green { v.h } else { (v.h - sy).div_ceil(2) };
    let slot = |x: usize, y: usize| {
        if green {
            y * pitch + x / 2
        } else {
            ((y - sy) / 2) * pitch + (x - sx) / 2
        }
    };
    let mut index = vec![-3i32; pitch * rows];
    let mut candidates = Vec::new();
    let y_start = if green { 0 } else { sy };
    let y_step = if green { 1 } else { 2 };
    for y in (y_start..v.h).step_by(y_step) {
        let x_start = if green {
            usize::from(v.color(0, y) != 1)
        } else {
            sx
        };
        for x in (x_start..v.w).step_by(2) {
            let p = v.pixel(x, y);
            let s = v.raw(x, y);
            if s < 0. || minimum[p] <= MINIMUM {
                continue;
            }
            if s <= thresholds[color] {
                index[slot(x, y)] = -2;
            } else {
                index[slot(x, y)] = -1;
                candidates.push((x, y));
            }
        }
    }
    let steps = if green {
        [(-1, -1), (1, -1), (-1, 1), (1, 1)]
    } else {
        [(-2, 0), (2, 0), (0, -2), (0, 2)]
    };
    let mut points = Vec::new();
    let mut queue = Vec::new();
    // Drop components without any measured donor. They are singular Neumann
    // systems and contain no information to restore; leave raw unchanged.
    for (x, y) in candidates {
        if index[slot(x, y)] != -1 {
            continue;
        }
        queue.clear();
        queue.push((x, y));
        index[slot(x, y)] = -4;
        let mut anchor = false;
        let mut i = 0;
        while i < queue.len() {
            let (x, y) = queue[i];
            i += 1;
            for (dx, dy) in steps {
                if let Some((xx, yy)) = v.neighbor(x, y, dx, dy) {
                    let j = slot(xx, yy);
                    if index[j] == -2 {
                        anchor = true;
                    } else if index[j] == -1 {
                        index[j] = -4;
                        queue.push((xx, yy));
                    }
                }
            }
        }
        if anchor {
            for &(x, y) in &queue {
                index[slot(x, y)] = i32::try_from(points.len())?;
                points.push((x, y));
            }
        } else {
            for &(x, y) in &queue {
                index[slot(x, y)] = -3;
            }
        }
    }
    let mut system = System::default();
    if points.is_empty() {
        return Ok(system);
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
    // Only repair vertices need a cached guide. Evaluate fixed-donor guides
    // only at boundary contacts: avoid an expensive full-frame log2 buffer for
    // a tiny highlight. The positive edge floor keeps every anchor coupled.
    let guides: Vec<f32> = points
        .par_iter()
        .map(|&(x, y)| (1. + minimum[v.pixel(x, y)] / GUIDE_SCALE).log2())
        .collect();
    let mut matrix: Vec<Row> = Vec::with_capacity(points.len());
    let reverse = if green { [3, 2, 1, 0] } else { [1, 0, 3, 2] };
    let mut contacts = 0.;
    for (i, (x, y)) in points.into_iter().enumerate() {
        let p = v.pixel(x, y);
        let mut row = Row::default();
        let mut rhs = 0.;
        for (k, (dx, dy)) in steps.iter().copied().enumerate() {
            if let Some((xx, yy)) = v.neighbor(x, y, dx, dy) {
                let j = index[slot(xx, yy)];
                if j < -2 {
                    continue;
                }
                let q = v.pixel(xx, yy);
                // The edge is symmetric. Reuse its earlier evaluation rather
                // than computing a second exponential for the reverse edge.
                let weight = if j >= 0 && (j as usize) < i {
                    matrix[j as usize].weight[reverse[k]]
                } else {
                    let g = if j == -2 {
                        (1. + minimum[q] / GUIDE_SCALE).log2()
                    } else {
                        guides[j as usize]
                    };
                    let d = (guides[i] - g) / EDGE_SIGMA;
                    edge_floor + (1. - edge_floor) * (-0.5 * d * d).exp()
                };
                row.diagonal += weight;
                if j == -2 {
                    let ratio = v.raw(xx, yy) / minimum[q];
                    rhs += weight * ratio;
                    system.mean += ratio;
                    system.scale = system.scale.max(ratio.abs());
                    contacts += 1.;
                } else {
                    row.column[k] = j;
                    row.weight[k] = weight;
                }
            }
        }
        matrix.push(row);
        system.pixels.push(p);
        system.rhs.push(rhs);
    }
    system.mean /= contacts;
    system.build(matrix, coords)?;
    Ok(system)
}

/// Admission bound for the decoded CFA, before allocating MIN or any graph.
/// Only samples above the repair threshold can become unknowns. Missing MIN or
/// missing donors can remove vertices, so counting them all is conservative.
/// Each aggregate level has at most U vertices and at most the number of cells
/// in its bounding box. This handles sparse, disconnected highlights without
/// pretending that their hierarchy shrinks by four at every level.
///
/// The deliberately rounded allowances include Vec capacity growth, temporary
/// BFS/index/coordinate/hash storage, CPU work and Vulkan upload/readback staging.
/// Colors run sequentially: reserve the largest field, not their sum. This is
/// host reservation accounting; the Vulkan backend also enforces its GPU cap.
pub(crate) fn scratch_bytes(image: &BayerImage<Linear>, clipping: [f32; 3]) -> Result<usize> {
    use anyhow::Context;
    ensure!(
        clipping.iter().all(|v| v.is_finite() && *v > 0.),
        "invalid minrest sensor clipping levels"
    );
    let size = image.size();
    let thresholds = clipping.map(|v| START * v);
    let mut counts = [0usize; 3];
    let mut lower = [[usize::MAX; 2]; 3];
    let mut upper = [[0usize; 2]; 3];
    for (p, &sample) in image.samples().iter().enumerate() {
        let x = p % size.width;
        let y = size.height - 1 - p / size.width;
        let c = image.pattern.channel(x, p / size.width);
        if sample <= thresholds[c] {
            continue;
        }
        counts[c] += 1;
        let q = if c == 1 {
            [(x + y) / 2, (x + size.height - y) / 2]
        } else {
            [x / 2, y / 2]
        };
        for (k, value) in q.into_iter().enumerate() {
            lower[c][k] = lower[c][k].min(value);
            upper[c][k] = upper[c][k].max(value);
        }
    }
    if counts == [0; 3] {
        return Ok(0);
    }
    let mut largest = 0usize;
    for c in 0..3 {
        let u = counts[c];
        if u == 0 {
            continue;
        }
        let mut w = upper[c][0] - lower[c][0] + 1;
        let mut h = upper[c][1] - lower[c][1] + 1;
        let mut n = u;
        let mut levels = n;
        while n > 64 {
            w = w.div_ceil(2);
            h = h.div_ceil(2);
            n = u.min(
                w.checked_mul(h)
                    .context("minrest hierarchy bound overflow")?,
            );
            levels = levels
                .checked_add(n)
                .context("minrest hierarchy bound overflow")?;
        }
        let bytes = levels
            .checked_mul(512)
            .and_then(|v| v.checked_add(u.checked_mul(256)?))
            .context("minrest scratch overflow")?;
        largest = largest.max(bytes);
    }
    // MIN is 4 bytes per sensor pixel; phase index is at most 2 bytes per
    // pixel, plus odd-dimension rounding. Small terminal matrices fit in 1 MiB.
    size.pixels()
        .checked_mul(4)
        .and_then(|v| {
            v.checked_add(
                size.width
                    .div_ceil(2)
                    .checked_mul(size.height)?
                    .checked_mul(4)?,
            )
        })
        .and_then(|v| v.checked_add(largest))
        .and_then(|v| v.checked_add(1024 * 1024))
        .context("minrest scratch overflow")
}

#[cfg(test)]
mod admission_tests {
    use super::*;
    use crate::image::{Plane, Size};
    #[test]
    fn sparse_disconnected_highlights_have_a_bounded_hierarchy_and_no_clip_is_free() {
        let size = Size::new(513, 389).unwrap();
        for pattern in [
            BayerPattern::Rggb,
            BayerPattern::Bggr,
            BayerPattern::Grbg,
            BayerPattern::Gbrg,
        ] {
            let clean = BayerImage::<Linear>::new(
                Plane::new(size, vec![0.5; size.pixels()]).unwrap(),
                pattern,
            )
            .unwrap();
            assert_eq!(scratch_bytes(&clean, [1.; 3]).unwrap(), 0);
            let sparse = BayerImage::<Linear>::new(
                Plane::from_fn(size, |x, y| if x % 31 < 5 && y % 29 < 5 { 1. } else { 0.5 }),
                pattern,
            )
            .unwrap();
            let bound = scratch_bytes(&sparse, [1.; 3]).unwrap();
            assert!(bound < size.pixels() * 192);
            let view = View {
                raw: sparse.samples(),
                w: size.width,
                h: size.height,
                pattern,
            };
            let minimum: Vec<_> = (0..size.pixels())
                .map(|p| view.minimum(p % size.width, size.height - 1 - p / size.width))
                .collect();
            for color in 0..3 {
                let system = assemble(&view, &minimum, [0.96; 3], color, 0.01).unwrap();
                // Both resident hierarchy and solver/upload workspace must fit
                // the admission bound even when sparse levels shrink slowly.
                let n: usize = system.levels.iter().map(|l| l.rows.len()).sum();
                assert!(6 * size.pixels() + 256 * n + 128 * system.rhs.len() < bound);
            }
        }
    }
}
