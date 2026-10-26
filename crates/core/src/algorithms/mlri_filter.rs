//! Weighted minimized-Laplacian filter, ported from Jed Smith's demosaic-rs guided_filter.rs.
//! Kiku et al., TIP 2016, equations 6–10. Rebased f64 running moment sums,
//! banded storage and f32 model averaging match the supplied reference.
use crate::image::{Plane, Size, reflect};
use rayon::prelude::*;
/// The weighted minimised-Laplacian guided filter exactly as Kiku et al.'s
/// code for their TIP 2016 paper does it (`guidedfilter_MLRI_wei.m`, MLRI's
/// "+wei." variant, eq. 6–10 there), for any of MLRI's sparse Laplacians:
///
/// ```text
///   a = mean(ΔI·Δp) / (mean(ΔI²) + eps)        over the samples (eq. 6)
///   b = mean(p) − a·mean(I)                                     (eq. 7)
///   W = 1 / max(mean((p − a·I − b)²), min_cost)                 (eq. 10)
///   q = (Σ W·a)·I + Σ W·b) / max(Σ W, min_weight_sum)           (eq. 8–9)
/// ```
///
/// with Δ the `kind` Laplacian of the masked guide and input and the sums over
/// the windows containing the pixel. The code works in 0..255 with `eps`
/// 1e-32 and both floors 0.01; in 0..1 that is `eps` 1e-32/255², `min_cost`
/// 0.01/255² and `min_weight_sum` 0.01·255². Uncertain windows use direct sums, so
/// a window whose guide has no texture at any sample gets exactly
/// `mean(ΔI²) = 0` and `a = 0` (running or cumulative sums leave rounding
/// residues there, and `a` becomes the ratio of two of them).
#[allow(clippy::too_many_arguments)]
pub fn weighted_minimized_laplacian_filter(
    guide: &Plane,
    input: &Plane,
    mask: &Plane,
    kind: Laplacian,
    radius: usize,
    eps: f64,
    min_cost: f64,
    min_weight_sum: f64,
) -> Plane {
    let (width, height) = (guide.size().width, guide.size().height);
    assert!(
        (width, height) == (input.size().width, input.size().height)
            && (width, height) == (mask.size().width, mask.size().height),
        "guide, input and mask sizes differ"
    );
    let masked = |plane: &Plane| {
        Plane::from_fn(Size { width, height }, |x, y| {
            mask.get(x, y) * plane.get(x, y)
        })
    };
    let (lg, lp) = (
        laplacian(&masked(guide), kind),
        laplacian(&masked(input), kind),
    );
    // The masked products whose window sums the model needs, in f64: the
    // residual cost is expanded into them, which cancels in nearly exact fits.
    let products = |x: usize, y: usize| -> [f64; 8] {
        let (m, i, p) = (
            mask.get(x, y) as f64,
            guide.get(x, y) as f64,
            input.get(x, y) as f64,
        );
        let (lg, lp) = (lg.get(x, y) as f64, lp.get(x, y) as f64);
        [
            m,
            m * i,
            m * p,
            m * i * i,
            m * i * p,
            m * p * p,
            m * lg * lp,
            m * lg * lg,
        ]
    };

    // The model (a, b) of a window from its sums, and its weight.
    let model = |sums: &[f64; 8]| -> [f32; 3] {
        let [n, si, sp, sii, sip, spp, sgp, sgg] = *sums;
        if n <= 0.0 {
            return [0.0, 0.0, 0.0];
        }
        let (mean_i, mean_p) = (si / n, sp / n);
        let (num, den) = (sgp / n, sgg / n + eps);
        let a = if den > 0.0 { num / den } else { 0.0 };
        let b = mean_p - a * mean_i;
        // mean((p − a·I − b)²) over the window's samples, expanded.
        let cost =
            (spp - 2.0 * a * sip - 2.0 * b * sp + a * a * sii + 2.0 * a * b * si + b * b * n) / n;
        [a as f32, b as f32, (1.0 / cost.max(min_cost)) as f32]
    };

    // Window sums band by band (borders mirrored as in `Plane::at`), so the f64
    // sums never exist for the whole image at once.
    const BAND: usize = 64;
    // Running sums restart from direct sums every REBASE steps along a row
    // (and at every band's first row), which bounds their roundoff drift.
    const REBASE: usize = 64;
    // Safety factor on the roundoff bound below.
    const ROUNDOFF_MARGIN: f64 = 8.;
    // Operations in a running sum since its last rebase: its 2r + 1 initial
    // terms and one addition and one subtraction per step. Times
    // f64::EPSILON, the largest magnitude and the margin, its roundoff bound.
    let roundoff_terms = (2 * radius + 1 + 2 * REBASE) as f64;
    let r = radius as isize;
    let add = |a: &mut [f64; 8], b: &[f64; 8]| a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
    struct Row {
        sums: Vec<[f64; 8]>,
        error: [f64; 8],
        maximum: [f64; 8],
    }
    let models: Vec<[f32; 3]> = (0..height.div_ceil(BAND))
        .into_par_iter()
        .flat_map_iter(|band| {
            let (y0, y1) = (band * BAND, ((band + 1) * BAND).min(height));
            // Row sums of the products, for the rows the band's windows reach.
            // Cache mirrored source rows once per band. Small/short images
            // otherwise duplicate a whole row for every reflected halo tap,
            // violating the declared per-pixel scratch bound. Mirroring moves
            // by one row per step, so the source rows are the contiguous
            // range `first..=last` and the cache is indexed from `first`.
            let rows: Vec<usize> = (y0 as isize - r..y1 as isize + r)
                .map(|y| reflect(y, height))
                .collect();
            let first = rows.iter().copied().min().unwrap_or(0);
            let last = rows.iter().copied().max().unwrap_or(0);
            let cache: Vec<Row> = (first..=last)
                .map(|y| {
                    let row: Vec<[f64; 8]> = (0..width).map(|x| products(x, y)).collect();
                    let maximum: [f64; 8] =
                        std::array::from_fn(|k| row.iter().map(|p| p[k].abs()).fold(0., f64::max));
                    let mut sum = [0.; 8];
                    let mut sums = Vec::with_capacity(width);
                    for x in 0..width as isize {
                        if (x as usize).is_multiple_of(REBASE) {
                            sum = [0.; 8];
                            (-r..=r).for_each(|d| add(&mut sum, &row[reflect(x + d, width)]));
                        } else {
                            let enter = row[reflect(x + r, width)];
                            let leave = row[reflect(x - r - 1, width)];
                            for k in 0..8 {
                                sum[k] += enter[k];
                                sum[k] -= leave[k];
                            }
                        }
                        sums.push(sum);
                    }
                    // Conservative absolute roundoff bound between rebases.
                    let error =
                        maximum.map(|m| m * roundoff_terms * f64::EPSILON * ROUNDOFF_MARGIN);
                    let maximum =
                        std::array::from_fn(|k| sums.iter().map(|p| p[k].abs()).fold(0., f64::max));
                    Row {
                        sums,
                        error,
                        maximum,
                    }
                })
                .collect();
            let sums_of = |y: usize| &cache[y - first].sums;
            let error: [f64; 8] = std::array::from_fn(|k| {
                let horizontal = cache.iter().map(|row| row.error[k]).fold(0., f64::max);
                let maximum = cache.iter().map(|row| row.maximum[k]).fold(0., f64::max);
                horizontal * (2 * radius + 1) as f64
                    + maximum * roundoff_terms * f64::EPSILON * ROUNDOFF_MARGIN
            });
            let mut sums = vec![[0.; 8]; width];
            let mut out = Vec::with_capacity((y1 - y0) * width);
            for y in y0..y1 {
                let window_rows = &rows[y - y0..=y - y0 + 2 * radius];
                if (y - y0).is_multiple_of(REBASE) {
                    sums.fill([0.; 8]);
                    for &row in window_rows {
                        for (sum, p) in sums.iter_mut().zip(sums_of(row)) {
                            add(sum, p);
                        }
                    }
                } else {
                    let enter = sums_of(rows[y - y0 + 2 * radius]);
                    let leave = sums_of(rows[y - y0 - 1]);
                    for x in 0..width {
                        for k in 0..8 {
                            sums[x][k] += enter[x][k];
                            sums[x][k] -= leave[x][k];
                        }
                    }
                }
                for (x, sum) in sums.iter().enumerate() {
                    let fitted = model(sum);
                    let (a, b) = (fitted[0] as f64, fitted[1] as f64);
                    let cost_error = (error[5]
                        + 2. * a.abs() * error[4]
                        + 2. * b.abs() * error[2]
                        + a * a * error[3]
                        + 2. * (a * b).abs() * error[1]
                        + b * b * error[0])
                        / sum[0].max(1.);
                    let cost = if fitted[2] > 0. {
                        1. / fitted[2] as f64
                    } else {
                        min_cost
                    };
                    let uncertain = sum[7] <= 16. * error[7] || sum[6].abs() <= 16. * error[6];
                    if uncertain || cost_error > cost.max(min_cost) * 1e-6 {
                        // Preserve exact zero texture and the reference's cost
                        // floor. Recompute both separable sums in source order.
                        let mut direct = [0.; 8];
                        for row in window_rows {
                            let mut horizontal = [0.; 8];
                            for dx in -r..=r {
                                add(
                                    &mut horizontal,
                                    &products(reflect(x as isize + dx, width), *row),
                                );
                            }
                            add(&mut direct, &horizontal);
                        }
                        out.push(model(&direct));
                    } else {
                        out.push(fitted);
                    }
                }
            }
            out
        })
        .collect();
    let plane = |f: &dyn Fn(&[f32; 3]) -> f32| {
        Plane::new(Size { width, height }, models.iter().map(f).collect())
            .expect("model dimensions")
    };
    let weight = box_mean(&plane(&|m| m[2]), radius);
    let weighted_a = box_mean(&plane(&|m| m[2] * m[0]), radius);
    let weighted_b = box_mean(&plane(&|m| m[2] * m[1]), radius);
    // The floor of the summed weights, for their mean.
    let min_weight = (min_weight_sum / ((2 * radius + 1) * (2 * radius + 1)) as f64) as f32;
    Plane::from_fn(Size { width, height }, |x, y| {
        let w = weight.get(x, y).max(min_weight);
        if w > 0.0 {
            (weighted_a.get(x, y) * guide.get(x, y) + weighted_b.get(x, y)) / w
        } else {
            0.0
        }
    })
}

/// The sparse Laplacians of MLRI, all comparing samples two pixels apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Laplacian {
    /// `2·p − p(±2, 0)`, for estimates along rows (MLRI's green stage).
    Horizontal,
    /// `2·p − p(0, ±2)`, for estimates along columns.
    Vertical,
    /// `4·p − p(±2, 0) − p(0, ±2)`, for red and blue from a full green plane.
    Cross,
}

pub fn laplacian(plane: &Plane, kind: Laplacian) -> Plane {
    Plane::from_fn(plane.size(), |x, y| {
        let p = plane.window(x, y);
        let horizontal = 2.0 * p.at(0, 0) - p.at(-2, 0) - p.at(2, 0);
        let vertical = 2.0 * p.at(0, 0) - p.at(0, -2) - p.at(0, 2);
        match kind {
            Laplacian::Horizontal => horizontal,
            Laplacian::Vertical => vertical,
            Laplacian::Cross => horizontal + vertical,
        }
    })
}

/// Sum over the (2r+1)x(2r+1) window around each pixel, borders mirrored as in
/// [`Plane::at`]: two 1-D passes over whole rows, which vectorise.
pub fn box_sum(plane: &Plane, radius: usize) -> Plane {
    box_filter(plane, radius, 0., 1.)
}

/// Mean over the (2r+1)x(2r+1) window around each pixel (two 1-D passes).
/// Each pass sums as [`Iterator::sum`] does, from −0.0 in tap order, then
/// divides by 2r + 1.
pub fn box_mean(plane: &Plane, radius: usize) -> Plane {
    box_filter(plane, radius, -0., (2 * radius + 1) as f32)
}

/// Along the rows, then down the columns: `start` plus the 2r + 1 mirrored
/// neighbours in tap order, divided by `divisor`.
fn box_filter(plane: &Plane, radius: usize, start: f32, divisor: f32) -> Plane {
    let (width, height) = (plane.size().width, plane.size().height);
    let r = radius as isize;
    let mut rows = Plane::from_fn(Size { width, height }, |_, _| start);
    if width == 0 {
        return rows;
    }
    rows.data_mut()
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, out)| {
            let src = &plane.data()[y * width..(y + 1) * width];
            let padded: Vec<f32> = (-r..width as isize + r)
                .map(|x| src[reflect(x, width)])
                .collect();
            for d in 0..=2 * radius {
                out.iter_mut()
                    .zip(&padded[d..d + width])
                    .for_each(|(o, v)| *o += v);
            }
            out.iter_mut().for_each(|o| *o /= divisor);
        });
    let mut sums = Plane::from_fn(Size { width, height }, |_, _| start);
    sums.data_mut()
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, out)| {
            for d in -r..=r {
                let row = reflect(y as isize + d, height);
                out.iter_mut()
                    .zip(&rows.data()[row * width..(row + 1) * width])
                    .for_each(|(o, v)| *o += v);
            }
            out.iter_mut().for_each(|o| *o /= divisor);
        });
    sums
}
