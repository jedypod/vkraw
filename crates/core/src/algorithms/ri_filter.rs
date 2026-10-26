//! Stable, linear-time rectangular statistics for RI.
//! Equations ported from Jed Smith's demosaic-rs guided_filter.rs.
use super::mlri_residual::Mask;
use crate::image::{Plane, Size, reflect};
use rayon::prelude::*;
/// Fit directly from banded window sums. No full-frame products or moment sums.
/// Horizontal and vertical running sums are f64, so nearly flat f32 guides
/// retain their variance. Each band keeps only the 2·ry + 2 horizontal-sum
/// rows its vertical window spans, in a ring reused down the band.
pub(super) fn window_reduce<const N: usize, T: Send + Sync + Default + Clone>(
    size: Size,
    rx: usize,
    ry: usize,
    products: impl Fn(usize, usize) -> [f64; N] + Sync,
    fit: impl Fn([f64; N], usize, usize) -> T + Sync,
) -> Vec<T> {
    const BAND: usize = 128;
    let (width, height) = (size.width, size.height);
    let span = 2 * ry + 2;
    let mut output = vec![T::default(); size.pixels()];
    output
        .par_chunks_mut(width * BAND)
        .enumerate()
        .for_each(|(band, out)| {
            let y0 = band * BAND;
            let y1 = (y0 + BAND).min(height);
            let top = y0 as isize - ry as isize;
            let mut row = vec![[0.; N]; width];
            let mut ring = vec![[0.; N]; span * width];
            // Horizontal sums of reflected source row `y`, in the slot of
            // its offset from the band's first window row.
            let mut load = |ring: &mut [[f64; N]], y: isize| {
                let slot = (y - top) as usize % span;
                let source = reflect(y, height);
                for (x, p) in row.iter_mut().enumerate() {
                    *p = products(x, source);
                }
                let sums = &mut ring[slot * width..(slot + 1) * width];
                let r = rx as isize;
                let mut sum = [0.; N];
                for dx in -r..=r {
                    for (a, b) in sum.iter_mut().zip(row[reflect(dx, width)]) {
                        *a += b;
                    }
                }
                sums[0] = sum;
                for x in 1..width {
                    let enter = row[reflect(x as isize + r, width)];
                    let leave = row[reflect(x as isize - 1 - r, width)];
                    for k in 0..N {
                        sum[k] += enter[k];
                        sum[k] -= leave[k];
                    }
                    sums[x] = sum;
                }
            };
            let at = |y: isize| ((y - top) as usize % span) * width;
            let mut sums = vec![[0.; N]; width];
            for dy in -(ry as isize)..=ry as isize {
                let y = y0 as isize + dy;
                load(&mut ring, y);
                let row = &ring[at(y)..at(y) + width];
                for (sum, v) in sums.iter_mut().zip(row) {
                    for k in 0..N {
                        sum[k] += v[k];
                    }
                }
            }
            for y in y0..y1 {
                if y > y0 {
                    // The entering row reuses the slot of the row that left
                    // the window one step earlier.
                    let (enter, leave) = ((y + ry) as isize, y as isize - 1 - ry as isize);
                    load(&mut ring, enter);
                    let (enter, leave) = (at(enter), at(leave));
                    for x in 0..width {
                        for k in 0..N {
                            sums[x][k] += ring[enter + x][k];
                            sums[x][k] -= ring[leave + x][k];
                        }
                    }
                }
                for x in 0..width {
                    out[(y - y0) * width + x] = fit(sums[x], x, y);
                }
            }
        });
    output
}
pub(super) fn rect_guided_filter(
    guide: &Plane,
    input: &Plane,
    mask: Mask,
    rx: usize,
    ry: usize,
    min_var: f32,
) -> Plane {
    let size = guide.size();
    let models = window_reduce(
        size,
        rx,
        ry,
        |x, y| {
            let (m, i, p) = (
                mask.get(x, y) as f64,
                guide.get(x, y) as f64,
                input.get(x, y) as f64,
            );
            [m, m * i, m * p, m * i * p, m * i * i]
        },
        |[n, si, sp, sip, sii], _, _| {
            let n = n.max(1.);
            let (i, p) = (si / n, sp / n);
            let a = (sip / n - i * p) / (sii / n - i * i).max(min_var as f64);
            [a, p - a * i]
        },
    );
    let area = ((2 * rx + 1) * (2 * ry + 1)) as f64;
    let data = window_reduce(
        size,
        rx,
        ry,
        |x, y| models[y * size.width + x],
        |[a, b], x, y| ((a * guide.get(x, y) as f64 + b) / area) as f32,
    );
    Plane::new(size, data).expect("filter dimensions")
}
