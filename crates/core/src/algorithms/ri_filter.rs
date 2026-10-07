//! Stable, linear-time rectangular statistics for RI and ARI.
//! Equations ported from Jed Smith's demosaic-rs guided_filter.rs and ari.rs.
use crate::image::{Plane, Size, reflect};
use rayon::prelude::*;
/// Fit directly from banded window sums. No full-frame products or moment sums.
/// Horizontal and vertical running sums are f64, so nearly flat f32 guides
/// retain their variance. Each band caches a reflected source row only once.
pub(super) fn window_reduce<const N: usize, T: Send + Sync + Default + Clone>(
    size: Size,
    rx: usize,
    ry: usize,
    products: impl Fn(usize, usize) -> [f64; N] + Sync,
    fit: impl Fn([f64; N], usize, usize) -> T + Sync,
) -> Vec<T> {
    const BAND: usize = 128;
    let (width, height) = (size.width, size.height);
    let mut output = vec![T::default(); size.pixels()];
    output
        .par_chunks_mut(width * BAND)
        .enumerate()
        .for_each(|(band, out)| {
            let y0 = band * BAND;
            let y1 = (y0 + BAND).min(height);
            let mut cache = std::collections::HashMap::new();
            let r = rx as isize;
            for y in y0 as isize - ry as isize..y1 as isize + ry as isize {
                let y = reflect(y, height);
                cache.entry(y).or_insert_with(|| {
                    let row: Vec<_> = (0..width).map(|x| products(x, y)).collect();
                    let mut sum = [0.; N];
                    for dx in -r..=r {
                        for (a, b) in sum.iter_mut().zip(row[reflect(dx, width)]) {
                            *a += b;
                        }
                    }
                    let mut sums = Vec::with_capacity(width);
                    sums.push(sum);
                    for x in 1..width {
                        let enter = row[reflect(x as isize + r, width)];
                        let leave = row[reflect(x as isize - 1 - r, width)];
                        for k in 0..N {
                            sum[k] += enter[k];
                            sum[k] -= leave[k];
                        }
                        sums.push(sum);
                    }
                    sums
                });
            }
            let mut sums = vec![[0.; N]; width];
            for dy in -(ry as isize)..=ry as isize {
                let row = &cache[&reflect(y0 as isize + dy, height)];
                for (sum, v) in sums.iter_mut().zip(row) {
                    for k in 0..N {
                        sum[k] += v[k];
                    }
                }
            }
            for y in y0..y1 {
                if y > y0 {
                    let enter = &cache[&reflect((y + ry) as isize, height)];
                    let leave = &cache[&reflect(y as isize - 1 - ry as isize, height)];
                    for x in 0..width {
                        for k in 0..N {
                            sums[x][k] += enter[x][k];
                            sums[x][k] -= leave[x][k];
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
    mask: &Plane,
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
