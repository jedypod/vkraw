//! Banded rectangular and rotated-diagonal statistics for Extended ARI.
use super::ri_filter::window_reduce;
use crate::image::{Size, reflect};
use rayon::prelude::*;

#[derive(Clone, Copy)]
pub(super) struct Window {
    pub rx: usize,
    pub ry: usize,
    pub diagonal: bool,
}

impl Window {
    pub fn reduce<const N: usize, T: Send + Sync + Default + Clone>(
        self,
        size: Size,
        products: impl Fn(usize, usize) -> [f64; N] + Sync,
        fit: impl Fn([f64; N], usize, usize) -> T + Sync,
    ) -> Vec<T> {
        if !self.diagonal {
            return window_reduce(size, self.rx, self.ry, products, fit);
        }
        if size.width < 32 || size.height < 32 {
            // A halo can exceed the source on tiny/narrow images. Direct
            // stencils retain bounded per-pixel output without a halo cache.
            let mut out = vec![T::default(); size.pixels()];
            out.par_iter_mut().enumerate().for_each(|(i, dst)| {
                let (x, y) = ((i % size.width) as isize, (i / size.width) as isize);
                let mut sums = [0.; N];
                for v in -(self.ry as isize)..=self.ry as isize {
                    for u in -(self.rx as isize)..=self.rx as isize {
                        let p = products(
                            reflect(x + u + v, size.width),
                            reflect(y + u - v, size.height),
                        );
                        for n in 0..N {
                            sums[n] += p[n];
                        }
                    }
                }
                *dst = fit(sums, i % size.width, i / size.width);
            });
            return out;
        }
        // Sum along (1,1), then (1,-1). Extend the intermediate centres outside
        // the image: reflecting intermediate sums changes the border stencil.
        // Each independent 128-row band retains only its small diagonal halo.
        const BAND: usize = 128;
        let (w, h) = (size.width, size.height);
        let (a, b) = (self.rx as isize, self.ry as isize);
        let mut out = vec![T::default(); size.pixels()];
        out.par_chunks_mut(w * BAND)
            .enumerate()
            .for_each(|(band, dst)| {
                let y0 = band * BAND;
                let y1 = (y0 + BAND).min(h);
                let lo = y0 as isize - b;
                let pitch = w + 2 * self.ry;
                let mut rows = vec![[0.; N]; (y1 - y0 + 2 * self.ry) * pitch];
                let sample = |x, y| products(reflect(x, w), reflect(y, h));
                for y in lo..y1 as isize + b {
                    for ix in 0..pitch {
                        let x = ix as isize - b;
                        let i = (y - lo) as usize * pitch + ix;
                        let mut sum;
                        if y == lo || ix == 0 || ix % 64 == 0 {
                            sum = [0.; N];
                            for k in -a..=a {
                                let p = sample(x + k, y + k);
                                for n in 0..N {
                                    sum[n] += p[n];
                                }
                            }
                        } else {
                            sum = rows[i - pitch - 1];
                            let enter = sample(x + a, y + a);
                            let leave = sample(x - a - 1, y - a - 1);
                            for n in 0..N {
                                sum[n] += enter[n];
                                sum[n] -= leave[n];
                            }
                        }
                        rows[i] = sum;
                    }
                }
                let at = |x: isize, y: isize| rows[(y - lo) as usize * pitch + (x + b) as usize];
                let mut prev = vec![[0.; N]; w];
                let mut current = prev.clone();
                for y in (y0..y1).rev() {
                    for x in 0..w {
                        let (sx, sy) = (x as isize, y as isize);
                        let mut sum;
                        if y == y1 - 1 || x == 0 || x % 64 == 0 {
                            sum = [0.; N];
                            for k in -b..=b {
                                let p = at(sx + k, sy - k);
                                for n in 0..N {
                                    sum[n] += p[n];
                                }
                            }
                        } else {
                            sum = prev[x - 1];
                            let enter = at(sx + b, sy - b);
                            let leave = at(sx - b - 1, sy + b + 1);
                            for n in 0..N {
                                sum[n] += enter[n];
                                sum[n] -= leave[n];
                            }
                        }
                        current[x] = sum;
                        dst[(y - y0) * w + x] = fit(sum, x, y);
                    }
                    std::mem::swap(&mut prev, &mut current);
                }
            });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotated_sums_match_direct_reflected_windows_across_bands() {
        for (w, h) in [(2, 2), (3, 5), (19, 137), (31, 33), (32, 33), (137, 133)] {
            let size = Size::new(w, h).unwrap();
            for (a, b) in [(2, 0), (0, 2), (3, 1), (1, 3), (3, 3)] {
                let value = |x, y| [(x * 17 + y * 31) as f64, ((x + y) % 2) as f64];
                let sums = Window {
                    rx: a,
                    ry: b,
                    diagonal: true,
                }
                .reduce(size, value, |s, _, _| s);
                for y in 0..h {
                    for x in 0..w {
                        let mut expected = [0.; 2];
                        for v in -(b as isize)..=b as isize {
                            for u in -(a as isize)..=a as isize {
                                let p = value(
                                    reflect(x as isize + u + v, w),
                                    reflect(y as isize + u - v, h),
                                );
                                for n in 0..2 {
                                    expected[n] += p[n];
                                }
                            }
                        }
                        assert_eq!(sums[y * w + x], expected, "{w}x{h} {a}/{b} {x},{y}");
                    }
                }
            }
        }
    }
}
