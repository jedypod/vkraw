//! Monno, Kiku, Tanaka & Okutomi, ICIP 2015, DOI 10.1109/ICIP.2015.7351528.
//! Ported from Jed Smith's demosaic-rs ari.rs (symmetric, float-raw defaults).
//! Eleven growing-window RI/MLRI iterations in both axes, Gaussian-smoothed
//! per-pixel selection, inverse-criterion blend and Keys cubic chroma residuals.
//! Correct the authors' vertical red-mask typo; epsilon=1e-4/255² stabilizes
//! floating raw input. This is the ICIP 2015 variant, not Sensors 2017 ARI2.
use super::{
    mlri_filter::{Laplacian, laplacian},
    ri_filter::window_reduce,
};
use crate::{
    backend::{DemosaicAlgorithm, Parameter, Requirements},
    image::{BayerImage, BayerPattern, Interpolation, Plane, RgbImage, Size},
};
use anyhow::Result;
use rayon::prelude::*;
pub struct Ari;
pub static ARI: Ari = Ari;
const PARAMETERS: [Parameter; 3] = [
    Parameter {
        name: "itnum",
        default: 11.,
    },
    Parameter {
        name: "eps",
        default: 1e-4,
    },
    Parameter {
        name: "radius",
        default: 5.,
    },
];
const SCALE: f64 = 255.;
const RMS_FLOOR: f64 = 1e-3 / SCALE;
const WEIGHT_SUM_GUARD: f64 = 1e-4 * SCALE;
const CRITERION_GUARD: f64 = 1e-10 / (SCALE * SCALE * SCALE);
const COMBINE_GUARD: f64 = 1e-32 * SCALE * SCALE * SCALE;
impl DemosaicAlgorithm for Ari {
    fn name(&self) -> &'static str {
        "ari"
    }
    fn parameters(&self) -> &'static [Parameter] {
        &PARAMETERS
    }
    fn requirements(&self) -> Requirements {
        Requirements {
            radius: 256,
            local: false,
            scratch_bytes_per_pixel: 384,
            patterns: &BayerPattern::ALL,
        }
    }
    fn run_cpu(&self, input: &BayerImage<Interpolation>) -> Result<RgbImage<Interpolation>> {
        let eps = 1e-4 / (SCALE * SCALE);
        let green = green(input, 11, eps);
        let red = red_blue(input, &green, 0, 5, eps);
        let blue = red_blue(input, &green, 2, 5, eps);
        RgbImage::from_planes([red, green, blue])
    }
    fn tiling_radius(&self) -> Option<usize> {
        // Eleven MLRI refinements: 1 + sum(2*(4+k)+2+1) = 232.
        // Last criterion reaches 234; chroma adds 2+2*5+3 = 15.
        // All selection and blending is per-pixel; 256 conservatively covers
        // the complete dependency chain despite the historical nonlocal flag.
        Some(256)
    }
}
struct State {
    green: Plane,
    chroma: Plane,
}
struct Direction<'a> {
    mosaic: &'a BayerImage<Interpolation>,
    step: (isize, isize),
    red_lines: Plane,
    blue_lines: Plane,
}
impl<'a> Direction<'a> {
    fn new(mosaic: &'a BayerImage<Interpolation>, step: (isize, isize)) -> Self {
        let lines = |c| {
            Plane::from_fn(mosaic.size(), |x, y| {
                let color = mosaic.pattern.channel(x, y);
                let line = if color == 1 {
                    mosaic
                        .pattern
                        .channel(x + step.0 as usize, y + step.1 as usize)
                } else {
                    color
                };
                if line == c { 1. } else { 0. }
            })
        };
        Self {
            mosaic,
            step,
            red_lines: lines(0),
            blue_lines: lines(2),
        }
    }
    fn is_green(&self, x: usize, y: usize) -> bool {
        self.mosaic.pattern.channel(x, y) == 1
    }
    fn initial(&self) -> State {
        let plane = |green| {
            Plane::from_fn(self.mosaic.size(), |x, y| {
                let w = self.mosaic.plane.window(x, y);
                if self.is_green(x, y) == green {
                    w.at(0, 0)
                } else {
                    (w.at(-self.step.0, -self.step.1) + w.at(self.step.0, self.step.1)) / 2.
                }
            })
        };
        State {
            green: plane(true),
            chroma: plane(false),
        }
    }
    fn refine_with(&self, green: &Plane, chroma: &Plane) -> State {
        let refine = |estimate: &Plane, is_green| {
            let residual = Plane::from_fn(self.mosaic.size(), |x, y| {
                if self.is_green(x, y) == is_green {
                    self.mosaic.plane.get(x, y) - estimate.get(x, y)
                } else {
                    0.
                }
            });
            Plane::from_fn(self.mosaic.size(), |x, y| {
                if self.is_green(x, y) == is_green {
                    self.mosaic.plane.get(x, y)
                } else {
                    let r = residual.window(x, y);
                    estimate.get(x, y)
                        + (r.at(-self.step.0, -self.step.1) + r.at(self.step.0, self.step.1)) / 2.
                }
            })
        };
        State {
            green: refine(green, true),
            chroma: refine(chroma, false),
        }
    }
}
fn sparse_laplacian(p: &Plane) -> Plane {
    laplacian(p, Laplacian::Cross)
}
struct Slope<'a> {
    guide: &'a Plane,
    input: &'a Plane,
    mask: &'a Plane,
}

/// The guided filter of ARI's code: per window of `2·rx + 1` columns by
/// `2·ry + 1` rows, `p ≈ a·I + b` with the slope from `slope` and
/// `b = mean(p) − a·mean(I)` over the pixels where `mask` is 1; each pixel then
/// averages the models of the windows containing it, weighted by
/// 1 / max(rms residual of the window, floor).
fn weighted_filter(
    guide: &Plane,
    input: &Plane,
    mask: &Plane,
    slope: Slope,
    rx: usize,
    ry: usize,
    eps: f64,
) -> Plane {
    let width = guide.size().width;
    let model = |n: f64, si: f64, sp: f64, sii: f64, sip: f64, spp: f64, a: f64| -> [f64; 3] {
        let b = (sp - a * si) / n;
        let cost =
            (sii * a * a + b * b * n + spp + 2.0 * a * b * si - 2.0 * b * sp - 2.0 * a * sip) / n;
        let d = 1.0 / cost.max(0.0).sqrt().max(RMS_FLOOR);
        [d, a * d, b * d]
    };
    let size = guide.size();
    let products = |x, y| {
        let (m, i, p) = (
            mask.get(x, y) as f64,
            guide.get(x, y) as f64,
            input.get(x, y) as f64,
        );
        let (f, li, lp) = (
            slope.mask.get(x, y) as f64,
            slope.guide.get(x, y) as f64,
            slope.input.get(x, y) as f64,
        );
        [
            m,
            m * i,
            m * p,
            m * i * i,
            m * i * p,
            m * p * p,
            f,
            f * li * lp,
            f * li * li,
        ]
    };
    let models = window_reduce(
        size,
        rx,
        ry,
        products,
        |[n, si, sp, sii, sip, spp, nf, slp, sll], _, _| {
            let n = n.max(1.);
            let a = (slp / nf.max(1.)) / (sll / nf.max(1.) + eps);
            model(n, si, sp, sii, sip, spp, a)
        },
    );
    let values = window_reduce(
        size,
        rx,
        ry,
        |x, y| models[y * width + x],
        |[d, ad, bd], x, y| {
            let total = d + WEIGHT_SUM_GUARD;
            ((ad / total) * guide.get(x, y) as f64 + bd / total) as f32
        },
    );
    Plane::new(size, values).expect("ARI filter dimensions")
}

/// Fit both reciprocal models from one set of moments. The red and green
/// guides share the covariance, and the residual cost shares six value sums.
#[allow(clippy::too_many_arguments)]
fn paired_filter(
    state: &State,
    lines: &Plane,
    greens: &Plane,
    photosites: &Plane,
    laps: Option<&(Plane, Plane)>,
    rx: usize,
    ry: usize,
    eps: f64,
) -> (Plane, Plane) {
    let size = state.green.size();
    let models = window_reduce(
        size,
        rx,
        ry,
        |x, y| {
            let (m, c, g) = (
                lines.get(x, y) as f64,
                state.chroma.get(x, y) as f64,
                state.green.get(x, y) as f64,
            );
            let (fg, fc, lg, lc) = if let Some((lg, lc)) = laps {
                (
                    greens.get(x, y) as f64,
                    photosites.get(x, y) as f64,
                    lg.get(x, y) as f64,
                    lc.get(x, y) as f64,
                )
            } else {
                (0., 0., 0., 0.)
            };
            [
                m,
                m * c,
                m * g,
                m * c * c,
                m * c * g,
                m * g * g,
                fg,
                fg * lc * lg,
                fg * lc * lc,
                fc,
                fc * lg * lc,
                fc * lg * lg,
            ]
        },
        |[n, sc, sg, scc, scg, sgg, ng, lgc, lcc, nc, lcg, lgg], _, _| {
            let n = n.max(1.);
            let cov = scg / n - (sc / n) * (sg / n);
            let (ag, ac) = if laps.is_some() {
                (
                    (lgc / ng.max(1.)) / (lcc / ng.max(1.) + eps),
                    (lcg / nc.max(1.)) / (lgg / nc.max(1.) + eps),
                )
            } else {
                (
                    cov / ((scc / n - (sc / n).powi(2)).max(0.) + eps),
                    cov / ((sgg / n - (sg / n).powi(2)).max(0.) + eps),
                )
            };
            let model = |a: f64, si: f64, sp: f64, sii: f64, spp: f64| {
                let b = (sp - a * si) / n;
                let cost =
                    (sii * a * a + b * b * n + spp + 2. * a * b * si - 2. * b * sp - 2. * a * scg)
                        / n;
                let d = 1. / cost.max(0.).sqrt().max(RMS_FLOOR);
                [d, a * d, b * d]
            };
            let g = model(ag, sc, sg, scc, sgg);
            let c = model(ac, sg, sc, sgg, scc);
            [g[0], g[1], g[2], c[0], c[1], c[2]]
        },
    );
    let output = window_reduce(
        size,
        rx,
        ry,
        |x, y| models[y * size.width + x],
        |[dg, ag, bg, dc, ac, bc], x, y| {
            [
                ((ag / (dg + WEIGHT_SUM_GUARD)) * state.chroma.get(x, y) as f64
                    + bg / (dg + WEIGHT_SUM_GUARD)) as f32,
                ((ac / (dc + WEIGHT_SUM_GUARD)) * state.green.get(x, y) as f64
                    + bc / (dc + WEIGHT_SUM_GUARD)) as f32,
            ]
        },
    );
    (
        Plane::new(size, output.iter().map(|v| v[0]).collect()).expect("green dimensions"),
        Plane::new(size, output.iter().map(|v| v[1]).collect()).expect("chroma dimensions"),
    )
}

/// The two guided filters ARI iterates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Filter {
    Ri,
    Mlri,
}

impl Filter {
    /// The window radii (along the line, across it) at iteration k (from 0).
    fn radii(self, k: usize) -> (usize, usize) {
        match self {
            Filter::Ri => (2 + k, 1 + k),
            Filter::Mlri => (4 + k, k),
        }
    }
}

/// The masks one direction's filters fit over.
struct Masks {
    /// Per line colour (red, blue): the line, its greens, its red or blue photosites.
    lines: [[Plane; 3]; 2],
}

impl Masks {
    fn new(dir: &Direction) -> Masks {
        let (width, height) = (dir.mosaic.size().width, dir.mosaic.size().height);
        let part = |lines: &Plane, green: bool| {
            Plane::from_fn(Size { width, height }, |x, y| {
                if lines.get(x, y) == 1.0 && dir.is_green(x, y) == green {
                    1.0
                } else {
                    0.0
                }
            })
        };
        let of = |lines: &Plane| [lines.clone(), part(lines, true), part(lines, false)];
        Masks {
            lines: [of(&dir.red_lines), of(&dir.blue_lines)],
        }
    }
}

/// Eq. 2–3: the tentative estimates (green, chroma) of one iteration, each
/// line colour fitted over its own lines.
fn estimates(
    dir: &Direction,
    masks: &Masks,
    state: &State,
    filter: Filter,
    k: usize,
    eps: f64,
) -> (Plane, Plane) {
    let horizontal = dir.step.0 == 1;
    let (along, across) = filter.radii(k);
    let (rx, ry) = if horizontal {
        (along, across)
    } else {
        (across, along)
    };
    let laplacians = (filter == Filter::Mlri).then(|| {
        let kind = if horizontal {
            Laplacian::Horizontal
        } else {
            Laplacian::Vertical
        };
        (
            laplacian(&state.green, kind),
            laplacian(&state.chroma, kind),
        )
    });
    let per_line = |[lines, greens, photosites]: &[Plane; 3]| {
        paired_filter(
            state,
            lines,
            greens,
            photosites,
            laplacians.as_ref(),
            rx,
            ry,
            eps,
        )
    };
    let (red_g, red_c) = per_line(&masks.lines[0]);
    let (blue_g, blue_c) = per_line(&masks.lines[1]);
    let (width, height) = (state.green.size().width, state.green.size().height);
    let pick = |red: &Plane, blue: &Plane| {
        Plane::from_fn(Size { width, height }, |x, y| {
            if dir.red_lines.get(x, y) == 1.0 {
                red.get(x, y)
            } else {
                blue.get(x, y)
            }
        })
    };
    (pick(&red_g, &blue_g), pick(&red_c, &blue_c))
}

/// fspecial('gaussian', [5 5], 2): the smoothing of the criterion.
pub(super) fn gaussian_5x5() -> [[f64; 5]; 5] {
    let mut g = [[0.0; 5]; 5];
    let mut total = 0.0;
    for (j, row) in g.iter_mut().enumerate() {
        for (i, v) in row.iter_mut().enumerate() {
            let (x, y) = (i as f64 - 2.0, j as f64 - 2.0);
            *v = (-(x * x + y * y) / 8.0).exp();
            total += *v;
        }
    }
    g.map(|row| row.map(|v| v / total))
}

pub(super) fn smooth(plane: &Plane, g: &[[f64; 5]; 5]) -> Vec<f64> {
    let size = plane.size();
    // The 2-D Gaussian factors exactly. Retain f64 through both passes.
    let taps: [f64; 5] = std::array::from_fn(|i| g.iter().map(|row| row[i]).sum());
    let mut rows = vec![0.; size.pixels()];
    rows.par_chunks_mut(size.width)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                let w = plane.window(x, y);
                *v = taps
                    .iter()
                    .enumerate()
                    .map(|(k, t)| t * w.at(k as isize - 2, 0) as f64)
                    .sum();
            }
        });
    let mut out = vec![0.; size.pixels()];
    out.par_chunks_mut(size.width)
        .enumerate()
        .for_each(|(y, row)| {
            for (k, t) in taps.iter().enumerate() {
                let src =
                    crate::image::reflect(y as isize + k as isize - 2, size.height) * size.width;
                for (v, a) in row.iter_mut().zip(&rows[src..src + size.width]) {
                    *v += t * a;
                }
            }
        });
    out
}

/// §2.3 as the code computes it: the guided filter errors d = previous − tentative
/// of green and chroma, c = g(|dG| + |dC|)² · g(|δdG| + |δdC|), δ along the line,
/// g the 5x5 Gaussian.
fn criterion(
    dir: &Direction,
    state: &State,
    green: &Plane,
    chroma: &Plane,
    gauss: &[[f64; 5]; 5],
) -> Vec<f32> {
    let (width, height) = (green.size().width, green.size().height);
    let (sx, sy) = dir.step;
    let error = |prev: &Plane, est: &Plane| {
        Plane::from_fn(Size { width, height }, |x, y| {
            prev.get(x, y) - est.get(x, y)
        })
    };
    let (dg, dc) = (error(&state.green, green), error(&state.chroma, chroma));
    let magnitude = Plane::from_fn(Size { width, height }, |x, y| {
        dg.get(x, y).abs() + dc.get(x, y).abs()
    });
    let gradient = Plane::from_fn(Size { width, height }, |x, y| {
        let (g, c) = (dg.window(x, y), dc.window(x, y));
        (g.at(sx, sy) - g.at(-sx, -sy)).abs() + (c.at(sx, sy) - c.at(-sx, -sy)).abs()
    });
    let (m, d) = (smooth(&magnitude, gauss), smooth(&gradient, gauss));
    m.par_iter()
        .zip(&d)
        .map(|(m, d)| (m * m * d) as f32)
        .collect()
}

/// One of the four iterative processes: the green it selects at each red and
/// blue photosite, and the selected iteration's criterion.
fn process(
    mosaic: &BayerImage<Interpolation>,
    step: (isize, isize),
    filter: Filter,
    itnum: usize,
    eps: f64,
) -> (Plane, Vec<f32>) {
    let dir = Direction::new(mosaic, step);
    let masks = Masks::new(&dir);
    let gauss = gaussian_5x5();
    let mut state = dir.initial();
    let mut selected = state.green.clone();
    let mut best = vec![f32::INFINITY; selected.data().len()];
    let width = mosaic.size().width;
    for k in 0..itnum {
        let (green, chroma) = estimates(&dir, &masks, &state, filter, k, eps);
        let c = criterion(&dir, &state, &green, &chroma, &gauss);
        let next = dir.refine_with(&green, &chroma);
        // Eq. 10: keep the iteration with the smallest criterion.
        selected
            .data_mut()
            .par_iter_mut()
            .zip(best.par_iter_mut())
            .enumerate()
            .for_each(|(i, (s, b))| {
                if !dir.is_green(i % width, i / width) && c[i] < *b {
                    *s = next.green.data()[i];
                    *b = c[i];
                }
            });
        state = next;
    }
    (selected, best)
}

/// Steps (i)–(iii): the full green plane.
pub(super) fn green(mosaic: &BayerImage<Interpolation>, itnum: usize, eps: f64) -> Plane {
    let runs: Vec<(Plane, Vec<f32>)> = [
        (Filter::Ri, (1, 0)),
        (Filter::Ri, (0, 1)),
        (Filter::Mlri, (1, 0)),
        (Filter::Mlri, (0, 1)),
    ]
    .into_iter()
    .map(|(filter, step)| process(mosaic, step, filter, itnum, eps))
    .collect();
    // Eq. 11–12: weights 1/c.
    Plane::from_fn(mosaic.size(), |x, y| {
        if mosaic.pattern.channel(x, y) == 1 {
            return mosaic.plane.get(x, y);
        }
        let i = y * mosaic.size().width + x;
        let (mut sum, mut total) = (0.0f64, 0.0f64);
        for (g, c) in &runs {
            let w = 1.0 / (c[i] as f64 + CRITERION_GUARD);
            sum += w * g.data()[i] as f64;
            total += w;
        }
        (sum / (total + COMBINE_GUARD)) as f32
    })
}

/// Keys' cubic convolution kernel (a = −0.5), as `s.m`.
fn keys(x: f64) -> f64 {
    let (a, x) = (-0.5, x.abs());
    if x > 1.0 && x < 2.0 {
        a * x * x * x - 5.0 * a * x * x + 8.0 * a * x - 4.0 * a
    } else if x <= 1.0 {
        (a + 2.0) * x * x * x - (a + 3.0) * x * x + 1.0
    } else {
        0.0
    }
}

/// Red or blue everywhere (`red_interpolation.m`): MLRI's guided filter with
/// green as guide, fitted to the samples in a (2·radius+1)² window, plus the
/// residuals at the photosites upsampled with Keys' cubic kernel (the 7x7 `H`
/// of the code, separable taps s(1.5), s(1), s(0.5), 1, ...).
fn red_blue(
    mosaic: &BayerImage<Interpolation>,
    green: &Plane,
    channel: usize,
    radius: usize,
    eps: f64,
) -> Plane {
    let (width, height) = (mosaic.size().width, mosaic.size().height);
    let sampled = |x, y| mosaic.pattern.channel(x, y) == channel;
    let mask = Plane::from_fn(Size { width, height }, |x, y| {
        if sampled(x, y) { 1.0 } else { 0.0 }
    });
    let samples = Plane::from_fn(Size { width, height }, |x, y| {
        if sampled(x, y) {
            mosaic.plane.get(x, y)
        } else {
            0.0
        }
    });
    let lap_g = sparse_laplacian(&Plane::from_fn(Size { width, height }, |x, y| {
        mask.get(x, y) * green.get(x, y)
    }));
    let lap_s = sparse_laplacian(&samples);
    let slope = Slope {
        guide: &lap_g,
        input: &lap_s,
        mask: &mask,
    };
    let tentative = weighted_filter(green, &samples, &mask, slope, radius, radius, eps);
    let residual = Plane::from_fn(Size { width, height }, |x, y| {
        if sampled(x, y) {
            mosaic.plane.get(x, y) - tentative.get(x, y)
        } else {
            0.0
        }
    });
    let taps: [(isize, f64); 5] = [-3, -1, 0, 1, 3].map(|d: isize| (d, keys(d as f64 / 2.0)));
    Plane::from_fn(Size { width, height }, |x, y| {
        if sampled(x, y) {
            return mosaic.plane.get(x, y);
        }
        let r = residual.window(x, y);
        let mut sum = 0.0f64;
        for (dy, ky) in taps {
            for (dx, kx) in taps {
                sum += kx * ky * r.at(dx, dy) as f64;
            }
        }
        (tentative.get(x, y) as f64 + sum) as f32
    })
}
