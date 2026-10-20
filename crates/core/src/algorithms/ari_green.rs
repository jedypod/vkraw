//! Shared eleven-iteration adaptive green reconstruction.
//! Monno, Kiku, Tanaka & Okutomi, ICIP 2015, DOI 10.1109/ICIP.2015.7351528.
//! Ported from Jed Smith's demosaic-rs ari.rs with Bayer-preserving borders.
//! Wider guided-filter statistics prevent cancellation in near-singular fits.
use super::{
    mlri_filter::{Laplacian, laplacian},
    ri_filter::window_reduce,
};
use crate::image::{BayerImage, Interpolation, Plane, Size};
use rayon::prelude::*;
const SCALE: f64 = 255.;
const RMS_FLOOR: f64 = 1e-3 / SCALE;
const WEIGHT_SUM_GUARD: f64 = 1e-4 * SCALE;
const CRITERION_GUARD: f64 = 1e-10 / (SCALE * SCALE * SCALE);
const COMBINE_GUARD: f64 = 1e-32 * SCALE * SCALE * SCALE;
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
) -> anyhow::Result<(Plane, Vec<f32>)> {
    let dir = Direction::new(mosaic, step);
    let masks = Masks::new(&dir);
    let gauss = gaussian_5x5();
    let mut state = dir.initial();
    let mut selected = state.green.clone();
    let mut best = vec![f32::INFINITY; selected.data().len()];
    let width = mosaic.size().width;
    for k in 0..itnum {
        crate::cancel::check()?;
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
    Ok((selected, best))
}

/// Steps (i)–(iii): the full green plane.
pub(super) fn green(
    mosaic: &BayerImage<Interpolation>,
    itnum: usize,
    eps: f64,
) -> anyhow::Result<Plane> {
    let runs = [
        (Filter::Ri, (1, 0)),
        (Filter::Ri, (0, 1)),
        (Filter::Mlri, (1, 0)),
        (Filter::Mlri, (0, 1)),
    ]
    .into_iter()
    .map(|(filter, step)| process(mosaic, step, filter, itnum, eps))
    .collect::<anyhow::Result<Vec<_>>>()?;
    // Eq. 11–12: weights 1/c.
    Ok(Plane::from_fn(mosaic.size(), |x, y| {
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
    }))
}
