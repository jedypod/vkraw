//! Extended ARI: Monno et al., Sensors 2017, 17(12), 2787.
//! Chroma stages follow Jin, Guo & Morel, IPOL 2021, Algorithms 9/10,
//! implemented from the papers and checked against the authors' MATLAB ARI.
//! See docs/ARI.md for the floating-raw adaptations.
use super::{ari_green, ari_window::Window};
use crate::{
    backend::{DemosaicAlgorithm, Descriptor, DeviceKernel, DeviceLayout, Padding, Parameter},
    image::{BayerImage, BayerPattern, Interpolation, Plane, RgbImage},
};
use anyhow::Result;

pub struct Ari;
pub static ARI: Ari = Ari;
const EPS: f64 = 1e-4 / (255. * 255.);
const RMS_FLOOR: f64 = 1e-3 / 255.;
const WEIGHT_GUARD: f64 = 1e-4 * 255.;
const CRITERION_GUARD: f64 = 1e-10 / (255. * 255. * 255.);
const COMBINE_GUARD: f64 = 1e-32 * 255. * 255. * 255.;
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
        name: "chroma-itnum",
        default: 2.,
    },
];

impl DemosaicAlgorithm for Ari {
    fn name(&self) -> &'static str {
        "ari"
    }
    fn label(&self) -> &'static str {
        "ARI"
    }
    fn description(&self) -> &'static str {
        "Adaptive residual interpolation (extended 2017): per-pixel choice between RI and MLRI iterations."
    }
    fn parameters(&self) -> &'static [Parameter] {
        &PARAMETERS
    }
    fn descriptor(&self) -> Descriptor {
        // Chroma stages are sequential and use less scratch than green: two
        // cached RI guide moment sets, at most one MLRI set, six f64 model
        // fields and bounded band caches. ARI green reaches 234. Each chroma
        // stage has two refinements; diagonal windows reach rx+ry, with two
        // window reductions, a two-pixel Laplacian, residual neighbours and
        // criterion smoothing. Conservative composition: green 234 + diagonal
        // 26 + axial 19 = 279; 320 leaves headroom. No stage performs a
        // global reduction.
        Descriptor {
            halo: Some(320),
            scratch_bytes_per_pixel: 384,
            patterns: &BayerPattern::ALL,
            device: Some(DeviceLayout {
                // Four padded f32x4 buffers carry the 3-pixel row/column halo.
                kernel: DeviceKernel::Ari,
                bytes_per_pixel: 236,
                fixed_bytes: 65536,
                padding: Some(Padding {
                    border: 3,
                    bytes_per_pixel: 64,
                }),
            }),
            downsample: 1,
            linear: false,
        }
    }
    fn run_cpu(&self, input: &BayerImage<Interpolation>) -> Result<RgbImage<Interpolation>> {
        let green = ari_green::green(input, 11, EPS)?;
        let base = [0, 2].map(|c| {
            Plane::from_fn(input.size(), |x, y| {
                if input.pattern.channel(x, y) == c {
                    input.plane.get(x, y)
                } else {
                    0.
                }
            })
        });
        let diagonal = Stage::new(input, &green, true).run(&base)?;
        let [red, blue] = Stage::new(input, &green, false).run(&diagonal)?;
        RgbImage::from_planes([red, green, blue])
    }
}

struct Stage<'a> {
    input: &'a BayerImage<Interpolation>,
    guide: Plane,
    diagonal: bool,
    normalization: Option<Vec<f64>>,
}
impl<'a> Stage<'a> {
    fn new(input: &'a BayerImage<Interpolation>, green: &Plane, diagonal: bool) -> Self {
        let mask = Plane::from_fn(input.size(), |x, y| {
            if !diagonal || input.pattern.channel(x, y) != 1 {
                1.
            } else {
                0.
            }
        });
        let guide = Plane::from_fn(input.size(), |x, y| green.get(x, y) * mask.get(x, y));
        let normalization = diagonal.then(|| ari_green::smooth(&mask, &ari_green::gaussian_5x5()));
        Self {
            input,
            guide,
            diagonal,
            normalization,
        }
    }
    fn mask(&self, x: usize, y: usize) -> f64 {
        f64::from(!self.diagonal || self.input.pattern.channel(x, y) != 1)
    }
    fn target(&self, c: usize, x: usize, y: usize) -> bool {
        self.input.pattern.channel(x, y) == if self.diagonal { 2 - c } else { 1 }
    }
    fn slope_mask(&self, c: usize, x: usize, y: usize) -> f64 {
        let color = self.input.pattern.channel(x, y);
        f64::from(if self.diagonal {
            color == c
        } else {
            color != 1
        })
    }
    fn value_moments(&self, window: Window) -> Vec<[f64; 3]> {
        window.reduce(
            self.input.size(),
            |x, y| {
                let (m, g) = (self.mask(x, y), self.guide.get(x, y) as f64);
                [m, m * g, m * g * g]
            },
            |s, _, _| s,
        )
    }
    fn lap(p: &Plane, step: (isize, isize)) -> Plane {
        Plane::from_fn(p.size(), |x, y| {
            let w = p.window(x, y);
            2. * w.at(0, 0) - w.at(2 * step.0, 2 * step.1) - w.at(-2 * step.0, -2 * step.1)
        })
    }
    fn criterion(
        &self,
        state: &[Plane; 2],
        estimates: &[Plane; 2],
        step: (isize, isize),
    ) -> Vec<f32> {
        let error: [Plane; 2] = std::array::from_fn(|c| {
            Plane::from_fn(self.input.size(), |x, y| {
                (state[c].get(x, y) - estimates[c].get(x, y)) * self.mask(x, y) as f32
            })
        });
        let magnitude = Plane::from_fn(self.input.size(), |x, y| {
            error[0].get(x, y).abs() + error[1].get(x, y).abs()
        });
        let gradient = Plane::from_fn(self.input.size(), |x, y| {
            error
                .iter()
                .map(|p| {
                    let w = p.window(x, y);
                    (w.at(step.0, step.1) - w.at(-step.0, -step.1)).abs()
                })
                .sum()
        });
        let g = ari_green::gaussian_5x5();
        let m = ari_green::smooth(&magnitude, &g);
        let d = ari_green::smooth(&gradient, &g);
        m.into_iter()
            .zip(d)
            .enumerate()
            .map(|(i, (mut m, mut d))| {
                if let Some(n) = &self.normalization {
                    let mask = self.mask(i % self.input.size().width, i / self.input.size().width);
                    m = m / n[i].max(1e-30) * mask;
                    d = d / n[i].max(1e-30) * mask;
                }
                (m * m * d) as f32
            })
            .collect()
    }
    // Fit R and B together. Fixed-green value moments and Laplacian energy
    // are shared; only the changing target products need recomputation.
    fn estimates(
        &self,
        state: &[Plane; 2],
        window: Window,
        values: &[[f64; 3]],
        laps: Option<(&Plane, &[Plane; 2])>,
    ) -> [Plane; 2] {
        let size = self.input.size();
        let fixed = laps.map(|(lg, _)| {
            window.reduce(
                size,
                |x, y| {
                    let l = lg.get(x, y) as f64;
                    let (r, b) = (self.slope_mask(0, x, y), self.slope_mask(2, x, y));
                    [r, r * l * l, b, b * l * l]
                },
                |s, _, _| s,
            )
        });
        let models = window.reduce(
            size,
            |x, y| {
                let (m, g) = (self.mask(x, y), self.guide.get(x, y) as f64);
                let target = |c: usize| {
                    let p = state[c].get(x, y) as f64;
                    let slp = laps.map_or(0., |(lg, lp)| {
                        self.slope_mask(2 * c, x, y) * lg.get(x, y) as f64 * lp[c].get(x, y) as f64
                    });
                    [m * p, m * g * p, m * p * p, slp]
                };
                let (r, b) = (target(0), target(1));
                [r[0], r[1], r[2], r[3], b[0], b[1], b[2], b[3]]
            },
            |s, x, y| {
                let i = y * size.width + x;
                let [n, si, sii] = values[i];
                let n = n.max(1.);
                let mut model = [0.; 6];
                for c in 0..2 {
                    let [sp, sip, spp, slp] = [s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]];
                    let a = if let Some(f) = &fixed {
                        let nf = f[i][2 * c].max(1.);
                        (slp / nf) / (f[i][2 * c + 1] / nf + EPS)
                    } else {
                        (sip / n - (si / n) * (sp / n))
                            / ((sii / n - (si / n) * (si / n)).max(0.) + EPS)
                    };
                    let b = (sp - a * si) / n;
                    let cost = (sii * a * a + b * b * n + spp + 2. * a * b * si
                        - 2. * b * sp
                        - 2. * a * sip)
                        / n;
                    let d = 1. / cost.max(0.).sqrt().max(RMS_FLOOR);
                    model[3 * c..3 * c + 3].copy_from_slice(&[d, a * d, b * d]);
                }
                model
            },
        );
        let estimates = window.reduce(
            size,
            |x, y| models[y * size.width + x],
            |s, x, y| {
                std::array::from_fn::<_, 2, _>(|c| {
                    let total = s[3 * c] + WEIGHT_GUARD;
                    ((s[3 * c + 1] / total) * self.guide.get(x, y) as f64 + s[3 * c + 2] / total)
                        as f32
                })
            },
        );
        std::array::from_fn(|c| Plane::from_fn(size, |x, y| estimates[y * size.width + x][c]))
    }
    fn run(&self, base: &[Plane; 2]) -> Result<[Plane; 2]> {
        let size = self.input.size();
        // Both RI directions have identical radii; retain only the six guide
        // fields that they actually reuse. MLRI moments live for one iteration.
        let mut ri_cache = Some([2, 3].map(|r| {
            self.value_moments(Window {
                rx: r,
                ry: r,
                diagonal: self.diagonal,
            })
        }));
        let steps = if self.diagonal {
            [(1, 1), (1, -1)]
        } else {
            [(1, 0), (0, 1)]
        };
        let mut runs = Vec::with_capacity(4);
        for mlri in [false, true] {
            if mlri {
                // The two RI directions are complete. Their cached statistics
                // must not overlap the larger MLRI fit workspace.
                ri_cache.take();
            }
            for (direction, step) in steps.into_iter().enumerate() {
                let mut state: [Plane; 2] = std::array::from_fn(|c| {
                    Plane::from_fn(size, |x, y| {
                        if self.target(2 * c, x, y) {
                            let w = base[c].window(x, y);
                            (w.at(step.0, step.1) + w.at(-step.0, -step.1)) / 2.
                        } else {
                            base[c].get(x, y)
                        }
                    })
                });
                let mut selected = state.clone();
                let mut best = vec![f32::INFINITY; size.pixels()];
                let lg = mlri.then(|| Self::lap(&self.guide, step));
                for k in 0..2 {
                    crate::cancel::check()?;
                    let (a, b) = if mlri { (2 + k, k) } else { (2 + k, 2 + k) };
                    let (rx, ry) = if direction == 0 { (a, b) } else { (b, a) };
                    let window = Window {
                        rx,
                        ry,
                        diagonal: self.diagonal,
                    };
                    let mlri_values = mlri.then(|| self.value_moments(window));
                    let values = mlri_values
                        .as_deref()
                        .unwrap_or_else(|| ri_cache.as_ref().unwrap()[k].as_slice());
                    let lp = mlri.then(|| state.each_ref().map(|p| Self::lap(p, step)));
                    let laps = lg.as_ref().zip(lp.as_ref());
                    let estimates = self.estimates(&state, window, values, laps);
                    let criterion = self.criterion(&state, &estimates, step);
                    let next: [Plane; 2] = std::array::from_fn(|c| {
                        let residual = Plane::from_fn(size, |x, y| {
                            if self.mask(x, y) > 0. && !self.target(2 * c, x, y) {
                                base[c].get(x, y) - estimates[c].get(x, y)
                            } else {
                                0.
                            }
                        });
                        Plane::from_fn(size, |x, y| {
                            if self.target(2 * c, x, y) {
                                let w = residual.window(x, y);
                                estimates[c].get(x, y)
                                    + (w.at(step.0, step.1) + w.at(-step.0, -step.1)) / 2.
                            } else {
                                base[c].get(x, y)
                            }
                        })
                    });
                    for (i, b) in best.iter_mut().enumerate() {
                        if criterion[i] < *b {
                            *b = criterion[i];
                            for c in 0..2 {
                                selected[c].data_mut()[i] = next[c].data()[i];
                            }
                        }
                    }
                    state = next;
                }
                runs.push((selected, best));
            }
        }
        Ok(std::array::from_fn(|c| {
            Plane::from_fn(size, |x, y| {
                if !self.target(2 * c, x, y) {
                    return base[c].get(x, y);
                }
                let i = y * size.width + x;
                let (mut sum, mut total) = (0., 0.);
                for (planes, best) in &runs {
                    let w = 1. / (best[i] as f64 + CRITERION_GUARD);
                    sum += w * planes[c].get(x, y) as f64;
                    total += w;
                }
                (sum / (total + COMBINE_GUARD)) as f32
            })
        }))
    }
}
