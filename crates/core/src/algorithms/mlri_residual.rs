//! Residual-interpolation/GBTF stages, ported from Jed Smith's demosaic-rs residual.rs.
use super::mlri_filter::{Laplacian, box_sum};
use crate::image::{CfaImage, CfaPattern, Interpolation, Plane, Size, Window};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Direction {
    Horizontal,
    Vertical,
}

impl Direction {
    pub(super) const BOTH: [Direction; 2] = [Direction::Horizontal, Direction::Vertical];

    /// The unit step along the direction.
    pub(super) fn step(self) -> (isize, isize) {
        match self {
            Direction::Horizontal => (1, 0),
            Direction::Vertical => (0, 1),
        }
    }

    /// MLRI's sparse Laplacian along the direction.
    pub(super) fn laplacian(self) -> Laplacian {
        match self {
            Direction::Horizontal => Laplacian::Horizontal,
            Direction::Vertical => Laplacian::Vertical,
        }
    }
}

/// The photosites a guided filter fits: those of `channel` or, with `line` a
/// direction's step, the greens whose line along it carries `channel`.
#[derive(Clone, Copy)]
pub(super) struct Mask {
    pattern: CfaPattern,
    channel: usize,
    line: Option<(isize, isize)>,
}
impl Mask {
    pub(super) fn contains(self, x: usize, y: usize) -> bool {
        match self.line {
            None => self.pattern.channel(x, y) == self.channel,
            Some((sx, sy)) => {
                self.pattern.channel(x, y) == 1
                    && self.pattern.channel(x + sx as usize, y + sy as usize) == self.channel
            }
        }
    }
    /// 1 inside and 0 outside: the factor the filters weight samples by.
    pub(super) fn get(self, x: usize, y: usize) -> f32 {
        if self.contains(x, y) { 1.0 } else { 0.0 }
    }
}

/// `value` inside `mask`, 0 elsewhere.
fn masked(size: Size, mask: Mask, value: impl Fn(usize, usize) -> f32 + Sync) -> Plane {
    Plane::from_fn(size, |x, y| {
        if mask.contains(x, y) {
            value(x, y)
        } else {
            0.0
        }
    })
}

/// A guided filter for sparse samples: `(guide, samples, mask, direction)` →
/// the tentative estimate everywhere. `samples` is 0 outside `mask`.
pub(super) type DirectionalFilter<'a> =
    &'a (dyn Fn(&Plane, &Plane, Mask, Direction) -> Plane + Sync);

/// The colour differences `G − k·R` (`G − k·B`) along one direction at every
/// pixel, from directional residual interpolation: the estimated green minus
/// `k` times the red or blue photosite, or the green photosite minus `k` times
/// the estimated red or blue of its line. `k` is 1 everywhere but in `edri`.
///
/// Each estimate (RI eq. 1–4; MLRI 2016 eq. 11–14, Fig. 5): a guide
/// interpolated linearly along the line (green kept at greens; red or blue
/// kept at its photosites and interpolated at its line's greens), the filter
/// fitted to the samples (the tentative estimate), and the residuals at the two
/// neighbours along the line, which are samples of the missing colour,
/// averaged and added back.
pub(super) fn directional_differences(
    mosaic: &CfaImage<Interpolation>,
    direction: Direction,
    k: f32,
    filter: DirectionalFilter,
) -> Plane {
    let size = mosaic.size();
    let (sx, sy) = direction.step();
    let color = |x: usize, y: usize| mosaic.pattern.channel(x, y);
    // The colour (red or blue) of the line through (x, y) along the direction.
    let line_color = |x: usize, y: usize| match color(x, y) {
        1 => color(x + sx as usize, y + sy as usize),
        c => c,
    };
    // The photosites interpolated linearly along the line.
    let along = |x: usize, y: usize| {
        let m = mosaic.plane.window(x, y);
        (m.at(-sx, -sy) + m.at(sx, sy)) / 2.0
    };
    // The green guide: green photosites kept, the others interpolated.
    let guide_g = Plane::from_fn(size, |x, y| {
        if color(x, y) == 1 {
            mosaic.plane.get(x, y)
        } else {
            along(x, y)
        }
    });
    let sample = |x: usize, y: usize| mosaic.plane.get(x, y);

    // For each of red and blue: the tentative estimates of that colour (at the
    // greens of its lines) and of green (at its photosites), and the residuals
    // at the samples.
    let estimates = |c: usize| {
        let mask_c = Mask {
            pattern: mosaic.pattern,
            channel: c,
            line: None,
        };
        let mask_g = Mask {
            line: Some((sx, sy)),
            ..mask_c
        };
        let samples_c = masked(size, mask_c, sample);
        let samples_g = masked(size, mask_g, sample);
        // The guide for green: this colour kept, interpolated at its line's greens.
        let guide_c = Plane::from_fn(size, |x, y| {
            if mask_c.contains(x, y) {
                sample(x, y)
            } else if mask_g.contains(x, y) {
                along(x, y)
            } else {
                0.0
            }
        });
        let tentative_c = filter(&guide_g, &samples_c, mask_c, direction);
        let tentative_g = filter(&guide_c, &samples_g, mask_g, direction);
        let residual_c = masked(size, mask_c, |x, y| sample(x, y) - tentative_c.get(x, y));
        let residual_g = masked(size, mask_g, |x, y| sample(x, y) - tentative_g.get(x, y));
        [tentative_c, tentative_g, residual_c, residual_g]
    };
    let red = estimates(0);
    let blue = estimates(2);

    Plane::from_fn(size, |x, y| {
        let [tentative_c, tentative_g, residual_c, residual_g] =
            if line_color(x, y) == 0 { &red } else { &blue };
        // The tentative estimate plus the residuals of the two neighbours
        // along the line, which are the samples of the missing colour.
        let estimate = |tentative: &Plane, residual: &Plane| {
            let r = residual.window(x, y);
            tentative.get(x, y) + (r.at(-sx, -sy) + r.at(sx, sy)) / 2.0
        };
        if color(x, y) == 1 {
            mosaic.plane.get(x, y) - k * estimate(tentative_c, residual_c)
        } else {
            estimate(tentative_g, residual_g) - k * mosaic.plane.get(x, y)
        }
    })
}

/// The five taps of a unit-sigma Gaussian at distances 0..4, normalised:
/// the one-sided averages of [`gbtf_green`].
pub(super) fn gaussian_taps() -> [f64; 5] {
    let mut taps = std::array::from_fn(|k| (-((k * k) as f64) / 2.).exp());
    let sum: f64 = taps.iter().sum();
    taps.iter_mut().for_each(|v| *v /= sum);
    taps
}

/// GBTF's steps (ii)–(iii) (Pekkucuksen & Altunbasak 2010, eq. 5–8) for any
/// box size: green at red and blue photosites from the horizontal and vertical
/// differences `dif_h`, `dif_v` (`G − R`, `G − B`).
///
/// Four one-sided weights `1 / (S² + weight_eps)`, where S sums the gradients
/// `|d(−1) − d(+1)|` of the difference along its direction over a
/// (2·`box_radius`+1)² box centred `box_radius` pixels to the W, E, N or S
/// (GBTF and RI: 5x5 boxes two pixels off, [`ri::combine`](super::ri::combine);
/// MLRI 2016: 3x3 boxes one pixel off, its eq. 17). Each side's differences at
/// distances 0..4 are averaged with `taps`; the four are combined with the
/// weights and added to the photosite.
pub(super) fn gbtf_green(
    mosaic: &CfaImage<Interpolation>,
    dif_h: &Plane,
    dif_v: &Plane,
    taps: [f64; 5],
    box_radius: usize,
    weight_eps: f64,
) -> Plane {
    let (width, height) = (mosaic.size().width, mosaic.size().height);
    let gradient_sum = |dif: &Plane, (sx, sy): (isize, isize)| {
        let gradient = Plane::from_fn(Size { width, height }, |x, y| {
            let d = dif.window(x, y);
            (d.at(-sx, -sy) - d.at(sx, sy)).abs()
        });
        box_sum(&gradient, box_radius)
    };
    let sum_h = gradient_sum(dif_h, Direction::Horizontal.step());
    let sum_v = gradient_sum(dif_v, Direction::Vertical.step());
    let o = box_radius as isize;

    Plane::from_fn(Size { width, height }, |x, y| {
        if mosaic.pattern.channel(x, y) == 1 {
            return mosaic.plane.get(x, y);
        }
        let (sh, sv) = (sum_h.window(x, y), sum_v.window(x, y));
        let (dh, dv) = (dif_h.window(x, y), dif_v.window(x, y));
        // (weight, smoothed difference) towards W, E, N, S.
        // Towards the unit step (ux, uy).
        let side = |sum: f32, dif: Window<'_>, (ux, uy): (isize, isize)| {
            let w = 1.0 / ((sum as f64).powi(2) + weight_eps);
            let d: f64 = taps
                .iter()
                .enumerate()
                .map(|(k, t)| t * dif.at(ux * k as isize, uy * k as isize) as f64)
                .sum();
            (w, d)
        };
        let sides = [
            side(sh.at(-o, 0), dh, (-1, 0)),
            side(sh.at(o, 0), dh, (1, 0)),
            side(sv.at(0, -o), dv, (0, -1)),
            side(sv.at(0, o), dv, (0, 1)),
        ];
        let weights: f64 = sides.iter().map(|s| s.0).sum();
        let dif = sides.iter().map(|s| s.0 * s.1).sum::<f64>() / weights;
        mosaic.plane.get(x, y) + dif as f32
    })
}

/// Red or blue everywhere (RI and MLRI's last stage, `red_interpolation.m`):
/// `filter(green, samples, mask)` fitted to the photosites of `channel`, plus
/// the residuals interpolated bilinearly. Photosites keep their value.
pub(super) fn red_blue(
    mosaic: &CfaImage<Interpolation>,
    green: &Plane,
    channel: usize,
    filter: &dyn Fn(&Plane, &Plane, Mask) -> Plane,
) -> Plane {
    let size = mosaic.size();
    let mask = Mask {
        pattern: mosaic.pattern,
        channel,
        line: None,
    };
    let samples = masked(size, mask, |x, y| mosaic.plane.get(x, y));
    let tentative = filter(green, &samples, mask);
    let residual = masked(size, mask, |x, y| {
        mosaic.plane.get(x, y) - tentative.get(x, y)
    });
    Plane::from_fn(size, |x, y| {
        if mask.contains(x, y) {
            return mosaic.plane.get(x, y);
        }
        // Bilinear: only this colour's photosites have a residual, so this
        // averages the two or four nearest ones.
        let d = residual.window(x, y);
        tentative.get(x, y)
            + (d.at(-1, -1) + d.at(1, -1) + d.at(-1, 1) + d.at(1, 1)) / 4.0
            + (d.at(-1, 0) + d.at(1, 0) + d.at(0, -1) + d.at(0, 1)) / 2.0
    })
}
