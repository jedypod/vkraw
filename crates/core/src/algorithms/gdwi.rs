//! GDWI: Wang & Jeon (2015) green with Lu & Tan (2003) directional chroma.
//! Ported from Jed Smith's demosaic-rs (gdwi.rs, mdwi_gf.rs and dwi.rs).
use crate::{
    backend::{DemosaicAlgorithm, Descriptor, DeviceKernel, DeviceLayout},
    image::{BayerImage, BayerPattern, Interpolation, Plane, RgbImage, Window},
};
use anyhow::Result;

pub struct Gdwi;
pub static GDWI: Gdwi = Gdwi;
// Offsets below are in the papers' (row, column) convention.
type Direction = (bool, isize, isize);
pub(super) const AXIAL: [Direction; 4] =
    [(false, 1, 1), (false, -1, 1), (true, 1, 1), (true, 1, -1)];
const DIAGONAL: [Direction; 4] = [
    (false, 1, 1),
    (false, 1, -1),
    (false, -1, 1),
    (false, -1, -1),
];
pub(super) fn sample(w: Window<'_>, d: Direction, i: isize, j: isize) -> f32 {
    let (i, j) = if d.0 { (j, i) } else { (i, j) };
    w.at(j * d.2, i * d.1)
}
fn green_at(w: Window<'_>) -> f32 {
    let mut sum = 0.;
    let mut total = 0.;
    let mut add = |estimate, gradient: f32| {
        let weight = 1. / gradient;
        sum += weight * estimate;
        total += weight;
    };
    for d in AXIAL {
        let p = |i, j| sample(w, d, i, j);
        let estimate = p(-1, 0) + (p(0, 0) - p(-2, 0)) / 2.;
        let gradient = (p(-2, -1) - p(0, -1)).abs()
            + (p(-3, 0) - p(-1, 0)).abs()
            + (p(-2, 1) - p(0, 1)).abs()
            + (p(-3, -1) - p(-1, -1)).abs()
            + (p(-3, 1) - p(-1, 1)).abs()
            + (p(-2, 0) - p(0, 0)).abs()
            + 1e-6;
        add(estimate, gradient);
    }
    const OFFSETS: [(isize, isize); 8] = [
        (-4, 3),
        (-3, 2),
        (-2, 1),
        (-1, 0),
        (0, -1),
        (1, -2),
        (2, -3),
        (3, -4),
    ];
    const TAPS: [f32; 8] = [-1., 4., -11., 40., 40., -11., 4., -1.];
    for d in DIAGONAL {
        let p = |i, j| sample(w, d, i, j);
        let estimate = OFFSETS
            .iter()
            .zip(TAPS)
            .map(|(&(i, j), h)| h * p(i, j))
            .sum::<f32>()
            / 64.;
        let gradient = (p(-2, -1) - p(-1, 0)).abs()
            + (p(-1, 0) - p(0, 1)).abs()
            + (p(-1, -2) - p(0, -1)).abs()
            + (p(0, -1) - p(1, 0)).abs()
            + (p(-1, -1) - p(1, 1)).abs()
            + (p(-2, -2) - p(0, 0)).abs()
            + 1e-6;
        add(estimate, gradient);
    }
    sum / total
}
fn chroma_at(c: Window<'_>, g: Window<'_>, diagonal: bool) -> f32 {
    let mut sum = 0.;
    let mut total = 0.;
    for d in if diagonal { DIAGONAL } else { AXIAL } {
        let p = |i, j| sample(g, d, i, j);
        let (estimate, gradient) = if diagonal {
            (
                sample(c, d, -1, -1) + (p(0, 0) - p(-1, -1)),
                (p(-2, -2) - p(-1, -1)).abs()
                    + (p(-1, -1) - p(0, 0)).abs()
                    + (p(-1, -2) - p(0, -1)).abs() / 2.
                    + (p(-2, -1) - p(-1, 0)).abs() / 2.,
            )
        } else {
            (
                sample(c, d, -1, 0) + (p(0, 0) - p(-1, 0)),
                (p(0, 0) - p(-1, 0)).abs()
                    + (p(-1, 0) - p(-2, 0)).abs()
                    + (p(0, -1) - p(-1, -1)).abs() / 2.
                    + (p(-1, -1) - p(-2, -1)).abs() / 2.
                    + (p(0, 1) - p(-1, 1)).abs() / 2.
                    + (p(-1, 1) - p(-2, 1)).abs() / 2.,
            )
        };
        let weight = 1. / (1. + 255. * gradient);
        sum += weight * estimate;
        total += weight;
    }
    sum / total
}
pub(super) fn chroma(input: &BayerImage<Interpolation>, green: &Plane, channel: usize) -> Plane {
    let diagonal = Plane::from_fn(input.size(), |x, y| match input.pattern.channel(x, y) {
        c if c == channel => input.plane.get(x, y),
        1 => 0.,
        _ => chroma_at(input.plane.window(x, y), green.window(x, y), true),
    });
    Plane::from_fn(input.size(), |x, y| {
        if input.pattern.channel(x, y) == 1 {
            chroma_at(diagonal.window(x, y), green.window(x, y), false)
        } else {
            diagonal.get(x, y)
        }
    })
}
impl DemosaicAlgorithm for Gdwi {
    fn name(&self) -> &'static str {
        "gdwi"
    }
    fn label(&self) -> &'static str {
        "GDWI"
    }
    fn description(&self) -> &'static str {
        "Eight-direction gradient-weighted green, including diagonals, with Lu–Tan red/blue."
    }
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            halo: Some(7),
            scratch_bytes_per_pixel: 8,
            patterns: &BayerPattern::ALL,
            device: Some(DeviceLayout {
                // Bayer, five planes and the RGB readback.
                kernel: DeviceKernel::Gdwi,
                bytes_per_pixel: 36,
                fixed_bytes: 16,
                padding: None,
            }),
            downsample: 1,
            linear: false,
        }
    }
    fn run_cpu(&self, input: &BayerImage<Interpolation>) -> Result<RgbImage<Interpolation>> {
        let green = Plane::from_fn(input.size(), |x, y| {
            if input.pattern.channel(x, y) == 1 {
                input.plane.get(x, y)
            } else {
                green_at(input.plane.window(x, y))
            }
        });
        let red = chroma(input, &green, 0);
        let blue = chroma(input, &green, 2);
        RgbImage::from_planes([red, green, blue])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Size;
    #[test]
    fn samples_and_flat_fields_including_small_odd_borders() {
        for pattern in BayerPattern::ALL {
            for (w, h) in [(2, 2), (3, 5), (8, 7), (21, 19)] {
                let size = Size::new(w, h).unwrap();
                for flat in [true, false] {
                    let plane = Plane::from_fn(size, |x, y| {
                        if flat {
                            [0.2, 0.5, 0.8][pattern.channel(x, y)]
                        } else {
                            ((x * 17 + y * 31) % 97) as f32 / 63. - 0.3
                        }
                    });
                    let input = BayerImage::new(plane, pattern).unwrap();
                    let out = GDWI.run_cpu(&input).unwrap();
                    out.ensure_finite().unwrap();
                    for y in 0..h {
                        for x in 0..w {
                            let c = pattern.channel(x, y);
                            assert_eq!(out.get(x, y)[c], input.plane.get(x, y));
                            if flat {
                                for (a, b) in out.get(x, y).into_iter().zip([0.2, 0.5, 0.8]) {
                                    assert!((a - b).abs() < 2e-6);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn affine_ramp_interior() {
        for pattern in BayerPattern::ALL {
            let size = Size::new(27, 25).unwrap();
            let value = |x: usize, y: usize, c: usize| {
                0.01 * x as f32 + 0.003 * y as f32 + [0.1, 0.2, 0.3][c]
            };
            let input = BayerImage::new(
                Plane::from_fn(size, |x, y| value(x, y, pattern.channel(x, y))),
                pattern,
            )
            .unwrap();
            let out = GDWI.run_cpu(&input).unwrap();
            for y in 7..18 {
                for x in 7..20 {
                    for (c, v) in out.get(x, y).into_iter().enumerate() {
                        assert!((v - value(x, y, c)).abs() < 2e-6);
                    }
                }
            }
        }
    }
}
