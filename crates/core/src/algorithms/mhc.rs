//! Malvar, He & Cutler, ICASSP 2004, Fig. 2 (DOI 10.1109/ICASSP.2004.1326587).
//! Fixed alpha=1/2, beta=5/8, gamma=3/4; Bayer-preserving reflected borders.
use crate::{
    backend::{DemosaicAlgorithm, Requirements},
    image::{BayerImage, BayerPattern, Interpolation, Plane, RgbImage},
};
use anyhow::Result;
use rayon::prelude::*;
pub struct Mhc;
pub static MHC: Mhc = Mhc;
impl DemosaicAlgorithm for Mhc {
    fn name(&self) -> &'static str {
        "mhc"
    }
    fn requirements(&self) -> Requirements {
        Requirements {
            radius: 2,
            local: true,
            scratch_bytes_per_pixel: 0,
            patterns: &BayerPattern::ALL,
        }
    }
    fn run_cpu(&self, input: &BayerImage<Interpolation>) -> Result<RgbImage<Interpolation>> {
        let size = input.size();
        let [mut red, mut green, mut blue] = std::array::from_fn(|_| {
            Plane::new(size, vec![0.; size.pixels()]).expect("RGB dimensions")
        });
        let width = size.width;
        red.data_mut()
            .par_chunks_mut(width)
            .zip(green.data_mut().par_chunks_mut(width))
            .zip(blue.data_mut().par_chunks_mut(width))
            .enumerate()
            .for_each(|(y, ((r, g), b))| {
                for x in 0..width {
                    let center = y * width + x;
                    // Interior taps use direct offsets; only the two-pixel border reflects.
                    let interior = x >= 2 && x + 2 < width && y >= 2 && y + 2 < size.height;
                    let w = input.plane.window(x, y);
                    let at = |dx: isize, dy: isize| {
                        if interior {
                            input.samples()[(center as isize + dy * width as isize + dx) as usize]
                        } else {
                            w.at(dx, dy)
                        }
                    };
                    let here = at(0, 0);
                    let h = at(-1, 0) + at(1, 0);
                    let v = at(0, -1) + at(0, 1);
                    let diagonal = at(-1, -1) + at(1, -1) + at(-1, 1) + at(1, 1);
                    let far_h = at(-2, 0) + at(2, 0);
                    let far_v = at(0, -2) + at(0, 2);
                    let color = input.pattern.channel(x, y);
                    let rgb = if color == 1 {
                        let common = 5. * here - diagonal;
                        let row = (common - far_h + 0.5 * far_v + 4. * h) * 0.125;
                        let column = (common - far_v + 0.5 * far_h + 4. * v) * 0.125;
                        if input.pattern.channel(x + 1, y) == 0 {
                            [row, here, column]
                        } else {
                            [column, here, row]
                        }
                    } else {
                        let delta = here - (far_h + far_v) * 0.25;
                        let green = (h + v) * 0.25 + 0.5 * delta;
                        let other = diagonal * 0.25 + 0.75 * delta;
                        if color == 0 {
                            [here, green, other]
                        } else {
                            [other, green, here]
                        }
                    };
                    [r[x], g[x], b[x]] = rgb;
                }
            });
        RgbImage::from_planes([red, green, blue])
    }
}
