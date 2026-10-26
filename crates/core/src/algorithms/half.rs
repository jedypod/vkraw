//! Half-resolution demosaic, after vkdt's `demosaic/halfsize.comp` (Bayer
//! branch): each 2x2 Bayer block becomes one RGB pixel holding its red and
//! blue samples and the mean of its two greens. No interpolation, so it runs
//! at memory speed and never invents detail; output is ceil(w/2) x ceil(h/2).
//! Like vkdt it works on scene-linear samples, so the interpolation transfer
//! is bypassed.
use crate::{
    backend::{DemosaicAlgorithm, Descriptor},
    image::{CfaImage, CfaKind, Interpolation, Plane, RgbImage, Size},
};
use anyhow::Result;
use rayon::prelude::*;

pub struct Half;
pub static HALF: Half = Half;
impl DemosaicAlgorithm for Half {
    fn name(&self) -> &'static str {
        "half"
    }
    fn label(&self) -> &'static str {
        "Half size"
    }
    fn description(&self) -> &'static str {
        "Half-resolution output: each 2×2 Bayer block becomes one pixel; the fastest method."
    }
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            // Whole frames only: the output is a quarter of the mosaic, so
            // tiling would never be needed to save memory.
            halo: None,
            scratch_bytes_per_pixel: 0,
            cfa: CfaKind::Bayer,
            device: None,
            downsample: 2,
            linear: true,
        }
    }
    fn run_cpu(&self, input: &CfaImage<Interpolation>) -> Result<RgbImage<Interpolation>> {
        let size = input.size();
        let out = Size::new(size.width.div_ceil(2), size.height.div_ceil(2))?;
        let pattern = input.pattern;
        // An odd last row or column reuses the same-colour sample two
        // photosites back, so every block has all four Bayer sites.
        let clamp = |v: usize, n: usize| if v < n { v } else { v - 2 };
        let mut planes = std::array::from_fn(|_| vec![0f32; out.pixels()]);
        let [red, green, blue] = &mut planes;
        red.par_chunks_mut(out.width)
            .zip(green.par_chunks_mut(out.width))
            .zip(blue.par_chunks_mut(out.width))
            .enumerate()
            .for_each(|(oy, ((r, g), b))| {
                for ox in 0..out.width {
                    let mut rgb = [0f32; 3];
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let x = clamp(2 * ox + dx, size.width);
                        let y = clamp(2 * oy + dy, size.height);
                        rgb[pattern.channel(x, y)] += input.plane.get(x, y);
                    }
                    r[ox] = rgb[0];
                    g[ox] = rgb[1] * 0.5;
                    b[ox] = rgb[2];
                }
            });
        RgbImage::from_planes(planes.map(|p| Plane::new(out, p).expect("half-size planes")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::BayerPattern;
    #[test]
    fn each_block_keeps_red_blue_and_the_mean_of_its_greens() {
        for pattern in BayerPattern::ALL {
            for (w, h) in [(2, 2), (4, 6), (5, 3), (7, 7)] {
                let size = Size::new(w, h).unwrap();
                let input = CfaImage::<Interpolation>::new(
                    Plane::from_fn(size, |x, y| (y * w + x) as f32),
                    pattern,
                )
                .unwrap();
                let rgb = HALF.run_cpu(&input).unwrap();
                assert_eq!(rgb.size(), Size::new(w.div_ceil(2), h.div_ceil(2)).unwrap());
                for oy in 0..rgb.size().height {
                    for ox in 0..rgb.size().width {
                        let mut expected = [0f32; 3];
                        let mut greens = 0.;
                        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                            let mut x = 2 * ox + dx;
                            let mut y = 2 * oy + dy;
                            if x >= w {
                                x -= 2;
                            }
                            if y >= h {
                                y -= 2;
                            }
                            let v = (y * w + x) as f32;
                            match pattern.channel(x, y) {
                                1 => greens += v,
                                c => expected[c] = v,
                            }
                        }
                        expected[1] = greens / 2.;
                        assert_eq!(rgb.get(ox, oy), expected, "{pattern:?} {w}x{h} ({ox},{oy})");
                    }
                }
            }
        }
    }
}
