//! Malvar, He & Cutler, ICASSP 2004, Fig. 2 (DOI 10.1109/ICASSP.2004.1326587).
//! Fixed alpha=1/2, beta=5/8, gamma=3/4; Bayer-preserving reflected borders.
use crate::{
    backend::{DemosaicAlgorithm, Descriptor, DeviceKernel, DeviceLayout},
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
    fn label(&self) -> &'static str {
        "MHC"
    }
    fn description(&self) -> &'static str {
        "Malvar–He–Cutler fixed 5×5 filters; a fast, compact baseline."
    }
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            halo: Some(2),
            scratch_bytes_per_pixel: 0,
            patterns: &BayerPattern::ALL,
            device: Some(DeviceLayout {
                // MHC retains its own readback; half output adds 6 B/px packed. Fixed:
                // the CFA uniform and two four-byte dummy bindings.
                kernel: DeviceKernel::Mhc,
                bytes_per_pixel: 34,
                fixed_bytes: 24,
                padding: None,
            }),
            downsample: 1,
            linear: false,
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
                let colors = [input.pattern.channel(0, y), input.pattern.channel(1, y)];
                let reflected = |x| {
                    let w = input.plane.window(x, y);
                    reconstruct(
                        [
                            w.at(0, 0),
                            w.at(-1, 0) + w.at(1, 0),
                            w.at(0, -1) + w.at(0, 1),
                            w.at(-1, -1) + w.at(1, -1) + w.at(-1, 1) + w.at(1, 1),
                            w.at(-2, 0) + w.at(2, 0),
                            w.at(0, -2) + w.at(0, 2),
                        ],
                        colors[x & 1],
                        colors[(x + 1) & 1] == 0,
                    )
                };
                if width < 5 || y < 2 || y + 2 >= size.height {
                    for x in 0..width {
                        [r[x], g[x], b[x]] = reflected(x);
                    }
                    return;
                }
                for x in [0, 1, width - 2, width - 1] {
                    [r[x], g[x], b[x]] = reflected(x);
                }
                // Fixed-width windows remove per-tap signed offsets, bounds
                // checks and border dispatch from every interior pixel.
                let rows = std::array::from_fn::<_, 5, _>(|i| {
                    let start = (y + i - 2) * width;
                    input.samples()[start..start + width].windows(5)
                });
                let [top, up, middle, down, bottom] = rows;
                let taps = top.zip(up).zip(middle).zip(down).zip(bottom);
                r[2..width - 2]
                    .iter_mut()
                    .zip(&mut g[2..width - 2])
                    .zip(&mut b[2..width - 2])
                    .zip(taps)
                    .enumerate()
                    .for_each(
                        |(x, (((r, g), b), ((((top, up), middle), down), bottom)))| {
                            [*r, *g, *b] = reconstruct(
                                [
                                    middle[2],
                                    middle[1] + middle[3],
                                    up[2] + down[2],
                                    up[1] + up[3] + down[1] + down[3],
                                    middle[0] + middle[4],
                                    top[2] + bottom[2],
                                ],
                                colors[x & 1],
                                colors[(x + 1) & 1] == 0,
                            );
                        },
                    );
            });
        RgbImage::from_planes([red, green, blue])
    }
}

#[inline]
fn reconstruct(
    [here, h, v, diagonal, far_h, far_v]: [f32; 6],
    color: usize,
    red_row: bool,
) -> [f32; 3] {
    if color == 1 {
        let common = 5. * here - diagonal;
        let row = (common - far_h + 0.5 * far_v + 4. * h) * 0.125;
        let column = (common - far_v + 0.5 * far_h + 4. * v) * 0.125;
        if red_row {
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
    }
}
