//! Half-resolution demosaic: each 2x2 block of photosites becomes one RGB
//! pixel holding the mean of each colour's samples in the block. No
//! interpolation, so it runs at memory speed and never invents detail; output
//! is ceil(w/2) x ceil(h/2). An odd last row or column reads the block one
//! site back, so every output pixel sees a whole 2x2 window. Like vkdt it
//! works on scene-linear samples, so the interpolation transfer is bypassed.
//!
//! Bayer follows vkdt's `demosaic/halfsize.comp` (Bayer branch): every window
//! holds one red, two greens and one blue.
//!
//! X-Trans follows dcraw's and LibRaw's `half_size` (2x2 binning, then
//! `pre_interpolate` for `filters == 9`), reimplemented from that description:
//! every 2x2 window of an X-Trans mosaic holds either one red, two greens and
//! one blue, like Bayer, or four greens (one window in nine); the windows two
//! sites to either side of an all-green one hold red and blue, so it takes
//! the mean of theirs. dcraw keeps the last same-colour sample of a block
//! rather than the mean and leaves edge columns unfilled; here duplicate
//! greens are averaged, as for Bayer, and an edge window uses its one
//! in-frame neighbour.
use crate::{
    backend::{DemosaicAlgorithm, Descriptor, DeviceKernel, DeviceLayout},
    image::{CfaImage, CfaKind, CfaPattern, Interpolation, Plane, RgbImage, Size},
};
use anyhow::{Result, ensure};
use rayon::prelude::*;

pub struct Half {
    cfa: CfaKind,
}
pub static HALF: Half = Half {
    cfa: CfaKind::Bayer,
};
/// The X-Trans form, which X-Trans frames run when `half` is selected
/// ([`crate::algorithms::xtrans`]).
pub static HALFX: Half = Half {
    cfa: CfaKind::XTrans,
};
impl DemosaicAlgorithm for Half {
    fn name(&self) -> &'static str {
        "half"
    }
    fn label(&self) -> &'static str {
        "Half"
    }
    fn description(&self) -> &'static str {
        "Fastest half-resolution output: each 2×2 block of photosites becomes one pixel, with red and blue taken as they are from photosites half a pixel off-centre on opposite corners, so they are misregistered and edges show colour fringes. Scene-linear; nothing is interpolated."
    }
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            // Whole frames only: the output is a quarter of the mosaic, so
            // tiling would never be needed to save memory.
            halo: None,
            scratch_bytes_per_pixel: 0,
            cfa: self.cfa,
            // Bayer only: X-Trans stays on the host.
            device: (self.cfa == CfaKind::Bayer).then_some(DeviceLayout {
                // The mosaic, five full-size planes and a quarter-size RGB
                // readback.
                kernel: DeviceKernel::Half,
                bytes_per_pixel: 28,
                fixed_bytes: 32,
                padding: None,
            }),
            downsample: 2,
            linear: true,
        }
    }
    fn run_cpu(&self, input: &CfaImage<Interpolation>) -> Result<RgbImage<Interpolation>> {
        let pattern = input.pattern;
        check_windows(pattern)?;
        let size = input.size();
        let out = Size::new(size.width.div_ceil(2), size.height.div_ceil(2))?;
        // Per-colour sums and sample counts of the 2x2 window at (x, y).
        let window = |x: usize, y: usize| {
            let (mut sum, mut count) = ([0f32; 3], [0u32; 3]);
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let c = pattern.channel(x + dx, y + dy);
                sum[c] += input.plane.get(x + dx, y + dy);
                count[c] += 1;
            }
            (sum, count)
        };
        let mut planes = std::array::from_fn(|_| vec![0f32; out.pixels()]);
        let [red, green, blue] = &mut planes;
        red.par_chunks_mut(out.width)
            .zip(green.par_chunks_mut(out.width))
            .zip(blue.par_chunks_mut(out.width))
            .enumerate()
            .for_each(|(oy, ((r, g), b))| {
                let y = (2 * oy).min(size.height - 2);
                for ox in 0..out.width {
                    let x = (2 * ox).min(size.width - 2);
                    let (mut sum, mut count) = window(x, y);
                    if count[0] == 0 {
                        // An all-green X-Trans window: red and blue from the
                        // in-frame windows two sites to either side.
                        let sides = [
                            x.checked_sub(2),
                            Some(x + 2).filter(|&s| s + 2 <= size.width),
                        ];
                        for side in sides.into_iter().flatten() {
                            let (s, n) = window(side, y);
                            for c in [0, 2] {
                                sum[c] += s[c];
                                count[c] += n[c];
                            }
                        }
                    }
                    r[ox] = sum[0] / count[0] as f32;
                    g[ox] = sum[1] / count[1] as f32;
                    b[ox] = sum[2] / count[2] as f32;
                }
            });
        RgbImage::from_planes(planes.map(|p| Plane::new(out, p).expect("half-size planes")))
    }
}

/// Colour counts of the 2x2 window at (x, y) of `pattern`.
fn window_counts(pattern: CfaPattern, x: usize, y: usize) -> [u32; 3] {
    let mut count = [0; 3];
    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        count[pattern.channel(x + dx, y + dy)] += 1;
    }
    count
}

/// Every 2x2 window holds all three colours, or four greens with red and
/// blue in the windows two sites to either side: true of Bayer and of the
/// X-Trans layout in every phase, so each output pixel finds every colour.
fn check_windows(pattern: CfaPattern) -> Result<()> {
    let period = pattern.period();
    let has_chroma = |c: [u32; 3]| c[0] > 0 && c[2] > 0;
    for y in 0..period {
        for x in 0..period {
            let count = window_counts(pattern, x, y);
            ensure!(
                (count[1] > 0 && has_chroma(count))
                    || (count[1] == 4
                        && has_chroma(window_counts(pattern, x + period - 2, y))
                        && has_chroma(window_counts(pattern, x + 2, y))),
                "half size cannot run on the {} layout {}: the 2x2 window at ({x}, {y}) lacks a colour",
                pattern.kind().name(),
                pattern.name()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{BayerPattern, XTransPattern};
    const FUJI: &str = "GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG";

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

    /// Every phase of the Fujifilm tile.
    fn xtrans_phases() -> impl Iterator<Item = XTransPattern> {
        let fuji = XTransPattern::from_name(FUJI).unwrap();
        (0..36).map(move |i| fuji.shifted(i % 6, i / 6))
    }

    #[test]
    fn xtrans_windows_are_bayer_like_or_all_green_between_chroma() {
        for pattern in xtrans_phases() {
            let pattern = CfaPattern::XTrans(pattern);
            check_windows(pattern).unwrap();
            let all_green = (0..6)
                .flat_map(|y| (0..6).map(move |x| (x, y)))
                .filter(|&(x, y)| {
                    let count = window_counts(pattern, x, y);
                    assert!(count == [1, 2, 1] || count == [0, 4, 0], "{count:?}");
                    count == [0, 4, 0]
                })
                .count();
            assert_eq!(all_green, 4, "one window in nine is all green");
        }
    }

    #[test]
    fn xtrans_blocks_average_each_colour_and_fill_green_blocks_from_their_sides() {
        // Each colour's samples are a constant per channel, so every output
        // pixel, whichever block or side it reads, is exactly those values.
        for pattern in xtrans_phases() {
            for (w, h) in [(6, 6), (7, 9), (12, 11), (13, 13)] {
                let size = Size::new(w, h).unwrap();
                let level = [0.25, 0.5, 0.75];
                let input = CfaImage::<Interpolation>::new(
                    Plane::from_fn(size, |x, y| level[pattern.channel(x, y)]),
                    pattern,
                )
                .unwrap();
                let rgb = HALFX.run_cpu(&input).unwrap();
                assert_eq!(rgb.size(), Size::new(w.div_ceil(2), h.div_ceil(2)).unwrap());
                for oy in 0..rgb.size().height {
                    for ox in 0..rgb.size().width {
                        assert_eq!(rgb.get(ox, oy), level, "{w}x{h} ({ox},{oy})");
                    }
                }
            }
        }
    }

    #[test]
    fn xtrans_output_is_the_window_mean_or_the_sides_mean() {
        // Fujifilm's tile at the origin, as the reference names it:
        //   G B G G R G
        //   R G R B G B
        //   G B G G R G
        //   G R G G B G
        //   B G B R G R
        //   G R G G B G
        // The window at (2, 2) is all green; (0, 2) and (4, 2) flank it.
        let fuji = XTransPattern::from_name(FUJI).unwrap();
        let size = Size::new(7, 7).unwrap();
        let value = |x: usize, y: usize| (y * 7 + x) as f32;
        let input = CfaImage::<Interpolation>::new(Plane::from_fn(size, value), fuji).unwrap();
        let rgb = HALFX.run_cpu(&input).unwrap();
        assert_eq!(rgb.size(), Size::new(4, 4).unwrap());
        // (0, 0): G B / R G.
        assert_eq!(
            rgb.get(0, 0),
            [value(0, 1), (value(0, 0) + value(1, 1)) / 2., value(1, 0)]
        );
        // (1, 1): all green; red and blue are the means of those in the
        // windows at (0, 2) and (4, 2).
        let mean = |c: usize| {
            let sites: Vec<f32> = [0, 4]
                .into_iter()
                .flat_map(|x0| [(x0, 2), (x0 + 1, 2), (x0, 3), (x0 + 1, 3)])
                .filter(|&(x, y)| fuji.channel(x, y) == c)
                .map(|(x, y)| value(x, y))
                .collect();
            sites.iter().sum::<f32>() / sites.len() as f32
        };
        let greens = [(2, 2), (3, 2), (2, 3), (3, 3)].map(|(x, y)| value(x, y));
        assert_eq!(
            rgb.get(1, 1),
            [mean(0), greens.iter().sum::<f32>() / 4., mean(2)]
        );
        // The odd last column reads the window one site back, at x = 5.
        let mut expected = [0f32; 3];
        let mut count = [0f32; 3];
        for (x, y) in [(5, 0), (6, 0), (5, 1), (6, 1)] {
            expected[fuji.channel(x, y)] += value(x, y);
            count[fuji.channel(x, y)] += 1.;
        }
        assert_eq!(
            rgb.get(3, 0),
            std::array::from_fn(|c| expected[c] / count[c])
        );
    }

    #[test]
    fn a_layout_without_chroma_beside_a_green_window_is_refused() {
        // A valid X-Trans tile (8 R, 20 G, 8 B, every colour in every line)
        // whose all-green window at (2, 4) has no blue on its left.
        let odd = XTransPattern::from_name("GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGGB").unwrap();
        let input = CfaImage::<Interpolation>::new(
            Plane::from_fn(Size::new(6, 6).unwrap(), |_, _| 1.),
            odd,
        )
        .unwrap();
        assert!(HALFX.run_cpu(&input).is_err());
    }
}
