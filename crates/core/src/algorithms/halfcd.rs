//! Half-resolution demosaic with every colour centred on its output pixel,
//! red and blue interpolated as colour differences so they keep green's
//! detail.
//!
//! `half` (after vkdt's `demosaic/halfsize.comp`) takes each 2x2 Bayer
//! block's red and blue photosites as they are. The block's two greens sit on
//! a diagonal, so their mean lies at the block centre, but red and blue sit
//! half a photosite from it in x and in y, on opposite corners: one sensor
//! pixel apart along both axes. Edges then show a red fringe on one side and
//! a blue one on the other, and red/blue detail above the output Nyquist
//! frequency (0.25 cycles per photosite) aliases unattenuated.
//!
//! Moving red and blue to the centre by plain bilinear interpolation fixes
//! the registration but leaves them soft: one sample per output pixel,
//! blurred by the interpolation to about half its response near the output
//! Nyquist frequency, where green keeps most of it. Here they are
//! interpolated as colour differences, as MHC-style demosaics do: d = R − k·Ĝ
//! at each red site, with Ĝ the mean of its four axial greens, is
//! interpolated to the block centre from the four nearest red sites (9/16
//! for the block's own, 3/16 for the next along x and along y, 1/16
//! diagonally) and k·G added back, G being the mean of the block's two
//! greens. Blue alike. Colour differences change far more slowly than the
//! colours, so red and blue take green's detail and stay registered.
//!
//! It runs in the interpolation transfer (signed log by default), unlike
//! `half`: in log the difference is a ratio, which an edge between a dark
//! and a bright surface does not disturb, whereas a linear difference
//! overshoots there and can go negative. The post-filter then also runs in
//! log. Each chroma channel reads a 5x5 neighbourhood in a single pass,
//! with the two neighbourhoods spanning 6x6 together. Output is
//! ceil(w/2) x ceil(h/2) and an odd last row or column
//! reads the block one site back, as for `half`; neighbours off the frame
//! reflect like the other algorithms', which keeps their colour. Bayer only;
//! X-Trans frames run `half`'s X-Trans form ([`crate::algorithms::xtrans`]).
use crate::{
    backend::{DemosaicAlgorithm, Descriptor, DeviceKernel, DeviceLayout},
    image::{CfaImage, CfaKind, Interpolation, Plane, RgbImage, Size, reflect},
};
use anyhow::Result;
use rayon::prelude::*;

/// Fraction of green's detail red and blue take through the colour
/// difference. Ĝ, the mean of four axial greens, is itself a low-pass
/// estimate, so the full difference (1) adds more detail than red and blue
/// had and oversharpens them (about 1.25× green's response near the output
/// Nyquist frequency); one half gives them close to green's response, and 0
/// would be plain bilinear interpolation.
const GREEN_DETAIL: f32 = 0.5;

pub struct HalfColourDifference;
pub static HALFCD: HalfColourDifference = HalfColourDifference;
impl DemosaicAlgorithm for HalfColourDifference {
    fn name(&self) -> &'static str {
        "halfcd"
    }
    fn label(&self) -> &'static str {
        "HalfCD"
    }
    fn description(&self) -> &'static str {
        "Half-resolution output with registered colours: red and blue are interpolated to each block's centre as colour differences from green, so edges stay free of colour fringes and red and blue keep green's detail. Runs in the demosaic transfer (log); slightly slower than Half."
    }
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            // Whole frames only, as for half: the output is a quarter of the
            // mosaic, so tiling would never be needed to save memory.
            halo: None,
            scratch_bytes_per_pixel: 0,
            cfa: CfaKind::Bayer,
            device: Some(DeviceLayout {
                // As for Half: mosaic, five full-size planes and RGB
                // readback, rounded to 4 bytes per input photosite.
                kernel: DeviceKernel::HalfCd,
                bytes_per_pixel: 28,
                fixed_bytes: 32,
                padding: None,
            }),
            downsample: 2,
            // Colour differences are taken in the interpolation transfer.
            linear: false,
        }
    }
    fn run_cpu(&self, input: &CfaImage<Interpolation>) -> Result<RgbImage<Interpolation>> {
        let pattern = input.pattern;
        // A Bayer mosaic is at least 2x2 (CfaImage::new), so every output
        // pixel has a whole block.
        let size = input.size();
        let out = Size::new(size.width.div_ceil(2), size.height.div_ceil(2))?;
        let (w, h) = (size.width as isize, size.height as isize);
        let at = |x: isize, y: isize| {
            // Reflection only off the frame: it keeps a photosite's colour,
            // and in-frame reads skip its integer division.
            let x = if (0..w).contains(&x) {
                x as usize
            } else {
                reflect(x, size.width)
            };
            let y = if (0..h).contains(&y) {
                y as usize
            } else {
                reflect(y, size.height)
            };
            input.plane.get(x, y)
        };
        // A red or blue photosite less GREEN_DETAIL times the mean of its
        // axial greens.
        let difference = |x: isize, y: isize| {
            at(x, y)
                - GREEN_DETAIL * 0.25 * (at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1))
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
                    let mut rgb = [0f32; 3];
                    let mut chroma = [(0, 0); 2];
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let (sx, sy) = ((x + dx) as isize, (y + dy) as isize);
                        match pattern.channel(x + dx, y + dy) {
                            1 => rgb[1] += 0.5 * at(sx, sy),
                            0 => chroma[0] = (sx, sy),
                            _ => chroma[1] = (sx, sy),
                        }
                    }
                    for (c, (sx, sy)) in [(0, chroma[0]), (2, chroma[1])] {
                        // The next same-colour photosite on the far side of
                        // the block centre along each axis.
                        let fx = if sx as usize == x { sx + 2 } else { sx - 2 };
                        let fy = if sy as usize == y { sy + 2 } else { sy - 2 };
                        let d = (9. * difference(sx, sy)
                            + 3. * (difference(fx, sy) + difference(sx, fy))
                            + difference(fx, fy))
                            / 16.;
                        rgb[c] = d + GREEN_DETAIL * rgb[1];
                    }
                    [r[ox], g[ox], b[ox]] = rgb;
                }
            });
        RgbImage::from_planes(planes.map(|p| Plane::new(out, p).expect("half-size planes")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{algorithms::HALF, image::BayerPattern};

    fn mosaic(
        pattern: BayerPattern,
        (w, h): (usize, usize),
        f: impl Fn(usize, usize) -> f32 + Sync,
    ) -> CfaImage<Interpolation> {
        CfaImage::new(Plane::from_fn(Size::new(w, h).unwrap(), f), pattern).unwrap()
    }

    #[test]
    fn colours_share_the_block_centre_on_a_ramp() {
        // A ramp that is the same in every colour has no colour difference
        // to lose, so every colour equals the ramp at its block centre; half's
        // red and blue miss it by half a photosite in x and y, in opposite
        // directions.
        let ramp = |x: f32, y: f32| 0.25 + 0.03 * x + 0.09 * y;
        for pattern in BayerPattern::ALL {
            for (w, h) in [(12, 10), (13, 11)] {
                let input = mosaic(pattern, (w, h), |x, y| ramp(x as f32, y as f32));
                let rgb = HALFCD.run_cpu(&input).unwrap();
                let plain = HALF.run_cpu(&input).unwrap();
                assert_eq!(rgb.size(), Size::new(w.div_ceil(2), h.div_ceil(2)).unwrap());
                // Interior blocks: every photosite read is inside the frame.
                for oy in 1..h / 2 - 1 {
                    for ox in 1..w / 2 - 1 {
                        let centre = ramp(2. * ox as f32 + 0.5, 2. * oy as f32 + 0.5);
                        for (c, v) in rgb.get(ox, oy).into_iter().enumerate() {
                            assert!(
                                (v - centre).abs() < 1e-5,
                                "{pattern:?} ({ox},{oy}) {c}: {v}"
                            );
                        }
                        // At least 0.5 * (0.09 - 0.03) off in every phase.
                        let [r, _, b] = plain.get(ox, oy);
                        for v in [r, b] {
                            assert!((v - centre).abs() > 0.029, "half is centred: {v}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn red_and_blue_keep_greens_detail() {
        // A grey grating at 0.2 cycles per photosite, near the output
        // Nyquist frequency: red and blue keep nearly green's amplitude at
        // the block centres (plain bilinear interpolation keeps two thirds).
        let f = 0.2;
        let wave = |x: f32| (2. * std::f32::consts::PI * f * x).cos();
        let input = mosaic(BayerPattern::Grbg, (64, 16), |x, _| wave(x as f32));
        let rgb = HALFCD.run_cpu(&input).unwrap();
        let mut acc = [0f32; 3];
        let mut norm = 0.;
        for oy in 2..6 {
            for ox in 2..30 {
                let r = wave(2. * ox as f32 + 0.5);
                for (a, v) in acc.iter_mut().zip(rgb.get(ox, oy)) {
                    *a += v * r;
                }
                norm += r * r;
            }
        }
        let [r, g, b] = acc.map(|a| a / norm);
        assert!(r > 0.9 * g && b > 0.9 * g, "{r} {g} {b}");
    }

    #[test]
    fn one_pixel_follows_the_colour_difference_formula() {
        // RGGB, block at (4, 4): red at (4, 4) with red neighbours at (6, 4),
        // (4, 6), (6, 6); blue at (5, 5) with (3, 5), (5, 3), (3, 3).
        let value = |x: usize, y: usize| ((x * 7 + y * 13) % 17) as f32 / 16.;
        let input = mosaic(BayerPattern::Rggb, (12, 12), value);
        let v = |x: usize, y: usize| value(x, y);
        let axial =
            |x: usize, y: usize| (v(x - 1, y) + v(x + 1, y) + v(x, y - 1) + v(x, y + 1)) / 4.;
        let d = |x, y| v(x, y) - 0.5 * axial(x, y);
        let g = (v(5, 4) + v(4, 5)) / 2.;
        let r = (9. * d(4, 4) + 3. * (d(6, 4) + d(4, 6)) + d(6, 6)) / 16. + 0.5 * g;
        let b = (9. * d(5, 5) + 3. * (d(3, 5) + d(5, 3)) + d(3, 3)) / 16. + 0.5 * g;
        let got = HALFCD.run_cpu(&input).unwrap().get(2, 2);
        for (u, e) in got.into_iter().zip([r, g, b]) {
            assert!((u - e).abs() < 1e-6, "{got:?} vs {:?}", [r, g, b]);
        }
    }

    #[test]
    fn flat_colours_pass_unchanged_up_to_every_border() {
        let level = [0.2, 0.5, 0.9];
        for pattern in BayerPattern::ALL {
            for (w, h) in [(2, 2), (3, 5), (8, 6), (9, 9)] {
                let input = mosaic(pattern, (w, h), |x, y| level[pattern.channel(x, y)]);
                let rgb = HALFCD.run_cpu(&input).unwrap();
                for oy in 0..rgb.size().height {
                    for ox in 0..rgb.size().width {
                        for (v, l) in rgb.get(ox, oy).into_iter().zip(level) {
                            assert!((v - l).abs() < 1e-6, "{pattern:?} {w}x{h} ({ox},{oy})");
                        }
                    }
                }
            }
        }
    }
}
