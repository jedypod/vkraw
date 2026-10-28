//! Clip plateaus of sources stored demosaiced (Canon sRAW/mRAW, linear DNG).
//!
//! Their clip is not the declared white level, and need not be one level per
//! channel. Canon sRAW is demosaiced in camera, stored as subsampled YCbCr and
//! converted back with per-frame coefficients, so each combination of clipped
//! sensor channels lands on its own color: on a 60D, all three clipped at
//! (0.79, 1.43, 0.81), red and green alone at (0.97, 1.18, unclipped). Every
//! sample at or above a channel's lowest plateau has lost information, so
//! that plateau is the channel's clip. Phone DNGs clip once per channel.
//!
//! A clip plateau holds one exact value over solid areas. Only spatially flat
//! pixels vote, and a plateau must hold most of the flat pixels within
//! [`WINDOW`] of its level: gradients, noisy uniform surfaces and quantization
//! combs (each code a spike) spread over that window and are rejected. Clips
//! lie near the top of a channel: the search starts at [`LOWER`] of its
//! brightest flat pixel, so a uniform dark area on one 8-bit code is not a
//! clip, and isolated hot pixels or conversion overshoot do not move it.
//! Flatness means something only where its tolerance spans [`MIN_CODES`]
//! codes; coarser samples (a 14-bit phone DNG at 2% of white) vote only at
//! the channel's maximum, where 8- and 10-bit sources clip.
//!
//! sRAW partial clips around a full one are thin rings spread over a few
//! codes and are usually not found; that channel then clips at the full
//! clip's level. Clips a few pixels wide are averaged below the clip by
//! sRAW's in-camera downscaling and cannot be found at all.
use super::Plateau;
use crate::image::{Linear, Rect, RgbImage};
use anyhow::{Result, ensure};
use rayon::prelude::*;

/// Histogram bins over a channel's searched range.
const BINS: usize = 4096;
/// Search from this fraction of the channel's brightest flat pixel upward.
/// sRAW's lowest clip plateaus lie at 75-90% of it.
const LOWER: f32 = 0.6;
/// A plateau's half-width, in bins.
const BAND: usize = 2;
/// A pixel is flat when its 3x3 neighbourhood spans at most this fraction of
/// its value.
const FLAT_RANGE: f32 = 0.003;
/// Relative half-width around a plateau that it must dominate.
const WINDOW: f32 = 0.03;
/// Flat pixels a plateau needs.
const MIN_FLAT: u32 = 64;
/// Codes the flat tolerance must span for a sample below the channel's
/// maximum to vote.
const MIN_CODES: f32 = 4.;

#[derive(Clone, Copy, Default)]
struct Bin {
    flat: u32,
    sum: f64,
}

/// Each channel's clip, or None where no plateau is found: that channel is
/// unclipped. Only `active` is examined. `code` is one decoded code value in
/// the image's normalized units (the reciprocal of the white level).
pub fn estimate(image: &RgbImage<Linear>, active: Rect, code: f32) -> Result<[Option<Plateau>; 3]> {
    active.validate(image.size())?;
    ensure!(code.is_finite() && code > 0., "invalid code size {code}");
    let width = image.size().width;
    let planes = image.planes();
    let channels: Vec<_> = (0..3)
        .into_par_iter()
        .map(|c| plateau(planes[c].data(), width, active, code))
        .collect();
    Ok([channels[0], channels[1], channels[2]])
}

/// The lowest plateau of one plane.
fn plateau(samples: &[f32], width: usize, active: Rect, code: f32) -> Option<Plateau> {
    if active.width < 3 || active.height < 3 {
        return None;
    }
    let row = |y: usize| &samples[y * width + active.x..][..active.width];
    let top = (active.y..active.y + active.height)
        .into_par_iter()
        .map(|y| {
            row(y)
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(0f32, f32::max)
        })
        .reduce(|| 0., f32::max);
    let resolved = |v: f32| v == top || FLAT_RANGE * v >= MIN_CODES * code;
    // Interior pixels whose 3x3 neighbourhood is flat, by row.
    let flat_row = |y: usize| {
        let (above, here, below) = (row(y - 1), row(y), row(y + 1));
        (1..active.width - 1).filter_map(move |x| {
            let v = here[x];
            let (mut lo, mut hi) = (v, v);
            for r in [above, here, below] {
                for &n in &r[x - 1..=x + 1] {
                    lo = lo.min(n);
                    hi = hi.max(n);
                }
            }
            // NaN fails the comparison: not flat.
            (v > 0. && hi - lo <= FLAT_RANGE * v && resolved(v)).then_some(v)
        })
    };
    let rows = active.y + 1..active.y + active.height - 1;
    let max = rows
        .clone()
        .into_par_iter()
        .map(|y| flat_row(y).fold(0f32, f32::max))
        .reduce(|| 0., f32::max);
    if max <= 0. {
        return None;
    }
    let lower = LOWER * max;
    let scale = BINS as f32 / (max - lower);
    let bins = rows
        .into_par_iter()
        .fold(
            || vec![Bin::default(); BINS],
            |mut bins, y| {
                for v in flat_row(y).filter(|&v| v >= lower) {
                    let bin = &mut bins[(((v - lower) * scale) as usize).min(BINS - 1)];
                    bin.flat += 1;
                    bin.sum += f64::from(v);
                }
                bins
            },
        )
        .reduce(
            || vec![Bin::default(); BINS],
            |mut a, b| {
                for (a, b) in a.iter_mut().zip(b) {
                    a.flat += b.flat;
                    a.sum += b.sum;
                }
                a
            },
        );
    // Flat pixels in bins lo..=hi, from prefix sums.
    let prefix: Vec<u32> = std::iter::once(0)
        .chain(bins.iter().scan(0, |total, b| {
            *total += b.flat;
            Some(*total)
        }))
        .collect();
    let span = |lo: usize, hi: usize| prefix[hi.min(BINS - 1) + 1] - prefix[lo];
    let band = |i: usize| span(i.saturating_sub(BAND), i + BAND);
    (0..BINS).find_map(|i| {
        let count = band(i);
        if count < MIN_FLAT {
            return None;
        }
        let level = lower + (i as f32 + 0.5) / scale;
        let reach = ((WINDOW * level * scale).ceil() as usize).max(BAND + 1);
        let (lo, hi) = (i.saturating_sub(reach), (i + reach).min(BINS - 1));
        // The window's strongest band, and most of the window's flat pixels.
        if (lo..=hi).any(|j| band(j) > count) || 2 * count < span(lo, hi) {
            return None;
        }
        let members = &bins[i.saturating_sub(BAND)..=(i + BAND).min(BINS - 1)];
        let sum: f64 = members.iter().map(|b| b.sum).sum();
        Some(Plateau {
            level: (sum / f64::from(count)) as f32,
            flat_patches: count,
            samples: count,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{Plane, Size};

    /// A smooth ramp with each `(x0, x1, level)` stripe set to `level`.
    fn plane(size: Size, stripes: &[(usize, usize, f32)]) -> Plane {
        Plane::from_fn(size, |x, y| {
            stripes.iter().find(|s| (s.0..s.1).contains(&x)).map_or(
                0.2 + 0.5 * (x + y) as f32 / (size.width + size.height) as f32,
                |s| s.2,
            )
        })
    }
    fn image(planes: [Plane; 3]) -> RgbImage<Linear> {
        RgbImage::from_planes(planes).unwrap()
    }
    fn levels(image: &RgbImage<Linear>) -> [Option<f32>; 3] {
        levels_with(image, 1. / 65535.)
    }
    fn levels_with(image: &RgbImage<Linear>, code: f32) -> [Option<f32>; 3] {
        estimate(image, Rect::full(image.size()), code)
            .unwrap()
            .map(|p| p.map(|p| p.level))
    }

    #[test]
    fn each_channel_clips_at_its_lowest_plateau() {
        let size = Size::new(200, 100).unwrap();
        // Red: a full clip at 0.79 and a partial one above it at 0.97, as
        // sRAW lands its clipped combinations. Green: one plateau at 1.43.
        // Blue: no plateau.
        let rgb = image([
            plane(size, &[(20, 60, 0.79), (100, 140, 0.97)]),
            plane(size, &[(20, 60, 1.43)]),
            plane(size, &[]),
        ]);
        let [r, g, b] = levels(&rgb);
        assert!((r.unwrap() - 0.79).abs() < 1e-6, "{r:?}");
        assert!((g.unwrap() - 1.43).abs() < 1e-6, "{g:?}");
        assert_eq!(b, None);
    }

    #[test]
    fn a_uniform_dark_area_is_not_a_clip() {
        let size = Size::new(200, 100).unwrap();
        // Lossy 8-bit DNG: a dark wall on one code, and the clip at 1.
        let rgb = image([
            plane(size, &[(0, 120, 64. / 255.), (150, 180, 1.)]),
            plane(size, &[(0, 120, 64. / 255.)]),
            plane(size, &[]),
        ]);
        // Green has the wall but no clip.
        assert_eq!(levels_with(&rgb, 1. / 255.)[..2], [Some(1.), None]);
    }

    #[test]
    fn coarse_codes_below_the_maximum_do_not_vote() {
        let size = Size::new(200, 100).unwrap();
        // 14-bit: a dark windowsill on code 324 (one code is 0.3% of it),
        // and brighter textured sky that never sits flat.
        let code = 1. / 16383.;
        let sky = |x: usize, y: usize| 0.1 + 0.02 * ((x * 13 + y * 7) % 17) as f32;
        let rgb = image(std::array::from_fn(|_| {
            Plane::from_fn(size, |x, y| if x < 120 { 324. * code } else { sky(x, y) })
        }));
        assert_eq!(levels_with(&rgb, code), [None; 3]);
    }

    #[test]
    fn noise_and_quantization_are_not_plateaus() {
        let size = Size::new(200, 100).unwrap();
        // A uniform surface with independent noise of +-0.15%, mostly flat
        // enough to vote. Real sensor noise near clipping is larger.
        let noisy = Plane::from_fn(size, |x, y| {
            let mut h = (x as u32).wrapping_mul(0x9E37_79B9) ^ (y as u32).wrapping_mul(0x85EB_CA6B);
            h ^= h >> 15;
            h = h.wrapping_mul(0x2C1B_3C6D);
            h ^= h >> 12;
            let n = (h % 1000) as f32 / 1000. - 0.5;
            0.6 * (1. + 0.003 * n)
        });
        // An 8-bit ramp: every code is a spike between empty bins.
        let combed = Plane::from_fn(size, |x, _| {
            (0.2 + 0.8 * x as f32 / 200. * 255.).round() / 255.
        });
        let rgb = image([noisy, combed, plane(size, &[])]);
        assert_eq!(levels(&rgb), [None; 3]);
    }

    #[test]
    fn small_or_dark_frames_have_no_plateau() {
        let size = Size::new(2, 2).unwrap();
        let tiny = image(std::array::from_fn(|_| Plane::from_fn(size, |_, _| 1.)));
        assert_eq!(levels(&tiny), [None; 3]);
        let size = Size::new(16, 16).unwrap();
        let black = image(std::array::from_fn(|_| Plane::from_fn(size, |_, _| 0.)));
        assert_eq!(levels(&black), [None; 3]);
    }
}
