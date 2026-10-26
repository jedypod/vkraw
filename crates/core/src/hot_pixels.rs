//! Pre-clipping, sensor-linear hot/cold photosite repair. Port of the project's
//! HotPixelFilter_v4 / hot_pixel_v3.h experiment: quincunx green, guided R/B;
//! X-Trans mosaics use the same method over per-phase tables ([`xtrans`]).
use crate::image::{CfaImage, CfaPattern, Linear, Plane};
use anyhow::{Result, ensure};
use rayon::prelude::*;

mod xtrans;

pub const TOOLTIP: &str = "Repair isolated hot and cold sensor pixels before highlight reconstruction and demosaicing. May be useful for older sensors with hot pixels. Each photosite is compared with its nearest same-colour neighbours (Bayer green: 4 diagonal and 4 axial; X-Trans: 8 or 9, including the nearest along each line direction); red and blue use a colour-difference guide to preserve detail supported by nearby green samples. Disabled by default. Very small stars or glints can still be affected.";
pub const THRESHOLD_TOOLTIP: &str = "Minimum difference in square-root sensor values before a pixel is repaired (black-subtracted, white = 1). Default 0.02. Lower values repair more pixels and may remove fine detail; higher values preserve more pixels. Flagged values are clamped to the guided neighbour bounds.";

/// Peak bytes per sensor site of the prepass: its input and output planes.
pub(crate) const BYTES_PER_PIXEL: usize = 8;
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    pub threshold: f32,
}
impl Default for Settings {
    fn default() -> Self {
        Self { threshold: 0.02 }
    }
}
impl Settings {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.threshold.is_finite() && self.threshold >= 0.,
            "hot pixel threshold must be finite and non-negative"
        );
        Ok(())
    }
}

const LATTICE: [(isize, isize); 8] = [
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
    (-2, -2),
    (2, -2),
    (-2, 2),
    (2, 2),
];
// Reflect the offset about the *site*, as in the tested prototype. Reflecting
// about the image edge can map a neighbour onto the centre and hide a defect.
#[inline(always)]
fn neighbour(i: usize, d: isize, n: usize) -> usize {
    let j = i as isize + d;
    (if j < 0 || j >= n as isize {
        i as isize - d
    } else {
        j
    }) as usize
}

#[inline(always)]
fn outside(v: f32, lo: f32, hi: f32, threshold: f32) -> f32 {
    let up = hi.max(0.).sqrt() + threshold;
    let down = lo.max(0.).sqrt() - threshold;
    if v > up * up {
        hi
    } else if down > 0. && v < down * down {
        lo
    } else {
        v
    }
}

// Ordered selects match the portable core and let LLVM vectorize across sites.
#[inline(always)]
fn mx(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}
#[inline(always)]
fn mn(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[inline(always)]
fn at<const EDGE: bool>(rows: &[&[f32]; 7], x: usize, dx: isize, dy: isize) -> f32 {
    let nx = if EDGE {
        neighbour(x, dx, rows[3].len())
    } else {
        (x as isize + dx) as usize
    };
    rows[(dy + 3) as usize][nx]
}

#[inline(always)]
fn baseline<const EDGE: bool>(rows: &[&[f32]; 7], x: usize, green: bool, threshold: f32) -> f32 {
    let at = |dx, dy| at::<EDGE>(rows, x, dx, dy);
    let axial_hi = mx(mx(at(-2, 0), at(2, 0)), mx(at(0, -2), at(0, 2)));
    let axial_lo = mn(mn(at(-2, 0), at(2, 0)), mn(at(0, -2), at(0, 2)));
    let rb_hi = mx(
        axial_hi,
        mx(mx(at(-2, -2), at(2, -2)), mx(at(-2, 2), at(2, 2))),
    );
    let rb_lo = mn(
        axial_lo,
        mn(mn(at(-2, -2), at(2, -2)), mn(at(-2, 2), at(2, 2))),
    );
    let g_hi = mx(
        axial_hi,
        mx(mx(at(-1, -1), at(1, -1)), mx(at(-1, 1), at(1, 1))),
    );
    let g_lo = mn(
        axial_lo,
        mn(mn(at(-1, -1), at(1, -1)), mn(at(-1, 1), at(1, 1))),
    );
    outside(
        at(0, 0),
        if green { g_lo } else { rb_lo },
        if green { g_hi } else { rb_hi },
        threshold,
    )
}

/// Largest gain of the colour-difference guide.
const MAX_GUIDE_GAIN: f32 = 4.;
/// Guards the gain's division where the neighbouring green sums to zero.
const GREEN_FLOOR: f32 = 1e-12;
/// The colour-difference guide's gain: the ratio of a pixel's same-colour
/// neighbour sum to the green sum at those neighbours, within 0..=4.
#[inline(always)]
fn guide_gain(colour: f32, green: f32) -> f32 {
    mx(mn(colour / mx(green, GREEN_FLOOR), MAX_GUIDE_GAIN), 0.)
}

#[inline(always)]
fn guided<const EDGE: bool>(rows: &[&[f32]; 7], x: usize, threshold: f32) -> f32 {
    let at = |dx, dy| at::<EDGE>(rows, x, dx, dy);
    let values = LATTICE.map(|(dx, dy)| at(dx, dy));
    let mut hi = values.into_iter().fold(f32::NEG_INFINITY, mx);
    let mut lo = values.into_iter().fold(f32::INFINITY, mn);
    let green_at =
        |dx, dy| 0.25 * (at(dx, dy - 1) + at(dx, dy + 1) + at(dx - 1, dy) + at(dx + 1, dy));
    let gc = green_at(0, 0);
    let gn = LATTICE.map(|(dx, dy)| green_at(dx, dy));
    let sr: f32 = values.iter().sum();
    let sg: f32 = gn.iter().sum();
    let k = guide_gain(sr, sg);
    for (rn, g) in values.into_iter().zip(gn) {
        let p = rn + k * (gc - g);
        hi = mx(hi, p);
        lo = mn(lo, p);
    }
    outside(at(0, 0), lo, hi, threshold)
}

/// One output plane, always reading the original samples. Bayer images smaller
/// than 8x8 pass through: the prototype's opposite-neighbour rule needs this
/// extent. X-Trans mosaics run the per-phase form in [`xtrans`].
pub fn filter(input: &CfaImage<Linear>, settings: Settings) -> Result<Plane> {
    settings.validate()?;
    let size = input.size();
    if let CfaPattern::XTrans(pattern) = input.pattern {
        return xtrans::filter(input.samples(), size, pattern, settings.threshold);
    }
    if size.width < 8 || size.height < 8 {
        return Plane::new(size, input.samples().to_vec());
    }
    let phase = usize::from(input.pattern.channel(0, 0) == 1);
    let mut output = vec![0.; size.pixels()];
    output
        .par_chunks_mut(size.width)
        .enumerate()
        .for_each(|(y, row)| {
            let rows: [&[f32]; 7] = std::array::from_fn(|j| {
                let ny = neighbour(y, j as isize - 3, size.height);
                &input.samples()[ny * size.width..(ny + 1) * size.width]
            });
            for (x, out) in row.iter_mut().enumerate().take(3) {
                *out = baseline::<true>(&rows, x, ((x + y + phase) & 1) != 0, settings.threshold);
            }
            for (x, out) in row.iter_mut().enumerate().take(size.width - 3).skip(3) {
                *out = baseline::<false>(&rows, x, ((x + y + phase) & 1) != 0, settings.threshold);
            }
            for (x, out) in row.iter_mut().enumerate().skip(size.width - 3) {
                *out = baseline::<true>(&rows, x, ((x + y + phase) & 1) != 0, settings.threshold);
            }
            // The guide can only widen bounds. Check the rare R/B candidates in
            // a separate loop, keeping the common neighbour pass vectorizable.
            for x in (((y + phase) & 1)..size.width).step_by(2) {
                if row[x] != rows[3][x] {
                    row[x] = if x >= 3 && x < size.width - 3 {
                        guided::<false>(&rows, x, settings.threshold)
                    } else {
                        guided::<true>(&rows, x, settings.threshold)
                    };
                }
            }
        });
    Plane::new(size, output)
}
