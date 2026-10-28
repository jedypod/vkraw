//! ProRes QuickTime movies of image sequences.
pub mod encode;
pub mod mov;
pub mod movie;
use anyhow::{Result, ensure};

/// Frames per second as an exact rational, such as 24000/1001.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameRate {
    numerator: u32,
    denominator: u32,
}
impl FrameRate {
    pub fn new(numerator: u32, denominator: u32) -> Result<Self> {
        ensure!(
            numerator > 0 && denominator > 0,
            "frame rate must be positive"
        );
        Ok(Self {
            numerator,
            denominator,
        })
    }
    /// From frames per second: NTSC rates such as 23.976 or 29.97 become N·1000/1001,
    /// other rates the nearest thousandth, reduced (12.5 is 25/2).
    pub fn from_fps(fps: f64) -> Result<Self> {
        ensure!(
            fps.is_finite() && (1. ..=1000.).contains(&fps),
            "frame rate must be 1–1000 frames per second"
        );
        let ntsc = (fps * 1.001).round();
        if fps.fract() != 0. && (fps * 1.001 - ntsc).abs() < 5e-3 {
            return Self::new(ntsc as u32 * 1000, 1001);
        }
        let numerator = (fps * 1000.).round() as u32;
        let divisor = gcd(numerator, 1000);
        Self::new(numerator / divisor, 1000 / divisor)
    }
    pub fn fps(self) -> f64 {
        f64::from(self.numerator) / f64::from(self.denominator)
    }
    pub fn numerator(self) -> u32 {
        self.numerator
    }
    pub fn denominator(self) -> u32 {
        self.denominator
    }
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// QuickTime `nclc` colour tags (ITU-T H.273 code points).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorTags {
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
}
impl ColorTags {
    /// Primaries and transfer unspecified, BT.709 matrix: camera log encodings.
    pub const UNSPECIFIED: Self = Self {
        primaries: 2,
        transfer: 2,
        matrix: 1,
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frame_rates_are_exact_rationals() {
        for (fps, expected) in [
            (24., (24, 1)),
            (23.976, (24000, 1001)),
            (24000. / 1001., (24000, 1001)),
            (29.97, (30000, 1001)),
            (59.94, (60000, 1001)),
            (25., (25, 1)),
            (12.5, (25, 2)),
            (119.88, (120000, 1001)),
            (1000., (1000, 1)),
        ] {
            let rate = FrameRate::from_fps(fps).unwrap();
            assert_eq!((rate.numerator(), rate.denominator()), expected, "{fps}");
        }
        for fps in [0., 0.5, 1001., f64::NAN, f64::INFINITY] {
            assert!(FrameRate::from_fps(fps).is_err(), "{fps}");
        }
        assert!(FrameRate::new(0, 1).is_err());
    }
}
