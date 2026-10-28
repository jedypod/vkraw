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
    pub fn numerator(self) -> u32 {
        self.numerator
    }
    pub fn denominator(self) -> u32 {
        self.denominator
    }
}

/// QuickTime `nclc` colour tags (ITU-T H.273 code points).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorTags {
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
}
