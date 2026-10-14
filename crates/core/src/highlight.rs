//! Extensible RGB and pre-demosaic Bayer highlight reconstruction.
use crate::{
    backend::{ComputeBackend, Parameter, Requirements},
    image::{BayerImage, BayerPattern, Linear, RgbImage},
};
use std::sync::Arc;
pub mod clipping;
mod gainmatch;
pub use gainmatch::{GAINMATCH, GainMatch};
pub mod minrest;
pub use minrest::{MINREST, Minrest};
mod opposed;
pub use opposed::{OPPOSED, Opposed};
use anyhow::{Result, ensure};
use rayon::prelude::*;
pub trait HighlightReconstruction: Send + Sync {
    fn name(&self) -> &'static str;
    /// Whether development should prepare scene-derived clipping references.
    fn uses_clipping(&self) -> bool {
        true
    }
    fn parameters(&self) -> &'static [Parameter] {
        &[]
    }
    fn requirements(&self) -> Requirements {
        Requirements {
            radius: 0,
            local: true,
            scratch_bytes_per_pixel: 0,
            patterns: &BayerPattern::ALL,
        }
    }
    fn apply(&self, image: &mut RgbImage<Linear>, clipping: [f32; 3]) -> Result<()>;
    /// Optional linear Bayer stage, before the demosaic transfer. `clipping`
    /// is in camera space; `gains` are the selected downstream white balance.
    /// `backend` may execute image-wide solves. Return true when handled, so
    /// the pipeline skips RGB reconstruction.
    fn apply_bayer(
        &self,
        _: &mut BayerImage<Linear>,
        _: [f32; 3],
        _: [f32; 3],
        _: &dyn ComputeBackend,
    ) -> Result<bool> {
        Ok(false)
    }
    /// True when admission should measure [`Self::scratch_bytes`] from the
    /// decoded CFA instead of reserving `scratch_bytes_per_pixel` up front.
    fn measures_scratch(&self) -> bool {
        false
    }
    /// Bayer-stage host scratch for this decoded frame (`measures_scratch`).
    fn scratch_bytes(&self, _: &BayerImage<Linear>, _: [f32; 3]) -> Result<usize> {
        Ok(0)
    }
    /// Method settings recorded in output metadata.
    fn metadata(&self) -> Vec<(String, String)> {
        Vec::new()
    }
    /// Optional pointwise form for fused color processing. Image-wide or custom
    /// methods keep their ordinary apply path unless they explicitly opt in.
    fn compile_pixel(&self, _: [f32; 3]) -> Result<Option<PixelHighlight>> {
        Ok(None)
    }
    /// Whether any RGB stage after demosaicing is pointwise, so tiled frames
    /// can finish colour per tile. Methods that always reconstruct the Bayer
    /// mosaic have no RGB stage and return true.
    fn pointwise_rgb(&self) -> bool {
        self.compile_pixel([1.; 3])
            .is_ok_and(|pixel| pixel.is_some())
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelHighlight {
    thresholds: Option<Thresholds>,
}
impl PixelHighlight {
    /// Leaves every pixel unchanged.
    pub const IDENTITY: Self = Self { thresholds: None };
    /// True when the pointwise stage leaves every pixel unchanged.
    pub fn is_identity(self) -> bool {
        self.thresholds.is_none()
    }
    pub fn apply(self, pixel: [f32; 3]) -> [f32; 3] {
        self.thresholds.map_or(pixel, |t| t.pixel(pixel))
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Blend;
#[derive(Clone, Copy, Debug, Default)]
pub struct Off;
pub static BLEND: Blend = Blend;
pub static OFF: Off = Off;
/// A configured method; minrest and gainmatch carry their own settings.
pub type Method = Arc<dyn HighlightReconstruction>;
pub static REGISTRY: [&dyn HighlightReconstruction; 5] =
    [&MINREST, &BLEND, &OPPOSED, &GAINMATCH, &OFF];
/// A registered method with default settings.
pub fn lookup(name: &str) -> Result<Method> {
    Ok(match name {
        "minrest" => Arc::new(MINREST),
        "blend" => Arc::new(Blend),
        "opposed" => Arc::new(Opposed),
        "gainmatch" => Arc::new(GAINMATCH),
        "off" => Arc::new(Off),
        _ => anyhow::bail!("unknown highlight method: {name}"),
    })
}
impl HighlightReconstruction for Off {
    fn name(&self) -> &'static str {
        "off"
    }
    fn uses_clipping(&self) -> bool {
        false
    }
    fn apply(&self, _: &mut RgbImage<Linear>, _: [f32; 3]) -> Result<()> {
        Ok(())
    }
    fn compile_pixel(&self, _: [f32; 3]) -> Result<Option<PixelHighlight>> {
        Ok(Some(PixelHighlight { thresholds: None }))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_registered_method_looks_up_by_name() {
        for method in REGISTRY {
            assert_eq!(lookup(method.name()).unwrap().name(), method.name());
        }
        assert!(lookup("missing").is_err());
    }
}
