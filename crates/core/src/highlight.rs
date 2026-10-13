//! Extensible RGB and pre-demosaic Bayer highlight reconstruction.
use crate::{
    backend::{Parameter, Requirements},
    image::{BayerImage, BayerPattern, Linear, RgbImage},
};
pub mod minrest;
pub use minrest::{MINREST, Minrest};
mod opposed;
pub use opposed::{OPPOSED, Opposed};
use anyhow::{Result, ensure};
use rayon::prelude::*;
pub trait HighlightReconstruction: Send + Sync {
    fn name(&self) -> &'static str;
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
    /// Return true when handled, so the pipeline skips RGB reconstruction.
    fn apply_bayer(&self, _: &mut BayerImage<Linear>, _: [f32; 3], _: [f32; 3]) -> Result<bool> {
        Ok(false)
    }
    /// Backend-aware Bayer stage; iterative methods consume the explicit solve
    /// budget. Existing methods retain their original implementation.
    fn apply_bayer_with_backend(
        &self,
        image: &mut BayerImage<Linear>,
        clipping: [f32; 3],
        gains: [f32; 3],
        _: &dyn crate::backend::ComputeBackend,
        _: minrest::Settings,
    ) -> Result<bool> {
        self.apply_bayer(image, clipping, gains)
    }
    /// Optional pointwise form for fused color processing. Image-wide or custom
    /// methods keep their ordinary apply path unless they explicitly opt in.
    fn compile_pixel(&self, _: [f32; 3]) -> Result<Option<PixelHighlight>> {
        Ok(None)
    }
}
#[derive(Clone, Copy)]
pub struct PixelHighlight {
    thresholds: Option<Thresholds>,
}
impl PixelHighlight {
    pub fn apply(self, pixel: [f32; 3]) -> [f32; 3] {
        self.thresholds.map_or(pixel, |t| t.pixel(pixel))
    }
}
pub struct Blend;
pub struct Off;
pub static BLEND: Blend = Blend;
pub static OFF: Off = Off;
pub static REGISTRY: [&dyn HighlightReconstruction; 4] = [&MINREST, &BLEND, &OPPOSED, &OFF];
pub fn lookup(name: &str) -> Result<&'static dyn HighlightReconstruction> {
    REGISTRY
        .iter()
        .copied()
        .find(|method| method.name() == name)
        .ok_or_else(|| anyhow::anyhow!("unknown highlight method: {name}"))
}
impl HighlightReconstruction for Off {
    fn name(&self) -> &'static str {
        "off"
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
}
