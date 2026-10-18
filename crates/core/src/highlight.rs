//! Extensible RGB and pre-demosaic Bayer highlight reconstruction.
use crate::{
    backend::{ComputeBackend, Parameter, Requirements},
    image::{BayerImage, BayerPattern, Linear, Rect, RgbImage},
};
use anyhow::Result;
use std::sync::Arc;
pub mod clipping;
mod gainmatch;
pub use gainmatch::{GAINMATCH, GainMatch};
pub mod rhi;
pub use rhi::{RHI, Rhi};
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
    /// [`Self::apply_bayer`] restricted to `area`, the sensor's active area:
    /// photosites outside it are not image and must not inform repairs.
    /// Methods that work per photosite may ignore it.
    fn apply_bayer_within(
        &self,
        image: &mut BayerImage<Linear>,
        _area: Rect,
        clipping: [f32; 3],
        gains: [f32; 3],
        backend: &dyn ComputeBackend,
    ) -> Result<bool> {
        self.apply_bayer(image, clipping, gains, backend)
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
    /// [`Self::scratch_bytes`] for [`Self::apply_bayer_within`].
    fn scratch_bytes_within(
        &self,
        image: &BayerImage<Linear>,
        _area: Rect,
        clipping: [f32; 3],
    ) -> Result<usize> {
        self.scratch_bytes(image, clipping)
    }
    /// Method settings recorded in output metadata.
    fn metadata(&self) -> Vec<(String, String)> {
        Vec::new()
    }
    /// Whether the method leaves demosaiced RGB unchanged, so backends can
    /// fuse white balance and gamut into demosaic output and tiled frames can
    /// finish colour per tile. Methods that always reconstruct the Bayer
    /// mosaic have no RGB stage and return true. Others keep the ordinary
    /// apply path.
    fn rgb_identity(&self) -> bool {
        false
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Off;
pub static OFF: Off = Off;
/// A configured method; RHI and gainmatch carry their own settings.
pub type Method = Arc<dyn HighlightReconstruction>;
pub static REGISTRY: [&dyn HighlightReconstruction; 3] = [&RHI, &GAINMATCH, &OFF];
/// A registered method with default settings.
pub fn lookup(name: &str) -> Result<Method> {
    Ok(match name {
        "rhi" => Arc::new(RHI),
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
    fn rgb_identity(&self) -> bool {
        true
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
