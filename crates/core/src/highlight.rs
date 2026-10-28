//! Extensible highlight reconstruction on the linear mosaic, before demosaic,
//! or on sources stored demosaiced, before white balance.
use crate::{
    backend::{ComputeBackend, Setting},
    image::{CfaImage, CfaKind, Linear, Rect, RgbImage},
};
use anyhow::Result;
use std::sync::Arc;
pub mod clipping;
mod gainmatch;
pub use gainmatch::{GAINMATCH, GainMatch};
pub mod rhi;
pub use rhi::{RHI, Rhi};
pub trait HighlightReconstruction: Send + Sync {
    /// Stable identifier.
    fn name(&self) -> &'static str;
    /// Short presentation name; defaults to the identifier.
    fn label(&self) -> &'static str {
        self.name()
    }
    /// One-sentence summary for choosers and tooltips.
    fn description(&self) -> &'static str {
        ""
    }
    /// Adjustable settings, in the order [`Self::configure`] takes values.
    fn settings(&self) -> &'static [Setting] {
        &[]
    }
    /// This method's current setting values, in [`Self::settings`] order.
    fn setting_values(&self) -> Vec<f64> {
        self.settings().iter().map(|s| s.default).collect()
    }
    /// A configured instance from validated `values` ([`Self::settings`]
    /// order). Registered methods implement it so applications can build
    /// them generically.
    fn configure(&self, _values: &[f64]) -> Result<Method> {
        anyhow::bail!("highlight method {} cannot be configured", self.name())
    }
    /// Whether development should prepare scene-derived clipping references.
    fn uses_clipping(&self) -> bool {
        true
    }
    /// Host scratch per photosite that admission reserves for
    /// [`Self::apply_cfa`] before the frame is decoded.
    fn scratch_bytes_per_pixel(&self) -> usize {
        0
    }
    /// Whether the linear CFA stage can run on a `kind` sensor.
    fn supports(&self, kind: CfaKind) -> bool {
        kind == CfaKind::Bayer
    }
    /// The linear CFA stage, before the demosaic transfer. `area` is the
    /// sensor's active area: photosites outside it are not image and must not
    /// inform repairs; methods that work per photosite may ignore it.
    /// `clipping` is in camera space; `gains` are the selected downstream
    /// white balance. `backend` may execute image-wide solves. Returns
    /// metadata measured from this frame (such as levels the method
    /// estimated), or None when the method has no CFA stage.
    fn apply_cfa(
        &self,
        _image: &mut CfaImage<Linear>,
        _area: Rect,
        _clipping: [f32; 3],
        _gains: [f32; 3],
        _backend: &dyn ComputeBackend,
    ) -> Result<Option<Vec<(String, String)>>> {
        Ok(None)
    }
    /// The stage on sources stored demosaiced, in camera space. `clipping`
    /// holds each channel's measured clip ([`clipping::rgb`]), None where the
    /// channel is unclipped. Returns measured metadata, or None when the
    /// method has no RGB stage.
    fn apply_rgb(
        &self,
        _image: &mut RgbImage<Linear>,
        _area: Rect,
        _clipping: [Option<f32>; 3],
        _gains: [f32; 3],
        _backend: &dyn ComputeBackend,
    ) -> Result<Option<Vec<(String, String)>>> {
        Ok(None)
    }
    /// True when admission should measure [`Self::scratch_bytes`] from the
    /// decoded CFA instead of reserving `scratch_bytes_per_pixel` up front.
    fn measures_scratch(&self) -> bool {
        false
    }
    /// Host scratch of [`Self::apply_cfa`] for this decoded frame
    /// (`measures_scratch`).
    fn scratch_bytes(
        &self,
        _image: &CfaImage<Linear>,
        _area: Rect,
        _clipping: [f32; 3],
    ) -> Result<usize> {
        Ok(0)
    }
    /// Host scratch of [`Self::apply_rgb`] for this decoded RGB source
    /// (`measures_scratch`).
    fn scratch_bytes_rgb(
        &self,
        _image: &RgbImage<Linear>,
        _area: Rect,
        _clipping: [Option<f32>; 3],
    ) -> Result<usize> {
        Ok(0)
    }
    /// Method settings recorded in output metadata.
    fn metadata(&self) -> Vec<(String, String)> {
        Vec::new()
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
    let method = REGISTRY
        .iter()
        .find(|method| method.name() == name)
        .ok_or_else(|| anyhow::anyhow!("unknown highlight method: {name}"))?;
    method.configure(&method.setting_values())
}
impl HighlightReconstruction for Off {
    fn name(&self) -> &'static str {
        "off"
    }
    fn label(&self) -> &'static str {
        "Off"
    }
    fn description(&self) -> &'static str {
        "No reconstruction: clipped samples are demosaiced as recorded."
    }
    fn configure(&self, values: &[f64]) -> Result<Method> {
        crate::backend::check_settings(self.settings(), values)?;
        Ok(Arc::new(Off))
    }
    fn uses_clipping(&self) -> bool {
        false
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
    #[test]
    fn every_registered_method_configures_from_its_own_defaults() {
        for method in REGISTRY {
            let defaults: Vec<f64> = method.settings().iter().map(|s| s.default).collect();
            assert_eq!(method.setting_values(), defaults, "{}", method.name());
            let configured = method.configure(&defaults).unwrap();
            assert_eq!(configured.name(), method.name());
            assert_eq!(configured.setting_values(), defaults);
            assert!(method.configure(&[f64::NAN; 9]).is_err());
        }
    }
}
