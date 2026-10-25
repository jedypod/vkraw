//! Registered CPU algorithms; interpolation transfer is independently selectable.
mod ari;
mod ari_green;
mod ari_window;
mod dmod;
mod dwi;
mod gdwi;
mod half;
mod mhc;
mod mlri;
mod mlri_filter;
mod mlri_residual;
mod ri;
mod ri_filter;
use crate::backend::{Algorithm, DemosaicAlgorithm};
use anyhow::Result;
pub use ari::{ARI, Ari};
pub use dmod::{DMOD, Dmod};
pub use dwi::{DWI, Dwi};
pub use gdwi::{GDWI, Gdwi};
pub use half::{HALF, Half};
pub use mhc::{MHC, Mhc};
pub use mlri::{MLRI, Mlri};
pub use ri::{RI, Ri};
use std::sync::Arc;
pub static REGISTRY: [&dyn DemosaicAlgorithm; 8] =
    [&DMOD, &DWI, &GDWI, &MLRI, &MHC, &RI, &ARI, &HALF];
pub fn lookup(name: &str) -> Result<&'static dyn DemosaicAlgorithm> {
    REGISTRY
        .iter()
        .copied()
        .find(|algorithm| algorithm.name() == name)
        .ok_or_else(|| anyhow::anyhow!("unknown demosaic algorithm: {name}"))
}
/// A registered algorithm configured with `values` ([`DemosaicAlgorithm::settings`]
/// order). Algorithms without settings are shared statics.
pub fn configure(algorithm: &'static dyn DemosaicAlgorithm, values: &[f64]) -> Result<Algorithm> {
    if algorithm.settings().is_empty() {
        crate::backend::check_settings(&[], values)?;
        return Ok(Arc::new(Static(algorithm)));
    }
    algorithm.configure(values)
}
/// A shared static behind an [`Algorithm`].
struct Static(&'static dyn DemosaicAlgorithm);
impl DemosaicAlgorithm for Static {
    fn name(&self) -> &'static str {
        self.0.name()
    }
    fn label(&self) -> &'static str {
        self.0.label()
    }
    fn description(&self) -> &'static str {
        self.0.description()
    }
    fn parameters(&self) -> &'static [crate::backend::Parameter] {
        self.0.parameters()
    }
    fn descriptor(&self) -> crate::backend::Descriptor {
        self.0.descriptor()
    }
    fn run_cpu(
        &self,
        input: &crate::image::BayerImage<crate::image::Interpolation>,
    ) -> Result<crate::image::RgbImage<crate::image::Interpolation>> {
        self.0.run_cpu(input)
    }
}
