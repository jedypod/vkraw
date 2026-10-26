//! Registered CPU algorithms; interpolation transfer is independently selectable.
mod ari;
mod ari_green;
mod ari_window;
mod dmod;
mod dmodx;
mod dwi;
mod gdwi;
mod half;
mod mhc;
mod mlri;
mod mlri_filter;
mod mlri_residual;
mod ri;
mod ri_filter;
use crate::{
    backend::{Algorithm, DemosaicAlgorithm},
    image::CfaKind,
};
use anyhow::{Context, Result};
pub use ari::{ARI, Ari};
pub use dmod::{DMOD, Dmod};
pub use dmodx::{DMODX, DeviceTables, Dmodx};
pub use dwi::{DWI, Dwi};
pub use gdwi::{GDWI, Gdwi};
pub use half::{HALF, Half};
pub use mhc::{MHC, Mhc};
pub use mlri::{MLRI, Mlri};
pub use ri::{RI, Ri};
use std::sync::Arc;
pub static REGISTRY: [&dyn DemosaicAlgorithm; 9] =
    [&DMOD, &DWI, &GDWI, &MLRI, &MHC, &RI, &ARI, &HALF, &DMODX];
pub fn lookup(name: &str) -> Result<&'static dyn DemosaicAlgorithm> {
    REGISTRY
        .iter()
        .copied()
        .find(|algorithm| algorithm.name() == name)
        .ok_or_else(|| anyhow::anyhow!("unknown demosaic algorithm: {name}"))
}
/// The default Bayer algorithm: DMOD followed by the default post-filter.
pub fn default_bayer() -> Algorithm {
    crate::postfilter::Filtered::wrap(Arc::new(DMOD), crate::postfilter::PostFilter::DEFAULT)
}
/// The algorithm frames of `kind` run when the configured one demosaics the
/// other kind: [`default_bayer`] for Bayer, otherwise the first registered
/// algorithm of `kind` with its default settings.
pub fn default_for(kind: CfaKind) -> Result<Algorithm> {
    match kind {
        CfaKind::Bayer => Ok(default_bayer()),
        CfaKind::XTrans => {
            let algorithm = REGISTRY
                .iter()
                .copied()
                .find(|a| a.descriptor().cfa == kind)
                .context("no X-Trans demosaic algorithm is registered")?;
            configure(algorithm, &algorithm.setting_values())
        }
    }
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
        input: &crate::image::CfaImage<crate::image::Interpolation>,
    ) -> Result<crate::image::RgbImage<crate::image::Interpolation>> {
        self.0.run_cpu(input)
    }
}
