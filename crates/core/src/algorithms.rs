//! Registered CPU algorithms; interpolation transfer is independently selectable.
mod dmod;
mod dmodx;
mod dwi;
mod gdwi;
mod half;
mod halfcd;
mod mhc;
mod mlri;
mod mlri_filter;
mod mlri_residual;
mod ri;
mod ri_filter;
use crate::backend::{Algorithm, DemosaicAlgorithm};
use anyhow::Result;
pub use dmod::{DMOD, Dmod};
pub use dmodx::{DMODX, DeviceTables, Dmodx};
pub use dwi::{DWI, Dwi};
pub use gdwi::{GDWI, Gdwi};
pub use half::{HALF, HALFX, Half};
pub use halfcd::{HALFCD, HalfColourDifference};
pub use mhc::{MHC, Mhc};
pub use mlri::{MLRI, Mlri};
pub use ri::{RI, Ri};
use std::sync::Arc;
pub static REGISTRY: [&dyn DemosaicAlgorithm; 8] =
    [&DMOD, &DWI, &GDWI, &MLRI, &MHC, &RI, &HALF, &HALFCD];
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
/// The algorithm X-Trans frames run in place of `configured`, a Bayer
/// algorithm: half size's X-Trans form when a half-size algorithm (`half`
/// or `halfcd`) is configured, otherwise DMOD's X-Trans form, which has no
/// settings; either followed by the configured algorithm's post-filter.
pub fn xtrans(configured: &Algorithm) -> Algorithm {
    let base: Algorithm = if configured.descriptor().downsample == 2 {
        Arc::new(Static(&HALFX))
    } else {
        Arc::new(DMODX)
    };
    match configured.post_filter() {
        Some(filter) => crate::postfilter::Filtered::wrap(base, filter),
        None => base,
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
