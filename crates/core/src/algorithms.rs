//! Registered CPU algorithms; interpolation transfer is independently selectable.
mod ari;
mod ari_green;
mod ari_window;
mod dwi;
mod gdwi;
mod half;
mod mhc;
mod mlri;
mod mlri_filter;
mod mlri_residual;
mod ri;
mod ri_filter;
use crate::backend::DemosaicAlgorithm;
use anyhow::Result;
pub use ari::{ARI, Ari};
pub use dwi::{DWI, Dwi};
pub use gdwi::{GDWI, Gdwi};
pub use half::{HALF, Half};
pub use mhc::{MHC, Mhc};
pub use mlri::{MLRI, Mlri};
pub use ri::{RI, Ri};
pub static REGISTRY: [&dyn DemosaicAlgorithm; 7] = [&DWI, &GDWI, &MLRI, &MHC, &RI, &ARI, &HALF];
pub fn lookup(name: &str) -> Result<&'static dyn DemosaicAlgorithm> {
    REGISTRY
        .iter()
        .copied()
        .find(|algorithm| algorithm.name() == name)
        .ok_or_else(|| anyhow::anyhow!("unknown demosaic algorithm: {name}"))
}
