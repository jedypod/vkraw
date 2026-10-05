//! Registered CPU algorithms; interpolation transfer is independently selectable.
mod dwi;
mod gdwi;
use crate::backend::DemosaicAlgorithm;
use anyhow::Result;
pub use dwi::{DWI, Dwi};
pub use gdwi::{GDWI, Gdwi};
pub static REGISTRY: [&dyn DemosaicAlgorithm; 2] = [&DWI, &GDWI];
pub fn lookup(name: &str) -> Result<&'static dyn DemosaicAlgorithm> {
    REGISTRY
        .iter()
        .copied()
        .find(|algorithm| algorithm.name() == name)
        .ok_or_else(|| anyhow::anyhow!("unknown demosaic algorithm: {name}"))
}
