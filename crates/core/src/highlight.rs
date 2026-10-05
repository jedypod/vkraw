use crate::{
    backend::{Parameter, Requirements},
    image::{BayerPattern, Linear, RgbImage},
};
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
}
pub struct Blend;
pub struct Off;
pub static BLEND: Blend = Blend;
pub static OFF: Off = Off;
pub static REGISTRY: [&dyn HighlightReconstruction; 2] = [&BLEND, &OFF];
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
}
#[cfg(test)]
mod tests {
    use super::*;
}
