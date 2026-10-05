//! Backend contracts: algorithms declare their working set before admission.
use crate::image::{BayerImage, BayerPattern, Interpolation, RgbImage, Size};
use anyhow::Result;

#[derive(Debug, Clone, Copy)]
pub struct Parameter {
    pub name: &'static str,
    pub default: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct Requirements {
    pub radius: usize,
    pub local: bool,
    pub scratch_bytes_per_pixel: usize,
    pub patterns: &'static [BayerPattern],
}

pub trait DemosaicAlgorithm: Send + Sync {
    fn name(&self) -> &'static str;
    fn parameters(&self) -> &'static [Parameter] {
        &[]
    }
    fn requirements(&self) -> Requirements;
    fn run_cpu(&self, input: &BayerImage<Interpolation>) -> Result<RgbImage<Interpolation>>;
}

pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn supports(&self, algorithm: &dyn DemosaicAlgorithm) -> bool;
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize>;
    fn demosaic(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<Interpolation>,
    ) -> Result<RgbImage<Interpolation>>;
}

pub struct CpuBackend;
impl ComputeBackend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }
    fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
        true
    }
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
        // Mosaic + RGB + declared scratch. Includes scratch for both chroma planes.
        let per_pixel = 16usize
            .checked_add(algorithm.requirements().scratch_bytes_per_pixel)
            .ok_or_else(|| anyhow::anyhow!("working set size overflow"))?;
        size.pixels()
            .checked_mul(per_pixel)
            .ok_or_else(|| anyhow::anyhow!("working set size overflow"))
    }
    fn demosaic(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<Interpolation>,
    ) -> Result<RgbImage<Interpolation>> {
        anyhow::ensure!(
            algorithm.requirements().patterns.contains(&input.pattern),
            "algorithm does not support this CFA"
        );
        let out = algorithm.run_cpu(input)?;
        out.ensure_finite()?;
        Ok(out)
    }
}
