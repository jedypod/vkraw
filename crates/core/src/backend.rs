//! Backend contracts: algorithms declare their working set before admission.
use crate::image::{BayerImage, BayerPattern, Interpolation, Linear, RgbImage, Size};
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
    /// Complete dependency radius, including chained passes and iteration
    /// selection. Algorithms without a proven finite bound remain untiled.
    fn tiling_radius(&self) -> Option<usize> {
        let requirements = self.requirements();
        requirements.local.then_some(requirements.radius)
    }
    fn run_cpu(&self, input: &BayerImage<Interpolation>) -> Result<RgbImage<Interpolation>>;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ResourceEstimate {
    pub host_bytes: usize,
    pub workspace_bytes: usize,
    pub device_bytes: usize,
}

pub trait ComputeBackend: Send + Sync {
    /// Solve a compact scalar highlight system. CPU fallback is the default;
    /// Vulkan executes the same prepared hierarchy without demosaicing it.
    fn solve_minrest(
        &self,
        system: &crate::highlight::minrest::solver::System,
        settings: crate::highlight::minrest::Settings,
    ) -> Result<Vec<f32>> {
        system.solve_cpu(settings)
    }
    fn supports_transfer(
        &self,
        _: &dyn DemosaicAlgorithm,
        _: &dyn crate::transfer::DemosaicTransfer,
    ) -> bool {
        false
    }
    /// Linear Bayer to linear RGB without modifying the original host input.
    /// None requests the ordinary CPU transfer wrapper, also after auto fallback.
    fn try_demosaic_with_transfer(
        &self,
        _: &dyn DemosaicAlgorithm,
        _: &BayerImage<Linear>,
        _: &dyn crate::transfer::DemosaicTransfer,
    ) -> Result<Option<RgbImage<Linear>>> {
        Ok(None)
    }
    fn name(&self) -> &'static str;
    fn supports(&self, algorithm: &dyn DemosaicAlgorithm) -> bool;
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize>;
    fn resources(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<ResourceEstimate> {
        Ok(ResourceEstimate {
            host_bytes: self.working_bytes(size, algorithm)?,
            ..Default::default()
        })
    }
    fn cached_workspace_bytes(&self) -> usize {
        0
    }
    /// Trim idle storage to the admitted processing allowance, on the processing
    /// thread before execution (never from decoder admission).
    fn trim_workspace(&self, _: usize, _: Size) {}
    /// Release idle retained storage before allocation retries or CPU fallback.
    fn release_workspace(&self) {}
    /// Binding, dispatch and optional device-memory limits. Core tiling uses
    /// this independently of the complete pipeline's host-memory reservation.
    fn validate_frame(&self, _: Size, _: &dyn DemosaicAlgorithm) -> Result<()> {
        Ok(())
    }
    /// Only resource failures may be retried using smaller tiles.
    fn is_memory_error(&self, _: &anyhow::Error) -> bool {
        false
    }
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
    fn resources(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<ResourceEstimate> {
        let host_bytes = size
            .pixels()
            .checked_mul(16)
            .ok_or_else(|| anyhow::anyhow!("host size overflow"))?;
        Ok(ResourceEstimate {
            host_bytes,
            workspace_bytes: self.working_bytes(size, algorithm)? - host_bytes,
            device_bytes: 0,
        })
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
