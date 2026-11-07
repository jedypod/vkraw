//! Clip frames decoded and developed on the GPU in one submission
//! ([`vkraw_core::backend::ComputeBackend::try_develop_deferred`]): a
//! decoder's adapter records its decode into buffers of the frame's lease
//! (Blackmagic RAW: [`crate::braw`]), the planes are normalized in place as
//! the host normalizes them, and [`VulkanBackend::read_rgb`]'s tail (lateral
//! CA with a known solve, colour, orientation and half rounding) follows, so
//! only the output is read back.
//!
//! The host normalizes with an f32 division, which GPUs do not round
//! correctly (Vulkan allows 2.5 ulp), so the output equals the host develop's
//! to that precision rather than bit for bit.
use crate::{VulkanBackend, gpu, lateral_ca, output};
use anyhow::Result;
use vkraw_core::{
    backend::{DecodeJob, GpuDeveloped},
    color::processing::PixelColor,
    encoding::ExrSampleType,
    image::{Orientation, Size},
    lateral_ca::Correction,
    trace::Route,
};

/// Bytes of the tail's parameter blocks beyond those
/// [`lateral_ca::device_bytes`] counts: the output stage's and the
/// normalization's.
const PARAMETERS: u64 = 512;
const WORKGROUP: u32 = 256;

pub(crate) struct Pipelines {
    layout: wgpu::BindGroupLayout,
    normalize: wgpu::ComputePipeline,
}
impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        use gpu::Binding::{Uniform, Write};
        let layout = gpu::layout(device, "decoded", &[Write, Uniform]);
        let [normalize] = gpu::pipelines(
            device,
            &layout,
            "decoded",
            include_str!("decoded.wgsl"),
            ["normalize"],
        );
        Self { layout, normalize }
    }
}

/// Bytes the tail of a deferred develop of a frame of `size`, whose f32
/// planes are `plane` bytes each, takes after the decode: the lateral CA
/// correction's workspace with `lateral`, then for half output the packed
/// planes and their readback, or the three f32 planes' readback.
pub(crate) fn tail_bytes(size: Size, plane: u64, half: bool, lateral: bool) -> Option<u64> {
    let lateral = match lateral {
        true => u64::try_from(lateral_ca::device_bytes(size, false)?).ok()?,
        false => 0,
    };
    let output = match half {
        true => output::packed_bytes(size).checked_mul(2)?,
        false => plane.checked_mul(3)?,
    };
    lateral.checked_add(output)?.checked_add(PARAMETERS)
}

/// What a deferred develop asks of the tail: the output's orientation,
/// colour, sample type and lateral CA correction.
pub(crate) struct Develop<'a> {
    pub orientation: Orientation,
    pub color: &'a PixelColor,
    pub sample_type: ExrSampleType,
    pub correction: Option<Correction>,
}
impl Develop<'_> {
    /// Whether the output is packed to half floats on the GPU: half output
    /// whose packed planes fit one binding; beyond it the host rounds, as
    /// for a demosaic.
    pub(crate) fn half(&self, size: Size, limits: &wgpu::Limits) -> bool {
        self.sample_type == ExrSampleType::Half
            && output::packed_bytes(size)
                <= u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size)
    }
}

impl VulkanBackend {
    /// [`vkraw_core::backend::ComputeBackend::try_develop_deferred`] for
    /// each decoder this backend decodes.
    pub(crate) fn gpu_develop_deferred(
        &self,
        job: &DecodeJob,
        develop: Develop<'_>,
        route: &mut Route,
    ) -> Result<Option<GpuDeveloped>> {
        match job {
            DecodeJob::Braw {
                sample,
                params,
                crop,
                black,
                white,
            } => self.develop_braw_deferred(
                sample,
                params,
                *crop,
                (*black, *white),
                develop,
                None,
                route,
            ),
        }
    }

    /// Record the normalization of `planes`, each of `pixels` samples, to
    /// `(v − black) / (white − black)` into `encoder`.
    pub(crate) fn dispatch_normalize(
        &self,
        state: &crate::State,
        encoder: &mut wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        pixels: usize,
        (black, white): (f32, f32),
    ) -> Result<()> {
        let count = u32::try_from(pixels)?;
        let range = white - black;
        anyhow::ensure!(
            range.is_finite() && range > 0. && white > 0.,
            "invalid normalization scale"
        );
        if black == 0. && range == 1. {
            return Ok(());
        }
        let groups = count.div_ceil(WORKGROUP);
        let gx = groups.min(self.limits.max_compute_workgroups_per_dimension);
        let gy = groups.div_ceil(gx);
        let parameters = self.workspace_upload(
            state,
            "normalize parameters",
            bytemuck::cast_slice(&[count, gx * WORKGROUP, black.to_bits(), range.to_bits()]),
            wgpu::BufferUsages::UNIFORM,
        );
        let pipelines = self.decoded.get_or_init(|| Pipelines::new(&self.device));
        for plane in planes {
            let bindings = gpu::group(
                self,
                state,
                &pipelines.layout,
                "normalize",
                &[plane, &parameters],
            );
            gpu::dispatch(
                encoder,
                "normalize",
                &pipelines.normalize,
                &bindings,
                &[],
                [gx, gy],
            );
        }
        Ok(())
    }
}
