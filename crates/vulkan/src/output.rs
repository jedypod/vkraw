//! The colour epilogue of develop: white balance and the output matrix,
//! fused into the readback. Half-float output also rounds to binary16 and
//! downloads 6 instead of 12 bytes per pixel; float output colours the f32
//! planes in place and downloads 12, after turning them to the output
//! orientation when it is not the stored one.
//!
//! The device may contract a product and the sum it feeds into one FMA,
//! which moves a rare sample by a rounding step from the host's. Unfused,
//! the shaders round every product and sum on their own, so the samples
//! are the host's exactly, for a route that promises that.
use crate::gpu;
use bytemuck::{Pod, Zeroable};
use vkraw_core::{
    color::processing::PixelColor,
    image::{Orientation, Size},
};
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    n: u32,
    words: u32,
    groups_x: u32,
    /// 1 to round every product and sum as the host does.
    unfused: u32,
    gains: [f32; 4],
    matrix: [[f32; 4]; 3],
    /// The EXIF orientation of the output, then the planes' width and height.
    source: [u32; 4],
}
/// The binary16, orientation and colour functions the output kernels share.
pub(crate) const COMMON: &str = include_str!("output_common.wgsl");
/// Packed bytes: one flags word, then each plane's samples two per word.
pub(crate) fn packed_bytes(size: Size) -> u64 {
    4 + 3 * words(size) * 4
}
/// Bytes of the planes turned for float output: the pack's flags word
/// (unused), then three f32 planes.
pub(crate) fn oriented_bytes(size: Size) -> u64 {
    4 + 3 * size.pixels() as u64 * 4
}
pub(crate) fn words(size: Size) -> u64 {
    (size.pixels() as u64).div_ceil(2)
}
pub(crate) const NONFINITE: u32 = 1;
pub(crate) const OUT_OF_RANGE: u32 = 2;

/// A finite output sample beyond binary16. This is a property of the frame,
/// not a device failure: automatic backends report it instead of falling back.
#[derive(Debug)]
pub struct SampleRangeError;
impl std::fmt::Display for SampleRangeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "RGB sample is nonfinite or exceeds selected EXR sample range; use --sample-type float for values above 65504",
        )
    }
}
impl std::error::Error for SampleRangeError {}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ColorParams {
    n: u32,
    groups_x: u32,
    unfused: u32,
    pad: u32,
    gains: [f32; 4],
    matrix: [[f32; 4]; 3],
}

pub(crate) struct Pipelines {
    layout: wgpu::BindGroupLayout,
    pack: wgpu::ComputePipeline,
    orient: wgpu::ComputePipeline,
    color_layout: wgpu::BindGroupLayout,
    color: wgpu::ComputePipeline,
}
impl Pipelines {
    pub fn new(device: &wgpu::Device) -> Self {
        use gpu::Binding::{Read, Uniform, Write};
        let layout = gpu::layout(device, "half output", &[Read, Read, Read, Write, Uniform]);
        let [pack, orient] = gpu::pipelines(
            device,
            &layout,
            "half output",
            &include_str!("output.wgsl").replace("// OUTPUT_COMMON", COMMON),
            ["pack", "orient"],
        );
        let color_layout = gpu::layout(device, "float output", &[Write, Write, Write, Uniform]);
        let [color] = gpu::pipelines(
            device,
            &color_layout,
            "float output",
            include_str!("color.wgsl"),
            ["apply"],
        );
        Self {
            layout,
            pack,
            orient,
            color_layout,
            color,
        }
    }
}

impl super::VulkanBackend {
    /// Record the colour epilogue for float output, in place on the linear
    /// output planes, `unfused` as the module explains.
    pub(crate) fn dispatch_color(
        &self,
        state: &crate::State,
        encoder: &mut wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        color: &PixelColor,
        unfused: bool,
    ) -> anyhow::Result<()> {
        let pipelines = self.output.get_or_init(|| Pipelines::new(&self.device));
        let limits = &self.limits;
        let count = (size.pixels() as u64).div_ceil(256) as u32;
        let gx = count.min(limits.max_compute_workgroups_per_dimension);
        let gy = count.div_ceil(gx);
        anyhow::ensure!(
            gy <= limits.max_compute_workgroups_per_dimension,
            "float output dispatch exceeds device limit"
        );
        let row = |r: [f32; 3]| [r[0], r[1], r[2], 0.];
        let params = ColorParams {
            n: size.pixels() as u32,
            groups_x: gx,
            unfused: unfused.into(),
            pad: 0,
            gains: row(color.gains),
            matrix: color.matrix.map(row),
        };
        let uniform = self.workspace_upload(
            state,
            "float output parameters",
            bytemuck::bytes_of(&params),
            wgpu::BufferUsages::UNIFORM,
        );
        let bindings = gpu::group(
            self,
            state,
            &pipelines.color_layout,
            "float output",
            &[planes[0], planes[1], planes[2], &uniform],
        );
        let stage = self.profile_stage_started(state, encoder, || "output/float".into());
        gpu::dispatch(
            encoder,
            "float output",
            &pipelines.color,
            &bindings,
            &[],
            [gx, gy],
        );
        self.profile_stage_finished(state, encoder, stage);
        Ok(())
    }
    /// Record the fused colour/pack stage over linear output planes of
    /// `size`, packed in `orientation`, `unfused` as the module explains.
    /// Returns the packed buffer; its first word must be zero before the
    /// dispatch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_half(
        &self,
        state: &crate::State,
        encoder: &mut wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        color: &PixelColor,
        orientation: Orientation,
        unfused: bool,
    ) -> anyhow::Result<wgpu::Buffer> {
        let pipelines = self.output.get_or_init(|| Pipelines::new(&self.device));
        let words = words(size);
        let limits = &self.limits;
        let count = words.div_ceil(256) as u32;
        let gx = count.min(limits.max_compute_workgroups_per_dimension);
        let gy = count.div_ceil(gx);
        anyhow::ensure!(
            gy <= limits.max_compute_workgroups_per_dimension,
            "half output dispatch exceeds device limit"
        );
        let row = |r: [f32; 3]| [r[0], r[1], r[2], 0.];
        let params = Params {
            n: size.pixels() as u32,
            words: words as u32,
            groups_x: gx,
            unfused: unfused.into(),
            gains: row(color.gains),
            matrix: color.matrix.map(row),
            source: [
                orientation.0.into(),
                size.width as u32,
                size.height as u32,
                0,
            ],
        };
        let uniform = self.workspace_upload(
            state,
            "half output parameters",
            bytemuck::bytes_of(&params),
            wgpu::BufferUsages::UNIFORM,
        );
        let packed = self.workspace_buffer(
            state,
            "half RGB",
            packed_bytes(size),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        let bindings = gpu::group(
            self,
            state,
            &pipelines.layout,
            "half output",
            &[planes[0], planes[1], planes[2], &packed, &uniform],
        );
        encoder.clear_buffer(&packed, 0, Some(4));
        let stage = self.profile_stage_started(state, encoder, || "output/half".into());
        gpu::dispatch(
            encoder,
            "half output",
            &pipelines.pack,
            &bindings,
            &[],
            [gx, gy],
        );
        self.profile_stage_finished(state, encoder, stage);
        Ok(packed)
    }
    /// Record the turn of the f32 output planes of `size` to `orientation`,
    /// which must not be the stored one. Returns a buffer of
    /// [`oriented_bytes`]: after its first word, three planes of the
    /// output's size.
    pub(crate) fn dispatch_orient(
        &self,
        state: &crate::State,
        encoder: &mut wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        orientation: Orientation,
    ) -> anyhow::Result<wgpu::Buffer> {
        let pipelines = self.output.get_or_init(|| Pipelines::new(&self.device));
        let limits = &self.limits;
        let count = (size.pixels() as u64).div_ceil(256) as u32;
        let gx = count.min(limits.max_compute_workgroups_per_dimension);
        let gy = count.div_ceil(gx);
        anyhow::ensure!(
            gy <= limits.max_compute_workgroups_per_dimension,
            "float output dispatch exceeds device limit"
        );
        let params = Params {
            n: size.pixels() as u32,
            words: 0,
            groups_x: gx,
            unfused: 0,
            gains: [0.; 4],
            matrix: [[0.; 4]; 3],
            source: [
                orientation.0.into(),
                size.width as u32,
                size.height as u32,
                0,
            ],
        };
        let uniform = self.workspace_upload(
            state,
            "float orient parameters",
            bytemuck::bytes_of(&params),
            wgpu::BufferUsages::UNIFORM,
        );
        let turned = self.workspace_buffer(
            state,
            "oriented RGB",
            oriented_bytes(size),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let bindings = gpu::group(
            self,
            state,
            &pipelines.layout,
            "float orient",
            &[planes[0], planes[1], planes[2], &turned, &uniform],
        );
        let stage = self.profile_stage_started(state, encoder, || "output/orient".into());
        gpu::dispatch(
            encoder,
            "float orient",
            &pipelines.orient,
            &bindings,
            &[],
            [gx, gy],
        );
        self.profile_stage_finished(state, encoder, stage);
        Ok(turned)
    }
}
