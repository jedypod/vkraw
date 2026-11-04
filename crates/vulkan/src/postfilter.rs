//! The lowpass/sharpen post-filter on the device: rows into a scratch plane,
//! columns back, for each of the three planes before the inverse transfer.
use crate::gpu;
use bytemuck::{Pod, Zeroable};
use vkraw_core::{
    image::Size,
    postfilter::{PostFilter, Taps},
};
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    width: u32,
    height: u32,
    pad: [u32; 2],
    taps: [[f32; 4]; 3],
}
pub(crate) struct Pipelines {
    layout: wgpu::BindGroupLayout,
    passes: [wgpu::ComputePipeline; 2],
}
impl Pipelines {
    pub fn new(device: &wgpu::Device) -> Self {
        let layout = gpu::frame_layout(device, "post-filter", 1);
        let passes = gpu::pipelines(
            device,
            &layout,
            "post-filter",
            include_str!("postfilter.wgsl"),
            ["rows_pass", "cols_pass"],
        );
        Self { layout, passes }
    }
}
impl super::VulkanBackend {
    /// Filter `planes` in place through one shared scratch plane.
    pub(crate) fn dispatch_post_filter(
        &self,
        state: &crate::State,
        encoder: &mut wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        bytes: u64,
        filter: PostFilter,
    ) {
        let scratch = self.workspace_buffer(
            state,
            "post-filter scratch",
            bytes,
            wgpu::BufferUsages::STORAGE,
        );
        self.dispatch_taps(
            state,
            encoder,
            planes,
            size,
            &filter.taps(),
            &scratch,
            "post-filter",
        );
    }
    /// Filter `planes` in place by `taps` through `scratch`, a plane at
    /// least as large: the post-filter, or one of its split parts.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_taps(
        &self,
        state: &crate::State,
        encoder: &mut wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        taps: &Taps,
        scratch: &wgpu::Buffer,
        stage: &str,
    ) {
        let allocation = self.profile_allocation_started(state);
        let pipelines = self.post.get_or_init(|| Pipelines::new(&self.device));
        let params = Params {
            width: size.width as u32,
            height: size.height as u32,
            pad: [0; 2],
            taps: std::array::from_fn(|i| {
                std::array::from_fn(|j| taps.get(4 * i + j).copied().unwrap_or(0.))
            }),
        };
        let uniform = self.workspace_upload(
            state,
            "post-filter taps",
            bytemuck::bytes_of(&params),
            wgpu::BufferUsages::UNIFORM,
        );
        let group = |src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            gpu::group(
                self,
                state,
                &pipelines.layout,
                "post-filter pass",
                &[src, dst, &uniform],
            )
        };
        let groups: Vec<_> = planes
            .iter()
            .map(|plane| [group(plane, scratch), group(scratch, plane)])
            .collect();
        self.record_profile_allocation(state, allocation);
        let stage = self.profile_stage_started(state, encoder, || stage.into());
        for pair in &groups {
            for (pipeline, bindings) in pipelines.passes.iter().zip(pair) {
                let groups = gpu::tiles(size.width, size.height);
                gpu::dispatch(encoder, "post-filter", pipeline, bindings, &[], groups);
            }
        }
        self.profile_stage_finished(state, encoder, stage);
    }
}
