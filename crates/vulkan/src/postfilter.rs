//! The lowpass/sharpen post-filter on the device: rows into a scratch plane,
//! columns back, for each of the three planes before the inverse transfer.
use bytemuck::{Pod, Zeroable};
use vkraw_core::{image::Size, postfilter::PostFilter};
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
        let entries: Vec<_> = (0..3)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 2 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: binding == 0,
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post-filter"),
            entries: &entries,
        });
        let passes = super::mlri::pipelines(
            device,
            &layout,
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
        let allocation = self.profile_allocation_started();
        let pipelines = self.post.get_or_init(|| Pipelines::new(&self.device));
        let taps = filter.taps();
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
        let scratch = self.workspace_buffer(
            state,
            "post-filter scratch",
            bytes,
            wgpu::BufferUsages::STORAGE,
        );
        let group = |src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            self.workspace_group(
                state,
                &wgpu::BindGroupDescriptor {
                    label: Some("post-filter pass"),
                    layout: &pipelines.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: src.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: dst.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: uniform.as_entire_binding(),
                        },
                    ],
                },
            )
        };
        let groups: Vec<_> = planes
            .iter()
            .map(|plane| [group(plane, &scratch), group(&scratch, plane)])
            .collect();
        self.record_profile_allocation(allocation);
        let stage = self.profile_stage_started(encoder, || "post-filter".into());
        for pair in &groups {
            for (pipeline, bindings) in pipelines.passes.iter().zip(pair) {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("post-filter"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, bindings, &[]);
                pass.dispatch_workgroups(
                    size.width.div_ceil(16) as u32,
                    size.height.div_ceil(16) as u32,
                    1,
                );
            }
        }
        self.profile_stage_finished(encoder, stage);
    }
}
