//! Reciprocal green fits with stage-specific layouts (at most eight storage
//! bindings, no binding wider than sixteen bytes per pixel).
use std::num::NonZeroU64;
use wgpu::{BindGroup, BindGroupLayout, Buffer, ComputePipeline, Device};

pub(crate) struct GreenFilters {
    layouts: [BindGroupLayout; 5],
    pub pipelines: [[ComputePipeline; 5]; 2],
}
pub(crate) fn layout(device: &Device, count: u32) -> BindGroupLayout {
    stage_layout(device, &vec![false; count as usize])
}
pub(crate) fn stage_layout(device: &Device, read_only: &[bool]) -> BindGroupLayout {
    let mut entries: Vec<_> = (0..read_only.len() as u32)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage {
                    read_only: read_only[binding as usize],
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: 8,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: NonZeroU64::new(48),
        },
        count: None,
    });
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("ARI stage layout"),
        entries: &entries,
    })
}
pub(crate) fn group(
    backend: &crate::VulkanBackend,
    layout: &BindGroupLayout,
    uniform: &Buffer,
    buffers: &[&Buffer],
) -> BindGroup {
    let mut entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(binding, b)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    entries.push(wgpu::BindGroupEntry {
        binding: 8,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: uniform,
            offset: 0,
            size: NonZeroU64::new(48),
        }),
    });
    backend.workspace_group(&wgpu::BindGroupDescriptor {
        label: Some("ARI stage"),
        layout,
        entries: &entries,
    })
}
impl GreenFilters {
    pub fn new(device: &Device, precision: crate::GpuPrecision) -> Self {
        let layouts = [
            &[true, true, false, false, false, false, false][..],
            &[true, true, true, true, true, false, false, false][..],
            &[true, true, true, false, false, false][..],
            &[true, true, true, true, false, false][..],
            &[true, false][..],
        ]
        .map(|reads| stage_layout(device, reads));
        let bodies = if precision != crate::GpuPrecision::Float64 {
            [
                include_str!("ari_moments_float32.wgsl"),
                include_str!("ari_fit_float32.wgsl"),
                include_str!("ari_models_float32.wgsl"),
                include_str!("ari_evaluate_float32.wgsl"),
                include_str!("ari_laplacians.wgsl"),
            ]
        } else {
            [
                include_str!("ari_moments.wgsl"),
                include_str!("ari_fit.wgsl"),
                include_str!("ari_models.wgsl"),
                include_str!("ari_evaluate.wgsl"),
                include_str!("ari_laplacians.wgsl"),
            ]
        };
        let pipelines = std::array::from_fn(|lap| {
            std::array::from_fn(|i| {
                // RI needs only five moments. Specialize at shader construction so
                // shared storage and the reduction loops exclude the slope fields.
                let body = if lap == 0 && i < 2 {
                    bodies[i]
                        .replace("const FIELDS:u32=9;", "const FIELDS:u32=5;")
                        .replace("if(params.lap==1)", "if(false)")
                } else {
                    bodies[i].replace("if(params.lap==1)", "if(true)")
                };
                let source = super::precision::shader(
                    &format!(
                        "{}\n{}\n{}\n{body}",
                        include_str!("ari_shared.wgsl"),
                        if precision != crate::GpuPrecision::Float64 {
                            include_str!("paired.wgsl")
                        } else {
                            ""
                        },
                        if precision != crate::GpuPrecision::Float64 {
                            include_str!("statistics_float32.wgsl")
                        } else {
                            ""
                        }
                    ),
                    precision,
                );
                let pipeline_layout =
                    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("ARI green"),
                        bind_group_layouts: &[&layouts[i]],
                        push_constant_ranges: &[],
                    });
                let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("ARI green"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("ARI green"),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some("main"),
                    // Every consumed tile entry is explicitly loaded before the barrier.
                    compilation_options: wgpu::PipelineCompilationOptions {
                        zero_initialize_workgroup_memory: false,
                        ..Default::default()
                    },
                    cache: None,
                })
            })
        });
        Self { layouts, pipelines }
    }
    pub fn groups(
        &self,
        backend: &crate::VulkanBackend,
        uniform: &Buffer,
        state: &Buffer,
        lap: &Buffer,
        scratch: &[Buffer; 8],
        estimates: &Buffer,
    ) -> [BindGroup; 5] {
        let buffers: [Vec<&Buffer>; 5] = [
            vec![
                state,
                lap,
                &scratch[0],
                &scratch[1],
                &scratch[2],
                &scratch[3],
                &scratch[4],
            ],
            vec![
                &scratch[0],
                &scratch[1],
                &scratch[2],
                &scratch[3],
                &scratch[4],
                &scratch[5],
                &scratch[6],
                &scratch[7],
            ],
            vec![
                &scratch[5],
                &scratch[6],
                &scratch[7],
                &scratch[0],
                &scratch[1],
                &scratch[2],
            ],
            vec![
                &scratch[0],
                &scratch[1],
                &scratch[2],
                state,
                estimates,
                &scratch[4],
            ],
            vec![state, lap],
        ];
        std::array::from_fn(|i| group(backend, &self.layouts[i], uniform, &buffers[i]))
    }
}
