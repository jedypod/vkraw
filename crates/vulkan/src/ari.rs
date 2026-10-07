//! Reciprocal green fits with stage-specific layouts (at most eight storage
//! bindings, no binding wider than sixteen bytes per pixel).
use std::num::NonZeroU64;
use wgpu::{BindGroup, BindGroupLayout, Buffer, ComputePipeline, Device};

pub(crate) struct GreenFilters {
    layouts: [BindGroupLayout; 5],
    pub pipelines: [ComputePipeline; 5],
}
pub(crate) fn layout(device: &Device, count: u32) -> BindGroupLayout {
    let mut entries: Vec<_> = (0..count)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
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
    device: &Device,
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
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("ARI stage"),
        layout,
        entries: &entries,
    })
}
impl GreenFilters {
    pub fn new(device: &Device) -> Self {
        let layouts = [7, 8, 6, 5, 2].map(|n| layout(device, n));
        let bodies = [
            include_str!("ari_moments.wgsl"),
            include_str!("ari_fit.wgsl"),
            include_str!("ari_models.wgsl"),
            include_str!("ari_evaluate.wgsl"),
            include_str!("ari_laplacians.wgsl"),
        ];
        let pipelines = std::array::from_fn(|i| {
            let source = format!("{}\n{}", include_str!("ari_shared.wgsl"), bodies[i]);
            let [p] = super::mlri::pipelines(device, &layouts[i], &source, ["main"]);
            p
        });
        Self { layouts, pipelines }
    }
    pub fn groups(
        &self,
        device: &Device,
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
            vec![&scratch[0], &scratch[1], &scratch[2], state, estimates],
            vec![state, lap],
        ];
        std::array::from_fn(|i| group(device, &self.layouts[i], uniform, &buffers[i]))
    }
}
