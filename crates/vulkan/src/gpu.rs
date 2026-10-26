//! Small wgpu helpers shared by every pipeline set: buffer-only bind group
//! layouts, compute pipelines from one module, bind groups and dispatches.
use crate::VulkanBackend;
use anyhow::{Context, Result};
use vkraw_core::image::CfaPattern;

/// One buffer binding; a layout's slice position is its binding number.
#[derive(Clone, Copy)]
pub(crate) enum Binding {
    Read,
    Write,
    Uniform,
    /// A uniform bound at a dynamic offset, of at least this many bytes.
    Dynamic(wgpu::BufferSize),
}
pub(crate) fn layout(
    device: &wgpu::Device,
    label: &str,
    bindings: &[Binding],
) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = (0..)
        .zip(bindings)
        .map(|(binding, &kind)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: match kind {
                    Binding::Read => wgpu::BufferBindingType::Storage { read_only: true },
                    Binding::Write => wgpu::BufferBindingType::Storage { read_only: false },
                    Binding::Uniform | Binding::Dynamic(_) => wgpu::BufferBindingType::Uniform,
                },
                has_dynamic_offset: matches!(kind, Binding::Dynamic(_)),
                min_binding_size: match kind {
                    Binding::Dynamic(size) => Some(size),
                    _ => None,
                },
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}
/// One read-only input, `writes` read-write buffers, then the parameters.
pub(crate) fn frame_layout(
    device: &wgpu::Device,
    label: &str,
    writes: usize,
) -> wgpu::BindGroupLayout {
    let bindings = [
        &[Binding::Read][..],
        &vec![Binding::Write; writes],
        &[Binding::Uniform],
    ]
    .concat();
    layout(device, label, &bindings)
}
pub(crate) fn pipelines<const N: usize>(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    source: &str,
    names: [&str; N],
) -> [wgpu::ComputePipeline; N] {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    names.map(|entry| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(entry),
            // Every workgroup element a shader reads is stored before its
            // barrier. Skip native zero initialisation that some MoltenVK
            // versions cannot translate (`gl_WorkGroupSize`).
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        })
    })
}
/// Whole-buffer entries, binding `i` to `buffers[i]`.
pub(crate) fn entries<'a>(buffers: &[&'a wgpu::Buffer]) -> Vec<wgpu::BindGroupEntry<'a>> {
    (0..)
        .zip(buffers)
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect()
}
/// A workspace bind group of whole buffers, binding `i` to `buffers[i]`.
pub(crate) fn group(
    backend: &VulkanBackend,
    state: &crate::State,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    backend.workspace_group(
        state,
        &wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &entries(buffers),
        },
    )
}
/// One compute pass of a single dispatch of `[x, y]` workgroups.
pub(crate) fn dispatch(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bindings: &wgpu::BindGroup,
    offsets: &[u32],
    [x, y]: [u32; 2],
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bindings, offsets);
    pass.dispatch_workgroups(x, y, 1);
}
/// Workgroups of 16x16 covering `width` x `height`.
pub(crate) fn tiles(width: usize, height: usize) -> [u32; 2] {
    [width, height].map(|n| (n as u32).div_ceil(16))
}
/// The red site in the first 2x2 block of a Bayer pattern.
pub(crate) fn red_origin(pattern: CfaPattern) -> Result<[u32; 2]> {
    (0..2)
        .flat_map(|y| (0..2).map(move |x| [x, y]))
        .find(|&[x, y]| pattern.channel(x as usize, y as usize) == 0)
        .context("Bayer pattern has no red site")
}
