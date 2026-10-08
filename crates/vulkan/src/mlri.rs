//! Device-resident MLRI2: ten guided filters, reusable scratch, one RGB readback.
use crate::VulkanBackend;
use anyhow::{Context, Result, ensure};
use vkdemosaic_core::image::{BayerImage, Interpolation, RgbImage};
pub(crate) struct MlriPipelines {
    filter_layout: wgpu::BindGroupLayout,
    finish_layout: wgpu::BindGroupLayout,
    filter: [wgpu::ComputePipeline; 8],
    finish: [wgpu::ComputePipeline; 4],
}
fn layout(device: &wgpu::Device, storage: u32) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = (0..=storage)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if binding == storage {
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
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("MLRI buffers"),
        entries: &entries,
    })
}
pub(super) fn pipelines<const N: usize>(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    source: &str,
    names: [&str; N],
) -> [wgpu::ComputePipeline; N] {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("MLRI"),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("MLRI"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    names.map(|entry| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    })
}
fn group(
    backend: &VulkanBackend,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    backend.workspace_group(&wgpu::BindGroupDescriptor {
        label: Some("MLRI stage"),
        layout,
        entries: &entries,
    })
}
fn dispatch(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    bindings: &wgpu::BindGroup,
    width: u32,
    height: u32,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("MLRI"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bindings, &[]);
    pass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
}
impl MlriPipelines {
    pub(crate) fn new(device: &wgpu::Device, precision: crate::GpuPrecision) -> Self {
        let filter_layout = layout(device, 8);
        let finish_layout = layout(device, 6);
        let mut filter = pipelines(
            device,
            &filter_layout,
            &super::precision::mlri_shader(include_str!("mlri_filter.wgsl"), precision, false),
            [
                "prepare",
                "laplacians",
                "laplacian_products",
                "moments_horizontal",
                "fit_models",
                "models_horizontal",
                "evaluate",
                "finalize",
            ],
        );
        if precision == crate::GpuPrecision::Half {
            let guide = pipelines(
                device,
                &filter_layout,
                &super::precision::mlri_shader(include_str!("mlri_filter.wgsl"), precision, true),
                [
                    "prepare",
                    "laplacians",
                    "laplacian_products",
                    "moments_horizontal",
                    "fit_models",
                ],
            );
            for (slot, pipeline) in filter.iter_mut().zip(guide) {
                *slot = pipeline;
            }
        }
        let finish = pipelines(
            device,
            &finish_layout,
            &super::precision::mlri_shader(include_str!("mlri_finish.wgsl"), precision, false),
            ["differences", "gradient_sums", "green_pass", "chroma_pass"],
        );
        Self {
            filter_layout,
            finish_layout,
            filter,
            finish,
        }
    }
    pub(crate) fn validate_size(device: &wgpu::Device, bytes: u64) -> Result<()> {
        let packed = bytes
            .checked_mul(4)
            .context("guided-filter packed buffer overflow")?;
        ensure!(
            packed <= u64::from(device.limits().max_storage_buffer_binding_size)
                && packed <= device.limits().max_buffer_size,
            "guided-filter frame exceeds Vulkan packed storage limit"
        );
        Ok(())
    }
    pub(crate) fn execute<D>(
        &self,
        backend: &VulkanBackend,
        input: &BayerImage<D>,
        bytes: u64,
        transfer: Option<&super::transfer::Frame>,
    ) -> Result<RgbImage<Interpolation>> {
        let size = input.size();
        let width = size.width as u32;
        let height = size.height as u32;
        let mosaic = backend.workspace_upload(
            "MLRI Bayer",
            bytemuck::cast_slice(input.samples()),
            wgpu::BufferUsages::STORAGE,
        );
        let buffer = |multiple| {
            backend.workspace_buffer(
                "MLRI scratch",
                bytes * multiple,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            )
        };
        // 128 B/pixel of device buffers, plus 12 B/pixel readback. Reused for all
        // ten filters; largest binding is 16 B/pixel (including Sigma fp frames).
        let green = buffer(1);
        let red = buffer(1);
        let blue = buffer(1);
        let scratch = [buffer(4), buffer(4), buffer(4), buffer(4), buffer(4)];
        let tentative = [buffer(1), buffer(1), buffer(1), buffer(1)];
        let differences = [buffer(1), buffer(1)];
        let gradients = [buffer(1), buffer(1)];
        let origin = (0..2)
            .flat_map(|y| (0..2).map(move |x| (x, y)))
            .find(|&(x, y)| input.pattern.channel(x, y) == 0)
            .unwrap();
        let uniform = |direction, color, sample_green, radius| {
            backend.workspace_upload(
                "MLRI parameters",
                bytemuck::cast_slice(&[
                    width,
                    height,
                    origin.0 as u32,
                    origin.1 as u32,
                    direction,
                    color,
                    sample_green,
                    radius,
                ]),
                wgpu::BufferUsages::UNIFORM,
            )
        };
        let mut encoder = backend
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("MLRI stages"),
            });
        backend.begin_profiled_encoder(&mut encoder);
        backend.forward_transfer(&mut encoder, &mosaic, size, transfer);
        let filter = |encoder: &mut wgpu::CommandEncoder,
                      direction,
                      color,
                      sample_green,
                      radius,
                      output: &wgpu::Buffer| {
            let allocating = backend.profile_allocation_started();
            let uniform = uniform(direction, color, sample_green, radius);
            let bindings = group(
                backend,
                &self.filter_layout,
                &[
                    &mosaic,
                    &green,
                    &scratch[0],
                    &scratch[1],
                    &scratch[2],
                    &scratch[3],
                    &scratch[4],
                    output,
                    &uniform,
                ],
            );
            backend.record_profile_allocation(allocating);
            for pipeline in &self.filter {
                dispatch(encoder, pipeline, &bindings, width, height);
            }
        };
        for direction in 0..2 {
            for (slot, (color, sample_green)) in
                [(0, 0), (0, 1), (2, 0), (2, 1)].into_iter().enumerate()
            {
                filter(
                    &mut encoder,
                    direction,
                    color,
                    sample_green,
                    3,
                    &tentative[slot],
                );
            }
            let allocating = backend.profile_allocation_started();
            let uniform = uniform(direction, 0, 0, 3);
            let bindings = group(
                backend,
                &self.finish_layout,
                &[
                    &mosaic,
                    &tentative[0],
                    &tentative[1],
                    &tentative[2],
                    &tentative[3],
                    &differences[direction as usize],
                    &uniform,
                ],
            );
            backend.record_profile_allocation(allocating);
            dispatch(&mut encoder, &self.finish[0], &bindings, width, height);
        }
        let allocating = backend.profile_allocation_started();
        let parameters = uniform(0, 0, 0, 3);
        let bindings = group(
            backend,
            &self.finish_layout,
            &[
                &mosaic,
                &differences[0],
                &differences[1],
                &gradients[0],
                &gradients[1],
                &green,
                &parameters,
            ],
        );
        backend.record_profile_allocation(allocating);
        dispatch(&mut encoder, &self.finish[1], &bindings, width, height);
        dispatch(&mut encoder, &self.finish[2], &bindings, width, height);
        for (color, output) in [(0, &red), (2, &blue)] {
            filter(&mut encoder, 2, color, 0, 5, &tentative[0]);
            let allocating = backend.profile_allocation_started();
            let uniform = uniform(2, color, 0, 5);
            let bindings = group(
                backend,
                &self.finish_layout,
                &[
                    &mosaic,
                    &tentative[0],
                    &tentative[1],
                    &tentative[2],
                    &tentative[3],
                    output,
                    &uniform,
                ],
            );
            backend.record_profile_allocation(allocating);
            dispatch(&mut encoder, &self.finish[3], &bindings, width, height);
        }
        backend.read_rgb(encoder, [&red, &green, &blue], size, bytes, transfer)
    }
}
