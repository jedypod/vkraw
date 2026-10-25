//! In-place transfer passes share every demosaicer's buffers and queue submission.
use std::sync::Arc;
use vkraw_core::transfer::BuiltinTransfer;
pub(crate) struct Frame {
    pub curve: BuiltinTransfer,
    pub parameters: wgpu::Buffer,
}

pub(crate) struct Pipelines {
    pub layout: wgpu::BindGroupLayout,
    fp32: [wgpu::ComputePipeline; 2],
}
impl Pipelines {
    pub fn new(device: &wgpu::Device, curve: BuiltinTransfer) -> Self {
        let entries: Vec<_> = (0..2)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 1 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage { read_only: false }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("demosaic transfer"),
            entries: &entries,
        });
        let source = curve.wgsl().expect("identity requires no pipeline");
        let fp32 = super::mlri::pipelines(device, &layout, &source, ["forward", "inverse"]);
        Self { layout, fp32 }
    }
}

impl super::VulkanBackend {
    pub(crate) fn forward_transfer(
        &self,
        state: &crate::State,
        encoder: &mut wgpu::CommandEncoder,
        data: &wgpu::Buffer,
        size: vkraw_core::image::Size,
        parameters: Option<&Frame>,
    ) {
        if let Some(parameters) = parameters {
            self.dispatch_transfer(state, encoder, data, parameters, size, false);
        }
    }
    pub(crate) fn dispatch_transfer(
        &self,
        state: &crate::State,
        encoder: &mut wgpu::CommandEncoder,
        data: &wgpu::Buffer,
        parameters: &Frame,
        size: vkraw_core::image::Size,
        inverse: bool,
    ) {
        let allocation = self.profile_allocation_started();
        let pipelines = self
            .transfer
            .lock()
            .expect("transfer pipeline lock")
            .entry(parameters.curve)
            .or_insert_with(|| Arc::new(Pipelines::new(&self.device, parameters.curve)))
            .clone();
        let bindings = self.workspace_group(
            state,
            &wgpu::BindGroupDescriptor {
                label: Some("demosaic transfer"),
                layout: &pipelines.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: data.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: parameters.parameters.as_entire_binding(),
                    },
                ],
            },
        );
        self.record_profile_allocation(allocation);
        let stage = self.profile_stage_started(encoder, || {
            format!(
                "transfer/{}/{:?}",
                if inverse { "inverse" } else { "forward" },
                parameters.curve
            )
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("demosaic transfer"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipelines.fp32[usize::from(inverse)]);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(
                size.width.div_ceil(16) as u32,
                size.height.div_ceil(16) as u32,
                1,
            );
        }
        self.profile_stage_finished(encoder, stage);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vkraw_core::transfer::{DemosaicTransfer, LOG};

    #[test]
    fn device_transfer_matches_cpu_on_dense_signed_values_and_the_toe() {
        let gpu = match super::super::VulkanBackend::new() {
            Ok(gpu) => gpu,
            Err(error) => {
                assert!(
                    std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
                    "{error:#}"
                );
                return;
            }
        };
        let size = vkraw_core::image::Size::new(512, 201).unwrap();
        // Forward covers signed HDR input; inverse covers the encoded range, since
        // encoded values beyond ±2 decode past float32.
        let samples = |inverse: bool| -> Vec<f32> {
            let span = if inverse { 2. } else { 16. };
            (0..size.pixels())
                .map(|i| match i % 127 {
                    0 => -0.,
                    1 => 0.,
                    2 => 1e-7,
                    3 => -1e-7,
                    4 => 0.004,
                    5 => -0.004,
                    6 => f32::from_bits(0.004f32.to_bits() - 1),
                    7 => f32::from_bits(0.004f32.to_bits() + 1),
                    _ => -span + 2. * span * i as f32 / (size.pixels() - 1) as f32,
                })
                .collect()
        };
        let bytes = (size.pixels() * 4) as u64;
        let data = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("transfer comparison"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("transfer dimensions"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(
            &params,
            0,
            bytemuck::cast_slice(&[size.width as u32, size.height as u32, 0u32, 0u32]),
        );
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("transfer comparison download"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let pipelines = Pipelines::new(&gpu.device, BuiltinTransfer::Log);
        let bindings = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipelines.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: data.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        {
            for inverse in [false, true] {
                let samples = samples(inverse);
                let mut expected = samples.clone();
                if inverse {
                    LOG.inverse(&mut expected);
                } else {
                    LOG.forward(&mut expected);
                }
                gpu.queue
                    .write_buffer(&data, 0, bytemuck::cast_slice(&samples));
                let mut encoder = gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: None,
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&pipelines.fp32[usize::from(inverse)]);
                    pass.set_bind_group(0, &bindings, &[]);
                    pass.dispatch_workgroups(
                        size.width.div_ceil(16) as u32,
                        size.height.div_ceil(16) as u32,
                        1,
                    );
                }
                encoder.copy_buffer_to_buffer(&data, 0, &readback, 0, bytes);
                let submission = gpu.queue.submit([encoder.finish()]);
                let (tx, rx) = std::sync::mpsc::sync_channel(1);
                readback
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
                gpu.device
                    .poll(wgpu::PollType::Wait {
                        submission_index: Some(submission),
                        timeout: None,
                    })
                    .unwrap();
                rx.recv().unwrap().unwrap();
                let mapped = readback.slice(..).get_mapped_range();
                let actual: &[f32] = bytemuck::cast_slice(&mapped);
                let mut maximum = 0f32;
                for ((a, b), x) in actual.iter().zip(&expected).zip(&samples) {
                    let scaled = (a - b).abs() / b.abs().max(1.);
                    maximum = maximum.max(scaled);
                    assert!(scaled < 1e-6, "inverse={inverse} x={x}: {a} != {b}");
                    if *x == 0. {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                }
                eprintln!("transfer inverse={inverse}: maximum scaled error={maximum}");
                drop(mapped);
                readback.unmap();
            }
        }
    }
}
