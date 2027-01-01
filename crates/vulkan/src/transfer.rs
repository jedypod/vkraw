//! In-place transfer passes share every demosaicer's buffers and queue submission.
use crate::gpu;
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
        let layout = gpu::layout(
            device,
            "demosaic transfer",
            &[gpu::Binding::Write, gpu::Binding::Uniform],
        );
        let source = curve.wgsl().expect("identity requires no pipeline");
        let fp32 = gpu::pipelines(
            device,
            &layout,
            "demosaic transfer",
            &source,
            ["forward", "inverse"],
        );
        Self { layout, fp32 }
    }
}

/// The log curve's `encode` and `decode`, without the transfer passes'
/// bindings and entry points, for shaders that convert to and from it.
pub(crate) fn log_functions() -> String {
    let source = BuiltinTransfer::Log
        .wgsl()
        .expect("the log curve has a shader");
    let end = source.find("@compute").unwrap_or(source.len());
    source[..end]
        .lines()
        .filter(|line| !line.starts_with("@group") && !line.starts_with("struct Params"))
        .collect::<Vec<_>>()
        .join("\n")
}

impl super::VulkanBackend {
    pub(crate) fn transfer_frame(
        &self,
        state: &crate::State,
        curve: BuiltinTransfer,
        size: vkraw_core::image::Size,
    ) -> Frame {
        Frame {
            curve,
            parameters: self.workspace_upload(
                state,
                "demosaic transfer dimensions",
                bytemuck::cast_slice(&[size.width as u32, size.height as u32, 0u32, 0u32]),
                wgpu::BufferUsages::UNIFORM,
            ),
        }
    }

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
        let allocation = self.profile_allocation_started(state);
        let pipelines = crate::lock(&self.transfer)
            .entry(parameters.curve)
            .or_insert_with(|| Arc::new(Pipelines::new(&self.device, parameters.curve)))
            .clone();
        let bindings = gpu::group(
            self,
            state,
            &pipelines.layout,
            "demosaic transfer",
            &[data, &parameters.parameters],
        );
        self.record_profile_allocation(state, allocation);
        let stage = self.profile_stage_started(state, encoder, || {
            format!(
                "transfer/{}/{:?}",
                if inverse { "inverse" } else { "forward" },
                parameters.curve
            )
        });
        gpu::dispatch(
            encoder,
            "demosaic transfer",
            &pipelines.fp32[usize::from(inverse)],
            &bindings,
            &[],
            gpu::tiles(size.width, size.height),
        );
        self.profile_stage_finished(state, encoder, stage);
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
            entries: &crate::gpu::entries(&[&data, &params]),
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
                crate::gpu::dispatch(
                    &mut encoder,
                    "transfer comparison",
                    &pipelines.fp32[usize::from(inverse)],
                    &bindings,
                    &[],
                    crate::gpu::tiles(size.width, size.height),
                );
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
