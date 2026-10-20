//! A serialized single-pass prefilter. Transient buffers do not evict reusable
//! demosaic storage unless the combined storage exceeds the device allowance.
use crate::VulkanBackend;
use anyhow::{Context, Result};
use std::time::Duration;
use vkraw_core::{
    hot_pixels::Settings,
    image::{BayerImage, Linear, Plane},
};
use wgpu::util::DeviceExt;

pub(crate) struct Pipeline {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}
impl Pipeline {
    fn new(device: &wgpu::Device) -> Self {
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
            label: Some("hot pixel buffers"),
            entries: &entries,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hot pixels"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("guided hot pixels"),
            source: wgpu::ShaderSource::Wgsl(include_str!("hot_pixels.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("guided hot pixels"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { layout, pipeline }
    }
}

impl VulkanBackend {
    /// None means the prepass needs CPU execution; it does not disable Vulkan
    /// for the rest of the frame. Useful also for verifying actual device use.
    pub(crate) fn hot_pixels_device(
        &self,
        input: &BayerImage<Linear>,
        settings: Settings,
    ) -> Result<Option<Plane>> {
        settings.validate()?;
        let size = input.size();
        if size.width < 8 || size.height < 8 || self.validate_size(size).is_err() {
            return Ok(None);
        }
        let _serial = self
            .serial
            .lock()
            .map_err(|_| anyhow::anyhow!("Vulkan backend lock poisoned"))?;
        let bytes = size.pixels() as u64 * 4;
        // Input, output, mapped readback, upload staging, and uniforms.
        let required = size.pixels() * 16 + 32;
        let retained = self.retained_bytes();
        let limit = self
            .memory_limit
            .unwrap_or_else(|| self.memory.limit(self.memory_policy, retained, true));
        if required > limit {
            return Ok(None);
        }
        if retained > limit - required {
            self.discard_workspace();
        }
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = (|| -> Result<Plane> {
            let pipeline = self
                .hot_pixels_pipeline
                .get_or_init(|| Pipeline::new(&self.device));
            let source = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("hot pixel input"),
                    contents: bytemuck::cast_slice(input.samples()),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let output = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("hot pixel output"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("hot pixel readback"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let phase = u32::from(input.pattern.channel(0, 0) == 1);
            let params = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("hot pixel parameters"),
                    contents: bytemuck::cast_slice(&[
                        size.width as u32,
                        size.height as u32,
                        phase,
                        settings.threshold.to_bits(),
                    ]),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let entries: Vec<_> = [&source, &output, &params]
                .into_iter()
                .enumerate()
                .map(|(binding, b)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hot pixels"),
                layout: &pipeline.layout,
                entries: &entries,
            });
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline.pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(
                    size.width.div_ceil(16) as u32,
                    size.height.div_ceil(16) as u32,
                    1,
                );
            }
            encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
            let submission = self.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(Duration::from_secs(60)),
            })?;
            rx.recv_timeout(Duration::from_secs(1))??;
            // No Rayon work while holding the serialization lock: this also
            // runs on the decoder thread, outside the scheduler's worker pool.
            let samples = readback
                .slice(..)
                .get_mapped_range()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect();
            readback.unmap();
            Plane::new(size, samples)
        })();
        let validation = pollster::block_on(self.device.pop_error_scope());
        let memory = pollster::block_on(self.device.pop_error_scope());
        if let Some(error) = validation.or(memory) {
            anyhow::bail!("Vulkan hot pixel prepass: {error}");
        }
        result.context("Vulkan hot pixel prepass").map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vkraw_core::{
        backend::ComputeBackend,
        image::{BayerPattern, Size},
    };

    #[test]
    fn guided_hot_pixels_execute_on_device_and_match_cpu_in_every_phase() {
        let gpu = match VulkanBackend::new() {
            Ok(gpu) => gpu,
            Err(error) => {
                assert!(
                    std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
                    "{error:#}"
                );
                eprintln!("Vulkan unavailable; hot pixel test skipped: {error:#}");
                return;
            }
        };
        eprintln!("Hot pixel device validation on {}", gpu.adapter_name());
        for pattern in BayerPattern::ALL {
            for (w, h) in [(8, 8), (9, 8), (8, 9), (31, 29)] {
                let size = Size::new(w, h).unwrap();
                for threshold in [0., 0.02, 0.1] {
                    let input = BayerImage::new(
                        Plane::from_fn(size, |x, y| match (x * 17 + y * 31) % 29 {
                            0 => 2.,
                            1 => -0.01,
                            _ => 0.1 + ((x * 73 + y * 19) % 97) as f32 / 150.,
                        }),
                        pattern,
                    )
                    .unwrap();
                    let settings = Settings { threshold };
                    let expected = vkraw_core::hot_pixels::filter(&input, settings).unwrap();
                    let actual = gpu
                        .try_filter_hot_pixels(&input, settings)
                        .unwrap()
                        .expect("actual Vulkan execution");
                    for (i, (&a, &b)) in actual.data().iter().zip(expected.data()).enumerate() {
                        assert!(
                            (a - b).abs() < 2e-6,
                            "{pattern:?} {w}x{h} t={threshold} site {i}: {a} vs {b}"
                        );
                        assert_eq!(
                            a != input.samples()[i],
                            b != input.samples()[i],
                            "flag mismatch at {i}"
                        );
                    }
                }
            }
        }
        // Tight GPU limits choose CPU cleanup, keeping the GPU available for
        // later tiled demosaicing. The input must remain untouched.
        let limited = gpu.with_memory_limit(1).unwrap();
        let size = Size::new(13, 11).unwrap();
        let input = BayerImage::new(
            Plane::from_fn(size, |x, y| if (x, y) == (0, 0) { 1. } else { 0.1 }),
            BayerPattern::Gbrg,
        )
        .unwrap();
        assert!(
            limited
                .hot_pixels_device(&input, Settings::default())
                .unwrap()
                .is_none()
        );
        let options = vkraw_core::develop::DevelopOptions {
            cfa: Some(vkraw_core::develop::CfaMode::Normalized),
            hot_pixels: Some(Settings::default()),
            ..Default::default()
        };
        let raw = vkraw_core::raw::RawFrame {
            mosaic: BayerImage::new(
                Plane::new(size, input.samples().to_vec()).unwrap(),
                input.pattern,
            )
            .unwrap(),
            active_area: vkraw_core::image::Rect::full(size),
            crop: vkraw_core::image::Rect::full(size),
            source_orientation: vkraw_core::image::Orientation(1),
            applied_orientation: vkraw_core::image::Orientation(1),
            clipping: [1.; 3],
            white_level: 1.,
            metadata: Default::default(),
        };
        let frame = vkraw_core::develop::develop(raw, &options, &limited).unwrap();
        let vkraw_core::develop::DevelopedPixels::Bayer { plane, .. } = frame.pixels else {
            panic!("CFA")
        };
        assert_eq!(plane.get(0, 0), 0.1);
        assert_eq!(input.samples()[0], 1.);
    }
}
