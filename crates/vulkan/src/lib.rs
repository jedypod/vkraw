//! Vulkan DWI/GDWI and MLRI. Transfer encoding and linear color remain in the core pipeline.
mod mlri;
use anyhow::{Context, Result, ensure};
use std::{
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use vkdemosaic_core::{
    backend::{ComputeBackend, CpuBackend, DemosaicAlgorithm},
    image::{BayerImage, Interpolation, Plane, RgbImage, Size},
};
use wgpu::util::DeviceExt;

pub struct VulkanBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    pipelines: [wgpu::ComputePipeline; 3],
    dwi_pipelines: [wgpu::ComputePipeline; 3],
    mlri: mlri::MlriPipelines,
    adapter_name: String,
    serial: Mutex<()>,
}
impl VulkanBackend {
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::initialize(None))
    }
    async fn initialize(binding_limit: Option<u32>) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await
            .context("no Vulkan adapter")?;
        let info = adapter.get_info();
        let mut limits = adapter.limits();
        if let Some(limit) = binding_limit {
            limits.max_storage_buffer_binding_size = limit;
        }
        ensure!(
            limits.max_storage_buffers_per_shader_stage >= 8,
            "Vulkan adapter needs eight storage bindings"
        );
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vkdemosaic"),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                ..Default::default()
            })
            .await?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let entries: Vec<_> = (0..7)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 6 {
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
            label: Some("GDWI buffers"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("GDWI"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GDWI"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gdwi.wgsl").into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipelines = ["green_pass", "diagonal_pass", "axial_pass"].map(pipeline);
        let dwi_pipelines = ["dwi_green_pass", "diagonal_pass", "axial_pass"].map(pipeline);
        let mlri = mlri::MlriPipelines::new(&device);
        if let Some(e) = device.pop_error_scope().await {
            anyhow::bail!("Vulkan shader initialization failed: {e}");
        }
        Ok(Self {
            device,
            queue,
            layout,
            pipelines,
            dwi_pipelines,
            mlri,
            adapter_name: info.name,
            serial: Mutex::new(()),
        })
    }
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }
    fn validate_size(&self, size: Size) -> Result<u64> {
        let bytes = u64::try_from(size.pixels())?
            .checked_mul(4)
            .context("GPU buffer size overflow")?;
        let limits = self.device.limits();
        ensure!(
            bytes <= u64::from(limits.max_storage_buffer_binding_size),
            "frame exceeds Vulkan storage binding limit"
        );
        ensure!(
            bytes
                .checked_mul(3)
                .is_some_and(|n| n <= limits.max_buffer_size),
            "frame exceeds Vulkan readback buffer limit"
        );
        ensure!(
            size.width.div_ceil(16) <= limits.max_compute_workgroups_per_dimension as usize
                && size.height.div_ceil(16) <= limits.max_compute_workgroups_per_dimension as usize,
            "frame exceeds Vulkan dispatch limits"
        );
        Ok(bytes)
    }
    fn validate_algorithm_size(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
    ) -> Result<u64> {
        let bytes = self.validate_size(size)?;
        if algorithm.name() == "mlri" {
            mlri::MlriPipelines::validate_size(&self.device, bytes)?;
        }
        Ok(bytes)
    }
    fn execute(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<Interpolation>,
    ) -> Result<RgbImage<Interpolation>> {
        let _serial = self
            .serial
            .lock()
            .map_err(|_| anyhow::anyhow!("Vulkan backend lock poisoned"))?;
        let size = input.size();
        let bytes = self.validate_algorithm_size(size, algorithm)?;
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let operation = (|| -> Result<RgbImage<Interpolation>> {
            if algorithm.name() == "mlri" {
                return self.mlri.execute(self, input, bytes);
            }
            let input_buffer = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Bayer"),
                    contents: bytemuck::cast_slice(input.samples()),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let planes: [wgpu::Buffer; 5] = std::array::from_fn(|_| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("GDWI plane"),
                    size: bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            });
            let red_origin = (0..2)
                .flat_map(|y| (0..2).map(move |x| (x, y)))
                .find(|&(x, y)| input.pattern.channel(x, y) == 0)
                .unwrap();
            let parameters = [
                size.width as u32,
                size.height as u32,
                red_origin.0 as u32,
                red_origin.1 as u32,
            ];
            let uniform = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("dimensions and CFA"),
                    contents: bytemuck::cast_slice(&parameters),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let buffers = [
                &input_buffer,
                &planes[0],
                &planes[1],
                &planes[2],
                &planes[3],
                &planes[4],
                &uniform,
            ];
            let entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(binding, b)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("GDWI frame"),
                layout: &self.layout,
                entries: &entries,
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("GDWI stages"),
                });
            let pipelines = if algorithm.name() == "dwi" {
                &self.dwi_pipelines
            } else {
                &self.pipelines
            };
            for pipeline in pipelines {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("GDWI"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bindings, &[]);
                pass.dispatch_workgroups(
                    size.width.div_ceil(16) as u32,
                    size.height.div_ceil(16) as u32,
                    1,
                );
            }
            self.read_rgb(encoder, [&planes[3], &planes[0], &planes[4]], size, bytes)
        })();
        // Always balance scopes, including map/device errors. Explicit Vulkan returns
        // the error; auto mode can reuse the untouched encoded Bayer on CPU.
        let validation = pollster::block_on(self.device.pop_error_scope());
        let memory = pollster::block_on(self.device.pop_error_scope());
        if let Some(e) = validation.or(memory) {
            anyhow::bail!("Vulkan execution failed: {e}");
        }
        operation
    }
    fn read_rgb(
        &self,
        mut encoder: wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        bytes: u64,
    ) -> Result<RgbImage<Interpolation>> {
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("RGB readback"),
            size: bytes * 3,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        for (i, p) in planes.into_iter().enumerate() {
            encoder.copy_buffer_to_buffer(p, 0, &readback, bytes * i as u64, bytes);
        }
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
        let mapped = readback.slice(..).get_mapped_range();
        let mut output = Vec::with_capacity(3);
        for plane in mapped.chunks_exact(bytes as usize) {
            let data = plane
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect();
            output.push(Plane::new(size, data)?);
        }
        drop(mapped);
        readback.unmap();
        let image = RgbImage::from_planes(
            output
                .try_into()
                .map_err(|_| anyhow::anyhow!("GPU plane count mismatch"))?,
        )?;
        image.ensure_finite()?;
        Ok(image)
    }
}
impl ComputeBackend for VulkanBackend {
    fn name(&self) -> &'static str {
        "vulkan"
    }
    fn supports(&self, algorithm: &dyn DemosaicAlgorithm) -> bool {
        matches!(algorithm.name(), "dwi" | "gdwi" | "mlri")
    }
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
        // Device buffers and readback, plus conservative CPU fallback workspace
        // and host output. Driver allocations are external overhead.
        CpuBackend
            .working_bytes(size, algorithm)?
            .checked_add(
                size.pixels()
                    .checked_mul(if algorithm.name() == "mlri" { 140 } else { 36 })
                    .context("GPU storage estimate overflow")?,
            )
            .context("GPU workspace overflow")
    }
    fn demosaic(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<Interpolation>,
    ) -> Result<RgbImage<Interpolation>> {
        ensure!(
            self.supports(algorithm),
            "Vulkan does not support {}",
            algorithm.name()
        );
        self.execute(algorithm, input)
    }
}
/// Automatic fallback also handles device loss and oversized GPU bindings.
/// After a runtime failure this process uses CPU for the remaining frames.
pub struct AutoBackend {
    pub gpu: Option<VulkanBackend>,
    disabled: AtomicBool,
}
impl AutoBackend {
    pub fn cpu_only() -> Self {
        Self {
            gpu: None,
            disabled: AtomicBool::new(true),
        }
    }
    pub fn new() -> Self {
        match VulkanBackend::new() {
            Ok(gpu) => Self {
                gpu: Some(gpu),
                disabled: AtomicBool::new(false),
            },
            Err(e) => {
                eprintln!("Vulkan unavailable ({e:#}); using CPU");
                Self {
                    gpu: None,
                    disabled: AtomicBool::new(true),
                }
            }
        }
    }
}
impl Default for AutoBackend {
    fn default() -> Self {
        Self::new()
    }
}
impl ComputeBackend for AutoBackend {
    fn name(&self) -> &'static str {
        if self.gpu.is_some() && !self.disabled.load(Ordering::Relaxed) {
            "vulkan"
        } else {
            "cpu"
        }
    }
    fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
        true
    }
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
        if let Some(gpu) = &self.gpu
            && !self.disabled.load(Ordering::Relaxed)
            && gpu.supports(algorithm)
            && gpu.validate_algorithm_size(size, algorithm).is_ok()
        {
            gpu.working_bytes(size, algorithm)
        } else {
            CpuBackend.working_bytes(size, algorithm)
        }
    }
    fn demosaic(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<Interpolation>,
    ) -> Result<RgbImage<Interpolation>> {
        if let Some(gpu) = &self.gpu
            && !self.disabled.load(Ordering::Relaxed)
            && gpu.supports(algorithm)
        {
            match gpu.demosaic(algorithm, input) {
                Ok(out) => return Ok(out),
                Err(e) => {
                    self.disabled.store(true, Ordering::Relaxed);
                    eprintln!("Vulkan failed ({e:#}); retrying on CPU");
                }
            }
        }
        self.disabled.store(true, Ordering::Relaxed);
        CpuBackend.demosaic(algorithm, input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vkdemosaic_core::{
        algorithms::{GDWI, MLRI},
        image::BayerPattern,
    };
    #[test]
    fn gpu_limit_failure_retries_and_disables_vulkan() {
        // MLRI's packed binding can fail even when a single f32 plane fits.
        for (algorithm, limit) in [(&GDWI as &dyn DemosaicAlgorithm, 64), (&MLRI, 128)] {
            let gpu = match pollster::block_on(VulkanBackend::initialize(Some(limit))) {
                Ok(g) => g,
                Err(e) => {
                    if std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_some() {
                        panic!("{e:#}");
                    }
                    return;
                }
            };
            let auto = AutoBackend {
                gpu: Some(gpu),
                disabled: AtomicBool::new(false),
            };
            let size = Size::new(5, 5).unwrap();
            let input = BayerImage::new(
                Plane::from_fn(size, |x, y| (x + y) as f32 / 13.),
                BayerPattern::Rggb,
            )
            .unwrap();
            assert_eq!(auto.name(), "vulkan");
            assert_eq!(
                auto.working_bytes(size, algorithm).unwrap(),
                CpuBackend.working_bytes(size, algorithm).unwrap()
            );
            let actual = auto.demosaic(algorithm, &input).unwrap();
            let expected = CpuBackend.demosaic(algorithm, &input).unwrap();
            assert_eq!(auto.name(), "cpu");
            for (a, b) in actual.planes().iter().zip(expected.planes()) {
                assert_eq!(a.data(), b.data());
            }
        }
    }
}
