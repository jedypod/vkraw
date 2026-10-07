//! Vulkan MHC, DWI/GDWI, RI, MLRI, ARI and ARI2. Color and transfer remain in core.
mod ari;
mod ari2;
mod mhc;
mod mlri;
mod profile;
mod residual;
use anyhow::{Context, Result, ensure};
pub use profile::BenchmarkProfile;
use std::{
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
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
    residual: OnceLock<residual::ResidualPipelines>,
    shader_f64: bool,
    mhc: wgpu::ComputePipeline,
    mhc_workspace: Mutex<Option<mhc::Frame>>,
    adapter_name: String,
    serial: Mutex<()>,
    profiling: bool,
    profile_frame: Mutex<Option<profile::Frame>>,
    last_profile: Mutex<Option<BenchmarkProfile>>,
}
impl VulkanBackend {
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::initialize(None, true))
    }
    /// Request available timestamp features and collect per-frame benchmark
    /// intervals. Unsupported GPU measurements remain `None`.
    pub fn new_profiled() -> Result<Self> {
        pollster::block_on(Self::initialize_profiled(None, true, true))
    }
    async fn initialize(binding_limit: Option<u32>, allow_f64: bool) -> Result<Self> {
        Self::initialize_profiled(binding_limit, allow_f64, false).await
    }
    async fn initialize_profiled(
        binding_limit: Option<u32>,
        allow_f64: bool,
        profiling: bool,
    ) -> Result<Self> {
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
        let mut required_features = if allow_f64 {
            adapter.features() & wgpu::Features::SHADER_F64
        } else {
            wgpu::Features::empty()
        };
        if profiling {
            required_features |= adapter.features()
                & (wgpu::Features::TIMESTAMP_QUERY
                    | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vkdemosaic"),
                required_limits: limits,
                required_features,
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
        let mhc = pipeline("mhc_pass");
        let mlri = mlri::MlriPipelines::new(&device);
        let shader_f64 = required_features.contains(wgpu::Features::SHADER_F64);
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
            residual: OnceLock::new(),
            shader_f64,
            mhc,
            mhc_workspace: Mutex::new(None),
            adapter_name: info.name,
            serial: Mutex::new(()),
            profiling,
            profile_frame: Mutex::new(None),
            last_profile: Mutex::new(None),
        })
    }
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }
    pub fn last_benchmark_profile(&self) -> Option<BenchmarkProfile> {
        self.last_profile.lock().ok()?.clone()
    }
    fn begin_profiled_encoder(&self, encoder: &mut wgpu::CommandEncoder) {
        if !self.profiling {
            return;
        }
        if let Some(frame) = self.profile_frame.lock().expect("profile lock").as_mut() {
            frame.profile.host_allocation_upload_ms = frame.start.elapsed().as_secs_f64() * 1000.;
            frame.encode = Some(Instant::now());
            frame.stamp(encoder, 0);
        }
    }
    fn profile_allocation_started(&self) -> Option<Instant> {
        self.profiling.then(Instant::now)
    }
    fn record_profile_allocation(&self, start: Option<Instant>) {
        if let Some(start) = start {
            let ms = start.elapsed().as_secs_f64() * 1000.;
            if let Some(frame) = self.profile_frame.lock().expect("profile lock").as_mut() {
                frame.profile.host_allocation_upload_ms += ms;
                if frame.encode.is_some() {
                    frame.encoded_allocation_ms += ms;
                }
            }
        }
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
        if matches!(algorithm.name(), "mlri" | "ri" | "ari" | "ari2") {
            mlri::MlriPipelines::validate_size(&self.device, bytes)?;
            if matches!(algorithm.name(), "ri" | "ari" | "ari2") {
                let maximum = self.device.limits().max_compute_workgroups_per_dimension as usize;
                ensure!(
                    size.width.div_ceil(4) <= maximum && size.height.div_ceil(4) <= maximum,
                    "frame exceeds Vulkan guided-filter dispatch limits"
                );
            }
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
        if algorithm.name() != "mhc" {
            self.release_mhc_workspace();
        }
        let bytes = self.validate_algorithm_size(size, algorithm)?;
        if self.profiling {
            *self.last_profile.lock().expect("profile lock") = None;
            *self.profile_frame.lock().expect("profile lock") =
                Some(profile::Frame::new(&self.device));
        }
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let operation = (|| -> Result<RgbImage<Interpolation>> {
            if algorithm.name() == "mhc" {
                return self.execute_mhc(input, bytes);
            }
            if algorithm.name() == "mlri" {
                return self.mlri.execute(self, input, bytes);
            }
            if matches!(algorithm.name(), "ri" | "ari" | "ari2") {
                ensure!(self.shader_f64, "RI/ARI/ARI2 Vulkan requires shader f64");
                // Keep fast methods free of ARI shader compilation at startup.
                let pipelines = self
                    .residual
                    .get_or_init(|| residual::ResidualPipelines::new(&self.device));
                return pipelines.execute(
                    self,
                    input,
                    bytes,
                    algorithm.name() != "ri",
                    algorithm.name() == "ari2",
                );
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
            self.begin_profiled_encoder(&mut encoder);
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
        if self.profiling
            && let Some(mut frame) = self.profile_frame.lock().expect("profile lock").take()
        {
            frame.profile.total_ms = frame.start.elapsed().as_secs_f64() * 1000.;
            *self.last_profile.lock().expect("profile lock") = Some(frame.profile);
        }
        if let Some(e) = validation.or(memory) {
            self.release_mhc_workspace();
            anyhow::bail!("Vulkan execution failed: {e}");
        }
        if operation.is_err() {
            self.release_mhc_workspace();
        }
        operation
    }
    fn read_rgb(
        &self,
        encoder: wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        bytes: u64,
    ) -> Result<RgbImage<Interpolation>> {
        self.read_rgb_buffer(encoder, planes, size, bytes, None)
    }
    fn read_rgb_buffer(
        &self,
        mut encoder: wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        bytes: u64,
        cached: Option<&wgpu::Buffer>,
    ) -> Result<RgbImage<Interpolation>> {
        let allocation = Instant::now();
        let owned = cached.is_none().then(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("RGB readback"),
                size: bytes * 3,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        });
        let readback = cached.unwrap_or_else(|| owned.as_ref().unwrap());
        let allocation_ms = allocation.elapsed().as_secs_f64() * 1000.;
        if self.profiling
            && let Some(frame) = self.profile_frame.lock().expect("profile lock").as_mut()
        {
            frame.profile.host_allocation_upload_ms += allocation_ms;
            frame.stamp(&mut encoder, 1);
            if frame.encoder_timestamps {
                frame.stamp(&mut encoder, 2);
            }
        }
        for (i, p) in planes.into_iter().enumerate() {
            encoder.copy_buffer_to_buffer(p, 0, readback, bytes * i as u64, bytes);
        }
        if self.profiling
            && let Some(frame) = self.profile_frame.lock().expect("profile lock").as_mut()
        {
            if frame.encoder_timestamps {
                frame.stamp(&mut encoder, 3);
            }
            if let Some((queries, resolved, mapped)) = &frame.timestamps {
                let count = if frame.encoder_timestamps { 4 } else { 2 };
                encoder.resolve_query_set(queries, 0..count, resolved, 0);
                encoder.copy_buffer_to_buffer(resolved, 0, mapped, 0, 32);
            }
        }
        let submission = self.queue.submit([encoder.finish()]);
        let mapping = Instant::now();
        let mut timestamp_rx = None;
        if self.profiling
            && let Some(frame) = self.profile_frame.lock().expect("profile lock").as_mut()
        {
            frame.profile.host_encode_submit_ms = frame
                .encode
                .map_or(0., |start| start.elapsed().as_secs_f64() * 1000.)
                - allocation_ms
                - frame.encoded_allocation_ms;
            if let Some((_, _, mapped)) = &frame.timestamps {
                let (tx, rx) = std::sync::mpsc::sync_channel(1);
                mapped
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| {
                        let _ = tx.send(result);
                    });
                timestamp_rx = Some(rx);
            }
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(60)),
        })?;
        rx.recv_timeout(Duration::from_secs(1))??;
        if let Some(rx) = timestamp_rx {
            rx.recv_timeout(Duration::from_secs(1))??;
        }
        if self.profiling
            && let Some(frame) = self.profile_frame.lock().expect("profile lock").as_mut()
        {
            frame.profile.mapping_wait_ms = mapping.elapsed().as_secs_f64() * 1000.;
            if let Some((_, _, readback)) = &frame.timestamps {
                let mapped = readback.slice(..).get_mapped_range();
                let ticks = bytemuck::cast_slice::<u8, u64>(&mapped);
                let period = self.queue.get_timestamp_period() as f64 / 1e6;
                frame.profile.gpu_execution_ms =
                    Some(ticks[1].wrapping_sub(ticks[0]) as f64 * period);
                if frame.encoder_timestamps {
                    frame.profile.gpu_copies_ms =
                        Some(ticks[3].wrapping_sub(ticks[2]) as f64 * period);
                }
                drop(mapped);
                readback.unmap();
            }
        }
        let copying = Instant::now();
        let mapped = readback.slice(..).get_mapped_range();
        let mut output = Vec::with_capacity(3);
        for plane in mapped.chunks_exact(bytes as usize) {
            // Mapped storage is four-byte aligned. A bulk copy avoids scalar
            // loads across the mapped PCIe allocation on little-endian hosts.
            #[cfg(target_endian = "little")]
            let data = bytemuck::cast_slice::<u8, f32>(plane).to_vec();
            #[cfg(target_endian = "big")]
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
        if self.profiling
            && let Some(frame) = self.profile_frame.lock().expect("profile lock").as_mut()
        {
            frame.profile.host_copy_ms = copying.elapsed().as_secs_f64() * 1000.;
        }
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
        matches!(algorithm.name(), "dwi" | "gdwi" | "mlri" | "mhc")
            || (matches!(algorithm.name(), "ri" | "ari" | "ari2") && self.shader_f64)
    }
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
        {
            let mut cache = self
                .mhc_workspace
                .lock()
                .map_err(|_| anyhow::anyhow!("MHC cache lock poisoned"))?;
            if algorithm.name() != "mhc" || cache.as_ref().is_some_and(|f| f.size != size) {
                cache.take();
            }
        }
        let cpu = CpuBackend.working_bytes(size, algorithm)?;
        let gpu = size
            .pixels()
            .checked_mul(match algorithm.name() {
                "mlri" => 140,
                "ri" => 132,
                "ari" => 212,
                "ari2" => 220,
                _ => 36,
            })
            .context("GPU storage estimate overflow")?;
        let profile_bytes = if self.profiling { 128 } else { 0 };
        if matches!(algorithm.name(), "ri" | "ari" | "ari2") {
            // Residual frame buffers are dropped before CPU retry. Reserve the
            // larger of the GPU route (including host Bayer/RGB) and fallback,
            // so ARI's disjoint scratch sets do not block ordinary 8MP frames.
            let host = size
                .pixels()
                .checked_mul(16)
                .context("GPU host estimate overflow")?;
            let fixed = match algorithm.name() {
                "ri" => 8192,
                "ari2" => 40960,
                _ => 32768,
            };
            Ok(cpu.max(
                gpu.checked_add(host)
                    .and_then(|v| v.checked_add(fixed + profile_bytes))
                    .context("GPU workspace overflow")?,
            ))
        } else {
            let fixed = match algorithm.name() {
                "mlri" => 2048,
                "mhc" => 24, // CFA uniform and two four-byte dummy bindings.
                _ => 16,
            };
            cpu.checked_add(gpu)
                .and_then(|v| v.checked_add(fixed + profile_bytes))
                .context("GPU workspace overflow")
        }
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
            if let Some(gpu) = &self.gpu {
                gpu.release_mhc_workspace();
            }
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
        if let Some(gpu) = &self.gpu {
            gpu.release_mhc_workspace();
        }
        CpuBackend.demosaic(algorithm, input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vkdemosaic_core::{
        algorithms::{ARI, ARI2, GDWI, MHC, MLRI, RI},
        image::BayerPattern,
    };
    #[test]
    fn mhc_workspace_is_reused_and_released_before_incompatible_admission() {
        let gpu = match VulkanBackend::new_profiled() {
            Ok(g) => g,
            Err(e) => {
                assert!(
                    std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                    "{e:#}"
                );
                return;
            }
        };
        for (w, h) in [(1, 1), (1, 2), (2, 1), (3, 5)] {
            let tiny = Size::new(w, h).unwrap();
            // Retained raw/RGB/readback plus fixed uniforms/dummy bindings,
            // host raw/RGB and optional timestamp buffers fit admission.
            assert!(gpu.working_bytes(tiny, &MHC).unwrap() >= 44 * tiny.pixels() + 24 + 64);
        }
        let size = Size::new(27, 25).unwrap();
        for pattern in BayerPattern::ALL {
            let input = BayerImage::new(
                Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 37. - 0.2),
                pattern,
            )
            .unwrap();
            let expected = CpuBackend.demosaic(&MHC, &input).unwrap();
            let actual = gpu.demosaic(&MHC, &input).unwrap();
            assert!(gpu.mhc_workspace.lock().unwrap().is_some());
            for (a, b) in actual
                .planes()
                .iter()
                .flat_map(|p| p.data())
                .zip(expected.planes().iter().flat_map(|p| p.data()))
            {
                assert!((a - b).abs() < 1e-6);
            }
            let p = gpu.last_benchmark_profile().unwrap();
            assert!(p.total_ms > 0. && p.host_encode_submit_ms >= 0. && p.mapping_wait_ms >= 0.);
            assert_eq!(
                p.gpu_execution_ms.is_some(),
                gpu.device
                    .features()
                    .contains(wgpu::Features::TIMESTAMP_QUERY)
            );
            assert_eq!(
                p.gpu_copies_ms.is_some(),
                gpu.device
                    .features()
                    .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
            );
        }
        gpu.working_bytes(size, &MHC).unwrap();
        assert!(gpu.mhc_workspace.lock().unwrap().is_some());
        gpu.working_bytes(Size::new(3, 5).unwrap(), &MHC).unwrap();
        assert!(gpu.mhc_workspace.lock().unwrap().is_none());
        let input = BayerImage::new(Plane::from_fn(size, |_, _| 0.4), BayerPattern::Rggb).unwrap();
        gpu.demosaic(&MHC, &input).unwrap();
        gpu.working_bytes(size, &GDWI).unwrap();
        assert!(gpu.mhc_workspace.lock().unwrap().is_none());
    }
    #[test]
    fn missing_shader_f64_keeps_mhc_on_gpu_and_falls_back_for_ri_ari() {
        let gpu = match pollster::block_on(VulkanBackend::initialize(None, false)) {
            Ok(g) => g,
            Err(e) => {
                if std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_some() {
                    panic!("{e:#}");
                }
                return;
            }
        };
        assert!(gpu.supports(&MHC));
        assert!(!gpu.supports(&RI));
        assert!(!gpu.supports(&ARI));
        assert!(!gpu.supports(&ARI2));
        let size = Size::new(5, 5).unwrap();
        let input = BayerImage::new(
            Plane::from_fn(size, |x, y| (x + y) as f32 / 13.),
            BayerPattern::Rggb,
        )
        .unwrap();
        assert!(gpu.demosaic(&RI, &input).is_err());
        gpu.demosaic(&MHC, &input).unwrap();
        assert!(gpu.mhc_workspace.lock().unwrap().is_some());
        let auto = AutoBackend {
            gpu: Some(gpu),
            disabled: AtomicBool::new(false),
        };
        assert_eq!(
            auto.working_bytes(size, &ARI).unwrap(),
            CpuBackend.working_bytes(size, &ARI).unwrap()
        );
        assert!(
            auto.gpu
                .as_ref()
                .unwrap()
                .mhc_workspace
                .lock()
                .unwrap()
                .is_none()
        );
        let expected = CpuBackend.demosaic(&ARI, &input).unwrap();
        let actual = auto.demosaic(&ARI, &input).unwrap();
        assert_eq!(auto.name(), "cpu");
        for (a, b) in actual.planes().iter().zip(expected.planes()) {
            assert_eq!(a.data(), b.data());
        }
    }
    #[test]
    fn gpu_limit_failure_retries_and_disables_vulkan() {
        // MLRI's packed binding can fail even when a single f32 plane fits.
        for (algorithm, limit) in [
            (&GDWI as &dyn DemosaicAlgorithm, 64),
            (&MLRI, 128),
            (&MHC, 64),
            (&RI, 128),
            (&ARI, 128),
            (&ARI2, 128),
        ] {
            let gpu = match pollster::block_on(VulkanBackend::initialize(Some(limit), true)) {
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
