//! Vulkan MHC, DWI/GDWI, RI, MLRI, ARI and ARI2. Transfer definitions live in core; Vulkan executes them in-place.
mod ari;
mod ari2;
mod memory;
mod mhc;
mod mlri;
mod precision;
mod profile;
mod readback;
mod residual;
mod transfer;
mod workspace;
use anyhow::{Context, Result, ensure};
pub use profile::{BenchmarkProfile, StageTiming};
use rayon::prelude::*;
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
pub use vkdemosaic_core::backend::GpuPrecision;
use vkdemosaic_core::{
    backend::{ComputeBackend, CpuBackend, DemosaicAlgorithm},
    image::{BayerImage, Interpolation, Linear, Plane, RgbImage, Size},
    tiling::MemoryLimitedBackend,
};

pub struct VulkanBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    basic: [OnceLock<precision::BasicPipelines>; 3],
    transfer: Mutex<HashMap<vkdemosaic_core::transfer::BuiltinTransfer, Arc<transfer::Pipelines>>>,
    mlri: [OnceLock<mlri::MlriPipelines>; 3],
    residual: [OnceLock<residual::ResidualPipelines>; 3],
    shader_f64: bool,
    mhc_workspace: Mutex<Option<mhc::Frame>>,
    adapter_name: String,
    serial: Mutex<()>,
    profiling: bool,
    precision: GpuPrecision,
    memory_limit: Option<usize>,
    memory_policy: vkdemosaic_core::memory::MemoryPolicy,
    memory: memory::DeviceMemory,
    workspace: Mutex<workspace::Workspace>,
    profile_frame: Mutex<Option<profile::Frame>>,
    last_profile: Mutex<Option<BenchmarkProfile>>,
}
impl VulkanBackend {
    /// Cap device buffers/readback separately from full-frame host storage.
    /// The scheduler's common tiling layer adapts frames to this limit.
    pub fn with_memory_limit(mut self, bytes: usize) -> Result<Self> {
        ensure!(bytes > 0, "GPU memory limit must be positive");
        self.memory_limit = Some(bytes);
        self.memory_policy = vkdemosaic_core::memory::MemoryPolicy::Fixed(bytes);
        Ok(self)
    }
    pub fn with_memory_policy(
        mut self,
        policy: vkdemosaic_core::memory::MemoryPolicy,
    ) -> Result<Self> {
        if let vkdemosaic_core::memory::MemoryPolicy::Fixed(bytes) = policy {
            return self.with_memory_limit(bytes);
        }
        self.memory_policy = policy;
        self.memory_limit = None;
        Ok(self)
    }
    pub fn with_precision(mut self, precision: GpuPrecision) -> Self {
        self.release_workspace();
        for pipeline in &mut self.residual {
            pipeline.take();
        }
        self.precision = precision;
        self
    }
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
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds {
                for_resource_creation: None,
                for_device_loss: None,
            },
            ..Default::default()
        });
        let mut adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await
            .context("no Vulkan adapter")?;
        let info = adapter.get_info();
        // wgpu 27 rejects a creation if ANY eligible heap exceeds its budget.
        // On discrete cards that includes the small device-local BAR heap, even
        // when the allocation belongs to the large VRAM heap. Use its guard on
        // integrated/software adapters; discrete admission uses safe telemetry.
        if matches!(
            info.device_type,
            wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu
        ) {
            let guarded = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN,
                memory_budget_thresholds: wgpu::MemoryBudgetThresholds {
                    for_resource_creation: Some(90),
                    for_device_loss: None,
                },
                ..Default::default()
            });
            adapter = guarded
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: None,
                })
                .await
                .context("no guarded Vulkan adapter")?;
        }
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
        required_features |= adapter.features() & wgpu::Features::SHADER_F16;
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
        let basic = std::array::from_fn(|_| OnceLock::new());
        let _ = basic[GpuPrecision::Float32 as usize].set(precision::BasicPipelines::new(
            &device,
            &layout,
            GpuPrecision::Float32,
        ));
        let mlri = std::array::from_fn(|_| OnceLock::new());
        let _ = mlri[GpuPrecision::Float32 as usize]
            .set(mlri::MlriPipelines::new(&device, GpuPrecision::Float32));
        let shader_f64 = required_features.contains(wgpu::Features::SHADER_F64);
        if let Some(e) = device.pop_error_scope().await {
            anyhow::bail!("Vulkan shader initialization failed: {e}");
        }
        Ok(Self {
            device,
            queue,
            layout,
            basic,
            transfer: Mutex::new(HashMap::new()),
            mlri,
            residual: std::array::from_fn(|_| OnceLock::new()),
            shader_f64,
            mhc_workspace: Mutex::new(None),
            memory: memory::DeviceMemory::new(&info),
            memory_policy: Default::default(),
            workspace: Mutex::new(workspace::Workspace::default()),
            adapter_name: info.name,
            serial: Mutex::new(()),
            profiling,
            precision: GpuPrecision::default(),
            memory_limit: None,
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
    fn profile_stage_started(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        name: impl FnOnce() -> String,
    ) -> Option<u32> {
        if !self.profiling {
            return None;
        }
        self.profile_frame
            .lock()
            .expect("profile lock")
            .as_mut()?
            .stage(encoder, name())
    }
    fn profile_stage_finished(&self, encoder: &mut wgpu::CommandEncoder, end: Option<u32>) {
        if let Some(end) = end
            && let Some(frame) = self.profile_frame.lock().expect("profile lock").as_ref()
        {
            frame.stamp(encoder, end);
        }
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
    fn workspace_buffer(&self, label: &str, bytes: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.workspace
            .lock()
            .expect("workspace lock")
            .buffer(&self.device, label, bytes, usage)
    }
    fn workspace_upload(
        &self,
        label: &str,
        data: &[u8],
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let buffer = self.workspace_buffer(
            label,
            data.len() as u64,
            usage | wgpu::BufferUsages::COPY_DST,
        );
        self.queue.write_buffer(&buffer, 0, data);
        buffer
    }
    fn workspace_group(&self, descriptor: &wgpu::BindGroupDescriptor<'_>) -> wgpu::BindGroup {
        self.workspace
            .lock()
            .expect("workspace lock")
            .group(&self.device, descriptor)
    }
    fn discard_workspace(&self) {
        self.release_mhc_workspace();
        *self.workspace.lock().expect("workspace lock") = Default::default();
        // Completed submissions can leave resource destruction deferred.
        let _ = self.device.poll(wgpu::PollType::Poll);
    }
    fn retained_bytes(&self) -> usize {
        self.workspace.lock().expect("workspace lock").reserved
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
            if algorithm.name() == "ari2" {
                let padded = (size.width as u64 + 6) * (size.height as u64 + 6) * 16;
                ensure!(
                    padded <= u64::from(self.device.limits().max_storage_buffer_binding_size)
                        && padded <= self.device.limits().max_buffer_size,
                    "ARI2 extended rows exceed Vulkan storage limit"
                );
            }
            if matches!(algorithm.name(), "ri" | "ari" | "ari2") {
                let maximum = self.device.limits().max_compute_workgroups_per_dimension as usize;
                ensure!(
                    size.width.div_ceil(2) <= maximum && size.height.div_ceil(2) <= maximum,
                    "frame exceeds Vulkan guided-filter dispatch limits"
                );
            }
        }
        Ok(bytes)
    }
    fn execute<D>(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<D>,
        curve: Option<vkdemosaic_core::transfer::BuiltinTransfer>,
    ) -> Result<RgbImage<Interpolation>> {
        let _serial = self
            .serial
            .lock()
            .map_err(|_| anyhow::anyhow!("Vulkan backend lock poisoned"))?;
        ensure!(
            self.supports(algorithm),
            "requested {} GPU precision is unavailable for {}",
            self.precision.name(),
            algorithm.name()
        );
        let size = input.size();
        if algorithm.name() != "mhc" {
            self.release_mhc_workspace();
        }
        let bytes = self.validate_algorithm_size(size, algorithm)?;
        let retained = self.retained_bytes();
        let required = device_working_bytes(size, algorithm, self.profiling)?;
        let limit = self
            .memory_limit
            .unwrap_or_else(|| self.memory.limit(self.memory_policy, retained, true));
        if required > limit {
            return Err(memory::AdmissionError(required, limit).into());
        }
        if retained > limit {
            self.discard_workspace();
        }
        let input_limit = curve.map_or(32., |curve| curve.linear_input_limit(32.));
        // ARI2's tiny-frame direct diagonal path amplifies half rounding after
        // FP32 transfer; use FP32 on the same sub-32-pixel path.
        let tiny_ari2 = algorithm.name() == "ari2" && (size.width < 32 || size.height < 32);
        let precision = if self.precision == GpuPrecision::Half
            && (tiny_ari2
                || !self.device.features().contains(wgpu::Features::SHADER_F16)
                || input.samples().iter().any(|v| v.abs() > input_limit))
        {
            GpuPrecision::Float32
        } else {
            self.precision
        };
        let key = format!("{}:{}:{curve:?}", algorithm.name(), precision.name());
        let extended_pixels = if algorithm.name() == "ari2" {
            (size.width + 6) * (size.height + 6)
        } else {
            0
        };
        let reused = self.workspace.lock().expect("workspace lock").begin(
            &key,
            size.pixels(),
            extended_pixels,
            required,
        );
        if !reused && algorithm.name() == "mhc" {
            self.release_mhc_workspace();
        }
        if self.profiling {
            *self.last_profile.lock().expect("profile lock") = None;
            let mut frame = profile::Frame::new(&self.device);
            frame.profile.processed_pixels = size.pixels();
            frame.profile.precision = precision.name();
            frame.profile.workspace_reused = reused;
            *self.profile_frame.lock().expect("profile lock") = Some(frame);
        }
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let operation = (|| -> Result<RgbImage<Interpolation>> {
            let transfer = curve.map(|curve| transfer::Frame {
                curve,
                parameters: self.workspace_upload(
                    "demosaic transfer dimensions",
                    bytemuck::cast_slice(&[size.width as u32, size.height as u32, 0u32, 0u32]),
                    wgpu::BufferUsages::UNIFORM,
                ),
            });
            let transfer = transfer.as_ref();
            if algorithm.name() == "mhc" {
                return self.execute_mhc(input, bytes, precision, transfer);
            }
            if algorithm.name() == "mlri" {
                return self.mlri[precision as usize]
                    .get_or_init(|| mlri::MlriPipelines::new(&self.device, precision))
                    .execute(self, input, bytes, transfer);
            }
            if matches!(algorithm.name(), "ri" | "ari" | "ari2") {
                ensure!(
                    precision != GpuPrecision::Float64 || self.shader_f64,
                    "float64 Vulkan requires shader f64"
                );
                // Keep fast methods free of ARI shader compilation at startup.
                let pipelines = self.residual[precision as usize]
                    .get_or_init(|| residual::ResidualPipelines::new(&self.device, precision));
                return pipelines.execute(
                    self,
                    input,
                    bytes,
                    algorithm.name() != "ri",
                    algorithm.name() == "ari2",
                    transfer,
                );
            }
            let input_buffer = self.workspace_upload(
                "Bayer",
                bytemuck::cast_slice(input.samples()),
                wgpu::BufferUsages::STORAGE,
            );
            let planes: [wgpu::Buffer; 5] = std::array::from_fn(|i| {
                self.workspace_buffer(
                    "GDWI plane",
                    if precision == GpuPrecision::Half && (i == 1 || i == 2) {
                        (bytes / 2).next_multiple_of(4)
                    } else {
                        bytes
                    },
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                )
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
            let uniform = self.workspace_upload(
                "dimensions and CFA",
                bytemuck::cast_slice(&parameters),
                wgpu::BufferUsages::UNIFORM,
            );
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
            let bindings = self.workspace_group(&wgpu::BindGroupDescriptor {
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
            self.forward_transfer(&mut encoder, &input_buffer, size, transfer);
            let basic = self.basic[precision as usize].get_or_init(|| {
                precision::BasicPipelines::new(&self.device, &self.layout, precision)
            });
            let pipelines = if algorithm.name() == "dwi" {
                &basic.dwi
            } else {
                &basic.gdwi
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
            self.read_rgb(
                encoder,
                [&planes[3], &planes[0], &planes[4]],
                size,
                bytes,
                transfer,
            )
        })();
        // Always balance scopes, including map/device errors. Explicit Vulkan returns
        // the error; auto mode can reuse the untouched encoded Bayer on CPU.
        let validation = pollster::block_on(self.device.pop_error_scope());
        let memory = pollster::block_on(self.device.pop_error_scope());
        if self.profiling
            && let Some(mut frame) = self.profile_frame.lock().expect("profile lock").take()
        {
            frame.profile.total_ms = frame.start.elapsed().as_secs_f64() * 1000.;
            let workspace = self.workspace.lock().expect("workspace lock");
            frame.profile.allocations = workspace.allocations;
            frame.profile.reuses = workspace.reuses;
            frame.profile.cached_bytes = workspace.reserved;
            *self.last_profile.lock().expect("profile lock") = Some(frame.profile);
        }
        // Failed allocations can also invalidate downstream bindings. Keep
        // the typed memory error so tiling can reduce the failed workspace.
        if let Some(e) = memory.or(validation) {
            self.discard_workspace();
            return Err(anyhow::Error::new(e).context("Vulkan execution failed"));
        }
        if operation.is_err() {
            self.discard_workspace();
        }
        operation
    }
    fn read_rgb(
        &self,
        encoder: wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        bytes: u64,
        transfer: Option<&transfer::Frame>,
    ) -> Result<RgbImage<Interpolation>> {
        self.read_rgb_buffer(encoder, planes, size, bytes, None, transfer)
    }
    fn read_rgb_buffer(
        &self,
        mut encoder: wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        bytes: u64,
        cached: Option<&wgpu::Buffer>,
        transfer: Option<&transfer::Frame>,
    ) -> Result<RgbImage<Interpolation>> {
        if let Some(parameters) = transfer {
            for plane in planes {
                self.dispatch_transfer(&mut encoder, plane, parameters, size, true);
            }
        }
        let allocation = Instant::now();
        let owned = cached.is_none().then(|| {
            self.workspace_buffer(
                "RGB readback",
                bytes * 3,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            )
        });
        let readback = cached.unwrap_or_else(|| owned.as_ref().unwrap());
        let allocation_ms = allocation.elapsed().as_secs_f64() * 1000.;
        if self.profiling
            && let Some(frame) = self.profile_frame.lock().expect("profile lock").as_mut()
        {
            frame.profile.host_allocation_upload_ms += allocation_ms;
            frame.stamp(&mut encoder, 1);
            frame.stamp(&mut encoder, 2);
        }
        for (i, p) in planes.into_iter().enumerate() {
            encoder.copy_buffer_to_buffer(p, 0, readback, bytes * i as u64, bytes);
        }
        if self.profiling
            && let Some(frame) = self.profile_frame.lock().expect("profile lock").as_mut()
        {
            frame.stamp(&mut encoder, 3);
            if let Some((queries, resolved, mapped)) = &frame.timestamps {
                let count = frame.query_count();
                encoder.resolve_query_set(queries, 0..count, resolved, 0);
                encoder.copy_buffer_to_buffer(resolved, 0, mapped, 0, u64::from(count) * 8);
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
        readback
            .slice(..bytes * 3)
            .map_async(wgpu::MapMode::Read, move |r| {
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
                for (i, stage) in frame.profile.stages.iter_mut().enumerate() {
                    stage.gpu_ms =
                        Some(ticks[5 + 2 * i].wrapping_sub(ticks[4 + 2 * i]) as f64 * period);
                }
                if frame.encoder_timestamps {
                    frame.profile.gpu_copies_ms =
                        Some(ticks[3].wrapping_sub(ticks[2]) as f64 * period);
                }
                drop(mapped);
                readback.unmap();
            }
        }
        let copying = Instant::now();
        let mapped = readback.slice(..bytes * 3).get_mapped_range();
        let output: Result<Vec<_>> = mapped
            .par_chunks_exact(bytes as usize)
            .map(|plane| Plane::new(size, readback::copy_plane(plane)))
            .collect();
        drop(mapped);
        readback.unmap();
        if self.profiling
            && let Some(frame) = self.profile_frame.lock().expect("profile lock").as_mut()
        {
            frame.profile.host_copy_ms = copying.elapsed().as_secs_f64() * 1000.;
        }
        let image = RgbImage::from_planes(
            output?
                .try_into()
                .map_err(|_| anyhow::anyhow!("GPU plane count mismatch"))?,
        )?;
        image.ensure_finite()?;
        Ok(image)
    }
}
impl ComputeBackend for VulkanBackend {
    fn transfer_precision(&self) -> GpuPrecision {
        self.precision
    }
    fn supports_transfer(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        curve: &dyn vkdemosaic_core::transfer::DemosaicTransfer,
    ) -> bool {
        self.supports(algorithm) && curve.builtin().is_some()
    }
    fn try_demosaic_with_transfer(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<Linear>,
        curve: &dyn vkdemosaic_core::transfer::DemosaicTransfer,
    ) -> Result<Option<RgbImage<Linear>>> {
        if !self.supports_transfer(algorithm, curve) {
            return Ok(None);
        }
        self.validate_frame(input.size(), algorithm)?;
        let program = curve
            .builtin()
            .filter(|curve| *curve != vkdemosaic_core::transfer::BuiltinTransfer::Linear);
        let output = self.execute(algorithm, input, program)?;
        Ok(Some(RgbImage::from_planes(output.into_planes())?))
    }
    fn name(&self) -> &'static str {
        "vulkan"
    }
    fn supports(&self, algorithm: &dyn DemosaicAlgorithm) -> bool {
        matches!(
            algorithm.name(),
            "dwi" | "gdwi" | "mlri" | "mhc" | "ri" | "ari" | "ari2"
        ) && (self.precision != GpuPrecision::Float64 || self.shader_f64)
    }
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
        frame_working_bytes(size, algorithm, self.profiling)
    }

    fn resources(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
    ) -> Result<vkdemosaic_core::backend::ResourceEstimate> {
        let device_bytes = device_working_bytes(size, algorithm, self.profiling)?;
        let total = self.working_bytes(size, algorithm)?;
        Ok(vkdemosaic_core::backend::ResourceEstimate {
            host_bytes: frame_working_bytes(size, algorithm, self.profiling)? - device_bytes,
            workspace_bytes: total
                - (frame_working_bytes(size, algorithm, self.profiling)? - device_bytes),
            device_bytes,
        })
    }
    fn cached_workspace_bytes(&self) -> usize {
        self.retained_bytes()
    }
    fn trim_workspace(&self, limit: usize, size: Size) {
        if self.retained_bytes() > limit.saturating_sub(size.pixels() * 16) {
            self.release_workspace();
        }
    }
    fn release_workspace(&self) {
        let _serial = self
            .serial
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.discard_workspace();
    }
    fn validate_frame(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<()> {
        ensure!(
            self.supports(algorithm),
            "Vulkan does not support {}",
            algorithm.name()
        );
        self.validate_algorithm_size(size, algorithm)?;
        {
            let limit = self.memory_limit.unwrap_or_else(|| {
                self.memory
                    .limit(self.memory_policy, self.retained_bytes(), false)
            });
            let bytes = device_working_bytes(size, algorithm, self.profiling)?;
            if bytes > limit {
                return Err(memory::AdmissionError(bytes, limit).into());
            }
        }
        Ok(())
    }
    fn is_memory_error(&self, error: &anyhow::Error) -> bool {
        is_gpu_memory_error(error)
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
        self.validate_frame(input.size(), algorithm)?;
        self.execute(algorithm, input, None)
    }
}

fn is_gpu_memory_error(error: &anyhow::Error) -> bool {
    error.downcast_ref::<memory::AdmissionError>().is_some()
        || matches!(
            error.downcast_ref::<wgpu::Error>(),
            Some(wgpu::Error::OutOfMemory { .. })
        )
}

fn frame_working_bytes(
    size: Size,
    algorithm: &dyn DemosaicAlgorithm,
    profiling: bool,
) -> Result<usize> {
    let gpu = device_working_bytes(size, algorithm, profiling)?;
    let host = size
        .pixels()
        .checked_mul(16)
        .context("GPU host estimate overflow")?;
    gpu.checked_add(host).context("GPU workspace overflow")
}

fn device_working_bytes(
    size: Size,
    algorithm: &dyn DemosaicAlgorithm,
    profiling: bool,
) -> Result<usize> {
    let gpu = size
        .pixels()
        .checked_mul(match algorithm.name() {
            "mlri" => 140,
            "ri" => 132,
            "ari" => 212,
            "ari2" => 236,
            "mhc" => 28,
            _ => 36,
        })
        .context("GPU storage estimate overflow")?;
    let profile_bytes = if profiling {
        profile::RESERVED_BYTES
    } else {
        0
    };
    let fixed = match algorithm.name() {
        "ri" => 8192,
        "ari" => 32768,
        "ari2" => 65536,
        "mlri" => 2048,
        "mhc" => 24, // CFA uniform and two four-byte dummy bindings.
        _ => 16,
    };
    let padding = if algorithm.name() == "ari2" {
        size.width
            .checked_add(size.height)
            .and_then(|n| n.checked_mul(6))
            .and_then(|n| n.checked_add(36))
            .and_then(|n| n.checked_mul(64))
            .context("ARI2 halo storage overflow")?
    } else {
        0
    };
    gpu.checked_add(padding)
        .and_then(|n| n.checked_add(fixed + 16 + profile_bytes))
        .context("GPU workspace overflow")
}
/// Automatic fallback also handles device loss and oversized GPU bindings.
/// After a runtime failure this process uses CPU for the remaining frames.
pub struct AutoBackend {
    requested_precision: GpuPrecision,
    pub gpu: Option<VulkanBackend>,
    disabled: AtomicBool,
}
impl AutoBackend {
    pub fn with_precision(mut self, precision: GpuPrecision) -> Self {
        self.requested_precision = precision;
        self.gpu = self.gpu.map(|gpu| gpu.with_precision(precision));
        self
    }
    pub fn cpu_only() -> Self {
        Self {
            requested_precision: GpuPrecision::Float32,
            gpu: None,
            disabled: AtomicBool::new(true),
        }
    }
    pub fn new() -> Self {
        match VulkanBackend::new() {
            Ok(gpu) => Self {
                requested_precision: GpuPrecision::Float32,
                gpu: Some(gpu),
                disabled: AtomicBool::new(false),
            },
            Err(e) => {
                eprintln!("Vulkan unavailable ({e:#}); using CPU");
                Self {
                    requested_precision: GpuPrecision::Float32,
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
    fn transfer_precision(&self) -> GpuPrecision {
        self.gpu
            .as_ref()
            .map_or(self.requested_precision, |gpu| gpu.precision)
    }
    fn supports_transfer(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        curve: &dyn vkdemosaic_core::transfer::DemosaicTransfer,
    ) -> bool {
        !self.disabled.load(Ordering::Relaxed)
            && self
                .gpu
                .as_ref()
                .is_some_and(|gpu| gpu.supports_transfer(algorithm, curve))
    }
    fn try_demosaic_with_transfer(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<Linear>,
        curve: &dyn vkdemosaic_core::transfer::DemosaicTransfer,
    ) -> Result<Option<RgbImage<Linear>>> {
        if !self.supports_transfer(algorithm, curve) {
            return Ok(None);
        }
        let gpu = self.gpu.as_ref().unwrap();
        match gpu.try_demosaic_with_transfer(algorithm, input, curve) {
            Ok(output) => Ok(output),
            Err(error) => {
                if gpu.is_memory_error(&error) && algorithm.tiling_radius().is_some() {
                    gpu.release_workspace();
                    let tiled =
                        gpu.working_bytes(input.size(), algorithm)
                            .and_then(|workspace_limit| {
                                MemoryLimitedBackend {
                                    inner: gpu,
                                    workspace_limit,
                                }
                                .retry_tiled_with_transfer(algorithm, input, curve)
                            });
                    if let Ok(output) = tiled {
                        return Ok(Some(output));
                    }
                }
                self.disabled.store(true, Ordering::Relaxed);
                gpu.release_workspace();
                eprintln!("Vulkan transfer failed ({error:#}); retrying with CPU transfer");
                Ok(None)
            }
        }
    }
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
    fn validate_frame(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<()> {
        if let Some(gpu) = &self.gpu
            && !self.disabled.load(Ordering::Relaxed)
            && gpu.supports(algorithm)
        {
            match gpu.validate_frame(size, algorithm) {
                Ok(()) => Ok(()),
                // Let the minimum useful source tile take the ordinary CPU
                // fallback path if even its halo cannot fit this device.
                Err(_)
                    if algorithm.tiling_radius().is_some_and(|radius| {
                        size.width <= radius.saturating_mul(2).saturating_add(1)
                            && size.height <= radius.saturating_mul(2).saturating_add(1)
                    }) =>
                {
                    Ok(())
                }
                Err(error) => Err(error),
            }
        } else {
            Ok(())
        }
    }
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
        if let Some(gpu) = &self.gpu
            && !self.disabled.load(Ordering::Relaxed)
            && gpu.supports(algorithm)
            && gpu.validate_algorithm_size(size, algorithm).is_ok()
        {
            // Device frame buffers are dropped before a CPU retry, so the
            // larger sequential workspace covers both routes without adding
            // scratch that explicit Vulkan processing cannot use.
            fallback_working_bytes(size, algorithm, gpu.working_bytes(size, algorithm)?)
        } else {
            CpuBackend.working_bytes(size, algorithm)
        }
    }
    fn resources(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
    ) -> Result<vkdemosaic_core::backend::ResourceEstimate> {
        let cpu = CpuBackend.resources(size, algorithm)?;
        if let Some(gpu) = &self.gpu
            && !self.disabled.load(Ordering::Relaxed)
            && gpu.supports(algorithm)
        {
            let g = gpu.resources(size, algorithm)?;
            Ok(vkdemosaic_core::backend::ResourceEstimate {
                host_bytes: g.host_bytes.max(cpu.host_bytes),
                workspace_bytes: g.workspace_bytes.max(cpu.workspace_bytes),
                device_bytes: g.device_bytes,
            })
        } else {
            Ok(cpu)
        }
    }
    fn cached_workspace_bytes(&self) -> usize {
        self.gpu.as_ref().map_or(0, |g| g.cached_workspace_bytes())
    }
    fn trim_workspace(&self, limit: usize, size: Size) {
        if let Some(gpu) = &self.gpu {
            gpu.trim_workspace(limit, size);
        }
    }
    fn release_workspace(&self) {
        if let Some(gpu) = &self.gpu {
            gpu.release_workspace();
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
                    if gpu.is_memory_error(&e) && algorithm.tiling_radius().is_some() {
                        gpu.release_workspace();
                        let tiled = gpu.working_bytes(input.size(), algorithm).and_then(
                            |workspace_limit| {
                                MemoryLimitedBackend {
                                    inner: gpu,
                                    workspace_limit,
                                }
                                .retry_tiled(algorithm, input)
                            },
                        );
                        if let Ok(out) = tiled {
                            return Ok(out);
                        }
                    }
                    self.disabled.store(true, Ordering::Relaxed);
                    eprintln!("Vulkan failed ({e:#}); retrying on CPU");
                }
            }
        }
        self.disabled.store(true, Ordering::Relaxed);
        if let Some(gpu) = &self.gpu {
            gpu.release_workspace();
        }
        CpuBackend.demosaic(algorithm, input)
    }
}

fn fallback_working_bytes(
    size: Size,
    algorithm: &dyn DemosaicAlgorithm,
    gpu_bytes: usize,
) -> Result<usize> {
    Ok(gpu_bytes.max(CpuBackend.working_bytes(size, algorithm)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use vkdemosaic_core::{
        algorithms::{ARI, ARI2, DWI, GDWI, MHC, MLRI, RI},
        develop::DevelopOptions,
        encoding::ExrSettings,
        image::BayerPattern,
        scheduling,
        transfer::{self, DemosaicTransfer, LINEAR, SRGB},
    };
    #[test]
    fn tiny_ari2_half_keeps_gpu_execution_with_float32_arithmetic() {
        let gpu = match VulkanBackend::new_profiled() {
            Ok(gpu) => gpu.with_precision(GpuPrecision::Half),
            Err(error) => {
                assert!(
                    std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                    "{error:#}"
                );
                return;
            }
        };
        let size = Size::new(3, 5).unwrap();
        let input = BayerImage::new(
            Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 40. - 0.2),
            BayerPattern::Grbg,
        )
        .unwrap();
        for curve in [&LINEAR as &dyn DemosaicTransfer, &SRGB] {
            assert!(
                gpu.try_demosaic_with_transfer(&ARI2, &input, curve)
                    .unwrap()
                    .is_some()
            );
            assert_eq!(gpu.last_benchmark_profile().unwrap().precision, "float32");
        }
    }
    #[test]
    fn transfer_admission_failure_keeps_original_input_and_requested_precision() {
        let gpu = match VulkanBackend::new() {
            Ok(g) => g
                .with_precision(GpuPrecision::Float64)
                .with_memory_limit(1)
                .unwrap(),
            Err(e) => {
                assert!(
                    std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                    "{e:#}"
                );
                return;
            }
        };
        let auto = AutoBackend {
            requested_precision: GpuPrecision::Float32,
            gpu: Some(gpu),
            disabled: AtomicBool::new(false),
        };
        let size = Size::new(35, 31).unwrap();
        let input = BayerImage::new(
            Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 10. - 0.2),
            BayerPattern::Bggr,
        )
        .unwrap();
        let original: Vec<_> = input.samples().iter().map(|v| v.to_bits()).collect();
        assert!(
            auto.try_demosaic_with_transfer(&MHC, &input, &SRGB)
                .unwrap()
                .is_none()
        );
        assert_eq!(auto.name(), "cpu");
        assert_eq!(auto.transfer_precision(), GpuPrecision::Float64);
        assert_eq!(
            input
                .samples()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            original
        );
        let encoded = transfer::encode_bayer_precision(input, &SRGB, auto.transfer_precision());
        let expected = CpuBackend.demosaic(&MHC, &encoded).unwrap();
        let actual = auto.demosaic(&MHC, &encoded).unwrap();
        for (a, b) in actual
            .planes()
            .iter()
            .flat_map(|p| p.data())
            .zip(expected.planes().iter().flat_map(|p| p.data()))
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    struct ResidualAdmission {
        fallback: bool,
    }
    #[test]
    fn allocation_error_classification_preserves_context_without_matching_messages() {
        let memory = anyhow::Error::new(wgpu::Error::OutOfMemory {
            source: Box::new(std::io::Error::other("device allocation failed")),
        })
        .context("Vulkan execution failed")
        .context("tile interior (10, 20)");
        assert!(is_gpu_memory_error(&memory));
        let validation = anyhow::Error::new(wgpu::Error::Validation {
            source: Box::new(std::io::Error::other("invalid binding")),
            description: "out of memory mentioned in a validation message".into(),
        });
        assert!(!is_gpu_memory_error(&validation));
        assert!(!is_gpu_memory_error(&anyhow::anyhow!("out of memory")));
    }
    #[test]
    fn all_algorithms_admit_large_frames_with_tiling_and_cpu_fallback_under_4gib() {
        let size = Size::new(8352, 5586).unwrap();
        let settings = ExrSettings {
            parallel_blocks: Some(1),
            ..Default::default()
        };
        let limit = vkdemosaic_core::memory::FALLBACK_BYTES;
        for algorithm in [
            &MHC as &dyn DemosaicAlgorithm,
            &DWI,
            &GDWI,
            &MLRI,
            &RI,
            &ARI,
            &ARI2,
        ] {
            for fallback in [false, true] {
                let backend = ResidualAdmission { fallback };
                let options = DevelopOptions {
                    algorithm: crate_algorithm(algorithm),
                    ..Default::default()
                };
                let full =
                    scheduling::estimate(size, 59_213_910, &options, &settings, &backend).unwrap();
                let overhead = full - backend.working_bytes(size, algorithm).unwrap();
                let tiled = MemoryLimitedBackend {
                    inner: &backend,
                    workspace_limit: limit - overhead,
                };
                let reserved =
                    scheduling::estimate(size, 59_213_910, &options, &settings, &tiled).unwrap();
                assert!(
                    reserved <= limit,
                    "{} fallback={fallback}: {reserved}",
                    algorithm.name()
                );
                assert!(reserved <= full);
            }
        }
    }
    fn crate_algorithm(algorithm: &dyn DemosaicAlgorithm) -> &'static dyn DemosaicAlgorithm {
        vkdemosaic_core::algorithms::lookup(algorithm.name()).unwrap()
    }
    #[test]
    fn vulkan_tiling_matches_full_frames_and_keeps_auto_on_gpu() {
        let gpu = match VulkanBackend::new() {
            Ok(gpu) => gpu.with_precision(GpuPrecision::Float64),
            Err(error) => {
                assert!(
                    std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                    "{error:#}"
                );
                eprintln!("Vulkan tiling test skipped: {error:#}");
                return;
            }
        };
        let mut auto = AutoBackend {
            requested_precision: GpuPrecision::Float32,
            gpu: Some(gpu),
            disabled: AtomicBool::new(false),
        };
        for algorithm in [
            &MHC as &dyn DemosaicAlgorithm,
            &DWI,
            &GDWI,
            &MLRI,
            &RI,
            &ARI,
            &ARI2,
        ] {
            if !auto.gpu.as_ref().unwrap().supports(algorithm) {
                assert!(
                    std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                    "required {} GPU precision unavailable",
                    algorithm.name()
                );
                continue;
            }
            let adaptive = matches!(algorithm.name(), "ari" | "ari2");
            let size = if adaptive {
                Size::new(773, 11).unwrap()
            } else {
                Size::new(241, 233).unwrap()
            };
            let cap = match algorithm.name() {
                "ari" => 1_700_000,
                "ari2" => 2_250_000,
                _ => 1024 * 1024,
            };
            for pattern in BayerPattern::ALL {
                for curve in [&LINEAR as &dyn DemosaicTransfer, &SRGB] {
                    let input = transfer::encode_bayer(
                        BayerImage::new(
                            Plane::from_fn(size, |x, y| {
                                if curve.name() == "srgb" {
                                    0.5 + ((x * 17 + y * 31) % 7) as f32 * 1e-7
                                } else {
                                    ((x * 17 + y * 31) % 97) as f32 / 37. - 0.2
                                }
                            }),
                            pattern,
                        )
                        .unwrap(),
                        curve,
                    );
                    auto.gpu.as_mut().unwrap().memory_limit = None;
                    let expected = auto
                        .gpu
                        .as_ref()
                        .unwrap()
                        .demosaic(algorithm, &input)
                        .unwrap();
                    auto.gpu.as_mut().unwrap().memory_limit = Some(cap);
                    assert!(
                        auto.gpu
                            .as_ref()
                            .unwrap()
                            .validate_frame(size, algorithm)
                            .is_err()
                    );
                    let tiled = MemoryLimitedBackend {
                        inner: &auto,
                        workspace_limit: 16 * 1024 * 1024,
                    };
                    let actual = tiled.demosaic(algorithm, &input).unwrap();
                    assert_eq!(auto.name(), "vulkan");
                    let (actual, expected) = (
                        transfer::decode_rgb(actual, curve),
                        transfer::decode_rgb(expected, curve),
                    );
                    let tolerance = if matches!(algorithm.name(), "mlri" | "ari" | "ari2") {
                        3e-4
                    } else {
                        1e-5
                    };
                    for (a, b) in actual.planes().iter().zip(expected.planes()) {
                        for (a, b) in a.data().iter().zip(b.data()) {
                            assert!(
                                (a - b).abs() <= tolerance * b.abs().max(1.),
                                "{} {pattern:?} {}: {a} vs {b}",
                                algorithm.name(),
                                curve.name()
                            );
                        }
                    }
                }
            }
        }
        // A cap below even a useful halo still permits bounded CPU fallback.
        auto.gpu.as_mut().unwrap().memory_limit = Some(1);
        let size = Size::new(5, 5).unwrap();
        let input = BayerImage::new(Plane::from_fn(size, |_, _| 0.5), BayerPattern::Rggb).unwrap();
        let limited = MemoryLimitedBackend {
            inner: &auto,
            workspace_limit: 1024 * 1024,
        };
        let actual = limited.demosaic(&RI, &input).unwrap();
        assert_eq!(auto.name(), "cpu");
        assert_eq!(actual.get(2, 2), [0.5; 3]);
    }
    impl ComputeBackend for ResidualAdmission {
        fn name(&self) -> &'static str {
            "admission-test"
        }
        fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
            true
        }
        fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
            let gpu = frame_working_bytes(size, algorithm, false)?;
            if self.fallback {
                fallback_working_bytes(size, algorithm, gpu)
            } else {
                Ok(gpu)
            }
        }
        fn demosaic(
            &self,
            _: &dyn DemosaicAlgorithm,
            _: &BayerImage<Interpolation>,
        ) -> Result<RgbImage<Interpolation>> {
            unreachable!("admission tests must not allocate full-size frames")
        }
    }
    #[test]
    fn ri_24mp_admission_fits_explicit_vulkan_but_preserves_auto_fallback_budget() {
        // The reported alley-east-van.dng failure, including its exact source
        // size and the minimum one-block encoder reservation.
        let size = Size::new(6064, 4042).unwrap();
        let options = DevelopOptions {
            algorithm: &RI,
            ..Default::default()
        };
        let settings = ExrSettings {
            parallel_blocks: Some(1),
            ..Default::default()
        };
        let estimate = |size, file_bytes, fallback| {
            scheduling::estimate(
                size,
                file_bytes,
                &options,
                &settings,
                &ResidualAdmission { fallback },
            )
            .unwrap()
        };
        let limit = vkdemosaic_core::memory::FALLBACK_BYTES;
        let explicit = estimate(size, 38_723_482, false);
        assert_eq!(explicit, 3_850_822_724);
        assert!(explicit <= limit);
        let auto = estimate(size, 38_723_482, true);
        assert_eq!(auto, 6_105_797_812);
        assert!(auto > limit);
        // Larger frames still require a larger budget, even without fallback.
        assert!(estimate(Size::new(7128, 4732).unwrap(), 37_874_522, false) > limit);
    }
    #[test]
    fn residual_admission_covers_fixed_buffers_and_each_sequential_fallback() {
        for algorithm in [&RI as &dyn DemosaicAlgorithm, &ARI, &ARI2] {
            for size in [Size::new(1, 1).unwrap(), Size::new(6064, 4042).unwrap()] {
                let gpu = frame_working_bytes(size, algorithm, false).unwrap();
                let cpu = CpuBackend.working_bytes(size, algorithm).unwrap();
                let auto = fallback_working_bytes(size, algorithm, gpu).unwrap();
                assert!(auto >= gpu && auto >= cpu);
                assert!(gpu >= 16 * size.pixels() + 8192);
                assert_eq!(
                    frame_working_bytes(size, algorithm, true).unwrap(),
                    gpu + profile::RESERVED_BYTES
                );
                if size.pixels() == 1 {
                    assert_eq!(auto, gpu); // Fixed allocations dominate tiny frames.
                } else {
                    assert!(gpu < cpu);
                    assert_eq!(auto, cpu);
                }
            }
        }
    }
    #[test]
    fn residual_backend_admission_selects_explicit_and_automatic_workspaces() {
        let gpu = match VulkanBackend::new() {
            Ok(g) => g,
            Err(e) => {
                assert!(
                    std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                    "{e:#}"
                );
                return;
            }
        };
        let auto = AutoBackend {
            requested_precision: GpuPrecision::Float32,
            gpu: Some(gpu),
            disabled: AtomicBool::new(false),
        };
        let size = Size::new(6064, 4042).unwrap();
        for algorithm in [&RI as &dyn DemosaicAlgorithm, &ARI, &ARI2] {
            let gpu = auto.gpu.as_ref().unwrap();
            let explicit = gpu.working_bytes(size, algorithm).unwrap();
            assert_eq!(
                explicit,
                frame_working_bytes(size, algorithm, false).unwrap()
            );
            assert!(explicit < CpuBackend.working_bytes(size, algorithm).unwrap());
            assert_eq!(
                auto.working_bytes(size, algorithm).unwrap(),
                CpuBackend.working_bytes(size, algorithm).unwrap()
            );
        }
    }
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
        gpu.release_workspace();
        assert!(gpu.mhc_workspace.lock().unwrap().is_none());
        let input = BayerImage::new(Plane::from_fn(size, |_, _| 0.4), BayerPattern::Rggb).unwrap();
        gpu.demosaic(&MHC, &input).unwrap();
        gpu.demosaic(&GDWI, &input).unwrap();
        assert!(gpu.mhc_workspace.lock().unwrap().is_none());
    }
    #[test]
    fn retained_workspace_handles_shapes_patterns_algorithms_and_pressure() {
        for precision in [
            GpuPrecision::Float64,
            GpuPrecision::Float32,
            GpuPrecision::Half,
        ] {
            let gpu = match VulkanBackend::new_profiled() {
                Ok(g) => g.with_precision(precision),
                Err(e) => {
                    assert!(
                        std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                        "{e:#}"
                    );
                    return;
                }
            };
            for algorithm in [
                &ARI2 as &dyn DemosaicAlgorithm,
                &ARI,
                &RI,
                &MLRI,
                &GDWI,
                &DWI,
                &MHC,
            ] {
                if !gpu.supports(algorithm) {
                    continue;
                }
                for (w, h) in [
                    (37, 29),
                    (37, 29),
                    (21, 19),
                    (3, 5),
                    (39, 31),
                    (128, 128),
                    (512, 30),
                ] {
                    for pattern in [BayerPattern::Rggb, BayerPattern::Bggr] {
                        let size = Size::new(w, h).unwrap();
                        let input = BayerImage::new(
                            Plane::from_fn(size, |x, y| ((x * 13 + y * 7) % 29) as f32 / 31. - 0.1),
                            pattern,
                        )
                        .unwrap();
                        let actual = gpu.demosaic(algorithm, &input).unwrap();
                        // Compare reused buffers with a fresh allocation in the
                        // same arithmetic mode; precision quality has separate tests.
                        let profile = gpu.last_benchmark_profile().unwrap();
                        gpu.release_workspace();
                        let expected = gpu.demosaic(algorithm, &input).unwrap();
                        for (a, b) in actual.planes().iter().zip(expected.planes()) {
                            assert_eq!(
                                a.data(),
                                b.data(),
                                "{} {precision:?} {w}x{h}",
                                algorithm.name()
                            );
                        }
                        if profile.workspace_reused {
                            assert_eq!(profile.allocations, 0);
                            assert!(profile.reuses > 0);
                        }
                    }
                }
                assert!(gpu.cached_workspace_bytes() > 0);
                gpu.trim_workspace(0, Size::new(2, 2).unwrap());
                assert_eq!(gpu.cached_workspace_bytes(), 0);
            }
        }
    }
    #[test]
    fn float32_wide_hdr_keeps_requested_arithmetic_and_workspace() {
        let gpu = match VulkanBackend::new_profiled() {
            Ok(g) => g.with_precision(GpuPrecision::Float32),
            Err(e) => {
                assert!(
                    std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                    "{e:#}"
                );
                return;
            }
        };
        if !gpu.supports(&ARI2) {
            return;
        }
        let size = Size::new(7, 9).unwrap();
        for magnitude in [0.4, 2e4, 0.3] {
            let input = BayerImage::new(
                Plane::from_fn(size, |x, y| magnitude * (0.5 + ((x + y) % 3) as f32 * 0.01)),
                BayerPattern::Gbrg,
            )
            .unwrap();
            let actual = gpu.demosaic(&ARI2, &input).unwrap();
            let expected = CpuBackend.demosaic(&ARI2, &input).unwrap();
            for (a, b) in actual
                .planes()
                .iter()
                .flat_map(|p| p.data())
                .zip(expected.planes().iter().flat_map(|p| p.data()))
            {
                assert!((a - b).abs() < 3e-3 * b.abs().max(1.));
            }
            let profile = gpu.last_benchmark_profile().unwrap();
            assert_eq!(profile.precision, "float32");
            assert_eq!(profile.workspace_reused, magnitude != 0.4);
        }
    }
    #[test]
    fn half_wide_hdr_uses_float32_for_every_algorithm() {
        let gpu = match VulkanBackend::new_profiled() {
            Ok(g) => g.with_precision(GpuPrecision::Half),
            Err(e) => {
                assert!(
                    std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                    "{e:#}"
                );
                return;
            }
        };
        let reference = VulkanBackend::new()
            .unwrap()
            .with_precision(GpuPrecision::Float32);
        let size = Size::new(7, 9).unwrap();
        let input = BayerImage::new(
            Plane::from_fn(size, |x, y| 64. * (0.5 + ((x + y) % 3) as f32 * 0.01)),
            BayerPattern::Gbrg,
        )
        .unwrap();
        for algorithm in [
            &MHC as &dyn DemosaicAlgorithm,
            &DWI,
            &GDWI,
            &MLRI,
            &RI,
            &ARI,
            &ARI2,
        ] {
            let actual = gpu.demosaic(algorithm, &input).unwrap();
            let expected = reference.demosaic(algorithm, &input).unwrap();
            for (a, b) in actual.planes().iter().zip(expected.planes()) {
                assert_eq!(a.data(), b.data(), "{} HDR fallback", algorithm.name());
            }
            assert_eq!(gpu.last_benchmark_profile().unwrap().precision, "float32");
        }
    }
    #[test]
    fn compensated_products_keep_the_rounding_residual_on_device() {
        let gpu = match VulkanBackend::new() {
            Ok(g) => g,
            Err(e) => {
                assert!(
                    std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                    "{e:#}"
                );
                return;
            }
        };
        let input = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compensation inputs"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let values = [0.12345679f32, 0.9876543f32, 1.0, 0.0];
        gpu.queue
            .write_buffer(&input, 0, bytemuck::cast_slice(&values));
        let output = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compensation output"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let source = format!(
            "{}\n@group(0) @binding(0) var<storage,read> inputs:array<vec2<f32>>;\n@group(0) @binding(1) var<storage,read_write> output:array<vec4<f32>>;\nfn compensating_one()->f32 {{return inputs[1].x;}}\n@compute @workgroup_size(1) fn main() {{let v=inputs[0];let p=pair_product(v.x,v.y);var s=vec2(0.0);for(var i=0u;i<600;i+=1) {{s=pair_add(s,p);}}output[0]=vec4(p,s);}}",
            // Supply the identity mask through the otherwise unused input slot.
            include_str!("paired.wgsl").replace("params.width>>31", "bitcast<u32>(inputs[1].y)")
        );
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("compensation"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("compensation"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("compensation"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let mapped = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compensation readback"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &mapped, 0, 16);
        gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        mapped.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).unwrap();
        });
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        rx.recv().unwrap().unwrap();
        let data = mapped.slice(..).get_mapped_range();
        let out = bytemuck::cast_slice::<u8, f32>(&data);
        let expected = f64::from(values[0]) * f64::from(values[1]);
        assert!(
            (f64::from(out[0]) + f64::from(out[1]) - expected).abs() < 1e-14,
            "product residual: {out:?}"
        );
        assert!(
            (f64::from(out[2]) + f64::from(out[3]) - expected * 600.0).abs() < 1e-11,
            "compensated sum: {out:?}"
        );
    }
    #[test]
    fn ari2_profiling_covers_all_stages_without_changing_output() {
        let gpu = match VulkanBackend::new_profiled() {
            Ok(gpu) => gpu.with_precision(GpuPrecision::Float64),
            Err(error) => {
                assert!(
                    std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                    "{error:#}"
                );
                return;
            }
        };
        if !gpu.supports(&ARI2) {
            assert!(
                std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                "required ARI2 f64 unavailable"
            );
            return;
        }
        let size = Size::new(17, 19).unwrap();
        let input = BayerImage::new(
            Plane::from_fn(size, |x, y| 0.1 + ((x * 7 + y * 3) % 23) as f32 * 0.02),
            BayerPattern::Grbg,
        )
        .unwrap();
        let expected = CpuBackend.demosaic(&ARI2, &input).unwrap();
        let actual = gpu.demosaic(&ARI2, &input).unwrap();
        for (a, b) in actual
            .planes()
            .iter()
            .flat_map(|p| p.data())
            .zip(expected.planes().iter().flat_map(|p| p.data()))
        {
            assert!((a - b).abs() < 1e-4 * b.abs().max(1.));
        }
        let profile = gpu.last_benchmark_profile().unwrap();
        assert_eq!(profile.stages.len(), 642);
        assert_eq!(profile.processed_pixels, size.pixels());
        for phase in ["green/ri", "green/mlri", "diagonal/ri", "cardinal/mlri"] {
            assert!(profile.stages.iter().any(|s| s.name.starts_with(phase)));
        }
        if let Some(total) = profile.gpu_execution_ms {
            let sum: f64 = profile.stages.iter().map(|s| s.gpu_ms.unwrap()).sum();
            assert!(sum >= 0. && sum <= total * 1.01);
        }
    }
    #[test]
    fn missing_shader_f64_runs_fp32_and_falls_back_when_double_is_requested() {
        let mut gpu = match pollster::block_on(VulkanBackend::initialize(None, false)) {
            Ok(g) => g,
            Err(e) => {
                assert!(
                    std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                    "{e:#}"
                );
                return;
            }
        };
        let size = Size::new(5, 5).unwrap();
        let input = BayerImage::new(
            Plane::from_fn(size, |x, y| (x + y) as f32 / 13.),
            BayerPattern::Rggb,
        )
        .unwrap();
        for algorithm in [&MHC as &dyn DemosaicAlgorithm, &RI, &ARI, &ARI2] {
            assert!(gpu.supports(algorithm));
            gpu.demosaic(algorithm, &input).unwrap();
        }
        gpu.demosaic(&MHC, &input).unwrap();
        // Test the read-only admission query with an existing incompatible cache.
        // The public setter itself releases the cache before changing mode.
        gpu.precision = GpuPrecision::Float64;
        assert!(!gpu.supports(&MHC));
        assert!(!gpu.supports(&ARI));
        let auto = AutoBackend {
            requested_precision: GpuPrecision::Float32,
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
                .is_some()
        );
        let expected = CpuBackend.demosaic(&ARI, &input).unwrap();
        let actual = auto.demosaic(&ARI, &input).unwrap();
        assert_eq!(auto.name(), "cpu");
        assert!(
            auto.gpu
                .as_ref()
                .unwrap()
                .mhc_workspace
                .lock()
                .unwrap()
                .is_none()
        );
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
                requested_precision: GpuPrecision::Float32,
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

#[cfg(test)]
mod paired_tests;
