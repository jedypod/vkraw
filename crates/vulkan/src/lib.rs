//! Vulkan DMOD, DMOD-X, MHC, DWI/GDWI, RI, MLRI and ARI, and the post-filter. Transfer definitions live in core; Vulkan executes them in-place.
mod ari;
mod ari_green;
mod dmodx;
mod laplacian;
mod memory;
mod mhc;
mod mlri;
mod output;
mod postfilter;
mod profile;
mod readback;
mod residual;
mod shader;
mod transfer;
mod workspace;
use anyhow::{Context, Result, ensure};
pub use output::SampleRangeError;
pub use profile::{BenchmarkProfile, StageTiming};
use rayon::prelude::*;
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use vkraw_core::{
    backend::{ComputeBackend, CpuBackend, DemosaicAlgorithm, Developed, DeviceKernel},
    color::processing::PixelColor,
    encoding::ExrSampleType,
    image::{CfaImage, HalfRgbImage, Interpolation, Linear, Plane, RgbImage, Size},
    tiling::{FRAME_BUFFER_BYTES_PER_PIXEL, MemoryLimitedBackend, Plan, TileCost},
};

/// What follows demosaicing on the device: the optional inverse transfer and
/// the colour epilogue, which for half-float output also packs binary16.
#[derive(Clone, Copy, Default)]
pub(crate) struct Tail<'a> {
    pub transfer: Option<&'a transfer::Frame>,
    /// The lowpass/sharpen post-filter, before the inverse transfer.
    pub post: Option<vkraw_core::postfilter::PostFilter>,
    pub color: Option<&'a PixelColor>,
    pub half: bool,
}
pub(crate) enum Readback {
    Rgb(RgbImage<Interpolation>),
    Half(HalfRgbImage),
}
impl Readback {
    fn rgb(self) -> RgbImage<Interpolation> {
        match self {
            Self::Rgb(rgb) => rgb,
            Self::Half(_) => unreachable!("f32 readback requested"),
        }
    }
}

/// Device storage retained between executions, behind [`VulkanBackend`]'s
/// single lock.
#[derive(Default)]
pub(crate) struct DeviceState {
    pub workspace: workspace::Workspace,
    /// Pooled Laplacian solve buffers, counted as retained device storage.
    pub laplacian: Option<laplacian::Pool>,
    /// The retained MHC frame.
    pub mhc: Option<mhc::Frame>,
}
/// The device state as seen by the holder of the device lock: kernels share
/// it through closures and each helper borrows it only for its own call.
pub(crate) type State = std::cell::RefCell<DeviceState>;
impl DeviceState {
    fn retained(&self) -> usize {
        Retained::ORDER.iter().map(|&entry| self.bytes(entry)).sum()
    }
    fn bytes(&self, entry: Retained) -> usize {
        match entry {
            Retained::Workspace => self.workspace.reserved,
            Retained::Laplacian => self.laplacian.as_ref().map_or(0, laplacian::Pool::bytes),
        }
    }
    fn evict(&mut self, entry: Retained) {
        match entry {
            // The MHC frame lives in the workspace's storage.
            Retained::Workspace => {
                self.workspace = workspace::Workspace::default();
                self.mhc = None;
            }
            Retained::Laplacian => self.laplacian = None,
        }
    }
}
/// Storage kept in [`DeviceState`] between executions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Retained {
    Workspace,
    Laplacian,
}
impl Retained {
    /// Eviction priority, first evicted first: an idle demosaic workspace is
    /// rebuilt cheaply by the next frame, while the solver pool is sized by
    /// the largest solve seen and only reused when it still fits.
    const ORDER: [Self; 2] = [Self::Workspace, Self::Laplacian];
    /// The entries to evict so that `keep` can hold `demand` bytes within
    /// `limit`: others in priority order until the rest fits, then `keep`
    /// itself only when its demand alone does not.
    fn evictions(
        held: impl Fn(Self) -> usize,
        keep: Self,
        demand: usize,
        limit: usize,
    ) -> Vec<Self> {
        let mut total = demand;
        let others = Self::ORDER.into_iter().filter(|&entry| entry != keep);
        total += others.clone().map(&held).sum::<usize>();
        let mut evicted = Vec::new();
        for entry in others.chain([keep]) {
            if total <= limit {
                break;
            }
            total -= if entry == keep { demand } else { held(entry) };
            evicted.push(entry);
        }
        evicted
    }
}

pub struct VulkanBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    basic: OnceLock<shader::BasicPipelines>,
    dmod: OnceLock<[wgpu::ComputePipeline; 3]>,
    dmodx: OnceLock<dmodx::Pipelines>,
    post: OnceLock<postfilter::Pipelines>,
    transfer: Mutex<HashMap<vkraw_core::transfer::BuiltinTransfer, Arc<transfer::Pipelines>>>,
    mlri: OnceLock<mlri::MlriPipelines>,
    residual: OnceLock<residual::ResidualPipelines>,
    output: OnceLock<output::Pipelines>,
    laplacian_pipelines: OnceLock<laplacian::Pipelines>,
    /// The one device lock: everything a device execution owns. Holding it
    /// serializes executions, so there is no lock order to get wrong.
    state: Mutex<State>,
    /// Retained device bytes, mirrored from `state` whenever they change, so
    /// cache accounting never waits for a running execution.
    retained: AtomicUsize,
    adapter_name: String,
    profiling: bool,
    memory_limit: Option<usize>,
    memory_policy: vkraw_core::memory::MemoryPolicy,
    memory: memory::DeviceMemory,
    profile_frame: Mutex<Option<profile::Frame>>,
    last_profile: Mutex<Option<BenchmarkProfile>>,
}
impl VulkanBackend {
    /// Cap device buffers/readback separately from full-frame host storage.
    /// The scheduler's common tiling layer adapts frames to this limit.
    pub fn with_memory_limit(mut self, bytes: usize) -> Result<Self> {
        ensure!(bytes > 0, "GPU memory limit must be positive");
        self.memory_limit = Some(bytes);
        self.memory_policy = vkraw_core::memory::MemoryPolicy::Fixed(bytes);
        Ok(self)
    }
    pub fn with_memory_policy(mut self, policy: vkraw_core::memory::MemoryPolicy) -> Result<Self> {
        if let vkraw_core::memory::MemoryPolicy::Fixed(bytes) = policy {
            return self.with_memory_limit(bytes);
        }
        self.memory_policy = policy;
        self.memory_limit = None;
        Ok(self)
    }

    pub fn new() -> Result<Self> {
        pollster::block_on(Self::initialize(None))
    }
    /// Request available timestamp features and collect per-frame benchmark
    /// intervals. Unsupported GPU measurements remain `None`.
    pub fn new_profiled() -> Result<Self> {
        pollster::block_on(Self::initialize_profiled(None, true))
    }
    async fn initialize(binding_limit: Option<u32>) -> Result<Self> {
        Self::initialize_profiled(binding_limit, false).await
    }
    async fn initialize_profiled(binding_limit: Option<u32>, profiling: bool) -> Result<Self> {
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
        let mut required_features = wgpu::Features::empty();
        if profiling {
            required_features |= adapter.features()
                & (wgpu::Features::TIMESTAMP_QUERY
                    | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vkraw"),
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
        let basic = OnceLock::new();
        let _ = basic.set(shader::BasicPipelines::new(&device, &layout));
        let mlri = OnceLock::new();
        let _ = mlri.set(mlri::MlriPipelines::new(&device));
        if let Some(e) = device.pop_error_scope().await {
            anyhow::bail!("Vulkan shader initialization failed: {e}");
        }
        Ok(Self {
            device,
            queue,
            layout,
            basic,
            dmod: OnceLock::new(),
            dmodx: OnceLock::new(),
            post: OnceLock::new(),
            transfer: Mutex::new(HashMap::new()),
            mlri,
            residual: OnceLock::new(),
            output: OnceLock::new(),
            laplacian_pipelines: OnceLock::new(),
            state: Mutex::new(State::default()),
            retained: AtomicUsize::new(0),
            memory: memory::DeviceMemory::new(&info),
            memory_policy: Default::default(),
            adapter_name: info.name,
            profiling,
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
    fn workspace_buffer(
        &self,
        state: &State,
        label: &str,
        bytes: u64,
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        state
            .borrow_mut()
            .workspace
            .buffer(&self.device, label, bytes, usage)
    }
    fn workspace_upload(
        &self,
        state: &State,
        label: &str,
        data: &[u8],
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let buffer = self.workspace_buffer(
            state,
            label,
            data.len() as u64,
            usage | wgpu::BufferUsages::COPY_DST,
        );
        self.queue.write_buffer(&buffer, 0, data);
        buffer
    }
    fn workspace_group(
        &self,
        state: &State,
        descriptor: &wgpu::BindGroupDescriptor<'_>,
    ) -> wgpu::BindGroup {
        state.borrow_mut().workspace.group(&self.device, descriptor)
    }
    /// The device lock, recovering from a panicked holder: a discarded or
    /// partly built workspace is safe to reuse or rebuild.
    fn lock_state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    /// Mirror the retained bytes for lock-free cache accounting.
    fn publish(&self, state: &State) {
        self.retained
            .store(state.borrow().retained(), Ordering::Relaxed);
    }
    /// Evict retained storage, lowest priority first, until `keep` can hold
    /// `demand` bytes within `limit`.
    fn make_room(&self, state: &State, keep: Retained, demand: usize, limit: usize) {
        let evicted = {
            let held = state.borrow();
            Retained::evictions(|entry| held.bytes(entry), keep, demand, limit)
        };
        if evicted.is_empty() {
            return;
        }
        for entry in evicted {
            state.borrow_mut().evict(entry);
        }
        self.publish(state);
        // Completed submissions can leave resource destruction deferred.
        let _ = self.device.poll(wgpu::PollType::Poll);
    }
    fn discard_workspace(&self, state: &State) {
        state.replace(DeviceState::default());
        self.publish(state);
        // Completed submissions can leave resource destruction deferred.
        let _ = self.device.poll(wgpu::PollType::Poll);
    }
    /// Take a fresh device memory sample, so the next plan sees the free
    /// memory measured now rather than a cached reading.
    fn refresh_memory(&self) {
        if self.memory_limit.is_none() {
            let _ = self
                .memory
                .limit(self.memory_policy, self.retained_bytes(), true);
        }
    }
    fn retained_bytes(&self) -> usize {
        self.retained.load(Ordering::Relaxed)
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
        if kernel(algorithm) == Some(DeviceKernel::Dmodx) {
            let limits = self.device.limits();
            let plane = dmodx::Pipelines::plane_bytes(size).context("GPU buffer size overflow")?;
            ensure!(
                plane <= u64::from(limits.max_storage_buffer_binding_size)
                    && plane <= limits.max_buffer_size,
                "DMOD-X padded planes exceed Vulkan storage limit"
            );
            let border = 2 * vkraw_core::algorithms::DeviceTables::PAD;
            ensure!(
                (size.width + border).div_ceil(16)
                    <= limits.max_compute_workgroups_per_dimension as usize
                    && size.height + border <= limits.max_compute_workgroups_per_dimension as usize,
                "frame exceeds Vulkan dispatch limits"
            );
        }
        if matches!(
            kernel(algorithm),
            Some(DeviceKernel::Mlri | DeviceKernel::Ri | DeviceKernel::Ari)
        ) {
            mlri::MlriPipelines::validate_size(&self.device, bytes)?;
            if kernel(algorithm) == Some(DeviceKernel::Ari) {
                let padded = (size.width as u64 + 6) * (size.height as u64 + 6) * 16;
                ensure!(
                    padded <= u64::from(self.device.limits().max_storage_buffer_binding_size)
                        && padded <= self.device.limits().max_buffer_size,
                    "ARI extended rows exceed Vulkan storage limit"
                );
            }
            if matches!(
                kernel(algorithm),
                Some(DeviceKernel::Ri | DeviceKernel::Ari)
            ) {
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
        input: &CfaImage<D>,
        curve: Option<vkraw_core::transfer::BuiltinTransfer>,
        color: Option<&PixelColor>,
        half: bool,
    ) -> Result<Readback> {
        let guard = self.lock_state();
        let state: &State = &guard;
        ensure!(
            self.supports(algorithm),
            "GPU algorithm is unavailable: {}",
            algorithm.name()
        );
        let size = input.size();
        if kernel(algorithm) != Some(DeviceKernel::Mhc) {
            state.borrow_mut().mhc = None;
        }
        let bytes = self.validate_algorithm_size(size, algorithm)?;
        let retained = state.borrow().retained();
        let required = device_working_bytes(size, algorithm, self.profiling)?;
        let limit = self
            .memory_limit
            .unwrap_or_else(|| self.memory.limit(self.memory_policy, retained, true));
        if required > limit {
            return Err(memory::AdmissionError(required, limit).into());
        }
        // The workspace is about to hold `required`, or keeps a larger reuse.
        let demand = required.max(state.borrow().workspace.reserved);
        self.make_room(state, Retained::Workspace, demand, limit);
        // Workspace slots are positional: the colour epilogue adds slots and
        // half output allocates different readback slots, so keep each apart.
        let post = algorithm.post_filter();
        let variant = match kernel(algorithm) {
            Some(DeviceKernel::Dmodx) => dmodx::workspace_key(input.pattern, dmodx_hq(algorithm)),
            _ => String::new(),
        };
        let key = format!(
            "{}:{curve:?}:{}:{half}:{}:{variant}",
            algorithm.name(),
            color.is_some(),
            post.is_some()
        );
        let extended_pixels = match algorithm.descriptor().device.and_then(|d| d.padding) {
            Some(padding) => (size.width + 2 * padding.border) * (size.height + 2 * padding.border),
            None => 0,
        };
        let reused =
            state
                .borrow_mut()
                .workspace
                .begin(&key, size.pixels(), extended_pixels, required);
        if !reused && kernel(algorithm) == Some(DeviceKernel::Mhc) {
            state.borrow_mut().mhc = None;
        }
        self.publish(state);
        if self.profiling {
            *self.last_profile.lock().expect("profile lock") = None;
            let mut frame = profile::Frame::new(&self.device);
            frame.profile.processed_pixels = size.pixels();
            frame.profile.workspace_reused = reused;
            *self.profile_frame.lock().expect("profile lock") = Some(frame);
        }
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let operation = (|| -> Result<Readback> {
            let transfer = curve.map(|curve| transfer::Frame {
                curve,
                parameters: self.workspace_upload(
                    state,
                    "demosaic transfer dimensions",
                    bytemuck::cast_slice(&[size.width as u32, size.height as u32, 0u32, 0u32]),
                    wgpu::BufferUsages::UNIFORM,
                ),
            });
            let tail = Tail {
                transfer: transfer.as_ref(),
                post,
                color,
                half,
            };
            if kernel(algorithm) == Some(DeviceKernel::Mhc) {
                return self.execute_mhc(state, input, bytes, tail);
            }
            if kernel(algorithm) == Some(DeviceKernel::Dmodx) {
                return self
                    .dmodx
                    .get_or_init(|| dmodx::Pipelines::new(&self.device))
                    .execute(state, self, input, bytes, dmodx_hq(algorithm), tail);
            }
            if kernel(algorithm) == Some(DeviceKernel::Mlri) {
                return self
                    .mlri
                    .get_or_init(|| mlri::MlriPipelines::new(&self.device))
                    .execute(state, self, input, bytes, tail);
            }
            if matches!(
                kernel(algorithm),
                Some(DeviceKernel::Ri | DeviceKernel::Ari)
            ) {
                // Keep fast methods free of ARI shader compilation at startup.
                let pipelines = self
                    .residual
                    .get_or_init(|| residual::ResidualPipelines::new(&self.device));
                let ari = kernel(algorithm) == Some(DeviceKernel::Ari);
                return pipelines.execute(state, self, input, bytes, ari, tail);
            }
            let input_buffer = self.workspace_upload(
                state,
                "Bayer",
                bytemuck::cast_slice(input.samples()),
                wgpu::BufferUsages::STORAGE,
            );
            let planes: [wgpu::Buffer; 5] = std::array::from_fn(|_| {
                self.workspace_buffer(
                    state,
                    "demosaic plane",
                    bytes,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                )
            });
            let red_origin = (0..2)
                .flat_map(|y| (0..2).map(move |x| (x, y)))
                .find(|&(x, y)| input.pattern.channel(x, y) == 0)
                .unwrap();
            let mut parameters = vec![
                size.width as u32,
                size.height as u32,
                red_origin.0 as u32,
                red_origin.1 as u32,
            ];
            if kernel(algorithm) == Some(DeviceKernel::Dmod) {
                // The diagonal candidates are the one setting; the shader
                // reads it from the parameter block.
                let diag = algorithm.setting_values().first().is_some_and(|v| *v != 0.);
                parameters.extend([u32::from(diag), 0, 0, 0]);
            }
            let uniform = self.workspace_upload(
                state,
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
            let bindings = self.workspace_group(
                state,
                &wgpu::BindGroupDescriptor {
                    label: Some("demosaic frame"),
                    layout: &self.layout,
                    entries: &entries,
                },
            );
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("demosaic stages"),
                });
            self.begin_profiled_encoder(&mut encoder);
            self.forward_transfer(state, &mut encoder, &input_buffer, size, tail.transfer);
            let pipelines: &[wgpu::ComputePipeline] =
                if kernel(algorithm) == Some(DeviceKernel::Dmod) {
                    self.dmod.get_or_init(|| {
                        mlri::pipelines(
                            &self.device,
                            &self.layout,
                            include_str!("dmod.wgsl"),
                            ["texture_pass", "green_pass", "chroma_pass"],
                        )
                    })
                } else {
                    let basic = self
                        .basic
                        .get_or_init(|| shader::BasicPipelines::new(&self.device, &self.layout));
                    if kernel(algorithm) == Some(DeviceKernel::Dwi) {
                        &basic.dwi
                    } else {
                        &basic.gdwi
                    }
                };
            for pipeline in pipelines {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("demosaic"),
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
                state,
                encoder,
                [&planes[3], &planes[0], &planes[4]],
                size,
                bytes,
                tail,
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
            let state = state.borrow();
            let workspace = &state.workspace;
            frame.profile.allocations = workspace.allocations;
            frame.profile.reuses = workspace.reuses;
            frame.profile.cached_bytes = workspace.reserved;
            *self.last_profile.lock().expect("profile lock") = Some(frame.profile);
        }
        // Failed allocations can also invalidate downstream bindings. Keep
        // the typed memory error so tiling can reduce the failed workspace.
        if let Some(e) = memory.or(validation) {
            self.discard_workspace(state);
            return Err(anyhow::Error::new(e).context("Vulkan execution failed"));
        }
        if operation.is_err() {
            self.discard_workspace(state);
        }
        operation
    }
    fn read_rgb(
        &self,
        state: &crate::State,
        encoder: wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        bytes: u64,
        tail: Tail<'_>,
    ) -> Result<Readback> {
        self.read_rgb_buffer(state, encoder, planes, size, bytes, None, tail)
    }
    #[allow(clippy::too_many_arguments)]
    fn read_rgb_buffer(
        &self,
        state: &crate::State,
        mut encoder: wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        bytes: u64,
        cached: Option<&wgpu::Buffer>,
        tail: Tail<'_>,
    ) -> Result<Readback> {
        if let Some(filter) = tail.post {
            self.dispatch_post_filter(state, &mut encoder, planes, size, bytes, filter);
        }
        if let Some(parameters) = tail.transfer {
            for plane in planes {
                self.dispatch_transfer(state, &mut encoder, plane, parameters, size, true);
            }
        }
        let packed = match tail.color {
            Some(color) if tail.half => {
                Some(self.dispatch_half(state, &mut encoder, planes, size, color)?)
            }
            Some(color) => {
                self.dispatch_color(state, &mut encoder, planes, size, color)?;
                None
            }
            None => None,
        };
        // Half output downloads its packed planes instead of three f32 planes.
        let download = packed
            .as_ref()
            .map_or(bytes * 3, |_| output::packed_bytes(size));
        let allocation = Instant::now();
        let owned = cached.is_none().then(|| {
            self.workspace_buffer(
                state,
                "RGB readback",
                download,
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
        if let Some(packed) = &packed {
            encoder.copy_buffer_to_buffer(packed, 0, readback, 0, download);
        } else {
            for (i, p) in planes.into_iter().enumerate() {
                encoder.copy_buffer_to_buffer(p, 0, readback, bytes * i as u64, bytes);
            }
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
            .slice(..download)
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
        let mapped = readback.slice(..download).get_mapped_range();
        if packed.is_some() {
            let flags = u32::from_le_bytes(mapped[..4].try_into().unwrap());
            let words = (download as usize - 4) / 12;
            let half: [Vec<u16>; 3] = std::array::from_fn(|c| {
                let start = 4 + c * words * 4;
                readback::copy_half_plane(&mapped[start..start + size.pixels() * 2])
            });
            drop(mapped);
            readback.unmap();
            if self.profiling
                && let Some(frame) = self.profile_frame.lock().expect("profile lock").as_mut()
            {
                frame.profile.host_copy_ms = copying.elapsed().as_secs_f64() * 1000.;
            }
            ensure!(
                flags & output::NONFINITE == 0,
                "processing produced nonfinite RGB"
            );
            if flags & output::OUT_OF_RANGE != 0 {
                return Err(SampleRangeError.into());
            }
            return Ok(Readback::Half(HalfRgbImage::new(size, half)?));
        }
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
        Ok(Readback::Rgb(image))
    }
}
impl ComputeBackend for VulkanBackend {
    fn solve_laplacian(
        &self,
        system: &vkraw_core::laplacian::Hierarchy,
        budget: vkraw_core::laplacian::Budget,
    ) -> Result<Vec<f32>> {
        self.laplacian_solve(system, budget)
    }
    fn supports_transfer(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
    ) -> bool {
        self.supports(algorithm) && curve.builtin().is_some()
    }
    fn try_demosaic_with_transfer(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
    ) -> Result<Option<RgbImage<Linear>>> {
        if !self.supports_transfer(algorithm, curve)
            || input.pattern.kind() != algorithm.descriptor().cfa
        {
            return Ok(None);
        }
        self.validate_frame(input.size(), algorithm)?;
        let program = curve
            .builtin()
            .filter(|curve| *curve != vkraw_core::transfer::BuiltinTransfer::Linear);
        let output = self.execute(algorithm, input, program, None, false)?.rgb();
        Ok(Some(RgbImage::from_planes(output.into_planes())?))
    }
    fn try_develop(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
        color: &PixelColor,
        sample_type: ExrSampleType,
    ) -> Result<Option<Developed>> {
        if !self.supports_transfer(algorithm, curve)
            || input.pattern.kind() != algorithm.descriptor().cfa
        {
            return Ok(None);
        }
        self.validate_frame(input.size(), algorithm)?;
        let limits = self.device.limits();
        // Packed half planes are bound as one buffer; beyond the binding
        // limit, round on the host instead.
        let half = sample_type == ExrSampleType::Half
            && output::packed_bytes(input.size())
                <= u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let program = curve
            .builtin()
            .filter(|curve| *curve != vkraw_core::transfer::BuiltinTransfer::Linear);
        Ok(Some(
            match self.execute(algorithm, input, program, Some(color), half)? {
                Readback::Half(half) => Developed::Half(half),
                Readback::Rgb(rgb) => Developed::Rgb(RgbImage::from_planes(rgb.into_planes())?),
            },
        ))
    }
    fn name(&self) -> &'static str {
        "gpu"
    }
    /// The algorithms with a device kernel, each for its own CFA kind.
    fn supports(&self, algorithm: &dyn DemosaicAlgorithm) -> bool {
        kernel(algorithm).is_some()
    }
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
        frame_working_bytes(size, algorithm, self.profiling)
    }

    fn resources(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
    ) -> Result<vkraw_core::backend::ResourceEstimate> {
        let device_bytes = device_working_bytes(size, algorithm, self.profiling)?;
        let total = self.working_bytes(size, algorithm)?;
        Ok(vkraw_core::backend::ResourceEstimate {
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
        if self.retained_bytes()
            > limit.saturating_sub(size.pixels() * FRAME_BUFFER_BYTES_PER_PIXEL)
        {
            self.release_workspace();
        }
    }
    fn release_workspace(&self) {
        self.discard_workspace(&self.lock_state());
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
    fn tile_cost(&self) -> TileCost {
        TileCost::GPU
    }

    fn demosaic(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Interpolation>,
    ) -> Result<RgbImage<Interpolation>> {
        ensure!(
            self.supports(algorithm),
            "Vulkan does not support {}",
            algorithm.name()
        );
        ensure!(
            input.pattern.kind() == algorithm.descriptor().cfa,
            "{} does not support a {:?} CFA",
            algorithm.name(),
            input.pattern.kind()
        );
        self.validate_frame(input.size(), algorithm)?;
        Ok(self.execute(algorithm, input, None, None, false)?.rgb())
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
        .checked_mul(FRAME_BUFFER_BYTES_PER_PIXEL)
        .context("GPU host estimate overflow")?;
    gpu.checked_add(host).context("GPU workspace overflow")
}

fn device_working_bytes(
    size: Size,
    algorithm: &dyn DemosaicAlgorithm,
    profiling: bool,
) -> Result<usize> {
    let layout = algorithm
        .descriptor()
        .device
        .with_context(|| format!("GPU algorithm is unavailable: {}", algorithm.name()))?;
    let profile_bytes = if profiling {
        profile::RESERVED_BYTES
    } else {
        0
    };
    layout
        .bytes(size)
        .and_then(|n| n.checked_add(16 + profile_bytes))
        .context("GPU workspace overflow")
}
/// DMOD-X's one setting: the FDC-X candidate.
fn dmodx_hq(algorithm: &dyn DemosaicAlgorithm) -> bool {
    algorithm.setting_values().first().is_some_and(|v| *v != 0.)
}
/// The device shader set for `algorithm`, from its descriptor.
fn kernel(algorithm: &dyn DemosaicAlgorithm) -> Option<DeviceKernel> {
    algorithm.descriptor().device.map(|d| d.kernel)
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
        let (auto, reason) = Self::detect();
        if let Some(e) = reason {
            eprintln!("Vulkan unavailable ({e:#}); using CPU");
        }
        auto
    }
    /// [`Self::new`] without printing: also returns why Vulkan is unavailable.
    pub fn detect() -> (Self, Option<anyhow::Error>) {
        match VulkanBackend::new() {
            Ok(gpu) => (
                Self {
                    gpu: Some(gpu),
                    disabled: AtomicBool::new(false),
                },
                None,
            ),
            Err(e) => (
                Self {
                    gpu: None,
                    disabled: AtomicBool::new(true),
                },
                Some(e),
            ),
        }
    }
}
/// One device step of a frame's plan list; the host route always ends it.
#[derive(Debug)]
enum Step {
    /// The whole frame on the device.
    Device,
    /// The device in tiles, planned after the whole frame ran out of memory.
    DeviceTiles(Plan),
}
impl AutoBackend {
    /// The enabled device, if it implements `algorithm`.
    fn device_for(&self, algorithm: &dyn DemosaicAlgorithm) -> Option<&VulkanBackend> {
        self.gpu
            .as_ref()
            .filter(|gpu| !self.disabled.load(Ordering::Relaxed) && gpu.supports(algorithm))
    }
    /// Walk a frame's plans, cheapest first: the whole frame on the device,
    /// then device tiles, then the host. Out of memory replans tiles from a
    /// fresh memory sample and, failing that, leaves this frame to the host;
    /// any other device error disables the device for the rest of the run.
    /// A frame error (a sample beyond binary16) is the frame's on every route
    /// and is returned. `route` names the work in messages; `curve` selects
    /// the tiles' transfer route.
    fn run_plans<T>(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        size: Size,
        curve: Option<&dyn vkraw_core::transfer::DemosaicTransfer>,
        route: &str,
        mut attempt: impl FnMut(&VulkanBackend, Step) -> Result<Option<T>>,
        host: impl FnOnce() -> Result<Option<T>>,
    ) -> Result<Option<T>> {
        let Some(gpu) = self.device_for(algorithm) else {
            return host();
        };
        let mut steps = std::collections::VecDeque::from([Step::Device]);
        while let Some(step) = steps.pop_front() {
            let whole = matches!(step, Step::Device);
            let error = match attempt(gpu, step) {
                Ok(output) => return Ok(output),
                Err(error) if error.downcast_ref::<SampleRangeError>().is_some() => {
                    return Err(error);
                }
                Err(error) => error,
            };
            gpu.release_workspace();
            if !gpu.is_memory_error(&error) {
                self.disabled.store(true, Ordering::Relaxed);
                eprintln!("Vulkan {route} failed ({error:#}); using CPU");
                break;
            }
            if whole && algorithm.tiling_radius().is_some() {
                gpu.refresh_memory();
                let plan = gpu.working_bytes(size, algorithm).and_then(|limit| {
                    MemoryLimitedBackend::new(gpu, limit).retry_plan(size, algorithm, curve)
                });
                if let Ok(plan) = plan {
                    steps.push_back(Step::DeviceTiles(plan));
                    continue;
                }
            }
            eprintln!("Vulkan {route} out of memory ({error:#}); this frame uses CPU");
        }
        host()
    }
}
impl Default for AutoBackend {
    fn default() -> Self {
        Self::new()
    }
}
impl ComputeBackend for AutoBackend {
    fn solve_laplacian(
        &self,
        system: &vkraw_core::laplacian::Hierarchy,
        budget: vkraw_core::laplacian::Budget,
    ) -> Result<Vec<f32>> {
        if !self.disabled.load(Ordering::Relaxed)
            && let Some(gpu) = &self.gpu
        {
            match gpu.laplacian_solve(system, budget) {
                Ok(ratios) => return Ok(ratios),
                Err(error) => {
                    if !gpu.is_memory_error(&error) {
                        self.disabled.store(true, Ordering::Relaxed);
                    }
                    eprintln!("Vulkan highlight solve unavailable ({error:#}); using CPU solver");
                }
            }
        }
        system.solve_cpu(budget)
    }
    fn supports_transfer(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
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
        input: &CfaImage<Linear>,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
    ) -> Result<Option<RgbImage<Linear>>> {
        if !self.supports_transfer(algorithm, curve) {
            return Ok(None);
        }
        let size = input.size();
        self.run_plans(
            algorithm,
            size,
            Some(curve),
            "transfer",
            |gpu, step| match step {
                Step::Device => gpu.try_demosaic_with_transfer(algorithm, input, curve),
                Step::DeviceTiles(plan) => gpu
                    .working_bytes(size, algorithm)
                    .and_then(|limit| {
                        MemoryLimitedBackend::new(gpu, limit)
                            .transfer_with(plan, algorithm, input, curve)
                    })
                    .map(Some),
            },
            || Ok(None),
        )
    }
    fn try_develop(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
        color: &PixelColor,
        sample_type: ExrSampleType,
    ) -> Result<Option<Developed>> {
        if !self.supports_transfer(algorithm, curve) {
            return Ok(None);
        }
        let size = input.size();
        self.run_plans(
            algorithm,
            size,
            Some(curve),
            "develop",
            |gpu, step| match step {
                Step::Device => gpu.try_develop(algorithm, input, curve, color, sample_type),
                Step::DeviceTiles(plan) => gpu
                    .working_bytes(size, algorithm)
                    .and_then(|limit| {
                        MemoryLimitedBackend::new(gpu, limit)
                            .develop_with(plan, algorithm, input, curve, color)
                    })
                    .map(Some),
            },
            // The caller's host path reuses the untouched linear mosaic.
            || Ok(None),
        )
    }
    fn name(&self) -> &'static str {
        if self.gpu.is_some() && !self.disabled.load(Ordering::Relaxed) {
            "gpu"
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
    /// The device route alone: a transfer failure returns None, and the
    /// caller re-plans the host route rather than reusing this tile size.
    fn transfer_working_bytes(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
    ) -> Result<usize> {
        match &self.gpu {
            Some(gpu)
                if self.supports_transfer(algorithm, curve)
                    && gpu.validate_algorithm_size(size, algorithm).is_ok() =>
            {
                gpu.working_bytes(size, algorithm)
            }
            _ => self.working_bytes(size, algorithm),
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
    ) -> Result<vkraw_core::backend::ResourceEstimate> {
        let cpu = CpuBackend.resources(size, algorithm)?;
        if let Some(gpu) = &self.gpu
            && !self.disabled.load(Ordering::Relaxed)
            && gpu.supports(algorithm)
        {
            let g = gpu.resources(size, algorithm)?;
            Ok(vkraw_core::backend::ResourceEstimate {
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
    /// Tiles run on the device until the CPU takes over for the run.
    fn tile_cost(&self) -> TileCost {
        if self.gpu.is_some() && !self.disabled.load(Ordering::Relaxed) {
            TileCost::GPU
        } else {
            TileCost::CPU
        }
    }
    fn demosaic(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Interpolation>,
    ) -> Result<RgbImage<Interpolation>> {
        let size = input.size();
        let host = || CpuBackend.demosaic(algorithm, input).map(Some);
        self.run_plans(
            algorithm,
            size,
            None,
            "demosaic",
            |gpu, step| match step {
                Step::Device => gpu.demosaic(algorithm, input).map(Some),
                Step::DeviceTiles(plan) => gpu
                    .working_bytes(size, algorithm)
                    .and_then(|limit| {
                        MemoryLimitedBackend::new(gpu, limit).demosaic_with(plan, algorithm, input)
                    })
                    .map(Some),
            },
            // An algorithm or curve without a device route runs on the CPU
            // without disabling the GPU for later frames.
            host,
        )
        .map(|rgb| rgb.expect("the host route always demosaics"))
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
    use vkraw_core::{
        algorithms::{ARI, DWI, GDWI, MHC, MLRI, RI},
        develop::DevelopOptions,
        encoding::ExrSettings,
        image::{BayerPattern, CfaKind},
        scheduling,
        transfer::{self, DemosaicTransfer, LINEAR, LOG},
    };

    /// Every per-algorithm estimate, pinned before the descriptor refactor:
    /// halo, then (CPU working, GPU device, GPU frame) bytes for 1x1, 241x233
    /// and 6064x4042 frames.
    #[test]
    fn per_algorithm_estimates_are_pinned() {
        let sizes = [(1, 1), (241, 233), (6064, 4042)];
        type Bytes = [(usize, usize, usize); 3];
        #[rustfmt::skip]
        let expected: [(&str, usize, Bytes); 7] = [
            ("dmod", 9, [(24, 68, 84), (1347672, 2021540, 2919988), (588256512, 882384800, 1274555808)]),
            ("dwi", 6, [(24, 68, 84), (1347672, 2021540, 2919988), (588256512, 882384800, 1274555808)]),
            ("gdwi", 7, [(24, 68, 84), (1347672, 2021540, 2919988), (588256512, 882384800, 1274555808)]),
            ("mlri", 27, [(240, 2204, 2220), (13476720, 7863484, 8761932), (5882565120, 3431498384, 3823669392)]),
            ("mhc", 2, [(16, 74, 90), (898448, 1909242, 2807690), (392171008, 833363432, 1225534440)]),
            ("ri", 28, [(240, 8340, 8356), (13476720, 7420404, 8318852), (5882565120, 3235419024, 3627590032)]),
            ("ari", 320, [(400, 68860, 68876), (22461200, 13501980, 14400428), (9804275200, 5788470928, 6180641936)]),
        ];
        for (name, halo, bytes) in expected {
            let algorithm = vkraw_core::algorithms::lookup(name).unwrap();
            assert_eq!(algorithm.tiling_radius(), Some(halo), "{name}");
            for ((w, h), (cpu, device, frame)) in sizes.into_iter().zip(bytes) {
                let size = Size::new(w, h).unwrap();
                assert_eq!(
                    CpuBackend.working_bytes(size, algorithm).unwrap(),
                    cpu,
                    "{name}"
                );
                assert_eq!(
                    device_working_bytes(size, algorithm, false).unwrap(),
                    device,
                    "{name}"
                );
                assert_eq!(
                    frame_working_bytes(size, algorithm, false).unwrap(),
                    frame,
                    "{name}"
                );
            }
        }
    }
    /// The device allocates what each algorithm's descriptor declares, and
    /// supports exactly the algorithms that declare a device layout.
    #[test]
    fn device_allocations_match_algorithm_descriptors() {
        let Some(gpu) = test_gpu() else { return };
        let color = PixelColor::new([2., 1., 1.5], vkraw_core::color::matrix::IDENTITY);
        let fast = vkraw_core::algorithms::Dmodx { hq: false };
        let algorithms = vkraw_core::algorithms::REGISTRY.iter().copied();
        for algorithm in algorithms.chain([&fast as &dyn DemosaicAlgorithm]) {
            assert_eq!(
                gpu.supports(algorithm),
                algorithm.descriptor().device.is_some(),
                "{}",
                algorithm.name()
            );
            if !gpu.supports(algorithm) {
                continue;
            }
            let size = Size::new(241, 233).unwrap();
            let plane = Plane::from_fn(size, |x, y| ((x * 17 + y * 29) % 41) as f32 / 23.);
            let input = match algorithm.descriptor().cfa {
                CfaKind::Bayer => CfaImage::<Linear>::new(plane, BayerPattern::Rggb),
                CfaKind::XTrans => CfaImage::<Linear>::new(
                    plane,
                    vkraw_core::image::XTransPattern::from_name(
                        "GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG",
                    )
                    .unwrap(),
                ),
            }
            .unwrap();
            let estimate = device_working_bytes(size, algorithm, false).unwrap();
            for sample_type in [ExrSampleType::Float, ExrSampleType::Half] {
                gpu.release_workspace();
                gpu.try_develop(algorithm, &input, &LOG, &color, sample_type)
                    .unwrap()
                    .unwrap();
                let held = gpu.lock_state();
                let held = held.borrow();
                let workspace: u64 = held.workspace.buffers.iter().map(wgpu::Buffer::size).sum();
                let mhc = held.mhc.as_ref().map_or(0, mhc::Frame::bytes);
                let allocated = (workspace + mhc) as usize;
                // Parameter uniforms may exceed the fixed allowance by a few
                // bytes; MHC reserves 6 B/px for half output that the
                // smaller half readback offsets.
                assert!(
                    allocated <= estimate + 128 && allocated * 5 >= estimate * 4,
                    "{} {sample_type:?}: allocated {allocated}, descriptor {estimate}",
                    algorithm.name()
                );
            }
        }
    }
    /// An algorithm without a device route runs on the CPU and leaves the
    /// GPU enabled for later frames.
    #[test]
    fn cpu_only_algorithms_do_not_disable_the_gpu() {
        let Some(gpu) = test_gpu() else { return };
        let auto = AutoBackend {
            gpu: Some(gpu),
            disabled: AtomicBool::new(false),
        };
        let input = CfaImage::<Interpolation>::new(
            Plane::from_fn(Size::new(9, 7).unwrap(), |x, y| (x + y) as f32 / 16.),
            BayerPattern::Rggb,
        )
        .unwrap();
        let half = &vkraw_core::algorithms::HALF;
        assert!(!auto.supports_transfer(half, &LOG));
        let rgb = auto.demosaic(half, &input).unwrap();
        assert_eq!(rgb.size(), Size::new(5, 4).unwrap());
        assert_eq!(auto.name(), "gpu");
    }
    fn plan_input() -> CfaImage<Linear> {
        CfaImage::new(
            Plane::from_fn(Size::new(241, 233).unwrap(), |x, y| {
                ((x * 17 + y * 29) % 41) as f32 / 23. - 0.05
            }),
            BayerPattern::Grbg,
        )
        .unwrap()
    }
    fn auto(gpu: VulkanBackend) -> AutoBackend {
        AutoBackend {
            gpu: Some(gpu),
            disabled: AtomicBool::new(false),
        }
    }
    fn rgb(developed: Developed) -> RgbImage<Linear> {
        match developed {
            Developed::Rgb(rgb) => rgb,
            Developed::Half(_) => panic!("float output"),
        }
    }
    /// A whole frame that runs out of device memory is replanned as device
    /// tiles from a fresh memory sample; the GPU stays enabled.
    #[test]
    fn out_of_memory_replans_device_tiles_and_stays_on_the_gpu() {
        let Some(roomy) = test_gpu() else { return };
        let input = plan_input();
        let color = PixelColor::new([2., 1., 1.5], vkraw_core::color::matrix::IDENTITY);
        let expected = rgb(roomy
            .try_develop(&DWI, &input, &LOG, &color, ExrSampleType::Float)
            .unwrap()
            .unwrap());
        let whole = device_working_bytes(input.size(), &DWI, false).unwrap();
        let tight = auto(
            VulkanBackend::new()
                .unwrap()
                .with_memory_limit(whole / 3)
                .unwrap(),
        );
        let actual = rgb(tight
            .try_develop(&DWI, &input, &LOG, &color, ExrSampleType::Float)
            .unwrap()
            .expect("device tiles"));
        assert_eq!(tight.name(), "gpu");
        for (a, b) in actual.planes().iter().zip(expected.planes()) {
            for (a, b) in a.data().iter().zip(b.data()) {
                assert!((a - b).abs() <= 1e-5 * b.abs().max(1.), "{a} {b}");
            }
        }
        let transfer = tight
            .try_demosaic_with_transfer(&DWI, &input, &LOG)
            .unwrap()
            .expect("device tiles");
        assert_eq!(transfer.size(), input.size());
        assert_eq!(tight.name(), "gpu");
    }
    /// When even tiles do not fit, only this frame goes to the host, which
    /// matches a CPU-only run exactly; the GPU stays enabled for later frames.
    #[test]
    fn repeated_out_of_memory_leaves_one_frame_to_the_host() {
        if test_gpu().is_none() {
            return;
        }
        let input = plan_input();
        let color = PixelColor::new([2., 1., 1.5], vkraw_core::color::matrix::IDENTITY);
        let starved = auto(VulkanBackend::new().unwrap().with_memory_limit(1).unwrap());
        assert!(
            starved
                .try_develop(&DWI, &input, &LOG, &color, ExrSampleType::Float)
                .unwrap()
                .is_none()
        );
        assert!(
            starved
                .try_demosaic_with_transfer(&DWI, &input, &LOG)
                .unwrap()
                .is_none()
        );
        let encoded = transfer::encode_bayer(
            CfaImage::new(
                Plane::new(input.size(), input.samples().to_vec()).unwrap(),
                input.pattern,
            )
            .unwrap(),
            &LOG,
        );
        let actual = starved.demosaic(&DWI, &encoded).unwrap();
        let expected = CpuBackend.demosaic(&DWI, &encoded).unwrap();
        for (a, b) in actual.planes().iter().zip(expected.planes()) {
            assert_eq!(a.data(), b.data());
        }
        assert_eq!(starved.name(), "gpu");
    }
    /// A device error other than memory disables the GPU for the run, on
    /// every route.
    #[test]
    fn device_errors_disable_the_gpu_for_the_run() {
        let gpu = match pollster::block_on(VulkanBackend::initialize(Some(64))) {
            Ok(g) => g,
            Err(e) => {
                assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
                return;
            }
        };
        let broken = auto(gpu);
        let input = plan_input();
        let color = PixelColor::new([2., 1., 1.5], vkraw_core::color::matrix::IDENTITY);
        assert_eq!(broken.name(), "gpu");
        assert!(
            broken
                .try_develop(&GDWI, &input, &LOG, &color, ExrSampleType::Half)
                .unwrap()
                .is_none()
        );
        assert_eq!(broken.name(), "cpu");
        assert!(!broken.supports_transfer(&GDWI, &LOG));
    }
    /// CPU fallback develops the retained linear mosaic exactly as a CPU-only
    /// run does, through the whole develop pipeline.
    #[test]
    fn cpu_fallback_reuses_the_linear_mosaic_and_matches_a_cpu_run() {
        if test_gpu().is_none() {
            return;
        }
        let frame = || vkraw_core::raw::RawFrame {
            mosaic: plan_input(),
            crop: vkraw_core::image::Rect::full(Size::new(241, 233).unwrap()),
            active_area: vkraw_core::image::Rect::full(Size::new(241, 233).unwrap()),
            source_orientation: vkraw_core::image::Orientation(1),
            applied_orientation: vkraw_core::image::Orientation(1),
            clipping: [1.; 3],
            white_level: 1.,
            metadata: Default::default(),
        };
        let options = DevelopOptions {
            white_balance: vkraw_core::color::camera::WhiteBalance::None,
            highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
            ..Default::default()
        };
        let starved = auto(VulkanBackend::new().unwrap().with_memory_limit(1).unwrap());
        for sample_type in [ExrSampleType::Float, ExrSampleType::Half] {
            let actual =
                vkraw_core::develop::develop_for_output(frame(), &options, &starved, sample_type)
                    .unwrap();
            let expected = vkraw_core::develop::develop_for_output(
                frame(),
                &options,
                &CpuBackend,
                sample_type,
            )
            .unwrap();
            let (
                vkraw_core::develop::DevelopedPixels::Rgb(a),
                vkraw_core::develop::DevelopedPixels::Rgb(b),
            ) = (&actual.pixels, &expected.pixels)
            else {
                panic!("host RGB")
            };
            for (a, b) in a.planes().iter().zip(b.planes()) {
                assert_eq!(a.data(), b.data());
            }
        }
        assert_eq!(starved.name(), "gpu");
    }
    #[test]
    fn transfer_admission_failure_keeps_original_input() {
        let gpu = match VulkanBackend::new() {
            Ok(g) => g.with_memory_limit(1).unwrap(),
            Err(e) => {
                assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
                return;
            }
        };
        let auto = AutoBackend {
            gpu: Some(gpu),
            disabled: AtomicBool::new(false),
        };
        let size = Size::new(35, 31).unwrap();
        let input = CfaImage::new(
            Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 10. - 0.2),
            BayerPattern::Bggr,
        )
        .unwrap();
        let original: Vec<_> = input.samples().iter().map(|v| v.to_bits()).collect();
        assert!(
            auto.try_demosaic_with_transfer(&MHC, &input, &LOG)
                .unwrap()
                .is_none()
        );
        // Out of memory costs only this frame the GPU.
        assert_eq!(auto.name(), "gpu");
        assert_eq!(
            input
                .samples()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            original
        );
        let encoded = transfer::encode_bayer(input, &LOG);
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
        let limit = vkraw_core::memory::FALLBACK_BYTES;
        for algorithm in [
            &MHC as &dyn DemosaicAlgorithm,
            &DWI,
            &GDWI,
            &MLRI,
            &RI,
            &ARI,
        ] {
            for fallback in [false, true] {
                let backend = ResidualAdmission { fallback };
                // Demosaic/tiling admission only: RHI's size-only graph
                // allowance is not tileable, so disable highlight reconstruction.
                let options = DevelopOptions {
                    algorithm: crate_algorithm(algorithm),
                    highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
                    ..Default::default()
                };
                let full =
                    scheduling::estimate(size, 59_213_910, &options, &settings, &backend).unwrap();
                let overhead = full - backend.working_bytes(size, algorithm).unwrap();
                let tiled = MemoryLimitedBackend::new(&backend, limit - overhead);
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
    fn crate_algorithm(algorithm: &dyn DemosaicAlgorithm) -> vkraw_core::backend::Algorithm {
        vkraw_core::algorithms::configure(
            vkraw_core::algorithms::lookup(algorithm.name()).unwrap(),
            &[],
        )
        .unwrap()
    }
    #[test]
    fn vulkan_tiling_matches_full_frames_and_keeps_auto_on_gpu() {
        let gpu = match VulkanBackend::new() {
            Ok(gpu) => gpu,
            Err(error) => {
                assert!(
                    std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
                    "{error:#}"
                );
                eprintln!("Vulkan tiling test skipped: {error:#}");
                return;
            }
        };
        let mut auto = AutoBackend {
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
        ] {
            if !auto.gpu.as_ref().unwrap().supports(algorithm) {
                assert!(
                    std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
                    "required GPU algorithm {} unavailable",
                    algorithm.name()
                );
                continue;
            }
            let adaptive = matches!(algorithm.name(), "ari");
            let size = if adaptive {
                Size::new(773, 11).unwrap()
            } else {
                Size::new(241, 233).unwrap()
            };
            // Each cap forces device tiles while leaving the wide-halo
            // algorithms tiles large enough to be efficient.
            let cap = match algorithm.name() {
                "ari" => 2_250_000,
                "mlri" | "ri" => 4 * 1024 * 1024,
                _ => 1024 * 1024,
            };
            for pattern in BayerPattern::ALL {
                for curve in [&LINEAR as &dyn DemosaicTransfer, &LOG] {
                    let input = transfer::encode_bayer(
                        CfaImage::new(
                            Plane::from_fn(size, |x, y| {
                                if curve.name() == "log" {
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
                    let tiled = MemoryLimitedBackend::new(&auto, 16 * 1024 * 1024);
                    let actual = tiled.demosaic(algorithm, &input).unwrap();
                    assert_eq!(auto.name(), "gpu");
                    let (actual, expected) = (
                        transfer::decode_rgb(actual, curve),
                        transfer::decode_rgb(expected, curve),
                    );
                    let tolerance = if matches!(algorithm.name(), "mlri" | "ari") {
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
        let input = CfaImage::new(Plane::from_fn(size, |_, _| 0.5), BayerPattern::Rggb).unwrap();
        let limited = MemoryLimitedBackend::new(&auto, 1024 * 1024);
        let actual = limited.demosaic(&RI, &input).unwrap();
        // Out of memory costs only this frame the GPU.
        assert_eq!(auto.name(), "gpu");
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
            _: &CfaImage<Interpolation>,
        ) -> Result<RgbImage<Interpolation>> {
            unreachable!("admission tests must not allocate full-size frames")
        }
    }
    #[test]
    fn ri_24mp_admission_fits_explicit_vulkan_but_preserves_auto_fallback_budget() {
        // The reported alley-east-van.dng failure, including its exact source
        // size and the minimum one-block encoder reservation.
        let size = Size::new(6064, 4042).unwrap();
        // Demosaic admission only: RHI's size-only estimate would add its
        // 192-byte-per-pixel graph allowance, so disable highlight reconstruction.
        let options = DevelopOptions {
            algorithm: vkraw_core::algorithms::configure(&RI, &[]).unwrap(),
            highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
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
        let limit = vkraw_core::memory::FALLBACK_BYTES;
        let explicit = estimate(size, 38_723_482, false);
        assert_eq!(explicit, 3_635_978_640);
        assert!(explicit <= limit);
        let auto = estimate(size, 38_723_482, true);
        assert_eq!(auto, 5_890_953_728);
        assert!(auto > limit);
        // Larger frames still require a larger budget, even without fallback.
        assert!(estimate(Size::new(7128, 4732).unwrap(), 37_874_522, false) > limit);
    }
    #[test]
    fn residual_admission_covers_fixed_buffers_and_each_sequential_fallback() {
        for algorithm in [&RI as &dyn DemosaicAlgorithm, &ARI] {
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
                assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
                return;
            }
        };
        let auto = AutoBackend {
            gpu: Some(gpu),
            disabled: AtomicBool::new(false),
        };
        let size = Size::new(6064, 4042).unwrap();
        for algorithm in [&RI as &dyn DemosaicAlgorithm, &ARI] {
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
                assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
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
            let input = CfaImage::new(
                Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 37. - 0.2),
                pattern,
            )
            .unwrap();
            let expected = CpuBackend.demosaic(&MHC, &input).unwrap();
            let actual = gpu.demosaic(&MHC, &input).unwrap();
            assert!(gpu.lock_state().borrow().mhc.is_some());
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
        assert!(gpu.lock_state().borrow().mhc.is_some());
        gpu.release_workspace();
        assert!(gpu.lock_state().borrow().mhc.is_none());
        let input = CfaImage::new(Plane::from_fn(size, |_, _| 0.4), BayerPattern::Rggb).unwrap();
        gpu.demosaic(&MHC, &input).unwrap();
        gpu.demosaic(&GDWI, &input).unwrap();
        assert!(gpu.lock_state().borrow().mhc.is_none());
    }
    /// Each device kernel takes its own CFA kind only: DMOD-X runs X-Trans
    /// mosaics on the device and declines Bayer ones, the Bayer kernels decline
    /// X-Trans, and an X-Trans algorithm without a kernel takes the host route
    /// through the automatic backend, which stays enabled.
    #[test]
    fn xtrans_mosaics_run_on_the_xtrans_kernel_or_the_host() {
        struct Mono;
        impl DemosaicAlgorithm for Mono {
            fn name(&self) -> &'static str {
                "xtrans-test"
            }
            fn descriptor(&self) -> vkraw_core::backend::Descriptor {
                vkraw_core::backend::Descriptor {
                    halo: None,
                    scratch_bytes_per_pixel: 0,
                    cfa: CfaKind::XTrans,
                    device: None,
                    downsample: 1,
                    linear: false,
                }
            }
            fn run_cpu(&self, input: &CfaImage<Interpolation>) -> Result<RgbImage<Interpolation>> {
                let plane = Plane::new(input.size(), input.samples().to_vec())?;
                RgbImage::from_planes([plane.clone(), plane.clone(), plane])
            }
        }
        let pattern =
            vkraw_core::image::XTransPattern::from_name("GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG")
                .unwrap();
        let size = Size::new(30, 24).unwrap();
        let mosaic = CfaImage::<Linear>::new(
            Plane::from_fn(size, |x, y| ((x * 7 + y * 3) % 11) as f32 / 11.),
            pattern,
        )
        .unwrap();
        let color = PixelColor::new([2., 1., 1.5], vkraw_core::color::matrix::IDENTITY);
        let auto = AutoBackend {
            gpu: test_gpu(),
            disabled: AtomicBool::new(false),
        };
        if let Some(gpu) = &auto.gpu {
            assert!(!gpu.supports(&Mono));
            let dwi = vkraw_core::algorithms::configure(&DWI, &[]).unwrap();
            assert!(
                gpu.try_develop(dwi.as_ref(), &mosaic, &LOG, &color, ExrSampleType::Half)
                    .unwrap()
                    .is_none()
            );
            let dmodx: &dyn DemosaicAlgorithm = &vkraw_core::algorithms::DMODX;
            assert!(gpu.supports(dmodx));
            assert!(
                gpu.try_develop(dmodx, &mosaic, &LOG, &color, ExrSampleType::Half)
                    .unwrap()
                    .is_some()
            );
            let bayer = CfaImage::<Linear>::new(
                Plane::from_fn(size, |x, y| ((x * 7 + y * 3) % 11) as f32 / 11.),
                BayerPattern::Rggb,
            )
            .unwrap();
            assert!(
                gpu.try_develop(dmodx, &bayer, &LOG, &color, ExrSampleType::Half)
                    .unwrap()
                    .is_none()
            );
            assert!(
                gpu.demosaic(dmodx, &transfer::encode_bayer(bayer, &LINEAR))
                    .is_err()
            );
        }
        assert!(auto.supports(&Mono));
        auto.validate_frame(size, &Mono).unwrap();
        assert_eq!(
            auto.working_bytes(size, &Mono).unwrap(),
            CpuBackend.working_bytes(size, &Mono).unwrap()
        );
        assert!(
            auto.try_develop(&Mono, &mosaic, &LOG, &color, ExrSampleType::Half)
                .unwrap()
                .is_none()
        );
        let encoded = transfer::encode_bayer(mosaic, &LINEAR);
        let rgb = auto.demosaic(&Mono, &encoded).unwrap();
        assert_eq!(rgb.planes()[1].data(), encoded.samples());
        assert_eq!(auto.name(), if auto.gpu.is_some() { "gpu" } else { "cpu" });
    }
    fn test_gpu() -> Option<VulkanBackend> {
        match VulkanBackend::new() {
            Ok(g) => Some(g.with_memory_limit(1 << 30).unwrap()),
            Err(e) => {
                assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
                None
            }
        }
    }
    /// Run only the fused output stage over `red`, with zero green and blue.
    fn pack_on_device(gpu: &VulkanBackend, red: &[f32], color: &PixelColor) -> (u32, Vec<u16>) {
        let size = Size::new(red.len(), 1).unwrap();
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let plane = |data: &[f32]| {
            let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (data.len() * 4) as u64,
                usage,
                mapped_at_creation: false,
            });
            gpu.queue
                .write_buffer(&buffer, 0, bytemuck::cast_slice(data));
            buffer
        };
        let zeros = vec![0f32; red.len()];
        let planes = [plane(red), plane(&zeros), plane(&zeros)];
        // Fresh slots per call: cached bind groups refer to these buffers.
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let call = CALLS.fetch_add(1, Ordering::Relaxed);
        let guard = gpu.lock_state();
        let state: &State = &guard;
        state
            .borrow_mut()
            .workspace
            .begin(&format!("output test {call}"), red.len(), 0, 0);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let packed = gpu
            .dispatch_half(
                state,
                &mut encoder,
                [&planes[0], &planes[1], &planes[2]],
                size,
                color,
            )
            .unwrap();
        let bytes = output::packed_bytes(size);
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&packed, 0, &readback, 0, bytes);
        let submission = gpu.queue.submit([encoder.finish()]);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        gpu.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .unwrap();
        let mapped = readback.slice(..).get_mapped_range();
        let flags = u32::from_le_bytes(mapped[..4].try_into().unwrap());
        let red = readback::copy_half_plane(&mapped[4..4 + red.len() * 2]);
        (flags, red)
    }
    const IDENTITY_COLOR: PixelColor = PixelColor {
        gains: [1.; 3],
        matrix: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
    };
    fn host_half(values: &[f32]) -> Vec<u16> {
        let size = Size::new(values.len(), 1).unwrap();
        let rgb = RgbImage::<Linear>::from_planes(std::array::from_fn(|_| {
            Plane::new(size, values.to_vec()).unwrap()
        }))
        .unwrap();
        HalfRgbImage::from_rgb(&rgb).planes()[0].clone()
    }
    #[test]
    fn device_binary16_rounding_matches_the_exr_writer_for_every_representable_input() {
        let Some(gpu) = test_gpu() else { return };
        // Every nonnegative finite f32 at or below binary16's 65504.
        let last = 65504f32.to_bits();
        let chunk = 1u32 << 24;
        let mut start = 0u32;
        while start <= last {
            let end = start.saturating_add(chunk - 1).min(last);
            let values: Vec<f32> = (start..=end).map(f32::from_bits).collect();
            let (flags, device) = pack_on_device(&gpu, &values, &IDENTITY_COLOR);
            assert_eq!(flags, 0, "chunk at {start:#x}");
            let host = host_half(&values);
            if let Some(i) = (0..values.len()).find(|&i| device[i] != host[i]) {
                panic!(
                    "{:e} ({:#x}): device {:#06x} != host {:#06x}",
                    values[i],
                    values[i].to_bits(),
                    device[i],
                    host[i]
                );
            }
            start = end + 1;
        }
        // Negative values differ only in the sign bit. (Zero's sign follows
        // the matrix sums, as on the host: 1 * -0 + 0 + 0 is +0.)
        let values = [-1e-30, -6e-8, -6.1e-5, -1., -1.0004883, -65504.];
        let (flags, device) = pack_on_device(&gpu, &values, &IDENTITY_COLOR);
        assert_eq!(flags, 0);
        assert_eq!(device, host_half(&values));
        // Range and finiteness are reported, never written.
        for (value, flag) in [
            (65504.5, output::OUT_OF_RANGE),
            (-1e6, output::OUT_OF_RANGE),
            (f32::INFINITY, output::NONFINITE),
            (f32::NAN, output::NONFINITE),
        ] {
            let (flags, _) = pack_on_device(&gpu, &[0.5, value, 0.25], &IDENTITY_COLOR);
            assert_eq!(flags, flag, "{value}");
        }
    }
    #[test]
    fn half_tiles_match_the_whole_frame_device_readback() {
        let Some(gpu) = test_gpu() else { return };
        let auto = AutoBackend {
            gpu: Some(gpu),
            disabled: AtomicBool::new(false),
        };
        let gpu = auto.gpu.as_ref().unwrap();
        let color = PixelColor::new(
            [2.1, 1., 1.6],
            [
                [1.62, -0.48, -0.14],
                [-0.21, 1.37, -0.16],
                [0.04, -0.33, 1.29],
            ],
        );
        let size = Size::new(301, 233).unwrap();
        let input = CfaImage::<Linear>::new(
            Plane::from_fn(size, |x, y| ((x * 17 + y * 29) % 41) as f32 / 23. - 0.05),
            BayerPattern::Grbg,
        )
        .unwrap();
        // ARI's 320-pixel halo exceeds this frame; it cannot tile here.
        for algorithm in [&DWI as &dyn DemosaicAlgorithm, &GDWI, &MHC, &MLRI, &RI] {
            let whole = gpu
                .try_develop(algorithm, &input, &LOG, &color, ExrSampleType::Half)
                .unwrap()
                .unwrap()
                .into_half();
            let tile = auto
                .working_bytes(Size::new(160, 120).unwrap(), algorithm)
                .unwrap();
            let limited = MemoryLimitedBackend {
                inner: &auto,
                workspace_limit: 0,
                half_tiles: Some(size.pixels() * 10 + tile),
                transfer: Some(&LOG),
            };
            assert!(limited.writes_half_tiles(size, algorithm).unwrap());
            let tiled = limited
                .try_develop(algorithm, &input, &LOG, &color, ExrSampleType::Half)
                .unwrap()
                .unwrap()
                .into_half();
            assert_eq!(auto.name(), "gpu");
            // Seams may move f32 samples within tile tolerance (3e-4 for MLRI,
            // below two binary16 steps), so compare in sign-aware steps.
            let ordered = |v: u16| {
                if v & 0x8000 != 0 {
                    -i32::from(v & 0x7fff)
                } else {
                    i32::from(v)
                }
            };
            let steps = if algorithm.name() == "mlri" { 2 } else { 1 };
            for (a, b) in tiled.planes().iter().zip(whole.planes()) {
                for (&a, &b) in a.iter().zip(b) {
                    assert!(
                        (ordered(a) - ordered(b)).abs() <= steps,
                        "{}: {a:#06x} vs {b:#06x}",
                        algorithm.name()
                    );
                }
            }
        }
    }
    #[test]
    fn float_output_matches_the_host_colour_path_for_every_algorithm() {
        let Some(gpu) = test_gpu() else { return };
        let color = PixelColor {
            gains: [2.1, 1., 1.6],
            matrix: [
                [1.62, -0.48, -0.14],
                [-0.21, 1.37, -0.16],
                [0.04, -0.33, 1.29],
            ],
        };
        for algorithm in [
            &DWI as &dyn DemosaicAlgorithm,
            &GDWI,
            &MHC,
            &MLRI,
            &RI,
            &ARI,
        ] {
            if !gpu.supports(algorithm) {
                continue;
            }
            for curve in [&LOG as &dyn DemosaicTransfer, &LINEAR] {
                let size = Size::new(67, 45).unwrap();
                let input = CfaImage::<Linear>::new(
                    Plane::from_fn(size, |x, y| ((x * 17 + y * 29) % 41) as f32 / 23. - 0.05),
                    BayerPattern::Grbg,
                )
                .unwrap();
                let Developed::Rgb(device) = gpu
                    .try_develop(algorithm, &input, curve, &color, ExrSampleType::Float)
                    .unwrap()
                    .unwrap()
                else {
                    panic!("float output is f32 RGB")
                };
                let mut host = gpu
                    .try_demosaic_with_transfer(algorithm, &input, curve)
                    .unwrap()
                    .unwrap();
                color.apply(&mut host).unwrap();
                // The same products and sums; only FMA contraction may move
                // a sample, by a few rounding steps of its largest term.
                for (a, b) in device.planes().iter().zip(host.planes()) {
                    for (&a, &b) in a.data().iter().zip(b.data()) {
                        assert!(
                            (a - b).abs() <= 1e-5 * b.abs().max(1.),
                            "{}: {a} {b}",
                            algorithm.name()
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn half_output_matches_the_host_colour_path_for_every_algorithm() {
        let Some(gpu) = test_gpu() else { return };
        let color = PixelColor {
            gains: [2.1, 1., 1.6],
            matrix: [
                [1.62, -0.48, -0.14],
                [-0.21, 1.37, -0.16],
                [0.04, -0.33, 1.29],
            ],
        };
        for algorithm in [
            &DWI as &dyn DemosaicAlgorithm,
            &GDWI,
            &MHC,
            &MLRI,
            &RI,
            &ARI,
        ] {
            if !gpu.supports(algorithm) {
                continue;
            }
            for curve in [&LOG as &dyn DemosaicTransfer, &LINEAR] {
                for (w, h) in [(67, 45), (128, 97)] {
                    let size = Size::new(w, h).unwrap();
                    let input = CfaImage::<Linear>::new(
                        Plane::from_fn(size, |x, y| ((x * 17 + y * 29) % 41) as f32 / 23. - 0.05),
                        BayerPattern::Grbg,
                    )
                    .unwrap();
                    let half = gpu
                        .try_develop(algorithm, &input, curve, &color, ExrSampleType::Half)
                        .unwrap()
                        .unwrap()
                        .into_half();
                    let mut rgb = gpu
                        .try_demosaic_with_transfer(algorithm, &input, curve)
                        .unwrap()
                        .unwrap();
                    vkraw_core::color::processing::apply(
                        &mut rgb,
                        color.gains,
                        [1.; 3],
                        &vkraw_core::highlight::OFF,
                        color.matrix.map(|r| r.map(f64::from)),
                    )
                    .unwrap();
                    let host = HalfRgbImage::from_rgb(&rgb);
                    // Device multiply-adds may contract to FMA: allow one
                    // binary16 step, and require nearly every sample exact.
                    let mut differing = 0;
                    for (a, b) in half.planes().iter().zip(host.planes()) {
                        for (&a, &b) in a.iter().zip(b) {
                            let ordered = |v: u16| {
                                if v & 0x8000 != 0 {
                                    -i32::from(v & 0x7fff)
                                } else {
                                    i32::from(v)
                                }
                            };
                            let step = (ordered(a) - ordered(b)).abs();
                            assert!(step <= 1, "{} {w}x{h}: {a:#06x} {b:#06x}", algorithm.name());
                            differing += usize::from(step != 0);
                        }
                    }
                    assert!(
                        differing * 1000 <= 3 * size.pixels(),
                        "{} {w}x{h}: {differing} samples differ",
                        algorithm.name()
                    );
                }
            }
        }
        // A finite sample beyond binary16 is a frame error, also in auto mode.
        let size = Size::new(33, 21).unwrap();
        let bright = CfaImage::<Linear>::new(
            Plane::new(size, vec![4e4; size.pixels()]).unwrap(),
            BayerPattern::Rggb,
        )
        .unwrap();
        let error = gpu
            .try_develop(&DWI, &bright, &LINEAR, &color, ExrSampleType::Half)
            .err()
            .expect("out of range");
        assert!(error.downcast_ref::<SampleRangeError>().is_some());
        let auto = AutoBackend {
            gpu: Some(gpu),
            disabled: AtomicBool::new(false),
        };
        let error = auto
            .try_develop(&DWI, &bright, &LINEAR, &color, ExrSampleType::Half)
            .err()
            .expect("out of range");
        assert!(error.downcast_ref::<SampleRangeError>().is_some());
        assert_eq!(auto.name(), "gpu");
    }
    #[test]
    fn cache_accounting_never_waits_for_the_device() {
        use std::{sync::mpsc, time::Duration};
        let gpu = match VulkanBackend::new() {
            Ok(g) => g,
            Err(e) => {
                assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
                return;
            }
        };
        // A highlight solve or demosaic holds the one device lock. The
        // scheduler's cache accounting must still answer at once, so it can
        // never take part in a lock cycle with the device's holder.
        let held = gpu.lock_state();
        std::thread::scope(|scope| {
            let (done_tx, done_rx) = mpsc::channel();
            let gpu = &gpu;
            scope.spawn(move || {
                done_tx.send(gpu.cached_workspace_bytes()).unwrap();
            });
            let answered = done_rx.recv_timeout(Duration::from_secs(1));
            // Release before asserting so a regression fails without hanging.
            drop(held);
            assert_eq!(answered.expect("cache accounting waited for the device"), 0);
        });
    }
    #[test]
    fn highlight_solves_keep_the_demosaic_workspace_and_reuse_pooled_buffers() {
        use vkraw_core::highlight::{HighlightReconstruction, RHI};
        let gpu = match VulkanBackend::new() {
            Ok(g) => g.with_memory_limit(256 * 1024 * 1024).unwrap(),
            Err(e) => {
                assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
                return;
            }
        };
        let size = Size::new(173, 121).unwrap();
        let pattern = BayerPattern::Grbg;
        let raw = Plane::from_fn(size, |x, y| {
            let l = if (40..130).contains(&x) && (30..90).contains(&y) {
                2.5
            } else {
                0.2 + 0.4 * x as f32 / 173.
            };
            (l * [1., 0.8, 0.55][pattern.channel(x, y)]).min(1.)
        });
        let restore = || {
            let mut image =
                CfaImage::<Linear>::new(Plane::new(size, raw.data().to_vec()).unwrap(), pattern)
                    .unwrap();
            assert!(RHI.apply_bayer(&mut image, [1.; 3], [1.; 3], &gpu).unwrap());
            image.samples().to_vec()
        };
        gpu.demosaic(&DWI, &CfaImage::new(raw.clone(), pattern).unwrap())
            .unwrap();
        let reserved = || gpu.lock_state().borrow().workspace.reserved;
        let workspace = reserved();
        assert!(workspace > 0);
        let first = restore();
        let pooled = gpu
            .lock_state()
            .borrow()
            .laplacian
            .as_ref()
            .map(|p| p.bytes());
        assert!(pooled.is_some_and(|b| b > 0));
        assert_eq!(reserved(), workspace);
        assert_eq!(gpu.cached_workspace_bytes(), workspace + pooled.unwrap());
        // Pooled buffers produce the same bits as freshly allocated ones.
        assert_eq!(restore(), first);
        gpu.release_workspace();
        assert_eq!(gpu.cached_workspace_bytes(), 0);
        assert_eq!(restore(), first);
    }
    fn held(entry: Retained) -> usize {
        match entry {
            Retained::Workspace => 40,
            Retained::Laplacian => 30,
        }
    }
    #[test]
    fn eviction_keeps_everything_that_fits() {
        assert!(Retained::evictions(held, Retained::Workspace, 40, 70).is_empty());
        assert!(Retained::evictions(held, Retained::Laplacian, 30, 70).is_empty());
    }
    #[test]
    fn solves_evict_the_idle_workspace_before_their_own_pool() {
        assert_eq!(
            Retained::evictions(held, Retained::Laplacian, 30, 60),
            [Retained::Workspace]
        );
        // A solve whose own pool cannot fit loses everything.
        assert_eq!(
            Retained::evictions(held, Retained::Laplacian, 80, 60),
            [Retained::Workspace, Retained::Laplacian]
        );
    }
    #[test]
    fn demosaics_evict_the_solver_pool_before_their_own_workspace() {
        assert_eq!(
            Retained::evictions(held, Retained::Workspace, 50, 60),
            [Retained::Laplacian]
        );
        assert_eq!(
            Retained::evictions(held, Retained::Workspace, 70, 60),
            [Retained::Laplacian, Retained::Workspace]
        );
    }
    #[test]
    fn retained_workspace_handles_shapes_patterns_algorithms_and_pressure() {
        {
            let gpu = match VulkanBackend::new_profiled() {
                Ok(g) => g,
                Err(e) => {
                    assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
                    return;
                }
            };
            for algorithm in [
                &ARI as &dyn DemosaicAlgorithm,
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
                        let input = CfaImage::new(
                            Plane::from_fn(size, |x, y| ((x * 13 + y * 7) % 29) as f32 / 31. - 0.1),
                            pattern,
                        )
                        .unwrap();
                        let actual = gpu.demosaic(algorithm, &input).unwrap();
                        // Compare reused buffers with a fresh allocation in the
                        // fixed float32 arithmetic.
                        let profile = gpu.last_benchmark_profile().unwrap();
                        gpu.release_workspace();
                        let expected = gpu.demosaic(algorithm, &input).unwrap();
                        for (a, b) in actual.planes().iter().zip(expected.planes()) {
                            assert_eq!(a.data(), b.data(), "{} {w}x{h}", algorithm.name());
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
            Ok(g) => g,
            Err(e) => {
                assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
                return;
            }
        };
        if !gpu.supports(&ARI) {
            return;
        }
        let size = Size::new(7, 9).unwrap();
        for magnitude in [0.4, 2e4, 0.3] {
            let input = CfaImage::new(
                Plane::from_fn(size, |x, y| magnitude * (0.5 + ((x + y) % 3) as f32 * 0.01)),
                BayerPattern::Gbrg,
            )
            .unwrap();
            let actual = gpu.demosaic(&ARI, &input).unwrap();
            let expected = CpuBackend.demosaic(&ARI, &input).unwrap();
            for (a, b) in actual
                .planes()
                .iter()
                .flat_map(|p| p.data())
                .zip(expected.planes().iter().flat_map(|p| p.data()))
            {
                assert!((a - b).abs() < 3e-3 * b.abs().max(1.));
            }
            let profile = gpu.last_benchmark_profile().unwrap();
            assert_eq!(profile.workspace_reused, magnitude != 0.4);
        }
    }

    #[test]
    fn compensated_products_keep_the_rounding_residual_on_device() {
        let gpu = match VulkanBackend::new() {
            Ok(g) => g,
            Err(e) => {
                assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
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
    fn ari_profiling_covers_all_stages_without_changing_output() {
        let gpu = match VulkanBackend::new_profiled() {
            Ok(gpu) => gpu,
            Err(error) => {
                assert!(
                    std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
                    "{error:#}"
                );
                return;
            }
        };
        if !gpu.supports(&ARI) {
            assert!(
                std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
                "required ARI GPU unavailable"
            );
            return;
        }
        let size = Size::new(17, 19).unwrap();
        let input = CfaImage::new(
            Plane::from_fn(size, |x, y| 0.1 + ((x * 7 + y * 3) % 23) as f32 * 0.02),
            BayerPattern::Grbg,
        )
        .unwrap();
        let expected = CpuBackend.demosaic(&ARI, &input).unwrap();
        let actual = gpu.demosaic(&ARI, &input).unwrap();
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
    fn gpu_limit_failure_retries_and_disables_vulkan() {
        // MLRI's packed binding can fail even when a single f32 plane fits.
        for (algorithm, limit) in [
            (&GDWI as &dyn DemosaicAlgorithm, 64),
            (&MLRI, 128),
            (&MHC, 64),
            (&RI, 128),
            (&ARI, 128),
        ] {
            let gpu = match pollster::block_on(VulkanBackend::initialize(Some(limit))) {
                Ok(g) => g,
                Err(e) => {
                    if std::env::var_os("VKRAW_REQUIRE_VULKAN").is_some() {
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
            let input = CfaImage::new(
                Plane::from_fn(size, |x, y| (x + y) as f32 / 13.),
                BayerPattern::Rggb,
            )
            .unwrap();
            assert_eq!(auto.name(), "gpu");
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
