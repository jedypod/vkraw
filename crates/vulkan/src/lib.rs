//! Vulkan DMOD (Bayer and X-Trans), DWI/GDWI, RI and MLRI, and the post-filter. Transfer definitions live in core; Vulkan executes them in-place.
mod auto;
mod dmodx;
mod laplacian;
mod memory;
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
pub use auto::AutoBackend;
pub use output::SampleRangeError;
pub use profile::{BenchmarkProfile, StageTiming};
use rayon::prelude::*;
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use vkraw_core::{
    backend::{ComputeBackend, DemosaicAlgorithm, Developed, DeviceKernel},
    color::processing::PixelColor,
    encoding::ExrSampleType,
    image::{CfaImage, HalfRgbImage, Interpolation, Linear, Plane, RgbImage, Size},
    tiling::{FRAME_BUFFER_BYTES_PER_PIXEL, TileCost},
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
            Retained::Workspace => self.workspace = workspace::Workspace::default(),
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
    /// The same PCG for directional (X-Trans) hierarchies: 8 neighbor slots.
    laplacian_diagonal_pipelines: OnceLock<laplacian::Pipelines>,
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
            laplacian_diagonal_pipelines: OnceLock::new(),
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
                "DMODX padded planes exceed Vulkan storage limit"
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
            Some(DeviceKernel::Mlri | DeviceKernel::Ri)
        ) {
            mlri::MlriPipelines::validate_size(&self.device, bytes)?;
            if kernel(algorithm) == Some(DeviceKernel::Ri) {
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
        // DMOD's Bayer and X-Trans forms share a name.
        let key = format!(
            "{}:{}:{curve:?}:{}:{half}:{}",
            algorithm.name(),
            input.pattern.kind().name(),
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
            if kernel(algorithm) == Some(DeviceKernel::Dmodx) {
                return self
                    .dmodx
                    .get_or_init(|| dmodx::Pipelines::new(&self.device))
                    .execute(state, self, input, bytes, tail);
            }
            if kernel(algorithm) == Some(DeviceKernel::Mlri) {
                return self
                    .mlri
                    .get_or_init(|| mlri::MlriPipelines::new(&self.device))
                    .execute(state, self, input, bytes, tail);
            }
            if kernel(algorithm) == Some(DeviceKernel::Ri) {
                // Keep fast methods free of RI shader compilation at startup.
                return self
                    .residual
                    .get_or_init(|| residual::ResidualPipelines::new(&self.device))
                    .execute(state, self, input, bytes, tail);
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
        mut encoder: wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        bytes: u64,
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
        let readback = &self.workspace_buffer(
            state,
            "RGB readback",
            download,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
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
/// The device shader set for `algorithm`, from its descriptor.
fn kernel(algorithm: &dyn DemosaicAlgorithm) -> Option<DeviceKernel> {
    algorithm.descriptor().device.map(|d| d.kernel)
}
#[cfg(test)]
mod tests;

#[cfg(test)]
mod paired_tests;
