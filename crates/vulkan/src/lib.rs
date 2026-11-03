//! Vulkan DMOD (Bayer and X-Trans), DWI/GDWI, RI and MLRI, the post-filter and lateral CA correction. Transfer definitions live in core; Vulkan executes them in-place.
mod arena;
mod auto;
mod axial_ca;
mod dmodx;
mod gpu;
mod laplacian;
mod lateral_ca;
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
        Arc, Mutex, MutexGuard, OnceLock, PoisonError,
        atomic::{AtomicUsize, Ordering},
        mpsc::Receiver,
    },
    time::{Duration, Instant},
};
use vkraw_core::{
    backend::{ComputeBackend, DemosaicAlgorithm, Developed, DeviceKernel},
    color::processing::PixelColor,
    encoding::ExrSampleType,
    image::{CfaImage, HalfRgbImage, Interpolation, Linear, Plane, RgbImage, Size},
    lateral_ca::mosaic::MosaicCorrection,
    tiling::FRAME_BUFFER_BYTES_PER_PIXEL,
};

/// What follows demosaicing on the device: the optional inverse transfer and
/// the colour epilogue.
#[derive(Clone)]
pub(crate) struct Tail<'a> {
    pub transfer: Option<&'a transfer::Frame>,
    /// The lowpass/sharpen post-filter, before the inverse transfer.
    pub post: Option<vkraw_core::postfilter::PostFilter>,
    /// Lateral CA correction, between the post-filter's lowpass and its
    /// sharpen term.
    pub lateral: Option<lateral_ca::Lateral>,
    /// Lateral CA correction of a Bayer mosaic, before the forward transfer.
    pub mosaic: Option<&'a lateral_ca::MosaicWarp>,
    pub epilogue: Epilogue<'a>,
}
/// The colour epilogue: white balance and the output matrix, which for
/// half-float output also packs binary16.
#[derive(Clone, Copy)]
pub(crate) enum Epilogue<'a> {
    None,
    Color { color: &'a PixelColor, half: bool },
}
/// A frame's demosaiced samples, copied out of its readback buffer.
pub(crate) enum Output {
    Rgb(RgbImage<Interpolation>),
    Half(HalfRgbImage),
}
impl Output {
    fn rgb(self) -> RgbImage<Interpolation> {
        match self {
            Self::Rgb(rgb) => rgb,
            Self::Half(_) => unreachable!("f32 readback requested"),
        }
    }
}
type Mapped = Receiver<Result<(), wgpu::BufferAsyncError>>;
/// A frame's download, submitted with its device work. [`Readback::finish`]
/// waits for it and copies it out without holding the device lock.
pub(crate) struct Readback {
    buffer: wgpu::Buffer,
    download: u64,
    submission: wgpu::SubmissionIndex,
    mapped: Mapped,
    timestamps: Option<Mapped>,
    /// Packed binary16 planes after a flag word, rather than three f32 planes.
    packed: bool,
    size: Size,
    /// The bytes of one f32 plane.
    bytes: u64,
    mapping: Instant,
}

/// Device storage retained between executions, behind [`VulkanBackend`]'s
/// single lock.
pub(crate) struct DeviceState {
    /// The workspace the next execution records into.
    pub workspace: workspace::Workspace,
    /// A second idle workspace: while one frame's download is copied out of
    /// its lent workspace, the next frame records into this one.
    pub spare: workspace::Workspace,
    /// Pooled Laplacian solve buffers, counted as retained device storage.
    pub laplacian: Option<laplacian::Pool>,
    /// The GPU buffers operations lease: the axial CA pass's.
    pub arena: arena::Arena<wgpu::Device>,
    /// Bytes of workspaces lent to executions copying out their download.
    /// They come back when the copy ends: retained, but not evictable.
    pub lent: usize,
    /// Advanced when retained storage is discarded: a workspace lent before
    /// then is dropped on return instead of kept.
    pub generation: u64,
}
/// The device state as seen by the holder of the device lock: kernels share
/// it through closures and each helper borrows it only for its own call.
pub(crate) type State = std::cell::RefCell<DeviceState>;
impl DeviceState {
    fn new(device: wgpu::Device) -> Self {
        Self {
            workspace: Default::default(),
            spare: Default::default(),
            laplacian: None,
            arena: arena::Arena::new(device),
            lent: 0,
            generation: 0,
        }
    }
    fn retained(&self) -> usize {
        let evictable: usize = Retained::ORDER.iter().map(|&entry| self.bytes(entry)).sum();
        evictable + self.lent + self.arena.leased_bytes()
    }
    /// Evictable bytes outside the arena.
    fn outside_arena(&self) -> usize {
        Retained::ORDER
            .iter()
            .filter(|&&entry| entry != Retained::Arena)
            .map(|&entry| self.bytes(entry))
            .sum()
    }
    /// Evictable bytes of `entry`: the arena's free blocks for the arena.
    fn bytes(&self, entry: Retained) -> usize {
        match entry {
            Retained::Spare => self.spare.reserved,
            Retained::Workspace => self.workspace.reserved,
            Retained::Laplacian => self.laplacian.as_ref().map_or(0, laplacian::Pool::bytes),
            Retained::Arena => self.arena.free_bytes(),
        }
    }
    fn evict(&mut self, entry: Retained) {
        match entry {
            Retained::Spare => self.spare = workspace::Workspace::default(),
            Retained::Workspace => self.workspace = workspace::Workspace::default(),
            Retained::Laplacian => self.laplacian = None,
            Retained::Arena => self.arena.discard(),
        }
    }
    /// Record into the spare when the current workspace is empty, as it is
    /// while lent.
    fn take_spare(&mut self) {
        if self.workspace.reserved == 0 {
            std::mem::swap(&mut self.workspace, &mut self.spare);
        }
    }
    /// Lend the recorded workspace to its execution's download, with the
    /// generation it belongs to; the spare becomes the current workspace.
    fn lend(&mut self) -> (workspace::Workspace, u64) {
        let spare = std::mem::take(&mut self.spare);
        let lent = std::mem::replace(&mut self.workspace, spare);
        self.lent += lent.reserved;
        (lent, self.generation)
    }
    /// Take back a lent workspace as the current or spare one. It is dropped
    /// instead when its execution failed, storage was discarded meanwhile,
    /// or both places are occupied.
    fn restore(&mut self, lent: workspace::Workspace, generation: u64, keep: bool) {
        self.lent -= lent.reserved;
        if !keep || generation != self.generation {
            return;
        }
        if self.workspace.reserved == 0 {
            self.workspace = lent;
        } else if self.spare.reserved == 0 {
            self.spare = lent;
        }
    }
    /// Drop all evictable storage; lent workspaces and leases are dropped on
    /// return.
    fn discard(&mut self) {
        for entry in Retained::ORDER {
            self.evict(entry);
        }
        self.generation += 1;
    }
}
/// Storage kept in [`DeviceState`] between executions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Retained {
    Spare,
    Workspace,
    Laplacian,
    /// The arena's free blocks.
    Arena,
}
impl Retained {
    /// Eviction priority, first evicted first: the spare workspace only lets
    /// frames overlap, an idle demosaic workspace is rebuilt cheaply by the
    /// next frame, while the solver pool is sized by the largest solve seen
    /// and only reused when it still fits. The arena's free blocks, the axial
    /// CA planes, are larger and as cheap to allocate again, so they go
    /// before it.
    const ORDER: [Self; 4] = [Self::Spare, Self::Workspace, Self::Arena, Self::Laplacian];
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
        let others = Self::ORDER
            .into_iter()
            .filter(|&entry| entry != keep && held(entry) > 0);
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
    /// The device's limits, read once.
    limits: wgpu::Limits,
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
    lateral_ca: OnceLock<lateral_ca::Pipelines>,
    lateral_ca_mosaic: OnceLock<lateral_ca::MosaicPipelines>,
    axial_ca: OnceLock<axial_ca::Pipelines>,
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
    memory_policy: vkraw_core::memory::MemoryPolicy,
    memory: memory::DeviceMemory,
    profile_frame: Mutex<Option<profile::Frame>>,
    last_profile: Mutex<Option<BenchmarkProfile>>,
    #[cfg(test)]
    hooks: tests::Hooks,
}
impl VulkanBackend {
    /// Cap device buffers/readback separately from full-frame host storage.
    /// The scheduler's common tiling layer adapts frames to this limit.
    pub fn with_memory_limit(self, bytes: usize) -> Result<Self> {
        self.with_memory_policy(vkraw_core::memory::MemoryPolicy::Fixed(bytes))
    }
    pub fn with_memory_policy(mut self, policy: vkraw_core::memory::MemoryPolicy) -> Result<Self> {
        if let vkraw_core::memory::MemoryPolicy::Fixed(bytes) = policy {
            ensure!(bytes > 0, "GPU memory limit must be positive");
        }
        self.memory_policy = policy;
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
        let layout = gpu::frame_layout(&device, "demosaic buffers", 5);
        let state = Mutex::new(State::new(DeviceState::new(device.clone())));
        let basic = OnceLock::new();
        let _ = basic.set(shader::BasicPipelines::new(&device, &layout));
        if let Some(e) = device.pop_error_scope().await {
            anyhow::bail!("Vulkan shader initialization failed: {e}");
        }
        Ok(Self {
            limits: device.limits(),
            device,
            queue,
            layout,
            basic,
            dmod: OnceLock::new(),
            dmodx: OnceLock::new(),
            post: OnceLock::new(),
            transfer: Mutex::new(HashMap::new()),
            mlri: OnceLock::new(),
            residual: OnceLock::new(),
            output: OnceLock::new(),
            lateral_ca: OnceLock::new(),
            lateral_ca_mosaic: OnceLock::new(),
            axial_ca: OnceLock::new(),
            laplacian_pipelines: OnceLock::new(),
            laplacian_diagonal_pipelines: OnceLock::new(),
            state,
            retained: AtomicUsize::new(0),
            memory: memory::DeviceMemory::new(&info),
            memory_policy: Default::default(),
            adapter_name: info.name,
            profiling,
            profile_frame: Mutex::new(None),
            last_profile: Mutex::new(None),
            #[cfg(test)]
            hooks: Default::default(),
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
        if let Some(frame) = self.profile().as_mut() {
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
        self.profile().as_mut()?.stage(encoder, name())
    }
    fn profile_stage_finished(&self, encoder: &mut wgpu::CommandEncoder, end: Option<u32>) {
        if let Some(end) = end
            && let Some(frame) = self.profile().as_ref()
        {
            frame.stamp(encoder, end);
        }
    }
    fn record_profile_allocation(&self, start: Option<Instant>) {
        if let Some(start) = start {
            let ms = start.elapsed().as_secs_f64() * 1000.;
            if let Some(frame) = self.profile().as_mut() {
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
    fn lock_state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }
    /// The frame being profiled, if any.
    fn profile(&self) -> MutexGuard<'_, Option<profile::Frame>> {
        lock(&self.profile_frame)
    }
    /// Mirror the retained bytes for lock-free cache accounting.
    fn publish(&self, state: &State) {
        self.retained
            .store(state.borrow().retained(), Ordering::Relaxed);
    }
    /// Evict retained storage, lowest priority first, until `keep` can hold
    /// `demand` bytes within `limit`. Lent workspaces and leases stay until
    /// their runs end, so they take their share of `limit` first. The arena
    /// evicts its free blocks, the longest released first, only until the
    /// rest fits.
    fn make_room(&self, state: &State, keep: Retained, demand: usize, limit: usize) {
        let evicted = {
            let held = state.borrow();
            let limit = limit.saturating_sub(held.lent + held.arena.leased_bytes());
            Retained::evictions(|entry| held.bytes(entry), keep, demand, limit)
        };
        if evicted.is_empty() {
            return;
        }
        {
            let mut held = state.borrow_mut();
            for &entry in &evicted {
                if entry != Retained::Arena {
                    held.evict(entry);
                }
            }
            let others: usize = Retained::ORDER
                .into_iter()
                .filter(|&entry| entry != Retained::Arena && entry != keep)
                .map(|entry| held.bytes(entry))
                .sum();
            let room = limit.saturating_sub(held.lent + others + demand);
            held.arena.evict_to(room);
        }
        self.publish(state);
        // Completed submissions can leave resource destruction deferred.
        let _ = self.device.poll(wgpu::PollType::Poll);
    }
    fn discard_workspace(&self, state: &State) {
        state.borrow_mut().discard();
        self.publish(state);
        // Completed submissions can leave resource destruction deferred.
        let _ = self.device.poll(wgpu::PollType::Poll);
    }
    /// Take a fresh device memory sample, so the next plan sees the free
    /// memory measured now rather than a cached reading.
    fn refresh_memory(&self) {
        let _ = self
            .memory
            .limit(self.memory_policy, self.retained_bytes(), true);
    }
    fn retained_bytes(&self) -> usize {
        self.retained.load(Ordering::Relaxed)
    }
    fn validate_size(&self, size: Size) -> Result<u64> {
        let bytes = u64::try_from(size.pixels())?
            .checked_mul(4)
            .context("GPU buffer size overflow")?;
        let limits = &self.limits;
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
            let limits = &self.limits;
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
            mlri::MlriPipelines::validate_size(&self.limits, bytes)?;
            if kernel(algorithm) == Some(DeviceKernel::Ri) {
                let maximum = self.limits.max_compute_workgroups_per_dimension as usize;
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
        epilogue: Epilogue<'_>,
        correction: Option<vkraw_core::lateral_ca::Correction>,
        mosaic: Option<lateral_ca::MosaicWarp>,
    ) -> Result<Output> {
        let guard = self.lock_state();
        let state: &State = &guard;
        ensure!(
            self.supports(algorithm),
            "GPU algorithm is unavailable: {}",
            algorithm.name()
        );
        let size = input.size();
        let bytes = self.validate_algorithm_size(size, algorithm)?;
        ensure!(
            mosaic.is_none() || input.pattern.bayer().is_some(),
            "lateral CA mosaic correction needs a Bayer mosaic"
        );
        let post = algorithm.post_filter();
        let lateral = correction
            .map(|correction| -> Result<_> {
                let rect = vkraw_core::lateral_ca::analysis(correction.area, size)?;
                Ok(lateral_ca::Lateral {
                    correction,
                    rect,
                    native_log: curve == Some(vkraw_core::transfer::BuiltinTransfer::Log),
                })
            })
            .transpose()?;
        state.borrow_mut().take_spare();
        let retained = state.borrow().retained();
        let required = device_working_bytes(size, algorithm, self.profiling)?
            .checked_add(match lateral {
                Some(_) => lateral_ca::device_bytes(size, post.is_some())
                    .context("GPU workspace overflow")?,
                None => 0,
            })
            .and_then(|bytes| match mosaic {
                Some(_) => bytes.checked_add(lateral_ca::mosaic_device_bytes(size)?),
                None => Some(bytes),
            })
            .context("GPU workspace overflow")?;
        let limit = self.memory.limit(self.memory_policy, retained, false);
        if required > limit {
            return Err(memory::AdmissionError(required, limit).into());
        }
        // The workspace is about to hold `required`, or keeps a larger reuse.
        let demand = required.max(state.borrow().workspace.reserved);
        self.make_room(state, Retained::Workspace, demand, limit);
        // Workspace slots are positional: the colour epilogue adds slots and
        // half output allocates different readback slots, so keep each apart.
        let (color, half) = match epilogue {
            Epilogue::None => (false, false),
            Epilogue::Color { half, .. } => (true, half),
        };
        // DMOD's Bayer and X-Trans forms share a name.
        let key = format!(
            "{}:{}:{curve:?}:{color}:{half}:{}:{}:{}",
            algorithm.name(),
            input.pattern.kind().name(),
            post.is_some(),
            lateral
                .as_ref()
                .map_or_else(String::new, |lateral| lateral.key(post)),
            mosaic.is_some()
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
            *lock(&self.last_profile) = None;
            let mut frame = profile::Frame::new(&self.device);
            frame.profile.processed_pixels = size.pixels();
            frame.profile.workspace_reused = reused;
            *self.profile() = Some(frame);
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
                lateral,
                mosaic: mosaic.as_ref(),
                epilogue,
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
            let [red_x, red_y] = gpu::red_origin(input.pattern)?;
            let mut parameters = vec![size.width as u32, size.height as u32, red_x, red_y];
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
            let bindings = gpu::group(
                self,
                state,
                &self.layout,
                "demosaic frame",
                &[
                    &input_buffer,
                    &planes[0],
                    &planes[1],
                    &planes[2],
                    &planes[3],
                    &planes[4],
                    &uniform,
                ],
            );
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("demosaic stages"),
                });
            self.begin_profiled_encoder(&mut encoder);
            self.correct_mosaic(state, &mut encoder, &input_buffer, size, tail.mosaic)?;
            self.forward_transfer(state, &mut encoder, &input_buffer, size, tail.transfer);
            let pipelines: &[wgpu::ComputePipeline] =
                if kernel(algorithm) == Some(DeviceKernel::Dmod) {
                    self.dmod.get_or_init(|| {
                        gpu::pipelines(
                            &self.device,
                            &self.layout,
                            "DMOD",
                            &shader::source(include_str!("dmod.wgsl")),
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
                let groups = gpu::tiles(size.width, size.height);
                gpu::dispatch(&mut encoder, "demosaic", pipeline, &bindings, &[], groups);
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
        // Always balance scopes. They are device-wide, so they close before
        // the lock is released: every error raised while recording and
        // submitting is this frame's. Explicit Vulkan returns the error;
        // auto mode can reuse the untouched encoded Bayer on CPU.
        let validation = pollster::block_on(self.device.pop_error_scope());
        let memory = pollster::block_on(self.device.pop_error_scope());
        // Failed allocations can also invalidate downstream bindings. Keep
        // the typed memory error so tiling can reduce the failed workspace.
        let submitted = match memory.or(validation) {
            Some(e) => Err(anyhow::Error::new(e).context("Vulkan execution failed")),
            None => operation,
        };
        let readback = match submitted {
            Ok(readback) => readback,
            Err(e) => {
                self.finish_profile(&state.borrow().workspace);
                self.discard_workspace(state);
                return Err(e);
            }
        };
        // Wait for the download and copy it out without the device lock, so
        // another frame can record and submit meanwhile. Its workspace is
        // lent to this frame until then. Map and device-loss errors arrive
        // through this frame's own map and poll, so they stay this frame's.
        let (lent, generation) = state.borrow_mut().lend();
        self.publish(state);
        drop(guard);
        #[cfg(test)]
        self.hooks.submitted();
        let output = readback.finish(self);
        #[cfg(test)]
        let output = output.and_then(|output| self.hooks.fault().map(|()| output));
        self.finish_profile(&lent);
        let guard = self.lock_state();
        let state: &State = &guard;
        state.borrow_mut().restore(lent, generation, output.is_ok());
        if output.is_err() {
            self.discard_workspace(state);
        } else {
            self.publish(state);
        }
        output
    }
    /// Publish the profiled frame, with `workspace`'s reuse counters.
    fn finish_profile(&self, workspace: &workspace::Workspace) {
        if self.profiling
            && let Some(mut frame) = self.profile().take()
        {
            frame.profile.total_ms = frame.start.elapsed().as_secs_f64() * 1000.;
            frame.profile.allocations = workspace.allocations;
            frame.profile.reuses = workspace.reuses;
            frame.profile.cached_bytes = workspace.reserved;
            *lock(&self.last_profile) = Some(frame.profile);
        }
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
        match (tail.lateral, tail.post) {
            (Some(lateral), post) => {
                encoder =
                    self.correct_lateral_ca(state, encoder, planes, size, bytes, post, lateral)?;
            }
            (None, Some(filter)) => {
                self.dispatch_post_filter(state, &mut encoder, planes, size, bytes, filter);
            }
            (None, None) => {}
        }
        if let Some(parameters) = tail.transfer {
            for plane in planes {
                self.dispatch_transfer(state, &mut encoder, plane, parameters, size, true);
            }
        }
        let packed = match tail.epilogue {
            Epilogue::Color { color, half: true } => {
                Some(self.dispatch_half(state, &mut encoder, planes, size, color)?)
            }
            Epilogue::Color { color, half: false } => {
                self.dispatch_color(state, &mut encoder, planes, size, color)?;
                None
            }
            Epilogue::None => None,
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
            && let Some(frame) = self.profile().as_mut()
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
            && let Some(frame) = self.profile().as_mut()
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
            && let Some(frame) = self.profile().as_mut()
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
        Ok(Readback {
            buffer: readback.clone(),
            download,
            submission,
            mapped: rx,
            timestamps: timestamp_rx,
            packed: packed.is_some(),
            size,
            bytes,
            mapping,
        })
    }
}
impl VulkanBackend {
    /// [`ComputeBackend::try_develop`], with lateral CA correction of the
    /// demosaiced planes when `correction` is given and of the mosaic when
    /// `mosaic` is.
    #[allow(clippy::too_many_arguments)]
    fn develop(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
        color: &PixelColor,
        sample_type: ExrSampleType,
        correction: Option<vkraw_core::lateral_ca::Correction>,
        mosaic: Option<&MosaicCorrection>,
    ) -> Result<Option<Developed>> {
        if !self.supports_transfer(algorithm, curve)
            || input.pattern.kind() != algorithm.descriptor().cfa
        {
            return Ok(None);
        }
        self.validate_frame(input.size(), algorithm)?;
        let limits = &self.limits;
        // Packed half planes are bound as one buffer; beyond the binding
        // limit, round on the host instead.
        let half = sample_type == ExrSampleType::Half
            && output::packed_bytes(input.size())
                <= u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let program = curve
            .builtin()
            .filter(|curve| *curve != vkraw_core::transfer::BuiltinTransfer::Linear);
        let epilogue = Epilogue::Color { color, half };
        let mosaic = mosaic
            .map(|mosaic| lateral_ca::MosaicWarp::new(mosaic, input))
            .transpose()?;
        Ok(Some(
            match self.execute(algorithm, input, program, epilogue, correction, mosaic)? {
                Output::Half(half) => Developed::Half(half),
                Output::Rgb(rgb) => Developed::Rgb(RgbImage::from_planes(rgb.into_planes())?),
            },
        ))
    }
}
impl Readback {
    /// Wait for the submitted download and copy it out of mapped memory.
    /// Needs no device lock: the buffer belongs to this frame's lent
    /// workspace, which no other execution records into.
    fn finish(self, backend: &VulkanBackend) -> Result<Output> {
        let Self {
            buffer: readback,
            download,
            submission,
            mapped: rx,
            timestamps: timestamp_rx,
            packed,
            size,
            bytes,
            mapping,
        } = self;
        backend.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(60)),
        })?;
        rx.recv_timeout(Duration::from_secs(1))??;
        if let Some(rx) = timestamp_rx {
            rx.recv_timeout(Duration::from_secs(1))??;
        }
        if backend.profiling
            && let Some(frame) = backend.profile().as_mut()
        {
            frame.profile.mapping_wait_ms = mapping.elapsed().as_secs_f64() * 1000.;
            if let Some((_, _, readback)) = &frame.timestamps {
                let mapped = readback.slice(..).get_mapped_range();
                let ticks = bytemuck::cast_slice::<u8, u64>(&mapped);
                let period = backend.queue.get_timestamp_period() as f64 / 1e6;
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
        if packed {
            let flags = u32::from_le_bytes(mapped[..4].try_into().unwrap());
            let words = output::words(size) as usize;
            let half: [Vec<u16>; 3] = std::array::from_fn(|c| {
                let start = 4 + c * words * 4;
                readback::copy_half_plane(&mapped[start..start + size.pixels() * 2])
            });
            drop(mapped);
            readback.unmap();
            if backend.profiling
                && let Some(frame) = backend.profile().as_mut()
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
            return Ok(Output::Half(HalfRgbImage::new(size, half)?));
        }
        let output: Result<Vec<_>> = mapped
            .par_chunks_exact(bytes as usize)
            .map(|plane| {
                let (samples, finite) = readback::copy_plane(plane);
                // The message of `RgbImage::ensure_finite`.
                ensure!(finite, "processing produced nonfinite RGB");
                Plane::new(size, samples)
            })
            .collect();
        drop(mapped);
        readback.unmap();
        if backend.profiling
            && let Some(frame) = backend.profile().as_mut()
        {
            frame.profile.host_copy_ms = copying.elapsed().as_secs_f64() * 1000.;
        }
        let image = RgbImage::from_planes(
            output?
                .try_into()
                .map_err(|_| anyhow::anyhow!("GPU plane count mismatch"))?,
        )?;
        Ok(Output::Rgb(image))
    }
}
impl ComputeBackend for VulkanBackend {
    fn try_axial_ca_mosaic(
        &self,
        mosaic: &CfaImage<Linear>,
        clipping: [f32; 3],
        settings: &vkraw_core::axial_ca::Settings,
    ) -> Result<Option<Plane>> {
        self.gpu_axial_ca_mosaic(mosaic, clipping, settings)
    }
    fn axial_ca_bytes(
        &self,
        size: Size,
        settings: &vkraw_core::axial_ca::Settings,
    ) -> Option<usize> {
        self.gpu_axial_ca_bytes(size, settings)
    }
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
        let output = self
            .execute(algorithm, input, program, Epilogue::None, None, None)?
            .rgb();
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
        self.develop(algorithm, input, curve, color, sample_type, None, None)
    }
    fn try_develop_lateral_ca(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
        color: &PixelColor,
        sample_type: ExrSampleType,
        correction: vkraw_core::lateral_ca::Correction,
    ) -> Result<Option<Developed>> {
        if self
            .lateral_ca_bytes(input.size(), algorithm, curve)
            .is_none()
        {
            return Ok(None);
        }
        self.develop(
            algorithm,
            input,
            curve,
            color,
            sample_type,
            Some(correction),
            None,
        )
    }
    /// The whole frame, the mosaic corrected at the front of its submit.
    fn try_develop_mosaic_lateral_ca(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
        color: &PixelColor,
        sample_type: ExrSampleType,
        correction: &MosaicCorrection,
    ) -> Result<Option<Developed>> {
        if input.pattern.bayer().is_none()
            || self
                .mosaic_lateral_ca_bytes(input.size(), algorithm, curve)
                .is_none()
        {
            return Ok(None);
        }
        self.develop(
            algorithm,
            input,
            curve,
            color,
            sample_type,
            None,
            Some(correction),
        )
    }
    /// Whenever the transfer route takes the whole frame: the correction is
    /// two passes over the uploaded mosaic.
    fn mosaic_lateral_ca_bytes(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
    ) -> Option<usize> {
        if !self.supports_transfer(algorithm, curve)
            || self.validate_algorithm_size(size, algorithm).is_err()
        {
            return None;
        }
        let extra = lateral_ca::mosaic_device_bytes(size)?;
        let limit = self
            .memory
            .limit(self.memory_policy, self.retained_bytes(), false);
        device_working_bytes(size, algorithm, self.profiling)
            .ok()?
            .checked_add(extra)
            .is_some_and(|bytes| bytes <= limit)
            .then_some(extra)
    }
    /// Output at the input's resolution, which the correction's area is in.
    fn lateral_ca_bytes(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
    ) -> Option<usize> {
        if !self.supports_transfer(algorithm, curve) || algorithm.descriptor().downsample != 1 {
            return None;
        }
        lateral_ca::device_bytes(size, algorithm.post_filter().is_some())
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
        // The frame's working set is the host frame plus the device workspace.
        let frame = self.working_bytes(size, algorithm)?;
        Ok(vkraw_core::backend::ResourceEstimate {
            host_bytes: frame - device_bytes,
            workspace_bytes: device_bytes,
            device_bytes,
        })
    }
    fn cached_workspace_bytes(&self) -> usize {
        self.retained_bytes()
    }
    /// Two when two whole-frame workspaces fit the device limit, so one
    /// frame's download is copied out while the next records and computes.
    /// A profiled backend times one frame at a time.
    fn develop_lanes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> usize {
        let limit = self
            .memory
            .limit(self.memory_policy, self.retained_bytes(), false);
        let overlaps = !self.profiling
            && self.supports(algorithm)
            && self.validate_algorithm_size(size, algorithm).is_ok()
            && device_working_bytes(size, algorithm, false)
                .is_ok_and(|bytes| bytes.checked_mul(2).is_some_and(|both| both <= limit));
        if overlaps { 2 } else { 1 }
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
            let limit = self
                .memory
                .limit(self.memory_policy, self.retained_bytes(), false);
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
        Ok(self
            .execute(algorithm, input, None, Epilogue::None, None, None)?
            .rgb())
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
        .and_then(|n| n.checked_add(profile_bytes))
        .context("GPU workspace overflow")
}
/// Lock `mutex`, recovering from a panicked holder: every value guarded in
/// this crate stays valid if its update is cut short.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
/// The device shader set for `algorithm`, from its descriptor.
fn kernel(algorithm: &dyn DemosaicAlgorithm) -> Option<DeviceKernel> {
    algorithm.descriptor().device.map(|d| d.kernel)
}
#[cfg(test)]
mod tests;

#[cfg(test)]
mod paired_tests;
