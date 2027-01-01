//! GPU processing through wgpu, on Vulkan or, on macOS, Metal ([`api`]):
//! DMOD (Bayer and X-Trans), MHC, DWI/GDWI, RI and MLRI, the post-filter, lateral CA correction and Blackmagic RAW decode. Transfer definitions live in core; the GPU executes them in-place.
mod api;
mod arena;
mod auto;
mod axial_ca;
mod braw;
mod decoded;
mod dmodx;
mod gpu;
mod laplacian;
mod lateral_ca;
mod memory;
mod mlri;
mod output;
mod postfilter;
mod present;
mod profile;
mod prores_raw;
mod readback;
mod resident;
mod residual;
mod shader;
mod sparse;
mod staging;
mod transfer;
mod video;
use anyhow::{Context, Result, ensure};
pub use api::{api, api_name};
pub use auto::AutoBackend;
pub use output::SampleRangeError;
pub use present::{ResidentImage, resident_bytes};
pub use profile::{BenchmarkProfile, LeaseMark, LockStat, StageTiming};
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
    backend::{ComputeBackend, DemosaicAlgorithm, Developed, DeviceKernel, Output, Route},
    color::processing::PixelColor,
    image::{
        CfaImage, HalfRgbImage, Interpolation, Linear, Orientation, Plane, Rect, RgbImage, Size,
    },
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
    /// A copy of the input parked on the GPU, which the input plane claims.
    pub resident: Option<&'a vkraw_core::backend::Resident>,
    /// The orientation the output comes back in, half or f32; an identity
    /// orientation returns the planes as they are.
    pub orientation: Orientation,
    pub epilogue: Epilogue<'a>,
}
/// What a develop adds to a frame's demosaic: lateral CA correction of the
/// planes or of the mosaic, and a copy of the input parked on the GPU.
#[derive(Default)]
pub(crate) struct Extras<'a> {
    pub correction: Option<vkraw_core::lateral_ca::Correction>,
    pub mosaic: Option<lateral_ca::MosaicWarp>,
    pub resident: Option<&'a vkraw_core::backend::Resident>,
}
/// The colour epilogue: white balance and the output matrix, which for
/// half-float output also packs binary16; `unfused`, with every product
/// and sum rounded as on the host ([`output`]).
#[derive(Clone, Copy)]
pub(crate) enum Epilogue<'a> {
    None,
    Color {
        color: &'a PixelColor,
        half: bool,
        unfused: bool,
        /// Keep the coloured f32 planes on the GPU as a [`ResidentImage`]
        /// ([`Output::Gpu`]) instead of reading them back, when it fits.
        keep: bool,
    },
    /// The colour, then the movie conversion of `crop` of the frame turned
    /// to the tail's orientation ([`video`]), read back as Y'CbCr codes.
    Video {
        color: &'a PixelColor,
        unfused: bool,
        target: &'a vkraw_core::prores::encode::VideoTarget,
        crop: vkraw_core::image::Rect,
    },
}
/// A frame's demosaiced samples, copied out of its readback buffer, or kept
/// on the GPU.
pub(crate) enum Readout {
    Rgb(RgbImage<Interpolation>),
    Half(HalfRgbImage),
    Resident(ResidentImage),
    Video(vkraw_core::prores::encode::VideoPlanes),
}
impl Readout {
    fn rgb(self) -> RgbImage<Interpolation> {
        match self {
            Self::Rgb(rgb) => rgb,
            Self::Half(_) | Self::Resident(_) | Self::Video(_) => {
                unreachable!("f32 readback requested")
            }
        }
    }
    /// The develop's result, colour applied.
    fn developed(self) -> Result<Developed> {
        Ok(match self {
            Self::Half(half) => Developed::Half(half),
            Self::Video(planes) => Developed::Video(planes),
            Self::Rgb(rgb) => Developed::Rgb(RgbImage::from_planes(rgb.into_planes())?),
            Self::Resident(image) => Developed::Gpu(vkraw_core::backend::GpuImage {
                size: image.size(),
                bytes: image.bytes(),
                image: Arc::new(image),
            }),
        })
    }
}
pub(crate) type Mapped = Receiver<Result<(), wgpu::BufferAsyncError>>;
/// A frame's result, submitted with its device work: a download, which
/// [`Readback::finish`] waits for and copies out without holding the device
/// lock, or the frame kept on the GPU, ready as soon as it is submitted
/// (the queue runs a later use after it).
pub(crate) enum Readback {
    Download(Download),
    Resident(ResidentImage),
}
pub(crate) struct Download {
    buffer: wgpu::Buffer,
    download: u64,
    submission: wgpu::SubmissionIndex,
    mapped: Mapped,
    /// Packed binary16 planes after a flag word, rather than three f32 planes.
    packed: bool,
    /// Y'CbCr codes laid out so, rather than RGB.
    video: Option<video::Layout>,
    size: Size,
    /// The size of the output, in its orientation.
    output: Size,
    /// The bytes of one f32 plane.
    bytes: u64,
    mapping: Instant,
}

/// Device storage retained between executions, behind [`VulkanBackend`]'s
/// single lock.
pub(crate) struct DeviceState {
    /// Every GPU buffer kept between operations.
    pub arena: arena::Arena<wgpu::Device>,
    /// The lease of the frame being recorded, which the workspace helpers
    /// take buffers through. Its download keeps it until the copy ends.
    pub frame: Option<arena::Lease<wgpu::Buffer>>,
    /// The parked block the recording frame claimed and left as it found
    /// it, to park again under its tag when the frame's lease returns.
    pub repark: Option<(wgpu::Buffer, arena::Tag)>,
    /// The record of the frame being recorded, which the workspace helpers
    /// add to. The frame takes it back before it releases the lock.
    pub profile: Option<profile::Frame>,
}
/// The device state as seen by the holder of the device lock: kernels share
/// it through closures and each helper borrows it only for its own call.
pub(crate) type State = std::cell::RefCell<DeviceState>;
impl DeviceState {
    fn new(device: wgpu::Device) -> Self {
        Self {
            arena: arena::Arena::new(device),
            frame: None,
            repark: None,
            profile: None,
        }
    }
    fn retained(&self) -> usize {
        self.arena.retained()
    }
    /// Open a frame lease for kernels a test records outside an execution.
    #[cfg(test)]
    fn open_test_frame(&mut self) {
        let lease = self.arena.open("test", 0, usize::MAX);
        self.frame = Some(lease.expect("an empty budget fits"));
    }
}
/// The owner of demosaic frames' leases.
const DEMOSAIC: &str = "demosaic";
/// A frame's parameter uniforms (dimensions, CFA, transfer and output
/// blocks), beyond the planes its descriptor counts.
const PARAMETER_BYTES: usize = 256;

/// A GPU device with the limits and features vkraw's kernels need. The
/// window can create its device with [`SharedGpu::window_descriptor`] and
/// hand it to the backends, so developed frames can be drawn where they are.
#[derive(Clone, Debug)]
pub struct SharedGpu {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}
fn is_shareable(
    active_api: wgpu::Backend,
    backend: wgpu::Backend,
    device_type: wgpu::DeviceType,
) -> bool {
    backend == active_api
        && match device_type {
            wgpu::DeviceType::Cpu => false,
            wgpu::DeviceType::IntegratedGpu => backend == wgpu::Backend::Metal,
            _ => true,
        }
}
impl SharedGpu {
    /// The device to request on `adapter` so both the window and vkraw can
    /// use it: None unless `adapter` runs vkraw's kernels on the active
    /// backend, excluding `Cpu` adapters and non-Metal integrated adapters.
    /// Integrated Vulkan adapters and `Cpu` adapters keep separate devices so
    /// vkraw's own can enable wgpu's memory budget guard
    /// ([`wgpu::MemoryBudgetThresholds`]), which wgpu implements only for
    /// Vulkan and DX12.
    pub fn window_descriptor(adapter: &wgpu::Adapter) -> Option<wgpu::DeviceDescriptor<'static>> {
        let info = adapter.get_info();
        let shareable = api().is_ok_and(|api| is_shareable(api, info.backend, info.device_type));
        shareable
            .then(|| Self::descriptor(adapter, None).ok())
            .flatten()
    }
    /// The window's device, created with [`Self::window_descriptor`].
    pub fn from_window(adapter: wgpu::Adapter, device: wgpu::Device, queue: wgpu::Queue) -> Self {
        Self {
            adapter,
            device,
            queue,
        }
    }
    fn descriptor(
        adapter: &wgpu::Adapter,
        binding_limit: Option<u32>,
    ) -> Result<wgpu::DeviceDescriptor<'static>> {
        let mut limits = adapter.limits();
        if let Some(limit) = binding_limit {
            limits.max_storage_buffer_binding_size = limit;
        }
        ensure!(
            limits.max_storage_buffers_per_shader_stage >= 8,
            "GPU adapter needs eight storage bindings"
        );
        // Timestamps for calls that ask for GPU timing. Enabling the
        // features allocates nothing; only a timed call creates queries.
        // Not on Metal: with timestamps in wgpu 27, submissions there can hang
        // and results can come back zero.
        let timestamps = if adapter.get_info().backend == wgpu::Backend::Metal {
            wgpu::Features::empty()
        } else {
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
        };
        let required_features = adapter.features() & timestamps;
        Ok(wgpu::DeviceDescriptor {
            label: Some("vkraw"),
            required_limits: limits,
            required_features,
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        })
    }
    async fn request(binding_limit: Option<u32>) -> Result<Self> {
        let backends = wgpu::Backends::from(api()?);
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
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
            .with_context(|| format!("no {} adapter", api_name()))?;
        let info = adapter.get_info();
        // wgpu 27 rejects a creation if ANY eligible heap exceeds its budget.
        // On discrete cards that includes the small device-local BAR heap, even
        // when the allocation belongs to the large VRAM heap. wgpu implements
        // this guard only for Vulkan and DX12, so use it on non-Metal
        // integrated/software adapters; discrete and Metal unified-memory
        // admission use telemetry.
        if info.backend != wgpu::Backend::Metal
            && matches!(
                info.device_type,
                wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu
            )
        {
            let guarded = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends,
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
                .context("no guarded GPU adapter")?;
        }
        let (device, queue) = adapter
            .request_device(&Self::descriptor(&adapter, binding_limit)?)
            .await?;
        Ok(Self {
            adapter,
            device,
            queue,
        })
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
    video: OnceLock<video::Pipelines>,
    present: OnceLock<present::Pipelines>,
    /// Device bytes of the frames this backend kept on the GPU and that are
    /// still alive ([`ResidentImage`] releases its share when dropped).
    resident: Arc<AtomicUsize>,
    lateral_ca: OnceLock<lateral_ca::Pipelines>,
    lateral_ca_mosaic: OnceLock<lateral_ca::MosaicPipelines>,
    patch: OnceLock<resident::Pipelines>,
    axial_ca: OnceLock<axial_ca::Pipelines>,
    /// `braw_rs`'s transforms and reconstruction.
    braw: OnceLock<braw_rs::gpu::GpuPipelines>,
    /// The normalization of decoded planes.
    decoded: OnceLock<decoded::Pipelines>,
    /// `proresraw_rs`'s decode and the mosaic lookup.
    prores_raw: OnceLock<prores_raw::Pipelines>,
    /// The highlight tiles' mark and gather.
    sparse: OnceLock<sparse::Pipelines>,
    laplacian_pipelines: OnceLock<laplacian::Pipelines>,
    /// The same PCG for directional (X-Trans) hierarchies: 8 neighbor slots.
    laplacian_diagonal_pipelines: OnceLock<laplacian::Pipelines>,
    /// The one device lock: everything a device execution owns. Holding it
    /// serializes executions, so there is no lock order to get wrong.
    state: parking_lot::Mutex<State>,
    /// The operation holding `state` and since when, for a stalled waiter's
    /// report.
    holding: Mutex<Option<(&'static str, Instant)>>,
    /// How long a wait for `state` may take before it is reported as a
    /// stall: see [`Self::lock_state`].
    stall: Duration,
    /// Retained device bytes, mirrored from `state` whenever they change, so
    /// cache accounting never waits for a running execution.
    retained: AtomicUsize,
    /// The arena's ledger, mirrored with `retained` for display.
    ledger: Mutex<vkraw_core::gpu_status::GpuMemory>,
    adapter_name: String,
    /// The driver's name and version.
    driver: String,
    memory_policy: vkraw_core::memory::MemoryPolicy,
    memory: memory::DeviceMemory,
    /// The profile of the last demosaic that asked for timing, for the
    /// benchmark, which runs one at a time.
    last_profile: Mutex<Option<BenchmarkProfile>>,
    /// Waits for and holds of `state`, by holder.
    lock_stats: Mutex<Vec<LockStat>>,
    /// Runs the host work of operations that hold `state`: see
    /// [`Self::host`].
    host_pool: rayon::ThreadPool,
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
    /// A backend on `gpu`'s device, which the window may draw with too.
    pub fn with_shared(gpu: &SharedGpu) -> Result<Self> {
        pollster::block_on(Self::on_device(gpu.clone()))
    }
    async fn initialize(binding_limit: Option<u32>) -> Result<Self> {
        Self::on_device(SharedGpu::request(binding_limit).await?).await
    }
    async fn on_device(gpu: SharedGpu) -> Result<Self> {
        let SharedGpu {
            adapter,
            device,
            queue,
            ..
        } = gpu;
        let info = adapter.get_info();
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let layout = gpu::frame_layout(&device, "demosaic buffers", 5);
        let state = parking_lot::Mutex::new(State::new(DeviceState::new(device.clone())));
        let basic = OnceLock::new();
        let _ = basic.set(shader::BasicPipelines::new(&device, &layout));
        if let Some(e) = device.pop_error_scope().await {
            anyhow::bail!("{} shader initialization failed: {e}", api_name());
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
            video: OnceLock::new(),
            present: OnceLock::new(),
            resident: Arc::default(),
            lateral_ca: OnceLock::new(),
            lateral_ca_mosaic: OnceLock::new(),
            patch: OnceLock::new(),
            axial_ca: OnceLock::new(),
            braw: OnceLock::new(),
            decoded: OnceLock::new(),
            prores_raw: OnceLock::new(),
            sparse: OnceLock::new(),
            laplacian_pipelines: OnceLock::new(),
            laplacian_diagonal_pipelines: OnceLock::new(),
            state,
            holding: Mutex::new(None),
            stall: STALL,
            retained: AtomicUsize::new(0),
            ledger: Default::default(),
            memory: memory::DeviceMemory::new(&info),
            memory_policy: Default::default(),
            driver: format!("{} {}", info.driver, info.driver_info)
                .trim()
                .to_owned(),
            adapter_name: info.name,
            last_profile: Mutex::new(None),
            lock_stats: Mutex::new(Vec::new()),
            host_pool: rayon::ThreadPoolBuilder::new()
                .thread_name(|i| format!("vkraw-gpu-host-{i}"))
                .build()
                .context("GPU host thread pool")?,
            #[cfg(test)]
            hooks: Default::default(),
        })
    }
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }
    /// The profile of the last demosaic that asked for GPU timing
    /// ([`Route::timing`]): its stages' GPU times, its host intervals and
    /// the arena's ledger once it returned.
    pub fn last_benchmark_profile(&self) -> Option<BenchmarkProfile> {
        lock(&self.last_profile).clone()
    }
    /// `update` the record of the frame being recorded, if any.
    fn profile<T>(
        &self,
        state: &State,
        update: impl FnOnce(&mut profile::Frame) -> T,
    ) -> Option<T> {
        state.borrow_mut().profile.as_mut().map(update)
    }
    /// The record of the frame being recorded, when it asked for timing.
    fn timed<T>(&self, state: &State, update: impl FnOnce(&mut profile::Frame) -> T) -> Option<T> {
        self.profile(state, |frame| frame.timing.then(|| update(frame)))
            .flatten()
    }
    fn begin_profiled_encoder(&self, state: &State, encoder: &mut wgpu::CommandEncoder) {
        self.timed(state, |frame| {
            frame.profile.host_allocation_upload_ms = frame.start.elapsed().as_secs_f64() * 1000.;
            frame.encode = Some(Instant::now());
            frame.stamp(encoder, 0);
        });
    }
    fn profile_allocation_started(&self, state: &State) -> Option<Instant> {
        self.timed(state, |_| Instant::now())
    }
    fn profile_stage_started(
        &self,
        state: &State,
        encoder: &mut wgpu::CommandEncoder,
        name: impl FnOnce() -> String,
    ) -> Option<u32> {
        self.timed(state, |frame| frame.stage(encoder, name()))
            .flatten()
    }
    fn profile_stage_finished(
        &self,
        state: &State,
        encoder: &mut wgpu::CommandEncoder,
        end: Option<u32>,
    ) {
        if let Some(end) = end {
            self.profile(state, |frame| frame.stamp(encoder, end));
        }
    }
    fn record_profile_allocation(&self, state: &State, start: Option<Instant>) {
        if let Some(start) = start {
            let ms = start.elapsed().as_secs_f64() * 1000.;
            self.profile(state, |frame| {
                frame.profile.host_allocation_upload_ms += ms;
                if frame.encode.is_some() {
                    frame.encoded_allocation_ms += ms;
                }
            });
        }
    }
    /// A buffer of the recording frame's lease.
    fn workspace_buffer(
        &self,
        state: &State,
        label: &'static str,
        bytes: u64,
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        let mut held = state.borrow_mut();
        let DeviceState { arena, frame, .. } = &mut *held;
        // Invariant: the workspace helpers run only inside `execute`, which
        // opens the frame's lease before recording, or inside a test frame
        // (`open_test_frame`).
        let lease = frame.as_mut().expect("no frame lease is open");
        arena.buffer(lease, label, bytes, usage)
    }
    fn workspace_upload(
        &self,
        state: &State,
        label: &'static str,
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
    /// A buffer of the recording frame's lease holding the plane `data`,
    /// uploaded through a staging block of the same lease.
    fn upload_plane(
        &self,
        state: &State,
        label: &'static str,
        data: &[u8],
        usage: wgpu::BufferUsages,
    ) -> Result<wgpu::Buffer> {
        let buffer = self.workspace_buffer(
            state,
            label,
            data.len() as u64,
            usage | wgpu::BufferUsages::COPY_DST,
        );
        self.upload_into(state, &buffer, data)?;
        Ok(buffer)
    }
    /// Upload the plane `data` into `buffer` through a staging block of the
    /// recording frame's lease.
    fn upload_into(&self, state: &State, buffer: &wgpu::Buffer, data: &[u8]) -> Result<()> {
        let start = Instant::now();
        let bytes = data.len() as u64;
        let mut block =
            staging::Block::new(self.workspace_buffer(state, "staging", bytes, staging::USAGE));
        self.upload(
            &mut block,
            &[staging::Write {
                buffer,
                offset: 0,
                data,
            }],
        )?;
        self.profile(state, |frame| frame.uploaded(start, data.len()));
        Ok(())
    }
    /// A bind group of the recording frame's lease, binding `i` to
    /// `bindings[i]`.
    fn workspace_group(
        &self,
        state: &State,
        layout: &wgpu::BindGroupLayout,
        label: &str,
        bindings: &[wgpu::BufferBinding<'_>],
    ) -> wgpu::BindGroup {
        let mut held = state.borrow_mut();
        // Invariant: as for `workspace_buffer`.
        let lease = held.frame.as_mut().expect("no frame lease is open");
        lease.group(&self.device, layout, label, bindings)
    }
    /// The device lock for `holder`. A panicked holder releases it: a
    /// discarded or partly built workspace is safe to reuse or rebuild. The
    /// wait and the hold are added to [`Self::lock_stats`] on release.
    ///
    /// The lock is not reentrant, and rayon work under it can deadlock: a
    /// thread waiting in a rayon join runs other jobs of its pool meanwhile,
    /// and one may be another frame's develop, which waits for the lock its
    /// own thread, or a thread it helps, holds (see [`Self::host`]).
    ///
    /// # Panics
    ///
    /// When this thread already holds the lock, instead of hanging. A wait
    /// longer than the stall limit (a deadlock across threads, or a holder
    /// stuck) names the holder: debug and test builds panic, release builds
    /// print it once and keep waiting.
    fn lock_state(&self, holder: &'static str) -> Held<'_> {
        let id = &self.state as *const parking_lot::Mutex<State> as usize;
        HELD.with_borrow(|held| {
            assert!(
                !held.contains(&id),
                "the GPU lock was taken again by the thread that holds it ({holder})"
            );
        });
        let asked = Instant::now();
        #[cfg(test)]
        self.hooks.asking();
        let guard = match self.state.try_lock_for(self.stall) {
            Some(guard) => guard,
            None => {
                self.stalled(holder, asked);
                self.state.lock()
            }
        };
        HELD.with_borrow_mut(|held| held.push(id));
        *lock(&self.holding) = Some((holder, Instant::now()));
        Held {
            guard,
            id,
            stats: &self.lock_stats,
            holding: &self.holding,
            holder,
            asked,
            acquired: Instant::now(),
        }
    }
    /// Report `waiter`'s wait for the GPU lock, asked for at `asked`, as a
    /// stall: a panic in debug and test builds (a release test run must not
    /// hang on the deadlock its stall test sets up), a line on stderr in
    /// release builds.
    fn stalled(&self, waiter: &'static str, asked: Instant) {
        let holder = match *lock(&self.holding) {
            Some((holder, since)) => format!("{holder}, held for {:.1?}", since.elapsed()),
            None => "nobody".into(),
        };
        let message = format!(
            "{waiter} has waited {:.1?} for the GPU lock (holder: {holder}); a deadlock if \
             the holder runs rayon work on a pool that runs develops",
            asked.elapsed()
        );
        if cfg!(any(debug_assertions, test)) {
            panic!("{message}");
        }
        eprintln!("vkraw: {message}");
    }
    /// Run `work`, host computation of an operation that holds the GPU lock,
    /// on the backend's own thread pool, entered from a new thread outside
    /// every pool.
    ///
    /// Rayon work run from the lock holder's own thread could deadlock. A
    /// thread waiting in a rayon join runs other jobs of its pool meanwhile,
    /// and a pool worker that helps with the work can do the same. Such a job
    /// may be another frame's develop, which then waits for the lock forever:
    /// on the holder's own thread, or on a worker the holder waits for. Here
    /// the holder waits in a plain thread join, and only lock holders, one
    /// at a time, give work to the pool, so no job there takes the lock.
    fn host<T: Send>(&self, work: impl FnOnce() -> T + Send) -> T {
        std::thread::scope(|scope| {
            scope
                .spawn(|| self.host_pool.install(work))
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        })
    }
    /// Block until the device has finished `submission`, then run the map
    /// callbacks that became ready.
    ///
    /// The wait is taken in slices of [`WAIT_SLICE`]. wgpu holds its device
    /// locks for as long as a poll blocks, and every `Queue::submit` on the
    /// device needs them, so one long wait would hold up each submission of
    /// the other threads until this one's work is done: with a shared
    /// device, the window's every repaint. Between slices the locks are
    /// free, and a waiting submission goes first.
    pub(crate) fn wait(&self, submission: wgpu::SubmissionIndex) -> Result<()> {
        let started = Instant::now();
        loop {
            match self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(submission.clone()),
                timeout: Some(WAIT_SLICE),
            }) {
                Ok(_) => return Ok(()),
                Err(wgpu::PollError::Timeout) => ensure!(
                    started.elapsed() < WAIT_LIMIT,
                    "the GPU did not finish a submission within {WAIT_LIMIT:?}"
                ),
                Err(error) => return Err(error.into()),
            }
        }
    }
    /// Each holder's waits for and holds of the GPU lock since the backend
    /// was created, in order of first acquisition.
    pub fn lock_stats(&self) -> Vec<LockStat> {
        lock(&self.lock_stats).clone()
    }
    /// Mirror the retained bytes for lock-free cache accounting, and the
    /// ledger for display.
    fn publish(&self, state: &State) {
        let held = state.borrow();
        self.retained.store(held.retained(), Ordering::Relaxed);
        let report = held.arena.report();
        drop(held);
        *lock(&self.ledger) = vkraw_core::gpu_status::GpuMemory {
            limit: 0,
            in_use: report.leased,
            free: report
                .free
                .iter()
                .map(|entry| vkraw_core::gpu_status::FreeBlock {
                    owner: entry.owner,
                    bytes: entry.bytes,
                    parked_frame: entry.frame,
                })
                .collect(),
            owners: report
                .marks
                .iter()
                .map(|&(owner, mark)| vkraw_core::gpu_status::OwnerUse {
                    owner,
                    declared: mark.declared,
                    used: mark.used,
                })
                .collect(),
        };
    }
    /// A lease for `owner`, which declares `budget` bytes, once the arena's
    /// free blocks, the longest released first, leave it room within the
    /// GPU memory limit.
    fn open_lease(
        &self,
        state: &State,
        owner: &'static str,
        budget: u64,
    ) -> Result<arena::Lease<wgpu::Buffer>> {
        let before = state.borrow().retained();
        let limit = self.memory_limit(before, false);
        let lease = state.borrow_mut().arena.open(owner, budget, limit);
        if state.borrow().retained() != before {
            self.publish(state);
            // Completed submissions can leave resource destruction deferred.
            let _ = self.device.poll(wgpu::PollType::Poll);
        }
        Ok(lease?)
    }
    fn discard_workspace(&self, state: &State) {
        state.borrow_mut().arena.discard();
        self.publish(state);
        // Completed submissions can leave resource destruction deferred.
        let _ = self.device.poll(wgpu::PollType::Poll);
    }
    /// Take a fresh device memory sample, so the next plan sees the free
    /// memory measured now rather than a cached reading.
    fn refresh_memory(&self) {
        let _ = self.memory_limit(self.retained_bytes(), true);
    }
    fn retained_bytes(&self) -> usize {
        self.retained.load(Ordering::Relaxed)
    }
    /// The device bytes this backend may hold, with `retained` held now. A
    /// fixed policy also covers the frames kept on the GPU; an automatic one
    /// reads free memory, where they already show.
    fn memory_limit(&self, retained: usize, refresh: bool) -> usize {
        let limit = self.memory.limit(self.memory_policy, retained, refresh);
        match self.memory_policy {
            vkraw_core::memory::MemoryPolicy::Fixed(_) => {
                limit.saturating_sub(self.resident.load(Ordering::Relaxed))
            }
            vkraw_core::memory::MemoryPolicy::Auto => limit,
        }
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
        extras: Extras<'_>,
        route: &mut Route,
    ) -> Result<Readout> {
        let Extras {
            correction,
            mosaic,
            resident,
        } = extras;
        let guard = self.lock_state(DEMOSAIC);
        let state: &State = &guard;
        let mut frame = profile::Frame::new(self, route.timing, profile::QUERY_CAPACITY);
        frame.lock_wait(guard.wait());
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
        let required = device_working_bytes(size, algorithm)?
            .checked_add(match lateral {
                Some(_) => lateral_ca::device_bytes(size, post.is_some())
                    .context("GPU workspace overflow")?,
                None => 0,
            })
            .and_then(|bytes| match mosaic {
                Some(_) => bytes.checked_add(lateral_ca::mosaic_device_bytes(size)?),
                None => Some(bytes),
            })
            .and_then(|bytes| bytes.checked_add(resident::patch_bytes(resident, size.pixels())))
            .and_then(|bytes| match epilogue {
                Epilogue::Video { target, crop, .. } => {
                    bytes.checked_add(usize::try_from(video::extra_bytes(target, crop)).ok()?)
                }
                _ => Some(bytes),
            })
            .context("GPU workspace overflow")?;
        let lease = self.open_lease(state, DEMOSAIC, required as u64)?;
        frame.profile.processed_pixels = size.pixels();
        {
            let mut held = state.borrow_mut();
            held.frame = Some(lease);
            held.profile = Some(frame);
        }
        self.publish(state);
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let operation = (|| -> Result<Readback> {
            let transfer = curve.map(|curve| self.transfer_frame(state, curve, size));
            let tail = Tail {
                transfer: transfer.as_ref(),
                post,
                lateral,
                mosaic: mosaic.as_ref(),
                resident,
                orientation: Orientation::IDENTITY,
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
            // The planes are allocated for the mosaic's size; a downsampling
            // algorithm fills their first `output` pixels, and everything
            // after the demosaic works at that size.
            let scale = algorithm.descriptor().downsample;
            ensure!(
                scale == 1 || !algorithm.descriptor().linear || curve.is_none(),
                "a scene-linear downsampling algorithm cannot run through a transfer"
            );
            let output = Size::new(size.width.div_ceil(scale), size.height.div_ceil(scale))?;
            let output_bytes = self.validate_size(output)?;
            let input_buffer = self.input_plane(
                state,
                "Bayer",
                input.samples(),
                wgpu::BufferUsages::STORAGE,
                tail.resident,
            )?;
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
            self.begin_profiled_encoder(state, &mut encoder);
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
                    } else if kernel(algorithm) == Some(DeviceKernel::Mhc) {
                        &basic.mhc
                    } else if kernel(algorithm) == Some(DeviceKernel::Half) {
                        &basic.half
                    } else if kernel(algorithm) == Some(DeviceKernel::HalfCd) {
                        &basic.halfcd
                    } else {
                        &basic.gdwi
                    }
                };
            for pipeline in pipelines {
                let groups = gpu::tiles(output.width, output.height);
                gpu::dispatch(&mut encoder, "demosaic", pipeline, &bindings, &[], groups);
            }
            let output_transfer = curve
                .filter(|_| output != size)
                .map(|curve| self.transfer_frame(state, curve, output));
            self.read_rgb(
                state,
                encoder,
                [&planes[3], &planes[0], &planes[4]],
                output,
                output_bytes,
                Tail {
                    transfer: output_transfer.as_ref().or(tail.transfer),
                    ..tail
                },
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
        let lease = state.borrow_mut().frame.take();
        let repark = state.borrow_mut().repark.take();
        // Invariant: put in place above, before the operation.
        let mut frame = state
            .borrow_mut()
            .profile
            .take()
            .expect("the frame's record is in place");
        let (readback, lease) = match (submitted, lease) {
            (Ok(readback), Some(lease)) => (readback, lease),
            (submitted, lease) => {
                if let Some(lease) = &lease {
                    self.finish_profile(state, lease.counts(), frame);
                }
                drop(lease);
                self.discard_workspace(state);
                return Err(submitted
                    .err()
                    .unwrap_or_else(|| anyhow::anyhow!("GPU frame lease missing")));
            }
        };
        // Wait for the download and copy it out without the device lock, so
        // another frame can record and submit meanwhile into a lease of its
        // own. This frame keeps its lease until then. Map and device-loss
        // errors arrive through this frame's own map and poll, so they stay
        // this frame's.
        self.publish(state);
        drop(guard);
        #[cfg(test)]
        self.hooks.submitted();
        let output = readback.finish(self, &mut frame);
        #[cfg(test)]
        let output = output.and_then(|output| self.hooks.fault().map(|()| output));
        let counts = lease.counts();
        let guard = self.lock_state("demosaic return");
        frame.lock_wait(guard.wait());
        let state: &State = &guard;
        // A lease opened before a discard is dropped on return.
        if keeps_buffers(&output) {
            // A complete develop leaves a claimed parked block as it found
            // it: park it again for the next develop of the same frame.
            let park = repark
                .as_ref()
                .filter(|_| output.is_ok())
                .map(|(buffer, tag)| (buffer, *tag));
            self.restore_lease(state, lease, park);
            self.publish(state);
        } else {
            drop(lease);
            self.discard_workspace(state);
        }
        if output.is_ok() {
            route.gpu = Some(frame.detail());
        }
        self.finish_profile(state, counts, frame);
        output
    }
    /// Return a lease after a complete run, and hold what it requested
    /// against what it declared: more fails the crate's tests; less than
    /// half is reported in them. With `park`, the block of
    /// its buffer keeps its contents under its tag; returns whether it does.
    fn restore_lease(
        &self,
        state: &State,
        lease: arena::Lease<wgpu::Buffer>,
        park: Option<(&wgpu::Buffer, arena::Tag)>,
    ) -> bool {
        let owner = lease.owner();
        let mut held = state.borrow_mut();
        let (arena::Mark { declared, used }, parked) = match park {
            Some((buffer, tag)) => held.arena.park(lease, buffer, tag),
            None => (held.arena.restore(lease), false),
        };
        drop(held);
        #[cfg(test)]
        assert!(
            used <= declared,
            "GPU lease {owner} requested {used} bytes, more than the {declared} it declared"
        );
        if cfg!(test) {
            if used > declared {
                eprintln!(
                    "warning: GPU lease {owner} requested {used} bytes, more than the {declared} it declared"
                );
            } else if used < declared / 2 {
                eprintln!("GPU lease {owner} requested {used} of the {declared} bytes it declared");
            }
        }
        parked
    }
    /// Publish a timed frame's profile, with its lease's `counts` (it
    /// reused its workspace when it allocated no buffer) and the arena's
    /// ledger, for [`Self::last_benchmark_profile`].
    fn finish_profile(&self, state: &State, counts: arena::Counts, mut frame: profile::Frame) {
        if frame.timing {
            let report = state.borrow().arena.report();
            let profile = &mut frame.profile;
            profile.total_ms = frame.start.elapsed().as_secs_f64() * 1000.;
            profile.workspace_reused = counts.allocations == 0;
            profile.allocations = counts.allocations;
            profile.reuses = counts.reuses;
            profile.claims = counts.claims;
            profile.cached_bytes = counts.held;
            profile.free_bytes = report.free.iter().map(|entry| entry.bytes as usize).sum();
            profile.leased_bytes = report.leased;
            profile.leases = report
                .marks
                .iter()
                .map(|&(owner, mark)| LeaseMark {
                    owner,
                    declared: mark.declared,
                    used: mark.used,
                })
                .collect();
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
        // A frame kept on the GPU is coloured in place, then packed into its
        // textures; nothing is read back and nothing waits for the device.
        if let Epilogue::Color {
            color,
            half: false,
            unfused,
            keep: true,
        } = tail.epilogue
            && self.can_keep(tail.orientation.output_size(size))
        {
            self.dispatch_color(state, &mut encoder, planes, size, color, unfused)?;
            let mut image =
                self.dispatch_present(state, &mut encoder, planes, size, tail.orientation)?;
            image.charge(&self.resident);
            self.queue.submit([encoder.finish()]);
            return Ok(Readback::Resident(image));
        }
        let packed = match tail.epilogue {
            Epilogue::Color {
                color,
                half: true,
                unfused,
                ..
            } => Some(self.dispatch_half(
                state,
                &mut encoder,
                planes,
                size,
                color,
                tail.orientation,
                unfused,
            )?),
            Epilogue::Color {
                color,
                half: false,
                unfused,
                ..
            } => {
                self.dispatch_color(state, &mut encoder, planes, size, color, unfused)?;
                None
            }
            Epilogue::Video { .. } | Epilogue::None => None,
        };
        let video = match tail.epilogue {
            Epilogue::Video {
                color,
                unfused,
                target,
                crop,
            } => Some(self.dispatch_video(
                state,
                &mut encoder,
                planes,
                size,
                color,
                tail.orientation,
                unfused,
                target,
                crop,
            )?),
            _ => None,
        };
        // F32 output in another orientation reads back the turned planes.
        let turned = match (&packed, tail.orientation) {
            _ if video.is_some() => None,
            (None, orientation) if orientation != Orientation::IDENTITY => {
                Some(self.dispatch_orient(state, &mut encoder, planes, size, orientation)?)
            }
            _ => None,
        };
        let bytes = if turned.is_some() {
            size.pixels() as u64 * 4
        } else {
            bytes
        };
        // Half output downloads its packed planes instead of three f32 planes,
        // video output its codes.
        let download = match (&packed, &video) {
            (_, Some((_, layout))) => layout.bytes(),
            (Some(_), None) => output::packed_bytes(size),
            (None, None) => bytes * 3,
        };
        let allocation = Instant::now();
        let readback = &self.workspace_buffer(
            state,
            "RGB readback",
            download,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let allocation_ms = allocation.elapsed().as_secs_f64() * 1000.;
        self.timed(state, |frame| {
            frame.profile.host_allocation_upload_ms += allocation_ms;
            frame.stamp(&mut encoder, 1);
            frame.stamp(&mut encoder, 2);
        });
        if let Some((codes, _)) = &video {
            encoder.copy_buffer_to_buffer(codes, 0, readback, 0, download);
        } else if let Some(packed) = &packed {
            encoder.copy_buffer_to_buffer(packed, 0, readback, 0, download);
        } else if let Some(turned) = &turned {
            // Past the flags word, which the turn leaves unused.
            encoder.copy_buffer_to_buffer(turned, 4, readback, 0, download);
        } else {
            for (i, p) in planes.into_iter().enumerate() {
                encoder.copy_buffer_to_buffer(p, 0, readback, bytes * i as u64, bytes);
            }
        }
        self.profile(state, |frame| {
            frame.stamp(&mut encoder, 3);
            if let Some(timestamps) = &frame.timestamps {
                timestamps.resolve(&mut encoder, frame.query_count());
            }
        });
        let submission = self.queue.submit([encoder.finish()]);
        let mapping = Instant::now();
        self.timed(state, |frame| {
            frame.profile.host_encode_submit_ms = frame
                .encode
                .map_or(0., |start| start.elapsed().as_secs_f64() * 1000.)
                - allocation_ms
                - frame.encoded_allocation_ms;
            if let Some(timestamps) = &mut frame.timestamps {
                timestamps.map();
            }
        });
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        readback
            .slice(..download)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        Ok(Readback::Download(Download {
            buffer: readback.clone(),
            download,
            submission,
            mapped: rx,
            packed: packed.is_some(),
            video: video.map(|(_, layout)| layout),
            size,
            output: tail.orientation.output_size(size),
            bytes,
            mapping,
        }))
    }
    /// Whether a frame of `size` (output orientation) can be kept on the
    /// GPU: it fits one texture of this device, and its levels fit the
    /// device memory left beside this backend's workspace. Otherwise it is
    /// read back, as without a shared device.
    fn can_keep(&self, size: Size) -> bool {
        let retained = self.retained_bytes();
        size.width.max(size.height) <= self.limits.max_texture_dimension_2d as usize
            && present::resident_bytes(size)
                <= self.memory_limit(retained, false).saturating_sub(retained)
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
        output: Output,
        correction: Option<vkraw_core::lateral_ca::Correction>,
        mosaic: Option<&MosaicCorrection>,
        resident: Option<&vkraw_core::backend::Resident>,
        route: &mut Route,
    ) -> Result<Option<Developed>> {
        if !self.supports_transfer(algorithm, curve)
            || input.pattern.kind() != algorithm.descriptor().cfa
        {
            return Ok(None);
        }
        self.validate_frame(input.size(), algorithm)?;
        let limits = &self.limits;
        let program = curve
            .builtin()
            .filter(|curve| *curve != vkraw_core::transfer::BuiltinTransfer::Linear);
        let scale = algorithm.descriptor().downsample;
        let produced = Size::new(
            input.size().width.div_ceil(scale),
            input.size().height.div_ceil(scale),
        )?;
        // Packed half planes are bound as one buffer; beyond the binding
        // limit, round on the host instead.
        let half = output.half_fallback()
            && output::packed_bytes(produced)
                <= u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let epilogue = match &output {
            Output::Video(vkraw_core::backend::VideoOutput { target, crop })
                if video::fits(target, crop.unwrap_or(Rect::full(produced)), limits) =>
            {
                Epilogue::Video {
                    color,
                    unfused: false,
                    target,
                    crop: crop.unwrap_or(Rect::full(produced)),
                }
            }
            _ => Epilogue::Color {
                color,
                half,
                unfused: false,
                keep: output == Output::Gpu,
            },
        };
        let mosaic = mosaic
            .map(|mosaic| lateral_ca::MosaicWarp::new(mosaic, input))
            .transpose()?;
        let extras = Extras {
            correction,
            mosaic,
            resident,
        };
        Ok(Some(
            self.execute(algorithm, input, program, epilogue, extras, route)?
                .developed()?,
        ))
    }
}
impl Readback {
    /// Wait for the submitted download and copy it out of mapped memory.
    /// Needs no device lock: the buffer belongs to this frame's lease,
    /// which no other execution records into.
    fn finish(self, backend: &VulkanBackend, frame: &mut profile::Frame) -> Result<Readout> {
        let download = match self {
            Self::Download(download) => download,
            Self::Resident(image) => return Ok(Readout::Resident(image)),
        };
        let Download {
            buffer: readback,
            download,
            submission,
            mapped: rx,
            packed,
            video,
            size,
            output,
            bytes,
            mapping,
        } = download;
        backend.wait(submission)?;
        rx.recv_timeout(Duration::from_secs(1))??;
        frame.profile.mapping_wait_ms = mapping.elapsed().as_secs_f64() * 1000.;
        if let Some(ticks) = frame.timestamps.as_mut().and_then(|t| t.read(backend)) {
            frame.profile.gpu_execution_ms = Some(ticks.span(0, 1));
            for (i, stage) in frame.profile.stages.iter_mut().enumerate() {
                stage.gpu_ms = Some(ticks.span(4 + 2 * i, 5 + 2 * i));
            }
            if frame.timestamps.as_ref().is_some_and(|t| t.inside_encoders) {
                frame.profile.gpu_copies_ms = Some(ticks.span(2, 3));
            }
        }
        let copying = Instant::now();
        let mapped = readback.slice(..download).get_mapped_range();
        if let Some(layout) = video {
            let (flags, planes) = layout.copy_out(&mapped);
            drop(mapped);
            readback.unmap();
            frame.profile.host_copy_ms = copying.elapsed().as_secs_f64() * 1000.;
            if flags & video::NONFINITE != 0 {
                return Err(FrameError("processing produced nonfinite RGB".into()).into());
            }
            return Ok(Readout::Video(planes));
        }
        if packed {
            let flags = u32::from_le_bytes(mapped[..4].try_into().unwrap());
            let words = output::words(size) as usize;
            let half: [Vec<u16>; 3] = std::array::from_fn(|c| {
                let start = 4 + c * words * 4;
                readback::copy_half_plane(&mapped[start..start + size.pixels() * 2])
            });
            drop(mapped);
            readback.unmap();
            frame.profile.host_copy_ms = copying.elapsed().as_secs_f64() * 1000.;
            if flags & output::NONFINITE != 0 {
                return Err(FrameError("processing produced nonfinite RGB".into()).into());
            }
            if flags & output::OUT_OF_RANGE != 0 {
                return Err(SampleRangeError.into());
            }
            return Ok(Readout::Half(HalfRgbImage::new(output, half)?));
        }
        let output: Result<Vec<_>> = mapped
            .par_chunks_exact(bytes as usize)
            .map(|plane| {
                let (samples, finite) = readback::copy_plane(plane);
                // The message of `RgbImage::ensure_finite`.
                if !finite {
                    return Err(FrameError("processing produced nonfinite RGB".into()).into());
                }
                Plane::new(output, samples)
            })
            .collect();
        drop(mapped);
        readback.unmap();
        frame.profile.host_copy_ms = copying.elapsed().as_secs_f64() * 1000.;
        let image = RgbImage::from_planes(
            output?
                .try_into()
                .map_err(|_| anyhow::anyhow!("GPU plane count mismatch"))?,
        )?;
        Ok(Readout::Rgb(image))
    }
}
impl ComputeBackend for VulkanBackend {
    fn try_axial_ca_mosaic(
        &self,
        mosaic: &CfaImage<Linear>,
        clipping: [f32; 3],
        settings: &vkraw_core::axial_ca::Settings,
        route: &mut Route,
    ) -> Result<Option<(Plane, Option<vkraw_core::backend::Resident>)>> {
        let corrected = self.gpu_axial_ca_mosaic(mosaic, clipping, settings, route);
        on_gpu(corrected, route)
    }
    fn axial_ca_bytes(
        &self,
        size: Size,
        settings: &vkraw_core::axial_ca::Settings,
    ) -> Option<usize> {
        self.gpu_axial_ca_bytes(size, settings)
    }
    fn try_develop_braw(
        &self,
        sample: &[u8],
        params: &braw_rs::reconstruct::CameraParams,
        crop: braw_rs::reconstruct::Rect,
        route: &mut Route,
    ) -> Result<Option<vkraw_core::backend::DecoderPlanes>> {
        let planes = self.gpu_develop_braw(sample, params, crop, route);
        on_gpu(planes, route)
    }
    fn develops_deferred(&self) -> bool {
        true
    }
    fn develops_sparse(&self) -> bool {
        true
    }
    fn try_park_mosaic(
        &self,
        job: vkraw_core::backend::MosaicJob<'_>,
        sampling: Option<&vkraw_core::backend::ClipSampling>,
        route: &mut Route,
    ) -> Result<Option<vkraw_core::backend::ParkedMosaic>> {
        let vkraw_core::backend::MosaicJob::ProResRaw {
            packet,
            header,
            table,
            size,
            orientation,
        } = job;
        let parked =
            self.gpu_park_prores_raw(packet, header, table, (size, orientation), sampling, route);
        on_gpu(parked, route)
    }
    fn try_gather_tiles(
        &self,
        resident: &vkraw_core::backend::Resident,
        tiles: &vkraw_core::backend::HotTiles,
        route: &mut Route,
    ) -> Result<Option<Plane>> {
        let gathered = self.gpu_gather_tiles(resident, tiles, route);
        on_gpu(gathered, route)
    }
    fn try_decode_mosaic(
        &self,
        job: vkraw_core::backend::MosaicJob<'_>,
        route: &mut Route,
    ) -> Result<Option<vkraw_core::backend::DecodedMosaic>> {
        let vkraw_core::backend::MosaicJob::ProResRaw {
            packet,
            header,
            table,
            size,
            orientation,
        } = job;
        let decoded = self.gpu_decode_prores_raw(packet, header, table, size, orientation, route);
        on_gpu(decoded, route)
    }
    fn try_develop_deferred(
        &self,
        job: &vkraw_core::backend::DecodeJob,
        orientation: Orientation,
        color: &PixelColor,
        output: Output,
        correction: Option<vkraw_core::lateral_ca::Correction>,
        post: Option<vkraw_core::postfilter::RgbPostFilter>,
        route: &mut Route,
    ) -> Result<Option<vkraw_core::backend::GpuDeveloped>> {
        let Some(post) = decoded::device_post(post) else {
            return Ok(None);
        };
        let develop = decoded::Develop {
            orientation,
            color,
            output,
            correction,
            post,
        };
        let developed = self.gpu_develop_deferred(job, develop, route);
        on_gpu(developed, route)
    }
    fn develops_sparse_rgb(&self) -> bool {
        true
    }
    fn try_park_rgb(
        &self,
        job: &vkraw_core::backend::DecodeJob,
        orientation: Orientation,
        route: &mut Route,
    ) -> Result<Option<vkraw_core::backend::ParkedRgb>> {
        let parked = self.gpu_park_rgb(job, orientation, route);
        on_gpu(parked, route)
    }
    fn try_gather_rgb_tiles(
        &self,
        resident: &vkraw_core::backend::Resident,
        tiles: &vkraw_core::backend::RgbHotTiles,
        route: &mut Route,
    ) -> Result<Option<RgbImage<Linear>>> {
        let gathered = self.gpu_gather_rgb_tiles(resident, tiles, route);
        on_gpu(gathered, route)
    }
    fn try_develop_parked_rgb(
        &self,
        resident: &vkraw_core::backend::Resident,
        image: &RgbImage<Linear>,
        color: &PixelColor,
        output: Output,
        correction: Option<vkraw_core::lateral_ca::Correction>,
        post: Option<vkraw_core::postfilter::RgbPostFilter>,
        route: &mut Route,
    ) -> Result<Option<vkraw_core::backend::GpuDeveloped>> {
        let Some(post) = decoded::device_post(post) else {
            return Ok(None);
        };
        let develop = decoded::Develop {
            orientation: Orientation::IDENTITY,
            color,
            output,
            correction,
            post,
        };
        let developed = self.gpu_develop_parked_rgb(resident, image, develop, route);
        on_gpu(developed, route)
    }
    fn solve_laplacian(
        &self,
        system: &vkraw_core::laplacian::Hierarchy,
        budget: vkraw_core::laplacian::Budget,
        route: &mut Route,
    ) -> Result<Vec<f32>> {
        let ratios = self.laplacian_solve(system, budget, route)?;
        route.ran_on_gpu();
        Ok(ratios)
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
        route: &mut Route,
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
            .execute(
                algorithm,
                input,
                program,
                Epilogue::None,
                Extras::default(),
                route,
            )?
            .rgb();
        route.ran_on_gpu();
        Ok(Some(RgbImage::from_planes(output.into_planes())?))
    }
    fn try_develop(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
        color: &PixelColor,
        output: Output,
    ) -> Result<Option<Developed>> {
        self.develop(
            algorithm,
            input,
            curve,
            color,
            output,
            None,
            None,
            None,
            &mut Route::default(),
        )
    }
    fn try_develop_resident(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
        color: &PixelColor,
        output: Output,
        resident: Option<&vkraw_core::backend::Resident>,
        route: &mut Route,
    ) -> Result<Option<Developed>> {
        let developed = self.develop(
            algorithm, input, curve, color, output, None, None, resident, route,
        );
        on_gpu(developed, route)
    }
    fn try_develop_lateral_ca(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
        color: &PixelColor,
        output: Output,
        correction: vkraw_core::lateral_ca::Correction,
        route: &mut Route,
    ) -> Result<Option<Developed>> {
        if self
            .lateral_ca_bytes(input.size(), algorithm, curve)
            .is_none()
        {
            return Ok(None);
        }
        let developed = self.develop(
            algorithm,
            input,
            curve,
            color,
            output,
            Some(correction),
            None,
            None,
            route,
        );
        on_gpu(developed, route)
    }
    /// The whole frame, the mosaic corrected at the front of its submit.
    fn try_develop_mosaic_lateral_ca(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
        color: &PixelColor,
        output: Output,
        correction: &MosaicCorrection,
        route: &mut Route,
    ) -> Result<Option<Developed>> {
        if input.pattern.bayer().is_none()
            || self
                .mosaic_lateral_ca_bytes(input.size(), algorithm, curve)
                .is_none()
        {
            return Ok(None);
        }
        let developed = self.develop(
            algorithm,
            input,
            curve,
            color,
            output,
            None,
            Some(correction),
            None,
            route,
        );
        on_gpu(developed, route)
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
        let limit = self.memory_limit(self.retained_bytes(), false);
        device_working_bytes(size, algorithm)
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
    /// The adapter and the ledger of the last operation, with the memory
    /// limit now; never waits for the GPU lock.
    fn gpu_status(&self) -> Option<vkraw_core::gpu_status::GpuStatus> {
        let mut memory = lock(&self.ledger).clone();
        memory.limit = self.memory_limit(self.retained_bytes(), false);
        Some(vkraw_core::gpu_status::GpuStatus {
            name: self.adapter_name.clone(),
            driver: self.driver.clone(),
            disabled: None,
            fallbacks: 0,
            memory,
        })
    }
    fn name(&self) -> &'static str {
        "gpu"
    }
    /// The algorithms with a device kernel, each for its own CFA kind.
    fn supports(&self, algorithm: &dyn DemosaicAlgorithm) -> bool {
        kernel(algorithm).is_some()
    }
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
        frame_working_bytes(size, algorithm)
    }

    fn resources(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
    ) -> Result<vkraw_core::backend::ResourceEstimate> {
        let device_bytes = device_working_bytes(size, algorithm)?;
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
    fn develop_lanes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> usize {
        let limit = self.memory_limit(self.retained_bytes(), false);
        let overlaps = self.supports(algorithm)
            && self.validate_algorithm_size(size, algorithm).is_ok()
            && device_working_bytes(size, algorithm)
                .is_ok_and(|bytes| bytes.checked_mul(2).is_some_and(|both| both <= limit));
        if overlaps { 2 } else { 1 }
    }
    /// Two when two of the job's GPU budgets fit: `run_deferred` waits for
    /// and copies one frame's download without the GPU lock while the next
    /// records.
    fn deferred_lanes(
        &self,
        job: &vkraw_core::backend::DecodeJob,
        size: Size,
        lateral: bool,
        post: bool,
        parked: bool,
    ) -> usize {
        let limit = self.memory_limit(self.retained_bytes(), false);
        // A parked frame's block stays while the other lane works.
        let block = match parked {
            true => output::oriented_bytes(size),
            false => 0,
        };
        let both = self
            .deferred_budget(job, size, lateral, post)
            .and_then(|bytes| bytes.checked_add(block))
            .and_then(|bytes| usize::try_from(bytes.checked_mul(2)?).ok());
        if both.is_some_and(|both| both <= limit) {
            2
        } else {
            1
        }
    }
    /// Evict free blocks, the longest released first, until the retained
    /// bytes fit `limit` beside a frame of `size`'s host buffers: the most
    /// recent workspace, and a mosaic parked for the next develop, stay. A
    /// sparse frame's parked copy stays at any limit while the frame lives:
    /// another lane's frame may be between its decode and its develop.
    fn trim_workspace(&self, limit: usize, size: Size) {
        let keep = limit.saturating_sub(size.pixels() * FRAME_BUFFER_BYTES_PER_PIXEL);
        if self.retained_bytes() > keep {
            let guard = self.lock_state("trim");
            guard.borrow_mut().arena.trim_to(keep);
            self.publish(&guard);
            // Completed submissions can leave resource destruction deferred.
            let _ = self.device.poll(wgpu::PollType::Poll);
        }
    }
    fn release_workspace(&self) {
        self.discard_workspace(&self.lock_state("discard"));
    }
    fn validate_frame(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<()> {
        ensure!(
            self.supports(algorithm),
            "Vulkan does not support {}",
            algorithm.name()
        );
        self.validate_algorithm_size(size, algorithm)?;
        {
            let limit = self.memory_limit(self.retained_bytes(), false);
            let bytes = device_working_bytes(size, algorithm)?;
            if bytes > limit {
                return Err(memory::AdmissionError(bytes, limit).into());
            }
        }
        Ok(())
    }
    fn is_memory_error(&self, error: &anyhow::Error) -> bool {
        classify(error) == Failure::Memory
    }
    fn demosaic(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Interpolation>,
    ) -> Result<RgbImage<Interpolation>> {
        self.demosaic_routed(algorithm, input, &mut Route::default())
    }
    fn demosaic_routed(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Interpolation>,
        route: &mut Route,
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
        let rgb = self
            .execute(
                algorithm,
                input,
                None,
                Epilogue::None,
                Extras::default(),
                route,
            )?
            .rgb();
        route.ran_on_gpu();
        Ok(rgb)
    }
}
/// `result`, recording in `route` that a returned value ran on the GPU.
fn on_gpu<T>(result: Result<Option<T>>, route: &mut Route) -> Result<Option<T>> {
    if let Ok(Some(_)) = &result {
        route.ran_on_gpu();
    }
    result
}

/// What a GPU failure means for the frame and the session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Failure {
    /// Out of GPU memory, or declined by admission: this frame retries
    /// smaller or on the host.
    Memory,
    /// A failure of this frame's data: it falls back to the host and the GPU
    /// stays enabled.
    Frame,
    /// Anything else (validation, a lost GPU, a readback timeout): the GPU
    /// is disabled for the session.
    Gpu,
}
/// A failure of one frame's data rather than of the GPU.
#[derive(Debug)]
pub(crate) struct FrameError(pub String);
impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for FrameError {}
/// Whether a run's lease keeps its buffers: after success, or a failure of
/// the frame's data, which completed its downloads and left every buffer
/// unmapped. Any other failure may leave one mapped or map-pending.
pub(crate) fn keeps_buffers<T>(result: &Result<T>) -> bool {
    result
        .as_ref()
        .err()
        .is_none_or(|error| classify(error) == Failure::Frame)
}
/// Classify by the error's type, never its message.
pub(crate) fn classify(error: &anyhow::Error) -> Failure {
    if error.downcast_ref::<memory::AdmissionError>().is_some()
        || matches!(
            error.downcast_ref::<wgpu::Error>(),
            Some(wgpu::Error::OutOfMemory { .. })
        )
    {
        Failure::Memory
    } else if error.downcast_ref::<FrameError>().is_some()
        || error
            .downcast_ref::<vkraw_core::backend::SparseDeclined>()
            .is_some()
    {
        Failure::Frame
    } else {
        Failure::Gpu
    }
}

fn frame_working_bytes(size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
    let gpu = device_working_bytes(size, algorithm)?;
    let host = size
        .pixels()
        .checked_mul(FRAME_BUFFER_BYTES_PER_PIXEL)
        .context("GPU host estimate overflow")?;
    gpu.checked_add(host).context("GPU workspace overflow")
}

fn device_working_bytes(size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
    let layout = algorithm
        .descriptor()
        .device
        .with_context(|| format!("GPU algorithm is unavailable: {}", algorithm.name()))?;
    // The input plane is uploaded through a staging block of its own size.
    let staged = size
        .pixels()
        .checked_mul(4)
        .context("GPU workspace overflow")?;
    layout
        .bytes(size)
        .and_then(|n| n.checked_add(staged)?.checked_add(PARAMETER_BYTES))
        .context("GPU workspace overflow")
}
/// The GPU lock held by one operation, timed for [`VulkanBackend::lock_stats`].
struct Held<'a> {
    guard: parking_lot::MutexGuard<'a, State>,
    /// The lock's address, for [`HELD`].
    id: usize,
    stats: &'a Mutex<Vec<LockStat>>,
    /// [`VulkanBackend::holding`], cleared on release.
    holding: &'a Mutex<Option<(&'static str, Instant)>>,
    holder: &'static str,
    asked: Instant,
    acquired: Instant,
}
impl Held<'_> {
    /// How long this acquisition waited for the lock.
    fn wait(&self) -> Duration {
        self.acquired - self.asked
    }
}
impl std::ops::Deref for Held<'_> {
    type Target = State;
    fn deref(&self) -> &State {
        &self.guard
    }
}
thread_local! {
    /// The GPU locks this thread holds, by address: see
    /// [`VulkanBackend::lock_state`].
    static HELD: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}
impl Drop for Held<'_> {
    fn drop(&mut self) {
        HELD.with_borrow_mut(|held| held.retain(|&id| id != self.id));
        // Before the guard field drops, after this: a stalled waiter never
        // names a holder that has released the lock.
        *lock(self.holding) = None;
        let (wait, held) = (self.wait(), self.acquired.elapsed());
        let mut stats = lock(self.stats);
        let index = match stats.iter().position(|stat| stat.holder == self.holder) {
            Some(index) => index,
            None => {
                stats.push(LockStat {
                    holder: self.holder,
                    ..LockStat::default()
                });
                stats.len() - 1
            }
        };
        stats[index].record(wait, held);
    }
}
/// How long a wait for the GPU lock may take before it is reported as a
/// stall. The longest legitimate holds (a cold pipeline build, a full-size
/// 12K develop in a debug build) take seconds.
const STALL: Duration = Duration::from_secs(30);
/// How long a submission may take before its wait fails.
const WAIT_LIMIT: Duration = Duration::from_secs(60);
/// The longest one poll of [`VulkanBackend::wait`] holds wgpu's device
/// locks: what a wait may add to another thread's submission.
const WAIT_SLICE: Duration = Duration::from_millis(1);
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
