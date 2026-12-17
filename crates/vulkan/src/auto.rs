//! Automatic backend selection: the device first, then device tiles, then
//! the host.
use crate::{Failure, SampleRangeError, VulkanBackend, classify};
use anyhow::Result;
use std::sync::{
    Mutex, PoisonError,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use vkraw_core::{
    backend::{ComputeBackend, CpuBackend, DemosaicAlgorithm, Developed, Output, Route},
    color::processing::PixelColor,
    image::{CfaImage, Interpolation, Linear, Plane, RgbImage, Size},
    tiling::{MemoryLimitedBackend, Plan},
    trace::Ran,
};
/// Automatic fallback also handles device loss and oversized GPU bindings.
/// After a runtime failure this process uses CPU for the remaining frames.
pub struct AutoBackend {
    pub gpu: Option<VulkanBackend>,
    pub(crate) disabled: AtomicBool,
    /// Frame failures since the GPU last succeeded: a GPU that fails every
    /// frame's data is disabled after [`FRAME_FAILURE_LIMIT`].
    pub(crate) frame_failures: AtomicUsize,
    /// Why [`Self::fall_back`] disabled the GPU, for the frames after.
    pub(crate) disabled_reason: Mutex<Option<String>>,
    /// Routes [`Self::fall_back`] left to the host this session.
    fallbacks: AtomicUsize,
}
/// Consecutive frame failures that disable the GPU for the run.
const FRAME_FAILURE_LIMIT: usize = 3;
impl AutoBackend {
    pub fn cpu_only() -> Self {
        Self::with_gpu(None)
    }
    /// Automatic selection over `gpu`, enabled when there is one.
    pub(crate) fn with_gpu(gpu: Option<VulkanBackend>) -> Self {
        Self {
            disabled: AtomicBool::new(gpu.is_none()),
            gpu,
            frame_failures: AtomicUsize::new(0),
            disabled_reason: Default::default(),
            fallbacks: AtomicUsize::new(0),
        }
    }
    pub fn new() -> Self {
        let (auto, reason) = Self::detect();
        if let Some(e) = reason {
            eprintln!("{} unavailable ({e:#}); using CPU", crate::api_name());
        }
        auto
    }
    /// [`Self::new`] without printing: also returns why the GPU is unavailable.
    pub fn detect() -> (Self, Option<anyhow::Error>) {
        match VulkanBackend::new() {
            Ok(gpu) => (Self::with_gpu(Some(gpu)), None),
            Err(e) => (Self::with_gpu(None), Some(e)),
        }
    }
    /// [`Self::detect`] on `gpu`'s device, which the window draws with.
    pub fn detect_shared(gpu: &crate::SharedGpu) -> (Self, Option<anyhow::Error>) {
        match VulkanBackend::with_shared(gpu) {
            Ok(gpu) => (Self::with_gpu(Some(gpu)), None),
            Err(e) => (Self::with_gpu(None), Some(e)),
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
    /// Why a route of this frame is refused: the GPU was disabled earlier in
    /// the run, and why. None while enabled, or with no GPU at all.
    fn refused(&self) -> Option<String> {
        if self.gpu.is_none() || !self.disabled.load(Ordering::Relaxed) {
            return None;
        }
        let reason = self
            .disabled_reason
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        reason
            .as_ref()
            .map(|reason| format!("GPU disabled earlier: {reason}"))
    }
    /// Disable the GPU for the rest of the run after `reason`.
    fn disable(&self, reason: String) {
        self.disabled.store(true, Ordering::Relaxed);
        *self
            .disabled_reason
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(reason);
    }
    /// The GPU completed a route: frame failures are no longer consecutive.
    fn succeeded(&self) {
        self.frame_failures.store(0, Ordering::Relaxed);
    }
    /// Leave this frame's `route` to the host after `error`: the one policy
    /// for every route. Memory and frame failures keep the GPU, unless frame
    /// failures repeat [`FRAME_FAILURE_LIMIT`] times with no success between;
    /// any other failure disables it for the rest of the run. Prints the
    /// decision and returns it, for the frame's trace.
    fn fall_back(&self, route: &str, error: &anyhow::Error) -> String {
        self.fallbacks.fetch_add(1, Ordering::Relaxed);
        // The reason, and whether it disables the GPU for the run.
        let (reason, disables) = match classify(error) {
            Failure::Memory => (format!("out of memory ({error:#})"), false),
            Failure::Frame => {
                let failures = self.frame_failures.fetch_add(1, Ordering::Relaxed) + 1;
                if failures >= FRAME_FAILURE_LIMIT {
                    (
                        format!("failed {failures} frames in a row ({error:#})"),
                        true,
                    )
                } else {
                    (format!("declined this frame ({error:#})"), false)
                }
            }
            Failure::Gpu => (format!("failed ({error:#})"), true),
        };
        let consequence = match (disables, classify(error)) {
            (true, _) => "using CPU",
            (false, Failure::Memory) => "this frame uses CPU",
            (false, _) => "it uses CPU",
        };
        if disables {
            self.disable(format!("{route} {reason}"));
        }
        eprintln!("Vulkan {route} {reason}; {consequence}");
        format!("GPU {reason}; {consequence}")
    }
    /// Walk a frame's plans, cheapest first: the whole frame on the device,
    /// then device tiles, then the host. Out of memory replans tiles from a
    /// fresh memory sample and, failing that, leaves this frame to the host,
    /// as does any other failure by [`Self::fall_back`]. A sample beyond
    /// binary16 is the frame's on every route and is returned. `name` names
    /// the work in messages; `curve` selects the tiles' transfer route, and
    /// `tiles` says whether the work has one: a route without tiles leaves an
    /// out-of-memory frame to the host. `route` reports where it ran; the
    /// host route is the CPU's.
    #[allow(clippy::too_many_arguments)]
    fn run_plans<T>(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        size: Size,
        curve: Option<&dyn vkraw_core::transfer::DemosaicTransfer>,
        tiles: bool,
        name: &str,
        route: &mut Route,
        mut attempt: impl FnMut(&VulkanBackend, Step, &mut Route) -> Result<Option<T>>,
        host: impl FnOnce() -> Result<Option<T>>,
    ) -> Result<Option<T>> {
        let Some(gpu) = self.device_for(algorithm) else {
            route.note = self.refused();
            return host();
        };
        let mut steps = std::collections::VecDeque::from([Step::Device]);
        // Why the whole frame did not run, once tiles do.
        let mut note = None;
        while let Some(step) = steps.pop_front() {
            let whole = matches!(step, Step::Device);
            let mut part = route.part();
            let error = match attempt(gpu, step, &mut part) {
                Ok(output) => {
                    if output.is_some() {
                        self.succeeded();
                        route.ran = if whole { Ran::Gpu } else { Ran::GpuTiles };
                        route.note = note;
                        route.gpu = part.gpu;
                    }
                    return Ok(output);
                }
                // The frame's own: every route would fail it alike, or (a
                // sparse frame) its caller decodes it in full instead.
                Err(error)
                    if error.downcast_ref::<SampleRangeError>().is_some()
                        || error
                            .downcast_ref::<vkraw_core::backend::SparseDeclined>()
                            .is_some() =>
                {
                    return Err(error);
                }
                Err(error) => error,
            };
            // A frame failure leaves the GPU's buffers intact.
            if classify(&error) != Failure::Frame {
                gpu.release_workspace();
            }
            if whole
                && tiles
                && classify(&error) == Failure::Memory
                && algorithm.descriptor().halo.is_some()
            {
                gpu.refresh_memory();
                let plan = gpu.working_bytes(size, algorithm).and_then(|limit| {
                    MemoryLimitedBackend::new(gpu, limit).retry_plan(size, algorithm, curve)
                });
                if let Ok(plan) = plan {
                    steps.push_back(Step::DeviceTiles(plan));
                    note = Some(format!("whole frame out of GPU memory ({error:#})"));
                    continue;
                }
            }
            route.note = Some(self.fall_back(name, &error));
            break;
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
    /// As the highlight solve: an unavailable GPU leaves the pass to the host.
    fn try_axial_ca_mosaic(
        &self,
        mosaic: &CfaImage<Linear>,
        clipping: [f32; 3],
        settings: &vkraw_core::axial_ca::Settings,
        route: &mut Route,
    ) -> Result<Option<(Plane, Option<vkraw_core::backend::Resident>)>> {
        if !self.disabled.load(Ordering::Relaxed)
            && let Some(gpu) = &self.gpu
        {
            match gpu.gpu_axial_ca_mosaic(mosaic, clipping, settings, route) {
                Ok(corrected) => {
                    if corrected.is_some() {
                        self.succeeded();
                        route.ran_on_gpu();
                    }
                    return Ok(corrected);
                }
                Err(error) => route.note = Some(self.fall_back("axial CA", &error)),
            }
        } else {
            route.note = self.refused();
        }
        Ok(None)
    }
    /// As the axial CA pass: an unavailable or failing GPU leaves the frame
    /// to the host's decoder.
    fn try_develop_braw(
        &self,
        sample: &[u8],
        params: &braw_rs::reconstruct::CameraParams,
        crop: braw_rs::reconstruct::Rect,
        route: &mut Route,
    ) -> Result<Option<vkraw_core::backend::DecoderPlanes>> {
        if !self.disabled.load(Ordering::Relaxed)
            && let Some(gpu) = &self.gpu
        {
            match gpu.gpu_develop_braw(sample, params, crop, route) {
                Ok(planes) => {
                    if planes.is_some() {
                        self.succeeded();
                        route.ran_on_gpu();
                    }
                    return Ok(planes);
                }
                Err(error) => {
                    route.note = Some(self.fall_back("Blackmagic RAW develop", &error));
                }
            }
        } else {
            route.note = self.refused();
        }
        Ok(None)
    }
    /// As [`Self::try_develop_braw`]; a sample beyond binary16 is the
    /// frame's on every route and is returned, as for a demosaic.
    fn try_develop_deferred(
        &self,
        job: &vkraw_core::backend::DecodeJob,
        orientation: vkraw_core::image::Orientation,
        color: &PixelColor,
        output: Output,
        correction: Option<vkraw_core::lateral_ca::Correction>,
        post: Option<vkraw_core::postfilter::RgbPostFilter>,
        route: &mut Route,
    ) -> Result<Option<vkraw_core::backend::GpuDeveloped>> {
        if !self.disabled.load(Ordering::Relaxed)
            && let Some(gpu) = &self.gpu
            && let Some(post) = crate::decoded::device_post(post)
        {
            let develop = crate::decoded::Develop {
                orientation,
                color,
                output,
                correction,
                post,
            };
            match gpu.gpu_develop_deferred(job, develop, route) {
                Ok(developed) => {
                    if developed.is_some() {
                        self.succeeded();
                        route.ran_on_gpu();
                    }
                    return Ok(developed);
                }
                Err(error) if error.downcast_ref::<SampleRangeError>().is_some() => {
                    return Err(error);
                }
                Err(error) => route.note = Some(self.fall_back("deferred develop", &error)),
            }
        } else {
            route.note = self.refused();
        }
        Ok(None)
    }
    /// As [`Self::try_develop_braw`].
    fn try_decode_mosaic(
        &self,
        job: vkraw_core::backend::MosaicJob<'_>,
        route: &mut Route,
    ) -> Result<Option<vkraw_core::backend::DecodedMosaic>> {
        if !self.disabled.load(Ordering::Relaxed)
            && let Some(gpu) = &self.gpu
        {
            let vkraw_core::backend::MosaicJob::ProResRaw {
                packet,
                header,
                table,
                size,
                orientation,
            } = job;
            match gpu.gpu_decode_prores_raw(packet, header, table, size, orientation, route) {
                Ok(decoded) => {
                    if decoded.is_some() {
                        self.succeeded();
                        route.ran_on_gpu();
                    }
                    return Ok(decoded);
                }
                Err(error) => route.note = Some(self.fall_back("ProRes RAW decode", &error)),
            }
        } else {
            route.note = self.refused();
        }
        Ok(None)
    }
    /// As [`Self::try_decode_mosaic`].
    fn try_park_mosaic(
        &self,
        job: vkraw_core::backend::MosaicJob<'_>,
        sampling: Option<&vkraw_core::backend::ClipSampling>,
        route: &mut Route,
    ) -> Result<Option<vkraw_core::backend::ParkedMosaic>> {
        if !self.disabled.load(Ordering::Relaxed)
            && let Some(gpu) = &self.gpu
        {
            let vkraw_core::backend::MosaicJob::ProResRaw {
                packet,
                header,
                table,
                size,
                orientation,
            } = job;
            match gpu.gpu_park_prores_raw(
                packet,
                header,
                table,
                (size, orientation),
                sampling,
                route,
            ) {
                Ok(parked) => {
                    if parked.is_some() {
                        self.succeeded();
                        route.ran_on_gpu();
                    }
                    return Ok(parked);
                }
                Err(error) => route.note = Some(self.fall_back("ProRes RAW decode", &error)),
            }
        } else {
            route.note = self.refused();
        }
        Ok(None)
    }
    fn try_gather_tiles(
        &self,
        resident: &vkraw_core::backend::Resident,
        tiles: &vkraw_core::backend::HotTiles,
        route: &mut Route,
    ) -> Result<Option<vkraw_core::image::Plane>> {
        if !self.disabled.load(Ordering::Relaxed)
            && let Some(gpu) = &self.gpu
        {
            match gpu.gpu_gather_tiles(resident, tiles, route) {
                Ok(plane) => return Ok(plane),
                Err(error) => route.note = Some(self.fall_back("highlight tiles", &error)),
            }
        } else {
            route.note = self.refused();
        }
        Ok(None)
    }
    /// While the GPU is enabled.
    fn develops_sparse_rgb(&self) -> bool {
        self.gpu.is_some() && !self.disabled.load(Ordering::Relaxed)
    }
    /// As [`Self::try_develop_deferred`]'s decode.
    fn try_park_rgb(
        &self,
        job: &vkraw_core::backend::DecodeJob,
        orientation: vkraw_core::image::Orientation,
        route: &mut Route,
    ) -> Result<Option<vkraw_core::backend::ParkedRgb>> {
        if !self.disabled.load(Ordering::Relaxed)
            && let Some(gpu) = &self.gpu
        {
            match gpu.gpu_park_rgb(job, orientation, route) {
                Ok(parked) => {
                    if parked.is_some() {
                        self.succeeded();
                        route.ran_on_gpu();
                    }
                    return Ok(parked);
                }
                Err(error) => route.note = Some(self.fall_back("deferred decode", &error)),
            }
        } else {
            route.note = self.refused();
        }
        Ok(None)
    }
    fn try_gather_rgb_tiles(
        &self,
        resident: &vkraw_core::backend::Resident,
        tiles: &vkraw_core::backend::RgbHotTiles,
        route: &mut Route,
    ) -> Result<Option<vkraw_core::image::RgbImage<vkraw_core::image::Linear>>> {
        if !self.disabled.load(Ordering::Relaxed)
            && let Some(gpu) = &self.gpu
        {
            match gpu.gpu_gather_rgb_tiles(resident, tiles, route) {
                Ok(image) => {
                    if image.is_some() {
                        route.ran_on_gpu();
                    }
                    return Ok(image);
                }
                Err(error) => route.note = Some(self.fall_back("highlight tiles", &error)),
            }
        } else {
            route.note = self.refused();
        }
        Ok(None)
    }
    /// As [`Self::try_develop_deferred`].
    fn try_develop_parked_rgb(
        &self,
        resident: &vkraw_core::backend::Resident,
        image: &vkraw_core::image::RgbImage<vkraw_core::image::Linear>,
        color: &PixelColor,
        output: Output,
        correction: Option<vkraw_core::lateral_ca::Correction>,
        post: Option<vkraw_core::postfilter::RgbPostFilter>,
        route: &mut Route,
    ) -> Result<Option<vkraw_core::backend::GpuDeveloped>> {
        if !self.disabled.load(Ordering::Relaxed)
            && let Some(gpu) = &self.gpu
            && let Some(post) = crate::decoded::device_post(post)
        {
            let develop = crate::decoded::Develop {
                orientation: vkraw_core::image::Orientation::IDENTITY,
                color,
                output,
                correction,
                post,
            };
            match gpu.gpu_develop_parked_rgb(resident, image, develop, route) {
                Ok(developed) => {
                    if developed.is_some() {
                        self.succeeded();
                        route.ran_on_gpu();
                    }
                    return Ok(developed);
                }
                Err(error) => route.note = Some(self.fall_back("parked RGB develop", &error)),
            }
        } else {
            route.note = self.refused();
        }
        Ok(None)
    }
    /// While the GPU is enabled.
    fn develops_sparse(&self) -> bool {
        self.gpu.is_some() && !self.disabled.load(Ordering::Relaxed)
    }
    /// While the GPU is enabled.
    fn develops_deferred(&self) -> bool {
        self.gpu.is_some() && !self.disabled.load(Ordering::Relaxed)
    }
    fn axial_ca_bytes(
        &self,
        size: Size,
        settings: &vkraw_core::axial_ca::Settings,
    ) -> Option<usize> {
        if self.disabled.load(Ordering::Relaxed) {
            return None;
        }
        self.gpu.as_ref()?.gpu_axial_ca_bytes(size, settings)
    }
    fn solve_laplacian(
        &self,
        system: &vkraw_core::laplacian::Hierarchy,
        budget: vkraw_core::laplacian::Budget,
        route: &mut Route,
    ) -> Result<Vec<f32>> {
        if !self.disabled.load(Ordering::Relaxed)
            && let Some(gpu) = &self.gpu
        {
            match gpu.laplacian_solve(system, budget, route) {
                Ok(ratios) => {
                    self.succeeded();
                    route.ran_on_gpu();
                    return Ok(ratios);
                }
                Err(error) => route.note = Some(self.fall_back("highlight solve", &error)),
            }
        } else {
            route.note = self.refused();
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
        route: &mut Route,
    ) -> Result<Option<RgbImage<Linear>>> {
        if !self.supports_transfer(algorithm, curve) {
            route.note = self.refused();
            return Ok(None);
        }
        let size = input.size();
        self.run_plans(
            algorithm,
            size,
            Some(curve),
            true,
            "transfer",
            route,
            |gpu, step, part| match step {
                Step::Device => gpu.try_demosaic_with_transfer(algorithm, input, curve, part),
                Step::DeviceTiles(plan) => gpu
                    .working_bytes(size, algorithm)
                    .and_then(|limit| {
                        MemoryLimitedBackend::new(gpu, limit)
                            .transfer_with(plan, algorithm, input, curve, part)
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
        output: Output,
    ) -> Result<Option<Developed>> {
        self.try_develop_resident(
            algorithm,
            input,
            curve,
            color,
            output,
            None,
            &mut Route::default(),
        )
    }
    /// A whole frame claims the GPU copy `resident` names; tiles upload.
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
        if !self.supports_transfer(algorithm, curve) {
            route.note = self.refused();
            return Ok(None);
        }
        let size = input.size();
        self.run_plans(
            algorithm,
            size,
            Some(curve),
            true,
            "develop",
            route,
            |gpu, step, part| match step {
                Step::Device => gpu.try_develop_resident(
                    algorithm,
                    input,
                    curve,
                    color,
                    output.clone(),
                    resident,
                    part,
                ),
                // Tiles upload the host's samples, which a sparse frame
                // does not have in full.
                Step::DeviceTiles(_)
                    if resident.is_some_and(vkraw_core::backend::Resident::is_sparse) =>
                {
                    Err(vkraw_core::backend::SparseDeclined.into())
                }
                Step::DeviceTiles(plan) => gpu
                    .working_bytes(size, algorithm)
                    .and_then(|limit| {
                        MemoryLimitedBackend::new(gpu, limit)
                            .develop_with(plan, algorithm, input, curve, color, part)
                    })
                    .map(Some),
            },
            // The caller's host path reuses the untouched linear mosaic (and
            // refuses a sparse one).
            || Ok(None),
        )
    }
    /// The whole frame on the device: tiles cannot measure it, so a frame
    /// that does not fit takes the host route.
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
        if !self.supports_transfer(algorithm, curve) {
            route.note = self.refused();
            return Ok(None);
        }
        self.run_plans(
            algorithm,
            input.size(),
            Some(curve),
            false,
            "lateral CA",
            route,
            |gpu, step, part| match step {
                Step::Device => gpu.try_develop_lateral_ca(
                    algorithm,
                    input,
                    curve,
                    color,
                    output.clone(),
                    correction.clone(),
                    part,
                ),
                // Never planned: the route has no tiles.
                Step::DeviceTiles(_) => Ok(None),
            },
            || Ok(None),
        )
    }
    fn lateral_ca_bytes(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
    ) -> Option<usize> {
        self.device_for(algorithm)
            .and_then(|gpu| gpu.lateral_ca_bytes(size, algorithm, curve))
    }
    /// The whole frame on the device; a frame that runs out of memory there
    /// returns None, and the caller corrects the mosaic on the host before
    /// the ordinary routes, which can still tile it on the device.
    fn try_develop_mosaic_lateral_ca(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
        color: &PixelColor,
        output: Output,
        correction: &vkraw_core::lateral_ca::mosaic::MosaicCorrection,
        route: &mut Route,
    ) -> Result<Option<Developed>> {
        if !self.supports_transfer(algorithm, curve) {
            route.note = self.refused();
            return Ok(None);
        }
        self.run_plans(
            algorithm,
            input.size(),
            Some(curve),
            false,
            "lateral CA",
            route,
            |gpu, step, part| match step {
                Step::Device => gpu.try_develop_mosaic_lateral_ca(
                    algorithm,
                    input,
                    curve,
                    color,
                    output.clone(),
                    correction,
                    part,
                ),
                // Never planned: the route has no tiles.
                Step::DeviceTiles(_) => Ok(None),
            },
            || Ok(None),
        )
    }
    fn mosaic_lateral_ca_bytes(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        curve: &dyn vkraw_core::transfer::DemosaicTransfer,
    ) -> Option<usize> {
        self.device_for(algorithm)
            .and_then(|gpu| gpu.mosaic_lateral_ca_bytes(size, algorithm, curve))
    }
    /// The GPU's own status, with whether this backend switched it off and
    /// how often it fell back.
    fn gpu_status(&self) -> Option<vkraw_core::gpu_status::GpuStatus> {
        let mut status = self.gpu.as_ref()?.gpu_status()?;
        if self.disabled.load(Ordering::Relaxed) {
            status.disabled = Some(
                self.disabled_reason
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone()
                    .unwrap_or_else(|| "switched off".into()),
            );
        }
        status.fallbacks = self.fallbacks.load(Ordering::Relaxed);
        Some(status)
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
                    if algorithm.descriptor().halo.is_some_and(|radius| {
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
    fn develop_lanes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> usize {
        self.device_for(algorithm)
            .map_or(1, |gpu| gpu.develop_lanes(size, algorithm))
    }
    fn deferred_lanes(
        &self,
        job: &vkraw_core::backend::DecodeJob,
        size: Size,
        lateral: bool,
        post: bool,
        parked: bool,
    ) -> usize {
        match &self.gpu {
            Some(gpu) if !self.disabled.load(Ordering::Relaxed) => {
                gpu.deferred_lanes(job, size, lateral, post, parked)
            }
            _ => 1,
        }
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
        let size = input.size();
        let host = || CpuBackend.demosaic(algorithm, input).map(Some);
        self.run_plans(
            algorithm,
            size,
            None,
            true,
            "demosaic",
            route,
            |gpu, step, part| match step {
                Step::Device => gpu.demosaic_routed(algorithm, input, part).map(Some),
                Step::DeviceTiles(plan) => gpu
                    .working_bytes(size, algorithm)
                    .and_then(|limit| {
                        MemoryLimitedBackend::new(gpu, limit)
                            .demosaic_with(plan, algorithm, input, part)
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

pub(crate) fn fallback_working_bytes(
    size: Size,
    algorithm: &dyn DemosaicAlgorithm,
    gpu_bytes: usize,
) -> Result<usize> {
    Ok(gpu_bytes.max(CpuBackend.working_bytes(size, algorithm)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frame failures keep the GPU until three come with no success between.
    #[test]
    fn three_frame_failures_in_a_row_disable_the_gpu() {
        let auto = AutoBackend::with_gpu(None);
        auto.disabled.store(false, Ordering::Relaxed);
        let frame = anyhow::Error::new(crate::FrameError("nonfinite".into())).context("route");
        auto.fall_back("test", &frame);
        auto.fall_back("test", &frame);
        auto.succeeded();
        auto.fall_back("test", &frame);
        auto.fall_back("test", &frame);
        assert!(!auto.disabled.load(Ordering::Relaxed));
        auto.fall_back("test", &frame);
        assert!(auto.disabled.load(Ordering::Relaxed));
    }
}
