//! Runs exports and previews on worker threads with one shared admission,
//! compute pool, development stage and backend, and reports owned events.
//!
//! Only one export submission runs at a time. A submission is frozen when it
//! is made: its frames, effective settings and destinations do not change
//! afterwards. Previews keep at most one development in flight and one
//! coalesced pending request; a newer request cancels the older one at its
//! next safe boundary (before admission or development), and results carry
//! the request's revision so front ends can discard stale ones.
//!
//! Previews keep intermediate frames in the shared budget's preview cache
//! (see [`crate::stages`]), and after a preview the worker decodes the
//! requested neighbours into it once it has been idle for
//! [`PREFETCH_IDLE`], unless an export is running. After a change of image it
//! also develops them, so stepping through images shows finished previews.
use crate::{
    backend::{self, Backend},
    discovery::DiscoveredInput,
    live_color::{Correction, LiveColor},
    movie,
    output::{self, Action, Collisions, Destination},
    queue::FrameId,
    sequence::Sequence,
    sequence_name::{self, Naming},
    settings::{DngExportOptions, Effective, Existing},
    sidecars::{self, ScopeItem},
    stages,
    view::ViewImage,
};
use anyhow::Result;
use std::{
    collections::{HashMap, HashSet, VecDeque},
    path::PathBuf,
    sync::{
        Arc, Condvar, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};
use vkraw_core::{
    raw::Layout,
    scheduling::{
        self, Boundary, CacheUse, Event as CoreEvent, Retention, SharedResources, Stage, StageKeys,
    },
    source::{self, FrameSource, Identity},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunKind {
    /// Every queued frame.
    Queue,
    /// The selected frames.
    Selection,
    /// Failed and cancelled frames of earlier runs.
    Retry,
}
/// An immutable export submission.
#[derive(Clone)]
pub struct RunSpec {
    pub id: u64,
    pub kind: RunKind,
    pub frames: Vec<(FrameId, DiscoveredInput)>,
    /// The queue's sequences, so submitted frames are named as members of
    /// their whole sequence.
    pub sequences: Vec<Arc<Sequence<FrameId>>>,
    /// Anchor source (first frame) for each sequence in [`Self::sequences`],
    /// so partial selections and retries resolve the exact same sequence-wide
    /// DNG quantization plan as a full-queue export.
    pub sequence_anchors: Vec<Option<FrameSource>>,
    /// The output folder; frames keep their source tree beneath it.
    pub directory: PathBuf,
    pub effective: Effective,
    /// Where sequence-mode lateral CA solves come from: a session's held
    /// per-clip slots ([`crate::clip_solves`]), or None for fresh slots per
    /// sequence of this run.
    pub lateral_ca_source: Option<vkraw_core::lateral_ca::Source>,
}
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameTimings {
    pub decode: Duration,
    pub demosaic: Duration,
    pub highlight: Option<Duration>,
    pub color: Duration,
    pub encode: Duration,
    pub warnings: Vec<String>,
    /// The steps the frame ran, where and for how long.
    pub trace: vkraw_core::trace::Trace,
}
impl FrameTimings {
    pub fn total(&self) -> Duration {
        self.decode + self.demosaic + self.highlight.unwrap_or_default() + self.color + self.encode
    }
}
impl From<&scheduling::Timings> for FrameTimings {
    fn from(t: &scheduling::Timings) -> Self {
        Self {
            decode: t.decode,
            demosaic: t.demosaic,
            highlight: t.highlight,
            color: t.color,
            encode: t.encode,
            warnings: t.warnings.clone(),
            trace: t.trace.clone(),
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub enum FrameOutcome {
    /// Published.
    Succeeded(FrameTimings),
    Failed(String),
    /// Not started, or stopped before publication, after cancellation.
    Cancelled,
}
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunSummary {
    pub submitted: usize,
    pub succeeded: usize,
    pub skipped: usize,
    pub failed: usize,
    pub cancelled: usize,
    pub elapsed: Duration,
    pub peak_reserved_bytes: usize,
    pub peak_inflight: usize,
    pub cancel_requested: bool,
    /// Things the user should know that are not one frame's outcome: frames outside
    /// any sequence in a movie export, black frames in a movie.
    pub notes: Vec<String>,
}
#[derive(Clone, Debug)]
pub enum ExportEvent {
    /// Validating the submission before any output is created.
    Preflight {
        run: u64,
    },
    /// Nothing was written.
    Rejected {
        run: u64,
        message: String,
    },
    Started {
        run: u64,
        writes: Vec<(FrameId, PathBuf)>,
        skipped: Vec<(FrameId, PathBuf)>,
        backend: String,
    },
    Stage {
        run: u64,
        frame: FrameId,
        stage: Stage,
    },
    Frame {
        run: u64,
        frame: FrameId,
        output: PathBuf,
        outcome: FrameOutcome,
    },
    Finished {
        run: u64,
        summary: RunSummary,
    },
}
#[derive(Clone)]
pub struct PreviewRequest {
    pub frame: FrameId,
    pub source: FrameSource,
    /// Monotonic, assigned by the front end.
    pub revision: u64,
    pub effective: Effective,
    /// Images likely viewed next, in prefetch order.
    pub neighbours: Vec<FrameSource>,
    /// The viewed frame's clip slot and the clip's first frame: the slot is
    /// filled from that frame's mosaic before the develop, so the clip's
    /// solve is its first frame's whichever frame is viewed first.
    pub presolve: Option<(vkraw_core::lateral_ca::Shared, FrameSource)>,
    /// Time this frame's GPU steps on the GPU itself
    /// ([`vkraw_core::develop::DevelopOptions::gpu_timing`]); never its
    /// neighbours' prefetches. A finished preview in the cache is developed
    /// again, from its deepest cached stage, so its steps are timed.
    pub gpu_timing: bool,
}
/// A developed preview. Dropping the last reference releases its charge.
pub struct PreviewImage {
    pub frame: FrameId,
    pub revision: u64,
    pub processing_key: u64,
    pub view: Arc<ViewImage>,
    pub timings: FrameTimings,
    pub warnings: Vec<String>,
    /// How the source stores its pixels.
    pub layout: Layout,
    /// Actual execution, which may differ from the request while a batch
    /// owns the backend.
    pub backend: String,
    pub processing: Vec<(String, String)>,
    /// The cached boundary the preview started from; None when it read the
    /// file.
    pub start: Option<Boundary>,
    /// The GPU once the preview was ready; None without one.
    pub gpu: Option<vkraw_core::gpu_status::GpuStatus>,
    live: Option<Arc<LiveColor>>,
    _retention: Retention,
}
/// What identifies an image's pixels: a revision develops each frame once,
/// and playback develops many frames under one revision.
pub type ImageId = (u64, FrameId);
impl PreviewImage {
    pub fn id(&self) -> ImageId {
        (self.revision, self.frame)
    }
    /// The exposure the shown frame's source records, in stops; None when
    /// it records none or the view is not developed colour.
    pub fn recorded_exposure(&self) -> Option<f64> {
        self.live.as_ref()?.recorded_exposure()
    }
    /// The matrix showing this image in `effective`'s colour while its develop
    /// runs, when colour is all that differs.
    pub fn correction(&self, effective: &Effective) -> Option<Correction> {
        self.colour_only_differs(effective)
            .then(|| self.live.as_ref()?.correction(&effective.develop))
            .flatten()
    }
    /// How this image maps into `gamut` for LUT previewing. When `waiting`
    /// with a colour-only edit in `effective`, composes that live edit too.
    pub fn lut_gamut(
        &self,
        effective: Option<&Effective>,
        waiting: bool,
        gamut: &vkraw_core::color::gamut::Gamut,
    ) -> crate::live_color::LutGamut {
        let Some(live) = self.live.as_ref() else {
            return crate::live_color::LutGamut::Unavailable;
        };
        let matrix = match effective {
            Some(effective) if waiting && self.colour_only_differs(effective) => {
                live.correction_in_gamut(&effective.develop, gamut)
            }
            _ => live.to_gamut(gamut),
        };
        match matrix {
            Some(c) if c.is_identity() => crate::live_color::LutGamut::Identity,
            Some(c) => crate::live_color::LutGamut::Matrix(c),
            None => crate::live_color::LutGamut::Unavailable,
        }
    }
    fn colour_only_differs(&self, effective: &Effective) -> bool {
        let others = |processing: &'_ [(String, String)]| {
            processing
                .iter()
                .filter(|(id, _)| !stages::colour_matrix_id(id))
                .cloned()
                .collect::<Vec<_>>()
        };
        others(&self.processing) == others(&effective.processing)
    }
}
impl std::fmt::Debug for PreviewImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreviewImage")
            .field("frame", &self.frame)
            .field("revision", &self.revision)
            .field("size", &(self.view.width, self.view.height))
            .field("backend", &self.backend)
            .finish_non_exhaustive()
    }
}
#[derive(Clone, Debug)]
pub enum PreviewEvent {
    Stage {
        revision: u64,
        frame: FrameId,
        stage: Stage,
        /// A batch is running, so waits are for batch resources.
        batch_active: bool,
    },
    Ready(Arc<PreviewImage>),
    Failed {
        revision: u64,
        frame: FrameId,
        message: String,
    },
}
#[derive(Clone)]
pub struct PlanRequest {
    pub revision: u64,
    pub frames: Vec<(FrameId, DiscoveredInput)>,
    /// See [`RunSpec::sequences`].
    pub sequences: Vec<Arc<Sequence<FrameId>>>,
    pub naming: Naming,
    pub directory: PathBuf,
    pub overwrite: bool,
    /// Plan one movie per sequence instead of one EXR per frame.
    pub movie: bool,
    /// When set, plan DNG recompression outputs; the bool controls whether
    /// original DNG filenames/case are preserved verbatim.
    pub dng_preserve_names: Option<bool>,
}
#[derive(Clone, Debug)]
pub struct PlanOutcome {
    pub revision: u64,
    /// Prospective outputs, or the first blocking problem.
    pub result: Result<Vec<(FrameId, PathBuf, Action)>, String>,
}
/// Frames to develop ahead of playback, several at once.
#[derive(Clone)]
pub struct PlaybackRequest {
    pub revision: u64,
    pub effective: Effective,
    /// The frames wanted next, in display order, replacing the previous
    /// list. Frames still developing for the same processing key and
    /// listed again carry on; the others are cancelled.
    pub frames: Vec<(FrameId, FrameSource)>,
    /// Frames developed at once; at least one.
    pub workers: usize,
    /// Let frames developing for the same processing key finish even when
    /// they are not listed again. A drag through a clip moves on faster than
    /// a frame develops: cancelling would show nothing until it stops,
    /// while a frame near the pointer is worth showing.
    pub finish_running: bool,
}
#[derive(Clone, Debug)]
pub enum PlaybackEvent {
    /// A frame developed for playback, in completion order, not display
    /// order. Its `revision` is the request's that started it.
    Ready(Arc<PreviewImage>),
    Failed {
        revision: u64,
        frame: FrameId,
        message: String,
    },
}
#[derive(Clone, Debug)]
pub enum Event {
    Export(ExportEvent),
    Preview(PreviewEvent),
    Plan(PlanOutcome),
    Playback(PlaybackEvent),
}

type Repaint = Arc<dyn Fn() + Send + Sync>;
struct Slot<T> {
    pending: Option<T>,
    in_flight: Option<Arc<AtomicBool>>,
    /// Optional work after a request, cancelled like it but not counted as
    /// busy, unless the request wants that work's result.
    background: Option<Arc<AtomicBool>>,
    shutdown: bool,
}
/// A worker that always processes the most recent request.
struct Latest<T> {
    slot: Mutex<Slot<T>>,
    changed: Condvar,
}
impl<T> Latest<T> {
    fn new() -> Self {
        Self {
            slot: Mutex::new(Slot {
                pending: None,
                in_flight: None,
                background: None,
                shutdown: false,
            }),
            changed: Condvar::new(),
        }
    }
    fn submit(&self, request: Option<T>) {
        let mut slot = self.slot.lock().unwrap();
        for cancel in slot.in_flight.iter().chain(&slot.background) {
            cancel.store(true, Ordering::Relaxed);
        }
        slot.pending = request;
        self.changed.notify_all();
    }
    /// Submit a request that wants the running background work's result, so
    /// it waits for that work instead of cancelling it.
    fn submit_after_background(&self, request: T) {
        self.slot.lock().unwrap().pending = Some(request);
        self.changed.notify_all();
    }
    fn next(&self) -> Option<(T, Arc<AtomicBool>)> {
        let mut slot = self.slot.lock().unwrap();
        loop {
            if slot.shutdown {
                return None;
            }
            if let Some(request) = slot.pending.take() {
                let cancel = Arc::new(AtomicBool::new(false));
                slot.in_flight = Some(cancel.clone());
                return Some((request, cancel));
            }
            slot = self.changed.wait(slot).unwrap();
        }
    }
    fn done(&self) {
        self.slot.lock().unwrap().in_flight = None;
        self.changed.notify_all();
    }
    fn busy(&self) -> bool {
        let slot = self.slot.lock().unwrap();
        slot.pending.is_some() || slot.in_flight.is_some()
    }
    fn shutdown(&self) {
        let mut slot = self.slot.lock().unwrap();
        slot.shutdown = true;
        slot.pending = None;
        for cancel in slot.in_flight.iter().chain(&slot.background) {
            cancel.store(true, Ordering::Relaxed);
        }
        self.changed.notify_all();
    }
    /// After `idle` without a new request, a cancellation token for
    /// background work; None when a request or shutdown arrives first.
    fn background(&self, idle: Duration) -> Option<Arc<AtomicBool>> {
        let slot = self.slot.lock().unwrap();
        let (mut slot, _) = self
            .changed
            .wait_timeout_while(slot, idle, |s| s.pending.is_none() && !s.shutdown)
            .unwrap();
        if slot.pending.is_some() || slot.shutdown {
            return None;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        slot.background = Some(cancel.clone());
        Some(cancel)
    }
    /// Whether `idle` passes with no request arriving.
    fn quiet(&self, idle: Duration) -> bool {
        let slot = self.slot.lock().unwrap();
        let (slot, _) = self
            .changed
            .wait_timeout_while(slot, idle, |s| s.pending.is_none() && !s.shutdown)
            .unwrap();
        slot.pending.is_none() && !slot.shutdown
    }
    fn pending(&self) -> bool {
        self.slot.lock().unwrap().pending.is_some()
    }
    fn background_done(&self) {
        self.slot.lock().unwrap().background = None;
    }
    fn cancel_background(&self) {
        if let Some(cancel) = &self.slot.lock().unwrap().background {
            cancel.store(true, Ordering::Relaxed);
        }
    }
}
/// The playback lane: an ordered list of frames to develop and the ones
/// developing, each with its own cancellation.
#[derive(Default)]
struct LaneState {
    /// The latest request's revision, settings and worker count.
    request: Option<(u64, Arc<Effective>, usize)>,
    queue: VecDeque<(FrameId, FrameSource)>,
    running: Vec<(FrameSource, Arc<AtomicBool>)>,
    /// Frames finished for these settings and still listed: the window may
    /// list one again before its result arrives.
    done: Vec<FrameSource>,
    shutdown: bool,
}
#[derive(Default)]
struct Lane {
    state: Mutex<LaneState>,
    changed: Condvar,
    threads: Mutex<Vec<JoinHandle<()>>>,
}
struct LaneJob {
    frame: FrameId,
    source: FrameSource,
    revision: u64,
    effective: Arc<Effective>,
    cancel: Arc<AtomicBool>,
}
impl Lane {
    fn request(&self, request: PlaybackRequest) {
        let mut s = self.state.lock().unwrap();
        let key = request.effective.processing_key();
        let same = s
            .request
            .as_ref()
            .is_some_and(|(_, e, _)| e.processing_key() == key);
        let listed = |source: &FrameSource| same && request.frames.iter().any(|(_, f)| f == source);
        let finish = same && request.finish_running;
        s.running.retain(|(source, cancel)| {
            let keep = finish || listed(source);
            if !keep {
                cancel.store(true, Ordering::Relaxed);
            }
            keep
        });
        s.done.retain(listed);
        let LaneState { running, done, .. } = &*s;
        let queue = request
            .frames
            .iter()
            .filter(|(_, f)| !running.iter().any(|(r, _)| r == f) && !done.contains(f))
            .cloned()
            .collect();
        s.queue = queue;
        s.request = Some((
            request.revision,
            Arc::new(request.effective),
            request.workers.max(1),
        ));
        self.changed.notify_all();
    }
    fn cancel(&self) {
        let mut s = self.state.lock().unwrap();
        s.request = None;
        s.queue.clear();
        s.done.clear();
        for (_, cancel) in s.running.drain(..) {
            cancel.store(true, Ordering::Relaxed);
        }
        self.changed.notify_all();
    }
    /// The next frame to develop, waiting while an export runs; None at
    /// shutdown.
    fn next(&self, export_running: impl Fn() -> bool) -> Option<LaneJob> {
        let mut s = self.state.lock().unwrap();
        loop {
            if s.shutdown {
                return None;
            }
            let exporting = export_running();
            if !exporting
                && let Some((revision, effective, workers)) = s.request.clone()
                && s.running.len() < workers
                && let Some((frame, source)) = s.queue.pop_front()
            {
                let cancel = Arc::new(AtomicBool::new(false));
                s.running.push((source.clone(), cancel.clone()));
                return Some(LaneJob {
                    frame,
                    source,
                    revision,
                    effective,
                    cancel,
                });
            }
            // An export's end sends no notification: look again shortly.
            s = match exporting {
                true => self.changed.wait_timeout(s, LANE_EXPORT_POLL).unwrap().0,
                false => self.changed.wait(s).unwrap(),
            };
        }
    }
    fn done(&self, job: &LaneJob) {
        let mut s = self.state.lock().unwrap();
        let before = s.running.len();
        s.running.retain(|(_, c)| !Arc::ptr_eq(c, &job.cancel));
        // Still listed for the same settings (a cancelled job was removed).
        if s.running.len() < before && !job.cancel.load(Ordering::Relaxed) {
            s.done.push(job.source.clone());
        }
        self.changed.notify_all();
    }
    fn busy(&self) -> bool {
        let s = self.state.lock().unwrap();
        !s.running.is_empty() || (s.request.is_some() && !s.queue.is_empty())
    }
    fn shutdown(&self) {
        self.cancel();
        self.state.lock().unwrap().shutdown = true;
        self.changed.notify_all();
    }
}
/// How often an idle playback worker looks for the end of an export.
const LANE_EXPORT_POLL: Duration = Duration::from_millis(100);
/// How long the preview worker waits after a preview, without a new request,
/// before prefetching neighbours: an edit that follows at once is not
/// delayed by a prefetch decode.
pub const PREFETCH_IDLE: Duration = Duration::from_millis(250);
/// How much longer it waits, after decoding a neighbour, before developing
/// it: a step that follows soon is not held up behind a develop, which cannot
/// be stopped during highlight reconstruction.
pub const PREFETCH_DEVELOP_IDLE: Duration = Duration::from_millis(250);
/// Backends kept for reuse while idle (e.g. CPU for CFA and GPU).
const IDLE_BACKENDS: usize = 2;
#[derive(Default)]
struct Resources {
    shared: Option<Arc<SharedResources>>,
    backends: Vec<Arc<Backend>>,
}
struct Active {
    run: u64,
    cancel: Arc<AtomicBool>,
    /// Cleared just before the run's final event, so a front end that
    /// reacts to that event can submit again at once.
    running: Arc<AtomicBool>,
    thread: JoinHandle<()>,
    backend: Option<Arc<Backend>>,
}
struct Inner {
    events: mpsc::Sender<Event>,
    repaint: Repaint,
    resources: Mutex<Resources>,
    export: Mutex<Option<Active>>,
    preview: Latest<PreviewRequest>,
    plan: Latest<PlanRequest>,
    /// The neighbour and processing key the worker is developing in the
    /// background.
    prefetching: Mutex<Option<(FrameSource, u64)>>,
    playback: Lane,
}
impl Inner {
    fn emit(&self, event: Event) {
        let _ = self.events.send(event);
        (self.repaint)();
    }
    fn export_running(&self) -> bool {
        let export = self.export.lock().unwrap();
        export
            .as_ref()
            .is_some_and(|a| a.running.load(Ordering::Acquire))
    }
    fn batch_backend(&self) -> Option<Arc<Backend>> {
        let export = self.export.lock().unwrap();
        export
            .as_ref()
            .filter(|a| a.running.load(Ordering::Acquire))
            .and_then(|a| a.backend.clone())
    }
    /// Shared resources configured for `effective` where possible, without
    /// initializing a compute/GPU backend (used by CPU-only DNG recompression).
    fn shared_resources(&self, effective: &Effective) -> Result<Arc<SharedResources>> {
        let mut r = self.resources.lock().unwrap();
        let schedule = effective.schedule(Default::default());
        let shared = match &r.shared {
            Some(shared) => {
                if !shared.matches(&schedule) {
                    shared.reconfigure(&schedule)?;
                }
                shared.clone()
            }
            None => {
                let shared = Arc::new(SharedResources::new(&schedule)?);
                r.shared = Some(shared.clone());
                shared
            }
        };
        Ok(shared)
    }
    /// Shared resources configured for `effective` where possible, and a
    /// backend. While a batch owns a backend, previews use it too, so the
    /// viewer never creates an independent processing workspace.
    fn resources(&self, effective: &Effective) -> Result<(Arc<SharedResources>, Arc<Backend>)> {
        let batch = self.batch_backend();
        let mut r = self.resources.lock().unwrap();
        let schedule = effective.schedule(Default::default());
        let shared = match &r.shared {
            Some(shared) => {
                if !shared.matches(&schedule) {
                    // Applies only while no frame is being processed.
                    shared.reconfigure(&schedule)?;
                }
                shared.clone()
            }
            None => {
                let shared = Arc::new(SharedResources::new(&schedule)?);
                r.shared = Some(shared.clone());
                shared
            }
        };
        if let Some(batch) = batch {
            return Ok((shared, batch));
        }
        let backend = match r.backends.iter().find(|b| b.request == effective.backend) {
            Some(b) => b.clone(),
            None => {
                let built = Arc::new(backend::build(effective.backend)?);
                r.backends.retain(|b| Arc::strong_count(b) > 1);
                while r.backends.len() >= IDLE_BACKENDS {
                    r.backends.remove(0);
                }
                r.backends.push(built.clone());
                built
            }
        };
        Ok((shared, backend))
    }
}

/// An export is already running.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Busy;

pub struct Coordinator {
    inner: Arc<Inner>,
    events: mpsc::Receiver<Event>,
    workers: Vec<JoinHandle<()>>,
}
impl Coordinator {
    /// `repaint` is called after each event so the front end wakes up.
    pub fn new(repaint: impl Fn() + Send + Sync + 'static) -> Self {
        let (tx, rx) = mpsc::channel();
        let inner = Arc::new(Inner {
            events: tx,
            repaint: Arc::new(repaint),
            resources: Mutex::new(Resources::default()),
            export: Mutex::new(None),
            preview: Latest::new(),
            plan: Latest::new(),
            prefetching: Mutex::new(None),
            playback: Lane::default(),
        });
        let preview = {
            let inner = inner.clone();
            std::thread::Builder::new()
                .name("vkraw-preview".into())
                .spawn(move || {
                    let mut state = PreviewState::default();
                    while let Some((request, cancel)) = inner.preview.next() {
                        let prefetch = run_preview(&inner, request, &cancel, &mut state);
                        inner.preview.done();
                        if let Some(prefetch) = prefetch
                            && let Some(cancel) = inner.preview.background(PREFETCH_IDLE)
                        {
                            run_prefetch(&inner, prefetch, &cancel);
                            inner.preview.background_done();
                        }
                    }
                })
                .expect("spawn preview worker")
        };
        let plan = {
            let inner = inner.clone();
            std::thread::Builder::new()
                .name("vkraw-plan".into())
                .spawn(move || {
                    while let Some((request, _)) = inner.plan.next() {
                        let outcome = run_plan(request);
                        inner.plan.done();
                        inner.emit(Event::Plan(outcome));
                    }
                })
                .expect("spawn planning worker")
        };
        Self {
            inner,
            events: rx,
            workers: vec![preview, plan],
        }
    }
    pub fn try_event(&self) -> Option<Event> {
        self.events.try_recv().ok()
    }
    /// Start an export unless one is running.
    pub fn submit(&self, spec: RunSpec) -> Result<(), Busy> {
        let mut export = self.inner.export.lock().unwrap();
        if export
            .as_ref()
            .is_some_and(|a| a.running.load(Ordering::Acquire))
        {
            return Err(Busy);
        }
        // The previous run's thread has sent its last event; let it exit.
        if let Some(previous) = export.take() {
            let _ = previous.thread.join();
        }
        // Neighbour prefetches never compete with an export.
        self.inner.preview.cancel_background();
        let cancel = Arc::new(AtomicBool::new(false));
        let run = spec.id;
        let inner = self.inner.clone();
        let flag = cancel.clone();
        let running = Arc::new(AtomicBool::new(true));
        let active = running.clone();
        let thread = std::thread::Builder::new()
            .name("vkraw-export".into())
            .spawn(move || run_export(&inner, spec, flag, active))
            .expect("spawn export thread");
        *export = Some(Active {
            run,
            cancel,
            running,
            thread,
            backend: None,
        });
        Ok(())
    }
    pub fn export_active(&self) -> Option<u64> {
        let export = self.inner.export.lock().unwrap();
        export
            .as_ref()
            .filter(|a| a.running.load(Ordering::Acquire))
            .map(|a| a.run)
    }
    /// Cooperative: stops admitting frames; in-flight stages drain.
    pub fn cancel_export(&self) {
        if let Some(active) = self.inner.export.lock().unwrap().as_ref() {
            active.cancel.store(true, Ordering::Relaxed);
        }
    }
    pub fn request_preview(&self, request: PreviewRequest) {
        let wanted = (request.source.clone(), request.effective.processing_key());
        if self.inner.prefetching.lock().unwrap().as_ref() == Some(&wanted) {
            self.inner.preview.submit_after_background(request);
        } else {
            self.inner.preview.submit(Some(request));
        }
    }
    /// Drop any pending preview and cancel the one in flight.
    pub fn cancel_preview(&self) {
        self.inner.preview.submit(None);
    }
    /// Develop `request`'s frames ahead of playback, up to its worker count
    /// at once, starting workers as needed. Results arrive as
    /// [`Event::Playback`].
    pub fn request_playback(&self, request: PlaybackRequest) {
        let workers = request.workers.max(1);
        let mut threads = self.inner.playback.threads.lock().unwrap();
        while threads.len() < workers {
            let inner = self.inner.clone();
            let thread = std::thread::Builder::new()
                .name(format!("vkraw-playback-{}", threads.len()))
                .spawn(move || {
                    while let Some(job) = inner.playback.next(|| inner.export_running()) {
                        let event = run_playback_frame(&inner, &job);
                        inner.playback.done(&job);
                        if let Some(event) = event {
                            inner.emit(Event::Playback(event));
                        }
                    }
                })
                .expect("spawn playback worker");
            threads.push(thread);
        }
        drop(threads);
        self.inner.playback.request(request);
    }
    /// Drop the playback list and cancel the frames developing for it.
    pub fn cancel_playback(&self) {
        self.inner.playback.cancel();
    }
    /// Frames developing in the playback lane now.
    pub fn playback_running(&self) -> usize {
        self.inner.playback.state.lock().unwrap().running.len()
    }
    pub fn preview_busy(&self) -> bool {
        self.inner.preview.busy()
    }
    pub fn request_plan(&self, request: PlanRequest) {
        self.inner.plan.submit(Some(request));
    }
    /// Bytes charged against the shared budget (processing and retained).
    pub fn reserved_bytes(&self) -> Option<(usize, usize)> {
        let r = self.inner.resources.lock().unwrap();
        r.shared
            .as_ref()
            .map(|s| (s.reserved_bytes(), s.memory_limit()))
    }
    /// Whether every worker has drained (for a safe shutdown).
    pub fn idle(&self) -> bool {
        self.export_active().is_none() && !self.inner.preview.busy() && !self.inner.playback.busy()
    }
    /// Request a safe shutdown; poll [`Self::idle`] before exiting.
    pub fn shutdown(&self) {
        self.cancel_export();
        self.inner.preview.shutdown();
        self.inner.plan.shutdown();
        self.inner.playback.shutdown();
    }
}
impl Drop for Coordinator {
    fn drop(&mut self) {
        self.shutdown();
        // Release the lock before joining: the export thread takes it too.
        let active = self.inner.export.lock().unwrap().take();
        if let Some(active) = active {
            let _ = active.thread.join();
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
        let lane = std::mem::take(&mut *self.inner.playback.threads.lock().unwrap());
        for worker in lane {
            let _ = worker.join();
        }
    }
}

fn existing(overwrite: bool) -> Existing {
    if overwrite {
        Existing::Replace
    } else {
        Existing::Skip
    }
}
/// Every frame's movie and action; frames outside a sequence are skipped with no output.
fn movie_outputs(
    frames: &[(FrameId, DiscoveredInput)],
    plan: &movie::Plan,
) -> Vec<(FrameId, PathBuf, Action)> {
    let mut outputs = vec![(PathBuf::new(), Action::Skip); frames.len()];
    for m in &plan.movies {
        for &i in &m.members {
            outputs[i] = (m.output.clone(), m.action.clone());
        }
    }
    frames
        .iter()
        .zip(outputs)
        .map(|((id, _), (output, action))| (*id, output, action))
        .collect()
}
/// The submitted inputs, with sequence frames renamed as members of the
/// queue's whole sequences.
fn named(
    frames: &[(FrameId, DiscoveredInput)],
    sequences: &[Arc<Sequence<FrameId>>],
    naming: &Naming,
) -> Result<Vec<DiscoveredInput>> {
    let index: HashMap<_, _> = frames
        .iter()
        .enumerate()
        .map(|(i, (f, _))| (*f, i))
        .collect();
    let mut inputs: Vec<_> = frames.iter().map(|(_, i)| i.clone()).collect();
    let groups = sequence_name::groups(sequences, |f| index.get(&f).copied());
    sequence_name::apply(&mut inputs, naming, &groups)?;
    Ok(inputs)
}
fn named_dng(
    frames: &[(FrameId, DiscoveredInput)],
    sequences: &[Arc<Sequence<FrameId>>],
    naming: &Naming,
    preserve_names: bool,
) -> Result<Vec<DiscoveredInput>> {
    let index: HashMap<_, _> = frames
        .iter()
        .enumerate()
        .map(|(i, (f, _))| (*f, i))
        .collect();
    let mut inputs: Vec<_> = frames.iter().map(|(_, i)| i.clone()).collect();
    let groups = sequence_name::groups(sequences, |f| index.get(&f).copied());
    sequence_name::apply_dng(&mut inputs, naming, &groups, preserve_names)?;
    Ok(inputs)
}
fn run_plan(request: PlanRequest) -> PlanOutcome {
    let inputs: Vec<_> = request.frames.iter().map(|(_, i)| i.clone()).collect();
    let result = if inputs.is_empty() {
        Ok(Vec::new())
    } else if request.movie {
        movie::plan(&inputs, &request.directory, existing(request.overwrite))
            .map(|plan| movie_outputs(&request.frames, &plan))
            .map_err(|e| format!("{e:#}"))
    } else if let Some(preserve) = request.dng_preserve_names {
        named_dng(
            &request.frames,
            &request.sequences,
            &request.naming,
            preserve,
        )
        .and_then(|inputs| {
            output::plan(
                &inputs,
                Destination::Directory(&request.directory),
                existing(request.overwrite),
                Collisions::Reject,
            )
        })
        .map(|plan| {
            request
                .frames
                .iter()
                .zip(plan.entries)
                .map(|((id, _), e)| (*id, e.output, e.action))
                .collect()
        })
        .map_err(|e| format!("{e:#}"))
    } else {
        named(&request.frames, &request.sequences, &request.naming)
            .and_then(|inputs| {
                output::plan(
                    &inputs,
                    Destination::Directory(&request.directory),
                    existing(request.overwrite),
                    Collisions::Reject,
                )
            })
            .map(|plan| {
                request
                    .frames
                    .iter()
                    .zip(plan.entries)
                    .map(|((id, _), e)| (*id, e.output, e.action))
                    .collect()
            })
            .map_err(|e| format!("{e:#}"))
    };
    PlanOutcome {
        revision: request.revision,
        result,
    }
}

/// Neighbours to bring into the preview cache after a preview.
struct Prefetch {
    neighbours: Vec<FrameSource>,
    /// Develop them too: the user is stepping through images. After an edit
    /// they are only decoded, or each pause would start develops that the
    /// next edit waits behind.
    develop: bool,
    effective: Effective,
    keys: StageKeys,
    shared: Arc<SharedResources>,
    backend: Arc<Backend>,
}
/// A finished preview as the cache keeps it.
struct Finished {
    view: Arc<ViewImage>,
    warnings: Vec<String>,
    layout: Layout,
    /// The steps that developed it.
    trace: vkraw_core::trace::Trace,
    backend: String,
    live: Option<Arc<LiveColor>>,
}
/// The image last published. Weak: it stays charged only while the viewer
/// holds it, and it joins the cache as a neighbour when the viewer moves on.
struct Shown {
    source: FrameSource,
    identity: Identity,
    developed: u64,
    image: Weak<PreviewImage>,
}
/// What the preview worker remembers between requests.
#[derive(Default)]
struct PreviewState {
    shown: Option<Shown>,
}

/// Develop one preview, or serve it finished from the cache, otherwise
/// starting from the deepest cached frame its settings allow. Returns the
/// neighbours to prefetch once it succeeded.
fn run_preview(
    inner: &Inner,
    request: PreviewRequest,
    cancel: &Arc<AtomicBool>,
    state: &mut PreviewState,
) -> Option<Prefetch> {
    let PreviewRequest {
        frame,
        source,
        revision,
        effective,
        neighbours,
        presolve,
        gpu_timing,
    } = request;
    let processing_key = effective.processing_key();
    let fail = |message: String| {
        inner.emit(Event::Preview(PreviewEvent::Failed {
            revision,
            frame,
            message,
        }))
    };
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    let (shared, backend) = match inner.resources(&effective) {
        Ok(r) => r,
        Err(e) => {
            fail(format!("{e:#}"));
            return None;
        }
    };
    let keys = stages::stage_keys(&effective);
    let developed = scheduling::backend_keys(keys, backend.compute.as_ref()).developed;
    let neighbours: Vec<_> = neighbours.into_iter().filter(|n| *n != source).collect();
    shared.preview_cache_focus(&source, &neighbours, developed);
    let navigated = state.shown.as_ref().is_none_or(|s| s.source != source);
    let prefetch = |effective, shared, backend| Prefetch {
        neighbours: neighbours.clone(),
        develop: navigated,
        effective,
        keys,
        shared,
        backend,
    };
    // A file that cannot be read is reported by the develop below.
    let identity = source::identity(&source).ok();
    let cached = identity
        .filter(|_| !gpu_timing)
        .and_then(|i| shared.take_developed::<Finished>(&source, i, developed));
    // What was on screen stays one step away: the image left behind unless it
    // shows old settings, or this image's previous settings to go back to.
    if let Some(shown) = &state.shown
        && if navigated {
            shown.developed == developed && neighbours.contains(&shown.source)
        } else {
            shown.developed != developed
        }
        && let Some(image) = shown.image.upgrade()
    {
        let finished = Finished {
            view: image.view.clone(),
            warnings: image.warnings.clone(),
            layout: image.layout,
            trace: image.timings.trace.clone(),
            backend: image.backend.clone(),
            live: image.live.clone(),
        };
        let bytes = finished.view.bytes();
        shared.keep_developed(
            &shown.source,
            shown.identity,
            shown.developed,
            Arc::new(finished),
            bytes,
        );
    }
    let mut publish = |image: PreviewImage| {
        let image = Arc::new(image);
        state.shown = identity.map(|identity| Shown {
            source: source.clone(),
            identity,
            developed,
            image: Arc::downgrade(&image),
        });
        inner.emit(Event::Preview(PreviewEvent::Ready(image)));
    };
    if let Some((finished, retention)) = cached {
        let mut trace = finished.trace.clone();
        trace.cache();
        publish(PreviewImage {
            frame,
            revision,
            processing_key,
            view: finished.view.clone(),
            timings: FrameTimings {
                trace,
                ..FrameTimings::default()
            },
            warnings: finished.warnings.clone(),
            layout: finished.layout,
            backend: finished.backend.clone(),
            processing: effective.processing.clone(),
            start: Some(Boundary::Developed),
            gpu: backend.compute.gpu_status(),
            live: finished.live.clone(),
            _retention: retention,
        });
        return Some(prefetch(effective, shared, backend));
    }
    let schedule = effective.schedule(cancel.clone());
    let batch_active = || inner.batch_backend().is_some();
    let pool = shared.pool();
    // The clip's first frame solves the clip; a failure to decode it leaves
    // this frame to measure, and its own develop to report the file.
    if let Some((slot, first)) = &presolve {
        let _ = pool.install(|| crate::clip_solves::presolve(slot, first, &effective.develop));
    }
    let develop = vkraw_core::develop::DevelopOptions {
        gpu_timing,
        ..effective.develop.clone()
    };
    let result = scheduling::develop_preview_to(
        view_output(&effective),
        &source,
        &develop,
        &effective.exr,
        &schedule,
        backend.compute.as_ref(),
        &shared,
        cancel,
        Some(&CacheUse { keys, retain: true }),
        |developed| {
            let view = pool.install(|| ViewImage::from_developed(developed))?;
            let bytes = view.bytes();
            Ok((view, bytes))
        },
        |stage| {
            inner.emit(Event::Preview(PreviewEvent::Stage {
                revision,
                frame,
                stage,
                batch_active: batch_active(),
            }))
        },
    );
    match result {
        Ok(preview) => {
            publish(PreviewImage {
                frame,
                revision,
                processing_key,
                view: Arc::new(preview.value),
                timings: (&preview.timings).into(),
                warnings: preview.warnings,
                layout: preview.layout,
                backend: backend.describe(),
                processing: effective.processing.clone(),
                start: preview.start,
                gpu: backend.compute.gpu_status(),
                live: LiveColor::new(preview.camera, source.clone(), &effective.develop)
                    .map(Arc::new),
                _retention: preview.retention,
            });
            Some(prefetch(effective, shared, backend))
        }
        // A superseded request reports nothing; its successor follows.
        Err(_) if cancel.load(Ordering::Relaxed) => None,
        Err(e) => {
            fail(format!("{e:#}"));
            None
        }
    }
}

/// What the viewer asks a develop for. A window sharing the processing
/// device draws a developed frame where it was made: no readback, host
/// pyramid or upload, and the pixel inspector reads one texel back. A
/// backend that cannot keep it (the CPU, a frame too large for a texture or
/// for the device memory left) reads it back as usual. A CFA view shows the
/// mosaic's exact samples, so it always comes back to the host.
fn view_output(effective: &Effective) -> vkraw_core::backend::Output {
    if crate::backend::gpu_shared() && effective.develop.cfa.is_none() {
        vkraw_core::backend::Output::Gpu
    } else {
        vkraw_core::backend::Output::Float
    }
}
/// Develop one playback frame. It skips the preview cache: playback frames
/// would evict the viewer's, and without a cache the decoder may defer its
/// work to the GPU. None when cancelled.
fn run_playback_frame(inner: &Inner, job: &LaneJob) -> Option<PlaybackEvent> {
    let LaneJob {
        frame,
        source,
        revision,
        effective,
        cancel,
    } = job;
    let fail = |message: String| PlaybackEvent::Failed {
        revision: *revision,
        frame: *frame,
        message,
    };
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    let (shared, backend) = match inner.resources(effective) {
        Ok(r) => r,
        Err(e) => return Some(fail(format!("{e:#}"))),
    };
    let pool = shared.pool();
    let result = scheduling::develop_preview_to(
        view_output(effective),
        source,
        &effective.develop,
        &effective.exr,
        &effective.schedule(cancel.clone()),
        backend.compute.as_ref(),
        &shared,
        cancel,
        None,
        |developed| {
            let view = pool.install(|| ViewImage::from_developed(developed))?;
            let bytes = view.bytes();
            Ok((view, bytes))
        },
        |_| {},
    );
    match result {
        Ok(preview) => Some(PlaybackEvent::Ready(Arc::new(PreviewImage {
            frame: *frame,
            revision: *revision,
            processing_key: effective.processing_key(),
            view: Arc::new(preview.value),
            timings: (&preview.timings).into(),
            warnings: preview.warnings,
            layout: preview.layout,
            backend: backend.describe(),
            processing: effective.processing.clone(),
            start: preview.start,
            gpu: backend.compute.gpu_status(),
            live: LiveColor::new(preview.camera, source.clone(), &effective.develop).map(Arc::new),
            _retention: preview.retention,
        }))),
        Err(_) if cancel.load(Ordering::Relaxed) => None,
        Err(e) => Some(fail(format!("{e:#}"))),
    }
}

/// Bring neighbours into the preview cache until `cancel`, a request or an
/// export. A neighbour that cannot be prefetched is skipped: viewing it
/// reports its error.
fn run_prefetch(inner: &Inner, prefetch: Prefetch, cancel: &Arc<AtomicBool>) {
    let stop =
        || cancel.load(Ordering::Relaxed) || inner.preview.pending() || inner.export_running();
    for neighbour in &prefetch.neighbours {
        if stop() {
            return;
        }
        let _ = scheduling::prefetch_preview(
            neighbour,
            &prefetch.effective.develop,
            &prefetch.shared,
            cancel,
            prefetch.keys.decoded,
        );
        if prefetch.develop && inner.preview.quiet(PREFETCH_DEVELOP_IDLE) && !stop() {
            let _ = develop_neighbour(inner, &prefetch, neighbour, cancel);
        }
    }
}
/// Develop `neighbour` from its cached decoded frame and keep the result.
fn develop_neighbour(
    inner: &Inner,
    prefetch: &Prefetch,
    neighbour: &FrameSource,
    cancel: &Arc<AtomicBool>,
) -> anyhow::Result<()> {
    let Prefetch {
        effective,
        keys,
        shared,
        backend,
        ..
    } = prefetch;
    let identity = source::identity(neighbour)?;
    let key = scheduling::backend_keys(*keys, backend.compute.as_ref()).developed;
    if shared.has_developed(neighbour, identity, key)
        || !shared.has_decoded(neighbour, identity, keys.decoded)
    {
        return Ok(());
    }
    *inner.prefetching.lock().unwrap() = Some((neighbour.clone(), effective.processing_key()));
    let pool = shared.pool();
    let result = scheduling::prefetch_develop(
        view_output(effective),
        neighbour,
        &effective.develop,
        &effective.exr,
        &effective.schedule(cancel.clone()),
        backend.compute.as_ref(),
        shared,
        cancel,
        *keys,
        |developed| {
            let view = pool.install(|| ViewImage::from_developed(developed))?;
            let bytes = view.bytes();
            Ok((view, bytes))
        },
    );
    *inner.prefetching.lock().unwrap() = None;
    let preview = result?;
    let (bytes, value) = (preview.value.bytes(), preview.value);
    drop(preview.retention);
    let finished = Finished {
        view: Arc::new(value),
        warnings: preview.warnings,
        layout: preview.layout,
        trace: preview.timings.trace,
        backend: backend.describe(),
        live: LiveColor::new(preview.camera, neighbour.clone(), &effective.develop).map(Arc::new),
    };
    shared.keep_developed(neighbour, identity, key, Arc::new(finished), bytes);
    Ok(())
}

/// Whether a frame stopped because its run was cancelled.
fn is_cancelled(e: &anyhow::Error) -> bool {
    e.downcast_ref::<scheduling::Cancelled>().is_some()
}

fn run_export(inner: &Inner, spec: RunSpec, cancel: Arc<AtomicBool>, running: Arc<AtomicBool>) {
    let run = spec.id;
    let reject = |message: String| {
        running.store(false, Ordering::Release);
        inner.emit(Event::Export(ExportEvent::Rejected { run, message }));
    };
    inner.emit(Event::Export(ExportEvent::Preflight { run }));
    let start = Instant::now();
    if spec.frames.is_empty() {
        return reject("no frames to export".into());
    }
    // A clip's frames share one file: report it once.
    let missing: Vec<_> = spec
        .frames
        .iter()
        .map(|(_, i)| &i.source.path)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .filter(|p| !p.is_file())
        .map(|p| p.display().to_string())
        .collect();
    if !missing.is_empty() {
        return reject(format!(
            "{} source file(s) are missing: {}",
            missing.len(),
            missing.join(", ")
        ));
    }
    let inputs: Vec<_> = spec.frames.iter().map(|(_, i)| i.clone()).collect();
    if let Some(options) = &spec.effective.movie {
        return run_movies(inner, &spec, &inputs, options, cancel, running, start);
    }
    if let Some(options) = &spec.effective.dng {
        return run_dng(inner, &spec, options, cancel, running, start);
    }
    let plan =
        match named(&spec.frames, &spec.sequences, &spec.effective.naming).and_then(|inputs| {
            output::plan(
                &inputs,
                Destination::Directory(&spec.directory),
                existing(spec.effective.exr.overwrite),
                Collisions::Reject,
            )
        }) {
            Ok(plan) => plan,
            Err(e) => return reject(format!("{e:#}")),
        };
    // Strict collisions keep one entry per input, in input order.
    let mut writes = Vec::new();
    let mut skipped = Vec::new();
    for ((id, _), entry) in spec.frames.iter().zip(&plan.entries) {
        match entry.action {
            Action::Write => writes.push((*id, entry.output.clone())),
            Action::Skip => skipped.push((*id, entry.output.clone())),
        }
    }
    // A JPEG export reads its LUT once, before anything runs.
    let jpeg = match &spec.effective.jpeg {
        Some(jpeg) if !writes.is_empty() => match jpeg.display.transform() {
            Ok(transform) => Some((&jpeg.settings, Arc::new(transform))),
            Err(e) => return reject(format!("{e:#}")),
        },
        _ => None,
    };
    let (shared, backend) = if writes.is_empty() {
        (None, None)
    } else {
        match inner.resources(&spec.effective) {
            Ok((shared, backend)) => (Some(shared), Some(backend)),
            Err(e) => return reject(format!("{e:#}")),
        }
    };
    if let Err(e) = plan.create_directories() {
        return reject(format!("{e:#}"));
    }
    if let Some(active) = inner.export.lock().unwrap().as_mut() {
        active.backend = backend.clone();
    }
    inner.emit(Event::Export(ExportEvent::Started {
        run,
        writes: writes.clone(),
        skipped: skipped.clone(),
        backend: backend.as_ref().map_or("none".into(), |b| b.describe()),
    }));
    let mut summary = RunSummary {
        submitted: spec.frames.len(),
        skipped: skipped.len(),
        ..Default::default()
    };
    if let (Some(shared), Some(backend)) = (shared, backend) {
        let jobs = plan.jobs();
        let schedule = spec.effective.schedule(cancel.clone());
        let sources: std::collections::HashMap<_, _> = spec
            .frames
            .iter()
            .map(|(id, input)| (*id, &input.source))
            .collect();
        let develop = match &spec.lateral_ca_source {
            Some(source) => spec.effective.sequence_develop(|| source.clone()),
            None => spec
                .effective
                .export_develop(spec.sequences.iter().map(|s| {
                    s.members
                        .iter()
                        .filter_map(|m| sources.get(&m.id).map(|&source| source.clone()))
                })),
        };
        crate::clip_solves::presolve_sequences(
            &develop,
            spec.sequences
                .iter()
                .filter_map(|s| sources.get(&s.members.first()?.id).copied()),
        );
        let on_event = |event: CoreEvent<'_>| match event {
            CoreEvent::Stage { index, stage } => inner.emit(Event::Export(ExportEvent::Stage {
                run,
                frame: writes[index].0,
                stage,
            })),
            CoreEvent::Frame(report) => {
                let outcome = match &report.result {
                    Ok(t) => FrameOutcome::Succeeded(t.into()),
                    Err(e) if cancel.load(Ordering::Relaxed) && is_cancelled(e) => {
                        FrameOutcome::Cancelled
                    }
                    Err(e) => FrameOutcome::Failed(format!(
                        "{}: {e:#} (backend {})",
                        report.job.input,
                        backend.describe()
                    )),
                };
                match &outcome {
                    FrameOutcome::Succeeded(_) => summary.succeeded += 1,
                    FrameOutcome::Failed(_) => summary.failed += 1,
                    FrameOutcome::Cancelled => summary.cancelled += 1,
                }
                inner.emit(Event::Export(ExportEvent::Frame {
                    run,
                    frame: writes[report.index].0,
                    output: report.job.output.clone(),
                    outcome,
                }));
            }
        };
        let result = match &jpeg {
            Some((settings, transform)) => vkraw_core::jpeg::run(
                &jobs,
                &develop,
                settings,
                transform,
                spec.effective.exr.overwrite,
                &schedule,
                backend.compute.as_ref(),
                Some(&shared),
                on_event,
            ),
            None => scheduling::run_with_events(
                &jobs,
                &develop,
                &spec.effective.exr,
                &schedule,
                backend.compute.as_ref(),
                Some(&shared),
                on_event,
            ),
        };
        match result {
            Ok(report) => {
                summary.peak_reserved_bytes = report.peak_reserved_bytes;
                summary.peak_inflight = report.peak_inflight;
            }
            Err(e) => {
                // Nothing ran: every write fails with the scheduler's reason.
                for (id, output) in &writes {
                    summary.failed += 1;
                    inner.emit(Event::Export(ExportEvent::Frame {
                        run,
                        frame: *id,
                        output: output.clone(),
                        outcome: FrameOutcome::Failed(format!("{e:#}")),
                    }));
                }
            }
        }
    }
    summary.elapsed = start.elapsed();
    summary.cancel_requested = cancel.load(Ordering::Relaxed);
    running.store(false, Ordering::Release);
    inner.emit(Event::Export(ExportEvent::Finished { run, summary }));
}

/// [`run_export`] for ProRes: one movie per sequence, run one after another on the
/// shared resources. Frames outside every sequence are skipped with a note.
fn run_movies(
    inner: &Inner,
    spec: &RunSpec,
    inputs: &[DiscoveredInput],
    options: &crate::settings::MovieOptions,
    cancel: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    start: Instant,
) {
    let run = spec.id;
    let reject = |message: String| {
        running.store(false, Ordering::Release);
        inner.emit(Event::Export(ExportEvent::Rejected { run, message }));
    };
    let plan = match movie::plan(
        inputs,
        &spec.directory,
        existing(spec.effective.exr.overwrite),
    ) {
        Ok(plan) => plan,
        Err(e) => return reject(format!("{e:#}")),
    };
    if plan.movies.is_empty() {
        return reject(format!(
            "ProRes export makes movies of image sequences, and none of the {} frame(s) belongs to one",
            inputs.len()
        ));
    }
    let outputs = movie_outputs(&spec.frames, &plan);
    let (writes, skipped): (Vec<_>, Vec<_>) = outputs
        .into_iter()
        .partition(|(_, _, action)| *action == Action::Write);
    let writes: Vec<_> = writes.into_iter().map(|(id, o, _)| (id, o)).collect();
    let skipped: Vec<_> = skipped.into_iter().map(|(id, o, _)| (id, o)).collect();
    let resources = if writes.is_empty() {
        None
    } else {
        let transform = match options.display.transform() {
            Ok(transform) => std::sync::Arc::new(transform),
            Err(e) => return reject(format!("{e:#}")),
        };
        match inner.resources(&spec.effective) {
            Ok((shared, backend)) => Some((shared, backend, transform)),
            Err(e) => return reject(format!("{e:#}")),
        }
    };
    if let Err(e) = plan.create_directories() {
        return reject(format!("{e:#}"));
    }
    let backend = resources.as_ref().map(|(_, b, _)| b.clone());
    if let Some(active) = inner.export.lock().unwrap().as_mut() {
        active.backend = backend.clone();
    }
    inner.emit(Event::Export(ExportEvent::Started {
        run,
        writes: writes.clone(),
        skipped: skipped.clone(),
        backend: backend.as_ref().map_or("none".into(), |b| b.describe()),
    }));
    let mut summary = RunSummary {
        submitted: spec.frames.len(),
        skipped: skipped.len(),
        ..Default::default()
    };
    if !plan.standalone.is_empty() {
        summary.notes.push(format!(
            "{} frame(s) outside any image sequence were skipped: ProRes export makes one movie per sequence",
            plan.standalone.len()
        ));
    }
    if let Some((shared, backend, transform)) = resources {
        let schedule = spec.effective.schedule(cancel.clone());
        let develop = match &spec.lateral_ca_source {
            Some(source) => spec.effective.sequence_develop(|| source.clone()),
            None => spec.effective.export_develop(
                plan.movies
                    .iter()
                    .map(|m| m.members.iter().map(|&i| inputs[i].source.clone())),
            ),
        };
        crate::clip_solves::presolve_sequences(
            &develop,
            plan.movies
                .iter()
                .filter(|m| m.action == Action::Write)
                .filter_map(|m| Some(&inputs[*m.members.first()?].source)),
        );
        for m in plan.movies.iter().filter(|m| m.action == Action::Write) {
            let frame = |index: usize| spec.frames[m.members[index]].0;
            let jobs: Vec<_> = m
                .members
                .iter()
                .map(|&i| scheduling::Job {
                    input: inputs[i].source.clone(),
                    output: m.output.clone(),
                })
                .collect();
            if cancel.load(Ordering::Relaxed) {
                for index in 0..jobs.len() {
                    summary.cancelled += 1;
                    inner.emit(Event::Export(ExportEvent::Frame {
                        run,
                        frame: frame(index),
                        output: m.output.clone(),
                        outcome: FrameOutcome::Cancelled,
                    }));
                }
                continue;
            }
            let mut outcomes = vec![None; jobs.len()];
            let result = vkraw_core::prores::movie::run(
                &vkraw_core::prores::movie::Movie {
                    jobs: &jobs,
                    slots: &m.slots,
                    frames: m.frames,
                    output: &m.output,
                    overwrite: spec.effective.exr.overwrite,
                },
                &develop,
                &vkraw_core::prores::encode::Settings {
                    rate: options.rate_of(m.rate),
                    ..options.settings
                },
                &transform,
                &schedule,
                backend.compute.as_ref(),
                Some(&shared),
                |event| match event {
                    CoreEvent::Stage { index, stage } => {
                        inner.emit(Event::Export(ExportEvent::Stage {
                            run,
                            frame: frame(index),
                            stage,
                        }))
                    }
                    CoreEvent::Frame(report) => {
                        let outcome = match &report.result {
                            Ok(t) => FrameOutcome::Succeeded(t.into()),
                            Err(e) if cancel.load(Ordering::Relaxed) && is_cancelled(e) => {
                                FrameOutcome::Cancelled
                            }
                            Err(e) => FrameOutcome::Failed(format!(
                                "{}: {e:#} (backend {}); the movie shows black",
                                report.job.input,
                                backend.describe()
                            )),
                        };
                        outcomes[report.index] = Some(outcome.clone());
                        inner.emit(Event::Export(ExportEvent::Frame {
                            run,
                            frame: frame(report.index),
                            output: m.output.clone(),
                            outcome,
                        }));
                    }
                },
            );
            match result {
                Ok(report) => {
                    summary.peak_reserved_bytes = summary
                        .peak_reserved_bytes
                        .max(report.batch.peak_reserved_bytes);
                    summary.peak_inflight = summary.peak_inflight.max(report.batch.peak_inflight);
                    for outcome in outcomes.iter().flatten() {
                        match outcome {
                            FrameOutcome::Succeeded(_) => summary.succeeded += 1,
                            FrameOutcome::Failed(_) => summary.failed += 1,
                            FrameOutcome::Cancelled => summary.cancelled += 1,
                        }
                    }
                    if !report.black.is_empty() {
                        summary.notes.push(format!(
                            "{}: {} of {} frame(s) are black (numbering gaps or failed frames)",
                            m.output.display(),
                            report.black.len(),
                            m.frames
                        ));
                    }
                }
                Err(e) => {
                    // No movie was published: every frame of it failed or was cancelled.
                    let cancelled = cancel.load(Ordering::Relaxed);
                    for index in 0..jobs.len() {
                        let outcome = if cancelled {
                            summary.cancelled += 1;
                            FrameOutcome::Cancelled
                        } else {
                            summary.failed += 1;
                            FrameOutcome::Failed(format!("{}: {e:#}", m.output.display()))
                        };
                        inner.emit(Event::Export(ExportEvent::Frame {
                            run,
                            frame: frame(index),
                            output: m.output.clone(),
                            outcome,
                        }));
                    }
                }
            }
        }
    }
    summary.elapsed = start.elapsed();
    summary.cancel_requested = cancel.load(Ordering::Relaxed);
    running.store(false, Ordering::Release);
    inner.emit(Event::Export(ExportEvent::Finished { run, summary }));
}

/// [`run_export`] for DNG recompression: runs on CPU workers governed by
/// [`SharedResources`] without allocating a GPU compute backend, resolving
/// sequence-wide XLog LUTs and per-clip `BaselineExposure` values.
fn run_dng(
    inner: &Inner,
    spec: &RunSpec,
    options: &DngExportOptions,
    cancel: Arc<AtomicBool>,
    running: Arc<AtomicBool>,
    start: Instant,
) {
    struct RunningGuard {
        running: Arc<AtomicBool>,
        started: bool,
        finished: bool,
        inner: Option<(mpsc::Sender<Event>, Repaint, u64)>,
        pending_writes: Vec<(FrameId, PathBuf)>,
        summary: RunSummary,
    }
    impl RunningGuard {
        fn mark_done(&mut self, frame: FrameId) {
            if let Some(pos) = self.pending_writes.iter().position(|(id, _)| *id == frame) {
                self.pending_writes.swap_remove(pos);
            }
        }
    }
    impl Drop for RunningGuard {
        fn drop(&mut self) {
            self.running.store(false, Ordering::Release);
            if !self.finished
                && let Some((tx, repaint, run)) = self.inner.take()
            {
                if self.started {
                    let msg = "internal panic during DNG export".to_owned();
                    for (frame, output) in self.pending_writes.drain(..) {
                        self.summary.failed += 1;
                        let _ = tx.send(Event::Export(ExportEvent::Frame {
                            run,
                            frame,
                            output,
                            outcome: FrameOutcome::Failed(msg.clone()),
                        }));
                    }
                    self.summary.notes.push(msg);
                    let _ = tx.send(Event::Export(ExportEvent::Finished {
                        run,
                        summary: std::mem::take(&mut self.summary),
                    }));
                } else {
                    let _ = tx.send(Event::Export(ExportEvent::Rejected {
                        run,
                        message: "internal panic during DNG export".into(),
                    }));
                }
                repaint();
            }
        }
    }

    use vkraw_core::{
        color::exposure::ClipExposure,
        dng::{self, BaselineExposurePolicy, BatchJob, BatchOutcome, SequenceEncoding},
    };
    let run = spec.id;
    let mut guard = RunningGuard {
        running: Arc::clone(&running),
        started: false,
        finished: false,
        inner: Some((inner.events.clone(), Arc::clone(&inner.repaint), run)),
        pending_writes: Vec::new(),
        summary: RunSummary::default(),
    };
    let reject = |guard: &mut RunningGuard, message: String| {
        guard.finished = true;
        running.store(false, Ordering::Release);
        inner.emit(Event::Export(ExportEvent::Rejected { run, message }));
    };
    let overwrite = options.options.overwrite;
    let plan = match named_dng(
        &spec.frames,
        &spec.sequences,
        &spec.effective.naming,
        options.preserve_names,
    )
    .and_then(|inputs| {
        output::plan(
            &inputs,
            Destination::Directory(&spec.directory),
            existing(overwrite),
            Collisions::Reject,
        )
    }) {
        Ok(plan) => plan,
        Err(e) => return reject(&mut guard, format!("{e:#}")),
    };

    // Map each submitted FrameId to its sequence index in `spec.sequences`.
    let mut seq_of: HashMap<FrameId, usize> = HashMap::new();
    for (seq_idx, seq) in spec.sequences.iter().enumerate() {
        for m in &seq.members {
            seq_of.insert(m.id, seq_idx);
        }
    }

    let seq_count = spec.sequences.len();
    let planned_sidecars = if options.copy_sidecars {
        let items: Vec<ScopeItem<'_>> = spec
            .frames
            .iter()
            .zip(&plan.entries)
            .map(|((frame_id, input), entry)| {
                let seq_idx = seq_of.get(frame_id).copied();
                let (is_clip, total) = seq_idx.map_or((false, 0), |s| {
                    (spec.sequences[s].key.clip, spec.sequences[s].members.len())
                });
                ScopeItem {
                    source_path: &input.source.path,
                    output_path: &entry.output,
                    sequence: seq_idx,
                    is_clip,
                    sequence_total_members: total,
                }
            })
            .collect();
        let scopes = sidecars::build_scopes(&items, seq_count);
        let frame_outputs: Vec<PathBuf> = plan.entries.iter().map(|e| e.output.clone()).collect();
        match sidecars::plan(&scopes, &frame_outputs, overwrite) {
            Ok(p) => p,
            Err(e) => return reject(&mut guard, format!("{e:#}")),
        }
    } else {
        Vec::new()
    };

    let mut writes = Vec::new();
    let mut skipped = Vec::new();
    let mut succeeded_groups: HashSet<usize> = HashSet::new();
    for (idx, ((id, _), entry)) in spec.frames.iter().zip(&plan.entries).enumerate() {
        let group = seq_of.get(id).copied().unwrap_or(seq_count + idx);
        match entry.action {
            Action::Write => writes.push((*id, entry.output.clone())),
            Action::Skip => {
                skipped.push((*id, entry.output.clone()));
                succeeded_groups.insert(group);
            }
        }
    }

    let shared = if writes.is_empty() {
        None
    } else {
        match inner.shared_resources(&spec.effective) {
            Ok(shared) => Some(shared),
            Err(e) => return reject(&mut guard, format!("{e:#}")),
        }
    };
    if let Err(e) = plan.create_directories() {
        return reject(&mut guard, format!("{e:#}"));
    }

    guard.started = true;
    guard.pending_writes = writes.clone();
    guard.summary = RunSummary {
        submitted: spec.frames.len(),
        skipped: skipped.len(),
        ..Default::default()
    };
    inner.emit(Event::Export(ExportEvent::Started {
        run,
        writes: writes.clone(),
        skipped: skipped.clone(),
        backend: "dng (cpu)".into(),
    }));

    if let Some(shared) = shared {
        // Resolve one SequenceEncoding per sequence from its deterministic
        // full-sequence anchor under shared admission and cancellation.
        let frame_sources: HashMap<FrameId, &FrameSource> = spec
            .frames
            .iter()
            .map(|(id, input)| (*id, &input.source))
            .collect();
        let active_seqs: HashSet<usize> = spec
            .frames
            .iter()
            .zip(&plan.entries)
            .filter(|(_, e)| e.action == Action::Write)
            .filter_map(|((id, _), _)| seq_of.get(id).copied())
            .collect();

        let mut seq_encodings: Vec<Option<Result<Arc<SequenceEncoding>, String>>> =
            vec![None; seq_count];
        if !options.options.quantization.is_preserve() {
            for (seq_idx, slot) in seq_encodings.iter_mut().enumerate() {
                if !active_seqs.contains(&seq_idx) {
                    continue;
                }
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let anchor = spec
                    .sequence_anchors
                    .get(seq_idx)
                    .and_then(|a| a.as_ref())
                    .or_else(|| {
                        spec.sequences[seq_idx]
                            .members
                            .iter()
                            .find_map(|m| frame_sources.get(&m.id).copied())
                    });
                if let Some(src) = anchor {
                    let res = SequenceEncoding::resolve_from_source_admitted(
                        src,
                        options.options.quantization,
                        &shared,
                        &cancel,
                    )
                    .map(Arc::new)
                    .map_err(|e| format!("{e:#}"));
                    *slot = Some(res);
                }
            }
        }

        let mut jobs = Vec::with_capacity(writes.len());
        let mut job_meta: Vec<(FrameId, usize)> = Vec::with_capacity(writes.len());
        for (idx, ((frame_id, _), entry)) in spec.frames.iter().zip(&plan.entries).enumerate() {
            if entry.action != Action::Write {
                continue;
            }
            let seq_idx = seq_of.get(frame_id).copied();
            let group = seq_idx.unwrap_or(seq_count + idx);

            if cancel.load(Ordering::Relaxed) {
                guard.summary.cancelled += 1;
                guard.mark_done(*frame_id);
                inner.emit(Event::Export(ExportEvent::Frame {
                    run,
                    frame: *frame_id,
                    output: entry.output.clone(),
                    outcome: FrameOutcome::Cancelled,
                }));
                continue;
            }

            let sequence = match seq_idx.and_then(|s| seq_encodings[s].as_ref()) {
                Some(Ok(enc)) => Some(Arc::clone(enc)),
                Some(Err(err)) => {
                    guard.summary.failed += 1;
                    guard.mark_done(*frame_id);
                    inner.emit(Event::Export(ExportEvent::Frame {
                        run,
                        frame: *frame_id,
                        output: entry.output.clone(),
                        outcome: FrameOutcome::Failed(format!(
                            "sequence quantization anchor failed: {err}"
                        )),
                    }));
                    continue;
                }
                None => None,
            };

            let mut frame_opts = options.options.clone();
            frame_opts.baseline_exposure = if options.write_baseline_exposure {
                match spec.effective.develop.for_frame(&entry.input).clip_exposure {
                    ClipExposure::Metadata => BaselineExposurePolicy::Preserve,
                    ClipExposure::Off => BaselineExposurePolicy::Set(0.0),
                    ClipExposure::Custom(ev) => BaselineExposurePolicy::Set(ev),
                }
            } else {
                BaselineExposurePolicy::Preserve
            };
            jobs.push(BatchJob {
                source: entry.input.clone(),
                output: entry.output.clone(),
                options: frame_opts,
                sequence,
            });
            job_meta.push((*frame_id, group));
        }

        let batch = dng::run_batch(&jobs, &shared, &cancel, |idx, outcome| {
            let (frame_id, group) = job_meta[idx];
            let output = jobs[idx].output.clone();
            let frame_outcome = match outcome {
                BatchOutcome::Succeeded(r) => {
                    guard.summary.succeeded += 1;
                    succeeded_groups.insert(group);
                    FrameOutcome::Succeeded(FrameTimings {
                        decode: r.decode,
                        encode: r.quantize + r.encode,
                        warnings: r.warnings.clone(),
                        ..Default::default()
                    })
                }
                BatchOutcome::Failed(err) => {
                    guard.summary.failed += 1;
                    FrameOutcome::Failed(err.clone())
                }
                BatchOutcome::Cancelled => {
                    guard.summary.cancelled += 1;
                    FrameOutcome::Cancelled
                }
            };
            guard.mark_done(frame_id);
            inner.emit(Event::Export(ExportEvent::Frame {
                run,
                frame: frame_id,
                output,
                outcome: frame_outcome,
            }));
        });
        if batch.input_bytes > 0 && batch.output_bytes > 0 {
            let ratio = 100.0 * (batch.output_bytes as f64) / (batch.input_bytes as f64);
            guard.summary.notes.push(format!(
                "DNG size: {:.2} MB -> {:.2} MB ({ratio:.1}%)",
                batch.input_bytes as f64 / 1e6,
                batch.output_bytes as f64 / 1e6
            ));
        }
    }

    if !cancel.load(Ordering::Relaxed) && !planned_sidecars.is_empty() {
        let sc = sidecars::execute(&planned_sidecars, &succeeded_groups, overwrite, &cancel);
        if sc.copied > 0 || sc.skipped > 0 {
            guard.summary.notes.push(format!(
                "Sidecars: {} copied, {} skipped",
                sc.copied, sc.skipped
            ));
        }
        for err in sc.errors {
            guard.summary.notes.push(format!("Sidecar error: {err}"));
        }
    }

    guard.summary.elapsed = start.elapsed();
    guard.summary.cancel_requested = cancel.load(Ordering::Relaxed);
    let summary = std::mem::take(&mut guard.summary);
    guard.finished = true;
    running.store(false, Ordering::Release);
    inner.emit(Event::Export(ExportEvent::Finished { run, summary }));
}
