//! The main window: viewer, queue, settings, output planning and batch status.
mod transport;
use crate::{
    dialogs::{Dialogs, Request},
    queue_ui::QueueView,
    render::ImageRenderer,
    settings_ui::{self, SettingsView},
    viewer_ui::{self, ClipExposureStatus, ViewerShared},
};
use eframe::egui;
use std::{
    collections::{BTreeMap, HashMap},
    path::PathBuf,
    sync::{Arc, Mutex, mpsc},
    time::{Duration, Instant},
};
use vkraw_app::{
    clip_exposure::{ClipExposureView, ClipExposures, ClipKey},
    clip_range::ClipRanges,
    clip_solves::ClipSolves,
    coordinator::{
        Coordinator, Event, ExportEvent, FrameOutcome, FrameTimings, PlanOutcome, PlanRequest,
        PreviewRequest, RunKind, RunSpec, RunSummary,
    },
    import::{ImportEvent, ImportKind, Importer},
    output::Action,
    persist,
    queue::{Added, FrameId, NodeKey, Queue, Status},
    registry::Registries,
    sequence_name::Naming,
    settings::{Effective, Issue, LateralCaMode, Settings},
    units,
    viewer::ViewTarget,
};
use vkraw_core::{
    color::exposure::ClipExposure,
    image::PixelAspect,
    lateral_ca::Solve,
    raw,
    source::{self, FrameSource},
};

/// The command-line options applying `solve`, measured on `name`, after a
/// comment saying what they are: ready to paste into a shell.
pub fn solve_clipboard_text(name: &str, solve: &Solve) -> String {
    format!(
        "# vkraw lateral CA solve measured on {name}: ten dimensionless numbers about the \
         sensor centre\n\
         # (red k0 k1 k2 tx ty, then blue), so it serves every frame shot with this lens, \
         whatever the crop.\n\
         --lateral-ca fixed --lateral-ca-model \"{solve}\"\n"
    )
}

/// Outputs are replanned this long after the last queue or settings change.
const PLAN_DEBOUNCE: Duration = Duration::from_millis(300);
/// While a control is held or focused, previews wait this long after an edit.
const EDIT_DEBOUNCE: Duration = Duration::from_millis(150);
/// Frames shown within this long of each other, by keys or clicks, are
/// previewed cheaply until the target stays put this long ([`vkraw_app::scrub`]).
const BROWSE_SETTLE: Duration = Duration::from_millis(350);
/// Repaint interval while scans, batches or a pending plan change state.
const BUSY_REPAINT: Duration = Duration::from_millis(250);
/// How long after a change a plan counts as pending.
const PLAN_PENDING: Duration = Duration::from_millis(400);
/// A changed session is saved this long after the last save; Ctrl+S and
/// leaving the application save at once.
const AUTOSAVE_INTERVAL: Duration = Duration::from_secs(30);
/// What the session's save does in this frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SaveNow {
    /// Nothing to save.
    No,
    /// A change waits for the interval: look again after this long.
    Wait(Duration),
    Yes,
}
/// Whether to save a session that `changed` since its last save, which was
/// `since` ago; `asked` is the user's own request, which never waits.
pub(crate) fn save_now(changed: bool, asked: bool, since: Duration) -> SaveNow {
    match (asked, changed) {
        (true, _) => SaveNow::Yes,
        (false, false) => SaveNow::No,
        (false, true) if since >= AUTOSAVE_INTERVAL => SaveNow::Yes,
        (false, true) => SaveNow::Wait(AUTOSAVE_INTERVAL - since),
    }
}
/// How often quitting checks that in-flight work has finished.
const QUIT_POLL: Duration = Duration::from_millis(100);
/// The log keeps at most this many entries, dropping the oldest in blocks.
const LOG_LIMIT: usize = 5000;
const LOG_DROP: usize = 1000;
/// The extension of every vkraw file, a session (the project) or a preset:
/// TOML text that vkraw-gui opens.
pub const FILE_EXTENSION: &str = "vkraw";
/// Default width of the process and output settings columns.
const SETTINGS_WIDTH: f32 = 430.;
const QUEUE_WIDTH: f32 = 440.;
const OUTPUT_HEIGHT: f32 = 320.;
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Info,
    Warning,
    Error,
}
pub struct LogEntry {
    pub level: Level,
    /// Since the application started.
    pub time: Duration,
    pub text: String,
}
/// The last export result of a frame, for its details.
#[derive(Clone, Default)]
pub struct FrameRecord {
    pub run: u64,
    pub output: Option<PathBuf>,
    pub timings: Option<FrameTimings>,
    pub message: Option<String>,
}
/// The submission in progress or most recently finished.
pub struct RunView {
    pub id: u64,
    pub kind: RunKind,
    pub(crate) submitted: usize,
    pub started: Instant,
    pub writes: HashMap<FrameId, PathBuf>,
    pub preflight: bool,
    pub(crate) succeeded: usize,
    pub(crate) failed: usize,
    pub(crate) skipped: usize,
    pub cancelled: usize,
    pub backend: String,
    pub cancelling: bool,
    pub finished: Option<RunSummary>,
    pub processing_key: u64,
    pub export_key: u64,
    pub captured: Vec<(String, String)>,
}
impl RunView {
    pub fn terminal(&self) -> usize {
        self.succeeded + self.failed + self.skipped + self.cancelled
    }
}
/// The state a saved session records, compared instead of tracking each
/// change. Statuses are saved when a run finishes.
#[derive(PartialEq)]
struct SessionVersion {
    queue: u64,
    settings: u64,
    run: Option<(u64, bool)>,
    output: Option<PathBuf>,
    display: vkraw_app::display::Display,
    geometry: Option<vkraw_app::persist::Geometry>,
    viewer_open: bool,
    clip_ranges: ClipRanges,
}
/// What the clip exposure control shows and acts on.
pub struct ClipExposureRow {
    /// The viewed clip, as the queue names it.
    pub name: String,
    /// What a choice applies to: the clip file or the whole file sequence.
    pub key: ClipKey,
    pub view: ClipExposureView,
    /// The exposure the source records, once the frame has loaded.
    pub recorded: Option<f64>,
    /// Why it cannot be changed now.
    pub disabled: Option<&'static str>,
}
/// Command-line choices applied once the window starts.
#[derive(Default)]
pub struct Startup {
    pub detect_sequences: Option<bool>,
    pub output: Option<PathBuf>,
    pub view: Option<PathBuf>,
    /// Neither restore nor save a session.
    pub ephemeral: bool,
}
#[derive(Default)]
pub struct ScanStatus {
    pub active: usize,
    pub folders: usize,
    pub files: usize,
    pub added: usize,
    pub duplicates: usize,
    pub unsupported: usize,
    pub errors: usize,
}
#[derive(Default)]
pub struct PlanView {
    pub revision: u64,
    pub requested: Option<(u64, u64, Naming, Option<PathBuf>)>,
    pub outcome: Option<PlanOutcome>,
    pub outputs: HashMap<FrameId, (PathBuf, Action)>,
    pub changed_at: Option<Instant>,
}

/// A frame's headers, read away from the UI thread.
enum ShotRead {
    Reading(mpsc::Receiver<Result<raw::ShotInfo, String>>),
    Done(Result<raw::ShotInfo, String>),
}
/// Where an import came from.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ImportSource {
    Paths,
    /// One pattern, expanded as the command line does.
    Glob,
    /// Dropped on the viewer, which reports the result.
    ViewerDrop,
}
/// A shown LUT's colorspace id and file.
type LutKey = (&'static str, PathBuf);
pub struct VKrawApp {
    started: Instant,
    pub registries: Registries,
    pub settings: Settings,
    pub effective: Result<Effective, Vec<Issue>>,
    /// Typed text that does not parse yet, by descriptor id.
    pub field_errors: HashMap<String, String>,
    pub compatibility: Vec<String>,
    last_edit: Instant,
    /// How each clip is developed while scrubbing, found once.
    /// The frame last targeted, when it last changed, and until when changes
    /// in quick succession keep previews cheap.
    browse_target: Option<FrameId>,
    browse_changed: Instant,
    browse_until: Option<Instant>,
    scrub_plans: BTreeMap<ClipKey, Option<vkraw_app::scrub::Plan>>,
    /// The last scrubbing settings, for the settings revision and clip.
    scrub_effective: Option<(u64, ClipKey, Option<Effective>)>,
    pub queue: Queue,
    /// Exposures chosen for individual clips, kept in the session.
    pub clip_exposures: ClipExposures,
    /// In and out points chosen for clips, saved with the session.
    pub clip_ranges: ClipRanges,
    pub queue_view: QueueView,
    pub settings_view: SettingsView,
    records: HashMap<FrameId, FrameRecord>,
    pub output_directory: Option<PathBuf>,
    pub plan: PlanView,
    pub(crate) coordinator: Coordinator,
    pub run: Option<RunView>,
    next_run: u64,
    scans: Vec<Importer>,
    pub(crate) scan_tx: mpsc::Sender<(ImportSource, ImportEvent)>,
    scan_rx: mpsc::Receiver<(ImportSource, ImportEvent)>,
    scan: ScanStatus,
    log: Vec<LogEntry>,
    show_log: bool,
    pub(crate) viewer: Arc<Mutex<ViewerShared>>,
    pub dialogs: Dialogs,
    pub details: Option<FrameId>,
    /// The headers of the frame whose details are shown, read once.
    shot_info: Option<(FrameId, ShotRead)>,
    about: bool,
    glob_entry: Option<String>,
    session_path: Option<PathBuf>,
    /// Bumped by [`Self::settings_changed`].
    settings_revision: u64,
    /// What the session file last saved records; None saves at the next
    /// autosave.
    saved: Option<SessionVersion>,
    last_save: Instant,
    /// The user asked for the session to be saved now (Ctrl+S).
    save_asked: bool,
    saving: Option<std::thread::JoinHandle<()>>,
    confirm_close: bool,
    quitting: bool,
    render_info: String,
    pub render_state: Option<egui_wgpu::RenderState>,
    /// Reports late frames with `VKRAW_FRAME_LOG` set.
    frame_log: Option<crate::frame_log::FrameLog>,
    pub last_directory: Option<PathBuf>,
    pub(crate) pending_view: Option<PathBuf>,
    /// The viewer frame the queue selection was last matched to.
    synced_target: Option<FrameId>,
    /// The preview LUT the viewer shows: its shaper colorspace and file, and the loaded LUT or error.
    viewer_lut: Option<(LutKey, Result<Arc<crate::render::ViewerLut>, String>)>,
    /// The docked viewer's area in the last frame; its keys take precedence there.
    pub(crate) docked_viewer: Option<egui::Rect>,
    /// The frame last viewed in each sequence, to return to it.
    clip_frames: HashMap<vkraw_app::sequence::Key, FrameId>,
    /// The lateral CA solve each sequence's frames share, filled by the
    /// first preview or export of the clip and reset by *Solve current frame*.
    pub clip_solves: ClipSolves,
    /// A frame whose next preview measures its own lateral CA for its clip,
    /// after a reset, instead of the clip's first frame.
    measure_viewed: Option<FrameId>,
    /// The clip or sequence playing, if any ([`transport`]).
    playing: Option<transport::Playing>,
    dragging: Option<transport::Dragging>,
    /// The rate each clip played records, read once.
    clip_rates: transport::ClipRates,
}

impl VKrawApp {
    pub fn new(cc: &eframe::CreationContext<'_>, paths: Vec<PathBuf>, startup: Startup) -> Self {
        let mut render_info = "wgpu renderer unavailable".to_owned();
        if let Some(render) = &cc.wgpu_render_state {
            let renderer = ImageRenderer::new(&render.device, render.target_format);
            let srgb_target = renderer.srgb_target();
            render.renderer.write().callback_resources.insert(renderer);
            let info = render.adapter.get_info();
            let shared = crate::share_window_gpu(render);
            render_info = format!(
                "{} ({:?}), target {:?}{}{}",
                info.name,
                info.backend,
                render.target_format,
                if srgb_target {
                    "; the shader compensates for its sRGB encoding"
                } else {
                    ""
                },
                if shared {
                    "; GPU processing uses the same device"
                } else {
                    ""
                }
            );
        }
        let ctx = cc.egui_ctx.clone();
        let coordinator = Coordinator::new(move || ctx.request_repaint());
        let (scan_tx, scan_rx) = mpsc::channel();
        let registries = Registries::BUILTIN;
        let settings = Settings::default();
        let mut app = Self {
            started: Instant::now(),
            effective: settings.resolve(&registries),
            registries,
            settings,
            field_errors: HashMap::new(),
            compatibility: Vec::new(),
            last_edit: Instant::now(),
            browse_target: None,
            browse_changed: Instant::now() - BROWSE_SETTLE,
            browse_until: None,
            scrub_plans: BTreeMap::new(),
            scrub_effective: None,
            queue: Queue::new(),
            clip_exposures: ClipExposures::default(),
            clip_ranges: ClipRanges::default(),
            queue_view: QueueView::default(),
            settings_view: SettingsView::new(&registries),
            records: HashMap::new(),
            output_directory: None,
            plan: PlanView::default(),
            coordinator,
            run: None,
            next_run: 1,
            scans: Vec::new(),
            scan_tx,
            scan_rx,
            scan: ScanStatus::default(),
            log: Vec::new(),
            show_log: false,
            viewer: Arc::new(Mutex::new(ViewerShared::new())),
            dialogs: Dialogs::new(),
            details: None,
            shot_info: None,
            about: false,
            glob_entry: None,
            session_path: if startup.ephemeral {
                None
            } else {
                eframe::storage_dir("vkraw").map(|d| d.join(format!("session.{FILE_EXTENSION}")))
            },
            settings_revision: 0,
            saved: None,
            last_save: Instant::now(),
            save_asked: false,
            saving: None,
            confirm_close: false,
            quitting: false,
            render_info,
            render_state: cc.wgpu_render_state.clone(),
            frame_log: crate::frame_log::FrameLog::from_env(),
            last_directory: None,
            pending_view: None,
            synced_target: None,
            viewer_lut: None,
            docked_viewer: None,
            clip_frames: HashMap::new(),
            clip_solves: ClipSolves::default(),
            measure_viewed: None,
            playing: None,
            dragging: None,
            clip_rates: Default::default(),
        };
        app.restore_session();
        app.saved = Some(app.session_version());
        if let Some(enabled) = startup.detect_sequences {
            app.queue.set_detect_sequences(enabled);
        }
        if let Some(output) = startup.output {
            app.output_directory = Some(std::path::absolute(&output).unwrap_or(output));
        }
        app.pending_view = startup.view.and_then(|p| p.canonicalize().ok());
        if !paths.is_empty() {
            app.drop_paths(&cc.egui_ctx, paths, ImportSource::Paths);
        }
        app
    }
    pub fn set_detect_sequences(&mut self, enabled: bool) {
        if enabled == self.queue.detect_sequences() {
            return;
        }
        if !enabled {
            let frames = self.queue_view.selected_frames(&self.queue);
            self.queue_view.selected = frames.into_iter().map(NodeKey::Frame).collect();
        }
        self.queue.set_detect_sequences(enabled);
    }
    pub fn info(&mut self, level: Level, text: impl Into<String>) {
        self.log.push(LogEntry {
            level,
            time: self.started.elapsed(),
            text: text.into(),
        });
        if self.log.len() > LOG_LIMIT {
            self.log.drain(..LOG_DROP);
        }
    }

    // ---- settings ----------------------------------------------------
    /// Call after any settings change.
    pub fn settings_changed(&mut self) {
        self.effective = self
            .settings
            .resolve(&self.registries)
            .map(|e| e.with_clip_exposures(&self.clip_exposures, &self.queue));
        self.last_edit = Instant::now();
        self.settings_revision += 1;
        self.plan.changed_at = Some(Instant::now());
    }
    /// Why new previews and submissions are blocked, if they are.
    pub fn settings_problem(&self) -> Option<String> {
        if let Some((id, message)) = self.field_errors.iter().next() {
            return Some(format!("{id}: {message}"));
        }
        if !self.compatibility.is_empty() {
            return Some("review the compatibility notes for loaded settings".into());
        }
        match &self.effective {
            Ok(_) => None,
            Err(issues) => Some(
                issues
                    .iter()
                    .map(|i| i.message.clone())
                    .collect::<Vec<_>>()
                    .join("; "),
            ),
        }
    }
    pub fn valid_effective(&self) -> Option<&Effective> {
        if !self.field_errors.is_empty() || !self.compatibility.is_empty() {
            return None;
        }
        self.effective.as_ref().ok()
    }

    // ---- imports -----------------------------------------------------
    pub fn import(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>, source: ImportSource) {
        if paths.is_empty() {
            return;
        }
        if let Some(parent) = paths[0].parent() {
            self.last_directory = Some(parent.to_owned());
        }
        let tx = self.scan_tx.clone();
        let ctx = ctx.clone();
        let kind = if source == ImportSource::Glob {
            ImportKind::Glob
        } else {
            ImportKind::Paths
        };
        let importer = Importer::spawn(paths, kind, move |event| {
            let _ = tx.send((source, event));
            ctx.request_repaint();
        });
        self.scan.active += 1;
        self.scans.push(importer);
    }
    pub fn cancel_scans(&mut self) {
        for importer in &self.scans {
            importer
                .cancel
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    /// Whether the details window is still waiting for a frame's headers.
    #[cfg(test)]
    pub fn reading_shot(&self) -> bool {
        matches!(self.shot_info, Some((_, ShotRead::Reading(_))))
    }
    pub fn scanning(&self) -> bool {
        self.scan.active > 0
    }
    fn poll_imports(&mut self) {
        while let Ok((source, event)) = self.scan_rx.try_recv() {
            match event {
                ImportEvent::Root { path, namespace } => {
                    let root = self.queue.add_root(path, namespace);
                    self.queue_view
                        .expanded
                        .insert(vkraw_app::queue::NodeKey::Root(root));
                }
                ImportEvent::Frames(frames) => {
                    for frame in frames {
                        match self.queue.add(frame) {
                            Added::New(_) => self.scan.added += 1,
                            Added::Duplicate(_) => self.scan.duplicates += 1,
                        }
                    }
                    self.plan.changed_at = Some(Instant::now());
                    if self.clip_exposures.has_sequences() {
                        // New frames may join a sequence with an exposure.
                        self.settings_changed();
                    }
                }
                ImportEvent::Unsupported { path, reason } => {
                    self.scan.unsupported += 1;
                    self.info(
                        Level::Warning,
                        format!("not added: {}: {reason}", path.display()),
                    );
                }
                ImportEvent::Error { path, message } => {
                    self.scan.errors += 1;
                    self.info(Level::Error, format!("{}: {message}", path.display()));
                }
                ImportEvent::Progress { folders, files } => {
                    self.scan.folders = folders;
                    self.scan.files = files;
                }
                ImportEvent::Finished(summary) => {
                    self.scan.active = self.scan.active.saturating_sub(1);
                    let text = format!(
                        "Import {}: {} found, {} added, {} already queued, {} unsupported, {} errors{}",
                        if summary.cancelled {
                            "cancelled"
                        } else {
                            "finished"
                        },
                        summary.found,
                        self.scan.added,
                        self.scan.duplicates,
                        summary.unsupported,
                        summary.errors,
                        if summary.skipped_links > 0 {
                            format!(", {} folder links not followed", summary.skipped_links)
                        } else {
                            String::new()
                        }
                    );
                    self.info(
                        if summary.errors > 0 {
                            Level::Warning
                        } else {
                            Level::Info
                        },
                        text.clone(),
                    );
                    if source == ImportSource::ViewerDrop {
                        self.viewer.lock().unwrap().import_note = Some(text);
                    }
                    if self.scan.active == 0 {
                        self.scan.added = 0;
                        self.scan.duplicates = 0;
                        self.scan.unsupported = 0;
                        self.scan.errors = 0;
                    }
                }
            }
        }
        self.scans.retain(|importer| !importer.is_finished());
    }

    // ---- submissions ---------------------------------------------------
    /// Why submissions are not possible right now.
    pub fn submit_blocker(&self) -> Option<String> {
        if self.coordinator.export_active().is_some() {
            return Some("a batch is running".into());
        }
        if self.scanning() {
            return Some("folders are still being scanned".into());
        }
        if self.queue.is_empty() {
            return Some("the queue is empty".into());
        }
        if let Some(problem) = self.settings_problem() {
            return Some(format!("settings: {problem}"));
        }
        None
    }
    /// Export `frames`, except those outside their clip's in and out points.
    pub fn submit(&mut self, kind: RunKind, frames: Vec<FrameId>) {
        let before_trim = frames.len();
        // The log reports the run, or why it was not submitted.
        self.show_log = true;
        let Some(directory) = self.output_directory.clone() else {
            return;
        };
        if let Some(blocker) = self.submit_blocker() {
            self.info(Level::Warning, format!("Not submitted: {blocker}"));
            return;
        }
        let Some(effective) = self.valid_effective().cloned() else {
            return;
        };
        let outside = self.clip_ranges.outside(&self.queue);
        let mut frames = frames;
        frames.retain(|f| !outside.contains(f));
        let trimmed = before_trim - frames.len();
        if trimmed > 0 {
            self.info(
                Level::Info,
                format!(
                    "{trimmed} frame(s) outside their clip's in and out points are not exported"
                ),
            );
        }
        if frames.is_empty() {
            self.info(Level::Warning, "Not submitted: no frames to export");
            return;
        }
        let missing: Vec<_> = frames
            .iter()
            .filter(|f| self.queue.frame(**f).is_some_and(|f| f.missing))
            .collect();
        if !missing.is_empty() {
            self.info(
                Level::Error,
                format!(
                    "Not submitted: {} queued source file(s) are missing; remove them from the queue",
                    missing.len()
                ),
            );
            return;
        }
        let id = self.next_run;
        self.next_run += 1;
        let sequences = self.queue.sequences().to_vec();
        let sequence_anchors = sequences
            .iter()
            .map(|s| {
                s.members
                    .first()
                    .and_then(|m| self.queue.frame(m.id))
                    .map(|f| f.source.clone())
            })
            .collect();
        // The export fills the session's clip slots and reads those the
        // viewer filled, so previews and outputs share each clip's solve.
        let lateral_ca_source = (self.settings.lateral_ca == LateralCaMode::Sequence).then(|| {
            let queue = &self.queue;
            self.clip_solves
                .source(&sequences, |id| Some(queue.frame(id)?.source.clone()))
        });
        let spec = RunSpec {
            id,
            kind: kind.clone(),
            frames: frames
                .iter()
                .filter_map(|f| Some((*f, self.queue.input(*f)?)))
                .collect(),
            sequences,
            sequence_anchors,
            directory,
            effective: effective.clone(),
            lateral_ca_source,
        };
        let mut captured = effective.processing.clone();
        captured.extend(effective.export.clone());
        let submitted = spec.frames.len();
        if self.coordinator.submit(spec).is_err() {
            self.info(Level::Warning, "Not submitted: a batch is running");
            return;
        }
        self.run = Some(RunView {
            id,
            kind,
            submitted,
            started: Instant::now(),
            writes: HashMap::new(),
            preflight: true,
            succeeded: 0,
            failed: 0,
            skipped: 0,
            cancelled: 0,
            backend: String::new(),
            cancelling: false,
            finished: None,
            processing_key: effective.processing_key(),
            export_key: effective.export_key(),
            captured,
        });
    }
    pub fn process_queue(&mut self) {
        let frames = self.queue.ordered();
        self.submit(RunKind::Queue, frames);
    }
    /// The output pane's batch actions: retry and cancel, then the main
    /// action, which exports every queued frame, or with Shift held only the
    /// selection.
    pub fn render_buttons(&mut self, ui: &mut egui::Ui) {
        let blocker = self.submit_blocker();
        let no_output = self.output_directory.is_none();
        let can_submit = blocker.is_none() && !no_output;
        let unavailable = match (&blocker, no_output) {
            (Some(b), _) => Some(format!("Unavailable: {b}")),
            (_, true) => Some("Choose an output folder first".to_owned()),
            _ => None,
        };
        ui.columns(2, |columns| {
            let retry = self.queue.frames().filter(|f| retryable(&f.status)).count();
            let width = columns[0].available_width();
            if columns[0]
                .add_enabled(
                    can_submit && retry > 0,
                    egui::Button::new(format!("↻ Retry failed ({retry})"))
                        .min_size([width, 0.].into()),
                )
                .on_hover_text("Submit failed, cancelled and interrupted frames again")
                .clicked()
            {
                self.retry();
            }
            let active = self.coordinator.export_active().is_some();
            let cancelling = self.run.as_ref().is_some_and(|r| r.cancelling);
            let label = if cancelling {
                "⏹ Cancelling…"
            } else {
                "⏹ Cancel batch"
            };
            if columns[1]
                .add_enabled(
                    active && !cancelling,
                    egui::Button::new(label).min_size([width, 0.].into()),
                )
                .on_hover_text(
                    "Stop admitting frames; in-flight stages finish and completed outputs remain",
                )
                .clicked()
            {
                self.cancel_batch();
            }
        });
        ui.add_space(4.);
        let selection = ui.input(|i| i.modifiers.shift);
        let (label, enabled, tip) = if selection {
            let selected = self.queue_view.selected_count(&self.queue);
            (
                format!("▶ Render selection ({selected})"),
                can_submit && selected > 0,
                unavailable.unwrap_or_else(|| {
                    "Export the selected frames, with every frame below a selected folder, in queue order".to_owned()
                }),
            )
        } else {
            (
                "▶ Render queue".to_owned(),
                can_submit,
                unavailable.unwrap_or_else(|| format!(
                    "Export all {} queued frames, including rows hidden by filters or collapsed folders. Hold Shift to render only the selected rows.",
                    self.queue.len()
                )),
            )
        };
        let button = egui::Button::new(egui::RichText::new(label).strong());
        if ui
            .add_enabled_ui(enabled, |ui| {
                ui.add_sized([ui.available_width(), 28.], button)
            })
            .inner
            .on_hover_text(&tip)
            .on_disabled_hover_text(&tip)
            .clicked()
        {
            if selection {
                self.render_selection();
            } else {
                self.process_queue();
            }
        }
    }
    /// Export the selected frames, with every frame below a selected folder,
    /// in queue order.
    pub fn render_selection(&mut self) {
        let frames = self.queue_view.selected_frames(&self.queue);
        self.submit(RunKind::Selection, frames);
    }
    pub fn retryable(&self) -> Vec<FrameId> {
        self.queue
            .ordered()
            .into_iter()
            .filter(|f| self.queue.frame(*f).is_some_and(|f| retryable(&f.status)))
            .collect()
    }
    pub fn retry(&mut self) {
        let frames = self.retryable();
        self.submit(RunKind::Retry, frames);
    }
    pub fn cancel_batch(&mut self) {
        self.coordinator.cancel_export();
        if let Some(run) = &mut self.run {
            run.cancelling = true;
        }
        self.info(
            Level::Info,
            "Cancelling: no further frames are admitted; in-flight stages finish",
        );
    }
    fn on_export(&mut self, event: ExportEvent) {
        self.queue_view.mark_status_changed();
        let Some(run) = self.run.as_mut() else {
            return;
        };
        match event {
            ExportEvent::Preflight { .. } => run.preflight = true,
            ExportEvent::Rejected { message, .. } => {
                run.preflight = false;
                run.finished = Some(RunSummary::default());
                self.info(
                    Level::Error,
                    format!("Submission rejected; nothing was written: {message}"),
                );
            }
            ExportEvent::Started {
                writes,
                skipped,
                backend,
                ..
            } => {
                run.preflight = false;
                run.backend = backend.clone();
                run.skipped = skipped.len();
                let id = run.id;
                for (frame, output) in &writes {
                    run.writes.insert(*frame, output.clone());
                }
                self.queue.lock(
                    writes
                        .iter()
                        .map(|w| w.0)
                        .chain(skipped.iter().map(|s| s.0)),
                );
                for (frame, _) in &writes {
                    if let Some(f) = self.queue.frame_mut(*frame) {
                        f.status = Status::Queued;
                    }
                }
                for (frame, output) in &skipped {
                    if let Some(f) = self.queue.frame_mut(*frame) {
                        f.status = Status::Skipped;
                    }
                    self.records.insert(
                        *frame,
                        FrameRecord {
                            run: id,
                            output: Some(output.clone()),
                            timings: None,
                            message: Some("output exists; skipped".into()),
                        },
                    );
                }
                self.info(
                    Level::Info,
                    format!(
                        "Run {id}: {} to write, {} skipped (existing outputs); backend {backend}",
                        writes.len(),
                        skipped.len()
                    ),
                );
            }
            ExportEvent::Stage { frame, stage, .. } => {
                if let Some(f) = self.queue.frame_mut(frame) {
                    f.status = Status::Stage(stage);
                }
            }
            ExportEvent::Frame {
                frame,
                output,
                outcome,
                ..
            } => {
                let id = run.id;
                let name = self
                    .queue
                    .frame(frame)
                    .map_or_else(|| output.display().to_string(), |f| f.name());
                let (status, level, text, timings, message) = match &outcome {
                    FrameOutcome::Succeeded(t) => {
                        run.succeeded += 1;
                        let text = format!(
                            "{name} ➡ {} | decode {} | demosaic {} | highlights {} | color {} | encode {} | total {}",
                            output.display(),
                            duration(t.decode),
                            duration(t.demosaic),
                            t.highlight.map_or("fused/bypass".into(), duration),
                            duration(t.color),
                            duration(t.encode),
                            duration(t.total())
                        );
                        (
                            Status::Succeeded {
                                elapsed: t.total(),
                                warnings: t.warnings.clone(),
                            },
                            if t.warnings.is_empty() {
                                Level::Info
                            } else {
                                Level::Warning
                            },
                            text,
                            Some(t.clone()),
                            (!t.warnings.is_empty()).then(|| t.warnings.join("; ")),
                        )
                    }
                    FrameOutcome::Failed(message) => {
                        run.failed += 1;
                        (
                            Status::Failed(message.clone()),
                            Level::Error,
                            format!("{name}: {message}"),
                            None,
                            Some(message.clone()),
                        )
                    }
                    FrameOutcome::Cancelled => {
                        run.cancelled += 1;
                        (
                            Status::Cancelled,
                            Level::Info,
                            format!("{name}: cancelled"),
                            None,
                            None,
                        )
                    }
                };
                if let Some(f) = self.queue.frame_mut(frame) {
                    f.status = status;
                }
                self.records.insert(
                    frame,
                    FrameRecord {
                        run: id,
                        output: Some(output),
                        timings,
                        message,
                    },
                );
                self.info(level, text);
            }
            ExportEvent::Finished { summary, .. } => {
                let text = format!(
                    "Run {} finished{}: {} submitted; {} succeeded, {} failed, {} skipped, {} cancelled; elapsed {}; peak reservation {}, peak {} frames in flight",
                    run.id,
                    if summary.cancel_requested {
                        " (cancelled)"
                    } else {
                        ""
                    },
                    summary.submitted,
                    summary.succeeded,
                    summary.failed,
                    summary.skipped,
                    summary.cancelled,
                    duration(summary.elapsed),
                    units::describe(summary.peak_reserved_bytes),
                    summary.peak_inflight
                );
                run.finished = Some(summary.clone());
                run.cancelling = false;
                self.queue.unlock_all();
                self.info(
                    if summary.failed > 0 {
                        Level::Warning
                    } else {
                        Level::Info
                    },
                    text,
                );
                for note in &summary.notes {
                    self.info(Level::Warning, note.clone());
                }
            }
        }
    }
    fn poll_coordinator(&mut self) {
        while let Some(event) = self.coordinator.try_event() {
            match event {
                Event::Export(e) => self.on_export(e),
                Event::Preview(p) => {
                    self.viewer.lock().unwrap().state.apply(p);
                }
                Event::Playback(p) => self.on_playback(p),
                Event::Plan(outcome) => {
                    if outcome.revision == self.plan.revision {
                        self.plan.outputs = outcome
                            .result
                            .as_ref()
                            .map(|entries| {
                                entries
                                    .iter()
                                    .map(|(f, p, a)| (*f, (p.clone(), a.clone())))
                                    .collect()
                            })
                            .unwrap_or_default();
                        self.plan.outcome = Some(outcome);
                    }
                }
            }
        }
    }
    /// Prospective outputs for the whole queue, recomputed off the UI thread.
    fn update_plan(&mut self) {
        let overwrite = self
            .effective
            .as_ref()
            .map(|e| e.exr.overwrite)
            .unwrap_or(false);
        let movie = self.effective.as_ref().is_ok_and(|e| e.movie.is_some());
        let dng_preserve_names = self
            .effective
            .as_ref()
            .ok()
            .and_then(|e| e.dng.as_ref().map(|d| d.preserve_names));
        let dng_bits = match dng_preserve_names {
            None => 0u64,
            Some(false) => 1u64,
            Some(true) => 2u64,
        };
        // Unresolvable settings keep the last valid naming's default.
        let naming = self
            .effective
            .as_ref()
            .map_or_else(|_| Naming::default(), |e| e.naming.clone());
        let key = (
            self.queue.revision(),
            u64::from(overwrite) | (u64::from(movie) << 1) | (dng_bits << 2),
            naming.clone(),
            self.output_directory.clone(),
        );
        if self.plan.requested.as_ref() == Some(&key) {
            return;
        }
        if self
            .plan
            .changed_at
            .is_some_and(|t| t.elapsed() < PLAN_DEBOUNCE)
        {
            return;
        }
        let Some(directory) = self.output_directory.clone() else {
            self.plan.requested = Some(key);
            self.plan.outcome = None;
            self.plan.outputs.clear();
            return;
        };
        self.plan.revision += 1;
        self.plan.requested = Some(key);
        let frames = self
            .queue
            .ordered()
            .into_iter()
            .filter_map(|f| Some((f, self.queue.input(f)?)))
            .collect();
        self.coordinator.request_plan(PlanRequest {
            revision: self.plan.revision,
            frames,
            sequences: self.queue.sequences().to_vec(),
            naming,
            directory,
            overwrite,
            movie,
            dng_preserve_names,
        });
    }

    // ---- viewer --------------------------------------------------------
    pub fn open_viewer(&mut self, frame: FrameId, ctx: &egui::Context) {
        let target = self.view_target(frame);
        let mut viewer = self.viewer.lock().unwrap();
        let floating = viewer.floating;
        let sequence = self.queue.sequence_for(frame).cloned();
        viewer.set_target(target, sequence);
        viewer.in_out = self.viewed_in_out(&viewer);
        drop(viewer);
        if floating {
            ctx.send_viewport_cmd_to(viewer_ui::id(), egui::ViewportCommand::Focus);
        }
    }
    /// Step within the viewed frame's sequence, stopping at its ends.
    fn step_frame(&mut self, current: FrameId, step: i32) {
        let Some(sequence) = self.queue.sequence_for(current) else {
            return;
        };
        let members = &sequence.members;
        let Some(index) = members.iter().position(|m| m.id == current) else {
            return;
        };
        let next = (index as i64 + step as i64).clamp(0, members.len() as i64 - 1) as usize;
        if next != index {
            let frame = members[next].id;
            self.queue_view.navigate(&self.queue, frame);
        }
    }
    /// Show the previous or next clip (a sequence, or a frame outside one) in
    /// the queue's listed order; a sequence opens at the frame last viewed.
    fn step_clip(&mut self, current: FrameId, step: i32) {
        let order = self.queue_view.frame_order();
        let clip = |f: FrameId| self.queue.sequence_for(f).map(|s| &s.key);
        let starts: Vec<usize> = (0..order.len())
            .filter(|&i| i == 0 || clip(order[i]).is_none() || clip(order[i]) != clip(order[i - 1]))
            .collect();
        let Some(index) = order.iter().position(|f| *f == current) else {
            return;
        };
        let here = starts.partition_point(|&start| start <= index) - 1;
        let there = (here as i64 + step as i64).clamp(0, starts.len() as i64 - 1) as usize;
        if there == here {
            return;
        }
        let first = order[starts[there]];
        let frame = clip(first)
            .and_then(|key| self.clip_frames.get(key))
            .copied()
            .filter(|f| clip(*f).is_some() && clip(*f) == clip(first))
            .unwrap_or(first);
        self.queue_view.navigate(&self.queue, frame);
    }
    /// Whether queued file sequences are shown outside their source folder,
    /// where their outputs go: a movie takes the folder's place, and so do
    /// frames named without a folder of their own.
    pub fn lift_sequences(&self) -> bool {
        self.settings.lift_sequences()
    }
    /// The frames after and before `frame` in the queue's listed order,
    /// which the viewer steps to next.
    fn neighbours(&self, frame: FrameId) -> Vec<FrameSource> {
        let order = self.queue_view.frame_order();
        let Some(index) = order.iter().position(|f| *f == frame) else {
            return Vec::new();
        };
        [
            order.get(index + 1),
            index.checked_sub(1).and_then(|i| order.get(i)),
        ]
        .into_iter()
        .flatten()
        .filter_map(|f| Some(self.queue.frame(*f)?.source.clone()))
        .collect()
    }
    fn view_target(&self, frame: FrameId) -> Option<ViewTarget> {
        let f = self.queue.frame(frame)?;
        Some(ViewTarget {
            frame,
            name: f.name(),
            source: f.source.clone(),
        })
    }
    /// Keep the open viewer on the active RAW frame and the selection on the
    /// viewer's frame; clear the viewer when its frame is removed.
    fn follow_selection(&mut self, viewer: &mut ViewerShared) {
        let active = self.queue_view.active;
        if let Some(target) = viewer.state.target().map(|t| t.frame)
            && self.queue.frame(target).is_none()
        {
            viewer.set_target(None, None);
        }
        if viewer.state.open
            && let Some(active) = active
            && viewer.state.target().map(|t| t.frame) != Some(active)
            && let Some(f) = self.queue.frame(active)
        {
            let target = ViewTarget {
                frame: active,
                name: f.name(),
                source: f.source.clone(),
            };
            viewer.set_target(Some(target), self.queue.sequence_for(active).cloned());
        }
        // Whatever changed the viewer's frame, the queue then shows it
        // selected. Only on a change, so a later folder selection stays.
        let target = viewer
            .state
            .open
            .then(|| viewer.state.target().map(|t| t.frame))
            .flatten();
        viewer.sequence = target
            .and_then(|frame| self.queue.sequence_for(frame))
            .cloned();
        if let (Some(frame), Some(sequence)) = (target, &viewer.sequence) {
            self.clip_frames.insert(sequence.key.clone(), frame);
        }
        if target == self.synced_target {
            return;
        }
        self.synced_target = target;
        if let Some(frame) = target
            && !self.queue_view.selected.contains(&NodeKey::Frame(frame))
        {
            self.queue_view.navigate(&self.queue, frame);
        }
    }
    /// Request a preview when the target or effective processing changed:
    /// at once for a new frame or a finished edit, else after ~150 ms.
    fn update_preview(&mut self, ctx: &egui::Context, viewer: &mut ViewerShared) {
        self.sync_viewer_lut(viewer);
        let dragging = viewer.scrubbing();
        // Toggling through frames quickly previews them cheaply too: a target
        // that changes soon after the last change starts a window that each
        // further change extends, and the full development follows once the
        // target has been still for [`BROWSE_SETTLE`].
        let target = viewer.state.target().map(|t| t.frame);
        if target != self.browse_target {
            self.browse_target = target;
            let now = Instant::now();
            if !dragging && now.duration_since(self.browse_changed) < BROWSE_SETTLE {
                self.browse_until = Some(now + BROWSE_SETTLE);
            }
            self.browse_changed = now;
        }
        let browsing = self.browse_until.is_some_and(|until| {
            let left = until.saturating_duration_since(Instant::now());
            if !left.is_zero() {
                ctx.request_repaint_after(left);
            }
            !left.is_zero()
        });
        let scrubbing = dragging || browsing;
        let effective = viewer.state.target().map(|t| t.frame).and_then(|frame| {
            if scrubbing {
                self.scrub_effective(frame)
            } else {
                self.view_effective(frame)
            }
        });
        let problem = self.settings_problem();
        let batch = self.coordinator.export_active().is_some();
        viewer.settings_error = problem;
        viewer.batch_active = batch;
        viewer.processing_key = effective.as_ref().map(|e| e.processing_key());
        // An invalid custom ratio keeps the last valid one, as invalid
        // settings keep the last preview.
        viewer.pixel_aspect = match self.settings.pixel_aspect() {
            PixelAspect::Custom(r) if !PixelAspect::RANGE.contains(&r) => viewer.pixel_aspect,
            aspect => aspect,
        };
        // Invalid settings keep the last framing too.
        if let Some(e) = &effective {
            viewer.output_framing = e.exr.framing;
        }
        viewer.correction = effective.as_ref().and_then(|e| viewer.state.correction(e));
        self.sync_viewer_lut_gamut(viewer, effective.as_ref());
        viewer.clip_exposure = self
            .clip_exposure_row_of(viewer)
            .map(|row| ClipExposureStatus {
                text: format!(
                    "{} {:+.2} EV ({})",
                    row.name,
                    row.view.stops,
                    row.view.origin.label()
                ),
                disabled: row.disabled.map(str::to_owned),
            });
        viewer.mode_label = match self.settings.cfa() {
            Some(mode) => format!("CFA mosaic, level {}", mode.number()),
            None => "Developed".into(),
        };
        if self.update_drag(viewer, scrubbing, effective.as_ref()) {
            return;
        }
        let Some(effective) = effective else {
            return;
        };
        if !viewer.state.needs_request(effective.processing_key()) {
            return;
        }
        let editing = ctx.input(|i| i.pointer.any_down()) || ctx.memory(|m| m.focused().is_some());
        let new_frame = viewer
            .state
            .image()
            .is_none_or(|image| viewer.state.target().map(|t| t.frame) != Some(image.frame));
        if !new_frame && editing && self.last_edit.elapsed() < EDIT_DEBOUNCE {
            ctx.request_repaint_after(EDIT_DEBOUNCE);
            return;
        }
        if let Some(mut request) = viewer.state.request(&effective) {
            request.neighbours = self.neighbours(request.frame);
            // A scrubbing preview corrects no aberration, so needs no solve.
            if !scrubbing {
                self.attach_clip_solves(&mut request);
            }
            self.coordinator.request_preview(request);
        }
    }

    // ---- clip exposure ----------------------------------------------------
    /// The viewed clip's exposure control: None until a frame is viewed.
    pub fn clip_exposure_row(&self) -> Option<ClipExposureRow> {
        self.clip_exposure_row_of(&self.viewer.lock().unwrap())
    }
    /// [`Self::clip_exposure_row`] for a viewer the caller has locked.
    fn clip_exposure_row_of(&self, viewer: &ViewerShared) -> Option<ClipExposureRow> {
        let frame = viewer.state.target()?.frame;
        let key = ClipKey::of(&self.queue, frame)?;
        // A clip's exposure does not change from frame to frame, so the image
        // still shown from the same clip serves while another frame loads,
        // as when scrubbing.
        let recorded = viewer
            .state
            .image()
            .filter(|image| ClipKey::of(&self.queue, image.frame).as_ref() == Some(&key))
            .and_then(|image| image.recorded_exposure());
        let name = match self.queue.sequence_for(frame) {
            Some(sequence) => sequence.label(),
            None => self.queue.frame(frame)?.name(),
        };
        let view = ClipExposureView::new(&self.settings, &self.clip_exposures, &key, recorded);
        let disabled = if !self.settings.clip_exposure_applies() {
            Some("CFA export stays sensor-referred")
        } else if self.queue_view.selects_several_clips(&self.queue) {
            Some("several clips are selected; select one")
        } else {
            None
        };
        Some(ClipExposureRow {
            name,
            key,
            view,
            recorded,
            disabled,
        })
    }
    /// Give the viewed clip an exposure of its own, or with None return it to
    /// the default.
    pub fn change_clip_exposure(&mut self, key: &ClipKey, stops: Option<f64>) {
        match stops {
            Some(stops) => self.clip_exposures.set(key.clone(), stops),
            None => self.clip_exposures.reset(key),
        }
        self.settings_changed();
    }
    /// Apply the stops the viewer's Shift+E drag collected.
    fn apply_clip_exposure_drag(&mut self, delta: f64) {
        if let Some(row) = self.clip_exposure_row()
            && row.disabled.is_none()
        {
            let range = ClipExposure::RANGE;
            let stops = (row.view.stops + delta).clamp(*range.start(), *range.end());
            self.change_clip_exposure(&row.key, Some(stops));
        }
    }

    // ---- lateral CA solves per clip ---------------------------------------
    /// The sequence the viewed frame belongs to, with the frame.
    fn viewed_clip(&self) -> Option<(FrameId, Arc<vkraw_app::sequence::Sequence<FrameId>>)> {
        let frame = self.viewer.lock().unwrap().state.target()?.frame;
        Some((frame, self.queue.sequence_for(frame)?.clone()))
    }
    /// Whether sequences share lateral CA solves held by the session.
    fn clip_solves_apply(&self) -> bool {
        self.settings.lateral_ca == LateralCaMode::Sequence
            && self.settings.inactive("lateral-ca").is_none()
    }
    /// Whether *Solve current frame* can act: the viewer shows a frame of a
    /// sequence whose solve is shared.
    pub fn can_solve_viewed_frame(&self) -> bool {
        self.clip_solves_apply() && self.viewed_clip().is_some()
    }
    /// The effective settings a preview of `frame` runs under: with its
    /// clip's solve revision recorded, so a clip solved anew reaches frames
    /// the preview cache holds.
    fn view_effective(&self, frame: FrameId) -> Option<Effective> {
        let mut effective = self.valid_effective()?.clone();
        if self.clip_solves_apply()
            && let Some(sequence) = self.queue.sequence_for(frame)
        {
            effective.processing.push((
                "lateral-ca-solve".into(),
                self.clip_solves.revision(&sequence.key).to_string(),
            ));
        }
        Some(effective)
    }
    /// The effective settings of a cheap preview of `frame` while scrubbing:
    /// small, without the heavy stages ([`vkraw_app::scrub`]). Falls back to
    /// the full settings for a CFA export or a clip that cannot be probed.
    fn scrub_effective(&mut self, frame: FrameId) -> Option<Effective> {
        self.valid_effective()?;
        let key = ClipKey::of(&self.queue, frame)?;
        let revision = self.settings_revision;
        let scrub = match &self.scrub_effective {
            Some((r, k, scrub)) if *r == revision && *k == key => scrub.clone(),
            _ => {
                let plan = match self.scrub_plans.get(&key) {
                    Some(plan) => *plan,
                    None => {
                        let plan = self
                            .queue
                            .frame(frame)
                            .and_then(|f| vkraw_app::scrub::Plan::of(&f.source));
                        self.scrub_plans.insert(key.clone(), plan);
                        plan
                    }
                };
                let scrub = plan
                    .and_then(|plan| self.settings.scrubbing(plan))
                    .and_then(|s| s.resolve(&self.registries).ok())
                    .map(|e| e.with_clip_exposures(&self.clip_exposures, &self.queue));
                self.scrub_effective = Some((revision, key, scrub.clone()));
                scrub
            }
        };
        scrub.or_else(|| self.view_effective(frame))
    }
    /// Give a preview request the session's clip slots, and the clip's first
    /// frame to solve it from unless this frame was asked to solve it.
    fn attach_clip_solves(&mut self, request: &mut PreviewRequest) {
        let measure_here = self.measure_viewed.take() == Some(request.frame);
        if !self.clip_solves_apply() {
            return;
        }
        let queue = &self.queue;
        let sequences = queue.sequences();
        request.effective.develop.lateral_ca_source = self
            .clip_solves
            .source(sequences, |id| Some(queue.frame(id)?.source.clone()));
        let Some(sequence) = queue.sequence_for(request.frame) else {
            return;
        };
        let slot = self.clip_solves.slot(&sequence.key);
        if measure_here || slot.get().is_some() {
            return;
        }
        let first = sequence
            .members
            .first()
            .and_then(|m| queue.frame(m.id))
            .map(|f| f.source.clone());
        request.presolve = first.map(|first| (slot, first));
    }
    /// Measure the viewed frame's lateral CA and correct the rest of its
    /// sequence with that solve, in place of the one the clip holds.
    pub fn solve_viewed_frame(&mut self) {
        let Some((frame, sequence)) = self.viewed_clip() else {
            return;
        };
        self.clip_solves.reset(&sequence.key);
        self.measure_viewed = Some(frame);
        self.info(
            Level::Info,
            format!("Solving lateral CA on {}", sequence.label()),
        );
    }
    /// How the viewed image's source stores its pixels; None before one shows.
    pub fn viewed_layout(&self) -> Option<vkraw_core::raw::Layout> {
        Some(self.viewer.lock().unwrap().state.image()?.layout)
    }
    /// The solve the viewed image was corrected with, and the frame's name.
    pub fn viewed_solve(&self) -> Option<(String, Solve)> {
        let viewer = self.viewer.lock().unwrap();
        let image = viewer.state.image()?;
        let name = viewer.state.image_target()?.name.clone();
        Some((name, image.view.lateral_ca.clone()?))
    }
    /// Put the viewed image's solve on the clipboard as the command-line
    /// options that apply it, with a note on what the numbers are.
    pub fn copy_solve(&mut self, ctx: &egui::Context) {
        let Some((name, solve)) = self.viewed_solve() else {
            return;
        };
        ctx.copy_text(solve_clipboard_text(&name, &solve));
        self.info(
            Level::Info,
            format!("Copied the lateral CA solve of {name}"),
        );
    }
    fn viewer_commands(&mut self, ctx: &egui::Context) {
        let key = self.valid_effective().map(|e| e.processing_key());
        let changed = self
            .viewer
            .lock()
            .unwrap()
            .process_snapshot(&mut self.settings, key);
        if changed {
            self.field_errors.clear();
            self.settings_view.reset_text();
            self.settings_changed();
            // Apply the selected state's colour/LUT before drawing its first
            // cached frame, including when a live-colour edit was pending.
            let shared = self.viewer.clone();
            self.update_preview(ctx, &mut shared.lock().unwrap());
        }
        let (requested, step, clip_step, current, drops, exposure_drag, lut_command) = {
            let mut viewer = self.viewer.lock().unwrap();
            let current = viewer.state.target().map(|t| t.frame);
            (
                viewer.requested_frame.take(),
                std::mem::take(&mut viewer.step),
                std::mem::take(&mut viewer.clip_step),
                current,
                std::mem::take(&mut viewer.drops),
                std::mem::take(&mut viewer.clip_exposure_delta),
                viewer.lut_command.take(),
            )
        };
        if let Some(command) = lut_command {
            match command {
                viewer_ui::LutCommand::LoadDialog => {
                    let directory = self
                        .settings
                        .display
                        .lut
                        .as_deref()
                        .and_then(|p| p.parent())
                        .map(Into::into);
                    self.dialogs
                        .open(ctx, crate::dialogs::Request::LoadLut, directory, None);
                }
                viewer_ui::LutCommand::SetPath(path) => self.set_lut(path),
                viewer_ui::LutCommand::SetShaper(id) => {
                    crate::settings_ui::set(
                        self,
                        "lut-shaper",
                        vkraw_app::schema::Value::Choice(id),
                    );
                }
            }
        }
        if exposure_drag != 0. {
            self.apply_clip_exposure_drag(exposure_drag);
        }
        // Stepping, the time bar or a scrub stops playback where it is.
        let scrubbing = self.viewer.lock().unwrap().scrubbing();
        if self.is_playing() && (requested.is_some() || step != 0 || clip_step != 0 || scrubbing) {
            let shared = self.viewer.clone();
            self.stop_playback(&mut shared.lock().unwrap());
        }
        if let Some(frame) = requested
            && self.queue.frame(frame).is_some()
        {
            self.queue_view.navigate(&self.queue, frame);
        }
        if let Some(current) = current {
            if step != 0 {
                self.step_frame(current, step);
            }
            if clip_step != 0 {
                self.step_clip(current, clip_step);
            }
        }
        if !drops.is_empty() {
            self.drop_paths(ctx, drops, ImportSource::ViewerDrop);
        }
    }

    // ---- session -------------------------------------------------------
    fn restore_session(&mut self) {
        let Some(path) = self.session_path.clone() else {
            return;
        };
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            // No session yet.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
            Err(e) => {
                self.info(
                    Level::Warning,
                    format!("Session {} could not be read: {e}", path.display()),
                );
                return;
            }
        };
        match persist::parse_session(&text, &self.registries) {
            Ok(loaded) => {
                let s = loaded.value;
                self.settings = s.settings;
                self.queue = s.queue;
                self.queue_view.expanded = s.expanded.into_iter().collect();
                self.output_directory = s.output_directory;
                self.clip_exposures = s.clip_exposures;
                self.clip_exposures.retain_in_queue(&self.queue);
                self.clip_ranges = s.clip_ranges;
                self.clip_ranges.retain_in_queue(&self.queue);
                {
                    let mut viewer = self.viewer.lock().unwrap();
                    viewer.state.display = s.display;
                    viewer.sync_display_text();
                    viewer.geometry = s.viewer;
                }
                self.compatibility = loaded.notes;
                for note in loaded.info {
                    self.info(Level::Warning, note);
                }
                if !self.queue.is_empty() {
                    self.info(
                        Level::Info,
                        format!(
                            "Restored session: {} queued frames. Nothing is processed until you submit.",
                            self.queue.len()
                        ),
                    );
                }
                self.settings_changed();
            }
            Err(e) => self.info(
                Level::Warning,
                format!("Session {} could not be restored: {e:#}", path.display()),
            ),
        }
    }
    fn session_text(&self) -> anyhow::Result<String> {
        self.session_snapshot()?.text()
    }
    /// The session as it is now, to write as text where there is time.
    fn session_snapshot(&self) -> anyhow::Result<persist::SessionSnapshot> {
        let viewer = self.viewer.lock().unwrap();
        let expanded: Vec<NodeKey> = self.queue_view.expanded.iter().cloned().collect();
        persist::session_snapshot(&persist::SessionRef {
            settings: &self.settings,
            queue: &self.queue,
            expanded: &expanded,
            output_directory: self.output_directory.as_deref(),
            display: viewer.state.display,
            viewer: viewer.geometry,
            viewer_open: viewer.state.open,
            clip_exposures: &self.clip_exposures,
            clip_ranges: &self.clip_ranges,
        })
    }
    /// Changes whenever the saved session would.
    fn session_version(&self) -> SessionVersion {
        let viewer = self.viewer.lock().unwrap();
        SessionVersion {
            queue: self.queue.revision(),
            settings: self.settings_revision,
            run: self.run.as_ref().map(|r| (r.id, r.finished.is_some())),
            output: self.output_directory.clone(),
            display: viewer.state.display,
            geometry: viewer.geometry,
            viewer_open: viewer.state.open,
            clip_ranges: self.clip_ranges.clone(),
        }
    }
    /// Save the session when it changed and the interval has passed, or
    /// when the user asked, as text written on a thread of its own.
    fn autosave(&mut self, ctx: &egui::Context) {
        let asked = ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::S));
        self.save_asked |= asked;
        let Some(path) = self.session_path.clone() else {
            self.save_asked = false;
            return;
        };
        let version = self.session_version();
        let changed = self.saved.as_ref() != Some(&version);
        match save_now(changed, self.save_asked, self.last_save.elapsed()) {
            SaveNow::No => return,
            SaveNow::Wait(left) => {
                // Nothing else may repaint the window by then.
                ctx.request_repaint_after(left);
                return;
            }
            SaveNow::Yes => {}
        }
        if self.saving.as_ref().is_some_and(|t| !t.is_finished()) {
            ctx.request_repaint_after(BUSY_REPAINT);
            return;
        }
        if self.save_asked {
            self.info(Level::Info, "Session saved");
        }
        self.save_asked = false;
        // A failure is reported once per change, not on every attempt.
        self.saved = Some(version);
        self.last_save = Instant::now();
        let snapshot = match self.session_snapshot() {
            Ok(snapshot) => snapshot,
            Err(e) => {
                eprintln!("session autosave failed: {e:#}");
                return;
            }
        };
        // The text is written out on the thread too: not here, in the
        // middle of a frame.
        self.saving = Some(std::thread::spawn(move || {
            let saved = snapshot
                .text()
                .and_then(|text| persist::write_atomic(&path, &text));
            if let Err(e) = saved {
                eprintln!("session autosave failed: {e:#}");
            }
        }));
    }
    /// Show the loaded LUT in the viewer whenever developed mode has one
    /// (regardless of output format), loading it when its file or shaper
    /// colorspace changes. A newly loaded LUT file switches the viewer's LUT
    /// preview on.
    fn sync_viewer_lut(&mut self, viewer: &mut ViewerShared) {
        let d = &self.settings.display;
        let cfa = self.settings.cfa().is_some();
        viewer.lut_path = d.lut.clone();
        viewer.lut_shaper = d.lut_shaper.clone();
        viewer.lut_baked = self.settings.lut_baked();
        viewer.cfa_mode = cfa;
        let wanted = match (&d.lut, cfa) {
            (Some(path), false) => {
                match vkraw_core::color::colorspace::Colorspace::by_id(&d.lut_shaper) {
                    Ok(c) => Some(Ok((c, path.clone()))),
                    Err(e) => Some(Err(format!("{e:#}"))),
                }
            }
            _ => None,
        };
        let key = match &wanted {
            Some(Ok((c, path))) => Some((c.id, path.clone())),
            _ => None,
        };
        let previous_path = self.viewer_lut.as_ref().map(|((_, p), _)| p.clone());
        match wanted {
            None => {
                self.viewer_lut = None;
                viewer.lut = None;
                viewer.lut_error = None;
            }
            Some(Err(err)) => {
                self.viewer_lut = None;
                viewer.lut = None;
                viewer.lut_error = Some(err);
            }
            Some(Ok((colorspace, path))) => {
                if self.viewer_lut.as_ref().map(|(k, _)| k) != key.as_ref() {
                    let loaded = if !vkraw_app::settings::is_cube(&path) {
                        Err(format!("not a .cube LUT: {}", path.display()))
                    } else if !path.is_file() {
                        Err(format!("LUT file not found: {}", path.display()))
                    } else {
                        vkraw_core::color::cube::Cube::read(&path)
                            .map(|cube| {
                                Arc::new(crate::render::ViewerLut::new(
                                    colorspace,
                                    vkraw_core::color::output::Transform {
                                        curve: vkraw_core::color::curve::CurveTable::new(
                                            colorspace.curve,
                                        ),
                                        cube: Some(cube),
                                    },
                                ))
                            })
                            .map_err(|e| format!("{e:#}"))
                    };
                    let path_changed = previous_path.as_ref() != Some(&path);
                    let ok = loaded.is_ok();
                    self.viewer_lut = Some(((colorspace.id, path), loaded));
                    if ok && path_changed {
                        viewer.state.display.lut = true;
                    }
                }
                match self.viewer_lut.as_ref().map(|(_, res)| res) {
                    Some(Ok(lut)) => {
                        viewer.lut = Some(lut.clone());
                        viewer.lut_error = None;
                    }
                    Some(Err(err)) => {
                        viewer.lut = None;
                        viewer.lut_error = Some(err.clone());
                    }
                    None => {
                        viewer.lut = None;
                        viewer.lut_error = None;
                    }
                }
            }
        }
    }
    fn sync_viewer_lut_gamut(
        &self,
        viewer: &mut ViewerShared,
        effective: Option<&vkraw_app::settings::Effective>,
    ) {
        viewer.lut_gamut = match &viewer.lut {
            Some(lut) => viewer.state.lut_gamut(effective, &lut.colorspace.gamut()),
            None => vkraw_app::live_color::LutGamut::Identity,
        };
    }
    /// Files dropped on a window: one `.cube` loads the movie LUT, the rest are imported.
    pub(crate) fn drop_paths(
        &mut self,
        ctx: &egui::Context,
        paths: Vec<PathBuf>,
        source: ImportSource,
    ) {
        let (sessions, paths): (Vec<_>, Vec<_>) = paths.into_iter().partition(|p| is_session(p));
        match sessions.as_slice() {
            [] => {}
            [session] => self.open_session(session.clone()),
            _ => self.info(
                Level::Error,
                format!(
                    "Open one session at a time; {} .{FILE_EXTENSION} files were dropped",
                    sessions.len()
                ),
            ),
        }
        let (luts, rest): (Vec<_>, Vec<_>) = paths
            .into_iter()
            .partition(|p| vkraw_app::settings::is_cube(p));
        match luts.as_slice() {
            [] => {}
            [lut] => self.load_dropped_lut(lut.clone()),
            _ => self.info(
                Level::Error,
                format!(
                    "Drop one LUT at a time; {} .cube files were dropped",
                    luts.len()
                ),
            ),
        }
        if !rest.is_empty() {
            self.import(ctx, rest, source);
        }
    }
    fn load_dropped_lut(&mut self, lut: PathBuf) {
        if self.settings.cfa().is_some() {
            self.info(
                Level::Error,
                "LUT preview applies to developed images; turn off CFA export first",
            );
            return;
        }
        self.info(Level::Info, format!("LUT {}", lut.display()));
        self.set_lut(Some(lut));
    }
    /// Load or clear the global LUT. Clearing also turns off Apply LUT so a
    /// later preview LUT does not unexpectedly bake into display-referred output.
    pub(crate) fn set_lut(&mut self, lut: Option<PathBuf>) {
        if lut.is_none() && self.settings.display.apply_lut {
            crate::settings_ui::set(self, "apply-lut", vkraw_app::schema::Value::Bool(false));
        }
        crate::settings_ui::set(self, "lut", vkraw_app::schema::Value::Path(lut));
    }
    fn on_dialog(&mut self, ctx: &egui::Context, request: Request, paths: Vec<PathBuf>) {
        if paths.is_empty() {
            return;
        }
        match request {
            Request::AddFiles | Request::AddFolders => self.import(ctx, paths, ImportSource::Paths),
            Request::OutputDirectory => self.output_directory = Some(paths[0].clone()),
            Request::SavePreset => {
                let path = paths[0].with_extension(FILE_EXTENSION);
                let name = path
                    .file_stem()
                    .map_or("preset".into(), |s| s.to_string_lossy().into_owned());
                match persist::preset_text(&name, &self.settings)
                    .and_then(|text| persist::write_atomic(&path, &text))
                {
                    Ok(()) => self.info(Level::Info, format!("Saved preset {}", path.display())),
                    Err(e) => self.info(Level::Error, format!("Preset not saved: {e:#}")),
                }
            }
            Request::LoadPreset => match std::fs::read_to_string(&paths[0])
                .map_err(anyhow::Error::from)
                .and_then(|text| persist::parse_preset(&text, &self.registries))
            {
                Ok(loaded) => {
                    let (name, settings) = loaded.value;
                    self.settings = settings;
                    self.field_errors.clear();
                    self.settings_view.reset_text();
                    self.compatibility = loaded.notes;
                    self.settings_changed();
                    self.info(Level::Info, format!("Loaded preset {name}"));
                }
                Err(e) => self.info(Level::Error, format!("Preset not loaded: {e:#}")),
            },
            Request::SaveSession => match self.session_text().and_then(|text| {
                persist::write_atomic(&paths[0].with_extension(FILE_EXTENSION), &text)
            }) {
                Ok(()) => self.info(Level::Info, format!("Saved session {}", paths[0].display())),
                Err(e) => self.info(Level::Error, format!("Session not saved: {e:#}")),
            },
            Request::LoadLut => self.set_lut(Some(paths[0].clone())),
            Request::OpenSession => self.open_session(paths[0].clone()),
        }
    }
    /// Replace the queue and settings with those of the session at `path`.
    fn open_session(&mut self, path: PathBuf) {
        if self.coordinator.export_active().is_some() {
            self.info(Level::Warning, "Open the session after the batch finishes");
            return;
        }
        let previous = self.session_path.replace(path);
        self.restore_session();
        self.session_path = previous;
        // Saved to this app's own session file.
        self.saved = None;
    }
}

/// Whether `path` is a session file, by its extension.
fn is_session(path: &std::path::Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(FILE_EXTENSION))
}

/// Grid rows for what a frame's headers record about the shot.
fn shot_rows(ui: &mut egui::Ui, info: &raw::ShotInfo) {
    let mut row = |label: &str, value: String| {
        if !value.is_empty() {
            ui.label(label);
            ui.label(value);
            ui.end_row();
        }
    };
    row(
        "Camera",
        format!("{} {}", info.make, info.model).trim().to_owned(),
    );
    row("Lens", info.lens.clone().unwrap_or_default());
    let exposure: Vec<String> = [
        info.exposure_time.map(|t| {
            if t < 1. {
                format!("1/{:.0} s", 1. / t)
            } else {
                format!("{t} s")
            }
        }),
        info.f_number.map(|f| format!("f/{f}")),
        info.iso.map(|iso| format!("ISO {iso}")),
        info.focal_length.map(|f| format!("{f} mm")),
        info.exposure_bias
            .filter(|b| *b != 0.)
            .map(|b| format!("{b:+.1} EV")),
    ]
    .into_iter()
    .flatten()
    .collect();
    row("Exposure", exposure.join(" · "));
    row("Captured", info.captured.clone().unwrap_or_default());
    row(
        "Sensor",
        info.size
            .map_or(String::new(), |s| format!("{}×{}", s.width, s.height)),
    );
}
fn retryable(status: &Status) -> bool {
    matches!(
        status,
        Status::Failed(_) | Status::Cancelled | Status::Interrupted
    )
}
pub fn duration(d: Duration) -> String {
    if d < Duration::from_secs(1) {
        format!("{:.0} ms", d.as_secs_f64() * 1000.)
    } else if d < Duration::from_secs(120) {
        format!("{:.2} s", d.as_secs_f64())
    } else {
        let s = d.as_secs();
        format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    }
}

impl eframe::App for VKrawApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        if let Some(log) = &mut self.frame_log {
            let working = match (
                self.coordinator.export_active().is_some(),
                self.coordinator.preview_busy(),
                self.coordinator.playback_running(),
            ) {
                (true, ..) => "exporting",
                (_, true, _) => "developing a preview",
                (_, _, 1..) => "developing playback frames",
                _ => "no preview or export running",
            };
            log.begin(ctx, working);
        }
        if self.render_state.is_none() {
            self.render_state = frame.wgpu_render_state().cloned();
        }
        {
            let mut viewer = self.viewer.lock().unwrap();
            if viewer.render_state.is_none() {
                viewer.render_state = self.render_state.clone();
            }
        }
        self.poll_coordinator();
        if !self.coordinator.idle() {
            crate::memory::processing();
        }
        self.poll_imports();
        while let Some(reply) = self.dialogs.poll() {
            self.on_dialog(ctx, reply.request, reply.paths);
        }
        self.viewer_commands(ctx);
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if !dropped.is_empty() {
            self.drop_paths(ctx, dropped, ImportSource::Paths);
        }

        self.status_strip(ctx);
        // Read once: a toggle during this frame applies from the next.
        let (floating, full_frame) = {
            let viewer = self.viewer.lock().unwrap();
            (viewer.floating, viewer.full_frame)
        };
        if floating {
            self.docked_viewer = None;
            self.queue_panel(ctx);
            let style = ctx.style();
            egui::CentralPanel::default()
                .frame(egui::Frame::side_top_panel(&style).fill(style.visuals.faint_bg_color))
                .show(ctx, |ui| SettingsView::output_settings(self, ui));
        } else {
            if !full_frame {
                self.queue_panel(ctx);
            }
            let panel = egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show(ctx, |ui| self.viewer_area(ui, false, true));
            self.docked_viewer = Some(panel.inner);
        }
        self.windows(ctx);
        self.drop_overlay(ctx);

        if let Some(path) = &self.pending_view
            && let Some(frame) = self.queue.find(path)
        {
            self.pending_view = None;
            self.queue_view.reveal(&self.queue, frame);
            self.queue_view.select_frame(&self.queue, frame);
            self.open_viewer(frame, ctx);
        }
        {
            let shared = self.viewer.clone();
            let mut viewer = shared.lock().unwrap();
            if let Some(command) = viewer.transport.take() {
                self.transport(command, &mut viewer);
            }
            if let Some(mark) = viewer.mark.take() {
                self.mark(mark, &mut viewer);
            }
            // Choosing another frame in the queue stops playback.
            if self.is_playing() && self.queue_view.active != self.synced_target {
                self.stop_playback(&mut viewer);
            }
            if self.is_playing() {
                self.update_playback(ctx, &mut viewer);
                self.sync_viewer_lut(&mut viewer);
                self.sync_viewer_lut_gamut(&mut viewer, None);
            } else {
                self.follow_selection(&mut viewer);
                self.update_preview(ctx, &mut viewer);
            }
            viewer.in_out = self.viewed_in_out(&viewer);
        }
        self.update_plan();
        if floating {
            self.floating_viewer(ctx);
        }
        {
            // The viewer was drawn before the main window's state changed
            // this frame, and its own requests are handled in the next.
            let mut viewer = self.viewer.lock().unwrap();
            if viewer_ui::changed(&mut viewer)
                || viewer_ui::pending(&viewer)
                || (viewer.floating, viewer.full_frame) != (floating, full_frame)
            {
                ctx.request_repaint();
            }
        }
        self.close_requests(ctx);
        self.autosave(ctx);
        if self.scanning()
            || self.coordinator.export_active().is_some()
            || self
                .plan
                .changed_at
                .is_some_and(|t| t.elapsed() < PLAN_PENDING)
        {
            ctx.request_repaint_after(BUSY_REPAINT);
        }
        if let Some(log) = &mut self.frame_log {
            log.end(ctx);
        }
    }
    fn on_exit(&mut self) {
        self.coordinator.shutdown();
        // An autosave still writing would replace the final save below with
        // its older snapshot.
        if let Some(saving) = self.saving.take() {
            let _ = saving.join();
        }
        if let Some(path) = &self.session_path
            && let Err(e) = self
                .session_text()
                .and_then(|text| persist::write_atomic(path, &text))
        {
            eprintln!("session not saved on exit: {e:#}");
        }
    }
}

impl VKrawApp {
    fn close_requests(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| i.viewport().close_requested()) {
            if self.quitting {
                if !self.coordinator.idle() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                }
            } else if self.coordinator.export_active().is_some() {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                self.confirm_close = true;
            }
        }
        if self.quitting && self.coordinator.idle() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        if self.quitting {
            ctx.request_repaint_after(QUIT_POLL);
        }
        if self.confirm_close {
            egui::Modal::new(egui::Id::new("confirm-close")).show(ctx, |ui| {
                ui.heading("A batch is running");
                ui.label(
                    "Completed outputs are kept either way. Cancelling stops admitting frames \
                     and waits for in-flight work to finish safely before quitting.",
                );
                ui.horizontal(|ui| {
                    if ui.button("Keep running").clicked() {
                        self.confirm_close = false;
                    }
                    if ui.button("Cancel batch and quit").clicked() {
                        self.confirm_close = false;
                        self.quitting = true;
                        self.cancel_batch();
                        self.cancel_scans();
                        self.coordinator.cancel_preview();
                    }
                });
            });
        }
    }
    fn toolbar(&mut self, ui: &mut egui::Ui) {
        let ctx = &ui.ctx().clone();
        egui::TopBottomPanel::top("toolbar").show_inside(ui, |ui| {
            ui.add_space(4.);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .button("➕ Add files…")
                    .on_hover_text("Add RAW files to the queue")
                    .clicked()
                {
                    self.dialogs
                        .open(ctx, Request::AddFiles, self.last_directory.clone(), None);
                }
                if ui
                    .button("📁 Add folder…")
                    .on_hover_text("Add folders; they are searched recursively")
                    .clicked()
                {
                    self.dialogs
                        .open(ctx, Request::AddFolders, self.last_directory.clone(), None);
                }
                if ui
                    .button("✱ Add glob…")
                    .on_hover_text("Add a quoted glob pattern as vkraw does, such as shots/**/*.DNG")
                    .clicked()
                {
                    self.glob_entry = Some(String::new());
                }
                ui.separator();
                let mut detect = self.queue.detect_sequences();
                if ui.checkbox(&mut detect, "Image sequences")
                    .on_hover_text("Group imported files with a common basename and trailing frame numbers. Disable to treat each RAW as an individual image. Does not add unselected sibling files.")
                    .changed()
                {
                    self.set_detect_sequences(detect);
                }
                ui.separator();
                if ui
                    .selectable_label(self.show_log, "📋 Log")
                    .on_hover_text("Errors, warnings, per-frame timings and run summaries")
                    .clicked()
                {
                    self.show_log = !self.show_log;
                }
            });
            ui.add_space(2.);
        });
    }
    /// Presets, sessions and diagnostics.
    pub(crate) fn menu(&mut self, ui: &mut egui::Ui) {
        let ctx = &ui.ctx().clone();
        ui.menu_button("☰ Menu", |ui| {
            if ui.button("Save processing preset…").clicked() {
                self.dialogs.open(
                    ctx,
                    Request::SavePreset,
                    None,
                    Some(format!("preset.{FILE_EXTENSION}")),
                );
                ui.close();
            }
            if ui.button("Load processing preset…").clicked() {
                self.dialogs.open(ctx, Request::LoadPreset, None, None);
                ui.close();
            }
            ui.separator();
            let save = egui::Button::new("Save session")
                .shortcut_text(ctx.format_shortcut(&egui::KeyboardShortcut::new(
                    egui::Modifiers::COMMAND,
                    egui::Key::S,
                )));
            if ui
                .add_enabled(self.session_path.is_some(), save)
                .on_hover_text(
                    "Save the session now. It is also saved 30 seconds after a change and when the application closes.",
                )
                .clicked()
            {
                self.save_asked = true;
                ui.close();
            }
            if ui.button("Save session as…").clicked() {
                self.dialogs.open(
                    ctx,
                    Request::SaveSession,
                    None,
                    Some(format!("session.{FILE_EXTENSION}")),
                );
                ui.close();
            }
            if ui.button("Open session…").clicked() {
                self.dialogs.open(ctx, Request::OpenSession, None, None);
                ui.close();
            }
            ui.separator();
            if ui.button(crate::details_ui::TITLE).clicked() {
                self.viewer.lock().unwrap().details_open = true;
                ui.close();
            }
            if ui.button("About and diagnostics").clicked() {
                self.about = true;
                ui.close();
            }
        });
    }
    fn status_strip(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                if self.scanning() {
                    ui.spinner();
                    ui.label(format!(
                        "Scanning: {} folders, {} frames found",
                        self.scan.folders, self.scan.files
                    ));
                    if ui.small_button("Cancel scan").clicked() {
                        self.cancel_scans();
                    }
                    ui.separator();
                }
                match &self.run {
                    Some(run) if run.preflight => {
                        ui.spinner();
                        ui.label(format!("Run {}: preflight — validating outputs", run.id));
                    }
                    Some(run) => {
                        ui.label(format!(
                            "Run {} ({})",
                            run.id,
                            match run.kind {
                                RunKind::Queue => "queue",
                                RunKind::Selection => "selection",
                                RunKind::Retry => "retry",
                            }
                        ));
                        let total = run.submitted.max(1);
                        let terminal = run.terminal();
                        let elapsed = run
                            .finished
                            .as_ref()
                            .map_or(run.started.elapsed(), |s| s.elapsed);
                        ui.add(
                            egui::ProgressBar::new(terminal as f32 / total as f32)
                                .desired_width(180.)
                                .text(format!("{terminal}/{}", run.submitted)),
                        );
                        ui.label(format!(
                            "✔ {} succeeded · ✖ {} failed · ⏭ {} skipped · 🚫 {} cancelled",
                            run.succeeded, run.failed, run.skipped, run.cancelled
                        ));
                        ui.label(format!("elapsed {}", duration(elapsed)));
                        if run.finished.is_none() {
                            // Only after enough completions; labelled as an estimate.
                            let done = run.succeeded + run.failed;
                            let remaining = run.submitted - terminal;
                            if done >= 3 && remaining > 0 && !run.cancelling {
                                let per = elapsed.as_secs_f64() / done as f64;
                                ui.label(format!(
                                    "≈ {} remaining (estimated)",
                                    duration(Duration::from_secs_f64(per * remaining as f64))
                                ));
                            }
                            if run.cancelling {
                                ui.spinner();
                                ui.label("Cancelling — waiting for in-flight frames");
                            }
                        } else if let Some(s) = &run.finished {
                            ui.label(if s.cancel_requested { "Cancelled" } else { "Finished" });
                        }
                        if !run.backend.is_empty() {
                            ui.separator();
                            ui.label(format!("Backend: {}", run.backend));
                        }
                        if let Some(e) = self.valid_effective()
                            && (e.processing_key() != run.processing_key
                                || e.export_key() != run.export_key)
                        {
                            ui.separator();
                            ui.label("⚠ Preview/next run settings changed")
                                .on_hover_text("The active or last run keeps the settings it was submitted with");
                        }
                    }
                    None => {
                        ui.label("No batch submitted");
                    }
                }
                if let Some((reserved, limit)) = self.coordinator.reserved_bytes() {
                    ui.separator();
                    ui.label(format!(
                        "Processing memory {}/{}",
                        units::describe(reserved),
                        units::describe(limit)
                    ))
                    .on_hover_text("Admission reservations, including the viewer's retained float image");
                }
                let backend = self
                    .viewer
                    .lock()
                    .unwrap()
                    .displayed_image()
                    .map(|i| i.backend.to_string());
                if let Some(backend) = backend {
                    ui.separator();
                    ui.label(format!("Preview: {backend}"))
                        .on_hover_text("Where the viewer's image was developed");
                }
            });
        });
    }
    fn log_panel(&mut self, ui: &mut egui::Ui) {
        egui::TopBottomPanel::bottom("log")
            .resizable(true)
            .default_height(180.)
            .show_inside(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.strong("Log");
                    if ui.small_button("Clear").clicked() {
                        self.log.clear();
                    }
                    if let Some(run) = &self.run {
                        ui.menu_button(format!("Run {} settings", run.id), |ui| {
                            ui.label("Captured when the run was submitted:");
                            egui::Grid::new("captured").striped(true).show(ui, |ui| {
                                for (id, value) in &run.captured {
                                    ui.monospace(id);
                                    ui.monospace(value);
                                    ui.end_row();
                                }
                            });
                        });
                    }
                });
                settings_ui::scroll_area(egui::ScrollArea::vertical())
                    .stick_to_bottom(true)
                    .auto_shrink(false)
                    .show_rows(ui, 18., self.log.len(), |ui, rows| {
                        settings_ui::alt_drag(ui);
                        for entry in &self.log[rows] {
                            let (icon, color) = match entry.level {
                                Level::Info => ("ℹ", ui.visuals().text_color()),
                                Level::Warning => ("⚠", ui.visuals().warn_fg_color),
                                Level::Error => ("✖", ui.visuals().error_fg_color),
                            };
                            ui.horizontal(|ui| {
                                let s = entry.time.as_secs();
                                ui.weak(format!(
                                    "{:02}:{:02}:{:02}",
                                    s / 3600,
                                    s / 60 % 60,
                                    s % 60
                                ));
                                ui.colored_label(color, icon);
                                ui.add(egui::Label::new(&entry.text).truncate())
                                    .on_hover_text(&entry.text);
                            });
                        }
                    });
            });
    }
    /// The toolbar and queue, full height at the left.
    fn queue_panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("queue")
            .resizable(true)
            .default_width(QUEUE_WIDTH)
            .min_width(300.)
            .show(ctx, |ui| {
                if self.show_log {
                    self.log_panel(ui);
                }
                self.toolbar(ui);
                QueueView::show(self, ui);
            });
    }
    /// The viewer with the process settings to its right, and the output
    /// settings below them when `output`; returns the viewer's area.
    fn viewer_area(&mut self, ui: &mut egui::Ui, native: bool, output: bool) -> egui::Rect {
        if !self.viewer.lock().unwrap().full_frame {
            egui::SidePanel::right("settings")
                .resizable(true)
                .default_width(SETTINGS_WIDTH)
                .min_width(340.)
                .show_inside(ui, |ui| {
                    if output {
                        egui::TopBottomPanel::bottom("output")
                            .resizable(true)
                            .default_height(OUTPUT_HEIGHT)
                            .min_height(160.)
                            .frame(egui::Frame::NONE)
                            .show_inside(ui, |ui| SettingsView::output_settings(self, ui));
                    }
                    SettingsView::show(self, ui);
                });
        }
        let viewer = self.viewer.clone();
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show_inside(ui, |ui| {
                viewer_ui::view(ui, &mut viewer.lock().unwrap(), native)
            })
            .response
            .rect
    }
    /// The floating viewer and settings; drawn with the main window, since
    /// the settings edit its state.
    fn floating_viewer(&mut self, ctx: &egui::Context) {
        let builder = viewer_ui::builder(ctx, &mut self.viewer.lock().unwrap());
        ctx.show_viewport_immediate(viewer_ui::id(), builder, |ctx, class| {
            if class == egui::ViewportClass::Embedded {
                // Without native child windows the viewer is an inner window.
                let mut open = true;
                egui::Window::new("Viewer")
                    .id(egui::Id::new("vkraw-viewer-embedded"))
                    .open(&mut open)
                    .default_size([1200., 640.])
                    .show(ctx, |ui| self.viewer_area(ui, false, false));
                if !open {
                    viewer_ui::dock(&mut self.viewer.lock().unwrap());
                }
            } else {
                viewer_ui::window_input(ctx, &mut self.viewer.lock().unwrap());
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE)
                    .show(ctx, |ui| self.viewer_area(ui, true, false));
                viewer_ui::drop_overlay(ctx);
            }
        });
    }
    fn windows(&mut self, ctx: &egui::Context) {
        crate::details_ui::window(ctx, &mut self.viewer.lock().unwrap());
        if let Some(text) = &mut self.glob_entry {
            let mut open = true;
            let mut submit = None;
            egui::Window::new("Add glob")
                .open(&mut open)
                .collapsible(false)
                .show(ctx, |ui| {
                    ui.label("A pattern as the command line accepts it, relative to the current folder or absolute:");
                    let response = ui.text_edit_singleline(text);
                    if ui.button("Add").clicked()
                        || response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))
                    {
                        submit = Some(text.clone());
                    }
                });
            if let Some(pattern) = submit {
                self.glob_entry = None;
                self.import(ctx, vec![PathBuf::from(pattern)], ImportSource::Glob);
            } else if !open {
                self.glob_entry = None;
            }
        }
        if let Some(frame) = self.details {
            let mut open = true;
            egui::Window::new("Frame details")
                .open(&mut open)
                .default_width(520.)
                .show(ctx, |ui| self.frame_details(ui, frame));
            if !open {
                self.details = None;
            }
        }
        if self.about {
            let mut open = true;
            egui::Window::new("About vkraw")
                .open(&mut open)
                .show(ctx, |ui| {
                    ui.label(format!("vkraw-gui {}", env!("CARGO_PKG_VERSION")));
                    ui.label(format!("Display renderer: {}", self.render_info));
                    ui.label(format!(
                        "Processing: {} support {} in this build; the actual backend is reported per run and in the viewer",
                        vkraw_app::backend::gpu_api(),
                        if vkraw_app::backend::vulkan_compiled() { "compiled" } else { "not compiled" }
                    ));
                    ui.label(
                        "The GUI renderer's GPU is independent of processing: using it is not evidence that demosaicing ran on the GPU.",
                    );
                    if let Some(path) = &self.session_path {
                        ui.label(format!("Session file: {}", path.display()));
                    }
                    ui.label(format!(
                        "Display textures: {} resident (separate from the processing budget)",
                        self.render_state
                            .as_ref()
                            .and_then(|r| r
                                .renderer
                                .read()
                                .callback_resources
                                .get::<ImageRenderer>()
                                .map(|i| i.resident_bytes()))
                            .unwrap_or(0)
                    ));
                });
            if !open {
                self.about = false;
            }
        }
    }
    fn frame_details(&mut self, ui: &mut egui::Ui, id: FrameId) {
        let Some(frame) = self.queue.frame(id) else {
            ui.label("Removed from the queue.");
            return;
        };
        if self.shot_info.as_ref().is_none_or(|(f, _)| *f != id) {
            // A clip may need indexing first, which takes seconds on slow disks.
            let (tx, rx) = mpsc::channel();
            let (source, ctx) = (frame.source.clone(), ui.ctx().clone());
            std::thread::spawn(move || {
                let info = source::shot_info(&source).map_err(|e| format!("{e:#}"));
                let _ = tx.send(info);
                ctx.request_repaint();
            });
            self.shot_info = Some((id, ShotRead::Reading(rx)));
        }
        let Some((_, read)) = &mut self.shot_info else {
            return;
        };
        if let ShotRead::Reading(rx) = read {
            match rx.try_recv() {
                Ok(info) => *read = ShotRead::Done(info),
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    *read = ShotRead::Done(Err("reading the headers failed".into()));
                }
            }
        }
        let read = &*read;
        egui::Grid::new("details").num_columns(2).show(ui, |ui| {
            ui.label("Source");
            ui.label(frame.source.to_string());
            ui.end_row();
            if let Ok(bytes) = std::fs::metadata(&frame.source.path).map(|m| m.len()) {
                ui.label("File size");
                ui.label(units::describe(bytes as usize));
                ui.end_row();
            }
            match read {
                ShotRead::Done(Ok(info)) => shot_rows(ui, info),
                ShotRead::Done(Err(e)) => {
                    ui.label("Headers");
                    ui.colored_label(ui.visuals().error_fg_color, e);
                    ui.end_row();
                }
                ShotRead::Reading(_) => {
                    ui.label("Headers");
                    ui.label("Reading…");
                    ui.end_row();
                }
            }
            ui.label("Status");
            ui.label(if frame.missing {
                "Missing"
            } else {
                frame.status.label()
            });
            ui.end_row();
            if let Some((output, action)) = self.plan.outputs.get(&id) {
                ui.label("Prospective output");
                ui.label(format!(
                    "{}{}",
                    output.display(),
                    if *action == Action::Skip {
                        " (exists; skipped)"
                    } else {
                        ""
                    }
                ));
                ui.end_row();
            }
            if let Some(record) = self.records.get(&id) {
                if let Some(output) = &record.output {
                    ui.label(format!("Run {} output", record.run));
                    ui.label(output.display().to_string());
                    ui.end_row();
                }
                if let Some(t) = &record.timings {
                    ui.label("Timings");
                    ui.label(format!(
                        "decode {} · demosaic {} · highlights {} · color {} · encode {} · total {}",
                        duration(t.decode),
                        duration(t.demosaic),
                        t.highlight.map_or("fused/bypass".into(), duration),
                        duration(t.color),
                        duration(t.encode),
                        duration(t.total())
                    ));
                    ui.end_row();
                }
                if let Some(message) = &record.message {
                    ui.label("Message");
                    ui.label(message);
                    ui.end_row();
                }
            }
            if let Status::Failed(message) = &frame.status {
                ui.label("Error");
                ui.colored_label(ui.visuals().error_fg_color, message);
                ui.end_row();
            }
        });
    }
    fn drop_overlay(&self, ctx: &egui::Context) {
        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
        if !hovering {
            return;
        }
        let screen = ctx.content_rect();
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("drop-overlay"),
        ));
        painter.rect_filled(screen, 0., egui::Color32::from_black_alpha(140));
        painter.text(
            screen.center(),
            egui::Align2::CENTER_CENTER,
            "Drop RAW files or folders to add them to the queue, or a .cube LUT",
            egui::FontId::proportional(22.),
            egui::Color32::WHITE,
        );
    }
}
