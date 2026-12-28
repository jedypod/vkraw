//! The single viewer: docked in the main window, or floating with the
//! settings as a child viewport with a stable id.
use crate::render::{ImageCallback, ImageRenderer, Placement, layout};
use eframe::egui::{self, Color32, RichText, Sense, Ui, ViewportBuilder, ViewportId, pos2, vec2};
use std::{path::PathBuf, sync::Arc};
use vkraw_app::{
    coordinator::{FrameTimings, PreviewImage},
    display::{self, Channels},
    live_color::{Correction, LutGamut},
    persist::Geometry,
    playback::Direction,
    queue::FrameId,
    sequence::Sequence,
    viewer::{Presentation, ViewTarget, ViewerState},
};
use vkraw_core::framing::Framing as OutputFraming;
use vkraw_core::{
    image::PixelAspect,
    scheduling::{Boundary, Stage},
};

/// Zoom bounds, in framebuffer pixels per image pixel. Fit never magnifies
/// beyond `FIT_ZOOM_MAX`.
const ZOOM_MAX: f32 = 64.;
const ZOOM_MIN: f32 = 0.01;
const FIT_ZOOM_MAX: f32 = 8.;
/// Exponential zoom per wheel point and per dragged point.
const WHEEL_ZOOM: f32 = 0.004;
const DRAG_ZOOM: f32 = 0.01;
/// Exposure (stops) and gamma per point dragged with E or Y held.
const DRAG_EXPOSURE: f32 = 0.02;
/// The colour of whatever belongs to the clip, not to all settings.
pub const CLIP_ACCENT: Color32 = Color32::from_rgb(232, 160, 64);
const DRAG_GAMMA: f32 = 0.01;
/// Zooms offered in the zoom menu.
const ZOOM_PRESETS: [f32; 3] = [1., 2., 4.];
const ZOOM_HELP: &str = "F fits the frame in the view; H fills the view with it.\n\
1–5 zoom in to 100–500%; Alt+1–5 zoom out to 100%, 50%, 33%, 25%, 20%.\n\
+/− double or halve; the wheel zooms at the cursor.\n\
Double-click to type a zoom.";
/// How the frame is scaled to the view.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Framing {
    /// The whole frame shows.
    Fit,
    /// The frame covers the view.
    Fill,
    /// `zoom` and `center` as the user left them.
    Manual,
}
pub fn id() -> ViewportId {
    ViewportId::from_hash_of("vkraw-viewer")
}
/// The alternate settings state and its most recent matching float preview.
struct Snapshot {
    settings: vkraw_app::settings::Settings,
    cached: Option<(Arc<PreviewImage>, ViewTarget)>,
    showing: bool,
}
#[derive(Clone, Copy)]
enum SnapshotCommand {
    Capture,
    Toggle,
    Clear,
}
pub struct ViewerShared {
    pub state: ViewerState,
    snapshot: Option<Snapshot>,
    snapshot_command: Option<SnapshotCommand>,
    /// The image size `zoom` and `center` were last laid out for.
    image_dimensions: Option<[f32; 2]>,
    pub framing: Framing,
    /// Zoom being typed, after a double-click on the zoom menu.
    pub(crate) zoom_text: Option<String>,
    /// Framebuffer pixels per image pixel.
    pub zoom: f32,
    /// Image coordinate at the centre of the view.
    pub center: [f32; 2],
    pub processing_key: Option<u64>,
    /// Shows the image in the current colour settings until its develop
    /// arrives ([`vkraw_app::live_color`]).
    pub correction: Option<Correction>,
    pub settings_error: Option<String>,
    pub batch_active: bool,
    pub mode_label: String,
    /// Paths dropped on the viewer, for the main window to import.
    pub drops: Vec<PathBuf>,
    pub import_note: Option<String>,
    /// Shown in its own window instead of docked in the main window.
    pub floating: bool,
    pub geometry: Option<Geometry>,
    /// Restore geometry when the floating window is created.
    fresh: bool,
    exposure_text: String,
    gamma_text: String,
    /// Whether `gamma_text` currently mirrors `lut_gamma` rather than `gamma`.
    gamma_for_lut: bool,
    exposure_error: Option<String>,
    gamma_error: Option<String>,
    pub render_state: Option<egui_wgpu::RenderState>,
    /// Reads the inspected pixel of a frame kept on the GPU back.
    probe: crate::probe::TexelProbe,
    /// The image area (framebuffer pixels: left, top, right, bottom) and
    /// placement of the last drawn frame.
    pub last_layout: Option<([f32; 4], Placement)>,
    /// Move the viewer by this many frames within its sequence.
    pub step: i32,
    /// Move the viewer by this many clips: sequences, or frames outside one.
    pub clip_step: i32,
    /// The viewed clip's exposure, set by the main window: what the status
    /// line says and whether Shift+E may change it.
    pub clip_exposure: Option<ClipExposureStatus>,
    /// Stops dragged with Shift+E, for the main window to apply.
    pub clip_exposure_delta: f64,
    /// Which exposure the E or Shift+E drag in progress changes.
    adjusting: Option<Adjusting>,
    /// Hide the main window's other panes and the settings column.
    pub full_frame: bool,
    /// The processing details panel is open ([`crate::details_ui`]).
    pub details_open: bool,
    pub sequence: Option<Arc<Sequence<FrameId>>>,
    pub requested_frame: Option<FrameId>,
    /// A left drag on the image that scrubs the sequence: the pointer's x and
    /// the member index where it started.
    scrub: Option<(f32, usize)>,
    /// The time bar's slider is being dragged.
    time_bar_drag: bool,
    /// The loaded preview LUT, shown in place of tonescale and gamma while the
    /// display's LUT switch is on ([`ViewerShared::applied_lut`]).
    pub lut: Option<Arc<crate::render::ViewerLut>>,
    /// How the currently displayed image maps into `lut`'s shaper gamut.
    pub lut_gamut: LutGamut,
    /// Mirrors of the global LUT settings for the viewer's LUT popover.
    pub lut_path: Option<PathBuf>,
    pub lut_shaper: String,
    pub lut_error: Option<String>,
    pub lut_baked: bool,
    pub cfa_mode: bool,
    /// Action requested from the viewer's LUT popover, handled by the main window.
    pub lut_command: Option<LutCommand>,
    /// The pixel aspect ratio setting the image is shown with.
    pub pixel_aspect: PixelAspect,
    /// The output's crop and size: a crop aspect is outlined over the
    /// image, and the output size follows the image size in the status.
    pub output_framing: OutputFraming,
    /// The viewer is its own native window (keys apply whenever it has focus).
    native: bool,
    /// Screen point a modifier zoom keeps fixed while it lasts.
    zoom_anchor: Option<[f32; 2]>,
    /// Resize the native window to the image at the current zoom.
    resize_window: bool,
    /// A resize requested by `resize_window` that has not landed yet.
    pending_fit: Option<PendingFit>,
    /// What the viewer last drew, to repaint it only after a change.
    shown: Option<Shown>,
    /// J, K or L, or a time bar button, for the main window.
    pub transport: Option<Transport>,
    /// The direction played in, set by the main window.
    pub playing: Option<Direction>,
    pub meter: Option<Meter>,
    /// Playback reached a missing frame of a still sequence: show black.
    pub blank: bool,
    /// The viewed clip's in and out points as member indices of
    /// `sequence`, set by the main window; None is the clip's own end.
    pub in_out: [Option<usize>; 2],
    /// I, O, Alt+I, Alt+O, `\`, a Ctrl+click or drag on the time bar or
    /// its context menu, for the main window.
    pub mark: Option<Mark>,
}
/// LUT controls acted on in the viewer toolbar, handled by the main window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LutCommand {
    LoadDialog,
    Clear,
    SetShaper(String),
}
/// A change to the viewed clip's in or out point: the frame number marked,
/// or None to clear the point; or clearing both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    In(Option<u64>),
    Out(Option<u64>),
    Clear,
}
/// The in or out point a time bar drag moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Point {
    In,
    Out,
}
/// A playback command from the keys or the time bar, for the main window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Play(Direction),
    Pause,
}
/// The playback meter: frames shown per second over the last second, once
/// measured, and the rate played at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Meter {
    pub fps: Option<f64>,
    pub target: f64,
}
/// The viewed clip's exposure as the status line shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipExposureStatus {
    /// The clip's name and its exposure, such as `A001.braw +1.50 EV`.
    pub text: String,
    /// False while the exposure cannot be changed, with the reason.
    pub disabled: Option<String>,
}
/// The value a held E key (with Shift for the clip's exposure) or Y key
/// changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Adjusting {
    Display,
    Clip,
    Gamma,
}
/// What the viewer draws from state the main window can change; the viewer
/// repaints itself for its own input.
#[derive(PartialEq)]
struct Shown {
    title: String,
    snapshot_showing: bool,
    presentation: Presentation,
    settings_error: Option<String>,
    import_note: Option<String>,
    batch_active: bool,
    sequence: Option<vkraw_app::sequence::Key>,
    display: display::Display,
    lut: Option<u64>,
    lut_gamut: LutGamut,
    lut_path: Option<PathBuf>,
    lut_shaper: String,
    lut_error: Option<String>,
    lut_baked: bool,
    cfa_mode: bool,
    view: (Framing, f32, [f32; 2]),
    pixel_aspect: PixelAspect,
    output_framing: OutputFraming,
    clip_exposure: Option<ClipExposureStatus>,
    blank: bool,
    adjusting: Option<Adjusting>,
}
/// Inner window sizes (points) before and as requested by a window fit.
#[derive(Clone, Copy)]
struct PendingFit {
    before: egui::Vec2,
    requested: egui::Vec2,
}
impl ViewerShared {
    pub fn new() -> Self {
        let mut shared = Self {
            state: ViewerState::default(),
            snapshot: None,
            snapshot_command: None,
            image_dimensions: None,
            framing: Framing::Fit,
            zoom_text: None,
            zoom: 1.,
            center: [0., 0.],
            processing_key: None,
            correction: None,
            settings_error: None,
            batch_active: false,
            mode_label: String::new(),
            drops: Vec::new(),
            import_note: None,
            floating: false,
            geometry: None,
            fresh: true,
            exposure_text: String::new(),
            gamma_text: String::new(),
            gamma_for_lut: false,
            exposure_error: None,
            gamma_error: None,
            render_state: None,
            probe: Default::default(),
            last_layout: None,
            step: 0,
            clip_step: 0,
            clip_exposure: None,
            clip_exposure_delta: 0.,
            adjusting: None,
            full_frame: false,
            details_open: false,
            sequence: None,
            requested_frame: None,
            scrub: None,
            time_bar_drag: false,
            lut: None,
            lut_gamut: LutGamut::Identity,
            lut_path: None,
            lut_shaper: vkraw_app::settings::DisplaySettings::default().lut_shaper,
            lut_error: None,
            lut_baked: false,
            cfa_mode: false,
            lut_command: None,
            pixel_aspect: PixelAspect::Auto,
            output_framing: OutputFraming::default(),
            native: false,
            zoom_anchor: None,
            resize_window: false,
            pending_fit: None,
            shown: None,
            transport: None,
            playing: None,
            meter: None,
            blank: false,
            in_out: [None; 2],
            mark: None,
        };
        // Docked, the viewer is always shown.
        shared.state.open = true;
        shared.sync_display_text();
        shared
    }
    /// The member of `sequence` the time bar shows, with its index: the
    /// frame asked for, else the frame viewed.
    fn current_member(&self) -> Option<(usize, &vkraw_app::sequence::Member<FrameId>)> {
        let current = self
            .requested_frame
            .or_else(|| self.state.target().map(|t| t.frame));
        self.sequence
            .as_ref()?
            .members
            .iter()
            .enumerate()
            .find(|(_, m)| Some(m.id) == current)
    }
    fn showing_snapshot(&self) -> Option<&Snapshot> {
        self.snapshot.as_ref().filter(|snapshot| snapshot.showing)
    }
    pub fn displayed_image(&self) -> Option<&Arc<PreviewImage>> {
        self.state.image()
    }
    fn displayed_target(&self) -> Option<&ViewTarget> {
        self.state.image_target()
    }
    /// Apply commands on the application thread, where settings are owned.
    pub fn process_snapshot(
        &mut self,
        settings: &mut vkraw_app::settings::Settings,
        key: Option<u64>,
    ) -> bool {
        let Some(command) = self.snapshot_command.take() else {
            return false;
        };
        let cached = || {
            self.state
                .image()
                .zip(self.state.image_target())
                .filter(|(image, target)| {
                    Some(image.processing_key) == key && self.state.target() == Some(*target)
                })
                .map(|(image, target)| (image.clone(), target.clone()))
        };
        match command {
            SnapshotCommand::Capture => {
                self.snapshot = Some(Snapshot {
                    settings: settings.clone(),
                    cached: cached(),
                    showing: false,
                });
            }
            SnapshotCommand::Clear => {
                self.snapshot = None;
            }
            SnapshotCommand::Toggle => {
                let current = cached();
                if let Some(snapshot) = &mut self.snapshot {
                    std::mem::swap(settings, &mut snapshot.settings);
                    let saved = std::mem::replace(&mut snapshot.cached, current);
                    snapshot.showing = !snapshot.showing;
                    if let Some((image, target)) = saved {
                        self.state.restore_cached(image, target);
                    }
                    return true;
                }
            }
        }
        false
    }
    /// Navigation retains the view; the next displayed dimensions rescale it.
    pub fn set_target(
        &mut self,
        target: Option<ViewTarget>,
        sequence: Option<Arc<Sequence<FrameId>>>,
    ) {
        if let Some(snapshot) = &mut self.snapshot
            && snapshot
                .cached
                .as_ref()
                .is_some_and(|(_, cached)| Some(cached) != target.as_ref())
        {
            snapshot.cached = None;
        }
        if self.sequence.as_ref().map(|s| &s.key) != sequence.as_ref().map(|s| &s.key) {
            self.in_out = [None; 2];
        }
        self.state.set_target(target);
        self.sequence = sequence;
    }
    fn rescale_view(&mut self, dimensions: [f32; 2]) {
        if let Some(old) = self.image_dimensions
            && old != dimensions
        {
            self.center = [
                self.center[0] * dimensions[0] / old[0],
                self.center[1] * dimensions[1] / old[1],
            ];
            self.zoom *= old[0] / dimensions[0];
        }
        self.image_dimensions = Some(dimensions);
    }
    fn reset_display(&mut self) {
        self.state.display = display::Display::default();
        self.sync_display_text();
    }
    /// The loaded LUT while the LUT switch applies it and the displayed
    /// image can map into its shaper gamut.
    pub fn applied_lut(&self) -> Option<&Arc<crate::render::ViewerLut>> {
        self.lut
            .as_ref()
            .filter(|_| self.state.display.lut && self.lut_gamut != LutGamut::Unavailable)
    }
    pub fn active_gamma(&self) -> f32 {
        if self.applied_lut().is_some() {
            self.state.display.lut_gamma
        } else {
            self.state.display.gamma
        }
    }
    fn active_gamma_mut(&mut self) -> (&mut f32, f32) {
        if self.applied_lut().is_some() {
            (
                &mut self.state.display.lut_gamma,
                display::LUT_GAMMA_DEFAULT,
            )
        } else {
            (&mut self.state.display.gamma, display::GAMMA_DEFAULT)
        }
    }
    pub fn sync_display_text(&mut self) {
        self.exposure_text = format!("{:+.2}", self.state.display.exposure);
        self.gamma_for_lut = self.applied_lut().is_some();
        self.gamma_text = format!("{:.2}", self.active_gamma());
        self.exposure_error = None;
        self.gamma_error = None;
    }
}
/// The floating window's builder; it restores the saved geometry when the
/// window is created.
pub fn builder(ctx: &egui::Context, s: &mut ViewerShared) -> ViewportBuilder {
    let mut builder = ViewportBuilder::default()
        .with_title(title(s))
        .with_min_inner_size([420., 300.])
        .with_drag_and_drop(true);
    if std::mem::take(&mut s.fresh) {
        match s.geometry {
            Some(g) if g.width > 100. && g.height > 100. => {
                // A size saved on a larger monitor would open off-screen.
                let size = vec2(g.width, g.height);
                let size = ctx
                    .input(|i| i.viewport().monitor_size)
                    .map_or(size, |m| size.min(m));
                builder = builder.with_position(pos2(g.x, g.y)).with_inner_size(size);
            }
            _ => builder = builder.with_inner_size([1400., 800.]),
        }
    }
    builder
}
/// Draw the viewer; `native` when it is its own native window.
pub fn view(ui: &mut Ui, s: &mut ViewerShared, native: bool) {
    s.native = native;
    body(ui, s);
}
/// Requests the main window handles at the start of its next frame.
pub fn pending(s: &ViewerShared) -> bool {
    s.snapshot_command.is_some()
        || s.lut_command.is_some()
        || s.step != 0
        || s.clip_step != 0
        || s.clip_exposure_delta != 0.
        || s.requested_frame.is_some()
        || !s.drops.is_empty()
}
/// Whether what the viewer draws from main window state changed since this
/// last returned true.
pub fn changed(s: &mut ViewerShared) -> bool {
    let shown = Shown {
        title: title(s),
        snapshot_showing: s.showing_snapshot().is_some(),
        presentation: s.state.presentation(s.processing_key),
        settings_error: s.settings_error.clone(),
        import_note: s.import_note.clone(),
        batch_active: s.batch_active,
        sequence: s.sequence.as_ref().map(|q| q.key.clone()),
        display: s.state.display,
        lut: s.lut.as_ref().map(|l| l.id),
        lut_gamut: s.lut_gamut,
        lut_path: s.lut_path.clone(),
        lut_shaper: s.lut_shaper.clone(),
        lut_error: s.lut_error.clone(),
        lut_baked: s.lut_baked,
        cfa_mode: s.cfa_mode,
        view: (s.framing, s.zoom, s.center),
        pixel_aspect: s.pixel_aspect,
        output_framing: s.output_framing,
        clip_exposure: s.clip_exposure.clone(),
        adjusting: s.adjusting,
        blank: s.blank,
    };
    if s.shown.as_ref() == Some(&shown) {
        return false;
    }
    s.shown = Some(shown);
    true
}
/// Return the floating viewer to the main window.
pub fn dock(s: &mut ViewerShared) {
    s.floating = false;
    s.fresh = true;
    s.pending_fit = None;
}
fn title(s: &ViewerShared) -> String {
    let Some(target) = s.state.target() else {
        return "vkraw viewer — Select a RAW frame".into();
    };
    let state = match s.state.presentation(s.processing_key) {
        Presentation::Image { error: Some(_), .. } => "update failed".into(),
        Presentation::Image {
            current: true,
            updating: false,
            ..
        } => "current".to_owned(),
        Presentation::Image { updating: true, .. } => "updating".into(),
        Presentation::Image { .. } => "previous settings".into(),
        Presentation::Loading { .. } => "rendering".into(),
        Presentation::Error { .. } => "error".into(),
        Presentation::Empty => String::new(),
    };
    let (gamut, revision) = s
        .state
        .image()
        .filter(|i| i.frame == target.frame)
        .map_or(("…".into(), 0), |i| (i.view.gamut.clone(), i.revision));
    format!(
        "vkraw viewer — {} · {} · {} · r{revision} · {state}",
        target.name, s.mode_label, gamut
    )
}
/// Read the native floating window's close request, geometry and drops.
pub fn window_input(ctx: &egui::Context, s: &mut ViewerShared) {
    let (close, geometry, drops) = ctx.input(|i| {
        let v = i.viewport();
        let geometry = match (v.outer_rect, v.inner_rect) {
            (Some(outer), Some(inner)) => Some(Geometry {
                x: outer.min.x,
                y: outer.min.y,
                width: inner.width(),
                height: inner.height(),
            }),
            _ => None,
        };
        (
            v.close_requested(),
            geometry,
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect::<Vec<_>>(),
        )
    });
    if close {
        dock(s);
    }
    if geometry.is_some() && geometry != s.geometry {
        s.geometry = geometry;
    }
    if !drops.is_empty() {
        // Imported into the queue (the displayed frame does not change), or a LUT.
        if !drops.iter().all(|p| vkraw_app::settings::is_cube(p)) {
            s.import_note = Some("Adding dropped items to the queue…".into());
        }
        s.drops.extend(drops);
    }
}
/// While files are dragged over the native floating window.
pub fn drop_overlay(ctx: &egui::Context) {
    if ctx.input(|i| !i.raw.hovered_files.is_empty()) {
        let rect = ctx.content_rect();
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("viewer-drop"),
        ));
        painter.rect_filled(rect, 0., Color32::from_black_alpha(140));
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "Drop to add to the queue (the viewer keeps its frame), or a .cube LUT",
            egui::FontId::proportional(20.),
            Color32::WHITE,
        );
    }
}
fn body(ui: &mut Ui, s: &mut ViewerShared) {
    snapshot_keys(ui, s);
    navigation_keys(ui, s);
    egui::TopBottomPanel::top("viewer-controls").show_inside(ui, |ui| controls(ui, s));
    egui::TopBottomPanel::bottom("viewer-status").show_inside(ui, |ui| status(ui, s));
    s.time_bar_drag = false;
    if s.sequence.is_some() {
        egui::TopBottomPanel::bottom("viewer-sequence")
            .show_inside(ui, |ui| sequence_slider(ui, s));
    }
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(Color32::BLACK))
        .show_inside(ui, |ui| image_area(ui, s));
}
/// T toggles once per press; key repeats are ignored. Text edits keep T.
pub(crate) fn snapshot_keys(ui: &Ui, s: &mut ViewerShared) {
    let typing = ui
        .memory(|m| m.focused())
        .is_some_and(|id| egui::TextEdit::load_state(ui.ctx(), id).is_some());
    if (s.native || ui.rect_contains_pointer(ui.max_rect())) && !typing {
        let command = ui.input(|i| {
            i.events.iter().find_map(|event| {
                if let egui::Event::Key {
                    key: egui::Key::T,
                    pressed: true,
                    repeat: false,
                    modifiers,
                    ..
                } = event
                {
                    if modifiers.matches_exact(egui::Modifiers::CTRL) {
                        Some(SnapshotCommand::Capture)
                    } else if modifiers.matches_exact(egui::Modifiers::SHIFT) {
                        Some(SnapshotCommand::Clear)
                    } else if modifiers.is_none() {
                        Some(SnapshotCommand::Toggle)
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
        });
        if let Some(command) = command {
            s.snapshot_command = Some(command);
            ui.input_mut(|i| {
                i.consume_key(i.modifiers, egui::Key::T);
            });
            ui.ctx().request_repaint_of(ViewportId::ROOT);
        }
    }
}
/// Modified navigation keys also work with a focused timeline or button.
fn navigation_keys(ui: &Ui, s: &mut ViewerShared) {
    let typing = ui
        .memory(|m| m.focused())
        .is_some_and(|id| egui::TextEdit::load_state(ui.ctx(), id).is_some());
    if typing || !(s.native || ui.rect_contains_pointer(ui.max_rect())) {
        return;
    }
    ui.input_mut(|i| {
        let shift = egui::Modifiers::SHIFT;
        let jump = egui::Modifiers::ALT | egui::Modifiers::SHIFT;
        let mut steps = |modifiers| {
            consume_presses(i, modifiers, egui::Key::F)
                - consume_presses(i, modifiers, egui::Key::D)
        };
        // Ten-frame jumps are consumed without a sequence too, so they
        // never reach the plain-key handlers.
        let (one, ten) = (steps(shift), steps(jump));
        if s.sequence.is_some() {
            s.step += one + 10 * ten;
        } else {
            s.clip_step += one;
        }
    });
}
/// Consume the presses of `key` made with exactly `modifiers`, as recorded
/// on each key event. A frame's input can end after a modifier is released,
/// so `InputState::modifiers` may no longer show the one held at the press.
fn consume_presses(i: &mut egui::InputState, modifiers: egui::Modifiers, key: egui::Key) -> i32 {
    let mut count = 0;
    i.events.retain(|event| {
        let matched = matches!(
            event,
            egui::Event::Key { key: k, pressed: true, modifiers: m, .. }
                if *k == key && m.matches_exact(modifiers)
        );
        count += i32::from(matched);
        !matched
    });
    count
}
fn sequence_slider(ui: &mut Ui, s: &mut ViewerShared) {
    let Some(sequence) = s.sequence.clone() else {
        return;
    };
    let Some((mut index, _)) = s.current_member() else {
        return;
    };
    let members = &sequence.members;
    ui.horizontal(|ui| {
        for (label, hover, command) in [
            (
                "◀",
                "Play backwards (J)",
                Transport::Play(Direction::Reverse),
            ),
            ("⏸", "Pause (K)", Transport::Pause),
            ("▶", "Play (L)", Transport::Play(Direction::Forward)),
        ] {
            let active = match command {
                Transport::Play(direction) => s.playing == Some(direction),
                Transport::Pause => false,
            };
            if ui
                .selectable_label(active, label)
                .on_hover_text(hover)
                .clicked()
            {
                s.transport = Some(command);
            }
        }
        let member = &members[index];
        ui.label(format!(
            "Frame {:0width$} · {} / {}",
            member.number,
            index + 1,
            members.len(),
            width = member.padding
        ));
        let first = &members[0];
        let last = &members[members.len() - 1];
        ui.label(format!("Range {}–{}", first.number, last.number));
        if s.in_out != [None; 2] {
            let [start, end] = s.in_out;
            let (start, end) = (start.unwrap_or(0), end.unwrap_or(members.len() - 1));
            ui.colored_label(
                IN_OUT,
                format!("In {} · Out {}", members[start].number, members[end].number),
            )
            .on_hover_text("Playback loops between the in and out points and only these frames export. Drag a marker on the time bar to move it; \\ clears both, Alt+I and Alt+O one.");
        }
        // On the time bar's row, so starting and stopping playback does not
        // add a status line and move the image.
        if let Some(meter) = s.meter {
            meter_label(ui, meter);
        }
    });
    let label_width = ui
        .painter()
        .layout_no_wrap(
            "Sequence frame".into(),
            egui::TextStyle::Body.resolve(ui.style()),
            ui.visuals().text_color(),
        )
        .size()
        .x;
    let track_width = (ui.available_width() - label_width - ui.spacing().item_spacing.x).max(40.);
    ui.spacing_mut().slider_width = track_width;
    let original_index = index;
    let slider = egui::Slider::new(&mut index, 0..=members.len() - 1)
        .show_value(false)
        .step_by(1.)
        .text("Sequence frame")
        .custom_formatter(|v, _| members[v.round() as usize].number.to_string());
    // The slider visits only existing frames, including across gaps.
    let response = crate::numeric::slider_without_handle(ui, slider).on_hover_text(
        "Choose an existing sequence frame for inspection. Gaps are skipped; Shift+Left/Right jumps ten frames. J, K and L play backwards, pause and play.\n\
Home and End go to the in and out points, or the first and last frame.\n\
I and O mark the in and out points at the frame shown; Ctrl+click left of the playhead marks the in point there, right of it the out point. Drag a marker to move it. \\ clears both, Alt+I and Alt+O one; right-click for these too.",
    );
    // The response also covers the label; the track is the slider's width.
    let track =
        egui::Rect::from_min_size(response.rect.min, vec2(track_width, response.rect.height()));
    let span = crate::numeric::handle_span(track);
    let x_of = |i: usize| egui::lerp(span, i as f32 / (members.len() - 1).max(1) as f32);
    let last_index = members.len() - 1;
    let frame_at = |x: f32| {
        ((x - span.min) / span.span().max(1.) * last_index as f32)
            .round()
            .clamp(0., last_index as f32) as usize
    };
    let mut in_out = s.in_out;
    let marked = in_out != [None; 2];
    let (first, last) = (in_out[0].unwrap_or(0), in_out[1].unwrap_or(last_index));
    // The marker within reach of `x`; of two at one frame, the in point
    // left of it and the out point right of it.
    let point_at = |x: f32| {
        const REACH: f32 = 6.;
        let (d_in, d_out) = (x - x_of(first), x - x_of(last));
        if !marked || d_in.abs().min(d_out.abs()) > REACH {
            None
        } else if first == last {
            Some(if d_in < 0. { Point::In } else { Point::Out })
        } else if d_in.abs() <= d_out.abs() {
            Some(Point::In)
        } else {
            Some(Point::Out)
        }
    };
    // A marker grabbed when the button went down moves until it is released.
    let marking = ui.input(|i| i.modifiers.command || i.modifiers.ctrl);
    let drag_id = response.id.with("in_out_drag");
    // It still holds the playhead on the frame the button comes up.
    let mut grabbed = ui.data(|d| d.get_temp::<Point>(drag_id));
    let down = response.is_pointer_button_down_on();
    if down && grabbed.is_none() && !marking && ui.input(|i| i.pointer.primary_pressed()) {
        grabbed = ui
            .input(|i| i.pointer.press_origin())
            .and_then(|p| point_at(p.x));
    }
    ui.data_mut(|d| match grabbed.filter(|_| down) {
        Some(point) => d.insert_temp(drag_id, point),
        None => d.remove::<Point>(drag_id),
    });
    // A right button press opens the menu instead of moving the playhead.
    let secondary = ui.input(|i| {
        i.pointer.button_down(egui::PointerButton::Secondary)
            || i.pointer.button_released(egui::PointerButton::Secondary)
    });
    if marking || grabbed.is_some() || secondary {
        index = original_index;
    }
    let mut readout = None;
    if let Some(point) = grabbed
        && let Some(pointer) = response.interact_pointer_pos()
    {
        // A marker stops at the other one rather than crossing it.
        let at = frame_at(pointer.x);
        let (at, slot, mark): (_, _, fn(Option<u64>) -> Mark) = match point {
            Point::In => (at.min(last), 0, Mark::In),
            Point::Out => (at.max(first), 1, Mark::Out),
        };
        if in_out[slot] != Some(at) {
            s.mark = Some(mark(Some(members[at].number)));
            in_out[slot] = Some(at);
        }
        let name = if point == Point::In { "In" } else { "Out" };
        readout = Some((
            x_of(at),
            format!(
                "{name} {:0width$}",
                members[at].number,
                width = members[at].padding
            ),
        ));
    }
    if grabbed.is_some()
        || response.hovered()
            && ui
                .input(|i| i.pointer.hover_pos())
                .is_some_and(|p| point_at(p.x).is_some())
    {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    // A Ctrl+click marks the frame under the pointer instead of moving there.
    if marking
        && response.drag_started()
        && let Some(pointer) = response.interact_pointer_pos()
    {
        let at = frame_at(pointer.x);
        let number = Some(members[at].number);
        s.mark = match at.cmp(&original_index) {
            std::cmp::Ordering::Less => Some(Mark::In(number)),
            std::cmp::Ordering::Greater => Some(Mark::Out(number)),
            std::cmp::Ordering::Equal => None,
        };
    }
    let current = members[original_index].number;
    // The slider senses drags, not clicks, so its own context menu never
    // opens; sensing clicks too would delay the Ctrl+click's drag start.
    let right_click = response.contains_pointer()
        && ui.input(|i| i.pointer.button_clicked(egui::PointerButton::Secondary));
    egui::Popup::menu(&response)
        .open_memory(right_click.then_some(egui::SetOpenCommand::Bool(true)))
        .at_pointer_fixed()
        .show(|ui| {
            let items = [
                (
                    format!("Mark in at {current} (I)"),
                    true,
                    Mark::In(Some(current)),
                ),
                (
                    format!("Mark out at {current} (O)"),
                    true,
                    Mark::Out(Some(current)),
                ),
                (
                    "Clear in point (Alt+I)".into(),
                    s.in_out[0].is_some(),
                    Mark::In(None),
                ),
                (
                    "Clear out point (Alt+O)".into(),
                    s.in_out[1].is_some(),
                    Mark::Out(None),
                ),
                ("Clear in and out points (\\)".into(), marked, Mark::Clear),
            ];
            for (label, enabled, mark) in items {
                if ui.add_enabled(enabled, egui::Button::new(label)).clicked() {
                    s.mark = Some(mark);
                    ui.close();
                }
            }
        });
    let jump = if response.has_focus() {
        ui.input(|i| {
            if i.modifiers.matches_exact(egui::Modifiers::SHIFT) {
                10 * (i32::from(i.key_pressed(egui::Key::ArrowRight))
                    - i32::from(i.key_pressed(egui::Key::ArrowLeft)))
            } else {
                0
            }
        })
    } else {
        0
    };
    if jump != 0 {
        index =
            (original_index as i64 + i64::from(jump)).clamp(0, members.len() as i64 - 1) as usize;
    }
    s.time_bar_drag = response.dragged() && !marking && grabbed.is_none() && !secondary;
    if (response.changed() || jump != 0) && index != original_index {
        s.requested_frame = Some(members[index].id);
    }
    paint_time_bar(ui, track, x_of, index, in_out, members.len());
    if let Some((x, text)) = readout {
        paint_readout(ui, track, x, text, drag_id);
    }
}
/// The frame a dragged marker is on, in a tag above the time bar.
/// `framing` of the whole developed image, or None when it frames nothing.
fn output_plan(
    framing: OutputFraming,
    view: &vkraw_app::view::ViewImage,
    aspect: f64,
) -> Option<vkraw_core::framing::Plan> {
    let size = vkraw_core::image::Size::new(view.width, view.height).ok()?;
    vkraw_core::framing::plan(&framing, vkraw_core::image::Rect::full(size), aspect)
        .ok()
        .flatten()
}
/// Darken the image outside the output `crop` and outline it.
fn paint_crop(
    painter: &egui::Painter,
    rect: egui::Rect,
    placement: Placement,
    crop: vkraw_core::image::Rect,
    ppp: f32,
) {
    let point = |x: usize, y: usize| {
        let [px, py] = placement.screen_point([x as f32, y as f32]);
        pos2(px / ppp, py / ppp)
    };
    let inner = egui::Rect::from_min_max(
        point(crop.x, crop.y),
        point(crop.x + crop.width, crop.y + crop.height),
    );
    let shade = Color32::from_black_alpha(150);
    let painter = painter.with_clip_rect(rect);
    let outside = rect.expand(1.);
    for band in [
        egui::Rect::from_x_y_ranges(outside.x_range(), outside.top()..=inner.top()),
        egui::Rect::from_x_y_ranges(outside.x_range(), inner.bottom()..=outside.bottom()),
        egui::Rect::from_x_y_ranges(outside.left()..=inner.left(), inner.y_range()),
        egui::Rect::from_x_y_ranges(inner.right()..=outside.right(), inner.y_range()),
    ] {
        if band.is_positive() {
            painter.rect_filled(band, 0., shade);
        }
    }
    painter.rect_stroke(
        inner,
        0.,
        egui::Stroke::new(1_f32, Color32::from_white_alpha(160)),
        egui::StrokeKind::Middle,
    );
}
fn paint_readout(ui: &Ui, track: egui::Rect, x: f32, text: String, id: egui::Id) {
    let painter = ui
        .ctx()
        .layer_painter(egui::LayerId::new(egui::Order::Tooltip, id));
    let galley = painter.layout_no_wrap(
        text,
        egui::TextStyle::Small.resolve(ui.style()),
        Color32::from_gray(240),
    );
    let size = galley.size() + vec2(8., 4.);
    let left = (x - size.x / 2.).clamp(track.left(), (track.right() - size.x).max(track.left()));
    let tag = egui::Rect::from_min_size(pos2(left, track.top() - 8. - size.y), size);
    painter.rect(
        tag,
        3.,
        Color32::from_black_alpha(220),
        egui::Stroke::new(1_f32, IN_OUT),
        egui::StrokeKind::Inside,
    );
    painter.galley(tag.min + vec2(4., 2.), galley, Color32::from_gray(240));
}
/// The colour of the in and out points.
const IN_OUT: Color32 = Color32::from_rgb(96, 170, 255);
/// The in and out range over the slider's rail, and the playhead: a bar
/// taller than the track, in near white outlined dark, so it stands out
/// against any rail.
fn paint_time_bar(
    ui: &Ui,
    rect: egui::Rect,
    x_of: impl Fn(usize) -> f32,
    index: usize,
    [start, end]: [Option<usize>; 2],
    len: usize,
) {
    let painter = ui.painter();
    let y = rect.center().y;
    if start.is_some() || end.is_some() {
        let (x0, x1) = (x_of(start.unwrap_or(0)), x_of(end.unwrap_or(len - 1)));
        let band = egui::Rect::from_x_y_ranges(x0..=x1, y - 3.0..=y + 3.);
        painter.rect_filled(band, 1., IN_OUT.gamma_multiply(0.55));
        // Both ends get a marker, the clip's own end too, so either can be
        // seen and dragged.
        for (x, inward) in [(x0, 1.), (x1, -1.)] {
            let top = rect.top() - 1.;
            let bottom = rect.bottom() + 1.;
            let stroke = egui::Stroke::new(2_f32, IN_OUT);
            painter.line_segment([pos2(x, top), pos2(x, bottom)], stroke);
            // A bracket's foot points into the range.
            for y in [top, bottom] {
                painter.line_segment([pos2(x, y), pos2(x + 4. * inward, y)], stroke);
            }
        }
    }
    let x = x_of(index);
    let bar = egui::Rect::from_center_size(pos2(x, y), vec2(4., rect.height() + 8.));
    painter.rect(
        bar,
        1.,
        Color32::from_gray(240),
        egui::Stroke::new(1_f32, Color32::from_black_alpha(200)),
        egui::StrokeKind::Outside,
    );
}
fn controls(ui: &mut Ui, s: &mut ViewerShared) {
    ui.add_space(3.);
    ui.horizontal_wrapped(|ui| {
        let (label, hover) = if s.floating {
            ("Dock Viewer", "Return the viewer to the main window")
        } else {
            ("Float Viewer", "Show the viewer in its own window")
        };
        if ui.button(label).on_hover_text(hover).clicked() {
            if s.floating {
                dock(s);
            } else {
                s.floating = true;
            }
        }
        if s.native
            && ui
                .button("⛶ Fit window")
                .on_hover_text(if cfg!(target_os = "macos") {
                    "Resize the window to the image at the current zoom (Cmd+Shift+R)"
                } else {
                    "Resize the window to the image at the current zoom (Ctrl+Shift+R)"
                })
                .clicked()
        {
            s.resize_window = true;
        }
        zoom_menu(ui, s);
        ui.separator();
        for c in Channels::ALL {
            if ui
                .selectable_label(s.state.display.channels == c, c.label())
                .on_hover_text("Channel shown; a single channel is replicated to grey before exposure, tonescale and gamma")
                .clicked()
            {
                s.state.display.channels = c;
            }
        }
        ui.separator();
        ui.label("Exposure").on_hover_text(
            "Stops applied before tonescale and gamma: X = L·2^E. Display only; exports are unchanged. Ctrl-click the slider or value to reset to 0 EV.",
        );
        let edit = crate::numeric::edit(
            ui,
            &mut s.exposure_text,
            egui::Id::new("vkraw-viewer-exposure"),
            52.,
        );
        let r = edit
            .response
            .on_hover_text("Up/Down or the wheel step the digit at the cursor; Alt-drag steps; Ctrl-click resets to 0 EV");
        if edit.reset {
            s.state.display.exposure = 0.;
            s.sync_display_text();
        } else if edit.changed {
            match display::parse_exposure(&s.exposure_text) {
                Ok(v) => {
                    s.state.display.exposure = v;
                    s.exposure_error = None;
                }
                Err(e) => s.exposure_error = Some(e),
            }
        }
        if r.lost_focus() && s.exposure_error.is_none() {
            s.exposure_text = format!("{:+.2}", s.state.display.exposure);
        }
        ui.label("EV");
        let mut e = s.state.display.exposure;
        if exposure_slider(ui, &mut e) {
            s.state.display.exposure = e;
            s.exposure_text = format!("{e:+.2}");
            s.exposure_error = None;
        }
        ui.separator();
        let lut_applied = s.applied_lut().is_some();
        gamma_controls(ui, s, lut_applied);
        ui.separator();
        if ui
            .button("Reset display")
            .on_hover_text(
                "Exposure 0 EV, LUT on, tonescale on, gamma 2.2 (1.0 with LUT), RGB (Shift+R)",
            )
            .clicked()
        {
            s.reset_display();
        }
        ui.separator();
        ui.add_enabled(
            !lut_applied,
            egui::Checkbox::new(&mut s.state.display.tonescale, "tonescale"),
        )
        .on_hover_text("Compresses highlights to help with image preview and evaluation. Applied after exposure and before gamma; preview only, exports are unchanged.")
        .on_disabled_hover_text("The LUT replaces the tonescale. Untick LUT to use it.");
        ui.separator();
        lut_controls(ui, s);
    });
    for error in [&s.exposure_error, &s.gamma_error].into_iter().flatten() {
        ui.colored_label(
            ui.visuals().error_fg_color,
            format!("⚠ {error} (last valid value kept)"),
        );
    }
    ui.add_space(2.);
}
/// The LUT preview toggle and its file / shaper popover, to the right of
/// `tonescale` in the viewer controls bar.
fn lut_controls(ui: &mut Ui, s: &mut ViewerShared) {
    let lut_available = s.lut.is_some() && s.lut_gamut != LutGamut::Unavailable;
    let enabled_tip = if s.lut_baked {
        "Previews the loaded .cube LUT through its shaper colorspace (exposure before the LUT, gamma after it, no tonescale). Preview toggle only; Apply LUT is on in Output Settings so display-referred exports still bake it."
    } else {
        "Previews the loaded .cube LUT through its shaper colorspace (exposure before the LUT, gamma after it, no tonescale). Preview only; exports are unchanged unless Apply LUT is enabled for ProRes or JPEG."
    };
    let disabled_tip = if s.cfa_mode {
        "LUT preview applies to developed images; turn off CFA export first."
    } else if s.lut_error.is_some() {
        "The loaded LUT could not be read; open the LUT menu for details."
    } else if s.lut.is_some() && s.lut_gamut == LutGamut::Unavailable {
        "This frame has no colour calibration profile to convert into the LUT's shaper gamut."
    } else {
        "Load a .cube LUT from the menu beside this box (or drop one on the window) to preview it."
    };
    ui.add_enabled(
        lut_available,
        egui::Checkbox::new(&mut s.state.display.lut, "LUT"),
    )
    .on_hover_text(enabled_tip)
    .on_disabled_hover_text(disabled_tip);

    let button_label = match &s.lut_path {
        Some(path) => {
            let name = path.file_name().map_or_else(
                || path.display().to_string(),
                |n| n.to_string_lossy().into(),
            );
            format!("{} ⏷", truncate_label(&name, 26))
        }
        None => "None ⏷".into(),
    };
    let mut button = egui::Button::new(button_label);
    if s.lut_error.is_some() {
        button = button.stroke(egui::Stroke::new(1_f32, ui.visuals().error_fg_color));
    }
    let response = ui.add(button).on_hover_text(match &s.lut_path {
        Some(path) => {
            let shaper = vkraw_core::color::colorspace::Colorspace::by_id(&s.lut_shaper)
                .map_or(s.lut_shaper.as_str(), |c| c.label);
            format!(
                "{}\nShaper: {shaper}\nClick to change LUT or shaper colorspace",
                path.display()
            )
        }
        None => "Load a .cube LUT and choose its shaper colorspace".into(),
    });
    egui::Popup::menu(&response)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            ui.set_min_width(280.);
            ui.horizontal(|ui| {
                ui.label("File");
                let name = s.lut_path.as_deref().map_or("None".into(), |p| {
                    p.file_name()
                        .map_or_else(|| p.display().to_string(), |n| n.to_string_lossy().into())
                });
                let shown = ui.label(RichText::new(name).monospace());
                if let Some(p) = &s.lut_path {
                    shown.on_hover_text(p.display().to_string());
                }
            });
            ui.horizontal(|ui| {
                if ui.button("Load…").clicked() {
                    s.lut_command = Some(LutCommand::LoadDialog);
                    ui.close();
                }
                if s.lut_path.is_some() && ui.button("Clear").clicked() {
                    s.lut_command = Some(LutCommand::Clear);
                    ui.close();
                }
            });
            ui.separator();
            ui.label(RichText::new("Shaper").strong()).on_hover_text(
                "The camera log gamut and curve the .cube LUT expects, independent of the EXR output gamut and ProRes/JPEG output colorspace.",
            );
            let mut chosen: Option<String> = None;
            egui::ScrollArea::vertical()
                .id_salt("vkraw-viewer-lut-shaper")
                .max_height(220.)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    for space in &vkraw_core::color::colorspace::COLORSPACES {
                        if ui
                            .selectable_label(s.lut_shaper == space.id, space.label)
                            .clicked()
                        {
                            chosen = Some(space.id.to_owned());
                        }
                    }
                });
            if let Some(id) = chosen
                && id != s.lut_shaper
            {
                s.lut_shaper = id.clone();
                s.lut_command = Some(LutCommand::SetShaper(id));
            }
            ui.separator();
            if let Some(err) = &s.lut_error {
                ui.colored_label(ui.visuals().error_fg_color, format!("⚠ {err}"));
            }
            if s.cfa_mode {
                ui.label(
                    RichText::new("Preview disabled while CFA export is active.")
                        .small()
                        .weak(),
                );
            } else if s.lut_baked {
                ui.label(
                    RichText::new("Apply LUT is on: ProRes/JPEG exports bake this LUT.")
                        .small()
                        .weak(),
                );
            } else {
                ui.label(
                    RichText::new(
                        "Preview only. Enable Apply LUT in ProRes/JPEG Output Settings to bake.",
                    )
                    .small()
                    .weak(),
                );
            }
        });
}
fn truncate_label(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_owned();
    }
    let keep = max_chars.saturating_sub(1);
    let prefix: String = text.chars().take(keep).collect();
    format!("{prefix}…")
}
/// The gamma field and slider. Edits `lut_gamma` (default 1.0, applied after
/// the LUT) when a LUT is active, and `gamma` (default 2.2) otherwise.
fn gamma_controls(ui: &mut Ui, s: &mut ViewerShared, lut_applied: bool) {
    if s.gamma_for_lut != lut_applied {
        s.gamma_for_lut = lut_applied;
        s.gamma_text = format!("{:.2}", s.active_gamma());
        s.gamma_error = None;
    }
    let default = if lut_applied {
        display::LUT_GAMMA_DEFAULT
    } else {
        display::GAMMA_DEFAULT
    };
    let label_help = if lut_applied {
        "Power-law display gamma applied after the LUT, D = X^(1/G). Separate from the non-LUT gamma. Ctrl-click the slider or value to reset to 1.0."
    } else {
        "Pure power-law display encoding, D = X^(1/G). Separate from the demosaic interpolation transfer. Ctrl-click the slider or value to reset to 2.2."
    };
    let edit_help = format!(
        "Up/Down or the wheel step the digit at the cursor; Alt-drag steps; Ctrl-click resets to {default:.1}"
    );
    let slider_help =
        format!("Ctrl-click resets to {default:.1}. Hold Y and drag over the image to adjust.");
    ui.label("Gamma").on_hover_text(label_help);
    let edit = crate::numeric::edit(
        ui,
        &mut s.gamma_text,
        egui::Id::new("vkraw-viewer-gamma"),
        44.,
    );
    let r = edit.response.on_hover_text(edit_help);
    if edit.reset {
        let (target, reset_to) = s.active_gamma_mut();
        *target = reset_to;
        s.sync_display_text();
    } else if edit.changed {
        match display::parse_gamma(&s.gamma_text) {
            Ok(v) => {
                *s.active_gamma_mut().0 = v;
                s.gamma_error = None;
            }
            Err(e) => s.gamma_error = Some(e),
        }
    }
    if r.lost_focus() && s.gamma_error.is_none() {
        s.gamma_text = format!("{:.2}", s.active_gamma());
    }
    let mut g = s.active_gamma();
    let r = crate::numeric::slider(
        ui,
        egui::Slider::new(&mut g, display::GAMMA_MIN..=display::GAMMA_MAX).show_value(false),
    )
    .on_hover_text(slider_help);
    if crate::settings_ui::reset_click(ui, &r) {
        let (target, reset_to) = s.active_gamma_mut();
        *target = reset_to;
        s.sync_display_text();
    } else if r.changed() {
        *s.active_gamma_mut().0 = g;
        s.gamma_text = format!("{g:.2}");
        s.gamma_error = None;
    }
}
/// The zoom: a menu of framings and preset zooms that shows the current zoom;
/// a double-click types one instead.
fn zoom_menu(ui: &mut Ui, s: &mut ViewerShared) {
    let id = egui::Id::new("vkraw-viewer-zoom");
    if let Some(text) = &mut s.zoom_text {
        let zoom = parse_zoom(text);
        let color = zoom.is_err().then(|| ui.visuals().error_fg_color);
        let r = ui
            .add(
                egui::TextEdit::singleline(text)
                    .id(id)
                    .desired_width(64.)
                    .text_color_opt(color),
            )
            .on_hover_text(match &zoom {
                Ok(_) => "Enter applies; Escape cancels".to_owned(),
                Err(e) => e.clone(),
            });
        // Focused once it exists; losing focus later ends the entry.
        if !r.has_focus() && !r.lost_focus() && ui.memory(|m| m.focused().is_none()) {
            r.request_focus();
        }
        if r.lost_focus() {
            match zoom {
                Ok(zoom) if ui.input(|i| i.key_pressed(egui::Key::Enter)) => {
                    s.framing = Framing::Manual;
                    s.zoom = zoom;
                    s.zoom_text = None;
                }
                // Enter on an invalid zoom keeps it for correction.
                Err(_) if ui.input(|i| i.key_pressed(egui::Key::Enter)) => r.request_focus(),
                _ => s.zoom_text = None,
            }
        }
        return;
    }
    let percent = format!("{:.0}%", s.zoom * 100.);
    let label = match s.framing {
        Framing::Fit => format!("Fit · {percent}"),
        Framing::Fill => format!("Fill · {percent}"),
        Framing::Manual => percent,
    };
    let r = ui
        .add(egui::Button::new(format!("{label} ⏷")).min_size(vec2(96., 0.)))
        .on_hover_text(ZOOM_HELP);
    if r.double_clicked() {
        // The double-click's clicks opened and closed the menu.
        s.zoom_text = Some(format!("{:.0}", s.zoom * 100.));
    }
    egui::Popup::menu(&r).show(|ui| {
        for (label, framing) in [("Fit (F)", Framing::Fit), ("Fill (H)", Framing::Fill)] {
            if ui.selectable_label(s.framing == framing, label).clicked() {
                s.framing = framing;
            }
        }
        ui.separator();
        for zoom in ZOOM_PRESETS {
            let current = s.framing == Framing::Manual && s.zoom == zoom;
            if ui
                .selectable_label(current, format!("{:.0}%", zoom * 100.))
                .clicked()
            {
                s.framing = Framing::Manual;
                s.zoom = zoom;
            }
        }
    });
}
/// A typed zoom in percent, with or without the sign.
fn parse_zoom(text: &str) -> Result<f32, String> {
    let text = text.trim();
    let percent: f32 = text
        .strip_suffix('%')
        .unwrap_or(text)
        .trim()
        .parse()
        .map_err(|_| "Enter a zoom in percent, such as 150".to_owned())?;
    let (min, max) = (ZOOM_MIN * 100., ZOOM_MAX * 100.);
    if !(min..=max).contains(&percent) {
        return Err(format!("Zoom must be {min}% to {max}%"));
    }
    Ok(percent / 100.)
}
/// Click captures, then toggles between the snapshot and the live preview;
/// Ctrl-click takes a new snapshot and Shift-click clears it.
pub(crate) fn snapshot_button(ui: &mut Ui, s: &mut ViewerShared) {
    let label = if s.snapshot.is_some() {
        "Toggle Snapshot"
    } else {
        "Snapshot"
    };
    let response = ui.add_enabled(
        true,
        egui::Button::new(label)
            .min_size(vec2(120., 0.))
            .selected(s.showing_snapshot().is_some()),
    );
    if !response
        .on_hover_text("Store all current process settings and the matching preview. Click or press T to toggle settings states. The saved settings follow image navigation; their preview renders on demand. Display controls stay independent. Ctrl-click or Ctrl+T replaces the snapshot; Shift-click or Shift+T clears it. Kept until cleared or the application exits.")
        .clicked()
    {
        return;
    }
    let modifiers = ui.input(|i| i.modifiers);
    s.snapshot_command = Some(if modifiers.ctrl {
        SnapshotCommand::Capture
    } else if modifiers.shift {
        SnapshotCommand::Clear
    } else if s.snapshot.is_some() {
        SnapshotCommand::Toggle
    } else {
        SnapshotCommand::Capture
    });
    ui.ctx().request_repaint_of(ViewportId::ROOT);
}
/// The exposure slider: u in [-1, 1] maps to stops with finer control near
/// zero; −6, −2, 0, +2 and +6 EV fall at quarters of the track. Double-click resets.
fn exposure_slider(ui: &mut Ui, exposure: &mut f32) -> bool {
    let mut u = display::slider_from_exposure(*exposure);
    let response = crate::numeric::slider(
        ui,
        egui::Slider::new(&mut u, -1.0..=1.0)
            .show_value(false)
            .custom_formatter(|u, _| format!("{:+.2} EV", display::exposure_from_slider(u as f32))),
    );
    let response = response.on_hover_text(
        "Ctrl-click or double-click resets to 0. Hold E and drag over the image to adjust. This is the display only; Shift+E changes the clip's exposure.",
    );
    if response.double_clicked() || crate::settings_ui::reset_click(ui, &response) {
        *exposure = 0.;
        return true;
    }
    if response.changed() {
        *exposure = display::exposure_from_slider(u);
        return true;
    }
    false
}
/// Resize the window so its image `area` becomes `image` (points), and move
/// it if needed to stay on the monitor. None when nothing was requested.
fn fit_window(ctx: &egui::Context, area: egui::Vec2, image: egui::Vec2) -> Option<PendingFit> {
    let (inner, outer, monitor) = ctx.input(|i| {
        let v = i.viewport();
        (v.inner_rect, v.outer_rect, v.monitor_size)
    });
    let inner = inner?;
    let (size, position) = fit_geometry(inner, outer.unwrap_or(inner), monitor, area, image);
    if let Some(position) = position {
        ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(position));
    }
    if (size - inner.size()).abs().max_elem() < 0.5 {
        return None;
    }
    ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(size));
    Some(PendingFit {
        before: inner.size(),
        requested: size,
    })
}
/// The inner size (points) that makes the image `area` show `image`, no
/// larger than the monitor, and a new outer position when the window must
/// move to keep it on screen. The monitor's origin is unknown, so a window
/// lying within (0, 0)–monitor is taken to be on the primary monitor; on any
/// other monitor it stays put.
fn fit_geometry(
    inner: egui::Rect,
    outer: egui::Rect,
    monitor: Option<egui::Vec2>,
    area: egui::Vec2,
    image: egui::Vec2,
) -> (egui::Vec2, Option<egui::Pos2>) {
    let chrome = outer.size() - inner.size();
    let size = inner.size() - area + image;
    let Some(monitor) = monitor else {
        return (size.max(vec2(420., 300.)), None);
    };
    let size = size.min(monitor - chrome).max(vec2(420., 300.));
    let on_primary = egui::Rect::from_min_size(egui::Pos2::ZERO, monitor).contains_rect(outer);
    let position = outer
        .min
        .min((monitor - chrome - size).to_pos2())
        .max(egui::Pos2::ZERO);
    (
        size,
        (on_primary && position != outer.min).then_some(position),
    )
}
/// Viewer keys: R/G/B toggle a channel, Shift+R resets exposure, gamma and
/// channels, Ctrl+Shift+R (Cmd on macOS) fits the window to the image,
/// Left/Right step through a sequence (Shift jumps ten) or between stills,
/// Up/Down step through the queue's clips, Space toggles full frame, F or 0
/// fits, H fills, 1–5 zoom to 100–500% and Alt+1–5 to 100–20%, +/− double or
/// halve. Shift+F/D and Alt+Shift+F/D are handled by [`navigation_keys`].
const ZOOM_KEYS: [(egui::Key, f32); 5] = [
    (egui::Key::Num1, 1.),
    (egui::Key::Num2, 2.),
    (egui::Key::Num3, 3.),
    (egui::Key::Num4, 4.),
    (egui::Key::Num5, 5.),
];
fn keys(ui: &Ui, s: &mut ViewerShared) {
    let toggle = |s: &mut ViewerShared, c: Channels| {
        s.state.display.channels = if s.state.display.channels == c {
            Channels::Rgb
        } else {
            c
        };
    };
    ui.input(|i| {
        if i.modifiers.matches_exact(egui::Modifiers::SHIFT) && i.key_pressed(egui::Key::R) {
            s.reset_display();
        }
        if i.modifiers
            .matches_exact(egui::Modifiers::COMMAND | egui::Modifiers::SHIFT)
            && i.key_pressed(egui::Key::R)
        {
            s.resize_window = s.native;
        }
        if s.sequence.is_some()
            && (i.modifiers.is_none() || i.modifiers.matches_exact(egui::Modifiers::SHIFT))
        {
            let step = if i.modifiers.shift { 10 } else { 1 };
            if i.key_pressed(egui::Key::ArrowLeft) {
                s.step -= step;
            }
            if i.key_pressed(egui::Key::ArrowRight) {
                s.step += step;
            }
        }
        if s.sequence.is_none() && i.modifiers.is_none() {
            s.clip_step += i32::from(i.key_pressed(egui::Key::ArrowRight))
                - i32::from(i.key_pressed(egui::Key::ArrowLeft));
        }
        if s.sequence.is_some() && i.modifiers.matches_exact(egui::Modifiers::ALT) {
            if i.key_pressed(egui::Key::I) {
                s.mark = Some(Mark::In(None));
            }
            if i.key_pressed(egui::Key::O) {
                s.mark = Some(Mark::Out(None));
            }
        }
        // Not under `modifiers.any()`: some layouts need Shift or AltGr for \.
        if s.sequence.is_some() && !i.modifiers.command && i.key_pressed(egui::Key::Backslash) {
            s.mark = Some(Mark::Clear);
        }
        if i.modifiers.matches_exact(egui::Modifiers::ALT) {
            for (key, zoom) in ZOOM_KEYS {
                if i.key_pressed(key) {
                    s.framing = Framing::Manual;
                    s.zoom = 1. / zoom;
                }
            }
        }
        if i.modifiers.any() {
            return;
        }
        if i.key_pressed(egui::Key::ArrowUp) {
            s.clip_step -= 1;
        }
        if i.key_pressed(egui::Key::ArrowDown) {
            s.clip_step += 1;
        }
        if i.key_pressed(egui::Key::Space) {
            s.full_frame = !s.full_frame;
        }
        if s.sequence.is_some() {
            for (key, command) in [
                (egui::Key::J, Transport::Play(Direction::Reverse)),
                (egui::Key::K, Transport::Pause),
                (egui::Key::L, Transport::Play(Direction::Forward)),
            ] {
                if i.key_pressed(key) {
                    s.transport = Some(command);
                }
            }
            // Home and End go to the in and out points, else the clip's ends.
            if let Some(sequence) = &s.sequence {
                let [start, end] = s.in_out;
                let last = sequence.members.len() - 1;
                for (key, index) in [
                    (egui::Key::Home, start.unwrap_or(0)),
                    (egui::Key::End, end.unwrap_or(last)),
                ] {
                    if i.key_pressed(key) {
                        s.requested_frame = sequence.members.get(index).map(|m| m.id);
                    }
                }
            }
            if let Some(number) = s.current_member().map(|(_, m)| m.number) {
                if i.key_pressed(egui::Key::I) {
                    s.mark = Some(Mark::In(Some(number)));
                }
                if i.key_pressed(egui::Key::O) {
                    s.mark = Some(Mark::Out(Some(number)));
                }
            }
        }
        if i.key_pressed(egui::Key::R) {
            toggle(s, Channels::Red);
        }
        if i.key_pressed(egui::Key::B) {
            toggle(s, Channels::Blue);
        }
        if i.key_pressed(egui::Key::G) {
            toggle(s, Channels::Green);
        }
        if i.key_pressed(egui::Key::F) || i.key_pressed(egui::Key::Num0) {
            s.framing = Framing::Fit;
        }
        if i.key_pressed(egui::Key::H) {
            s.framing = Framing::Fill;
        }
        for (key, zoom) in ZOOM_KEYS {
            if i.key_pressed(key) {
                s.framing = Framing::Manual;
                s.zoom = zoom;
            }
        }
        if i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals) {
            s.framing = Framing::Manual;
            s.zoom = (s.zoom * 2.).min(ZOOM_MAX);
        }
        if i.key_pressed(egui::Key::Minus) {
            s.framing = Framing::Manual;
            s.zoom = (s.zoom / 2.).max(ZOOM_MIN);
        }
    });
}
fn stage_label(stage: Option<Stage>, batch: bool) -> &'static str {
    match stage {
        Some(Stage::Waiting) if batch => "Waiting for batch resources",
        Some(Stage::Waiting) => "Waiting for resources",
        Some(Stage::Decoding) => "Decoding",
        Some(Stage::Developing) => "Developing",
        _ => "Rendering",
    }
}
/// A preview's stage times. A stage restored from the cache says so rather
/// than showing the copy as its cost; the total is what this preview took,
/// and includes colour, which the GPU fuses into the demosaic.
fn timing_summary(t: &FrameTimings, start: Option<Boundary>) -> String {
    use crate::app::duration;
    if start == Some(Boundary::Developed) {
        return "cached".to_owned();
    }
    let stage = |time, cached: bool| {
        if cached {
            "cached".to_owned()
        } else {
            duration(time)
        }
    };
    let highlight = t.highlight.map_or(String::new(), |h| {
        format!(
            " · highlight {}",
            stage(h, start >= Some(Boundary::Highlighted))
        )
    });
    format!(
        "decode {} · demosaic {}{highlight} · total {}",
        stage(t.decode, start.is_some()),
        duration(t.demosaic),
        duration(t.total()),
    )
}
fn status(ui: &mut Ui, s: &mut ViewerShared) {
    ui.add_space(2.);
    if let Some(note) = s.import_note.clone() {
        ui.horizontal(|ui| {
            ui.label(format!("ℹ {note}"));
            if ui.small_button("✖").clicked() {
                s.import_note = None;
            }
        });
    }
    if let Some(error) = &s.settings_error {
        ui.colored_label(
            ui.visuals().warn_fg_color,
            format!("⚠ Settings are invalid; the preview is not updated: {error}"),
        );
    }
    let image = s.displayed_image();
    let mut open_details = false;
    if let Some(target) = s.displayed_target().or_else(|| s.state.target()) {
        ui.horizontal_wrapped(|ui| {
            // Metadata and inspector values describe the displayed pixels.
            ui.strong(&target.name);
            let Some(image) = image else {
                return;
            };
            let aspect = image.view.pixel_aspect(s.pixel_aspect);
            let shown = if aspect != 1. {
                format!(" · PAR {aspect:.2}")
            } else {
                String::new()
            };
            let output = output_plan(s.output_framing, &image.view, aspect)
                .map_or(String::new(), |p| {
                    format!(" · output {}×{}", p.size.width, p.size.height)
                });
            ui.label(format!(
                "{}×{}{shown}{output} · r{}",
                image.view.width, image.view.height, image.revision,
            ))
            .on_hover_text("Developed size, then the output size after crop and resize");
            ui.label("|");
            let timing = egui::Label::new(
                RichText::new(timing_summary(&image.timings, image.start)).strong(),
            )
            .sense(Sense::click());
            if ui
                .add(timing)
                .on_hover_text(format!("{}: where each step ran", crate::details_ui::TITLE))
                .clicked()
            {
                open_details = true;
            }
            if image.view.nonfinite > 0 {
                ui.colored_label(
                    ui.visuals().warn_fg_color,
                    format!("⚠ {} NaN/infinite samples (checker marker)", image.view.nonfinite),
                );
            }
            if image.view.mosaic.is_some() {
                ui.label("CFA mosaic — inspect at 100% for photosite detail; zooming out averages sparse sites");
            }
            for warning in &image.warnings {
                ui.colored_label(ui.visuals().warn_fg_color, format!("⚠ {warning}"));
            }
        });
    } else {
        ui.strong("Select a RAW frame");
    }
    s.details_open |= open_details;
}
/// `23.9 / 24 fps`, red when playback falls behind its rate, green at it.
fn meter_label(ui: &mut Ui, meter: Meter) {
    let Some(fps) = meter.fps else {
        ui.label(format!("Playing · – / {} fps", rate_text(meter.target)));
        return;
    };
    let reached = (fps / meter.target).clamp(0., 1.) as f32;
    // Full speed is green; below 80% of it red.
    let t = ((reached - 0.8) / 0.2).clamp(0., 1.);
    let color = Color32::from_rgb(
        (230. * (1. - t) + 80. * t) as u8,
        (70. * (1. - t) + 200. * t) as u8,
        80,
    );
    let target = rate_text(meter.target);
    ui.colored_label(color, format!("Playing · {fps:.1} / {target} fps"));
}
/// A rate as `24` or `23.976`.
fn rate_text(fps: f64) -> String {
    let text = format!("{fps:.3}");
    text.trim_end_matches('0').trim_end_matches('.').to_owned()
}
impl ViewerShared {
    /// Whether a drag on the image or along the time bar is scrubbing
    /// through frames, which the main window develops cheaply
    /// ([`vkraw_app::scrub`]) in the playback lane.
    pub fn scrubbing(&self) -> bool {
        self.scrub.is_some() || self.time_bar_drag
    }
}
/// The member a scrub drag of `dx` points reaches from member `start`, when
/// a drag across `width` points spans every one of the `len` members.
fn scrub_index(start: usize, dx: f32, width: f32, len: usize) -> usize {
    if len == 0 || width <= 0. {
        return 0;
    }
    let steps = (dx / width * (len - 1) as f32).round();
    (start as f32 + steps).clamp(0., (len - 1) as f32) as usize
}
/// The overlay text for the value being adjusted, and its colour.
fn adjusting_label(s: &ViewerShared, adjusting: Adjusting) -> (String, Color32) {
    match (adjusting, &s.clip_exposure) {
        (Adjusting::Display, _) => (
            format!(
                "Display exposure {:+.2} EV (preview only)",
                s.state.display.exposure
            ),
            Color32::WHITE,
        ),
        (Adjusting::Gamma, _) => (
            format!("Gamma {:.2} (preview only)", s.active_gamma()),
            Color32::WHITE,
        ),
        (Adjusting::Clip, Some(status)) => match &status.disabled {
            None => (format!("Clip exposure: {}", status.text), CLIP_ACCENT),
            Some(reason) => (
                format!("Clip exposure cannot change: {reason}"),
                Color32::WHITE,
            ),
        },
        (Adjusting::Clip, None) => (
            "No clip to change the exposure of".to_owned(),
            Color32::WHITE,
        ),
    }
}
fn image_area(ui: &mut Ui, s: &mut ViewerShared) {
    let rect = ui.max_rect();
    let response = ui.allocate_rect(rect, Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    let message = |text: &str, color: Color32| {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            text,
            egui::FontId::proportional(18.),
            color,
        );
    };
    // Keys apply while the native viewer has focus, or while the pointer is
    // over an embedded viewer; never while a text field is being edited.
    if !ui.memory(|m| m.focused().is_some()) && (s.native || response.hovered()) {
        keys(ui, s);
    }
    if s.blank {
        painter.rect_filled(rect, 0., Color32::BLACK);
        return;
    }
    let presentation = s.state.presentation(s.processing_key);
    let image = {
        match presentation {
            Presentation::Empty => {
                message("Select a RAW frame", Color32::from_gray(230));
                return;
            }
            Presentation::Loading { name, stage } => {
                let (stage, batch) = s
                    .state
                    .stage()
                    .map_or((stage, false), |(st, b)| (Some(st), b));
                message(
                    &format!("{name}\n{}…", stage_label(stage, batch || s.batch_active)),
                    Color32::from_gray(230),
                );
                return;
            }
            Presentation::Error { name, message: m } => {
                message(
                    &format!("{name}\nCould not develop: {m}"),
                    Color32::from_rgb(255, 200, 200),
                );
                return;
            }
            Presentation::Image { .. } => s.state.image().cloned().unwrap(),
        }
    };
    let correction = s.correction;
    let ctx = ui.ctx().clone();
    let ppp = ctx.pixels_per_point();
    let view = &image.view;
    let (w, h) = (view.width as f32, view.height as f32);
    s.rescale_view([w, h]);
    // Stored pixels are shown `aspect` times as wide as they are tall:
    // `zoom` is framebuffer pixels per stored pixel down, `zoom * aspect`
    // across, and `center` stays in stored pixels.
    let aspect = view.pixel_aspect(s.pixel_aspect) as f32;
    let shown_w = w * aspect;
    let px = |p: egui::Pos2| [p.x * ppp, p.y * ppp];
    let [left, top] = px(rect.min);
    let [right, bottom] = px(rect.max);
    let centre_px = [(left + right) / 2., (top + bottom) / 2.];
    let image_size = vec2(shown_w, h) * s.zoom / ppp;
    if std::mem::take(&mut s.resize_window) {
        s.pending_fit = fit_window(&ctx, rect.size(), image_size);
        s.framing = Framing::Manual;
        s.center = [w / 2., h / 2.];
    } else if let Some(pending) = s.pending_fit {
        // Once the resize lands the toolbar and status bar may wrap
        // differently; correct once for the new chrome. Any other size
        // change (the user, or the system refusing) drops the request.
        let inner = ctx.input(|i| i.viewport().inner_rect.map(|r| r.size()));
        if inner != Some(pending.before) {
            s.pending_fit = None;
            if inner.is_some_and(|i| (i - pending.requested).abs().max_elem() < 1.) {
                fit_window(&ctx, rect.size(), image_size);
            }
        }
    }
    if s.framing != Framing::Manual {
        let (x, y) = ((right - left) / shown_w, (bottom - top) / h);
        let zoom = if s.framing == Framing::Fit {
            x.min(y)
        } else {
            x.max(y)
        };
        s.zoom = zoom.min(FIT_ZOOM_MAX);
        s.center = [w / 2., h / 2.];
    }
    // Zoom to cursor and pan.
    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
    if response.hovered()
        && scroll != 0.
        && let Some(pointer) = response.hover_pos()
    {
        let p = px(pointer);
        let image_point = [
            s.center[0] + (p[0] - centre_px[0]) / (s.zoom * aspect),
            s.center[1] + (p[1] - centre_px[1]) / s.zoom,
        ];
        let min = ((right - left) / shown_w).min((bottom - top) / h).min(1.) / 4.;
        s.zoom = (s.zoom * (scroll * WHEEL_ZOOM).exp()).clamp(min, ZOOM_MAX);
        s.center = [
            image_point[0] - (p[0] - centre_px[0]) / (s.zoom * aspect),
            image_point[1] - (p[1] - centre_px[1]) / s.zoom,
        ];
        s.framing = Framing::Manual;
    }
    let (delta, modifiers, primary, middle, origin_press) = ui.input(|i| {
        (
            i.pointer.delta(),
            i.modifiers,
            i.pointer.primary_down(),
            i.pointer.middle_down(),
            i.pointer.press_origin(),
        )
    });
    let ctrl = modifiers.ctrl || modifiers.command;
    let typing = ui.memory(|m| m.focused().is_some());
    // Holding E or Y while dragging adjusts exposure or gamma instead of
    // panning: left lowers, right raises.
    let (hold_e, hold_y) = ui.input(|i| (i.key_down(egui::Key::E), i.key_down(egui::Key::Y)));
    let adjusting = !typing && !ctrl && (hold_e || hold_y);
    // Shift+E changes the clip's exposure, which develops with the image;
    // E alone stays the display exposure.
    let clip_exposure = hold_e && modifiers.shift;
    s.adjusting = match (adjusting, hold_e, clip_exposure) {
        (false, ..) => None,
        (true, true, true) => Some(Adjusting::Clip),
        (true, true, false) => Some(Adjusting::Display),
        (true, false, _) => Some(Adjusting::Gamma),
    };
    if adjusting && response.dragged_by(egui::PointerButton::Primary) {
        let dx = response.drag_delta().x;
        if dx != 0. {
            if clip_exposure {
                s.clip_exposure_delta += f64::from(dx * DRAG_EXPOSURE);
            } else if hold_e {
                s.state.display.exposure = (s.state.display.exposure + dx * DRAG_EXPOSURE)
                    .clamp(display::EXPOSURE_MIN, display::EXPOSURE_MAX);
            } else {
                let target = s.active_gamma_mut().0;
                *target = (*target + dx * DRAG_GAMMA).clamp(display::GAMMA_MIN, display::GAMMA_MAX);
            }
            s.sync_display_text();
        }
    }
    // A plain left drag on a clip or sequence scrubs its frames, like
    // dragging the sequence slider: the image's width spans the whole clip.
    let scrubbing = s.sequence.is_some() && !adjusting && !ctrl && !modifiers.alt;
    if !scrubbing || !response.dragged_by(egui::PointerButton::Primary) {
        s.scrub = None;
    } else if let (Some(sequence), Some(pointer)) = (&s.sequence, response.interact_pointer_pos()) {
        let current = s
            .requested_frame
            .or_else(|| s.state.target().map(|t| t.frame));
        let members = &sequence.members;
        let (start_x, start) = *s.scrub.get_or_insert_with(|| {
            let index = members.iter().position(|m| Some(m.id) == current);
            (pointer.x, index.unwrap_or(0))
        });
        let index = scrub_index(start, pointer.x - start_x, rect.width(), members.len());
        if members[index].id != current.unwrap_or(members[index].id) {
            s.requested_frame = Some(members[index].id);
        }
    }
    // Any other left drag pans, as does Alt+left-drag; so does a middle drag
    // without Alt (with Alt it zooms). A still image pans with a plain drag.
    let pan_left =
        response.dragged_by(egui::PointerButton::Primary) && !ctrl && !adjusting && !scrubbing;
    let pan_middle = response.dragged_by(egui::PointerButton::Middle) && !modifiers.alt;
    if pan_left || pan_middle {
        let d = response.drag_delta();
        s.center[0] -= d.x * ppp / (s.zoom * aspect);
        s.center[1] -= d.y * ppp / s.zoom;
        s.framing = Framing::Manual;
    }
    // Ctrl+left-drag or Alt+middle-drag zooms: right or up zooms in, around
    // the point where the drag started.
    let zoom_drag = (ctrl && primary) || (modifiers.alt && middle);
    if zoom_drag && (response.hovered() || s.zoom_anchor.is_some()) {
        let anchor = *s
            .zoom_anchor
            .get_or_insert_with(|| origin_press.map_or(centre_px, px));
        let amount = delta.x - delta.y;
        if amount != 0. {
            let image_point = [
                s.center[0] + (anchor[0] - centre_px[0]) / (s.zoom * aspect),
                s.center[1] + (anchor[1] - centre_px[1]) / s.zoom,
            ];
            let min = ((right - left) / shown_w).min((bottom - top) / h).min(1.) / 4.;
            s.zoom = (s.zoom * (amount * DRAG_ZOOM).exp()).clamp(min, ZOOM_MAX);
            s.center = [
                image_point[0] - (anchor[0] - centre_px[0]) / (s.zoom * aspect),
                image_point[1] - (anchor[1] - centre_px[1]) / s.zoom,
            ];
            s.framing = Framing::Manual;
        }
    } else {
        s.zoom_anchor = None;
    }
    let mut origin = [
        centre_px[0] - s.center[0] * s.zoom * aspect,
        centre_px[1] - s.center[1] * s.zoom,
    ];
    if s.zoom >= 1. {
        // Whole physical pixels, so 100% maps one sample to one pixel.
        origin = [origin[0].round(), origin[1].round()];
    }
    let placement = Placement {
        origin,
        zoom: s.zoom,
        aspect,
    };
    s.last_layout = Some(([left, top, right, bottom], placement));
    let quads = layout(view, placement, [left, top, right, bottom]);
    let applied_lut = s.applied_lut().cloned();
    let shader_correction = if applied_lut.is_some() {
        match s.lut_gamut {
            LutGamut::Matrix(m) => Some(m),
            LutGamut::Identity | LutGamut::Unavailable => None,
        }
    } else {
        correction
    };
    painter.add(egui_wgpu::Callback::new_paint_callback(
        rect,
        ImageCallback {
            image: image.clone(),
            comparison_image: s
                .snapshot
                .as_ref()
                .and_then(|snapshot| snapshot.cached.as_ref().map(|(image, _)| image.id())),
            quads,
            display: s.state.display,
            lut: applied_lut,
            correction: shader_correction,
        },
    ));
    if let Some(plan) = output_plan(s.output_framing, view, f64::from(aspect))
        && s.output_framing.crop_aspect.is_some()
    {
        paint_crop(&painter, rect, placement, plan.crop, ppp);
    }
    if let Some(render) = &s.render_state
        && render
            .renderer
            .read()
            .callback_resources
            .get::<ImageRenderer>()
            .is_some_and(|r| r.pending)
    {
        ctx.request_repaint();
    }
    // Label retained pixels separately from the requested frame.
    let previous_frame = s
        .state
        .image_target()
        .filter(|shown| s.state.target().is_some_and(|t| t.frame != shown.frame));
    let overlay = {
        match presentation {
            Presentation::Image { error: Some(e), .. } => Some(format!("Update failed: {e}")),
            Presentation::Image { .. } if previous_frame.is_some() => {
                let shown = previous_frame.map_or("previous frame", |t| t.name.as_str());
                Some(format!(
                    "{} — showing {shown}",
                    stage_label(s.state.stage().map(|(stage, _)| stage), s.batch_active)
                ))
            }
            Presentation::Image { .. } if correction.is_some() => {
                Some("Live colour — updating".to_owned())
            }
            Presentation::Image { updating: true, .. } => {
                Some("Updating — previous settings".to_owned())
            }
            Presentation::Image { current: false, .. } => {
                Some("Showing previous settings".to_owned())
            }
            _ if s.showing_snapshot().is_some() => Some("Snapshot settings".to_owned()),
            _ => None,
        }
    };
    if let Some(text) = overlay {
        let galley = painter.layout_no_wrap(text, egui::FontId::proportional(15.), Color32::WHITE);
        let at = rect.left_top() + vec2(10., 10.);
        painter.rect_filled(
            egui::Rect::from_min_size(at, galley.size() + vec2(12., 8.)),
            4.,
            Color32::from_black_alpha(180),
        );
        painter.galley(at + vec2(6., 4.), galley, Color32::WHITE);
    }
    // The value being adjusted, over the image so the layout stays put.
    if let Some(adjusting) = s.adjusting {
        let (label, accent) = adjusting_label(s, adjusting);
        let galley = painter.layout_no_wrap(label, egui::FontId::proportional(16.), accent);
        let at = pos2(
            rect.center().x - galley.size().x / 2. - 8.,
            rect.top() + 10.,
        );
        painter.rect_filled(
            egui::Rect::from_min_size(at, galley.size() + vec2(16., 10.)),
            4.,
            Color32::from_black_alpha(190),
        );
        painter.galley(at + vec2(8., 5.), galley, accent);
    }
    // Pixel inspector from the retained float data, not display pixels: on
    // the host, or one texel read back from a frame kept on the GPU.
    if let Some(pointer) = response.hover_pos() {
        let p = px(pointer);
        // Back to stored pixels, which the inspector reports.
        let [fx, fy] = placement.image_point(p);
        let (x, y) = (fx as usize, fy as usize);
        let inspection = if fx < 0. || fy < 0. {
            None
        } else if let Some(texel) = view.gpu_texel(x, y) {
            let rgb = s
                .render_state
                .as_ref()
                .and_then(|render| s.probe.sample(render, image.id(), view, texel));
            if rgb.is_none() {
                ctx.request_repaint();
            }
            rgb.and_then(|rgb| view.inspect_with(x, y, |_, _| rgb))
        } else {
            view.inspect(x, y)
        };
        if let Some(i) = inspection {
            let rgb = correction.map_or(i.rgb, |c| c.apply(i.rgb));
            let site = i.site.map_or(String::new(), |c| {
                format!(" · CFA site {}", ["R", "G", "B"][c])
            });
            let text = format!(
                "x {} y {} (sensor {}, {}){site}\n{:>12.6} {:>12.6} {:>12.6}",
                i.x, i.y, i.source_x, i.source_y, rgb[0], rgb[1], rgb[2],
            );
            let galley = painter.layout_no_wrap(text, egui::FontId::monospace(12.), Color32::WHITE);
            let at = egui::pos2(rect.left() + 10., rect.bottom() - galley.size().y - 18.);
            painter.rect_filled(
                egui::Rect::from_min_size(at, galley.size() + vec2(12., 8.)),
                4.,
                Color32::from_black_alpha(190),
            );
            painter.galley(at + vec2(6., 4.), galley, Color32::WHITE);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_scrub_drag_across_the_image_spans_the_clip_and_clamps() {
        use super::scrub_index;
        assert_eq!(scrub_index(0, 0., 800., 101), 0);
        assert_eq!(scrub_index(0, 800., 800., 101), 100);
        assert_eq!(scrub_index(0, 400., 800., 101), 50);
        assert_eq!(scrub_index(50, -200., 800., 101), 25);
        assert_eq!(scrub_index(90, 800., 800., 101), 100);
        assert_eq!(scrub_index(10, -800., 800., 101), 0);
        assert_eq!(scrub_index(0, 100., 800., 1), 0);
        assert_eq!(scrub_index(0, 100., 0., 5), 0);
    }
    use super::*;
    use egui::Rect;
    use std::time::Duration;

    const MONITOR: egui::Vec2 = vec2(2624., 1640.);

    fn timings(highlight: Option<u64>) -> FrameTimings {
        FrameTimings {
            decode: Duration::from_millis(300),
            demosaic: Duration::from_millis(400),
            highlight: highlight.map(Duration::from_millis),
            color: Duration::from_millis(50),
            ..FrameTimings::default()
        }
    }

    #[test]
    fn a_preview_from_the_file_reports_its_decode() {
        assert_eq!(
            timing_summary(&timings(Some(250)), None),
            "decode 300 ms · demosaic 400 ms · highlight 250 ms · total 1.00 s"
        );
    }

    #[test]
    fn a_cached_stage_reports_no_time_of_its_own_and_colour_counts_in_the_total() {
        assert_eq!(
            timing_summary(&timings(Some(250)), Some(Boundary::Decoded)),
            "decode cached · demosaic 400 ms · highlight 250 ms · total 1.00 s"
        );
        assert_eq!(
            timing_summary(&timings(Some(0)), Some(Boundary::Highlighted)),
            "decode cached · demosaic 400 ms · highlight cached · total 750 ms"
        );
    }

    #[test]
    fn a_preview_past_the_highlight_stage_reports_it_cached() {
        assert_eq!(
            timing_summary(&timings(Some(0)), Some(Boundary::Demosaiced)),
            "decode cached · demosaic 400 ms · highlight cached · total 750 ms"
        );
    }

    #[test]
    fn a_finished_preview_from_the_cache_reports_no_stages() {
        assert_eq!(
            timing_summary(&FrameTimings::default(), Some(Boundary::Developed)),
            "cached"
        );
    }

    #[test]
    fn a_frame_without_highlight_work_omits_the_stage() {
        assert_eq!(
            timing_summary(&timings(None), Some(Boundary::Highlighted)),
            "decode cached · demosaic 400 ms · total 750 ms"
        );
    }
    /// A window with a 28-point title bar whose inner area starts at `at`.
    fn window(at: egui::Pos2, inner: egui::Vec2) -> (Rect, Rect) {
        let inner = Rect::from_min_size(at, inner);
        let outer = Rect::from_min_max(inner.min - vec2(0., 28.), inner.max);
        (inner, outer)
    }

    #[test]
    fn growing_past_the_monitor_stays_on_it() {
        let (inner, outer) = window(pos2(363., 53.), vec2(1000., 800.));
        let (size, position) = fit_geometry(
            inner,
            outer,
            Some(MONITOR),
            vec2(1000., 700.),
            vec2(3520., 2344.),
        );
        assert_eq!(size, vec2(2624., 1612.));
        let position = position.expect("moved to fit");
        assert!(position.x >= 0. && position.y >= 0.);
        assert!(position.x + size.x <= MONITOR.x && position.y + 28. + size.y <= MONITOR.y);
    }

    #[test]
    fn shrinking_keeps_the_window_where_it_is() {
        let (inner, outer) = window(pos2(300., 128.), vec2(1500., 700.));
        let (size, position) = fit_geometry(
            inner,
            outer,
            Some(MONITOR),
            vec2(1500., 600.),
            vec2(800., 600.),
        );
        assert_eq!(size, vec2(800., 700.));
        assert_eq!(position, None);
    }

    #[test]
    fn a_window_off_the_primary_monitor_is_not_moved() {
        let (inner, outer) = window(pos2(-1500., 100.), vec2(1000., 800.));
        let (size, position) = fit_geometry(
            inner,
            outer,
            Some(MONITOR),
            vec2(1000., 700.),
            vec2(3520., 2344.),
        );
        assert_eq!(size, vec2(2624., 1612.));
        assert_eq!(position, None);
    }

    #[test]
    fn the_minimum_window_size_holds() {
        let (inner, outer) = window(pos2(100., 128.), vec2(600., 500.));
        let (size, _) = fit_geometry(
            inner,
            outer,
            Some(MONITOR),
            vec2(600., 400.),
            vec2(50., 40.),
        );
        assert_eq!(size, vec2(420., 300.));
    }

    #[test]
    fn changing_stills_preserves_manual_framing() {
        let mut viewer = ViewerShared::new();
        viewer.framing = Framing::Manual;
        viewer.zoom = 3.;
        viewer.center = [120., 240.];
        viewer.set_target(
            Some(vkraw_app::viewer::ViewTarget {
                frame: 1,
                name: "test.dng".into(),
                source: vkraw_core::source::FrameSource::still("test.dng"),
            }),
            None,
        );
        assert_eq!(viewer.framing, Framing::Manual);
        assert_eq!((viewer.zoom, viewer.center), (3., [120., 240.]));
    }

    #[test]
    fn resolution_changes_preserve_fractional_center_and_screen_extent() {
        let mut v = ViewerShared::new();
        v.rescale_view([6000., 4000.]);
        v.framing = Framing::Manual;
        v.zoom = 2.;
        v.center = [4200., 1200.];
        v.rescale_view([3000., 2000.]);
        assert_eq!((v.zoom, v.center), (4., [2100., 600.]));
        v.rescale_view([6000., 4000.]);
        assert_eq!((v.zoom, v.center), (2., [4200., 1200.]));
        v.rescale_view([1200., 1600.]);
        assert_eq!((v.zoom, v.center), (10., [840., 480.]));
        v.rescale_view([1200., 1600.]);
        assert_eq!((v.zoom, v.center), (10., [840., 480.]));
    }

    #[test]
    fn snapshots_swap_complete_settings_without_an_image_and_clear_keeps_active() {
        use vkraw_app::settings::Settings;
        let mut v = ViewerShared::new();
        let mut settings = Settings::default();
        let original = settings.clone();
        v.snapshot_command = Some(SnapshotCommand::Capture);
        assert!(!v.process_snapshot(&mut settings, None));
        settings.hot_pixel_color_difference = false;
        settings.algorithm = "half".into();
        settings.sharpen = 0.7;
        let other = settings.clone();
        v.snapshot_command = Some(SnapshotCommand::Toggle);
        assert!(v.process_snapshot(&mut settings, None));
        assert_eq!(settings, original);
        v.snapshot_command = Some(SnapshotCommand::Toggle);
        assert!(v.process_snapshot(&mut settings, None));
        assert_eq!(settings, other);
        v.snapshot_command = Some(SnapshotCommand::Clear);
        assert!(!v.process_snapshot(&mut settings, None));
        assert_eq!(settings, other);
        v.snapshot_command = Some(SnapshotCommand::Toggle);
        assert!(!v.process_snapshot(&mut settings, None));
    }

    /// A frame's input can end after Shift is released: the F/D presses keep
    /// their own Shift and must step, not reach plain F (fit) or be dropped.
    #[test]
    fn shift_f_and_d_step_after_shift_is_released_within_a_frame() {
        use egui::{Key, Modifiers};
        let (shift, jump) = (Modifiers::SHIFT, Modifiers::SHIFT | Modifiers::ALT);
        for sequence in [false, true] {
            for (modifiers, key, steps) in [
                (shift, Key::F, 1),
                (shift, Key::D, -1),
                (jump, Key::F, 10),
                (jump, Key::D, -10),
            ] {
                let mut v = ViewerShared::new();
                v.native = true;
                v.framing = Framing::Manual;
                if sequence {
                    let paths = ["take_001.dng", "take_002.dng"].map(std::path::Path::new);
                    let found =
                        vkraw_app::sequence::detect([(1, paths[0], None), (2, paths[1], None)]);
                    v.sequence = found.into_iter().next().map(Arc::new);
                    assert!(v.sequence.is_some());
                }
                let press = |pressed| egui::Event::Key {
                    key,
                    physical_key: Some(key),
                    pressed,
                    repeat: false,
                    modifiers,
                };
                let input = egui::RawInput {
                    modifiers: Modifiers::NONE,
                    events: vec![press(true), press(false)],
                    ..Default::default()
                };
                let _ = egui::Context::default().run(input, |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| body(ui, &mut v));
                });
                let label = format!("{modifiers:?} {key:?} sequence={sequence}");
                assert_eq!(v.framing, Framing::Manual, "{label}");
                match (sequence, modifiers.alt) {
                    (true, _) => assert_eq!((v.step, v.clip_step), (steps, 0), "{label}"),
                    (false, false) => assert_eq!((v.step, v.clip_step), (0, steps), "{label}"),
                    // Ten-frame jumps only apply within a sequence.
                    (false, true) => assert_eq!((v.step, v.clip_step), (0, 0), "{label}"),
                }
            }
        }
    }
}
