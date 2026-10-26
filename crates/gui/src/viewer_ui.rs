//! The single viewer window: a native child viewport with a stable id.
use crate::render::{ImageCallback, ImageRenderer, Placement, layout};
use eframe::egui::{self, Color32, RichText, Sense, Ui, ViewportBuilder, ViewportId, pos2, vec2};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};
use vkraw_app::{
    coordinator::PreviewImage,
    display::{self, Channels},
    persist::Geometry,
    queue::FrameId,
    sequence::Sequence,
    viewer::{Presentation, ViewTarget, ViewerState},
};
use vkraw_core::scheduling::Stage;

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
const DRAG_GAMMA: f32 = 0.01;
pub fn id() -> ViewportId {
    ViewportId::from_hash_of("vkraw-viewer")
}
/// An immutable float preview; its existing retention keeps memory accounted.
struct Snapshot {
    image: Arc<PreviewImage>,
    target: ViewTarget,
    showing: bool,
    /// Shown because T is held; released when T is no longer down.
    held: bool,
}
pub struct ViewerShared {
    pub state: ViewerState,
    snapshot: Option<Snapshot>,
    /// Fit the frame to the window; set for each newly targeted frame.
    pub fit: bool,
    /// Framebuffer pixels per image pixel.
    pub zoom: f32,
    /// Image coordinate at the centre of the view.
    pub center: [f32; 2],
    pub processing_key: Option<u64>,
    pub settings_error: Option<String>,
    pub batch_active: bool,
    pub mode_label: String,
    /// Paths dropped on the viewer, for the main window to import.
    pub drops: Vec<PathBuf>,
    pub import_note: Option<String>,
    pub close_requested: bool,
    pub geometry: Option<Geometry>,
    /// Restore geometry when the window is created.
    fresh: bool,
    exposure_text: String,
    gamma_text: String,
    exposure_error: Option<String>,
    gamma_error: Option<String>,
    pub render_state: Option<egui_wgpu::RenderState>,
    /// The image area (framebuffer pixels: left, top, right, bottom) and
    /// placement of the last drawn frame.
    pub last_layout: Option<([f32; 4], Placement)>,
    /// Move the viewer by this many queued frames.
    pub step: i32,
    pub sequence: Option<Arc<Sequence<FrameId>>>,
    pub requested_frame: Option<FrameId>,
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
}
/// What the viewer draws from state the main window can change; the viewer
/// repaints itself for its own input.
#[derive(PartialEq)]
struct Shown {
    title: String,
    presentation: Presentation,
    settings_error: Option<String>,
    import_note: Option<String>,
    batch_active: bool,
    sequence: Option<vkraw_app::sequence::Key>,
    display: display::Display,
    view: (bool, f32, [f32; 2]),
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
            fit: true,
            zoom: 1.,
            center: [0., 0.],
            processing_key: None,
            settings_error: None,
            batch_active: false,
            mode_label: String::new(),
            drops: Vec::new(),
            import_note: None,
            close_requested: false,
            geometry: None,
            fresh: true,
            exposure_text: String::new(),
            gamma_text: String::new(),
            exposure_error: None,
            gamma_error: None,
            render_state: None,
            last_layout: None,
            step: 0,
            sequence: None,
            requested_frame: None,
            native: false,
            zoom_anchor: None,
            resize_window: false,
            pending_fit: None,
            shown: None,
        };
        shared.sync_display_text();
        shared
    }
    fn showing_snapshot(&self) -> Option<&Snapshot> {
        self.snapshot.as_ref().filter(|snapshot| snapshot.showing)
    }
    pub fn displayed_image(&self) -> Option<&Arc<PreviewImage>> {
        self.showing_snapshot()
            .map(|snapshot| &snapshot.image)
            .or_else(|| self.state.image())
    }
    fn displayed_target(&self) -> Option<&ViewTarget> {
        self.showing_snapshot()
            .map(|snapshot| &snapshot.target)
            .or_else(|| self.state.image_target())
    }
    fn capture_snapshot(&mut self) {
        if let (Some(image), Some(target)) = (self.state.image(), self.state.image_target()) {
            self.snapshot = Some(Snapshot {
                image: image.clone(),
                target: target.clone(),
                showing: false,
                held: false,
            });
        }
    }
    /// Keep the view transform when the next target belongs to this sequence.
    pub fn set_target(
        &mut self,
        target: Option<ViewTarget>,
        sequence: Option<Arc<Sequence<FrameId>>>,
    ) {
        let same_sequence = self.state.target().is_some()
            && self
                .sequence
                .as_ref()
                .zip(sequence.as_ref())
                .is_some_and(|(a, b)| a.key == b.key);
        if self.state.set_target(target) && !same_sequence {
            self.fit = true;
        }
        self.sequence = sequence;
    }
    pub fn sync_display_text(&mut self) {
        self.exposure_text = format!("{:+.2}", self.state.display.exposure);
        self.gamma_text = format!("{:.2}", self.state.display.gamma);
        self.exposure_error = None;
        self.gamma_error = None;
    }
}
/// Show (or keep showing) the viewer; call every frame while it is open.
pub fn show(ctx: &egui::Context, shared: Arc<Mutex<ViewerShared>>) {
    let builder = {
        let mut s = shared.lock().unwrap();
        let title = title(&s);
        let mut builder = ViewportBuilder::default()
            .with_title(&title)
            .with_min_inner_size([420., 300.])
            .with_drag_and_drop(true);
        if std::mem::take(&mut s.fresh) {
            s.shown = None;
            match s.geometry {
                Some(g) if g.width > 100. && g.height > 100. => {
                    // A size saved on a larger monitor would open off-screen.
                    let size = vec2(g.width, g.height);
                    let size = ctx
                        .input(|i| i.viewport().monitor_size)
                        .map_or(size, |m| size.min(m));
                    builder = builder.with_position(pos2(g.x, g.y)).with_inner_size(size);
                }
                _ => builder = builder.with_inner_size([1000., 760.]),
            }
        }
        let shown = Shown {
            title,
            presentation: s.state.presentation(s.processing_key),
            settings_error: s.settings_error.clone(),
            import_note: s.import_note.clone(),
            batch_active: s.batch_active,
            sequence: s.sequence.as_ref().map(|q| q.key.clone()),
            display: s.state.display,
            view: (s.fit, s.zoom, s.center),
        };
        if s.shown.as_ref() != Some(&shown) {
            s.shown = Some(shown);
            ctx.request_repaint_of(id());
        }
        builder
    };
    ctx.show_viewport_deferred(id(), builder, move |ctx, class| {
        let mut s = shared.lock().unwrap();
        let saved = (s.state.display, s.geometry);
        s.native = class != egui::ViewportClass::Embedded;
        if class == egui::ViewportClass::Embedded {
            // Without native child windows the viewer is an inner window.
            let mut open = true;
            egui::Window::new("Viewer")
                .id(egui::Id::new("vkraw-viewer-embedded"))
                .open(&mut open)
                .default_size([900., 640.])
                .show(ctx, |ui| body(ui, &mut s));
            if !open {
                s.close_requested = true;
                s.fresh = true;
            }
        } else {
            viewport(ctx, &mut s);
        }
        // Requests for the main window (queue steps, drops, display
        // changes to save) are handled in its update, which input to this
        // window alone does not run.
        if s.step != 0
            || s.requested_frame.is_some()
            || !s.drops.is_empty()
            || s.close_requested
            || (s.state.display, s.geometry) != saved
        {
            ctx.request_repaint_of(ViewportId::ROOT);
        }
    });
}
fn title(s: &ViewerShared) -> String {
    if let Some(snapshot) = s.showing_snapshot() {
        return format!(
            "vkraw viewer — Snapshot · {} · {} · r{}",
            snapshot.target.name, snapshot.image.view.gamut, snapshot.image.revision
        );
    }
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
fn viewport(ctx: &egui::Context, s: &mut ViewerShared) {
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
        s.close_requested = true;
        s.fresh = true;
    }
    if geometry.is_some() && geometry != s.geometry {
        s.geometry = geometry;
    }
    if !drops.is_empty() {
        // Imported into the queue; the displayed frame does not change.
        s.drops.extend(drops);
        s.import_note = Some("Adding dropped items to the queue…".into());
    }
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE)
        .show(ctx, |ui| body(ui, s));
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
            "Drop to add to the queue (the viewer keeps its frame)",
            egui::FontId::proportional(20.),
            Color32::WHITE,
        );
    }
}
fn body(ui: &mut Ui, s: &mut ViewerShared) {
    snapshot_keys(ui, s);
    egui::TopBottomPanel::top("viewer-controls").show_inside(ui, |ui| controls(ui, s));
    egui::TopBottomPanel::bottom("viewer-status").show_inside(ui, |ui| status(ui, s));
    if s.sequence.is_some() {
        egui::TopBottomPanel::bottom("viewer-sequence")
            .show_inside(ui, |ui| sequence_slider(ui, s));
    }
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(Color32::BLACK))
        .show_inside(ui, |ui| image_area(ui, s));
}
/// Holding T shows the snapshot until T is released (or the window loses
/// focus, which clears held keys); Ctrl+T takes a new snapshot and Shift+T
/// clears it. Keys work across viewer controls; text edits keep them for entry.
fn snapshot_keys(ui: &Ui, s: &mut ViewerShared) {
    let typing = ui
        .memory(|m| m.focused())
        .is_some_and(|id| egui::TextEdit::load_state(ui.ctx(), id).is_some());
    let before = s.showing_snapshot().is_some();
    if (s.native || ui.rect_contains_pointer(ui.max_rect())) && !typing {
        ui.input_mut(|i| {
            let m = i.modifiers;
            if m.matches_exact(egui::Modifiers::CTRL)
                && i.consume_key(egui::Modifiers::CTRL, egui::Key::T)
            {
                s.capture_snapshot();
            } else if m.matches_exact(egui::Modifiers::SHIFT)
                && i.consume_key(egui::Modifiers::SHIFT, egui::Key::T)
            {
                s.snapshot = None;
            } else if m.is_none()
                && i.consume_key(egui::Modifiers::NONE, egui::Key::T)
                && let Some(snapshot) = &mut s.snapshot
            {
                // Key repeats only re-assert the hold.
                snapshot.showing = true;
                snapshot.held = true;
            }
        });
    }
    if let Some(snapshot) = &mut s.snapshot
        && snapshot.held
        && !ui.input(|i| i.key_down(egui::Key::T))
    {
        snapshot.held = false;
        snapshot.showing = false;
    }
    if s.showing_snapshot().is_some() != before {
        ui.ctx().request_repaint_of(ViewportId::ROOT);
    }
}
fn sequence_slider(ui: &mut Ui, s: &mut ViewerShared) {
    let Some(sequence) = &s.sequence else {
        return;
    };
    let current = s
        .requested_frame
        .or_else(|| s.state.target().map(|t| t.frame));
    let Some(mut index) = sequence.members.iter().position(|m| Some(m.id) == current) else {
        return;
    };
    ui.horizontal(|ui| {
        let member = &sequence.members[index];
        ui.label(format!(
            "Frame {:0width$} · {} / {}",
            member.number,
            index + 1,
            sequence.members.len(),
            width = member.padding
        ));
        let first = &sequence.members[0];
        let last = &sequence.members[sequence.members.len() - 1];
        ui.label(format!("Range {}–{}", first.number, last.number));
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
    let slider = egui::Slider::new(&mut index, 0..=sequence.members.len() - 1)
        .show_value(false)
        .step_by(1.)
        .text("Sequence frame")
        .custom_formatter(|v, _| sequence.members[v.round() as usize].number.to_string());
    // The slider visits only existing frames, including across gaps.
    let response = ui.add(slider).on_hover_text(
        "Choose an existing sequence frame for inspection. Gaps are skipped; Shift+Left/Right jumps ten frames. No realtime playback.",
    );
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
        index = (original_index as i64 + i64::from(jump))
            .clamp(0, sequence.members.len() as i64 - 1) as usize;
    }
    if response.changed() || jump != 0 {
        s.requested_frame = Some(sequence.members[index].id);
    }
}
fn controls(ui: &mut Ui, s: &mut ViewerShared) {
    ui.add_space(3.);
    ui.horizontal_wrapped(|ui| {
        if ui.button("Fit").on_hover_text("Fit to window (F)").clicked() {
            s.fit = true;
        }
        if ui
            .button("100%")
            .on_hover_text("One image pixel per physical display pixel (1)")
            .clicked()
        {
            s.fit = false;
            s.zoom = 1.;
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
        ui.label(format!("{:.0}%", s.zoom * 100.));
        ui.separator();
        ui.label("Exposure").on_hover_text(
            "Stops applied before tonescale and gamma: X = L·2^E. Display only; exports are unchanged. Ctrl-click the slider or value to reset to 0 EV.",
        );
        let mut e = s.state.display.exposure;
        if exposure_slider(ui, &mut e) {
            s.state.display.exposure = e;
            s.exposure_text = format!("{e:+.2}");
            s.exposure_error = None;
        }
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
        ui.separator();
        ui.checkbox(&mut s.state.display.tonescale, "tonescale")
            .on_hover_text("Compresses highlights to help with image preview and evaluation. Applied after exposure and before gamma; preview only, exports are unchanged.");
        ui.separator();
        ui.label("Gamma").on_hover_text(
            "Pure power-law display encoding, D = X^(1/G). Separate from the demosaic interpolation transfer. Ctrl-click the slider or value to reset to 2.2.",
        );
        let mut g = s.state.display.gamma;
        let r = ui
            .add(
                egui::Slider::new(&mut g, display::GAMMA_MIN..=display::GAMMA_MAX)
                    .show_value(false),
            )
            .on_hover_text("Ctrl-click resets to 2.2. Hold Y and drag over the image to adjust.");
        if crate::settings_ui::reset_click(ui, &r) {
            s.state.display.gamma = display::GAMMA_DEFAULT;
            s.sync_display_text();
        } else if r.changed() {
            s.state.display.gamma = g;
            s.gamma_text = format!("{g:.2}");
            s.gamma_error = None;
        }
        let edit = crate::numeric::edit(
            ui,
            &mut s.gamma_text,
            egui::Id::new("vkraw-viewer-gamma"),
            44.,
        );
        let r = edit
            .response
            .on_hover_text("Up/Down or the wheel step the digit at the cursor; Alt-drag steps; Ctrl-click resets to 2.2");
        if edit.reset {
            s.state.display.gamma = display::GAMMA_DEFAULT;
            s.sync_display_text();
        } else if edit.changed {
            match display::parse_gamma(&s.gamma_text) {
                Ok(v) => {
                    s.state.display.gamma = v;
                    s.gamma_error = None;
                }
                Err(e) => s.gamma_error = Some(e),
            }
        }
        if r.lost_focus() && s.gamma_error.is_none() {
            s.gamma_text = format!("{:.2}", s.state.display.gamma);
        }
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
        if ui
            .button("Reset display")
            .on_hover_text("Exposure 0 EV, tonescale on, gamma 2.2, RGB (Shift+R)")
            .clicked()
        {
            s.state.display = display::Display::default();
            s.sync_display_text();
        }
        ui.separator();
        snapshot_button(ui, s);
    });
    for error in [&s.exposure_error, &s.gamma_error].into_iter().flatten() {
        ui.colored_label(
            ui.visuals().error_fg_color,
            format!("⚠ {error} (last valid value kept)"),
        );
    }
    ui.add_space(2.);
}
/// Click captures, then toggles between the snapshot and the live preview;
/// Ctrl-click takes a new snapshot and Shift-click clears it.
fn snapshot_button(ui: &mut Ui, s: &mut ViewerShared) {
    let label = if s.snapshot.is_some() {
        "Toggle Snapshot"
    } else {
        "Snapshot"
    };
    let response = ui.add_enabled(
        s.snapshot.is_some() || s.state.image().is_some(),
        egui::Button::new(label)
            .min_size(vec2(120., 0.))
            .selected(s.showing_snapshot().is_some()),
    );
    if !response
        .on_hover_text("Capture the current float image. Once stored, click to toggle between the snapshot and live preview, or hold T to show the snapshot until released; both use the current zoom, pan and display controls. Ctrl-click or Ctrl+T takes a new snapshot; Shift-click or Shift+T clears it. Kept in memory until cleared or the application exits.")
        .clicked()
    {
        return;
    }
    let modifiers = ui.input(|i| i.modifiers);
    if modifiers.ctrl {
        s.capture_snapshot();
    } else if modifiers.shift {
        s.snapshot = None;
    } else if let Some(snapshot) = &mut s.snapshot {
        snapshot.showing = !snapshot.showing;
    } else {
        s.capture_snapshot();
    }
    ui.ctx().request_repaint_of(ViewportId::ROOT);
}
/// The exposure slider: u in [-1, 1] maps to stops with finer control near
/// zero; ticks mark −6, −2, 0, +2 and +6 EV. Double-click resets.
fn exposure_slider(ui: &mut Ui, exposure: &mut f32) -> bool {
    let mut u = display::slider_from_exposure(*exposure);
    let response = ui.add(
        egui::Slider::new(&mut u, -1.0..=1.0)
            .show_value(false)
            .custom_formatter(|u, _| format!("{:+.2} EV", display::exposure_from_slider(u as f32))),
    );
    let rect = response.rect;
    let painter = ui.painter();
    let inset = rect.height() / 2.;
    for tick in display::EXPOSURE_TICKS {
        let t = (display::slider_from_exposure(tick) + 1.) / 2.;
        let x = rect.left() + inset + t * (rect.width() - 2. * inset);
        painter.line_segment(
            [pos2(x, rect.bottom() - 3.), pos2(x, rect.bottom() + 1.)],
            ui.visuals().widgets.noninteractive.fg_stroke,
        );
    }
    let response = response.on_hover_text(
        "Ticks: −6, −2, 0, +2, +6 EV. Ctrl-click or double-click resets to 0. Hold E and drag over the image to adjust.",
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
/// channels, Ctrl+Shift+R (Cmd on macOS) fits the window to the image, Left/Right step
/// through the queue (Shift jumps ten), F or 0 fits, 1–4 zoom to 100–400%, +/− double or halve.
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
            s.state.display = display::Display::default();
            s.sync_display_text();
        }
        if i.modifiers
            .matches_exact(egui::Modifiers::COMMAND | egui::Modifiers::SHIFT)
            && i.key_pressed(egui::Key::R)
        {
            s.resize_window = s.native;
        }
        if i.modifiers.is_none() || i.modifiers.matches_exact(egui::Modifiers::SHIFT) {
            let step = if i.modifiers.shift { 10 } else { 1 };
            if i.key_pressed(egui::Key::ArrowLeft) {
                s.step -= step;
            }
            if i.key_pressed(egui::Key::ArrowRight) {
                s.step += step;
            }
        }
        if i.modifiers.any() {
            return;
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
            s.fit = true;
        }
        for (key, zoom) in [
            (egui::Key::Num1, 1.),
            (egui::Key::Num2, 2.),
            (egui::Key::Num3, 3.),
            (egui::Key::Num4, 4.),
        ] {
            if i.key_pressed(key) {
                s.fit = false;
                s.zoom = zoom;
            }
        }
        if i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals) {
            s.fit = false;
            s.zoom = (s.zoom * 2.).min(ZOOM_MAX);
        }
        if i.key_pressed(egui::Key::Minus) {
            s.fit = false;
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
    if let Some(target) = s.displayed_target().or_else(|| s.state.target()) {
        ui.horizontal_wrapped(|ui| {
            // Metadata and inspector values describe the displayed pixels.
            ui.strong(&target.name);
            let Some(image) = image else {
                return;
            };
            let crop = image.view.crop();
            ui.label(format!(
                "{}×{} · orientation {} ({}) · crop {}×{} at {},{} · r{} · {}",
                image.view.width,
                image.view.height,
                image.view.orientation(),
                match image.view.orientation() {
                    1 => "as recorded",
                    2 => "mirrored",
                    3 => "rotated 180°",
                    4 => "flipped",
                    5 => "transposed",
                    6 => "rotated 90° clockwise",
                    7 => "transversed",
                    8 => "rotated 90° counter-clockwise",
                    _ => "unknown",
                },
                crop.width,
                crop.height,
                crop.x,
                crop.y,
                image.revision,
                image.backend,
            ));
            ui.label("|");
            let t = &image.timings;
            let highlight = t.highlight.map_or(String::new(), |h| {
                format!(" · highlight {}", crate::app::duration(h))
            });
            ui.label(
                RichText::new(format!(
                    "decode {} · demosaic {}{highlight} · color {} · total {}",
                    crate::app::duration(t.decode),
                    crate::app::duration(t.demosaic),
                    crate::app::duration(t.color),
                    crate::app::duration(
                        t.decode + t.demosaic + t.highlight.unwrap_or_default() + t.color
                    ),
                ))
                .strong(),
            );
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
    let presentation = s.state.presentation(s.processing_key);
    let image = if let Some(snapshot) = s.showing_snapshot() {
        snapshot.image.clone()
    } else {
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
    let ctx = ui.ctx().clone();
    let ppp = ctx.pixels_per_point();
    let view = &image.view;
    let (w, h) = (view.width as f32, view.height as f32);
    let px = |p: egui::Pos2| [p.x * ppp, p.y * ppp];
    let [left, top] = px(rect.min);
    let [right, bottom] = px(rect.max);
    let centre_px = [(left + right) / 2., (top + bottom) / 2.];
    let image_size = vec2(w, h) * s.zoom / ppp;
    if std::mem::take(&mut s.resize_window) {
        s.pending_fit = fit_window(&ctx, rect.size(), image_size);
        s.fit = false;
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
    if s.fit {
        // Toggling a differently sized snapshot must keep the live view's Fit.
        let reference = s.state.image().unwrap_or(&image);
        let (fit_w, fit_h) = (reference.view.width as f32, reference.view.height as f32);
        s.zoom = ((right - left) / fit_w)
            .min((bottom - top) / fit_h)
            .min(FIT_ZOOM_MAX);
        s.center = [fit_w / 2., fit_h / 2.];
    }
    // Zoom to cursor and pan.
    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
    if response.hovered()
        && scroll != 0.
        && let Some(pointer) = response.hover_pos()
    {
        let p = px(pointer);
        let image_point = [
            s.center[0] + (p[0] - centre_px[0]) / s.zoom,
            s.center[1] + (p[1] - centre_px[1]) / s.zoom,
        ];
        let min = ((right - left) / w).min((bottom - top) / h).min(1.) / 4.;
        s.zoom = (s.zoom * (scroll * WHEEL_ZOOM).exp()).clamp(min, ZOOM_MAX);
        s.center = [
            image_point[0] - (p[0] - centre_px[0]) / s.zoom,
            image_point[1] - (p[1] - centre_px[1]) / s.zoom,
        ];
        s.fit = false;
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
    if adjusting && response.dragged_by(egui::PointerButton::Primary) {
        let dx = response.drag_delta().x;
        if dx != 0. {
            if hold_e {
                s.state.display.exposure = (s.state.display.exposure + dx * DRAG_EXPOSURE)
                    .clamp(display::EXPOSURE_MIN, display::EXPOSURE_MAX);
            } else {
                s.state.display.gamma = (s.state.display.gamma + dx * DRAG_GAMMA)
                    .clamp(display::GAMMA_MIN, display::GAMMA_MAX);
            }
            s.sync_display_text();
        }
    }
    // Any other left drag pans, with or without Alt; so does a middle drag
    // without Alt (with Alt it zooms).
    let pan_left = response.dragged_by(egui::PointerButton::Primary) && !ctrl && !adjusting;
    let pan_middle = response.dragged_by(egui::PointerButton::Middle) && !modifiers.alt;
    if pan_left || pan_middle {
        let d = response.drag_delta();
        s.center[0] -= d.x * ppp / s.zoom;
        s.center[1] -= d.y * ppp / s.zoom;
        s.fit = false;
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
                s.center[0] + (anchor[0] - centre_px[0]) / s.zoom,
                s.center[1] + (anchor[1] - centre_px[1]) / s.zoom,
            ];
            let min = ((right - left) / w).min((bottom - top) / h).min(1.) / 4.;
            s.zoom = (s.zoom * (amount * DRAG_ZOOM).exp()).clamp(min, ZOOM_MAX);
            s.center = [
                image_point[0] - (anchor[0] - centre_px[0]) / s.zoom,
                image_point[1] - (anchor[1] - centre_px[1]) / s.zoom,
            ];
            s.fit = false;
        }
    } else {
        s.zoom_anchor = None;
    }
    let mut origin = [
        centre_px[0] - s.center[0] * s.zoom,
        centre_px[1] - s.center[1] * s.zoom,
    ];
    if s.zoom >= 1. {
        // Whole physical pixels, so 100% maps one sample to one pixel.
        origin = [origin[0].round(), origin[1].round()];
    }
    let placement = Placement {
        origin,
        zoom: s.zoom,
    };
    s.last_layout = Some(([left, top, right, bottom], placement));
    let quads = layout(view, placement, [left, top, right, bottom]);
    painter.add(egui_wgpu::Callback::new_paint_callback(
        rect,
        ImageCallback {
            image: image.clone(),
            comparison_image: s.snapshot.as_ref().map(|snapshot| {
                if snapshot.showing {
                    s.state
                        .image()
                        .map_or(snapshot.image.revision, |live| live.revision)
                } else {
                    snapshot.image.revision
                }
            }),
            quads,
            display: s.state.display,
        },
    ));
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
    let overlay = if let Some(snapshot) = s.showing_snapshot() {
        Some(format!(
            "Snapshot — {} · r{}",
            snapshot.target.name, snapshot.image.revision
        ))
    } else {
        match presentation {
            Presentation::Image { error: Some(e), .. } => Some(format!("Update failed: {e}")),
            Presentation::Image { .. } if previous_frame.is_some() => {
                let shown = previous_frame.map_or("previous frame", |t| t.name.as_str());
                Some(format!(
                    "{} — showing {shown}",
                    stage_label(s.state.stage().map(|(stage, _)| stage), s.batch_active)
                ))
            }
            Presentation::Image { updating: true, .. } => {
                Some("Updating — previous settings".to_owned())
            }
            Presentation::Image { current: false, .. } => {
                Some("Showing previous settings".to_owned())
            }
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
    // Pixel inspector from the retained float data, not display pixels.
    if let Some(pointer) = response.hover_pos() {
        let p = px(pointer);
        let x = (p[0] - origin[0]) / s.zoom;
        let y = (p[1] - origin[1]) / s.zoom;
        if x >= 0.
            && y >= 0.
            && let Some(i) = view.inspect(x as usize, y as usize)
        {
            let site = i.site.map_or(String::new(), |c| {
                format!(" · CFA site {}", ["R", "G", "B"][c])
            });
            let text = format!(
                "x {} y {} (sensor {}, {}){site}\n{:>12.6} {:>12.6} {:>12.6}",
                i.x, i.y, i.source_x, i.source_y, i.rgb[0], i.rgb[1], i.rgb[2],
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
    use super::*;
    use egui::Rect;

    const MONITOR: egui::Vec2 = vec2(2624., 1640.);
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
}
