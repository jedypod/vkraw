//! The single viewer window: a native child viewport with a stable id.
use crate::render::{ImageCallback, ImageRenderer, Placement, layout};
use eframe::egui::{self, Color32, RichText, Sense, Ui, ViewportBuilder, ViewportId, pos2, vec2};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};
use vkraw_app::{
    coordinator::PreviewEvent,
    display::{self, Channels},
    persist::Geometry,
    viewer::{Presentation, ViewerState},
};
use vkraw_core::scheduling::Stage;

pub fn id() -> ViewportId {
    ViewportId::from_hash_of("vkraw-viewer")
}
pub struct ViewerShared {
    pub state: ViewerState,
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
    pub render_this: bool,
    pub close_requested: bool,
    pub geometry: Option<Geometry>,
    /// Restore geometry when the window is created.
    fresh: bool,
    exposure_text: String,
    gamma_text: String,
    exposure_error: Option<String>,
    gamma_error: Option<String>,
    pub srgb_target: bool,
    pub render_state: Option<egui_wgpu::RenderState>,
    pub display_changed: bool,
    /// The image area (framebuffer pixels: left, top, right, bottom) and
    /// placement of the last drawn frame.
    pub last_layout: Option<([f32; 4], Placement)>,
    /// Move the viewer to the previous (−1) or next (+1) queued frame.
    pub step: i32,
    /// The viewer is its own native window (keys apply whenever it has focus).
    native: bool,
    /// Screen point a modifier zoom keeps fixed while it lasts.
    zoom_anchor: Option<[f32; 2]>,
}
impl ViewerShared {
    pub fn new(srgb_target: bool) -> Self {
        let mut shared = Self {
            state: ViewerState::default(),
            fit: true,
            zoom: 1.,
            center: [0., 0.],
            processing_key: None,
            settings_error: None,
            batch_active: false,
            mode_label: String::new(),
            drops: Vec::new(),
            import_note: None,
            render_this: false,
            close_requested: false,
            geometry: None,
            fresh: true,
            exposure_text: String::new(),
            gamma_text: String::new(),
            exposure_error: None,
            gamma_error: None,
            srgb_target,
            render_state: None,
            display_changed: false,
            last_layout: None,
            step: 0,
            native: false,
            zoom_anchor: None,
        };
        shared.sync_display_text();
        shared
    }
    pub fn sync_display_text(&mut self) {
        self.exposure_text = format!("{:+.2}", self.state.display.exposure);
        self.gamma_text = format!("{:.2}", self.state.display.gamma);
        self.exposure_error = None;
        self.gamma_error = None;
    }
    pub fn apply(&mut self, event: PreviewEvent) {
        self.state.apply(event);
    }
}
/// Show (or keep showing) the viewer; call every frame while it is open.
pub fn show(ctx: &egui::Context, shared: Arc<Mutex<ViewerShared>>) {
    let builder = {
        let mut s = shared.lock().unwrap();
        let mut builder = ViewportBuilder::default()
            .with_title(title(&s))
            .with_min_inner_size([420., 300.])
            .with_drag_and_drop(true);
        if std::mem::take(&mut s.fresh) {
            match s.geometry {
                Some(g) if g.width > 100. && g.height > 100. => {
                    builder = builder
                        .with_position(pos2(g.x, g.y))
                        .with_inner_size(vec2(g.width, g.height));
                }
                _ => builder = builder.with_inner_size([1000., 760.]),
            }
        }
        builder
    };
    ctx.request_repaint_of(id());
    ctx.show_viewport_deferred(id(), builder, move |ctx, class| {
        let mut s = shared.lock().unwrap();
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
        // Requests for the main window (queue steps, drops, renders, display
        // changes) are handled in its update, which input to this window
        // alone does not run.
        if s.step != 0
            || !s.drops.is_empty()
            || s.render_this
            || s.close_requested
            || s.display_changed
        {
            ctx.request_repaint_of(ViewportId::ROOT);
        }
    });
}
fn title(s: &ViewerShared) -> String {
    let Some(target) = s.state.target() else {
        return "vkraw viewer — Select a RAW frame".into();
    };
    let state = match s.state.presentation(s.processing_key) {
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
        s.display_changed = true;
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
    egui::TopBottomPanel::top("viewer-controls").show_inside(ui, |ui| controls(ui, s));
    egui::TopBottomPanel::bottom("viewer-status").show_inside(ui, |ui| status(ui, s));
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(Color32::from_gray(96)))
        .show_inside(ui, |ui| image_area(ui, s));
}
fn controls(ui: &mut Ui, s: &mut ViewerShared) {
    ui.add_space(3.);
    ui.horizontal_wrapped(|ui| {
        let name = s
            .state
            .target()
            .map_or("Select a RAW frame".into(), |t| t.name.clone());
        ui.strong(name);
        ui.label(RichText::new("Live float preview").strong())
            .on_hover_text("Scene-linear float32 development. EXR half rounding and lossy compression are not shown.");
        ui.separator();
        let can_render = s.state.target().is_some();
        if ui
            .add_enabled(can_render, egui::Button::new("▶ Render this frame"))
            .on_hover_text("Write this frame's EXR with the current settings")
            .clicked()
        {
            s.render_this = true;
        }
        ui.separator();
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
        ui.label(format!("{:.0}%", s.zoom * 100.));
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("Exposure").on_hover_text(
            "Stops applied before the gamma power: X = L·2^E. Display only; exports are unchanged.",
        );
        let mut e = s.state.display.exposure;
        if exposure_slider(ui, &mut e) {
            s.state.display.exposure = e;
            s.exposure_text = format!("{e:+.2}");
            s.exposure_error = None;
            s.display_changed = true;
        }
        let edit = crate::numeric::edit(
            ui,
            &mut s.exposure_text,
            egui::Id::new("vkraw-viewer-exposure"),
            52.,
        );
        let r = edit
            .response
            .on_hover_text("Up/Down or the wheel step the digit at the cursor; Alt-drag steps; Ctrl-click resets");
        if edit.reset {
            s.state.display.exposure = 0.;
            s.sync_display_text();
            s.display_changed = true;
        } else if edit.changed {
            match display::parse_exposure(&s.exposure_text) {
                Ok(v) => {
                    s.state.display.exposure = v;
                    s.exposure_error = None;
                    s.display_changed = true;
                }
                Err(e) => s.exposure_error = Some(e),
            }
        }
        if r.lost_focus() && s.exposure_error.is_none() {
            s.exposure_text = format!("{:+.2}", s.state.display.exposure);
        }
        ui.label("EV");
        if ui.small_button("0").on_hover_text("Reset exposure to 0 EV").clicked() {
            s.state.display.exposure = 0.;
            s.sync_display_text();
            s.display_changed = true;
        }
        ui.separator();
        ui.label("Gamma").on_hover_text(
            "Pure power-law display encoding, D = X^(1/G). Separate from the demosaic interpolation transfer.",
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
            s.display_changed = true;
        } else if r.changed() {
            s.state.display.gamma = g;
            s.gamma_text = format!("{g:.2}");
            s.gamma_error = None;
            s.display_changed = true;
        }
        let edit = crate::numeric::edit(
            ui,
            &mut s.gamma_text,
            egui::Id::new("vkraw-viewer-gamma"),
            44.,
        );
        let r = edit
            .response
            .on_hover_text("Up/Down or the wheel step the digit at the cursor; Alt-drag steps; Ctrl-click resets");
        if edit.reset {
            s.state.display.gamma = display::GAMMA_DEFAULT;
            s.sync_display_text();
            s.display_changed = true;
        } else if edit.changed {
            match display::parse_gamma(&s.gamma_text) {
                Ok(v) => {
                    s.state.display.gamma = v;
                    s.gamma_error = None;
                    s.display_changed = true;
                }
                Err(e) => s.gamma_error = Some(e),
            }
        }
        if r.lost_focus() && s.gamma_error.is_none() {
            s.gamma_text = format!("{:.2}", s.state.display.gamma);
        }
        if ui.small_button("2.2").on_hover_text("Reset gamma to 2.2").clicked() {
            s.state.display.gamma = display::GAMMA_DEFAULT;
            s.sync_display_text();
            s.display_changed = true;
        }
        ui.separator();
        for c in Channels::ALL {
            if ui
                .selectable_label(s.state.display.channels == c, c.label())
                .on_hover_text("Channel shown; a single channel is replicated to grey before exposure and gamma")
                .clicked()
            {
                s.state.display.channels = c;
                s.display_changed = true;
            }
        }
        if ui
            .button("Reset display")
            .on_hover_text("Exposure 0 EV, gamma 2.2, RGB (Shift+R)")
            .clicked()
        {
            s.state.display = display::Display::default();
            s.sync_display_text();
            s.display_changed = true;
        }
    });
    for error in [&s.exposure_error, &s.gamma_error].into_iter().flatten() {
        ui.colored_label(
            ui.visuals().error_fg_color,
            format!("⚠ {error} (last valid value kept)"),
        );
    }
    let gamut = s
        .state
        .image()
        .map_or("…".to_owned(), |i| i.view.gamut.clone());
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(format!(
                "Gamma {:.2} only · {gamut}",
                s.state.display.gamma
            ))
            .strong(),
        )
        .on_hover_text(
            "No sRGB curve, tone map, display-gamut conversion or LUT. Channel values are shown as numbers \
             through clamp(L·2^E)^(1/G); wide-gamut and XYZ data will not look like a colour-managed photograph.",
        );
        ui.label("· Settings apply to all queued frames");
        if s.srgb_target {
            ui.weak("· sRGB swapchain compensated");
        }
    });
    ui.add_space(2.);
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
/// Viewer keys: R/G/B toggle a channel, Shift+R resets exposure, gamma and
/// channels, Left/Right step through the queue, F or 0 fits, 1–4 zoom to
/// 100–400%, +/− double or halve.
fn keys(ui: &Ui, s: &mut ViewerShared) {
    let toggle = |s: &mut ViewerShared, c: Channels| {
        s.state.display.channels = if s.state.display.channels == c {
            Channels::Rgb
        } else {
            c
        };
        s.display_changed = true;
    };
    ui.input(|i| {
        if i.modifiers.matches_exact(egui::Modifiers::SHIFT) && i.key_pressed(egui::Key::R) {
            s.state.display = display::Display::default();
            s.sync_display_text();
            s.display_changed = true;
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
        if i.key_pressed(egui::Key::ArrowLeft) {
            s.step -= 1;
        }
        if i.key_pressed(egui::Key::ArrowRight) {
            s.step += 1;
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
            s.zoom = (s.zoom * 2.).min(64.);
        }
        if i.key_pressed(egui::Key::Minus) {
            s.fit = false;
            s.zoom = (s.zoom / 2.).max(0.01);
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
    if let Some(image) = s.state.image() {
        ui.horizontal_wrapped(|ui| {
            let crop = image.view.crop();
            ui.label(format!(
                "{}×{} · orientation {} ({}) · crop {}×{} at {},{} · r{} · {} · decode {} · develop {}",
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
                crate::app::duration(image.timings.decode),
                crate::app::duration(
                    image.timings.demosaic + image.timings.highlight.unwrap_or_default() + image.timings.color
                ),
            ));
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
    let image = match presentation {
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
    };
    let ctx = ui.ctx().clone();
    let ppp = ctx.pixels_per_point();
    let view = &image.view;
    let (w, h) = (view.width as f32, view.height as f32);
    let px = |p: egui::Pos2| [p.x * ppp, p.y * ppp];
    let [left, top] = px(rect.min);
    let [right, bottom] = px(rect.max);
    let centre_px = [(left + right) / 2., (top + bottom) / 2.];
    if s.fit {
        s.zoom = ((right - left) / w).min((bottom - top) / h).min(8.);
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
            s.center[0] + (p[0] - centre_px[0]) / s.zoom,
            s.center[1] + (p[1] - centre_px[1]) / s.zoom,
        ];
        let min = ((right - left) / w).min((bottom - top) / h).min(1.) / 4.;
        s.zoom = (s.zoom * (scroll * 0.004).exp()).clamp(min, 64.);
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
                s.state.display.exposure = (s.state.display.exposure + dx * 0.02)
                    .clamp(display::EXPOSURE_MIN, display::EXPOSURE_MAX);
            } else {
                s.state.display.gamma = (s.state.display.gamma + dx * 0.01)
                    .clamp(display::GAMMA_MIN, display::GAMMA_MAX);
            }
            s.sync_display_text();
            s.display_changed = true;
        }
    }
    // Any other left drag pans, with or without Alt.
    if response.dragged_by(egui::PointerButton::Primary) && !ctrl && !adjusting {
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
            s.zoom = (s.zoom * (amount * 0.01).exp()).clamp(min, 64.);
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
    // Overlays: never present an older frame under a newer name.
    let overlay = match presentation {
        Presentation::Image { updating: true, .. } => {
            Some("Updating — previous settings".to_owned())
        }
        Presentation::Image { current: false, .. } => Some("Showing previous settings".to_owned()),
        Presentation::Image { error: Some(e), .. } => Some(format!("Update failed: {e}")),
        _ => None,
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
