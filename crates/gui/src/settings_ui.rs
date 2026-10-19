//! The settings panel, generated from the shared descriptors. Controls know
//! nothing about particular algorithms: choices, ranges, defaults and help
//! come from [`vkraw_app::schema`].
use crate::{
    app::{Level, VKrawApp},
    dialogs::Request,
    numeric,
};
use eframe::egui::{self, RichText, Ui};
use std::collections::{HashMap, HashSet};
use vkraw_app::{
    output::Action,
    registry::Registries,
    schema::{self, Descriptor, Group, Kind, Value},
    settings::{GpuMemory, Settings},
    units,
};

pub struct SettingsView {
    descriptors: Vec<Descriptor>,
    search: String,
    /// Text being typed into numeric fields, by descriptor id (and index).
    text: HashMap<String, String>,
    advanced: HashSet<Group>,
    /// Vertical scroll offset and its largest value, for Alt+drag scrolling.
    offset: f32,
    max_offset: f32,
}
fn format_float(v: f64) -> String {
    if v != 0. && (v.abs() < 1e-3 || v.abs() >= 1e6) {
        format!("{v:e}")
    } else {
        format!("{v}")
    }
}
fn parse_float(text: &str) -> Result<f64, String> {
    let v: f64 = text
        .trim()
        .parse()
        .map_err(|_| "enter a number".to_string())?;
    if v.is_finite() {
        Ok(v)
    } else {
        Err("value must be finite".into())
    }
}
impl SettingsView {
    pub fn new(registries: &Registries) -> Self {
        Self {
            descriptors: schema::descriptors(registries),
            search: String::new(),
            text: HashMap::new(),
            advanced: HashSet::new(),
            offset: 0.,
            max_offset: 0.,
        }
    }
    /// Forget typed text after settings change elsewhere.
    pub fn reset_text(&mut self) {
        self.text.clear();
    }
    pub fn show(app: &mut VKrawApp, ui: &mut Ui) {
        // Labels name settings; they are not text to select, so a drag on
        // one is free for Alt+drag scrolling.
        ui.style_mut().interaction.selectable_labels = false;
        let over_panel = ui.rect_contains_pointer(ui.max_rect());
        ui.add_space(4.);
        ui.horizontal(|ui| {
            ui.heading("Settings");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .button("Reset all")
                    .on_hover_text("Restore every processing, export and performance default")
                    .clicked()
                {
                    app.settings = Settings::default();
                    app.field_errors.clear();
                    app.settings_view.reset_text();
                    app.settings_changed();
                }
            });
        });
        egui::Frame::group(ui.style())
            .fill(ui.visuals().faint_bg_color)
            .show(ui, |ui| {
                ui.label(RichText::new("ℹ Settings apply to all queued frames").strong())
                    .on_hover_text("Selecting a frame only chooses what the viewer previews. Per-frame overrides are not available.");
            });
        if !app.compatibility.is_empty() {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.colored_label(
                    ui.visuals().warn_fg_color,
                    "⚠ Loaded settings need review; submission is blocked:",
                );
                for note in &app.compatibility {
                    ui.label(format!("• {note}"));
                }
                if ui
                    .button("I have reviewed these settings")
                    .on_hover_text("Unknown values were not applied; unavailable methods still need another choice")
                    .clicked()
                {
                    app.compatibility.clear();
                    app.settings_changed();
                }
            });
        }
        ui.horizontal(|ui| {
            ui.label("🔍");
            let search = egui::Id::new("vkraw-settings-search");
            // Ctrl/Cmd+F over the panel focuses the search and selects it.
            if over_panel && ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::F))
            {
                ui.memory_mut(|m| m.request_focus(search));
                let mut state =
                    egui::text_edit::TextEditState::load(ui.ctx(), search).unwrap_or_default();
                state
                    .cursor
                    .set_char_range(Some(egui::text::CCursorRange::two(
                        egui::text::CCursor::new(0),
                        egui::text::CCursor::new(app.settings_view.search.chars().count()),
                    )));
                state.store(ui.ctx(), search);
            }
            ui.add(
                egui::TextEdit::singleline(&mut app.settings_view.search)
                    .id(search)
                    .hint_text("Search settings (Ctrl+F)")
                    .desired_width(f32::INFINITY),
            );
        });
        ui.separator();
        let issues: HashMap<String, String> = match &app.effective {
            Ok(_) => HashMap::new(),
            Err(issues) => issues
                .iter()
                .map(|i| (i.field.clone(), i.message.clone()))
                .collect(),
        };
        // Alt+left-drag scrolls the panel; a plain drag never does (the wheel
        // still scrolls). A drag that a control owns, such as an Alt+drag on
        // a numeric field, is left to that control.
        let rect = ui.available_rect_before_wrap();
        let drag = ui.input(|i| {
            (i.modifiers.alt
                && i.pointer.primary_down()
                && i.pointer.press_origin().is_some_and(|p| rect.contains(p)))
            .then(|| i.pointer.delta().y)
        });
        let mut area = egui::ScrollArea::vertical()
            .auto_shrink(false)
            .scroll_source(egui::scroll_area::ScrollSource {
                drag: false,
                ..egui::scroll_area::ScrollSource::ALL
            });
        if let Some(dy) = drag
            && ui.ctx().dragged_id().is_none()
        {
            // Clamped to the content, so the panel stops at either end
            // rather than overshooting and springing back.
            app.settings_view.offset =
                (app.settings_view.offset - dy).clamp(0., app.settings_view.max_offset);
            area = area.vertical_scroll_offset(app.settings_view.offset);
        }
        let scrolled = area.show(ui, |ui| {
            let search = app.settings_view.search.trim().to_owned();
            for group in Group::ALL {
                let members: Vec<Descriptor> = app
                    .settings_view
                    .descriptors
                    .iter()
                    .filter(|d| d.group == group && !d.hidden && d.matches(&search))
                    .cloned()
                    .collect();
                // Output and EXR settings live in the output pane.
                if members.is_empty() || matches!(group, Group::Output | Group::Exr) {
                    continue;
                }
                let mut header = egui::CollapsingHeader::new(RichText::new(group.label()).strong())
                    .id_salt(group)
                    .default_open(group.common());
                if !search.is_empty() {
                    header = header.open(Some(true));
                }
                header.show(ui, |ui| {
                    let (common, advanced): (Vec<_>, Vec<_>) = members
                        .into_iter()
                        .partition(|d| !d.advanced || !search.is_empty());
                    for d in &common {
                        control(app, ui, d, &issues);
                    }
                    if !advanced.is_empty() {
                        let open = app.settings_view.advanced.contains(&group);
                        if ui
                            .small_button(if open {
                                "⏷ Hide advanced"
                            } else {
                                "⏵ Advanced…"
                            })
                            .clicked()
                        {
                            if open {
                                app.settings_view.advanced.remove(&group);
                            } else {
                                app.settings_view.advanced.insert(group);
                            }
                        }
                        if open {
                            for d in &advanced {
                                control(app, ui, d, &issues);
                            }
                        }
                    }
                    if ui
                        .small_button(format!("Reset {}", group.label().to_lowercase()))
                        .clicked()
                    {
                        let defaults = Settings::default();
                        for d in app
                            .settings_view
                            .descriptors
                            .iter()
                            .filter(|d| d.group == group)
                        {
                            if let Some(v) = defaults.get(&app.registries, &d.id) {
                                let _ = app.settings.set(&app.registries, &d.id, v);
                            }
                            app.field_errors.remove(&d.id);
                        }
                        app.settings_view.reset_text();
                        app.settings_changed();
                    }
                });
            }
            if search.is_empty() {
                ui.add_space(8.);
                ui.weak("Live preview shows float data before half rounding and EXR compression.");
            }
        });
        app.settings_view.offset = scrolled.state.offset.y;
        app.settings_view.max_offset =
            (scrolled.content_size.y - scrolled.inner_rect.height()).max(0.);
    }
    /// The output pane: destination, existing-file policy and the output
    /// plan's summary.
    pub fn output_pane(app: &mut VKrawApp, ui: &mut Ui) {
        ui.style_mut().interaction.selectable_labels = false;
        ui.add_space(4.);
        ui.heading("Output");
        let issues: HashMap<String, String> = match &app.effective {
            Ok(_) => HashMap::new(),
            Err(issues) => issues
                .iter()
                .map(|i| (i.field.clone(), i.message.clone()))
                .collect(),
        };
        destination(app, ui);
        let group = |g: Group| -> Vec<Descriptor> {
            app.settings_view
                .descriptors
                .iter()
                .filter(|d| d.group == g && !d.hidden)
                .cloned()
                .collect()
        };
        let (output, exr) = (group(Group::Output), group(Group::Exr));
        for d in &output {
            control(app, ui, d, &issues);
        }
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("EXR").strong());
            if ui.small_button("Reset EXR").clicked() {
                for d in &exr {
                    reset_field(app, &d.id);
                }
            }
        });
        for d in &exr {
            control(app, ui, d, &issues);
        }
        plan(app, ui);
    }
}
/// Ctrl-click (Cmd-click on macOS) on a slider resets it to its default.
pub fn reset_click(ui: &Ui, response: &egui::Response) -> bool {
    // A press or release with Ctrl recorded on the event itself, or Ctrl
    // held while the widget is clicked or dragged: the slider would apply the
    // pointer position on each of those frames, so all of them reset.
    let ctrl_event = ui.input(|i| {
        i.events.iter().any(|e| {
            matches!(e, egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                modifiers,
                ..
            } if (modifiers.ctrl || modifiers.command) && response.rect.contains(*pos))
        })
    });
    let held = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
    ctrl_event || (held && (response.clicked() || response.dragged()))
}
fn set(app: &mut VKrawApp, id: &str, value: Value) {
    if let Err(e) = app.settings.set(&app.registries, id, value) {
        app.info(Level::Error, e);
    }
    app.field_errors.remove(id);
    app.settings_changed();
}
fn control(app: &mut VKrawApp, ui: &mut Ui, d: &Descriptor, issues: &HashMap<String, String>) {
    let inactive = app.settings.inactive(&d.id);
    let Some(value) = app.settings.get(&app.registries, &d.id) else {
        return;
    };
    let help = if d.unit.is_empty() {
        d.help.clone()
    } else {
        format!("{} Unit: {}.", d.help, d.unit)
    };
    ui.add_enabled_ui(inactive.is_none(), |ui| {
        ui.horizontal_wrapped(|ui| {
            // A checkbox carries its own label.
            let label = if d.kind == Kind::Bool {
                egui::Id::NULL
            } else {
                ui.label(&d.label).on_hover_text(&help).id
            };
            match (&d.kind, value) {
                (Kind::Choice(choices), Value::Choice(current)) => {
                    let label = choices
                        .iter()
                        .find(|c| c.id == current)
                        .map_or(format!("{current} (unavailable)"), |c| c.label.clone());
                    let mut chosen = None;
                    egui::ComboBox::from_id_salt(&d.id)
                        .selected_text(label)
                        .show_ui(ui, |ui| {
                            for c in choices {
                                let r = ui.selectable_label(c.id == current, &c.label);
                                let r = if c.help.is_empty() {
                                    r
                                } else {
                                    r.on_hover_text(&c.help)
                                };
                                if r.clicked() {
                                    chosen = Some(c.id.clone());
                                }
                            }
                        })
                        .response
                        .on_hover_text(&help);
                    if let Some(c) = chosen
                        && c != current
                    {
                        set(app, &d.id, Value::Choice(c));
                    } else if inactive.is_none()
                        && let Some(selected) = choices.iter().find(|c| c.id == current)
                        && !selected.help.is_empty()
                        && selected.help.len() > 12
                    {
                        // What the selected choice does, e.g. a CFA level.
                        ui.end_row();
                        ui.label(RichText::new(&selected.help).small().weak());
                    }
                }
                (Kind::Bool, Value::Bool(mut on)) => {
                    if ui
                        .checkbox(&mut on, &d.label)
                        .on_hover_text(&help)
                        .changed()
                    {
                        set(app, &d.id, Value::Bool(on));
                    }
                }
                (
                    Kind::Float {
                        min,
                        max,
                        log,
                        slider,
                        ..
                    },
                    Value::Float(current),
                ) => {
                    if let Some((lo, hi)) = slider {
                        let mut v = current;
                        let r = ui
                            .add(
                                egui::Slider::new(&mut v, lo.max(*min)..=hi.min(*max))
                                    .logarithmic(*log)
                                    .clamping(egui::SliderClamping::Never)
                                    .show_value(false),
                            )
                            .labelled_by(label);
                        if reset_click(ui, &r) {
                            app.settings_view.text.remove(&d.id);
                            set(app, &d.id, d.default.clone());
                        } else if r.changed() {
                            app.settings_view.text.remove(&d.id);
                            set(app, &d.id, Value::Float(v));
                        }
                    }
                    number(app, ui, &d.id, current, &help, label, |v| {
                        Ok(Value::Float(v))
                    });
                    if !d.unit.is_empty() {
                        ui.label(d.unit);
                    }
                }
                (
                    Kind::Integer {
                        min,
                        max,
                        auto,
                        slider,
                    },
                    Value::Integer(current),
                ) => {
                    if let Some(auto) = auto {
                        let mut is_auto = current.is_none();
                        if ui.checkbox(&mut is_auto, *auto).changed() {
                            set(
                                app,
                                &d.id,
                                Value::Integer(if is_auto { None } else { Some(*min.max(&1)) }),
                            );
                        }
                    }
                    if let Some(n) = current {
                        if let Some((lo, hi)) = slider {
                            let mut v = n as f64;
                            let r = ui
                                .add(
                                    egui::Slider::new(&mut v, *lo..=*hi)
                                        .integer()
                                        .clamping(egui::SliderClamping::Never)
                                        .show_value(false),
                                )
                                .labelled_by(label);
                            if reset_click(ui, &r) {
                                app.settings_view.text.remove(&d.id);
                                set(app, &d.id, d.default.clone());
                            } else if r.changed() {
                                app.settings_view.text.remove(&d.id);
                                set(app, &d.id, Value::Integer(Some(v.round() as u64)));
                            }
                        }
                        let (min, max) = (*min, *max);
                        number(app, ui, &d.id, n as f64, &help, label, move |v| {
                            if v.fract() != 0. || v < min as f64 || v > max as f64 {
                                Err(format!("enter a whole number from {min} to {max}"))
                            } else {
                                Ok(Value::Integer(Some(v as u64)))
                            }
                        });
                    }
                }
                (Kind::Size, Value::Size(current)) => {
                    let mut is_auto = current.is_none();
                    if ui
                        .checkbox(&mut is_auto, "Auto")
                        .on_hover_text(&help)
                        .changed()
                    {
                        set(
                            app,
                            &d.id,
                            Value::Size(if is_auto { None } else { Some(4 << 30) }),
                        );
                    }
                    if let Some(bytes) = current {
                        size(app, ui, &d.id, bytes, &help, label, Value::Size);
                    }
                }
                (Kind::GpuSize, Value::Gpu(current)) => {
                    let mut choice = match current {
                        GpuMemory::Default => 0,
                        GpuMemory::Auto => 1,
                        GpuMemory::Fixed(_) => 2,
                    };
                    let before = choice;
                    ui.radio_value(&mut choice, 0, "Default")
                        .on_hover_text("The backend's own device policy");
                    ui.radio_value(&mut choice, 1, "Auto")
                        .on_hover_text("Keep 10% of video memory free");
                    ui.radio_value(&mut choice, 2, "Size");
                    if choice != before {
                        set(
                            app,
                            &d.id,
                            Value::Gpu(match choice {
                                0 => GpuMemory::Default,
                                1 => GpuMemory::Auto,
                                _ => GpuMemory::Fixed(1 << 30),
                            }),
                        );
                    }
                    if let GpuMemory::Fixed(bytes) = current {
                        size(app, ui, &d.id, bytes, &help, label, |b| {
                            Value::Gpu(b.map_or(GpuMemory::Default, GpuMemory::Fixed))
                        });
                    }
                }
                (Kind::Floats(n), Value::Floats(values)) => {
                    ui.end_row();
                    let columns = if *n == 9 { 3 } else { *n.min(&4) };
                    egui::Grid::new(&d.id).show(ui, |ui| {
                        for i in 0..*n {
                            let id = format!("{}#{i}", d.id);
                            let mut all = values.clone();
                            let current = values[i];
                            number(app, ui, &id, current, &help, label, move |v| {
                                all[i] = v;
                                Ok(Value::Floats(all.clone()))
                            });
                            if (i + 1) % columns == 0 {
                                ui.end_row();
                            }
                        }
                    });
                }
                (Kind::List(n), Value::Floats(values)) => {
                    ui.end_row();
                    list(app, ui, &d.id, *n, &values, &help, label);
                }
                _ => {}
            }
        });
    });
    if let Some(reason) = inactive {
        ui.label(RichText::new(format!("   {reason}")).small().weak());
    }
    let error = app
        .field_errors
        .iter()
        .find(|(k, _)| **k == d.id || k.starts_with(&format!("{}#", d.id)))
        .map(|(_, v)| v.clone())
        .or_else(|| issues.get(&d.id).cloned());
    if let Some(message) = error
        && inactive.is_none()
    {
        ui.colored_label(ui.visuals().error_fg_color, format!("⚠ {message}"));
    }
}
/// An exact numeric entry. Incomplete or invalid text is kept with an
/// inline error; the last valid value stays in force.
fn number(
    app: &mut VKrawApp,
    ui: &mut Ui,
    id: &str,
    current: f64,
    help: &str,
    label: egui::Id,
    mut convert: impl FnMut(f64) -> Result<Value, String>,
) {
    let mut text = app
        .settings_view
        .text
        .get(id)
        .cloned()
        .unwrap_or_else(|| format_float(current));
    let field = id.split('#').next().unwrap_or(id).to_owned();
    let edit = numeric::edit(ui, &mut text, egui::Id::new(("vkraw-setting", id)), 80.);
    let response = edit.response.labelled_by(label).on_hover_text(help);
    if edit.reset {
        reset_field(app, &field);
        return;
    }
    if edit.changed {
        app.settings_view.text.insert(id.to_owned(), text.clone());
        match parse_float(&text).and_then(&mut convert) {
            Ok(value) => {
                if let Err(e) = app.settings.set(&app.registries, &field, value) {
                    app.field_errors.insert(id.to_owned(), e);
                } else {
                    app.field_errors.remove(id);
                }
                app.settings_changed();
            }
            Err(message) => {
                app.field_errors.insert(id.to_owned(), message);
                app.settings_changed();
            }
        }
    }
    if response.lost_focus() && !app.field_errors.contains_key(id) {
        app.settings_view.text.remove(id);
    }
}
/// A list of numbers typed as on the command line. Text that does not parse
/// shows why; the last valid values stay in force.
fn list(
    app: &mut VKrawApp,
    ui: &mut Ui,
    id: &str,
    count: usize,
    values: &[f64],
    help: &str,
    label: egui::Id,
) {
    let mut text = app
        .settings_view
        .text
        .get(id)
        .cloned()
        .unwrap_or_else(|| schema::format_list(values));
    let width = ui.available_width().max(160.);
    let edit = numeric::edit(ui, &mut text, egui::Id::new(("vkraw-setting", id)), width);
    let response = edit.response.labelled_by(label).on_hover_text(help);
    if edit.reset {
        reset_field(app, id);
        return;
    }
    if edit.changed {
        app.settings_view.text.insert(id.to_owned(), text.clone());
        match schema::parse_list(&text, count) {
            Ok(values) => {
                let _ = app.settings.set(&app.registries, id, Value::Floats(values));
                app.field_errors.remove(id);
            }
            Err(message) => {
                app.field_errors.insert(id.to_owned(), message);
            }
        }
        app.settings_changed();
    }
    if response.lost_focus() && !app.field_errors.contains_key(id) {
        app.settings_view.text.remove(id);
    }
}
/// Restore a setting's default and forget its typed text and errors.
fn reset_field(app: &mut VKrawApp, field: &str) {
    let default = app
        .settings_view
        .descriptors
        .iter()
        .find(|d| d.id == field)
        .map(|d| d.default.clone());
    if let Some(default) = default {
        let _ = app.settings.set(&app.registries, field, default);
    }
    let prefix = format!("{field}#");
    app.settings_view
        .text
        .retain(|k, _| k != field && !k.starts_with(&prefix));
    app.field_errors
        .retain(|k, _| k != field && !k.starts_with(&prefix));
    app.settings_changed();
}
fn size(
    app: &mut VKrawApp,
    ui: &mut Ui,
    id: &str,
    bytes: u64,
    help: &str,
    label: egui::Id,
    make: impl Fn(Option<u64>) -> Value,
) {
    let mut text = app
        .settings_view
        .text
        .get(id)
        .cloned()
        .unwrap_or_else(|| vkraw_core::memory::format_bytes(bytes as usize));
    let edit = numeric::edit(ui, &mut text, egui::Id::new(("vkraw-setting", id)), 80.);
    let response = edit.response.labelled_by(label).on_hover_text(help);
    if edit.reset {
        reset_field(app, id);
        return;
    }
    if edit.changed {
        app.settings_view.text.insert(id.to_owned(), text.clone());
        match units::bytes(&text) {
            Ok(0) => {
                app.field_errors
                    .insert(id.to_owned(), "size must be positive".into());
            }
            Ok(n) => {
                let _ = app.settings.set(&app.registries, id, make(Some(n as u64)));
                app.field_errors.remove(id);
            }
            Err(e) => {
                app.field_errors.insert(id.to_owned(), format!("{e:#}"));
            }
        }
        app.settings_changed();
    }
    if response.lost_focus() && !app.field_errors.contains_key(id) {
        app.settings_view.text.remove(id);
    }
    ui.label(RichText::new(format!("= {}", units::describe(bytes as usize))).weak());
}
fn destination(app: &mut VKrawApp, ui: &mut Ui) {
    let ctx = ui.ctx().clone();
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Folder").strong());
        match &app.output_directory {
            Some(dir) => {
                ui.label(
                    RichText::new(dir.display().to_string())
                        .monospace()
                        .size(15.),
                );
            }
            None => {
                ui.colored_label(
                    ui.visuals().warn_fg_color,
                    RichText::new("⚠ Choose an output folder before exporting").size(15.),
                );
            }
        }
        if ui
            .button("📁 Choose…")
            .on_hover_text(
                "Required before exporting; vkraw never writes to the launch folder implicitly",
            )
            .clicked()
        {
            let start = app.output_directory.clone().or(app.last_directory.clone());
            app.dialogs
                .open(&ctx, Request::OutputDirectory, start, None);
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Render frame to").strong());
        match &app.single_output {
            Some(file) => {
                ui.monospace(file.display().to_string());
                if ui.small_button("Use output tree").clicked() {
                    app.single_output = None;
                }
            }
            None => {
                ui.weak("the output tree");
            }
        }
        if ui
            .small_button("Save as…")
            .on_hover_text(
                "An explicit file for Render frame only; queue destinations are unchanged",
            )
            .clicked()
        {
            app.dialogs.open(
                &ctx,
                Request::SingleOutput,
                app.output_directory.clone(),
                Some("frame.exr".into()),
            );
        }
    });
}
fn plan(app: &mut VKrawApp, ui: &mut Ui) {
    match &app.plan.outcome {
        None if app.output_directory.is_some() => {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Planning outputs…");
            });
        }
        None => {}
        Some(outcome) => match &outcome.result {
            Err(message) => {
                ui.colored_label(
                    ui.visuals().error_fg_color,
                    format!("⚠ Blocking output problem: {message}"),
                );
            }
            Ok(entries) => {
                let writes = entries.iter().filter(|e| e.2 == Action::Write).count();
                ui.label(format!(
                    "{} outputs: {writes} to write, {} existing ({})",
                    entries.len(),
                    entries.len() - writes,
                    if app.settings.existing == vkraw_app::settings::Existing::Replace {
                        "replaced"
                    } else {
                        "skipped"
                    }
                ));
                egui::CollapsingHeader::new("Prospective outputs")
                    .id_salt("plan")
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical().max_height(220.).show_rows(
                            ui,
                            18.,
                            entries.len(),
                            |ui, rows| {
                                for (frame, path, action) in &entries[rows] {
                                    let source =
                                        app.queue.frame(*frame).map_or(String::new(), |f| f.name());
                                    let shown = app
                                        .output_directory
                                        .as_ref()
                                        .and_then(|d| path.strip_prefix(d).ok())
                                        .unwrap_or(path);
                                    ui.label(format!(
                                        "{source} ➡ {}{}",
                                        shown.display(),
                                        if *action == Action::Skip {
                                            "  (exists)"
                                        } else {
                                            ""
                                        }
                                    ));
                                }
                            },
                        );
                    });
            }
        },
    }
}
