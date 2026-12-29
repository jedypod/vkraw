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
use std::{path::PathBuf, rc::Rc};
use vkraw_app::{
    output::Action,
    registry::Registries,
    schema::{self, Descriptor, Group, InactiveBehavior, Kind, Value},
    settings::{GpuMemory, Settings},
    units,
};

/// Sizes offered when Auto is turned off: host and GPU memory.
const HOST_SIZE: u64 = 4 << 30;
const GPU_SIZE: u64 = 1 << 30;
/// Shorter choice help, such as "Lossless", only repeats the label, so it is
/// not shown under the selection.
const CHOICE_NOTE_MIN_LEN: usize = 13;
pub struct SettingsView {
    /// Shared with each frame's controls, which also borrow the app mutably.
    /// Help includes the unit.
    descriptors: Rc<[Descriptor]>,
    search: String,
    /// Text being typed into numeric fields, by descriptor id (and index).
    text: HashMap<String, String>,
    advanced: HashSet<Group>,
    /// The highlight method to restore when reconstruction is turned back on.
    highlight_method: String,
}
/// The highlight method that leaves clipped photosites as they are.
const HIGHLIGHT_OFF: &str = "off";
/// Width of a number field: "0.001" fits comfortably; longer text scrolls.
const NUMBER_WIDTH: f32 = 52.;
/// A value as shown in its field: at most four decimals, never in
/// scientific notation. Editing shows the full value.
fn format_float(v: f64) -> String {
    let text = format!("{v:.4}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text == "-0" { "0" } else { text }.to_owned()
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
            descriptors: schema::descriptors(registries)
                .into_iter()
                .map(|mut d| {
                    if !d.unit.is_empty() {
                        d.help = format!("{} Unit: {}.", d.help, d.unit);
                    }
                    d
                })
                .collect(),
            search: String::new(),
            text: HashMap::new(),
            advanced: HashSet::new(),
            highlight_method: Settings::default().highlight,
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
            ui.heading("Process Settings");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                app.menu(ui);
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
        {
            let mut viewer = app.viewer.lock().unwrap();
            crate::viewer_ui::snapshot_button(ui, &mut viewer);
            if over_panel {
                crate::viewer_ui::snapshot_keys(ui, &mut viewer);
            }
        }
        egui::Frame::group(ui.style())
            .fill(ui.visuals().faint_bg_color)
            .show(ui, |ui| {
                ui.label(RichText::new("ℹ Settings apply to all queued frames").strong())
                    .on_hover_text("Selecting a frame only chooses what the viewer previews. The exposure of a clip is the one setting that can differ per clip.");
            });
        clip_exposure_row(app, ui);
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
        scroll_area(egui::ScrollArea::vertical().auto_shrink(false)).show(ui, |ui| {
            alt_drag(ui);
            let search = app.settings_view.search.trim().to_owned();
            let descriptors = app.settings_view.descriptors.clone();
            let layout = app.viewed_layout();
            for group in Group::ALL {
                let members: Vec<&Descriptor> = descriptors
                    .iter()
                    .filter(|d| {
                        d.group == group
                            && !d.hidden
                            && d.matches(&search)
                            && (d.inactive_behavior == InactiveBehavior::Disable
                                || app.settings.inactive_for(&d.id, layout).is_none())
                    })
                    .collect();
                if members.is_empty() || OUTPUT_GROUPS.contains(&group) {
                    continue;
                }
                section(
                    app,
                    ui,
                    group,
                    group.label(),
                    members,
                    &search,
                    &descriptors,
                );
            }
            if search.is_empty() {
                ui.add_space(8.);
                if app.settings.dng() {
                    ui.weak("DNG export writes raw sensor data; the live viewer shows a developed preview with your clip exposure and show LUT.");
                } else {
                    ui.weak("Live preview shows float data before half rounding and EXR compression.");
                }
            }
        });
    }
    /// The output settings: destination, existing-file policy and the
    /// output plan's summary, then the file format and performance.
    pub fn output_settings(app: &mut VKrawApp, ui: &mut Ui) {
        ui.style_mut().interaction.selectable_labels = false;
        ui.add_space(4.);
        ui.heading("Output Settings");
        let descriptors = app.settings_view.descriptors.clone();
        let members = |group| -> Vec<&Descriptor> {
            descriptors
                .iter()
                .filter(|d| d.group == group && !d.hidden)
                .collect()
        };
        egui::TopBottomPanel::bottom("render-queue")
            .frame(egui::Frame::NONE.inner_margin(egui::Margin::symmetric(0, 6)))
            .show_inside(ui, |ui| app.render_buttons(ui));
        scroll_area(egui::ScrollArea::vertical())
            .id_salt("output-settings")
            .auto_shrink(false)
            .show(ui, |ui| {
                alt_drag(ui);
                destination(app, ui);
                for d in members(Group::Output) {
                    control(app, ui, d);
                }
                plan(app, ui);
                // The file format, then the chosen format's own settings:
                // EXR's output gamut, or a display-referred format's settings
                // (ProRes places Profile directly under Format, then
                // colorspace and Apply LUT controls, then remaining ProRes
                // settings). The LUT file and shaper live in the viewer bar.
                let mut format = members(Group::Exr);
                if app.settings.dng() {
                    format.retain(|d| d.id == "format");
                    format.extend(members(Group::Dng));
                } else if app.settings.display_referred() {
                    format.retain(|d| d.id == "format");
                    if app.settings.jpeg() {
                        format.extend(
                            members(Group::Display)
                                .into_iter()
                                .filter(|d| !matches!(d.id.as_str(), "lut" | "lut-shaper")),
                        );
                        format.extend(members(Group::Jpeg));
                    } else {
                        let mut prores = members(Group::ProRes);
                        if let Some(pos) = prores.iter().position(|d| d.id == "prores-profile") {
                            format.push(prores.remove(pos));
                        }
                        format.extend(
                            members(Group::Display)
                                .into_iter()
                                .filter(|d| !matches!(d.id.as_str(), "lut" | "lut-shaper")),
                        );
                        format.extend(prores);
                    }
                } else {
                    format.extend(members(Group::Gamut));
                }
                section(app, ui, Group::Exr, "Format", format, "", &descriptors);
                let framing = members(Group::Framing);
                section(
                    app,
                    ui,
                    Group::Framing,
                    Group::Framing.label(),
                    framing,
                    "",
                    &descriptors,
                );
                let performance = members(Group::Performance);
                section(
                    app,
                    ui,
                    Group::Performance,
                    Group::Performance.label(),
                    performance,
                    "",
                    &descriptors,
                );
            });
    }
}
/// Groups shown with the output settings rather than the process settings.
const OUTPUT_GROUPS: [Group; 9] = [
    Group::Output,
    Group::Framing,
    Group::Exr,
    Group::Gamut,
    Group::Display,
    Group::ProRes,
    Group::Jpeg,
    Group::Dng,
    Group::Performance,
];
/// A collapsible group of settings, with its advanced settings behind a
/// toggle (shown while searching) and a reset.
fn section(
    app: &mut VKrawApp,
    ui: &mut Ui,
    group: Group,
    label: &str,
    members: Vec<&Descriptor>,
    search: &str,
    descriptors: &[Descriptor],
) {
    let mut header = egui::CollapsingHeader::new(RichText::new(label).strong())
        .id_salt(group)
        .default_open(group.common());
    if !search.is_empty() {
        header = header.open(Some(true));
    }
    header.show(ui, |ui| {
        let layout = app.viewed_layout();
        let visible: Vec<_> = members
            .into_iter()
            .filter(|d| {
                d.inactive_behavior == InactiveBehavior::Disable
                    || app.settings.inactive_for(&d.id, layout).is_none()
            })
            .collect();
        let (common, advanced): (Vec<_>, Vec<_>) = visible
            .into_iter()
            .partition(|d| !d.advanced || !search.is_empty());
        for d in common {
            control(app, ui, d);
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
                for d in advanced {
                    control(app, ui, d);
                }
            }
        }
        if ui
            .small_button(format!("Reset {}", label.to_lowercase()))
            .clicked()
        {
            let defaults = Settings::default();
            for d in descriptors.iter().filter(|d| d.group == group) {
                if let Some(v) = defaults.get(&app.registries, &d.id) {
                    set(app, &d.id, v);
                }
            }
            app.settings_view.reset_text();
        }
    });
}
/// `area` without plain drag scrolling; [`alt_drag`] in its contents scrolls
/// with Alt+drag instead. The wheel and scroll bar still scroll.
pub fn scroll_area(area: egui::ScrollArea) -> egui::ScrollArea {
    area.scroll_source(egui::scroll_area::ScrollSource {
        drag: false,
        ..egui::scroll_area::ScrollSource::ALL
    })
    // Animated deltas would replace one another rather than add up.
    .animated(false)
}
/// Scroll the enclosing scroll area with an Alt+left-drag that started in
/// it, unless a control owns the drag (such as an Alt+drag on a numeric
/// field). Call first in the area's contents.
pub fn alt_drag(ui: &mut Ui) {
    let rect = ui.clip_rect();
    let delta = ui.input(|i| {
        // The press's own frame carries the pointer's jump to it.
        (i.modifiers.alt
            && i.pointer.primary_down()
            && !i.pointer.any_pressed()
            && i.pointer.press_origin().is_some_and(|p| rect.contains(p)))
        .then(|| i.pointer.delta().y)
    });
    if let Some(dy) = delta
        && ui.ctx().dragged_id().is_none()
    {
        ui.scroll_with_delta(egui::vec2(0., dy));
    }
}
/// Whether a Ctrl-click (Cmd-click on macOS) on a slider, numeric field or
/// viewer display control asks to reset it to its default.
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
/// The viewed clip's own exposure: a slider over -6..+6 stops with a tick at
/// the exposure it would have without a choice of its own (what the source
/// records, by default), which Reset returns to. The accent colour marks it
/// as the clip's, unlike every other setting, which applies to all clips.
fn clip_exposure_row(app: &mut VKrawApp, ui: &mut Ui) {
    use vkraw_app::clip_exposure::Origin;
    use vkraw_core::color::exposure::ClipExposure;
    let accent = crate::viewer_ui::CLIP_ACCENT;
    let row = app.clip_exposure_row();
    egui::Frame::group(ui.style())
        .stroke(egui::Stroke::new(1.5_f32, accent))
        .show(ui, |ui| {
            let Some(row) = row else {
                ui.colored_label(accent, RichText::new("Clip exposure").strong());
                ui.weak("Select a clip to view it and set its exposure");
                return;
            };
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(accent, RichText::new("Clip exposure").strong());
                ui.label(RichText::new(format!("for {}", row.name)).strong());
                ui.label(
                    RichText::new(format!("[{}]", row.view.origin.label()))
                        .color(if row.view.origin == Origin::Clip {
                            accent
                        } else {
                            ui.visuals().weak_text_color()
                        }),
                );
            });
            let (min, max) = (*ClipExposure::RANGE.start(), *ClipExposure::RANGE.end());
            let mut stops = row.view.stops;
            let mut reset = false;
            let mut changed = false;
            ui.add_enabled_ui(row.disabled.is_none(), |ui| {
                ui.horizontal(|ui| {
                    let reserved = 150.;
                    ui.spacing_mut().slider_width = (ui.available_width() - reserved).max(80.);
                    let slider = numeric::slider(
                        ui,
                        egui::Slider::new(&mut stops, min..=max).show_value(false),
                    )
                    .on_hover_text(
                        "Exposure of this clip in stops, applied in linear light before the output gamut. The tick is the default. Ctrl-click or double-click resets. Hold Shift+E and drag over the image to adjust.",
                    );
                    // The handle keeps a margin of its own height at each end.
                    let margin = slider.rect.height() / 2.5;
                    let fraction = ((row.view.default - min) / (max - min)).clamp(0., 1.) as f32;
                    let x = egui::lerp(
                        slider.rect.left() + margin..=slider.rect.right() - margin,
                        fraction,
                    );
                    ui.painter().line_segment(
                        [
                            egui::pos2(x, slider.rect.top() + 1.),
                            egui::pos2(x, slider.rect.bottom() - 1.),
                        ],
                        egui::Stroke::new(1.5_f32, accent),
                    );
                    changed |= slider.changed();
                    if slider.double_clicked() || reset_click(ui, &slider) {
                        reset = true;
                    }
                    let typed = ui.add(
                        egui::DragValue::new(&mut stops)
                            .range(min..=max)
                            .speed(0.01)
                            .fixed_decimals(2)
                            .suffix(" EV"),
                    );
                    changed |= typed.changed();
                    if ui
                        .add_enabled(row.view.origin == Origin::Clip, egui::Button::new("Reset"))
                        .on_hover_text(format!(
                            "Back to the default, {:+.2} EV ({})",
                            row.view.default,
                            app_default_label(app)
                        ))
                        .clicked()
                    {
                        reset = true;
                    }
                });
            });
            if let Some(recorded) = row.recorded {
                ui.weak(format!("Source records {recorded:+.2} EV"));
            }
            if let Some(reason) = row.disabled {
                ui.colored_label(ui.visuals().warn_fg_color, format!("Disabled: {reason}"));
            }
            if reset {
                app.change_clip_exposure(&row.key, None);
            } else if changed {
                app.change_clip_exposure(&row.key, Some(stops));
            }
        });
}
/// Where a clip's default exposure comes from, in words.
fn app_default_label(app: &VKrawApp) -> &'static str {
    use vkraw_app::settings::ClipExposureMode;
    match app.settings.clip_exposure {
        ClipExposureMode::Metadata => "from the source's metadata",
        ClipExposureMode::Off => "exposure is off",
        ClipExposureMode::Custom => "the Exposure setting",
    }
}
pub(crate) fn set(app: &mut VKrawApp, id: &str, value: Value) {
    if let Err(e) = app.settings.set(&app.registries, id, value) {
        app.info(Level::Error, e);
    }
    app.field_errors.remove(id);
    app.settings_changed();
}
/// The name a sample clip's first frame would get, below the template.
fn sequence_name_example(ui: &mut Ui, template: &str, start: Option<u64>) {
    use vkraw_app::sequence_name::{CLIP_START, Template, Values};
    let Ok(template) = Template::parse(template) else {
        return;
    };
    let name = template.render(&Values {
        name: std::ffi::OsStr::new("A001"),
        dir: std::ffi::OsStr::new("shoot"),
        size: Some((1920, 1080)),
        frame: start.unwrap_or(CLIP_START),
    });
    ui.label(
        // A clip's outputs are placed beside it, in its folder.
        RichText::new(format!("shoot/A001.MLV writes shoot/{}", name.display()))
            .small()
            .weak(),
    );
}
fn control(app: &mut VKrawApp, ui: &mut Ui, d: &Descriptor) {
    let inactive = app.settings.inactive_for(&d.id, app.viewed_layout());
    if d.inactive_behavior == InactiveBehavior::Hide && inactive.is_some() {
        return;
    }
    let Some(value) = app.settings.get(&app.registries, &d.id) else {
        return;
    };
    if d.id == "lateral-ca" {
        lateral_ca_control(app, ui, d, &value, inactive);
        return;
    }
    // Reconstruction is a checkbox; Off is not offered as a method, and the
    // method selector hides while reconstruction is unchecked.
    let highlight = d.id == "highlight";
    let highlight_on = value != Value::Choice(HIGHLIGHT_OFF.into());
    if highlight {
        let mut on = highlight_on;
        let toggled = ui
            .add_enabled(
                inactive.is_none(),
                egui::Checkbox::new(&mut on, "Highlight reconstruction"),
            )
            .on_hover_text("Rebuild clipped photosites from their unclipped neighbours. Off leaves them clipped.")
            .changed();
        if toggled {
            let method = if on {
                app.settings_view.highlight_method.clone()
            } else {
                if let Value::Choice(current) = &value {
                    app.settings_view.highlight_method = current.clone();
                }
                HIGHLIGHT_OFF.to_owned()
            };
            set(app, &d.id, Value::Choice(method));
            return;
        }
        if !highlight_on {
            if let Some(reason) = inactive {
                ui.label(RichText::new(format!("   {reason}")).small().weak());
            }
            return;
        }
    }
    ui.add_enabled_ui(inactive.is_none() && (!highlight || highlight_on), |ui| {
        ui.horizontal_wrapped(|ui| {
            // A checkbox carries its own label.
            let label = if d.kind == Kind::Bool {
                egui::Id::NULL
            } else {
                ui.label(&d.label).on_hover_text(&d.help).id
            };
            match (&d.kind, value) {
                (Kind::Choice(choices), Value::Choice(current)) => {
                    let current = if highlight && !highlight_on {
                        app.settings_view.highlight_method.clone()
                    } else {
                        current
                    };
                    let choices: Vec<_> = choices
                        .iter()
                        .filter(|c| !highlight || c.id != HIGHLIGHT_OFF)
                        .collect();
                    let label = choices
                        .iter()
                        .find(|c| c.id == current)
                        .map_or(format!("{current} (unavailable)"), |c| c.label.clone());
                    let mut chosen = None;
                    egui::ComboBox::from_id_salt(&d.id)
                        .selected_text(label)
                        .show_ui(ui, |ui| {
                            for c in &choices {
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
                        .on_hover_text(&d.help);
                    if let Some(c) = chosen
                        && c != current
                    {
                        set(app, &d.id, Value::Choice(c));
                    } else if inactive.is_none()
                        && let Some(selected) = choices.iter().find(|c| c.id == current)
                        && selected.help.len() >= CHOICE_NOTE_MIN_LEN
                    {
                        // What the selected choice does, e.g. a CFA level.
                        ui.end_row();
                        ui.label(RichText::new(&selected.help).small().weak());
                    }
                }
                (Kind::Bool, Value::Bool(mut on)) => {
                    if ui
                        .checkbox(&mut on, &d.label)
                        .on_hover_text(&d.help)
                        .changed()
                    {
                        set(app, &d.id, Value::Bool(on));
                    }
                    if d.id == "apply-lut"
                        && let Some(path) = &app.settings.display.lut
                    {
                        let name = path.file_name().map_or_else(
                            || path.display().to_string(),
                            |n| n.to_string_lossy().into(),
                        );
                        let shaper = vkraw_core::color::colorspace::Colorspace::by_id(
                            &app.settings.display.lut_shaper,
                        )
                        .map_or(app.settings.display.lut_shaper.as_str(), |c| c.label);
                        ui.end_row();
                        ui.label(
                            RichText::new(format!("   {name} · {shaper}"))
                                .small()
                                .weak(),
                        )
                        .on_hover_text(path.display().to_string());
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
                    number(app, ui, &d.id, current, &d.help, label, true, |v| {
                        Ok(Value::Float(v))
                    });
                    if let Some((lo, hi)) = slider {
                        let mut v = current;
                        let r = numeric::slider(
                            ui,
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
                            let fallback = match d.default {
                                Value::Integer(Some(n)) => n,
                                _ => *min.max(&1),
                            };
                            set(
                                app,
                                &d.id,
                                Value::Integer(if is_auto { None } else { Some(fallback) }),
                            );
                        }
                    }
                    if let Some(n) = current {
                        let (min, max) = (*min, *max);
                        number(app, ui, &d.id, n as f64, &d.help, label, false, move |v| {
                            if v.fract() != 0. || v < min as f64 || v > max as f64 {
                                Err(format!("enter a whole number from {min} to {max}"))
                            } else {
                                Ok(Value::Integer(Some(v as u64)))
                            }
                        });
                        if let Some((lo, hi)) = slider {
                            let mut v = n as f64;
                            let r = numeric::slider(
                                ui,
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
                    }
                }
                (Kind::Size, Value::Size(current)) => {
                    let mut is_auto = current.is_none();
                    if ui
                        .checkbox(&mut is_auto, "Auto")
                        .on_hover_text(&d.help)
                        .changed()
                    {
                        set(
                            app,
                            &d.id,
                            Value::Size(if is_auto { None } else { Some(HOST_SIZE) }),
                        );
                    }
                    if let Some(bytes) = current {
                        size(app, ui, &d.id, bytes, &d.help, label, Value::Size);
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
                        .on_hover_text("Follow the memory that is free, with headroom");
                    ui.radio_value(&mut choice, 2, "Size");
                    if choice != before {
                        set(
                            app,
                            &d.id,
                            Value::Gpu(match choice {
                                0 => GpuMemory::Default,
                                1 => GpuMemory::Auto,
                                _ => GpuMemory::Fixed(GPU_SIZE),
                            }),
                        );
                    }
                    if let GpuMemory::Fixed(bytes) = current {
                        size(app, ui, &d.id, bytes, &d.help, label, |b| {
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
                            number(app, ui, &id, current, &d.help, label, true, move |v| {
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
                    list(app, ui, &d.id, *n, &values, &d.help, label);
                }
                (Kind::Path(_), Value::Path(path)) => {
                    let name = path.as_deref().map_or("None".into(), |p| {
                        p.file_name()
                            .map_or(p.display().to_string(), |n| n.to_string_lossy().into())
                    });
                    let shown = ui.label(RichText::new(name).monospace());
                    if let Some(p) = &path {
                        shown.on_hover_text(p.display().to_string());
                    }
                    if ui.button("Load…").clicked() {
                        let directory = path.as_deref().and_then(|p| p.parent()).map(Into::into);
                        app.dialogs.open(
                            ui.ctx(),
                            crate::dialogs::Request::LoadLut,
                            directory,
                            None,
                        );
                    }
                    if path.is_some() && ui.button("Clear").clicked() {
                        app.set_lut(None);
                    }
                }
                (Kind::Text, Value::Text(text)) => {
                    let mut edited = text.clone();
                    let edit = ui.add(
                        egui::TextEdit::singleline(&mut edited)
                            .font(egui::TextStyle::Monospace)
                            .desired_width(240.),
                    );
                    let edit = edit.labelled_by(label).on_hover_text(&d.help);
                    if edit.changed() {
                        set(app, &d.id, Value::Text(edited));
                    }
                    if d.id == "sequence-name" {
                        sequence_name_example(ui, &text, app.settings.start_frame);
                    }
                }
                _ => {}
            }
        });
    });
    if let Some(reason) = inactive {
        ui.label(RichText::new(format!("   {reason}")).small().weak());
    }
    // A typed-text error for the field or one of its `id#index` parts,
    // else a validation issue.
    let error = app
        .field_errors
        .iter()
        .find(|(k, _)| {
            k.strip_prefix(d.id.as_str())
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('#'))
        })
        .map(|(_, v)| v.as_str())
        .or_else(|| {
            let issues = app.effective.as_ref().err()?;
            issues
                .iter()
                .find(|i| {
                    i.field == d.id
                        || (d.id == "apply-lut" && matches!(i.field.as_str(), "lut" | "lut-shaper"))
                })
                .map(|i| i.message.as_str())
        });
    if let Some(message) = error
        && inactive.is_none()
    {
        ui.colored_label(ui.visuals().error_fg_color, format!("⚠ {message}"));
    }
}
/// The lateral CA mode the checkbox sets when turned on: images are solved
/// on their own and each sequence on its first frame.
const LATERAL_CA_ON: &str = "sequence";
/// Lateral CA is a checkbox; the solve is never typed. A frame outside a
/// sequence is measured on its own; a sequence is solved on its first frame
/// and the solve serves its other frames, until *Solve current frame*
/// measures the viewed frame instead. *Copy solve* copies the viewed
/// image's solve as command-line options.
fn lateral_ca_control(
    app: &mut VKrawApp,
    ui: &mut Ui,
    d: &Descriptor,
    value: &Value,
    inactive: Option<&'static str>,
) {
    let mut on = *value != Value::Choice("off".into());
    let toggled = ui
        .add_enabled(
            inactive.is_none(),
            egui::Checkbox::new(&mut on, "Lateral CA"),
        )
        .on_hover_text(&d.help)
        .changed();
    if toggled {
        let mode = if on { LATERAL_CA_ON } else { "off" };
        set(app, &d.id, Value::Choice(mode.into()));
    }
    ui.add_enabled_ui(on && inactive.is_none(), |ui| {
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    app.can_solve_viewed_frame(),
                    egui::Button::new("Solve current frame").small(),
                )
                .on_hover_text(
                    "Measure the frame in the viewer and correct the rest of its sequence with \
                     that solve, in place of its first frame's. Needs a frame of a sequence in \
                     the viewer.",
                )
                .clicked()
            {
                app.solve_viewed_frame();
            }
            if ui
                .add_enabled(
                    app.viewed_solve().is_some(),
                    egui::Button::new("Copy solve").small(),
                )
                .on_hover_text(
                    "Copy the solve the viewed image was corrected with to the clipboard, as \
                     the --lateral-ca-model options for the command line",
                )
                .clicked()
            {
                app.copy_solve(ui.ctx());
            }
        });
        ui.label(
            RichText::new(
                "Images are solved on their own; a sequence on its first frame, shared by the \
                 rest.",
            )
            .small()
            .weak(),
        );
    });
    if let Some(reason) = inactive {
        ui.label(RichText::new(format!("   {reason}")).small().weak());
    }
}
/// An exact numeric entry. Incomplete or invalid text is kept with an
/// inline error; the last valid value stays in force.
#[allow(clippy::too_many_arguments)]
fn number(
    app: &mut VKrawApp,
    ui: &mut Ui,
    id: &str,
    current: f64,
    help: &str,
    label: egui::Id,
    allow_decimal: bool,
    mut convert: impl FnMut(f64) -> Result<Value, String>,
) {
    let edit_id = egui::Id::new(("vkraw-setting", id));
    let editing = ui.memory(|m| m.has_focus(edit_id));
    let mut text = app.settings_view.text.get(id).cloned().unwrap_or_else(|| {
        if editing {
            // Rust never formats a float in scientific notation.
            current.to_string()
        } else {
            format_float(current)
        }
    });
    let field = id.split('#').next().unwrap_or(id).to_owned();
    let edit = if allow_decimal {
        numeric::edit(ui, &mut text, edit_id, NUMBER_WIDTH)
    } else {
        numeric::edit_integer(ui, &mut text, edit_id, NUMBER_WIDTH)
    };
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
            Ok(values) => set(app, id, Value::Floats(values)),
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
/// Restore a setting's default and forget its typed text and errors.
fn reset_field(app: &mut VKrawApp, field: &str) {
    let default = app
        .settings_view
        .descriptors
        .iter()
        .find(|d| d.id == field)
        .map(|d| d.default.clone());
    let prefix = format!("{field}#");
    app.settings_view
        .text
        .retain(|k, _| k != field && !k.starts_with(&prefix));
    app.field_errors
        .retain(|k, _| k != field && !k.starts_with(&prefix));
    match default {
        Some(default) => set(app, field, default),
        None => app.settings_changed(),
    }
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
    let edit = numeric::edit_integer(ui, &mut text, egui::Id::new(("vkraw-setting", id)), 80.);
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
                app.settings_changed();
            }
            Ok(n) => set(app, id, make(Some(n as u64))),
            Err(e) => {
                app.field_errors.insert(id.to_owned(), format!("{e:#}"));
                app.settings_changed();
            }
        }
    }
    if response.lost_focus() && !app.field_errors.contains_key(id) {
        app.settings_view.text.remove(id);
    }
    ui.label(RichText::new(format!("= {}", units::describe(bytes as usize))).weak());
}
fn destination(app: &mut VKrawApp, ui: &mut Ui) {
    let ctx = ui.ctx().clone();
    ui.horizontal(|ui| {
        ui.label(RichText::new("Path").strong());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .button("📁 Browse…")
                .on_hover_text(
                    "Required before exporting; vkraw never writes to the launch folder implicitly",
                )
                .clicked()
            {
                let start = app.output_directory.clone().or(app.last_directory.clone());
                app.dialogs
                    .open(&ctx, Request::OutputDirectory, start, None);
            }
            let id = ui.id().with("output_directory_text");
            let mut text = ui.data_mut(|d| d.get_temp::<String>(id).unwrap_or_default());
            let focused = ui.memory(|m| m.has_focus(id));
            if !focused {
                text = app
                    .output_directory
                    .as_ref()
                    .map(|dir| dir.display().to_string())
                    .unwrap_or_default();
            }
            let response = ui.add(
                egui::TextEdit::singleline(&mut text)
                    .id(id)
                    .font(egui::TextStyle::Monospace)
                    .hint_text("Paste or choose an output folder")
                    .desired_width(ui.available_width().max(120.)),
            );
            if response.changed() {
                let trimmed = text.trim().trim_matches(|c| c == '"' || c == '\'').trim();
                app.output_directory = (!trimmed.is_empty()).then(|| {
                    let path = PathBuf::from(trimmed);
                    std::path::absolute(&path).unwrap_or(path)
                });
            }
            ui.data_mut(|d| d.insert_temp(id, text));
        });
    });
    if app.output_directory.is_none() {
        ui.colored_label(
            ui.visuals().warn_fg_color,
            RichText::new("⚠ Choose an output folder before exporting").size(15.),
        );
    }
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
            }
        },
    }
}
