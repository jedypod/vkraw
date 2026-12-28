//! Numeric entry fields: typed text plus keyboard and pointer stepping; and
//! the application's slider.
//!
//! Up/Down step the digit at the text cursor (the digit after the cursor):
//! with `0.01` and the cursor before `1`, Up gives `0.02`. At the end of a
//! decimal field a new decimal place is stepped instead, so Up on `1` gives
//! `1.1` and Down on `0.1` gives `0.09`; integer fields step the units digit.
//! The mouse wheel over a focused field steps the same digit. Alt+drag steps
//! the digit under the pointer where the drag started, right or up to
//! increase. Ctrl+click asks the caller to reset.
use eframe::egui::{self, Key, Modifiers, Ui};

/// Slider handle width relative to its height.
const HANDLE_ASPECT: f32 = 0.35;
/// How far a slider handle's colour moves from the rail's toward the strong
/// text colour; hovered and dragged handles move further.
const HANDLE_LIFT: f32 = 0.4;

/// Pixels of horizontal drag per step.
const DRAG_STEP: f32 = 6.;
/// Points of wheel travel per step: one notch of a line-based mouse wheel.
const WHEEL_STEP: f32 = 40.;

/// Step the digit at char index `cursor` of `text` by `steps` units of its
/// place value. When `allow_decimal` is true, placing the cursor after the
/// last digit of a number steps the next decimal place (`1|` -> `1.1`,
/// `0.1|` -> `0.09`). Returns the new text and the cursor before the same digit.
pub fn step_digit(
    text: &str,
    cursor: usize,
    steps: i32,
    allow_decimal: bool,
) -> Option<(String, usize)> {
    let chars: Vec<char> = text.chars().collect();
    let digit = if chars.get(cursor).is_some_and(char::is_ascii_digit) {
        cursor
    } else if cursor > 0 && chars.get(cursor - 1).is_some_and(char::is_ascii_digit) {
        cursor - 1
    } else {
        chars.iter().rposition(char::is_ascii_digit)?
    };
    // The decimal number around the digit; an exponent is left unchanged.
    let numeric = |c: &char| c.is_ascii_digit() || *c == '.';
    let mut start = digit;
    while start > 0 && numeric(&chars[start - 1]) {
        start -= 1;
    }
    let mut end = digit + 1;
    while end < chars.len() && numeric(&chars[end]) {
        end += 1;
    }
    let sign = (start > 0)
        .then(|| chars[start - 1])
        .filter(|c| matches!(c, '-' | '+'));
    let negative = sign == Some('-');
    let signed_start = if sign.is_some() { start - 1 } else { start };
    let body: String = chars[start..end].iter().collect();
    let dot = body.find('.').unwrap_or(body.len());
    let frac_digits = body.len().saturating_sub(dot + 1);
    // In a decimal field, sitting after the number's last digit steps the
    // next decimal place (tenths for a whole number, hundredths after tenths…).
    let extend = allow_decimal && cursor == end;
    let place = if extend {
        -((frac_digits + 1) as i32)
    } else {
        let offset = digit - start;
        if offset < dot {
            (dot - offset - 1) as i32
        } else {
            -((offset - dot) as i32)
        }
    };
    let decimals = frac_digits + usize::from(extend);
    let magnitude: f64 = body.parse().ok()?;
    let value = if negative { -magnitude } else { magnitude };
    let stepped = value + steps as f64 * 10f64.powi(place);
    let mut formatted = format!("{stepped:.decimals$}");
    if formatted.starts_with('-') && formatted.trim_start_matches(['-', '0', '.']).is_empty() {
        formatted.remove(0);
    }
    // An explicit plus sign stays explicit.
    if sign == Some('+') && !formatted.starts_with('-') {
        formatted.insert(0, '+');
    }
    // Keep the cursor before the digit of the same place value.
    let new_dot = formatted.find('.').unwrap_or_else(|| {
        formatted
            .trim_end_matches(|c: char| !c.is_ascii_digit())
            .len()
    });
    let cursor_offset = if place >= 0 {
        new_dot as i64 - 1 - place as i64
    } else {
        new_dot as i64 - place as i64
    };
    let new_cursor = (signed_start as i64 + cursor_offset)
        .clamp(signed_start as i64, (signed_start + formatted.len()) as i64)
        as usize;
    let prefix: String = chars[..signed_start].iter().collect();
    let suffix: String = chars[end..].iter().collect();
    Some((format!("{prefix}{formatted}{suffix}"), new_cursor))
}

pub struct Numeric {
    pub response: egui::Response,
    /// The text changed by typing, stepping or dragging.
    pub changed: bool,
    /// Ctrl+click: the caller restores its default.
    pub reset: bool,
}
/// A single-line numeric entry editing a decimal `text`, identified by `id`.
pub fn edit(ui: &mut Ui, text: &mut String, id: egui::Id, width: f32) -> Numeric {
    edit_with(ui, text, id, width, true)
}
/// A single-line numeric entry editing a whole-number `text`, identified by `id`.
pub fn edit_integer(ui: &mut Ui, text: &mut String, id: egui::Id, width: f32) -> Numeric {
    edit_with(ui, text, id, width, false)
}
fn edit_with(
    ui: &mut Ui,
    text: &mut String,
    id: egui::Id,
    width: f32,
    allow_decimal: bool,
) -> Numeric {
    let mut changed = false;
    let focused = ui.memory(|m| m.has_focus(id));
    if focused {
        // Up/Down belong to this field, not to keyboard focus navigation.
        ui.memory_mut(|m| {
            m.set_focus_lock_filter(
                id,
                egui::EventFilter {
                    horizontal_arrows: true,
                    vertical_arrows: true,
                    ..Default::default()
                },
            )
        });
        let (up, down) = ui.input_mut(|i| {
            (
                i.consume_key(Modifiers::NONE, Key::ArrowUp),
                i.consume_key(Modifiers::NONE, Key::ArrowDown),
            )
        });
        if up || down {
            changed |= step_at_cursor(ui, text, id, if up { 1 } else { -1 }, allow_decimal);
        }
    }
    let output = egui::TextEdit::singleline(text)
        .id(id)
        .desired_width(width)
        .show(ui);
    changed |= output.response.changed();
    let response = output.response;
    // Alt+drag: the digit under the press, a step per few pixels.
    let drag_id = id.with("alt-drag");
    let alt = ui.input(|i| {
        i.modifiers.alt
            || i.events.iter().any(|e| {
                matches!(e, egui::Event::PointerButton { pressed: true, modifiers, .. } if modifiers.alt)
            })
    });
    if response.drag_started()
        && alt
        && let Some(origin) = ui.input(|i| i.pointer.press_origin())
    {
        let index = output
            .galley
            .cursor_from_pos(origin - output.galley_pos)
            .index;
        ui.data_mut(|d| d.insert_temp(drag_id, (index, origin, 0i32)));
    }
    if let Some((cursor, origin, applied)) =
        ui.data(|d| d.get_temp::<(usize, egui::Pos2, i32)>(drag_id))
    {
        if response.dragged()
            && let Some(pos) = response.interact_pointer_pos()
        {
            // Total travel since the press: right or up increases.
            let travel = (pos.x - origin.x) - (pos.y - origin.y);
            let steps = (travel / DRAG_STEP).trunc() as i32 - applied;
            let mut state = (cursor, origin, applied);
            if steps != 0
                && let Some((stepped, moved)) = step_digit(text, cursor, steps, allow_decimal)
            {
                *text = stepped;
                state = (moved, origin, applied + steps);
                changed = true;
            }
            ui.data_mut(|d| d.insert_temp(drag_id, state));
        } else {
            ui.data_mut(|d| d.remove::<(usize, egui::Pos2, i32)>(drag_id));
        }
    }
    // The wheel over the focused field steps it instead of scrolling the
    // panel; travel is accumulated so touchpads step at the same rate.
    let wheel_id = id.with("wheel");
    if focused && response.hovered() {
        let delta = ui.input_mut(|i| {
            let delta = i.raw_scroll_delta.y;
            i.raw_scroll_delta = egui::Vec2::ZERO;
            i.smooth_scroll_delta = egui::Vec2::ZERO;
            delta
        });
        let travel = ui.data(|d| d.get_temp::<f32>(wheel_id).unwrap_or(0.)) + delta;
        let steps = (travel / WHEEL_STEP).trunc() as i32;
        if steps != 0 && step_at_cursor(ui, text, id, steps, allow_decimal) {
            changed = true;
            ui.ctx().request_repaint();
        }
        ui.data_mut(|d| d.insert_temp(wheel_id, travel - steps as f32 * WHEEL_STEP));
    } else {
        ui.data_mut(|d| d.remove::<f32>(wheel_id));
    }
    let reset = crate::settings_ui::reset_click(ui, &response);
    Numeric {
        response,
        changed,
        reset,
    }
}

/// Step the digit at the field's text cursor, keeping the cursor on it.
fn step_at_cursor(
    ui: &Ui,
    text: &mut String,
    id: egui::Id,
    steps: i32,
    allow_decimal: bool,
) -> bool {
    let mut state = egui::text_edit::TextEditState::load(ui.ctx(), id).unwrap_or_default();
    let cursor = state
        .cursor
        .char_range()
        .map_or(text.chars().count(), |r| r.primary.index);
    let Some((stepped, cursor)) = step_digit(text, cursor, steps, allow_decimal) else {
        return false;
    };
    *text = stepped;
    state
        .cursor
        .set_char_range(Some(egui::text::CCursorRange::one(
            egui::text::CCursor::new(cursor),
        )));
    state.store(ui.ctx(), id);
    true
}

/// Add a slider with a thin handle drawn light, so it stands out on the
/// rail.
pub fn slider(ui: &mut Ui, slider: egui::Slider<'_>) -> egui::Response {
    styled_slider(ui, slider, true)
}
/// [`slider`] without its handle, for a caller that draws its own over
/// [`handle_span`]. The handle's place still shows the rail's colour, so a
/// replacement must cover a [`slider`]'s handle.
pub fn slider_without_handle(ui: &mut Ui, slider: egui::Slider<'_>) -> egui::Response {
    styled_slider(ui, slider, false)
}
fn styled_slider(ui: &mut Ui, slider: egui::Slider<'_>, handle: bool) -> egui::Response {
    ui.scope(|ui| {
        let visuals = ui.visuals_mut();
        let strong = visuals.strong_text_color();
        let widgets = &mut visuals.widgets;
        // egui fills the rail and an idle handle alike, so the stroke, drawn
        // inside the handle and nearly as wide as half of it, carries the
        // handle's own colour; it also hides any value text, which no slider
        // here shows.
        for state in [
            &mut widgets.inactive,
            &mut widgets.hovered,
            &mut widgets.active,
        ] {
            state.fg_stroke = if handle {
                let lift = HANDLE_LIFT + if state.expansion > 0. { 0.15 } else { 0. };
                egui::Stroke::new(2_f32, state.bg_fill.lerp_to_gamma(strong, lift))
            } else {
                egui::Stroke::NONE
            };
        }
        if !handle {
            widgets.hovered.bg_fill = egui::Color32::TRANSPARENT;
            widgets.active.bg_fill = egui::Color32::TRANSPARENT;
        }
        ui.add(slider.handle_shape(egui::style::HandleShape::Rect {
            aspect_ratio: HANDLE_ASPECT,
        }))
    })
    .inner
}
/// The x range a slider in `rect` places its handle's centre over, from
/// the minimum to the maximum value, as egui lays it out.
pub fn handle_span(rect: egui::Rect) -> egui::Rangef {
    // egui's handle radius is the slider's height / 2.5.
    rect.x_range().shrink(rect.height() / 2.5 * HANDLE_ASPECT)
}

#[cfg(test)]
mod tests {
    use super::step_digit;
    #[test]
    fn digits_step_by_their_place_value() {
        // Cursor before "1" in 0.01.
        assert_eq!(step_digit("0.01", 3, 1, true), Some(("0.02".into(), 3)));
        assert_eq!(step_digit("0.01", 3, -2, true), Some(("-0.01".into(), 4)));
        // At the end of a decimal field a new decimal place steps, including
        // when the text currently has no decimal point.
        assert_eq!(step_digit("1", 1, 1, true), Some(("1.1".into(), 2)));
        assert_eq!(step_digit("1.1", 2, 1, true), Some(("1.2".into(), 2)));
        assert_eq!(step_digit("1", 1, -1, true), Some(("0.9".into(), 2)));
        assert_eq!(step_digit("1", 0, 1, true), Some(("2".into(), 0)));
        assert_eq!(step_digit("-1", 2, 1, true), Some(("-0.9".into(), 3)));
        assert_eq!(step_digit("0.1", 3, -1, true), Some(("0.09".into(), 3)));
        assert_eq!(step_digit("0.09", 3, -1, true), Some(("0.08".into(), 3)));
        assert_eq!(step_digit("0.01", 4, 1, true), Some(("0.011".into(), 4)));
        // Integer fields step the units digit at the end instead of adding decimals.
        assert_eq!(step_digit("1", 1, 1, false), Some(("2".into(), 0)));
        assert_eq!(step_digit("5600", 4, 1, false), Some(("5601".into(), 3)));
        assert_eq!(step_digit("5600", 4, 1, true), Some(("5600.1".into(), 5)));
        assert_eq!(step_digit("5600", 1, 1, true), Some(("5700".into(), 1)));
        assert_eq!(step_digit("9.5", 0, 1, true), Some(("10.5".into(), 1)));
        assert_eq!(step_digit("10.5", 1, -1, true), Some(("9.5".into(), 0)));
        assert_eq!(step_digit("+0.00", 4, -1, true), Some(("-0.01".into(), 4)));
        assert_eq!(step_digit("+0.00", 5, -1, true), Some(("-0.001".into(), 5)));
        assert_eq!(step_digit("+0.00", 1, 1, true), Some(("+1.00".into(), 1)));
        assert_eq!(step_digit("-1.25", 4, 1, true), Some(("-1.24".into(), 4)));
        assert_eq!(step_digit("0.01", 3, -1, true), Some(("0.00".into(), 3)));
        // Units and exponents are kept; the mantissa steps.
        assert_eq!(step_digit("4G", 0, 1, false), Some(("5G".into(), 0)));
        assert_eq!(step_digit("4G", 1, 1, false), Some(("5G".into(), 0)));
        assert_eq!(step_digit("1e-4", 0, 1, true), Some(("2e-4".into(), 0)));
        assert_eq!(step_digit("auto", 2, 1, true), None);
    }
}
