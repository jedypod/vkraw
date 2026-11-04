//! The processing details panel: the displayed preview's steps, where each
//! ran and how long it took, the GPU's memory and the GPU itself.
use crate::{app::duration, viewer_ui::ViewerShared};
use eframe::egui::{self, RichText, Ui};
use vkraw_app::{coordinator::PreviewImage, units::describe};
use vkraw_core::{
    gpu_status::{GpuMemory, GpuStatus},
    trace::{GpuDetail, Trace},
};

pub const TITLE: &str = "Processing details";
pub const TIMING: &str = "Detailed GPU timing";

/// The panel's window while it is open. Closing it turns detailed GPU
/// timing off.
pub fn window(ctx: &egui::Context, s: &mut ViewerShared) {
    if !s.details_open {
        return;
    }
    let mut open = true;
    egui::Window::new(TITLE)
        .open(&mut open)
        .collapsible(false)
        .default_width(560.)
        .show(ctx, |ui| contents(ui, s));
    if !open {
        s.details_open = false;
        s.state.set_gpu_timing(false);
    }
}

fn contents(ui: &mut Ui, s: &mut ViewerShared) {
    let mut timing = s.state.gpu_timing();
    if ui
        .checkbox(&mut timing, TIMING)
        .on_hover_text(
            "Measure each GPU step on the GPU itself, for previews only. \
             Off when this panel closes.",
        )
        .changed()
    {
        s.state.set_gpu_timing(timing);
    }
    let Some(image) = s.displayed_image().cloned() else {
        ui.label("No preview yet");
        return;
    };
    ui.separator();
    egui::CollapsingHeader::new("This frame")
        .default_open(true)
        .show(ui, |ui| steps(ui, &image));
    match &image.gpu {
        Some(gpu) => {
            egui::CollapsingHeader::new("GPU memory")
                .default_open(true)
                .show(ui, |ui| memory(ui, &gpu.memory));
            egui::CollapsingHeader::new("GPU")
                .default_open(true)
                .show(ui, |ui| device(ui, gpu));
        }
        None => {
            ui.label(format!("No GPU: {}", image.backend));
        }
    }
}

fn steps(ui: &mut Ui, image: &PreviewImage) {
    let trace = &image.timings.trace;
    if trace.steps.is_empty() {
        ui.label("No steps recorded");
        return;
    }
    egui::Grid::new("details-steps")
        .num_columns(5)
        .striped(true)
        .show(ui, |ui| {
            for heading in ["Step", "Ran on", "Time", "GPU time", "Transfers"] {
                ui.strong(heading);
            }
            ui.end_row();
            for step in &trace.steps {
                ui.label(step.name);
                ui.label(step.ran.label());
                ui.label(duration(step.time));
                ui.label(
                    step.gpu
                        .and_then(|gpu| gpu.execution)
                        .map_or(String::new(), duration),
                );
                ui.label(step.gpu.map_or(String::new(), transfers));
                ui.end_row();
            }
        });
    ui.label(totals(trace, image.timings.total()));
    for step in trace.steps.iter().filter(|s| s.note.is_some()) {
        ui.colored_label(
            ui.visuals().warn_fg_color,
            format!(
                "{}: {}",
                step.name,
                step.note.as_deref().unwrap_or_default()
            ),
        );
    }
}

/// Steps against the frame's total; cached steps took their time earlier.
fn totals(trace: &Trace, total: std::time::Duration) -> String {
    format!(
        "Steps {} of {} total; cached steps show the time they took when computed",
        duration(trace.time()),
        duration(total)
    )
}

/// What moved to and from the GPU, and the time spent waiting.
fn transfers(gpu: GpuDetail) -> String {
    let mut parts = Vec::new();
    if gpu.uploaded > 0 {
        parts.push(format!(
            "up {} in {}",
            bytes(gpu.uploaded),
            duration(gpu.upload)
        ));
    }
    if gpu.claimed > 0 {
        parts.push(format!("kept {}", bytes(gpu.claimed)));
    }
    parts.push(format!("wait {}", duration(gpu.wait)));
    parts.push(format!("copy {}", duration(gpu.copy)));
    if !gpu.lock_wait.is_zero() {
        parts.push(format!("lock {}", duration(gpu.lock_wait)));
    }
    parts.join(" · ")
}

fn memory(ui: &mut Ui, memory: &GpuMemory) {
    egui::Grid::new("details-memory")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Limit");
            ui.label(describe(memory.limit));
            ui.end_row();
            ui.label("In use");
            ui.label(describe(memory.in_use));
            ui.end_row();
            ui.label("Kept for reuse");
            ui.label(bytes(memory.free_bytes()));
            ui.end_row();
            for block in memory.free.iter().filter(|b| b.parked_frame.is_some()) {
                ui.label(format!(
                    "Frame {} kept on the GPU",
                    block.parked_frame.unwrap_or_default()
                ));
                ui.label(bytes(block.bytes));
                ui.end_row();
            }
        });
    if memory.owners.is_empty() {
        return;
    }
    ui.add_space(4.);
    egui::Grid::new("details-owners")
        .num_columns(3)
        .striped(true)
        .show(ui, |ui| {
            for heading in ["Last operation", "Declared", "Used"] {
                ui.strong(heading);
            }
            ui.end_row();
            for owner in &memory.owners {
                ui.label(owner.owner);
                ui.label(bytes(owner.declared));
                let used = RichText::new(bytes(owner.used));
                if owner.used > owner.declared {
                    ui.colored_label(ui.visuals().warn_fg_color, used)
                        .on_hover_text("Used more than it declared");
                } else {
                    ui.label(used);
                }
                ui.end_row();
            }
        });
}

fn device(ui: &mut Ui, gpu: &GpuStatus) {
    egui::Grid::new("details-gpu")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Name");
            ui.label(&gpu.name);
            ui.end_row();
            ui.label("Driver");
            ui.label(&gpu.driver);
            ui.end_row();
            ui.label("State");
            match &gpu.disabled {
                None => ui.label("On"),
                Some(reason) => ui.colored_label(
                    ui.visuals().warn_fg_color,
                    format!("Switched off: {reason}"),
                ),
            };
            ui.end_row();
            ui.label("Fallbacks to the CPU");
            ui.label(gpu.fallbacks.to_string());
            ui.end_row();
        });
}

fn bytes(bytes: u64) -> String {
    describe(usize::try_from(bytes).unwrap_or(usize::MAX))
}
