//! vkraw-gui: queue RAW frames, choose processing settings, inspect a frame
//! in the float viewer, and export one frame or the whole queue.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod app;
mod details_ui;
mod dialogs;
mod numeric;
mod queue_ui;
mod render;
mod settings_ui;
#[cfg(test)]
mod ui_tests;
mod viewer_ui;

use eframe::egui;

const USAGE: &str = "vkraw-gui [--output DIR] [--view FILE] [--no-sequences] [--wayland] [PATH...]

Paths are added to the queue on start (files and folders, recursively).
Nothing is processed until you submit.
  --output DIR   Use DIR as the output folder.
  --view FILE    Add FILE and open it in the viewer.
  --no-sequences Treat numbered RAW files as individual images.
  --wayland      Use native Wayland. File drag-and-drop is unavailable there
                 (winit 0.30); by default an X11 (XWayland) connection is used
                 when one is available so drops work.
  --help         Show this message.";

/// Retains freed frame-sized buffers for reuse instead of returning them
/// to the kernel, which re-faults them page by page (notably on macOS).
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
fn main() -> eframe::Result<()> {
    #[cfg(target_os = "linux")]
    let mut wayland = false;
    let mut paths = Vec::new();
    let mut startup = app::Startup::default();
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        match arg.to_str() {
            // Other platforms have no Wayland to choose.
            Some("--wayland") => {
                #[cfg(target_os = "linux")]
                {
                    wayland = true;
                }
            }
            Some("--no-sequences") => startup.detect_sequences = Some(false),
            Some(flag @ ("--output" | "--view")) => {
                let Some(value) = args.next().map(std::path::PathBuf::from) else {
                    eprintln!("{flag} needs a path\n\n{USAGE}");
                    std::process::exit(2);
                };
                if flag == "--output" {
                    startup.output = Some(value);
                } else {
                    paths.push(value.clone());
                    startup.view = Some(value);
                }
            }
            Some("--help" | "-h") => {
                println!("{USAGE}");
                return Ok(());
            }
            Some(flag) if flag.starts_with("--") => {
                eprintln!("unknown option {flag}\n\n{USAGE}");
                std::process::exit(2);
            }
            _ => paths.push(std::path::PathBuf::from(arg)),
        }
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("vkraw")
            .with_app_id("vkraw")
            .with_inner_size([1440., 960.])
            .with_min_inner_size([760., 480.])
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        persist_window: true,
        #[cfg(target_os = "linux")]
        event_loop_builder: x11_for_drops(wayland),
        ..Default::default()
    };
    eframe::run_native(
        "vkraw",
        options,
        Box::new(move |cc| Ok(Box::new(app::VKrawApp::new(cc, paths, startup)))),
    )
}

/// winit 0.30 delivers file drops on X11, Windows and macOS but not on
/// native Wayland, so prefer XWayland when both are available.
#[cfg(target_os = "linux")]
fn x11_for_drops(wayland: bool) -> Option<eframe::EventLoopBuilderHook> {
    let both =
        std::env::var_os("WAYLAND_DISPLAY").is_some() && std::env::var_os("DISPLAY").is_some();
    (!wayland && both).then(|| {
        Box::new(
            |builder: &mut eframe::EventLoopBuilder<eframe::UserEvent>| {
                use winit::platform::x11::EventLoopBuilderExtX11;
                builder.with_x11();
            },
        ) as eframe::EventLoopBuilderHook
    })
}

#[cfg(test)]
mod tests {
    /// Every non-ASCII character in the interface must exist in egui's
    /// bundled fonts, so no control shows a missing-glyph box.
    #[test]
    fn interface_glyphs_exist_in_the_bundled_fonts() {
        let ctx = eframe::egui::Context::default();
        let _ = ctx.run(Default::default(), |_| {});
        let sources = [
            include_str!("app.rs"),
            include_str!("queue_ui.rs"),
            include_str!("settings_ui.rs"),
            include_str!("viewer_ui.rs"),
            include_str!("main.rs"),
        ];
        let mut missing = std::collections::BTreeSet::new();
        ctx.fonts_mut(|fonts| {
            for source in sources {
                // Comments may use any character; check string literals only.
                for line in source.lines().filter(|l| !l.trim_start().starts_with("//")) {
                    for c in line.chars().filter(|c| !c.is_ascii()) {
                        for family in [
                            eframe::egui::FontFamily::Proportional,
                            eframe::egui::FontFamily::Monospace,
                        ] {
                            if !fonts.has_glyph(&eframe::egui::FontId::new(14., family), c) {
                                missing.insert(c);
                            }
                        }
                    }
                }
            }
        });
        assert!(missing.is_empty(), "missing glyphs: {missing:?}");
    }
}
