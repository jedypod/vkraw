//! vkraw GUI: queue RAW frames, choose processing settings, inspect a frame
//! in the float viewer, and export one frame or the whole queue.
mod app;
mod details_ui;
mod dialogs;
mod frame_log;
mod memory;
mod numeric;
mod probe;
mod queue_ui;
mod render;
mod settings_ui;
#[cfg(test)]
mod ui_tests;
mod viewer_ui;

// The standalone GUI test binary needs the same allocator as the CLI host.
#[cfg(test)]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use eframe::egui;
use std::ffi::OsString;

const USAGE: &str = "vkraw gui [--output DIR] [--view FILE] [--no-sequences] [--wayland] [PATH...]

Open one .vkraw project, or add files and folders to a new queue.
Nothing is processed until you submit.
  --output DIR   Use DIR as the output folder.
  --view FILE    Add FILE and open it in the viewer.
  --no-sequences Treat numbered RAW files as individual images.
  --wayland      Use native Wayland. File drag-and-drop is unavailable there
                 (winit 0.30); by default an X11 (XWayland) connection is used
                 when one is available so drops work.
  --help         Show this message.";

/// Whether a graphical display is available in the current environment.
/// On Linux this checks `DISPLAY` and `WAYLAND_DISPLAY`; desktop sessions on
/// macOS and Windows always have a display.
pub fn has_display() -> bool {
    #[cfg(target_os = "linux")]
    {
        let non_empty = |name| std::env::var_os(name).is_some_and(|v| !v.is_empty());
        non_empty("DISPLAY") || non_empty("WAYLAND_DISPLAY")
    }
    #[cfg(not(target_os = "linux"))]
    {
        true
    }
}

/// Run the vkraw GUI with arguments following `vkraw gui` (or empty when
/// launched with no arguments).
pub fn run(args: impl IntoIterator<Item = OsString>) -> anyhow::Result<()> {
    #[cfg(target_os = "linux")]
    let mut wayland = false;
    let mut paths = Vec::new();
    let mut startup = app::Startup::default();
    let mut args = args.into_iter();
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
    vkraw_app::moltenvk::configure();
    memory::retain_while_busy();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("vkraw")
            .with_app_id("vkraw")
            .with_icon(icon())
            .with_inner_size([1440., 960.])
            .with_min_inner_size([760., 480.])
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: wgpu_options(),
        persist_window: true,
        #[cfg(target_os = "linux")]
        event_loop_builder: x11_for_drops(wayland),
        // Route Command-Q through the same unsaved-project guard as File > Quit.
        // The default AppKit menu binds it directly to terminate:.
        #[cfg(target_os = "macos")]
        event_loop_builder: Some(Box::new(|builder| {
            use winit::platform::macos::EventLoopBuilderExtMacOS;
            builder.with_default_menu(false);
        })),
        ..Default::default()
    };
    eframe::run_native(
        "vkraw",
        options,
        Box::new(move |cc| Ok(Box::new(app::VKrawApp::new(cc, paths, startup)))),
    )
    .map_err(|err| anyhow::anyhow!("{err}"))
}

const ICON: &[u8] = include_bytes!("../assets/vkraw.png");
/// The window's icon. On macOS it is empty, which leaves the Dock the icon of
/// the application bundle `./build` makes.
fn icon() -> egui::IconData {
    if cfg!(target_os = "macos") {
        return egui::IconData::default();
    }
    // Invariant: the test below decodes it.
    eframe::icon_data::from_png_bytes(ICON).expect("the embedded icon is a valid PNG")
}

/// Whether the window draws with the processing device, so played and
/// dragged frames stay on the GPU. On by default; `VKRAW_SHARE_GPU=0` gives
/// the window a device of its own.
fn share_gpu() -> bool {
    cfg!(feature = "vulkan") && std::env::var_os("VKRAW_SHARE_GPU").is_none_or(|v| v != "0")
}
/// On an adapter that can also process (a discrete Vulkan GPU or Metal on
/// macOS), the window creates its device with what processing needs, so that
/// both share it: developed frames can then be drawn without leaving the GPU.
fn wgpu_options() -> egui_wgpu::WgpuConfiguration {
    let mut setup = egui_wgpu::WgpuSetupCreateNew::default();
    #[cfg(feature = "vulkan")]
    if share_gpu() {
        let window = setup.device_descriptor.clone();
        setup.device_descriptor = std::sync::Arc::new(move |adapter| {
            vkraw_app::backend::SharedGpu::window_descriptor(adapter)
                .unwrap_or_else(|| window(adapter))
        });
    }
    egui_wgpu::WgpuConfiguration {
        wgpu_setup: setup.into(),
        ..Default::default()
    }
}
/// Build GPU processing on the window's device when it was created for
/// both ([`wgpu_options`]); returns whether it was.
pub(crate) fn share_window_gpu(render: &egui_wgpu::RenderState) -> bool {
    #[cfg(feature = "vulkan")]
    if share_gpu() && vkraw_app::backend::SharedGpu::window_descriptor(&render.adapter).is_some() {
        vkraw_app::backend::share_gpu(vkraw_app::backend::SharedGpu::from_window(
            render.adapter.clone(),
            render.device.clone(),
            render.queue.clone(),
        ));
        return true;
    }
    let _ = render;
    false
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
    #[test]
    fn the_embedded_icon_decodes() {
        let icon = eframe::icon_data::from_png_bytes(super::ICON).unwrap();
        assert_eq!((icon.width, icon.height), (256, 256));
    }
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
            include_str!("lib.rs"),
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
