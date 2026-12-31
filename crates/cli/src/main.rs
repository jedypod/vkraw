#![cfg_attr(
    all(not(debug_assertions), feature = "gui"),
    windows_subsystem = "windows"
)]
mod recompress;

use anyhow::{Context, Result, ensure};
use clap::{
    CommandFactory, Parser,
    builder::{PossibleValue, PossibleValuesParser},
};
use std::{path::PathBuf, sync::atomic::Ordering, time::Duration};
use vkraw_app::{
    discovery, output,
    registry::Registries,
    schema::{self, Descriptor, Kind, Value},
    sequence, sequence_name,
    settings::{self as app, Settings},
    units, white_balance,
};
use vkraw_core::{
    algorithms,
    backend::widen,
    color::{camera::WhiteBalance, exposure::ClipExposure, gamut::Gamut},
    develop::CfaMode,
    framing::Resize,
    image::{BayerPattern, PixelAspect},
    scheduling,
};
#[derive(Parser)]
#[command(
    version,
    about = "Develop camera RAW files into scene-linear OpenEXR images",
    after_help = "Run `vkraw` with no arguments (when a display is available) or `vkraw gui` \
        to open the graphical interface.\n\n\
        By default RHI (ratio harmonic infill) restores clipped Bayer and X-Trans samples before demosaicing. \
        Frames are rotated to the recorded orientation as they are decoded \
        (--ignore-orientation keeps the sensor layout), then demosaiced, white \
        balanced, converted to the output gamut and cropped. --cfa bypasses \
        reconstruction and demosaicing.",
    arg_required_else_help = true,
    next_line_help = true,
    disable_help_flag = true
)]
struct Cli {
    #[arg(long, action = clap::ArgAction::HelpLong, help = "Print help")]
    help: Option<bool>,
    #[arg(
        value_name = "INPUT",
        help = "RAW files, directories (searched recursively) or quoted globs such as 'shots/*.DNG'"
    )]
    paths: Vec<PathBuf>,
    #[arg(
        long,
        help = "Disable detection of image sequences with trailing frame numbers"
    )]
    no_sequences: bool,
    #[arg(
        short = 'o',
        long,
        value_name = "PATH",
        help_heading = "Output",
        help = "Output EXR file, or a directory for one EXR per input [default: current directory]"
    )]
    output: Option<PathBuf>,
    #[arg(short = 'O', long, help_heading = "Output", help = help("existing"))]
    overwrite: bool,
    #[arg(
        long,
        help_heading = "Output",
        help = format!("{} This switch turns it off, leaving the time each file was written.", help("capture-time"))
    )]
    ignore_capture_time: bool,
    #[arg(short = 'c', long, default_value = "active", value_parser = choices("crop"),
        help_heading = "Output", help = help("crop"))]
    crop: String,
    #[arg(long, help_heading = "Output", help = help("ignore-orientation"))]
    ignore_orientation: bool,
    #[arg(long, value_name = "TEMPLATE", help_heading = "Output", help = help("sequence-name"))]
    sequence_name: Option<String>,
    #[arg(long, value_name = "N|auto", value_parser = parse_start_frame, help_heading = "Output", help = help("start-frame"))]
    start_frame: Option<StartFrameArg>,
    #[arg(long, value_name = "auto|RATIO", value_parser = pixel_aspect, help_heading = "Output",
        help = pixel_aspect_help())]
    pixel_aspect: Option<PixelAspect>,
    #[arg(long, value_name = "RATIO", help_heading = "Crop and size", help = help("crop-aspect"))]
    crop_aspect: Option<f64>,
    #[arg(long, help_heading = "Crop and size", help = help("square-pixels"))]
    square_pixels: bool,
    #[arg(long, value_name = "SCALE|PIXELS", value_parser = resize, help_heading = "Crop and size",
        help = resize_help())]
    resize: Option<Resize>,
    #[arg(long, value_parser = choices("resize-filter"),
        help_heading = "Crop and size", help = help_with_default("resize-filter"))]
    resize_filter: Option<String>,
    #[arg(short = 'a', long, default_value = "dmod", value_name = "SPEC", value_parser = algorithm_spec,
        help_heading = "Demosaic", help = algorithm_help())]
    algorithm: String,
    #[arg(long, default_value = "full", value_name = "LEVEL", value_parser = choices("decoder-downscale"),
        help_heading = "Demosaic", help = help("decoder-downscale"))]
    decoder_downscale: String,
    #[arg(
        long,
        value_name = "BOOL",
        default_value_t = true,
        action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new(),
        help_heading = "Demosaic",
        conflicts_with = "cfa",
        help = help("lowpass")
    )]
    lowpass: bool,
    #[arg(long, value_name = "K", default_value_t = widen(vkraw_core::postfilter::PostFilter::DEFAULT.sharpen),
        help_heading = "Demosaic", conflicts_with = "cfa", help = help("sharpen"))]
    sharpen: f64,
    #[arg(long, hide = true, default_value = "log", value_parser = choices("demosaic-transfer"),
        help_heading = "Demosaic", help = help("demosaic-transfer"))]
    demosaic_transfer: String,
    #[arg(long, help_heading = "Pre-demosaic", help = help("hot-pixels"))]
    hot_pixels: bool,
    #[arg(long, value_name = "VALUE", requires = "hot_pixels", default_value_t = vkraw_core::hot_pixels::Settings::default().threshold,
        help_heading = "Pre-demosaic", help = help("hot-pixel-threshold"))]
    hot_pixel_threshold: f32,
    /// Use green-guided colour differences for hot/cold pixel repair.
    #[arg(long, action = clap::ArgAction::Set, default_value_t = true, help_heading = "Pre-demosaic", help = help("hot-pixel-color-difference"))]
    hot_pixel_color_difference: bool,
    #[arg(long, value_name = "MODE", num_args = 0..=1, default_missing_value = "auto",
        value_parser = choices("lateral-ca"), help_heading = "Pre-demosaic",
        help = format!("{} MODE: off; auto measures every frame; sequence measures the first frame of \
        each image sequence and applies its solve to the rest; fixed applies --lateral-ca-model. \
        --lateral-ca alone is auto.", vkraw_core::lateral_ca::TOOLTIP))]
    lateral_ca: Option<String>,
    #[arg(long, value_name = "MODEL", requires = "lateral_ca", allow_hyphen_values = true,
        help_heading = "Pre-demosaic",
        help = help("lateral-ca-model").to_string() + " Ten numbers separated by spaces or commas, or @FILE \
        holding them (such as the line --lateral-ca-solve prints).")]
    lateral_ca_model: Option<String>,
    #[arg(
        long,
        help_heading = "Pre-demosaic",
        conflicts_with = "output",
        help = "Measure each input's lateral CA solve on its Bayer mosaic, after the hot pixel \
        repair if that is on, exactly as a develop with these options measures it, and print \
        it as a --lateral-ca-model line, writing nothing."
    )]
    lateral_ca_solve: bool,
    #[arg(long, help_heading = "Pre-demosaic", help = help("axial-ca"))]
    axial_ca: bool,
    #[arg(long, value_name = "PX", requires = "axial_ca", default_value_t = vkraw_core::axial_ca::Settings::default().radius,
        help_heading = "Pre-demosaic", help = help("axial-ca-radius"))]
    axial_ca_radius: f32,
    #[arg(long, value_name = "MODE", requires = "axial_ca", default_value = "both",
        value_parser = choices("axial-ca-mode"), help_heading = "Pre-demosaic",
        help = help("axial-ca-mode"))]
    axial_ca_mode: String,
    #[arg(long, requires = "axial_ca", help_heading = "Pre-demosaic",
        help = help("axial-ca-sharp-gate"))]
    axial_ca_sharp_gate: bool,
    #[arg(short = 'h', long, default_value = "rhi", value_parser = choices("highlight"),
        help_heading = "Color", help = help("highlight"))]
    highlight: String,
    #[arg(short = 'w', long, value_name = "WB", value_parser = white_balance::parse,
        help_heading = "Color",
        help = format!("camera (as shot; default), none, gains \"R G B\" or R,G,B (scaled so green is 1), or a temperature from 2000 to 50000 K such as 5600k. {}", help("white-balance")))]
    white_balance: Option<WhiteBalance>,
    #[arg(short = 't', long, default_value_t = 0., allow_hyphen_values = true,
        help_heading = "Color", help = help("wb-tint"))]
    tint: f64,
    #[arg(long, conflicts_with = "cfa", help_heading = "Color",
        help = help_with_default("highlight.rhi.iterations"))]
    rhi_iterations: Option<u64>,
    #[arg(long, conflicts_with = "cfa", help_heading = "Color",
        help = help_with_default("highlight.rhi.tolerance"))]
    rhi_tolerance: Option<f64>,
    #[arg(long, conflicts_with = "cfa", help_heading = "Color",
        help = help_with_default("highlight.rhi.color-spread"))]
    rhi_color_spread: Option<f64>,
    #[arg(long, conflicts_with = "cfa", help_heading = "Color",
        help = help_with_default("highlight.rhi.threshold"))]
    rhi_threshold: Option<f64>,
    #[arg(long, conflicts_with = "cfa", help_heading = "Color",
        help = help_with_default("highlight.rhi.neutralize"))]
    rhi_neutralize: Option<f64>,
    #[arg(long, value_name = "BOOL", action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new(),
        conflicts_with = "cfa", help_heading = "Color",
        help = help_with_default("highlight.rhi.prevent-descent"))]
    rhi_prevent_descent: Option<bool>,
    #[arg(long, value_name = "STOPS", conflicts_with = "cfa", help_heading = "Color",
        help = help_with_default("highlight.rhi.extrapolate"))]
    rhi_extrapolate: Option<f64>,
    #[arg(long, value_name = "metadata|off|STOPS", allow_hyphen_values = true,
        value_parser = exposure, help_heading = "Color", help = exposure_help())]
    exposure: Option<ClipExposure>,
    #[arg(
        short = 'g',
        long,
        default_value = "native",
        allow_hyphen_values = true,
        help_heading = "Color",
        help = format!(
            "{} native (camera RGB), {}, 8 xy chromaticities \"rx ry gx gy bx by wx wy\", or a row-major 3x3 RGB-to-XYZ matrix whose white has Y=1; separate values with spaces or commas",
            help("gamut"),
            Gamut::BUILTIN_NAMES.join(", ")
        )
    )]
    gamut: String,
    #[arg(long, value_name = "N", num_args = 0..=1, default_missing_value = "2", value_parser = cfa_mode,
        conflicts_with_all=["algorithm","decoder_downscale","demosaic_transfer","highlight"],
        help_heading = "CFA export", help = cfa_help())]
    cfa: Option<CfaMode>,
    #[arg(long, value_name = "LAYOUT", requires = "cfa", value_parser = cfa_layout,
        help_heading = "CFA export", help = help("cfa-layout"))]
    cfa_layout: Option<BayerPattern>,
    #[arg(long, requires = "cfa", help_heading = "CFA export", help = help("cfa-clip-normalize"))]
    cfa_clip_normalize: bool,
    #[arg(long, default_value = "zips", value_parser = choices("compression"),
        help_heading = "EXR", help = help("compression"))]
    compression: String,
    #[arg(long, default_value_t = 45., help_heading = "EXR", help = help("dwa-level"))]
    dwa_level: f32,
    #[arg(long, default_value_t = 110., help_heading = "EXR", help = help("lj2k-quality"))]
    lj2k_quality: f32,
    #[arg(long, default_value = "half", value_parser = choices("sample-type"),
        help_heading = "EXR", help = help("sample-type"))]
    sample_type: String,
    #[arg(long, default_value = "exr", value_parser = develop_format_choices(),
        help_heading = "Format", help = develop_format_help())]
    format: String,
    #[arg(long, value_parser = choices("prores-profile"),
        help_heading = "ProRes", help = help_with_default("prores-profile"))]
    prores_profile: Option<String>,
    #[arg(long, value_name = "RATE", value_parser = fps,
        help_heading = "ProRes", help = format!("{} A number such as 24 or 23.976, or a ratio such as 24000/1001; a clip keeps its own rate unless --ignore-clip-fps [default: 24]", help("fps")))]
    fps: Option<f64>,
    #[arg(
        long,
        help_heading = "ProRes",
        help = format!("{} This switch turns it off, writing every movie at --fps.", help("use-clip-fps"))
    )]
    ignore_clip_fps: bool,
    #[arg(long, value_parser = choices("colorspace"),
        help_heading = "Display-referred (ProRes, JPEG)", help = help_with_default("colorspace"))]
    colorspace: Option<String>,
    #[arg(long, value_name = "FILE", help_heading = "Display-referred (ProRes, JPEG)", help = help("lut"))]
    lut: Option<PathBuf>,
    #[arg(long, value_parser = choices("lut-output"),
        help_heading = "ProRes", help = help_with_default("lut-output"))]
    lut_output: Option<String>,
    #[arg(long, value_name = "1-100", value_parser = clap::value_parser!(u8).range(1..=100),
        help_heading = "JPEG", help = help_with_default("jpeg-quality"))]
    jpeg_quality: Option<u8>,
    #[arg(long, value_parser = choices("jpeg-subsampling"),
        help_heading = "JPEG", help = help_with_default("jpeg-subsampling"))]
    jpeg_subsampling: Option<String>,
    #[arg(long, help_heading = "JPEG", help = help("jpeg-progressive"))]
    jpeg_progressive: bool,
    #[arg(long, help_heading = "JPEG", help = help("jpeg-optimize-huffman"))]
    jpeg_optimize_huffman: bool,
    #[arg(long, default_value = "auto", value_parser = choices("backend"),
        help_heading = "Performance", help = help("backend"))]
    backend: String,
    #[arg(short = 'p', long, default_value_t = 4, help_heading = "Performance", help = help("parallel"))]
    parallel: usize,
    #[arg(long, help_heading = "Performance", help = help("threads"))]
    threads: Option<usize>,
    #[arg(long, default_value = "auto", value_parser = units::memory_policy,
        help_heading = "Performance", help = format!("{} Sizes look like 2G.", help("memory-limit")))]
    memory_limit: vkraw_core::memory::MemoryPolicy,
    #[arg(long, value_parser = units::memory_policy, conflicts_with = "cfa",
        help_heading = "Performance",
        help = format!("{} Same units as --memory-limit.", help("gpu-memory-limit")))]
    gpu_memory_limit: Option<vkraw_core::memory::MemoryPolicy>,
    #[arg(
        long,
        help_heading = "Performance",
        help = "Print each frame's processing steps: where each ran (GPU, GPU tiles or CPU), its wall time, and why it fell back"
    )]
    trace: bool,
}
/// A shared setting description; each processing option's help starts with
/// its setting's help, so the command line and the GUI explain it alike.
fn descriptor(id: &str) -> &'static Descriptor {
    static DESCRIPTORS: std::sync::LazyLock<Vec<Descriptor>> =
        std::sync::LazyLock::new(|| schema::descriptors(&Registries::BUILTIN));
    DESCRIPTORS
        .iter()
        .find(|d| d.id == id)
        .unwrap_or_else(|| panic!("no setting {id}"))
}
fn help(id: &str) -> String {
    descriptor(id).help.clone()
}
/// Help for an option without a command-line default value.
fn help_with_default(id: &str) -> String {
    let d = descriptor(id);
    let default = match &d.default {
        Value::Integer(Some(n)) => n.to_string(),
        Value::Float(v) => v.to_string(),
        Value::Choice(c) => c.clone(),
        Value::Bool(b) => b.to_string(),
        other => format!("{other:?}"),
    };
    format!("{} [default: {default}]", d.help)
}
/// Root develop `--format` values: excludes `dng`, which is handled by the
/// dedicated `vkraw recompress` subcommand.
fn develop_format_choices() -> PossibleValuesParser {
    let Kind::Choice(choices) = &descriptor("format").kind else {
        panic!("format is not a choice")
    };
    PossibleValuesParser::new(choices.iter().filter(|c| c.id != "dng").map(|c| {
        let value = PossibleValue::new(&c.id);
        if c.help.is_empty() {
            value.help(&c.label)
        } else {
            value.help(format!("{}. {}", c.label, c.help))
        }
    }))
}
fn develop_format_help() -> String {
    format!(
        "{} On the command line, use `vkraw recompress` for DNG output.",
        help("format")
    )
}
/// A choice setting's values, with their shared labels and help.
fn choices(id: &str) -> PossibleValuesParser {
    let Kind::Choice(choices) = &descriptor(id).kind else {
        panic!("{id} is not a choice")
    };
    PossibleValuesParser::new(choices.iter().map(|c| {
        let value = PossibleValue::new(&c.id);
        match (c.label.eq_ignore_ascii_case(&c.id), c.help.is_empty()) {
            (true, true) => value,
            (true, false) => value.help(&c.help),
            (false, true) => value.help(&c.label),
            // "DWAA (lossy)" already says "Lossy".
            (false, false) if c.label.to_lowercase().contains(&c.help.to_lowercase()) => {
                value.help(&c.label)
            }
            (false, false) => value.help(format!("{}. {}", c.label, c.help)),
        }
    }))
}
fn cfa_help() -> String {
    let Kind::Choice(levels) = &descriptor("cfa-level").kind else {
        panic!("cfa-level is not a choice")
    };
    let mut help = format!(
        "{} Crop and orientation apply as usual. {} N:",
        help("mode"),
        help("cfa-level")
    );
    for level in levels {
        help.push_str(&format!("\n  {}  {}", level.id, level.help));
    }
    help + "\nN defaults to 2. Write --cfa=N when it comes before the inputs"
}
/// `-a` help: the registered algorithms and their settings.
fn algorithm_help() -> String {
    let mut help = format!(
        "{} Settings follow as NAME:key=value,... X-Trans frames run half size's X-Trans form when half is selected and otherwise DMOD's X-Trans form, which has no settings (no diag), with the configured lowpass. Algorithms: ",
        help("algorithm")
    );
    help.push_str(
        &algorithms::REGISTRY
            .iter()
            .map(|a| {
                let settings: Vec<String> = a
                    .settings()
                    .iter()
                    .map(|s| format!("{}={}", s.id, setting_default(s)))
                    .collect();
                let name = a.name().to_string();
                if settings.is_empty() {
                    name
                } else {
                    format!("{name} ({})", settings.join(", "))
                }
            })
            .collect::<Vec<_>>()
            .join(", "),
    );
    help
}
fn setting_default(setting: &vkraw_core::backend::Setting) -> String {
    match setting.kind {
        vkraw_core::backend::SettingKind::Bool => {
            if setting.default != 0. { "on" } else { "off" }.into()
        }
        vkraw_core::backend::SettingKind::Choice(options) => {
            options[setting.default as usize].into()
        }
        _ => setting.default.to_string(),
    }
}
/// A parsed `-a` specification: the algorithm and its setting values by id.
struct AlgorithmSpec {
    name: String,
    values: Vec<(&'static str, f64)>,
}
fn parse_algorithm_spec(spec: &str) -> std::result::Result<AlgorithmSpec, String> {
    let (name, rest) = spec.split_once(':').unwrap_or((spec, ""));
    let algorithm = algorithms::lookup(name).map_err(|_| {
        format!(
            "unknown demosaic algorithm '{name}'; choose one of {}",
            algorithms::REGISTRY
                .iter()
                .map(|a| a.name())
                .collect::<Vec<_>>()
                .join(", ")
        )
    })?;
    let mut values = Vec::new();
    for pair in rest.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (key, value) = pair
            .split_once('=')
            .ok_or_else(|| format!("algorithm setting '{pair}' must be key=value"))?;
        let setting = algorithm
            .settings()
            .iter()
            .find(|s| s.id == key.trim())
            .ok_or_else(|| {
                let known: Vec<_> = algorithm.settings().iter().map(|s| s.id).collect();
                if known.is_empty() {
                    format!("{name} has no settings")
                } else {
                    format!(
                        "{name} has no setting '{key}'; its settings are {}",
                        known.join(", ")
                    )
                }
            })?;
        let value = value.trim();
        let number = match setting.kind {
            vkraw_core::backend::SettingKind::Bool => match value {
                "1" | "on" | "true" | "yes" => 1.,
                "0" | "off" | "false" | "no" => 0.,
                _ => return Err(format!("{name}:{key} must be on or off, not '{value}'")),
            },
            vkraw_core::backend::SettingKind::Choice(options) => options
                .iter()
                .position(|o| *o == value)
                .map(|i| i as f64)
                .or_else(|| value.parse().ok())
                .ok_or_else(|| format!("{name}:{key} must be one of {}", options.join(", ")))?,
            _ => value
                .parse()
                .map_err(|_| format!("{name}:{key} must be a number, not '{value}'"))?,
        };
        setting.check(number).map_err(|e| format!("{e:#}"))?;
        values.push((setting.id, number));
    }
    Ok(AlgorithmSpec {
        name: name.into(),
        values,
    })
}
/// `--fps`: frames per second as a number or a ratio such as 24000/1001.
fn fps(text: &str) -> std::result::Result<f64, String> {
    let number = |t: &str| {
        t.trim()
            .parse::<f64>()
            .map_err(|_| format!("'{text}' is not a frame rate"))
    };
    let value = match text.split_once('/') {
        Some((n, d)) => number(n)? / number(d)?,
        None => number(text)?,
    };
    vkraw_core::prores::FrameRate::from_fps(value).map_err(|e| format!("{e:#}"))?;
    Ok(value)
}
/// `auto`, or a custom ratio such as 2 or 1.33; the range is checked when
/// settings resolve.
#[derive(Clone, Copy)]
enum StartFrameArg {
    Auto,
    Number(u64),
}
fn parse_start_frame(text: &str) -> std::result::Result<StartFrameArg, String> {
    if text.eq_ignore_ascii_case("auto") {
        return Ok(StartFrameArg::Auto);
    }
    let n: u64 = text
        .parse()
        .map_err(|_| format!("invalid start frame '{text}': expected a whole number or auto"))?;
    if n > u32::MAX as u64 {
        return Err(format!("start frame must be at most {}", u32::MAX));
    }
    Ok(StartFrameArg::Number(n))
}
fn pixel_aspect(text: &str) -> std::result::Result<PixelAspect, String> {
    if text.eq_ignore_ascii_case("auto") {
        return Ok(PixelAspect::Auto);
    }
    text.parse()
        .map(PixelAspect::Custom)
        .map_err(|_| format!("expected auto or a ratio such as 2 or 1.33, not '{text}'"))
}
/// A scale factor up to 4, or a long edge in pixels above it.
fn resize(text: &str) -> std::result::Result<Resize, String> {
    let value: f64 = text.parse().map_err(|_| {
        format!("expected a scale such as 0.5 or a long edge such as 1920, not '{text}'")
    })?;
    Resize::parse(value).map_err(|e| format!("{e:#}"))
}
fn resize_help() -> String {
    format!(
        "{} A number up to {} is a scale factor (0.5 halves both dimensions); a larger one is the long edge in pixels (1920).",
        help("resize"),
        Resize::MAX_SCALE
    )
}
fn pixel_aspect_help() -> String {
    format!(
        "{} A number such as 2 or 1.33 sets a custom ratio. [default: auto]",
        help("pixel-aspect")
    )
}
/// `metadata`, `off` or a number of stops; the range is checked when
/// settings resolve.
fn exposure(text: &str) -> std::result::Result<ClipExposure, String> {
    match text.to_ascii_lowercase().as_str() {
        "metadata" => Ok(ClipExposure::Metadata),
        "off" => Ok(ClipExposure::Off),
        _ => text.parse().map(ClipExposure::Custom).map_err(|_| {
            format!("expected metadata, off or stops such as 1.5 or -2, not '{text}'")
        }),
    }
}
fn exposure_help() -> String {
    format!(
        "{} Stops (-6 to 6) set the same exposure for every input; off applies none. [default: metadata]",
        help("clip-exposure")
    )
}
fn algorithm_spec(spec: &str) -> std::result::Result<String, String> {
    parse_algorithm_spec(spec).map(|_| spec.to_string())
}
/// The shared application settings these arguments request, stored through
/// the same descriptors the GUI edits; [`Settings::resolve`] validates them.
fn settings(c: &Cli) -> Result<Settings> {
    let spec = parse_algorithm_spec(&c.algorithm).map_err(anyhow::Error::msg)?;
    let choice = |id: &str| Value::Choice(id.into());
    let mut values = vec![
        ("hot-pixels", Value::Bool(c.hot_pixels)),
        (
            "hot-pixel-color-difference",
            Value::Bool(c.hot_pixel_color_difference),
        ),
        (
            "hot-pixel-threshold",
            Value::Float(widen(c.hot_pixel_threshold)),
        ),
        (
            "lateral-ca",
            choice(c.lateral_ca.as_deref().unwrap_or("off")),
        ),
        ("axial-ca", Value::Bool(c.axial_ca)),
        ("axial-ca-radius", Value::Float(widen(c.axial_ca_radius))),
        ("axial-ca-mode", choice(&c.axial_ca_mode)),
        ("axial-ca-sharp-gate", Value::Bool(c.axial_ca_sharp_gate)),
        ("mode", Value::Bool(c.cfa.is_some())),
        ("decoder-downscale", choice(&c.decoder_downscale)),
        ("algorithm", choice(&spec.name)),
        ("lowpass", Value::Bool(c.lowpass)),
        ("sharpen", Value::Float(c.sharpen)),
        ("demosaic-transfer", choice(&c.demosaic_transfer)),
        ("highlight", choice(&c.highlight)),
        ("crop", choice(&c.crop)),
        ("ignore-orientation", Value::Bool(c.ignore_orientation)),
        (
            "cfa-layout",
            choice(c.cfa_layout.map_or("source", BayerPattern::name)),
        ),
        ("cfa-clip-normalize", Value::Bool(c.cfa_clip_normalize)),
        ("sample-type", choice(&c.sample_type)),
        ("compression", choice(&c.compression)),
        ("dwa-level", Value::Float(widen(c.dwa_level))),
        ("lj2k-quality", Value::Float(widen(c.lj2k_quality))),
        ("existing", Value::Bool(c.overwrite)),
        ("format", choice(&c.format)),
        ("backend", choice(&c.backend)),
        ("parallel", Value::Integer(Some(c.parallel as u64))),
        ("threads", Value::Integer(c.threads.map(|n| n as u64))),
        (
            "memory-limit",
            Value::Size(match c.memory_limit {
                vkraw_core::memory::MemoryPolicy::Auto => None,
                vkraw_core::memory::MemoryPolicy::Fixed(n) => Some(n as u64),
            }),
        ),
        (
            "gpu-memory-limit",
            Value::Gpu(match c.gpu_memory_limit {
                None => app::GpuMemory::Default,
                Some(vkraw_core::memory::MemoryPolicy::Auto) => app::GpuMemory::Auto,
                Some(vkraw_core::memory::MemoryPolicy::Fixed(n)) => app::GpuMemory::Fixed(n as u64),
            }),
        ),
    ];
    if let Some(model) = &c.lateral_ca_model {
        let text = match model.strip_prefix('@') {
            Some(path) => std::fs::read_to_string(path)
                .with_context(|| format!("read lateral CA model {path}"))?,
            None => model.clone(),
        };
        let solve: vkraw_core::lateral_ca::Solve =
            text.trim().parse().context("--lateral-ca-model")?;
        values.push(("lateral-ca-model", Value::Floats(solve.numbers().to_vec())));
    }
    if let Some(mode) = c.cfa {
        values.push(("cfa-level", choice(&mode.number().to_string())));
    }
    if let Some(template) = &c.sequence_name {
        values.push(("sequence-name", Value::Text(template.clone())));
    }
    if let Some(start) = c.start_frame {
        let value = match start {
            StartFrameArg::Auto => None,
            StartFrameArg::Number(n) => Some(n),
        };
        values.push(("start-frame", Value::Integer(value)));
    }
    if let Some(PixelAspect::Custom(ratio)) = c.pixel_aspect {
        values.extend([
            ("pixel-aspect", choice("custom")),
            ("pixel-aspect-ratio", Value::Float(ratio)),
        ]);
    }
    if let Some(ratio) = c.crop_aspect {
        values.extend([
            ("crop-aspect", Value::Bool(true)),
            ("crop-aspect-ratio", Value::Float(ratio)),
        ]);
    }
    if c.square_pixels {
        values.push(("square-pixels", Value::Bool(true)));
    }
    if c.ignore_capture_time {
        values.push(("capture-time", Value::Bool(false)));
    }
    match c.resize {
        None | Some(Resize::Native) => {}
        Some(Resize::Scale(s)) => values.extend([
            ("resize", Value::Bool(true)),
            ("resize-method", choice("scale")),
            ("resize-scale", Value::Float(s)),
        ]),
        Some(Resize::LongEdge(l)) => values.extend([
            ("resize", Value::Bool(true)),
            ("resize-method", choice("long-edge")),
            ("resize-long-edge", Value::Integer(Some(l as u64))),
        ]),
    }
    if let Some(filter) = &c.resize_filter {
        values.push(("resize-filter", choice(filter)));
    }
    match c.exposure {
        None => {}
        Some(ClipExposure::Metadata) => values.push(("clip-exposure", choice("metadata"))),
        Some(ClipExposure::Off) => values.push(("clip-exposure", choice("off"))),
        Some(ClipExposure::Custom(stops)) => values.extend([
            ("clip-exposure", choice("custom")),
            ("clip-exposure-ev", Value::Float(stops)),
        ]),
    }
    match white_balance::with_tint(c.white_balance.clone().unwrap_or_default(), c.tint)? {
        WhiteBalance::AsShot => {}
        WhiteBalance::None => values.push(("white-balance", choice("none"))),
        WhiteBalance::Gains(gains) => values.extend([
            ("white-balance", choice("gains")),
            ("wb-gains", Value::Floats(gains.to_vec())),
        ]),
        WhiteBalance::Temperature { kelvin, tint } => values.extend([
            ("white-balance", choice("kelvin")),
            ("wb-kelvin", Value::Float(kelvin)),
            ("wb-tint", Value::Float(tint)),
        ]),
    }
    values.extend(gamut_values(&c.gamut)?);
    let movie = [
        ("prores-profile", c.prores_profile.as_deref().map(choice)),
        ("fps", c.fps.map(Value::Float)),
        (
            "use-clip-fps",
            c.ignore_clip_fps.then_some(Value::Bool(false)),
        ),
        ("colorspace", c.colorspace.as_deref().map(choice)),
        ("lut", c.lut.clone().map(|p| Value::Path(Some(p)))),
        ("apply-lut", c.lut.is_some().then_some(Value::Bool(true))),
        (
            "lut-shaper",
            c.lut
                .is_some()
                .then(|| c.colorspace.as_deref().map(choice))
                .flatten(),
        ),
        ("lut-output", c.lut_output.as_deref().map(choice)),
        (
            "jpeg-quality",
            c.jpeg_quality.map(|q| Value::Integer(Some(q.into()))),
        ),
        (
            "jpeg-subsampling",
            c.jpeg_subsampling.as_deref().map(choice),
        ),
        (
            "jpeg-progressive",
            c.jpeg_progressive.then_some(Value::Bool(true)),
        ),
        (
            "jpeg-optimize-huffman",
            c.jpeg_optimize_huffman.then_some(Value::Bool(true)),
        ),
    ];
    let movie_given: Vec<_> = movie
        .iter()
        .filter(|(_, v)| v.is_some())
        .map(|(id, _)| *id)
        .collect();
    values.extend(movie.into_iter().filter_map(|(id, v)| Some((id, v?))));
    let rhi = [
        (
            "highlight.rhi.iterations",
            c.rhi_iterations.map(|n| Value::Integer(Some(n))),
        ),
        ("highlight.rhi.tolerance", c.rhi_tolerance.map(Value::Float)),
        (
            "highlight.rhi.color-spread",
            c.rhi_color_spread.map(Value::Float),
        ),
        ("highlight.rhi.threshold", c.rhi_threshold.map(Value::Float)),
        (
            "highlight.rhi.neutralize",
            c.rhi_neutralize.map(Value::Float),
        ),
        (
            "highlight.rhi.prevent-descent",
            c.rhi_prevent_descent.map(Value::Bool),
        ),
        (
            "highlight.rhi.extrapolate",
            c.rhi_extrapolate.map(Value::Float),
        ),
    ];
    let rhi_given = rhi.iter().any(|(_, v)| v.is_some());
    values.extend(rhi.into_iter().filter_map(|(id, v)| Some((id, v?))));
    ensure!(
        !c.format.eq_ignore_ascii_case("dng"),
        "DNG recompression uses `vkraw recompress`"
    );
    let mut settings = Settings::default();
    for (id, value) in values {
        settings
            .set(&Registries::BUILTIN, id, value)
            .map_err(anyhow::Error::msg)?;
    }
    for (id, value) in spec.values {
        settings.set_algorithm_value(&spec.name, id, value);
    }
    ensure!(
        c.gamut == "native" || !settings.display_referred(),
        "--gamut does not apply to display-referred output; choose --colorspace"
    );
    reject_inactive(
        &settings,
        [
            (
                c.white_balance.is_some(),
                "white-balance",
                "--white-balance requires --cfa 3 or 4",
            ),
            (
                c.exposure.is_some(),
                "clip-exposure",
                "--exposure does not apply to CFA export, which stays sensor-referred",
            ),
            (c.gamut != "native", "gamut", "--gamut requires --cfa 4"),
            (
                c.cfa_clip_normalize,
                "cfa-clip-normalize",
                "--cfa-clip-normalize requires --cfa 2 or above",
            ),
            (
                c.gpu_memory_limit.is_some(),
                "gpu-memory-limit",
                "--gpu-memory-limit requires auto or gpu backend",
            ),
            (
                rhi_given,
                "highlight.rhi.iterations",
                "rhi settings require --highlight rhi",
            ),
            (
                c.crop_aspect.is_some(),
                "crop-aspect",
                "--crop-aspect does not apply to CFA export",
            ),
            (
                c.square_pixels,
                "square-pixels",
                "--square-pixels does not apply to CFA export",
            ),
            (
                c.resize.is_some(),
                "resize",
                "--resize does not apply to CFA export",
            ),
            (
                c.resize_filter.is_some(),
                "resize-filter",
                "--resize-filter requires --resize or --square-pixels",
            ),
        ],
    )?;
    for id in movie_given {
        if matches!(id, "apply-lut" | "lut-shaper") {
            continue;
        }
        // The frame rate also drives playback in the GUI, and a LUT can
        // preview in any format there, but on the command line they only
        // apply to their export formats.
        let applies = match id {
            "fps" | "use-clip-fps" => settings.movie(),
            "colorspace" | "lut" => settings.display_referred(),
            _ => settings.inactive(id).is_none(),
        };
        let requires = match id {
            "colorspace" | "lut" => "--format prores or jpeg",
            "lut-output" => "--format prores and --lut",
            id if id.starts_with("jpeg-") => "--format jpeg",
            _ => "--format prores",
        };
        ensure!(
            applies,
            "--{} requires {requires}",
            if id == "use-clip-fps" {
                "ignore-clip-fps"
            } else {
                id
            },
        );
    }
    Ok(settings)
}
/// The command line rejects these options, when given, where they do not
/// apply; the GUI shows them inactive. Whether they apply is the shared
/// [`Settings::inactive`] rule.
fn reject_inactive<'a>(
    settings: &Settings,
    options: impl IntoIterator<Item = (bool, &'a str, &'a str)>,
) -> Result<()> {
    for (given, id, message) in options {
        ensure!(!given || settings.inactive(id).is_none(), "{message}");
    }
    Ok(())
}
/// `-g`: a named, eight-chromaticity or nine-value matrix gamut. The values
/// are validated when the settings resolve.
fn gamut_values(spec: &str) -> Result<Vec<(&'static str, Value)>> {
    let spec = spec.trim();
    if spec == "native" {
        return Ok(Vec::new());
    }
    let mode = |id: &str| ("gamut", Value::Choice(id.into()));
    if Gamut::BUILTIN_NAMES.contains(&spec) {
        return Ok(vec![mode(spec)]);
    }
    let values = schema::parse_list(spec, 8)
        .or_else(|_| schema::parse_list(spec, 9))
        .map_err(|_| {
            anyhow::anyhow!(
                "gamut must be a built-in name, 8 xy values, or 9 row-major RGB-to-XYZ values"
            )
        })?;
    Ok(if values.len() == 8 {
        vec![
            mode("primaries"),
            ("gamut-primaries", Value::Floats(values)),
        ]
    } else {
        vec![mode("matrix"), ("gamut-matrix", Value::Floats(values))]
    })
}
fn convert(c: Cli) -> Result<()> {
    let requested = settings(&c)?;
    let effective = requested.resolve(&Registries::BUILTIN).map_err(|issues| {
        anyhow::anyhow!(
            "{}",
            issues
                .iter()
                .map(|i| i.message.as_str())
                .collect::<Vec<_>>()
                .join("; ")
        )
    })?;
    let mut paths = discovery::discover(&c.paths)?;
    if let Some(movie) = &effective.movie {
        ensure!(
            !c.no_sequences,
            "--format prores makes one movie per image sequence; it cannot be used with --no-sequences"
        );
        return convert_movies(&c, &effective, movie, &paths, requested.existing);
    }
    // Clips are sequences even with --no-sequences.
    let sequences = sequence::detect(
        paths
            .iter()
            .enumerate()
            .filter(|(_, input)| !c.no_sequences || input.source.index.is_some())
            .map(|(id, input)| (id, input.located.as_path(), input.source.index)),
    );
    if !sequences.is_empty() {
        let members: usize = sequences.iter().map(|s| s.members.len()).sum();
        eprintln!(
            "Detected {} image sequence(s), {members} frames, named {}",
            sequences.len(),
            requested.sequence_name
        );
    }
    sequence_name::apply(
        &mut paths,
        &effective.naming,
        &sequence_name::groups(&sequences, Some),
    )?;
    let (jobs, skipped) = output::jobs(&paths, c.output.as_deref(), requested.existing)?;
    let options = effective.export_develop(
        sequences
            .iter()
            .map(|s| s.members.iter().map(|m| paths[m.id].source.clone())),
    );
    let settings = effective.exr.clone();
    // A JPEG export reads its LUT once, before anything runs.
    let jpeg = match &effective.jpeg {
        Some(jpeg) => Some((
            &jpeg.settings,
            std::sync::Arc::new(jpeg.display.transform()?),
        )),
        None => None,
    };
    let schedule = effective.schedule(Default::default());
    let cancellation = schedule.cancellation.clone();
    ctrlc::set_handler(move || cancellation.store(true, Ordering::Relaxed))?;
    let backend = vkraw_app::backend::build(effective.backend)?;
    if let Some(reason) = &backend.fallback {
        eprintln!("{reason}; using CPU");
    }
    if let Some(adapter) = &backend.adapter {
        eprintln!("{} adapter: {adapter}", vkraw_app::backend::gpu_api());
    }
    let backend = backend.compute;
    vkraw_app::clip_solves::presolve_sequences(
        &options,
        sequences
            .iter()
            .filter_map(|s| Some(&paths[s.members.first()?.id].source)),
    );
    if let Some(limit) = c.gpu_memory_limit {
        eprintln!("GPU memory policy: {limit:?}");
    }
    eprintln!(
        "{} frames, {skipped} skipped; {}, {} threads, {} budget, {} in flight; encoder blocks {}",
        jobs.len(),
        backend.name(),
        schedule.threads,
        units::describe(schedule.memory_limit),
        schedule.max_inflight,
        settings
            .parallel_blocks
            .map_or_else(|| "auto".into(), |n| n.to_string())
    );
    let mut reported = std::collections::HashSet::new();
    let mut on_frame = |frame: &scheduling::FrameReport| print_frame(frame, &mut reported, c.trace);
    let report = match &jpeg {
        Some((jpeg, transform)) => vkraw_core::jpeg::run(
            &jobs,
            &options,
            jpeg,
            transform,
            settings.overwrite,
            &schedule,
            backend.as_ref(),
            None,
            |event| {
                if let scheduling::Event::Frame(frame) = event {
                    on_frame(frame)
                }
            },
        ),
        None => scheduling::run_with_progress(
            &jobs,
            &options,
            &settings,
            &schedule,
            backend.as_ref(),
            on_frame,
        ),
    }?;
    let failures = report
        .frames
        .iter()
        .filter(|frame| frame.result.is_err())
        .count();
    eprintln!("{}", batch_summary(&report, skipped, schedule.memory_limit));
    #[cfg(target_os = "linux")]
    if let Some(peak) = peak_process_ram() {
        eprintln!(
            "Peak process RAM: {} (RSS; excludes GPU)",
            units::describe(peak)
        );
    }
    ensure!(
        failures == 0 && !schedule.cancellation.load(Ordering::Relaxed),
        "batch failed ({failures} frame errors)"
    );
    Ok(())
}
/// `--format prores`: one movie per detected sequence, one after another.
fn convert_movies(
    c: &Cli,
    effective: &app::Effective,
    options: &app::MovieOptions,
    paths: &[discovery::DiscoveredInput],
    existing: app::Existing,
) -> Result<()> {
    let directory = match &c.output {
        Some(output) => {
            ensure!(
                !output.is_file() && output.extension().is_none_or(|e| e != "mov"),
                "with --format prores, -o is a directory for one movie per sequence"
            );
            output.clone()
        }
        None => std::env::current_dir()?,
    };
    let plan = vkraw_app::movie::plan(paths, &directory, existing)?;
    ensure!(
        !plan.movies.is_empty(),
        "--format prores makes movies of image sequences, and none of the {} input(s) belongs to one",
        paths.len()
    );
    if !plan.standalone.is_empty() {
        eprintln!(
            "Skipping {} input(s) outside any image sequence: {}",
            plan.standalone.len(),
            plan.standalone
                .iter()
                .map(|&i| paths[i].source.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    plan.create_directories()?;
    let transform = std::sync::Arc::new(options.display.transform()?);
    let schedule = effective.schedule(Default::default());
    let cancellation = schedule.cancellation.clone();
    ctrlc::set_handler(move || cancellation.store(true, Ordering::Relaxed))?;
    let backend = vkraw_app::backend::build(effective.backend)?;
    if let Some(reason) = &backend.fallback {
        eprintln!("{reason}; using CPU");
    }
    if let Some(adapter) = &backend.adapter {
        eprintln!("{} adapter: {adapter}", vkraw_app::backend::gpu_api());
    }
    let backend = backend.compute;
    let develop = effective.export_develop(
        plan.movies
            .iter()
            .map(|m| m.members.iter().map(|&i| paths[i].source.clone())),
    );
    vkraw_app::clip_solves::presolve_sequences(
        &develop,
        plan.movies
            .iter()
            .filter(|m| m.action == output::Action::Write)
            .filter_map(|m| Some(&paths[*m.members.first()?].source)),
    );
    let mut failures = 0;
    for movie in &plan.movies {
        let settings = &vkraw_core::prores::encode::Settings {
            rate: options.rate_of(movie.rate),
            ..options.settings
        };
        if movie.action == output::Action::Skip {
            eprintln!("Skipping existing {}", movie.output.display());
            continue;
        }
        if schedule.cancellation.load(Ordering::Relaxed) {
            break;
        }
        eprintln!(
            "{}: {} frames ({} in sequence), {} at {}/{} fps, {}{}",
            movie.output.display(),
            movie.frames,
            movie.members.len(),
            settings.profile.label(),
            settings.rate.numerator(),
            settings.rate.denominator(),
            options.display.colorspace.label,
            options
                .display
                .lut
                .as_ref()
                .map_or(String::new(), |l| format!(" through {}", l.display()))
        );
        let jobs: Vec<_> = movie
            .members
            .iter()
            .map(|&i| scheduling::Job {
                input: paths[i].source.clone(),
                output: movie.output.clone(),
            })
            .collect();
        let mut reported = std::collections::HashSet::new();
        let report = vkraw_core::prores::movie::run(
            &vkraw_core::prores::movie::Movie {
                jobs: &jobs,
                slots: &movie.slots,
                frames: movie.frames,
                output: &movie.output,
                overwrite: existing == app::Existing::Replace,
            },
            &develop,
            settings,
            &transform,
            &schedule,
            backend.as_ref(),
            None,
            |event| {
                if let scheduling::Event::Frame(frame) = event {
                    print_frame(frame, &mut reported, c.trace)
                }
            },
        );
        match report {
            Ok(report) => {
                failures += report
                    .batch
                    .frames
                    .iter()
                    .filter(|f| f.result.is_err())
                    .count();
                eprintln!("{}", batch_summary(&report.batch, 0, schedule.memory_limit));
                if !report.black.is_empty() {
                    eprintln!(
                        "{} of {} frame(s) are black (numbering gaps or failed frames)",
                        report.black.len(),
                        movie.frames
                    );
                }
            }
            Err(e) => {
                failures += movie.members.len();
                eprintln!("{}: {e:#}", movie.output.display());
            }
        }
    }
    ensure!(
        failures == 0 && !schedule.cancellation.load(Ordering::Relaxed),
        "batch failed ({failures} frame errors)"
    );
    Ok(())
}
#[cfg(target_os = "linux")]
fn peak_process_ram() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let value = status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?;
    value
        .split_whitespace()
        .next()?
        .parse::<usize>()
        .ok()?
        .checked_mul(1024)
}
/// Stage averages measure work per encoded frame. Wall average measures batch
/// throughput (including failures), so overlapping stages do not inflate it.
fn batch_summary(report: &scheduling::BatchReport, skipped: usize, budget: usize) -> String {
    use std::fmt::Write;
    let completed: Vec<_> = report
        .frames
        .iter()
        .filter_map(|f| f.result.as_ref().ok())
        .collect();
    let failures = report.frames.len() - completed.len();
    let mut text = format!(
        "\nEncoding completed: {} frames; {failures} failed; {skipped} skipped\nElapsed: {}",
        completed.len(),
        format_duration(report.elapsed)
    );
    if !completed.is_empty() {
        let n = completed.len() as f64;
        let total: Duration = completed
            .iter()
            .map(|t| t.decode + t.demosaic + t.highlight.unwrap_or_default() + t.color + t.encode)
            .sum();
        let encode: Duration = completed.iter().map(|t| t.encode).sum();
        let _ = write!(
            text,
            " | wall time / encoded frame: {}\nAverage frame processing: {} | encode: {}",
            format_duration(Duration::from_secs_f64(report.elapsed.as_secs_f64() / n)),
            format_duration(Duration::from_secs_f64(total.as_secs_f64() / n)),
            format_duration(Duration::from_secs_f64(encode.as_secs_f64() / n))
        );
        let highlights: Vec<_> = completed.iter().filter_map(|t| t.highlight).collect();
        if !highlights.is_empty() {
            let sum: Duration = highlights.iter().copied().sum();
            let _ = write!(
                text,
                " | highlights: {}",
                format_duration(Duration::from_secs_f64(
                    sum.as_secs_f64() / highlights.len() as f64
                ))
            );
        }
    }
    let _ = write!(
        text,
        "\nMemory reservation: peak {} / {} budget; peak {} frames in flight",
        units::describe(report.peak_reserved_bytes),
        units::describe(budget),
        report.peak_inflight
    );
    if failures > 0 {
        text.push_str("\nFailed inputs:");
        for frame in &report.frames {
            if let Err(error) = &frame.result {
                let _ = write!(text, "\n  {}\n    {error:#}", frame.job.input);
            }
        }
    }
    text
}
fn cfa_layout(s: &str) -> Result<BayerPattern, String> {
    app::parse_cfa_layout(s).ok_or_else(|| format!("expected RGGB, GRBG, GBRG or BGGR, got '{s}'"))
}
fn cfa_mode(s: &str) -> Result<CfaMode, String> {
    s.parse()
        .ok()
        .and_then(CfaMode::from_number)
        .ok_or_else(|| format!("expected 1-4, got '{s}'; use --cfa=N before inputs"))
}
fn format_duration(duration: Duration) -> String {
    if duration < Duration::from_secs(1) {
        format!("{:.3}ms", duration.as_secs_f64() * 1000.)
    } else {
        format!("{:.3}s", duration.as_secs_f64())
    }
}
/// Print a completed frame, and its steps when `trace` is on. A warning
/// already `reported` in this run is not repeated, so one about the batch's
/// settings appears once.
fn print_frame(
    frame: &scheduling::FrameReport,
    reported: &mut std::collections::HashSet<String>,
    trace: bool,
) {
    if let Ok(t) = &frame.result {
        for warning in &t.warnings {
            if reported.insert(warning.clone()) {
                eprintln!("warning: {}: {warning}", frame.job.input);
            }
        }
    }
    match &frame.result {
        Ok(t) => eprintln!(
            "{} -> {}\n\tdecode: {} | demosaic: {} | highlights: {} | encode: {} | total: {}",
            frame.job.input,
            frame.job.output.display(),
            format_duration(t.decode),
            format_duration(t.demosaic),
            t.highlight
                .map(format_duration)
                .unwrap_or_else(|| "fused/bypass".into()),
            format_duration(t.encode),
            format_duration(
                t.decode + t.demosaic + t.highlight.unwrap_or_default() + t.color + t.encode
            )
        ),
        Err(e) => eprintln!("warning: {}: {e:#}", frame.job.input),
    }
    if let (true, Ok(t)) = (trace, &frame.result) {
        eprint!("{}", trace_table(&t.trace));
    }
}
/// One line per step: name, where it ran, wall time, what the GPU measured
/// and note, in columns.
fn trace_table(trace: &vkraw_core::trace::Trace) -> String {
    let rows: Vec<[String; 5]> =
        std::iter::once(["step", "ran", "time", "GPU", "note"].map(String::from))
            .chain(trace.steps.iter().map(|step| {
                [
                    step.name.into(),
                    step.ran.label().into(),
                    format_duration(step.time),
                    step.gpu.as_ref().map(gpu_detail).unwrap_or_default(),
                    step.note.clone().unwrap_or_default(),
                ]
            }))
            .collect();
    let width = |column: usize| rows.iter().map(|r| r[column].len()).max().unwrap_or(0);
    let widths = [width(0), width(1), width(2), width(3)];
    rows.iter()
        .map(|[name, ran, time, gpu, note]| {
            let line = format!(
                "\t{name:<0$}  {ran:<1$}  {time:>2$}  {gpu:<3$}  {note}",
                widths[0], widths[1], widths[2], widths[3]
            );
            format!("{}\n", line.trim_end())
        })
        .collect()
}
/// A step's GPU detail in one cell: uploaded or claimed bytes, the waits
/// and the copy, and the GPU's time when it was measured.
fn gpu_detail(detail: &vkraw_core::trace::GpuDetail) -> String {
    let mib = |bytes: u64| format!("{:.1} MiB", bytes as f64 / 1024f64.powi(2));
    let mut parts = Vec::new();
    if detail.uploaded > 0 {
        parts.push(format!(
            "up {} {}",
            mib(detail.uploaded),
            format_duration(detail.upload)
        ));
    }
    if detail.claimed > 0 {
        parts.push(format!("claimed {}", mib(detail.claimed)));
    }
    parts.push(format!("wait {}", format_duration(detail.wait)));
    parts.push(format!("copy {}", format_duration(detail.copy)));
    parts.push(format!("lock {}", format_duration(detail.lock_wait)));
    if let Some(execution) = detail.execution {
        parts.push(format!("exec {}", format_duration(execution)));
    }
    parts.join(", ")
}
// Accept unquoted numeric lists without consuming a following positional input
// after a named gamut. Quoted/comma-separated definitions are already one value.
fn normalized_cli_args(
    args: impl IntoIterator<Item = std::ffi::OsString>,
) -> Vec<std::ffi::OsString> {
    let mut args = args.into_iter().peekable();
    let mut out = Vec::new();
    while let Some(arg) = args.next() {
        if arg == "--" {
            out.push(arg);
            out.extend(args);
            break;
        }
        if (arg == "--gamut" || arg == "-g")
            && args
                .peek()
                .is_some_and(|v| v.to_str().is_some_and(|v| v.parse::<f64>().is_ok()))
        {
            out.push(arg);
            let mut values = Vec::new();
            while values.len() < 9
                && args
                    .peek()
                    .is_some_and(|v| v.to_str().is_some_and(|v| v.parse::<f64>().is_ok()))
            {
                values.push(args.next().unwrap().to_string_lossy().into_owned());
            }
            out.push(values.join(" ").into());
        } else {
            out.push(arg);
        }
    }
    out
}
/// Retains freed frame-sized buffers for reuse instead of returning them
/// to the kernel, which re-faults them page by page (notably on macOS).
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
/// Print each input's solve, measured exactly as a develop with these
/// options would (the sensor stage: hot pixel repair when it is on, then the
/// measurement), as a line for --lateral-ca-model: one solve serves every
/// frame shot with the lens.
fn solve(cli: &Cli) -> Result<()> {
    let effective = settings(cli)?
        .resolve(&Registries::BUILTIN)
        .map_err(|issues| anyhow::anyhow!("{}", issues[0].message))?;
    let options = vkraw_core::develop::DevelopOptions {
        lateral_ca: Some(effective.develop.lateral_ca.unwrap_or_default()),
        lateral_ca_source: vkraw_core::lateral_ca::Source::Measure,
        ..effective.develop.clone()
    };
    for path in &cli.paths {
        let source = vkraw_core::source::FrameSource::from(path.as_path());
        let request = vkraw_core::raw::DecodeRequest {
            normalize: vkraw_core::raw::Normalize::Yes,
            orient: options.orient,
            samples: vkraw_core::raw::Samples::Mosaic,
        };
        let decoded = vkraw_core::source::decode(&source, request)
            .with_context(|| format!("decode {}", path.display()))?;
        let vkraw_core::raw::Decoded::Cfa(frame) = decoded else {
            eprintln!("{}: not a CFA mosaic", path.display());
            continue;
        };
        match vkraw_core::develop::solve_lateral_ca(frame, &options)? {
            Some(solve) => println!("{}: {solve}", path.display()),
            None => eprintln!(
                "{}: not a Bayer mosaic large enough to measure; X-Trans frames are measured \
                 after demosaicing and have no reusable solve",
                path.display()
            ),
        }
    }
    Ok(())
}

/// On Windows GUI-subsystem builds, attach to the parent process's console
/// (such as `vkraw.com` or an interactive terminal) before writing CLI output.
/// Redirected pipes are already valid standard handles and are left intact.
#[cfg(all(windows, not(debug_assertions), feature = "gui"))]
#[allow(unsafe_code)]
fn attach_parent_console() {
    const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
    unsafe extern "system" {
        fn AttachConsole(dw_process_id: u32) -> i32;
    }
    // SAFETY: AttachConsole is a standard Win32 API that accepts a process ID
    // or ATTACH_PARENT_PROCESS; failure (e.g. no parent console) is harmless.
    unsafe {
        let _ = AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

#[cfg(not(all(windows, not(debug_assertions), feature = "gui")))]
fn attach_parent_console() {}

fn run_gui_command(args: Vec<std::ffi::OsString>) -> std::process::ExitCode {
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        attach_parent_console();
    }
    #[cfg(feature = "gui")]
    {
        match vkraw_gui::run(args) {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(e) => {
                attach_parent_console();
                eprintln!("error: {e:#}");
                std::process::ExitCode::FAILURE
            }
        }
    }
    #[cfg(not(feature = "gui"))]
    {
        let _ = args;
        attach_parent_console();
        eprintln!("error: this build of vkraw was compiled without GUI support");
        std::process::ExitCode::FAILURE
    }
}

fn main() -> std::process::ExitCode {
    let raw_args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if raw_args.len() == 1 {
        #[cfg(feature = "gui")]
        if vkraw_gui::has_display() {
            return run_gui_command(Vec::new());
        }
        attach_parent_console();
        Cli::command().print_help().expect("write help");
        println!();
        return std::process::ExitCode::SUCCESS;
    }
    if raw_args.get(1).is_some_and(|arg| arg == "gui") {
        return run_gui_command(raw_args.into_iter().skip(2).collect());
    }
    attach_parent_console();
    if raw_args.get(1).is_some_and(|arg| arg == "recompress") {
        let mut sub_args = Vec::with_capacity(raw_args.len().saturating_sub(1));
        sub_args.push(std::ffi::OsString::from("vkraw recompress"));
        sub_args.extend(raw_args.into_iter().skip(2));
        return match recompress::run(sub_args) {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e:#}");
                std::process::ExitCode::FAILURE
            }
        };
    }
    let cli = Cli::parse_from(normalized_cli_args(raw_args));
    if cli.paths.is_empty() {
        Cli::command().print_help().expect("write help");
        return std::process::ExitCode::SUCCESS;
    }
    if cli.backend != "cpu" && cli.cfa.is_none() {
        vkraw_app::moltenvk::configure();
    }
    let result = if cli.lateral_ca_solve {
        solve(&cli)
    } else {
        convert(cli)
    };
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vkraw_core::{encoding::ExrCompression, highlight};
    /// Parse and resolve like [`convert`]; the error is the first message.
    fn resolve(args: &[&str]) -> std::result::Result<app::Effective, String> {
        let cli = Cli::try_parse_from(args).map_err(|e| e.to_string())?;
        settings(&cli)
            .map_err(|e| e.to_string())?
            .resolve(&Registries::BUILTIN)
            .map_err(|issues| issues[0].message.clone())
    }
    #[test]
    fn exposure_is_metadata_off_or_stops() {
        let exposure = |args: &[&str]| resolve(args).map(|e| e.develop.clip_exposure);
        assert_eq!(exposure(&["vkraw", "a.dng"]), Ok(ClipExposure::Metadata));
        for (text, expected) in [
            ("metadata", ClipExposure::Metadata),
            ("OFF", ClipExposure::Off),
            ("1.5", ClipExposure::Custom(1.5)),
            ("-2", ClipExposure::Custom(-2.)),
        ] {
            assert_eq!(
                exposure(&["vkraw", "a.dng", "--exposure", text]),
                Ok(expected),
                "{text}"
            );
        }
        let error = exposure(&["vkraw", "a.dng", "--exposure", "bright"]).unwrap_err();
        assert!(error.contains("expected metadata, off or stops"), "{error}");
        let error = exposure(&["vkraw", "a.dng", "--exposure=7"]).unwrap_err();
        assert!(error.contains("clip exposure must be"), "{error}");
        let error = exposure(&["vkraw", "a.dng", "--cfa", "2", "--exposure", "1"]).unwrap_err();
        assert!(
            error.contains("--exposure does not apply to CFA export"),
            "{error}"
        );
    }
    #[test]
    fn pixel_aspect_is_auto_or_a_custom_ratio() {
        let aspect = |args: &[&str]| resolve(args).map(|e| e.exr.pixel_aspect);
        assert_eq!(aspect(&["vkraw", "a.dng"]), Ok(PixelAspect::Auto));
        for auto in ["auto", "AUTO"] {
            assert_eq!(
                aspect(&["vkraw", "a.dng", "--pixel-aspect", auto]),
                Ok(PixelAspect::Auto)
            );
        }
        for (text, ratio) in [("2", 2.), ("1.33", 1.33), ("0.5", 0.5)] {
            assert_eq!(
                aspect(&["vkraw", "a.dng", "--pixel-aspect", text]),
                Ok(PixelAspect::Custom(ratio))
            );
        }
        let error = aspect(&["vkraw", "a.dng", "--pixel-aspect", "wide"]).unwrap_err();
        assert!(error.contains("expected auto or a ratio"), "{error}");
        for bad in ["0", "-2", "20", "NaN"] {
            let arg = format!("--pixel-aspect={bad}");
            let error = aspect(&["vkraw", "a.dng", &arg]).unwrap_err();
            assert!(
                error.contains("pixel aspect ratio must be"),
                "{bad}: {error}"
            );
        }
        // The same setting as the GUI's: a custom ratio reaches a movie's
        // settings too, where only the viewer uses it.
        assert_eq!(
            aspect(&[
                "vkraw",
                "a.dng",
                "--format",
                "prores",
                "--pixel-aspect",
                "2"
            ]),
            Ok(PixelAspect::Custom(2.))
        );
    }
    #[test]
    fn resize_is_a_scale_up_to_four_and_a_long_edge_above() {
        let framing = |args: &[&str]| resolve(args).map(|e| e.exr.framing);
        let resize =
            |value: &str| framing(&["vkraw", "a.dng", "--resize", value]).map(|f| f.resize);
        assert_eq!(resize("0.5"), Ok(Resize::Scale(0.5)));
        assert_eq!(resize("4"), Ok(Resize::Scale(4.)));
        assert_eq!(resize("1920"), Ok(Resize::LongEdge(1920)));
        for bad in ["0", "4.5", "wide"] {
            assert!(resize(bad).is_err(), "{bad}");
        }
        let f = framing(&[
            "vkraw",
            "a.dng",
            "--crop-aspect",
            "2.39",
            "--square-pixels",
            "--resize-filter",
            "blackman-harris",
        ])
        .unwrap();
        assert_eq!(f.crop_aspect, Some(2.39));
        assert!(f.square_pixels);
        assert_eq!(f.filter, vkraw_core::framing::Filter::BlackmanHarris);
        let error = framing(&["vkraw", "a.dng", "--resize-filter", "lanczos2"]).unwrap_err();
        assert!(error.contains("requires --resize"), "{error}");
        let error = framing(&["vkraw", "a.dng", "--cfa", "2", "--crop-aspect", "2"]).unwrap_err();
        assert!(error.contains("does not apply to CFA export"), "{error}");
    }
    #[test]
    fn sequence_detection_defaults_on_and_can_be_disabled() {
        assert!(
            !Cli::try_parse_from(["vkraw", "test.dng"])
                .unwrap()
                .no_sequences
        );
        assert!(
            Cli::try_parse_from(["vkraw", "--no-sequences", "test.dng"])
                .unwrap()
                .no_sequences
        );
    }
    #[test]
    fn hot_pixel_options_default_off_and_reject_invalid_thresholds() {
        let c = Cli::try_parse_from(["vkraw", "test.dng"]).unwrap();
        assert!(!c.hot_pixels);
        assert_eq!(c.hot_pixel_threshold, 0.02);
        let c = Cli::try_parse_from([
            "vkraw",
            "--hot-pixels",
            "--hot-pixel-threshold",
            "0.03",
            "test.dng",
        ])
        .unwrap();
        assert!(c.hot_pixels);
        assert_eq!(c.hot_pixel_threshold, 0.03);
        for v in ["-0.1", "NaN", "inf"] {
            assert!(
                resolve(&[
                    "vkraw",
                    "--hot-pixels",
                    "--hot-pixel-threshold",
                    v,
                    "test.dng"
                ])
                .is_err()
            );
        }
        assert!(
            Cli::try_parse_from(["vkraw", "--hot-pixel-threshold", "0.03", "test.dng"]).is_err()
        );
        let help = Cli::command().render_long_help().to_string();
        assert!(help.contains("older sensors with hot pixels"));
    }

    #[test]
    fn summary_reports_success_averages_failures_and_zero_success() {
        let job = scheduling::Job {
            input: vkraw_core::source::FrameSource::still("/fixtures/bad.raw"),
            output: "/outputs/bad.exr".into(),
        };
        let report = scheduling::BatchReport {
            frames: vec![
                scheduling::FrameReport {
                    index: 0,
                    job: job.clone(),
                    result: Ok(scheduling::Timings {
                        decode: Duration::from_secs(1),
                        encode: Duration::from_secs(2),
                        highlight: Some(Duration::from_millis(500)),
                        ..Default::default()
                    }),
                },
                scheduling::FrameReport {
                    index: 1,
                    job,
                    result: Err(anyhow::anyhow!("memory test error")),
                },
            ],
            elapsed: Duration::from_secs(4),
            peak_reserved_bytes: 1024 * 1024,
            peak_inflight: 2,
        };
        let text = batch_summary(&report, 3, 2 * 1024 * 1024);
        for expected in [
            "1 frames; 1 failed; 3 skipped",
            "wall time / encoded frame: 4.000s",
            "Average frame processing: 3.500s",
            "highlights: 500.000ms",
            "peak 1.0 MiB / 2.0 MiB",
            "/fixtures/bad.raw",
            "memory test error",
        ] {
            assert!(text.contains(expected), "{text}");
        }
        let report = scheduling::BatchReport {
            frames: Vec::new(),
            ..report
        };
        let text = batch_summary(&report, 0, 0);
        assert!(!text.contains("NaN") && !text.contains("Average frame"));
    }

    #[test]
    fn command_line_defaults_and_overrides_resolve_like_the_shared_settings() {
        let from_cli = resolve(&["vkraw", "frame.DNG"]).unwrap();
        let shared = Settings::default().resolve(&Registries::BUILTIN).unwrap();
        assert_eq!(from_cli.processing, shared.processing);
        assert_eq!(from_cli.export, shared.export);
        assert_eq!(from_cli.max_inflight, shared.max_inflight);
        assert_eq!(from_cli.threads, shared.threads);
        assert_eq!(from_cli.memory_policy, shared.memory_policy);
        assert_eq!(from_cli.backend, shared.backend);
        let scheduling = resolve(&[
            "vkraw",
            "frame.DNG",
            "--threads",
            "8",
            "--memory-limit",
            "1GiB",
            "--parallel",
            "12",
            "--gpu-memory-limit",
            "512MiB",
        ])
        .unwrap();
        assert_eq!(
            scheduling.memory_policy,
            vkraw_core::memory::MemoryPolicy::Fixed(1 << 30)
        );
        assert_eq!((scheduling.max_inflight, scheduling.threads), (12, 8));
        assert_eq!(
            scheduling.backend.gpu_memory,
            Some(vkraw_core::memory::MemoryPolicy::Fixed(512 << 20))
        );
        let explicit = Cli::try_parse_from(normalized_cli_args(
            [
                "vkraw",
                "--cfa=4",
                "-w",
                "2 1 1.5",
                "-g",
                "0.64",
                "0.33",
                "0.3",
                "0.6",
                "0.15",
                "0.06",
                "0.3127",
                "0.329",
                "--cfa-layout",
                "bggr",
                "--cfa-clip-normalize",
                "--compression",
                "dwaa",
                "--dwa-level",
                "20",
                "-O",
                "frame.DNG",
            ]
            .map(std::ffi::OsString::from),
        ))
        .unwrap();
        let resolved = settings(&explicit)
            .unwrap()
            .resolve(&Registries::BUILTIN)
            .unwrap();
        assert_eq!(resolved.develop.cfa, Some(CfaMode::Gamut));
        assert_eq!(resolved.develop.cfa_layout, Some(BayerPattern::Bggr));
        assert!(resolved.develop.cfa_clip_normalize && resolved.exr.overwrite);
        assert_eq!(resolved.develop.gamut.as_ref().unwrap().name, "custom");
        assert!(matches!(
            resolved.develop.white_balance,
            WhiteBalance::Gains([2., 1., 1.5])
        ));
        assert_eq!(resolved.exr.dwa_level, 20.);
    }
    #[test]
    fn every_processing_option_has_a_shared_descriptor() {
        let descriptors = schema::descriptors(&Registries::BUILTIN);
        for argument in Cli::command().get_arguments() {
            let name = argument.get_id().as_str();
            let descriptor = match name {
                // Command-line adapter concerns, not processing settings.
                "help" | "version" | "paths" | "output" | "no_sequences" | "lateral_ca_solve"
                | "trace" => {
                    continue;
                }
                "overwrite" => "existing",
                "tint" => "wb-tint",
                "exposure" => "clip-exposure",
                "ignore_clip_fps" => "use-clip-fps",
                "ignore_capture_time" => "capture-time",
                "cfa" => "cfa-level",
                "rhi_iterations" => "highlight.rhi.iterations",
                "rhi_tolerance" => "highlight.rhi.tolerance",
                "rhi_color_spread" => "highlight.rhi.color-spread",
                "rhi_threshold" => "highlight.rhi.threshold",
                "rhi_neutralize" => "highlight.rhi.neutralize",
                "rhi_prevent_descent" => "highlight.rhi.prevent-descent",
                "rhi_extrapolate" => "highlight.rhi.extrapolate",
                other => &other.replace('_', "-"),
            };
            let Some(shared) = descriptors.iter().find(|d| d.id == descriptor) else {
                panic!("{name} has no descriptor")
            };
            // Hidden options stay hidden in every front end, except the
            // lateral CA model: typed on the command line, never in the
            // GUI, which solves clips itself and copies a solve out as
            // this option.
            if !matches!(name, "cfa" | "overwrite" | "lateral_ca_model") {
                assert_eq!(argument.is_hide_set(), shared.hidden, "{name} visibility");
            }
            // Help is written once, in the shared descriptor.
            let help = argument.get_help().map(ToString::to_string);
            assert!(
                help.as_ref().is_some_and(|h| h.contains(&shared.help)),
                "{name} help {help:?} lacks {descriptor}'s"
            );
            if name == "cfa" {
                assert!(help.unwrap().contains(&super::help("mode")));
            }
        }
    }
    #[test]
    fn trace_table_lists_each_step_in_columns() {
        use vkraw_core::trace::{GpuDetail, Ran, Route, Trace};
        let mut trace = Trace::default();
        trace.cpu("decode", Duration::from_millis(12));
        trace.cache();
        trace.push(
            "demosaic + colour",
            Route {
                ran: Ran::GpuTiles,
                note: Some("whole frame out of GPU memory".into()),
                gpu: Some(GpuDetail {
                    uploaded: 3 << 20,
                    upload: Duration::from_millis(1),
                    wait: Duration::from_millis(2),
                    ..GpuDetail::default()
                }),
                ..Route::default()
            },
            Duration::from_millis(3),
        );
        assert_eq!(
            trace_table(&trace),
            "\tstep               ran            time  GPU                                                           note\n\
             \tdecode             cached     12.000ms\n\
             \tdemosaic + colour  GPU tiles   3.000ms  up 3.0 MiB 1.000ms, wait 2.000ms, copy 0.000ms, lock 0.000ms  whole frame out of GPU memory\n"
        );
    }
    #[test]
    fn duration_units_change_at_one_second() {
        assert_eq!(format_duration(Duration::ZERO), "0.000ms");
        assert_eq!(format_duration(Duration::from_micros(29_500)), "29.500ms");
        assert_eq!(format_duration(Duration::from_micros(999_999)), "999.999ms");
        assert_eq!(format_duration(Duration::from_secs(1)), "1.000s");
        assert_eq!(format_duration(Duration::from_millis(1250)), "1.250s");
    }
    #[test]
    fn help_lists_registered_choices_without_subcommands() {
        let mut command = Cli::command();
        assert_eq!(command.get_subcommands().count(), 0);
        let help = command.render_long_help().to_string();
        for name in algorithms::REGISTRY
            .iter()
            .map(|a| a.name())
            .chain(highlight::REGISTRY.iter().map(|h| h.name()))
            .chain(Gamut::BUILTIN_NAMES.iter().copied())
            .chain(ExrCompression::ALL.map(|c| c.name()))
        {
            assert!(help.contains(name), "missing choice {name}");
        }
        for name in Gamut::BUILTIN_NAMES {
            Gamut::builtin(name).unwrap();
        }
        for option in [
            "-a, --algorithm",
            "-c, --crop",
            "-w, --white-balance",
            "-g, --gamut",
            "-t, --tint",
        ] {
            assert!(help.contains(option), "missing option {option}");
        }
        // A removed value and a hidden option.
        for absent in ["as-shot", "--demosaic-transfer"] {
            assert!(!help.contains(absent), "help contains {absent}");
        }
        let hidden =
            Cli::try_parse_from(["vkraw", "frame.DNG", "--demosaic-transfer", "linear"]).unwrap();
        assert_eq!(hidden.demosaic_transfer, "linear");
        let error = Cli::try_parse_from(["vkraw"]).err().unwrap();
        assert!(error.to_string().contains("--algorithm"));
    }
    #[test]
    fn decoder_downscale_reaches_the_develop_options() {
        use vkraw_core::raw::{Level, Samples};
        let samples = |args: &[&str]| {
            let cli = Cli::try_parse_from([&["vkraw", "clip.mov"], args].concat()).unwrap();
            settings(&cli)
                .unwrap()
                .resolve(&Registries::BUILTIN)
                .unwrap()
                .develop
                .samples
        };
        assert_eq!(samples(&[]), Samples::Mosaic);
        assert_eq!(samples(&["--decoder-downscale", "full"]), Samples::Mosaic);
        assert_eq!(
            samples(&["--decoder-downscale", "2"]),
            Samples::Downscaled(Level::Two)
        );
        for bad in ["quarter", "4", "0"] {
            assert!(
                Cli::try_parse_from(["vkraw", "clip.mov", "--decoder-downscale", bad]).is_err(),
                "{bad}"
            );
        }
        assert!(
            Cli::try_parse_from(["vkraw", "clip.mov", "--decoder-downscale", "1", "--cfa"])
                .is_err()
        );
    }
    #[test]
    fn algorithm_specs_and_the_post_filter_parse_and_validate() {
        assert!(Cli::try_parse_from(["vkraw", "frame.DNG", "--algorithm", "invalid"]).is_err());
        for bad in [
            "dmod:diag",
            "dmod:diag=2",
            "dmod:blur=1",
            "dwi:diag=0",
            "dmod:diag=maybe",
            "dmodx",
        ] {
            assert!(
                Cli::try_parse_from(["vkraw", "frame.DNG", "-a", bad]).is_err(),
                "{bad}"
            );
        }
        for bad in ["-0.1", "1.5", "x"] {
            assert!(resolve(&["vkraw", "frame.DNG", "--sharpen", bad]).is_err());
        }
        let spec = Cli::try_parse_from([
            "vkraw",
            "frame.DNG",
            "-a",
            "dmod:diag=off",
            "--sharpen",
            "0.5",
            "--lowpass",
            "off",
        ])
        .unwrap();
        let s = settings(&spec).unwrap();
        assert_eq!(s.algorithm, "dmod");
        assert_eq!(s.algorithm_settings["dmod"]["diag"], 0.);
        assert!(!s.lowpass);
        assert_eq!(s.sharpen, 0.5);
        let e = s.resolve(&Registries::BUILTIN).unwrap();
        assert_eq!(e.develop.algorithm.setting_values(), [0.]);
        assert!(e.develop.algorithm.post_filter().is_none());
        let on = resolve(&["vkraw", "frame.DNG", "-a", "dmod:diag=1"]).unwrap();
        assert_eq!(on.develop.algorithm.setting_values(), [1.]);
        assert_eq!(
            on.develop.algorithm.post_filter().map(|f| f.sharpen),
            Some(0.1)
        );
        assert!(Cli::try_parse_from(["vkraw", "--cfa", "--sharpen", "0.3", "frame.DNG"]).is_err());
    }
    #[test]
    fn positional_inputs_and_one_output_switch_replace_legacy_switches() {
        let cli = Cli::try_parse_from(["vkraw", "one.DNG", "two.DNG", "-o", "renders"]).unwrap();
        assert_eq!(
            cli.paths,
            [PathBuf::from("one.DNG"), PathBuf::from("two.DNG")]
        );
        assert_eq!(cli.output, Some(PathBuf::from("renders")));
        // Removed options are rejected and absent from the help.
        let help = Cli::command().render_long_help().to_string();
        assert!(help.contains("-o, --output"));
        for option in [
            "--glob",
            "--out-dir",
            "--files-from",
            "--gpu-precision",
            "--crop-active-area",
            "--max-inflight",
            "--raw-bayer",
            "--bayer",
            "--skip-existing",
            "--keep-existing",
            "--gains",
            "--kelvin",
            "--gamut-file",
            "--fail-fast",
            "--algorithms-info",
            "--encode-blocks",
        ] {
            assert!(
                Cli::try_parse_from(["vkraw", option, "raw"]).is_err(),
                "{option}"
            );
            assert!(!help.contains(option), "help contains {option}");
        }
        for old_command in ["convert", "list"] {
            assert_eq!(
                Cli::try_parse_from(["vkraw", old_command]).unwrap().paths,
                [PathBuf::from(old_command)]
            );
        }
    }
    #[test]
    fn numeric_list_normalization_preserves_input_and_named_gamut_arguments() {
        let numeric = [
            "vkraw",
            "--gamut",
            "0.64",
            "0.33",
            "0.3",
            "0.6",
            "0.15",
            "0.06",
            "0.3127",
            "0.329",
            "frame.DNG",
            "-p",
            "2",
            "-O",
        ];
        let cli = Cli::try_parse_from(normalized_cli_args(numeric.map(std::ffi::OsString::from)))
            .unwrap();
        assert_eq!(cli.paths, [PathBuf::from("frame.DNG")]);
        assert_eq!(cli.parallel, 2);
        assert!(cli.overwrite);
        Gamut::parse(&cli.gamut).unwrap();
        let named = ["vkraw", "--gamut", "egamut2", "frame.DNG"];
        let cli =
            Cli::try_parse_from(normalized_cli_args(named.map(std::ffi::OsString::from))).unwrap();
        assert_eq!(cli.gamut, "egamut2");
        assert_eq!(cli.paths, [PathBuf::from("frame.DNG")]);
        let short = numeric.map(|arg| if arg == "--gamut" { "-g" } else { arg });
        let cli =
            Cli::try_parse_from(normalized_cli_args(short.map(std::ffi::OsString::from))).unwrap();
        Gamut::parse(&cli.gamut).unwrap();
        assert_eq!(cli.paths, [PathBuf::from("frame.DNG")]);
    }

    #[test]
    fn short_processing_options_and_bayer_conflicts_parse() {
        let cli = Cli::try_parse_from([
            "vkraw",
            "-a",
            "ri",
            "-c",
            "none",
            "-w",
            "5600k",
            "-t",
            "-0.005",
            "-g",
            "rec2020",
            "frame.DNG",
        ])
        .unwrap();
        assert_eq!(
            (
                cli.algorithm.as_str(),
                cli.crop.as_str(),
                cli.gamut.as_str()
            ),
            ("ri", "none", "rec2020")
        );
        assert!(matches!(
            cli.white_balance,
            Some(WhiteBalance::Temperature { kelvin: 5600., .. })
        ));
        assert_eq!(cli.tint, -0.005);
        for (option, value) in [("-a", "ri"), ("-h", "gainmatch")] {
            assert!(Cli::try_parse_from(["vkraw", "--cfa", option, value, "frame.DNG"]).is_err());
        }
        let cfa = Cli::try_parse_from(["vkraw", "--cfa", "-c", "default", "frame.DNG"]).unwrap();
        assert_eq!(cfa.compression, "zips");
        assert_eq!(cfa.crop, "default");
        assert!(cfa.white_balance.is_none());
        assert_eq!(cfa.cfa, Some(CfaMode::Normalized));
        for (args, mode) in [
            (["--cfa", "1"], CfaMode::Raw),
            (["--cfa=3", "-c"], CfaMode::WhiteBalanced),
            (["--cfa", "4"], CfaMode::Gamut),
        ] {
            let mut argv = vec!["vkraw"];
            argv.extend(args);
            argv.push(if args[1] == "-c" { "none" } else { "frame.DNG" });
            if args[1] == "-c" {
                argv.push("frame.DNG");
            }
            assert_eq!(Cli::try_parse_from(argv).unwrap().cfa, Some(mode));
        }
        assert_eq!(
            Cli::try_parse_from(["vkraw", "frame.DNG"]).unwrap().cfa,
            None
        );
        for bad in ["0", "5", "x"] {
            assert!(Cli::try_parse_from(["vkraw", &format!("--cfa={bad}"), "frame.DNG"]).is_err());
        }
        let balanced =
            Cli::try_parse_from(["vkraw", "--cfa=3", "-w", "5600k", "frame.DNG"]).unwrap();
        assert!(balanced.white_balance.is_some());
        for (value, layout) in [("RGGB", BayerPattern::Rggb), ("bggr", BayerPattern::Bggr)] {
            let cli = Cli::try_parse_from(["vkraw", "--cfa", "--cfa-layout", value, "frame.DNG"])
                .unwrap();
            assert_eq!(cli.cfa_layout, Some(layout));
        }
        assert!(Cli::try_parse_from(["vkraw", "--cfa-layout", "RGGB", "frame.DNG"]).is_err());
        assert!(
            Cli::try_parse_from(["vkraw", "frame.DNG", "--cfa", "--cfa-clip-normalize"])
                .unwrap()
                .cfa_clip_normalize
        );
        assert!(Cli::try_parse_from(["vkraw", "--cfa-clip-normalize", "frame.DNG"]).is_err());
        assert!(
            Cli::try_parse_from(["vkraw", "--cfa", "--cfa-layout", "RGBG", "frame.DNG"]).is_err()
        );
    }

    #[test]
    fn highlight_has_short_h_and_help_is_long_only() {
        let cli = Cli::try_parse_from(["vkraw", "-h", "gainmatch", "frame.DNG"]).unwrap();
        assert_eq!(cli.highlight, "gainmatch");
        let help = Cli::try_parse_from(["vkraw", "--help"]).err().unwrap();
        assert_eq!(help.kind(), clap::error::ErrorKind::DisplayHelp);
        let text = Cli::command().render_long_help().to_string();
        assert!(text.contains("-h, --highlight") && text.contains("--help"));
        assert!(!text.contains("-h, --help"));
        assert!(!text.contains("(camera native RGB)") && !text.contains("(DaVinci"));
    }
    #[test]
    fn rhi_defaults_budgets_and_method_specific_validation() {
        let rhi = |args: &[&str]| resolve(args).map(|e| e.develop.highlight.setting_values());
        // extrapolate, threshold, prevent descent, color spread, neutralize,
        // iterations, tolerance
        assert_eq!(
            rhi(&["vkraw", "test.dng"]).unwrap(),
            [0., 0.95, 0., 0.1, 0., 10., 0.001]
        );
        assert_eq!(
            rhi(&[
                "vkraw",
                "--rhi-iterations",
                "24",
                "--rhi-tolerance",
                "0.001",
                "--rhi-color-spread",
                "0.25",
                "--rhi-threshold",
                "0.75",
                "--rhi-neutralize",
                "0.4",
                "--rhi-prevent-descent",
                "true",
                "test.dng",
            ])
            .unwrap(),
            [0., 0.75, 1., 0.25, 0.4, 24., 0.001]
        );
        assert_eq!(
            rhi(&["vkraw", "-h", "off", "--rhi-iterations", "8", "test.dng"]).unwrap_err(),
            "rhi settings require --highlight rhi"
        );
        assert!(rhi(&["vkraw", "--rhi-tolerance", "0", "test.dng"]).is_err());
        assert!(rhi(&["vkraw", "--rhi-threshold", "1.01", "test.dng"]).is_err());
        assert!(rhi(&["vkraw", "--rhi-threshold", "1", "test.dng"]).is_ok());
    }
    #[test]
    fn options_that_do_not_apply_are_rejected() {
        for (args, message) in [
            (
                &["--cfa=2", "-w", "camera"][..],
                "--white-balance requires --cfa 3 or 4",
            ),
            (&["--cfa=3", "-g", "rec2020"], "--gamut requires --cfa 4"),
            (
                &["--cfa=1", "--cfa-clip-normalize"],
                "--cfa-clip-normalize requires --cfa 2 or above",
            ),
            (
                &["--backend", "cpu", "--gpu-memory-limit", "1G"],
                "--gpu-memory-limit requires auto or gpu backend",
            ),
        ] {
            let mut argv = vec!["vkraw", "frame.DNG"];
            argv.extend(args);
            assert_eq!(resolve(&argv).err().as_deref(), Some(message), "{args:?}");
        }
        for args in [
            &["--cfa=3", "-w", "5600k"][..],
            &["--cfa=4", "-g", "rec2020"],
            &["--cfa=2", "-g", "native"],
            &["--cfa=2", "--cfa-clip-normalize"],
            &["--backend", "gpu", "--gpu-memory-limit", "1G"],
        ] {
            let mut argv = vec!["vkraw", "frame.DNG"];
            argv.extend(args);
            resolve(&argv).unwrap();
        }
    }
}
