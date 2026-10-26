mod moltenvk;
use anyhow::{Result, ensure};
use clap::{CommandFactory, Parser, builder::PossibleValuesParser};
use std::{path::PathBuf, sync::atomic::Ordering, time::Duration};
use vkraw_app::{
    discovery, output,
    registry::Registries,
    sequence,
    settings::{self as app, Settings},
    units, white_balance,
};
use vkraw_core::{
    algorithms,
    color::{camera::WhiteBalance, gamut::Gamut},
    develop::CfaMode,
    encoding::ExrCompression,
    highlight::{self, HighlightReconstruction},
    image::BayerPattern,
    scheduling, transfer,
};
#[derive(Parser)]
#[command(
    version,
    about = "Develop camera RAW files into scene-linear OpenEXR images",
    after_help = "By default RHI (ratio harmonic infill) restores clipped Bayer samples before demosaicing. \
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
    #[arg(
        short = 'O',
        long,
        help_heading = "Output",
        help = "Replace existing EXRs; by default inputs whose output exists are skipped"
    )]
    overwrite: bool,
    #[arg(short = 'c', long, default_value="active", value_parser=["none","active","default"],
        help_heading = "Output",
        help="Image area to keep: none keeps every decoded pixel; active keeps the sensor's active area; default uses the camera's suggested crop")]
    crop: String,
    #[arg(
        long,
        help_heading = "Output",
        help = "Write the image as the sensor stored it, ignoring the camera's recorded orientation (no rotation or mirroring); the recorded value is still saved in the EXR metadata"
    )]
    ignore_orientation: bool,
    #[arg(short = 'a', long, default_value = "dmod", value_name = "SPEC", value_parser = algorithm_spec,
        help_heading = "Demosaic",
        help = algorithm_help())]
    algorithm: String,
    #[arg(
        long,
        value_name = "BOOL",
        default_value_t = true,
        action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new(),
        help_heading = "Demosaic",
        conflicts_with = "cfa",
        help = "Post-demosaic lowpass filter on every channel, on or off. Two parts: a Bayer-grid lowpass that removes zipper and maze artifacts, plus the sharpen term (--sharpen). Applied in the log transfer domain, before the inverse transfer"
    )]
    lowpass: bool,
    #[arg(long, value_name = "K", default_value_t = vkraw_core::backend::widen(vkraw_core::postfilter::PostFilter::DEFAULT.sharpen), value_parser = sharpen,
        help_heading = "Demosaic", conflicts_with = "cfa",
        help = "Sharpen gain of the lowpass filter, 0 (off) to 0.5: 0 is the lowpass alone")]
    sharpen: f64,
    #[arg(long, hide = true, default_value = "log", value_parser = PossibleValuesParser::new(transfer::REGISTRY.iter().map(|t| t.name()).collect::<Vec<_>>()),
        help_heading = "Demosaic",
        help = "Curve the mosaic is interpolated through: log (signed log, toe 0.004, inverted afterwards) or linear (none)")]
    demosaic_transfer: String,
    #[arg(long, help_heading = "Sensor cleanup",
        help = "Repair isolated hot/cold sensor pixels (off by default)",
        long_help = vkraw_core::hot_pixels::TOOLTIP)]
    hot_pixels: bool,
    #[arg(long, value_name = "VALUE", requires = "hot_pixels", default_value_t = vkraw_core::hot_pixels::Settings::default().threshold,
        value_parser = hot_pixel_threshold, help_heading = "Sensor cleanup",
        help = "Hot/cold pixel threshold in square-root sensor units",
        long_help = vkraw_core::hot_pixels::THRESHOLD_TOOLTIP)]
    hot_pixel_threshold: f32,
    #[arg(short = 'h', long, default_value = "rhi", value_parser = PossibleValuesParser::new(highlight::REGISTRY.iter().map(|h| h.name()).collect::<Vec<_>>()),
        help_heading = "Color",
        help="Highlight method: rhi (Bayer), gainmatch (Bayer WB cast) or off")]
    highlight: String,
    #[arg(short = 'w', long, value_name = "WB", value_parser = white_balance::parse,
        help_heading = "Color",
        help = "White balance: camera (as shot; default), none, gains \"R G B\" or R,G,B (scaled so green is 1), or a temperature from 2000 to 50000 K such as 5600k")]
    white_balance: Option<WhiteBalance>,
    #[arg(
        short = 't',
        long,
        default_value_t = 0.,
        allow_hyphen_values = true,
        help_heading = "Color",
        help = "Tint for a Kelvin white balance, as CIE 1960 delta uv; positive is greener"
    )]
    tint: f64,
    #[arg(
        long,
        conflicts_with = "cfa",
        help_heading = "Color",
        help = "Maximum rhi iterations per color field; default 16, 0 returns the initialization"
    )]
    highlight_iterations: Option<usize>,
    #[arg(
        long,
        conflicts_with = "cfa",
        help_heading = "Color",
        help = "RHI normalized residual tolerance; default 0.0001"
    )]
    highlight_tolerance: Option<f64>,
    #[arg(
        long,
        conflicts_with = "cfa",
        help_heading = "Color",
        help = "RHI minimum edge conductance in (0, 1]; default 0.01"
    )]
    highlight_edge_floor: Option<f32>,
    #[arg(
        long,
        conflicts_with = "cfa",
        value_parser = ["component", "global"],
        help_heading = "Color",
        help = "RHI solve start: component (each clipped region at its own donor mean; default) or global (one mean per color field, the original model)"
    )]
    highlight_start: Option<String>,
    #[arg(
        long,
        value_name = "N",
        conflicts_with = "cfa",
        help_heading = "Color",
        help = "RHI clipped regions with at most N unknown photosites are solved exactly instead of by the capped multigrid solve; default 256, 0 disables"
    )]
    highlight_exact_max: Option<usize>,
    #[arg(
        long,
        value_name = "STOPS",
        conflicts_with = "cfa",
        help_heading = "Color",
        help = "RHI tone dome: where every channel clipped, continue the brightness slope inward as a smooth dome instead of a flat plateau. Each clipped area keeps its natural dome shape, scaled down if its peak would exceed STOPS above the clip level, in [0, 8]; default 1, 0 disables"
    )]
    highlight_dome: Option<f32>,
    #[arg(
        short = 'g',
        long,
        default_value = "native",
        allow_hyphen_values = true,
        help_heading = "Color",
        help = "Output gamut: native (camera RGB), egamut2, acescg, rec2020, awg3, awg4, dwg or xyz-d65. A custom gamut is 8 xy chromaticities \"rx ry gx gy bx by wx wy\" or a row-major 3x3 RGB-to-XYZ matrix whose white has Y=1; separate values with spaces or commas"
    )]
    gamut: String,
    #[arg(long, value_name = "N", num_args = 0..=1, default_missing_value = "2", value_parser = cfa_mode,
        conflicts_with_all=["algorithm","demosaic_transfer","highlight"],
        help_heading = "CFA export",
        help="Write the undemosaiced sensor mosaic instead: each photosite is stored in its own color's channel and the other two are zero. Crop and orientation apply as usual. N chooses how much processing is applied:\n  1  raw sensor levels, divided by the white level (black level kept)\n  2  black-subtracted and normalized so white is 1 (default)\n  3  as 2, plus white balance (-w, -t)\n  4  as 3, plus gamut conversion (-g)\nWrite --cfa=N when it comes before the inputs")]
    cfa: Option<CfaMode>,
    #[arg(long, value_name = "LAYOUT", requires = "cfa", value_parser = cfa_layout,
        help_heading = "CFA export",
        help = "Conform every --cfa output to this Bayer layout: RGGB, GRBG, GBRG or BGGR. Up to one photosite is cropped from each edge, in output orientation; samples are never resampled")]
    cfa_layout: Option<BayerPattern>,
    #[arg(
        long,
        requires = "cfa",
        help_heading = "CFA export",
        help = "Also divide --cfa output by the sensor clip level estimated from the frame (the lowest of the three colors), so the first channel to clip reaches 1. Applied before white balance; requires --cfa 2 or above"
    )]
    cfa_clip_normalize: bool,
    #[arg(long, default_value = "zips", value_parser = PossibleValuesParser::new(ExrCompression::ALL.map(|c| c.name())),
        help_heading = "EXR",
        help="Compression; dwaa is lossy, the others are lossless")]
    compression: String,
    #[arg(
        long,
        default_value_t = 45.,
        help_heading = "EXR",
        help = "DWAA quality level; higher values give smaller files with more loss"
    )]
    dwa_level: f32,
    #[arg(long, default_value="half", value_parser=["half","float"],
        help_heading = "EXR",
        help="Channel precision: half (16-bit) or float (32-bit)")]
    sample_type: String,
    #[arg(long,default_value="auto",value_parser=["auto","cpu","gpu"],
        help_heading = "Performance",
        help = "Demosaic on: auto (GPU when available, otherwise CPU), cpu or gpu (Vulkan). --cfa always uses the CPU")]
    backend: String,
    #[arg(
        short = 'p',
        long,
        default_value_t = 4,
        help_heading = "Performance",
        help = "Most frames processed at once, also limited by --memory-limit"
    )]
    parallel: usize,
    #[arg(
        long,
        help_heading = "Performance",
        help = "CPU worker threads [default: all logical CPUs]"
    )]
    threads: Option<usize>,
    #[arg(long,default_value="auto",value_parser=units::memory_policy,
        help_heading = "Performance",
        help="Host memory budget: auto keeps 20% of available memory free, or a size such as 2G (K/M/G/T are powers of 1024; KB/MB/GB/TB powers of 1000)")]
    memory_limit: vkraw_core::memory::MemoryPolicy,
    #[arg(long, value_parser=units::memory_policy, conflicts_with="cfa",
        help_heading = "Performance",
        help="GPU memory budget: auto keeps 10% of video memory free, or a size such as 512M (same units as --memory-limit)")]
    gpu_memory_limit: Option<vkraw_core::memory::MemoryPolicy>,
}
fn hot_pixel_threshold(value: &str) -> std::result::Result<f32, String> {
    let threshold = value.parse::<f32>().map_err(|e| e.to_string())?;
    vkraw_core::hot_pixels::Settings { threshold }
        .validate()
        .map_err(|e| e.to_string())?;
    Ok(threshold)
}

fn highlight_settings(c: &Cli) -> Result<highlight::rhi::Settings> {
    ensure!(
        c.highlight == "rhi"
            || (c.highlight_iterations.is_none()
                && c.highlight_tolerance.is_none()
                && c.highlight_edge_floor.is_none()
                && c.highlight_start.is_none()
                && c.highlight_exact_max.is_none()
                && c.highlight_dome.is_none()),
        "highlight settings require --highlight rhi"
    );
    let defaults = highlight::rhi::Settings::default();
    let settings = highlight::rhi::Settings {
        max_iterations: c.highlight_iterations.unwrap_or(defaults.max_iterations),
        tolerance: c.highlight_tolerance.unwrap_or(defaults.tolerance),
        edge_floor: c.highlight_edge_floor.unwrap_or(defaults.edge_floor),
        start: match c.highlight_start.as_deref() {
            Some("global") => highlight::rhi::Start::Global,
            Some(_) => highlight::rhi::Start::Component,
            None => defaults.start,
        },
        exact_max: c.highlight_exact_max.unwrap_or(defaults.exact_max),
        dome_peak: c.highlight_dome.unwrap_or(defaults.dome_peak),
    };
    settings.validate()?;
    Ok(settings)
}
/// The shared application settings these arguments request. Conflicts the
/// command line reports explicitly are checked first; the shared resolver
/// then validates and builds the effective configuration.
/// `-a` help: the registered algorithms and their settings.
fn algorithm_help() -> String {
    let mut help = String::from(
        "Demosaic algorithm, with optional settings as NAME:key=value,...; docs/ALGORITHMS.md compares them. An algorithm applies to its CFA kind, Bayer unless marked; frames of another kind run that kind's default. Algorithms: ",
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
                let cfa = a.descriptor().cfa;
                let name = if cfa == vkraw_core::image::CfaKind::Bayer {
                    a.name().to_string()
                } else {
                    format!("{} [{}]", a.name(), cfa.name())
                };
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
fn algorithm_spec(spec: &str) -> std::result::Result<String, String> {
    parse_algorithm_spec(spec).map(|_| spec.to_string())
}
fn sharpen(text: &str) -> std::result::Result<f64, String> {
    let value: f64 = text
        .parse()
        .map_err(|_| format!("sharpen must be a number, not '{text}'"))?;
    vkraw_core::postfilter::SHARPEN
        .check(value)
        .map_err(|e| format!("{e:#}"))?;
    Ok(value)
}
fn settings(c: &Cli) -> Result<Settings> {
    // Bayer export is unbalanced unless a white balance is requested.
    if let Some(mode) = c.cfa {
        ensure!(
            c.white_balance.is_none() || mode >= CfaMode::WhiteBalanced,
            "--white-balance requires --cfa 3 or 4"
        );
        ensure!(
            c.gamut == "native" || mode == CfaMode::Gamut,
            "--gamut requires --cfa 4"
        );
        ensure!(
            !c.cfa_clip_normalize || mode >= CfaMode::Normalized,
            "--cfa-clip-normalize requires --cfa 2 or above"
        );
    }
    let rhi = highlight_settings(c)?;
    let white_balance =
        white_balance::with_tint(c.white_balance.clone().unwrap_or_default(), c.tint)?;
    let gamut = gamut_settings(&c.gamut)?;
    ensure!(
        c.gpu_memory_limit
            .is_none_or(|limit| !matches!(limit, vkraw_core::memory::MemoryPolicy::Fixed(0))),
        "GPU memory limit must be positive"
    );
    ensure!(
        c.gpu_memory_limit.is_none() || c.backend != "cpu",
        "--gpu-memory-limit requires auto or gpu backend"
    );
    let spec = parse_algorithm_spec(&c.algorithm).map_err(|e| anyhow::anyhow!(e))?;
    let mut settings = Settings {
        hot_pixels: c.hot_pixels,
        hot_pixel_threshold: c.hot_pixel_threshold,
        mode: if c.cfa.is_some() {
            app::Mode::Cfa
        } else {
            app::Mode::Developed
        },
        cfa_level: c.cfa.unwrap_or(CfaMode::Normalized).number(),
        algorithm: spec.name,
        lowpass: c.lowpass,
        sharpen: c.sharpen,
        demosaic_transfer: c.demosaic_transfer.clone(),
        highlight: c.highlight.clone(),
        white_balance: match white_balance {
            WhiteBalance::AsShot => app::WhiteBalanceSettings::default(),
            WhiteBalance::None => app::WhiteBalanceSettings {
                mode: app::WhiteBalanceMode::None,
                ..Default::default()
            },
            WhiteBalance::Gains(gains) => app::WhiteBalanceSettings {
                mode: app::WhiteBalanceMode::Gains,
                gains,
                ..Default::default()
            },
            WhiteBalance::Temperature { kelvin, tint } => app::WhiteBalanceSettings {
                mode: app::WhiteBalanceMode::Kelvin,
                kelvin,
                tint,
                ..Default::default()
            },
        },
        gamut,
        crop: match c.crop.as_str() {
            "none" => app::Crop::Full,
            "default" => app::Crop::Default,
            _ => app::Crop::Active,
        },
        orientation: app::OrientationSettings {
            ignore_metadata: c.ignore_orientation,
        },
        cfa_layout: c.cfa_layout.map(|l| l.name().into()),
        cfa_clip_normalize: c.cfa_clip_normalize,
        sample_type: if c.sample_type == "float" {
            app::SampleType::Float
        } else {
            app::SampleType::Half
        },
        compression: c.compression.clone(),
        dwa_level: c.dwa_level,
        existing: if c.overwrite {
            app::Existing::Replace
        } else {
            app::Existing::Skip
        },
        backend: match c.backend.as_str() {
            "cpu" => app::BackendChoice::Cpu,
            "gpu" => app::BackendChoice::Gpu,
            _ => app::BackendChoice::Auto,
        },
        parallel: c.parallel,
        threads: c.threads,
        memory_limit: match c.memory_limit {
            vkraw_core::memory::MemoryPolicy::Auto => None,
            vkraw_core::memory::MemoryPolicy::Fixed(n) => Some(n as u64),
        },
        gpu_memory_limit: match c.gpu_memory_limit {
            None => app::GpuMemory::Default,
            Some(vkraw_core::memory::MemoryPolicy::Auto) => app::GpuMemory::Auto,
            Some(vkraw_core::memory::MemoryPolicy::Fixed(n)) => app::GpuMemory::Fixed(n as u64),
        },
        encoder_blocks: None,
        ..Default::default()
    };
    for (id, value) in spec.values {
        settings.set_algorithm_value(&settings.algorithm.clone(), id, value);
    }
    if c.highlight == "rhi" {
        let values = highlight::Rhi { settings: rhi }.setting_values();
        let method = highlight::RHI.settings();
        for (setting, value) in method.iter().zip(values) {
            settings.set_highlight_value("rhi", setting.id, value);
        }
    }
    Ok(settings)
}
/// A named, eight-chromaticity or nine-value matrix gamut.
fn gamut_settings(spec: &str) -> Result<app::GamutSettings> {
    let spec = spec.trim();
    let mut gamut = app::GamutSettings::default();
    if spec == "native" {
        return Ok(gamut);
    }
    // Validate with the core parser first, so messages are unchanged.
    Gamut::parse(spec)?;
    if Gamut::BUILTIN_NAMES.contains(&spec) {
        gamut.mode = app::GamutMode::Builtin;
        gamut.builtin = spec.into();
        return Ok(gamut);
    }
    let values: Vec<f64> = spec
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?;
    if let Ok(primaries) = values.as_slice().try_into() {
        gamut.mode = app::GamutMode::Primaries;
        gamut.primaries = primaries;
    } else {
        gamut.mode = app::GamutMode::Matrix;
        gamut.matrix = values.as_slice().try_into()?;
    }
    Ok(gamut)
}
fn convert(c: Cli) -> Result<()> {
    let effective = settings(&c)?
        .resolve(&Registries::BUILTIN)
        .map_err(|issues| {
            anyhow::anyhow!(
                "{}",
                issues
                    .iter()
                    .map(|i| i.message.as_str())
                    .collect::<Vec<_>>()
                    .join("; ")
            )
        })?;
    let paths = discovery::discover(&c.paths)?;
    if !c.no_sequences {
        let sequences = sequence::detect(
            paths
                .iter()
                .enumerate()
                .map(|(id, input)| (id, input.located.as_path())),
        );
        if !sequences.is_empty() {
            let members: usize = sequences.iter().map(|s| s.members.len()).sum();
            eprintln!(
                "Detected {} image sequence(s), {members} frames (original output filenames retained)",
                sequences.len()
            );
        }
    }
    let (jobs, skipped) = output::jobs(&paths, c.output.as_deref(), c.overwrite)?;
    let options = effective.develop.clone();
    let settings = effective.exr.clone();
    let schedule = effective.schedule(Default::default());
    let cancellation = schedule.cancellation.clone();
    ctrlc::set_handler(move || cancellation.store(true, Ordering::Relaxed))?;
    let backend = vkraw_app::backend::build(effective.backend)?;
    if let Some(reason) = &backend.fallback {
        eprintln!("{reason}; using CPU");
    }
    if let Some(adapter) = &backend.adapter {
        eprintln!("Vulkan adapter: {adapter}");
    }
    let backend = backend.compute;
    if let Some(limit) = c.gpu_memory_limit {
        eprintln!("GPU memory policy: {limit:?}");
    }
    eprintln!(
        "{} frames, {skipped} skipped; {}, {} threads, {} MiB budget, {} in flight; encoder blocks {}",
        jobs.len(),
        backend.name(),
        schedule.threads,
        schedule.memory_limit / 1048576,
        schedule.max_inflight,
        settings
            .parallel_blocks
            .map_or_else(|| "auto".into(), |n| n.to_string())
    );
    let mut reported = std::collections::HashSet::new();
    let report = scheduling::run_with_progress(
        &jobs,
        &options,
        &settings,
        &schedule,
        backend.as_ref(),
        |frame| print_frame(frame, &mut reported),
    )?;
    let failures = report
        .frames
        .iter()
        .filter(|frame| frame.result.is_err())
        .count();
    eprintln!("{}", batch_summary(&report, skipped, schedule.memory_limit));
    #[cfg(target_os = "linux")]
    if let Some(peak) = peak_process_ram() {
        eprintln!(
            "Peak process RAM: {:.1} MiB (RSS; excludes GPU)",
            peak as f64 / 1048576.
        );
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
        "\nMemory reservation: peak {:.1} MiB / {:.1} MiB budget; peak {} frames in flight",
        report.peak_reserved_bytes as f64 / 1048576.,
        budget as f64 / 1048576.,
        report.peak_inflight
    );
    if failures > 0 {
        text.push_str("\nFailed inputs:");
        for frame in &report.frames {
            if let Err(error) = &frame.result {
                let _ = write!(text, "\n  {}\n    {error:#}", frame.job.input.display());
            }
        }
    }
    text
}
fn cfa_layout(s: &str) -> Result<BayerPattern, String> {
    BayerPattern::ALL
        .into_iter()
        .find(|p| p.name().eq_ignore_ascii_case(s))
        .ok_or_else(|| format!("expected RGGB, GRBG, GBRG or BGGR, got '{s}'"))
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
/// Print a completed frame. A warning already `reported` in this run is not
/// repeated, so one about the batch's settings appears once.
fn print_frame(frame: &scheduling::FrameReport, reported: &mut std::collections::HashSet<String>) {
    if let Ok(t) = &frame.result {
        for warning in &t.warnings {
            if reported.insert(warning.clone()) {
                eprintln!("warning: {}: {warning}", frame.job.input.display());
            }
        }
    }
    match &frame.result {
        Ok(t) => eprintln!(
            "{} -> {}\n\tdecode: {} | demosaic: {} | highlights: {} | color: {} | encode: {} | total: {}",
            frame.job.input.display(),
            frame.job.output.display(),
            format_duration(t.decode),
            format_duration(t.demosaic),
            t.highlight
                .map(format_duration)
                .unwrap_or_else(|| "fused/bypass".into()),
            format_duration(t.color),
            format_duration(t.encode),
            format_duration(
                t.decode + t.demosaic + t.highlight.unwrap_or_default() + t.color + t.encode
            )
        ),
        Err(e) => eprintln!("warning: {}: {e:#}", frame.job.input.display()),
    }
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
fn main() -> std::process::ExitCode {
    let cli = Cli::parse_from(normalized_cli_args(std::env::args_os()));
    if cli.paths.is_empty() {
        Cli::command().print_help().expect("write help");
        return std::process::ExitCode::SUCCESS;
    }
    if cli.backend != "cpu" && cli.cfa.is_none() {
        moltenvk::quiet();
    }
    let result = convert(cli);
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
                Cli::try_parse_from([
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
            input: "/fixtures/bad.raw".into(),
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
    fn command_line_defaults_resolve_like_the_shared_defaults() {
        let cli = Cli::try_parse_from(["vkraw", "frame.DNG"]).unwrap();
        let from_cli = settings(&cli)
            .unwrap()
            .resolve(&Registries::BUILTIN)
            .unwrap();
        let shared = Settings::default().resolve(&Registries::BUILTIN).unwrap();
        assert_eq!(from_cli.processing, shared.processing);
        assert_eq!(from_cli.export, shared.export);
        assert_eq!(from_cli.max_inflight, shared.max_inflight);
        assert_eq!(from_cli.memory_policy, shared.memory_policy);
        assert_eq!(from_cli.backend, shared.backend);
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
        let descriptors = vkraw_app::schema::descriptors(&Registries::BUILTIN);
        let ids: Vec<_> = descriptors.iter().map(|d| d.id.as_str()).collect();
        for argument in Cli::command().get_arguments() {
            let name = argument.get_id().as_str();
            let descriptor = match name {
                // Command-line adapter concerns, not processing settings.
                "help" | "version" | "paths" | "output" | "no_sequences" => continue,
                "overwrite" => "existing",
                "tint" => "wb-tint",
                "cfa" => "cfa-level",
                "highlight_iterations" => "highlight.rhi.iterations",
                "highlight_tolerance" => "highlight.rhi.tolerance",
                "highlight_edge_floor" => "highlight.rhi.edge-floor",
                "highlight_start" => "highlight.rhi.start",
                "highlight_exact_max" => "highlight.rhi.exact-max",
                "highlight_dome" => "highlight.rhi.dome",
                other => &other.replace('_', "-"),
            };
            assert!(ids.contains(&descriptor), "{name} has no descriptor");
            // Hidden options stay hidden in every front end.
            let hidden = descriptors.iter().any(|d| d.id == descriptor && d.hidden);
            if !matches!(name, "cfa" | "overwrite") {
                assert_eq!(argument.is_hide_set(), hidden, "{name} visibility");
            }
        }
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
    fn scheduling_defaults_and_overrides_parse() {
        let defaults = Cli::try_parse_from(["vkraw", "frame.DNG"]).unwrap();
        assert_eq!(defaults.algorithm, "dmod");
        assert!(defaults.lowpass);
        assert_eq!(defaults.sharpen, 0.15);
        assert_eq!(defaults.crop, "active");
        assert_eq!(defaults.gamut, "native");
        assert_eq!(defaults.sample_type, "half");
        assert_eq!(defaults.compression, "zips");
        assert!(defaults.white_balance.is_none());
        assert!(!defaults.overwrite && defaults.cfa.is_none());
        assert_eq!(defaults.gpu_memory_limit, None);
        assert_eq!(
            defaults.memory_limit,
            vkraw_core::memory::MemoryPolicy::Auto
        );
        assert_eq!(defaults.parallel, 4);
        assert_eq!(defaults.threads, None);
        let explicit = Cli::try_parse_from([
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
            explicit.memory_limit,
            vkraw_core::memory::MemoryPolicy::Fixed(1024 * 1024 * 1024)
        );
        assert_eq!(explicit.parallel, 12);
        assert_eq!(explicit.threads, Some(8));
        assert_eq!(
            explicit.gpu_memory_limit,
            Some(vkraw_core::memory::MemoryPolicy::Fixed(512 * 1024 * 1024))
        );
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
        for removed in [
            "formerly ARI2",
            "as-shot",
            "--gains",
            "--kelvin",
            "--gamut-file",
            "--fail-fast",
            "--algorithms-info",
            "--encode-blocks",
            "--demosaic-transfer",
        ] {
            assert!(!help.contains(removed), "help contains {removed}");
        }
        assert!(Cli::try_parse_from(["vkraw", "frame.DNG", "--algorithm", "invalid"]).is_err());
        for bad in [
            "dmod:diag",
            "dmod:diag=2",
            "dmod:blur=1",
            "dwi:diag=0",
            "dmod:diag=maybe",
            "dmodx:hq=2",
        ] {
            assert!(
                Cli::try_parse_from(["vkraw", "frame.DNG", "-a", bad]).is_err(),
                "{bad}"
            );
        }
        for bad in ["-0.1", "1.5", "x"] {
            assert!(Cli::try_parse_from(["vkraw", "frame.DNG", "--sharpen", bad]).is_err());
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
        let fast =
            settings(&Cli::try_parse_from(["vkraw", "frame.DNG", "-a", "dmodx:hq=0"]).unwrap())
                .unwrap();
        assert_eq!(fast.algorithm_settings["dmodx"]["hq"], 0.);
        let fast = fast.resolve(&Registries::BUILTIN).unwrap();
        assert_eq!(fast.develop.algorithm.name(), "dmodx");
        assert_eq!(fast.develop.algorithm.setting_values(), [0.]);
        // DMODX's fast halo plus the post-filter radius.
        assert_eq!(fast.develop.algorithm.descriptor().halo, Some(15));
        let on =
            settings(&Cli::try_parse_from(["vkraw", "frame.DNG", "-a", "dmod:diag=1"]).unwrap())
                .unwrap()
                .resolve(&Registries::BUILTIN)
                .unwrap();
        assert_eq!(on.develop.algorithm.setting_values(), [1.]);
        assert_eq!(
            on.develop.algorithm.post_filter().map(|f| f.sharpen),
            Some(0.15)
        );
        assert!(Cli::try_parse_from(["vkraw", "--cfa", "--sharpen", "0.3", "frame.DNG"]).is_err());
        let error = Cli::try_parse_from(["vkraw"]).err().unwrap();
        assert!(error.to_string().contains("--algorithm"));
        let hidden =
            Cli::try_parse_from(["vkraw", "frame.DNG", "--demosaic-transfer", "linear"]).unwrap();
        assert_eq!(hidden.demosaic_transfer, "linear");
    }
    #[test]
    fn positional_inputs_and_one_output_switch_replace_legacy_switches() {
        let cli = Cli::try_parse_from(["vkraw", "one.DNG", "two.DNG", "-o", "renders"]).unwrap();
        assert_eq!(
            cli.paths,
            [PathBuf::from("one.DNG"), PathBuf::from("two.DNG")]
        );
        assert_eq!(cli.output, Some(PathBuf::from("renders")));
        for option in [
            "--glob",
            "--out-dir",
            "--files-from",
            "--gains",
            "--kelvin",
            "--gamut-file",
            "--fail-fast",
            "--algorithms-info",
            "--encode-blocks",
        ] {
            assert!(Cli::try_parse_from(["vkraw", option, "raw"]).is_err());
        }
        for old_command in ["convert", "list"] {
            assert_eq!(
                Cli::try_parse_from(["vkraw", old_command]).unwrap().paths,
                [PathBuf::from(old_command)]
            );
        }
        let help = Cli::command().render_long_help().to_string();
        assert!(!help.contains("--glob"));
        assert!(!help.contains("--out-dir"));
        assert!(!help.contains("--files-from"));
        assert!(help.contains("-o, --output"));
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
        let cli = Cli::try_parse_from(["vkraw", "test.dng"]).unwrap();
        assert_eq!(cli.highlight, "rhi");
        let settings = highlight_settings(&cli).unwrap();
        assert_eq!(settings.max_iterations, 16);
        assert_eq!(settings.tolerance, 0.0001);
        assert_eq!(settings.edge_floor, 0.01);
        assert_eq!(settings.start, highlight::rhi::Start::Component);
        assert_eq!(settings.exact_max, 256);
        assert_eq!(settings.dome_peak, 1.);
        let cli = Cli::try_parse_from([
            "vkraw",
            "--highlight-iterations",
            "24",
            "--highlight-tolerance",
            "0.001",
            "--highlight-edge-floor",
            "0.02",
            "test.dng",
        ])
        .unwrap();
        let settings = highlight_settings(&cli).unwrap();
        assert_eq!(settings.max_iterations, 24);
        assert_eq!(settings.tolerance, 0.001);
        assert_eq!(settings.edge_floor, 0.02);
        for args in [
            vec![
                "vkraw",
                "-h",
                "off",
                "--highlight-iterations",
                "8",
                "test.dng",
            ],
            vec!["vkraw", "--highlight-tolerance", "0", "test.dng"],
        ] {
            let cli = Cli::try_parse_from(args).unwrap();
            assert!(highlight_settings(&cli).is_err());
        }
    }
}
