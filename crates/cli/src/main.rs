mod inputs;
mod moltenvk;
mod white_balance;
use anyhow::{Result, ensure};
use clap::{CommandFactory, Parser, builder::PossibleValuesParser};
use std::{path::PathBuf, sync::atomic::Ordering, time::Duration};
use vkdemosaic_core::{
    algorithms,
    color::{camera::WhiteBalance, gamut::Gamut},
    develop::{CfaMode, CropMode, DevelopOptions},
    encoding::{ExrCompression, ExrSampleType, ExrSettings},
    highlight,
    scheduling::{self, ScheduleOptions},
    transfer,
};
#[derive(Parser)]
#[command(
    version,
    about = "Scene-linear camera RAW development",
    arg_required_else_help = true,
    disable_help_flag = true
)]
struct Cli {
    #[arg(long, action = clap::ArgAction::HelpLong, help = "Print help")]
    help: Option<bool>,
    #[arg(long,default_value="auto",value_parser=["auto","cpu","gpu"])]
    backend: String,
    #[arg(
        value_name = "INPUT",
        help = "Raw files, recursive directories, or quoted shell-style globs"
    )]
    paths: Vec<PathBuf>,
    #[arg(long, value_name = "N", num_args = 0..=1, default_missing_value = "2", value_parser = cfa_mode,
        conflicts_with_all=["algorithm","demosaic_transfer","highlight"],
        help="Export the CFA instead of demosaicing, as an RGB EXR with each site in its own channel (zero elsewhere), in sensor orientation: 1 raw; 2 black-subtracted and normalized (default); 3 as 2 with white balance (-w); 4 as 3 with gamut conversion (-g). Bare --cfa must follow the inputs; otherwise write --cfa=N")]
    cfa: Option<CfaMode>,
    #[arg(
        short = 'o',
        long,
        value_name = "PATH",
        help = "Destination file or directory; default is the current directory"
    )]
    output: Option<PathBuf>,
    #[arg(short = 'c', long, default_value="active", value_parser=["none","active","default"],
        help="Crop after demosaic: none includes all decoded pixels; active uses ActiveArea only; default uses DefaultCropOrigin/DefaultCropSize within ActiveArea")]
    crop: String,
    #[arg(short = 'a', long, default_value = "dwi", value_parser = PossibleValuesParser::new(algorithms::REGISTRY.iter().map(|a| a.name()).collect::<Vec<_>>()), help="Demosaic algorithm; see --algorithms-info for a guide")]
    algorithm: String,
    #[arg(
        long,
        help = "Print an educational guide to demosaic algorithms and exit"
    )]
    algorithms_info: bool,
    #[arg(long, default_value = "srgb", value_parser = PossibleValuesParser::new(transfer::REGISTRY.iter().map(|t| t.name()).collect::<Vec<_>>()))]
    demosaic_transfer: String,
    #[arg(short = 'w', long, value_name = "WB", value_parser = white_balance::parse,
        help = "White balance: camera (recorded camera setting; default), none, RGB gains as \"R G B\" or R,G,B, or 2000–50000 Kelvin as 5600k or 5600; gains normalize green to one. Only used by --cfa 3 and 4")]
    white_balance: Option<WhiteBalance>,
    #[arg(
        short = 't',
        long,
        default_value_t = 0.,
        allow_hyphen_values = true,
        help = "Signed CIE 1960 delta uv; positive toward green"
    )]
    tint: f64,
    #[arg(short = 'h', long, default_value = "blend", value_parser = PossibleValuesParser::new(highlight::REGISTRY.iter().map(|h| h.name()).collect::<Vec<_>>()),
        help="Highlight reconstruction: blend (ART RGB), opposed (darktable Bayer before demosaic), or off")]
    highlight: String,
    #[arg(
        short = 'g',
        long,
        default_value = "native",
        allow_hyphen_values = true,
        help = "Output gamut: native, egamut2, acescg, rec2020, awg3, awg4, dwg, xyz-d65; or 8 xy values rx ry gx gy bx by wx wy; or 9 row-major RGB-to-XYZ matrix values (RGB white must have Y=1). Use spaces or commas, quoting a complete numeric list"
    )]
    gamut: String,
    #[arg(long, default_value = "zips", value_parser = PossibleValuesParser::new(ExrCompression::ALL.map(|c| c.name())), help="EXR compression for RGB and Bayer output")]
    compression: String,
    #[arg(long, default_value="half", value_parser=["half","float"], help="EXR channel storage, for RGB and normalized Bayer export")]
    sample_type: String,
    #[arg(long, default_value_t = 45.)]
    dwa_level: f32,
    #[arg(
        long,
        help = "Maximum concurrent EXR blocks; default adapts to CPU workers and memory budget"
    )]
    encode_blocks: Option<usize>,
    #[arg(long,default_value="auto",value_parser=inputs::memory_policy, help="Host/pipeline budget: auto leaves 20% of available memory free, or integer bytes with K/M/G/T (1024) or KB/MB/GB/TB (1000) suffixes, e.g. 2G")]
    memory_limit: vkdemosaic_core::memory::MemoryPolicy,
    #[arg(long, value_parser=inputs::memory_policy, conflicts_with="cfa",
        help="GPU memory cap: auto reserves 10% of total VRAM as headroom, or integer bytes with K/M/G/T suffixes (powers of 1024), e.g. 512M or 2G. KiB/MiB/GiB/TiB are equivalent; KB/MB/GB/TB use powers of 1000")]
    gpu_memory_limit: Option<vkdemosaic_core::memory::MemoryPolicy>,
    #[arg(
        short = 'p',
        long,
        default_value_t = 4,
        help = "Maximum parallel frames across decode, processing, encoding and queues; also bounded by memory"
    )]
    parallel: usize,
    #[arg(long, help = "CPU workers; default uses all available logical threads")]
    threads: Option<usize>,
    #[arg(
        short = 'O',
        long,
        help = "Overwrite existing EXRs; default behavior is skip-existing"
    )]
    overwrite: bool,
}
fn convert(c: Cli) -> Result<()> {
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
    }
    let white_balance = white_balance::with_tint(c.white_balance.unwrap_or_default(), c.tint)?;
    let gamut = if c.gamut == "native" {
        None
    } else {
        Some(Gamut::parse(&c.gamut)?)
    };
    let paths = inputs::discover(&c.paths)?;
    let (jobs, skipped) = inputs::jobs(&paths, c.output.as_deref(), c.overwrite)?;
    let options = DevelopOptions {
        cfa: c.cfa,
        algorithm: algorithms::lookup(&c.algorithm)?,
        demosaic_transfer: transfer::lookup(&c.demosaic_transfer)?,
        white_balance,
        highlight: highlight::lookup(&c.highlight)?,
        gamut,
        crop: match c.crop.as_str() {
            "none" => CropMode::Full,
            "active" => CropMode::ActiveArea,
            "default" => CropMode::Default,
            _ => unreachable!(),
        },
    };
    let settings = ExrSettings {
        sample_type: if c.sample_type == "float" {
            ExrSampleType::Float
        } else {
            ExrSampleType::Half
        },
        compression: ExrCompression::parse(&c.compression)?,
        dwa_level: c.dwa_level,
        overwrite: c.overwrite,
        parallel_blocks: c.encode_blocks,
    };
    let mut schedule = ScheduleOptions {
        memory_limit: c.memory_limit.host_limit(),
        memory_policy: c.memory_limit,
        max_inflight: c.parallel,
        ..Default::default()
    };
    if let Some(n) = c.threads {
        schedule.threads = n;
    }
    let cancellation = schedule.cancellation.clone();
    ctrlc::set_handler(move || cancellation.store(true, Ordering::Relaxed))?;
    ensure!(
        c.gpu_memory_limit
            .is_none_or(|limit| !matches!(limit, vkdemosaic_core::memory::MemoryPolicy::Fixed(0))),
        "GPU memory limit must be positive"
    );
    ensure!(
        c.gpu_memory_limit.is_none() || c.backend != "cpu",
        "--gpu-memory-limit requires auto or gpu backend"
    );
    let backend = select_backend(
        if c.cfa.is_some() { "cpu" } else { &c.backend },
        c.gpu_memory_limit,
    )?;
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
    let report = scheduling::run_with_progress(
        &jobs,
        &options,
        &settings,
        &schedule,
        backend.as_ref(),
        print_frame,
    )?;
    let failures = report
        .frames
        .iter()
        .filter(|frame| frame.result.is_err())
        .count();
    eprintln!(
        "Elapsed {}; peak reserved {:.1} MiB / {} frames",
        format_duration(report.elapsed),
        report.peak_reserved_bytes as f64 / 1048576.,
        report.peak_inflight
    );
    ensure!(
        failures == 0 && !schedule.cancellation.load(Ordering::Relaxed),
        "batch failed ({failures} frame errors)"
    );
    Ok(())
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
fn print_frame(frame: &scheduling::FrameReport) {
    match &frame.result {
        Ok(t) => eprintln!(
            "{} -> {}\n\tdecode: {} | demosaic: {} | color: {} | encode: {} | total: {}",
            frame.job.input.display(),
            frame.job.output.display(),
            format_duration(t.decode),
            format_duration(t.demosaic),
            format_duration(t.color),
            format_duration(t.encode),
            format_duration(t.decode + t.demosaic + t.color + t.encode)
        ),
        Err(e) => eprintln!("warning: {}: {e:#}", frame.job.input.display()),
    }
}
fn select_backend(
    name: &str,
    gpu_memory_limit: Option<vkdemosaic_core::memory::MemoryPolicy>,
) -> Result<Box<dyn vkdemosaic_core::backend::ComputeBackend>> {
    if name == "cpu" {
        return Ok(Box::new(vkdemosaic_core::backend::CpuBackend));
    }
    #[cfg(feature = "vulkan")]
    {
        if name == "gpu" {
            let mut gpu = vkdemosaic_vulkan::VulkanBackend::new()?;
            if let Some(limit) = gpu_memory_limit {
                gpu = gpu.with_memory_policy(limit)?;
            }
            eprintln!("Vulkan adapter: {}", gpu.adapter_name());
            return Ok(Box::new(gpu));
        }
        let mut auto = vkdemosaic_vulkan::AutoBackend::new();
        if let Some(limit) = gpu_memory_limit
            && let Some(gpu) = auto.gpu.take()
        {
            auto.gpu = Some(gpu.with_memory_policy(limit)?);
        }
        if let Some(gpu) = &auto.gpu {
            eprintln!("Vulkan adapter: {}", gpu.adapter_name());
        }
        Ok(Box::new(auto))
    }
    #[cfg(not(feature = "vulkan"))]
    {
        ensure!(
            gpu_memory_limit.is_none(),
            "this binary was built without Vulkan support"
        );
        ensure!(
            name != "gpu",
            "this binary was built without Vulkan support"
        );
        Ok(Box::new(vkdemosaic_core::backend::CpuBackend))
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
fn main() -> std::process::ExitCode {
    let cli = Cli::parse_from(normalized_cli_args(std::env::args_os()));
    if cli.algorithms_info {
        print!("{}", include_str!("../../../docs/ALGORITHMS.md"));
        return std::process::ExitCode::SUCCESS;
    }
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
    fn duration_units_change_at_one_second() {
        assert_eq!(format_duration(Duration::ZERO), "0.000ms");
        assert_eq!(format_duration(Duration::from_micros(29_500)), "29.500ms");
        assert_eq!(format_duration(Duration::from_micros(999_999)), "999.999ms");
        assert_eq!(format_duration(Duration::from_secs(1)), "1.000s");
        assert_eq!(format_duration(Duration::from_millis(1250)), "1.250s");
    }
    #[test]
    fn scheduling_defaults_and_overrides_parse() {
        let defaults = Cli::try_parse_from(["vkdemosaic", "frame.DNG"]).unwrap();
        assert_eq!(defaults.algorithm, "dwi");
        assert_eq!(defaults.crop, "active");
        assert_eq!(defaults.gamut, "native");
        assert_eq!(defaults.sample_type, "half");
        assert_eq!(defaults.compression, "zips");
        assert!(defaults.white_balance.is_none());
        assert!(!defaults.overwrite && defaults.cfa.is_none());
        assert_eq!(defaults.encode_blocks, None);
        assert_eq!(defaults.gpu_memory_limit, None);
        assert_eq!(
            defaults.memory_limit,
            vkdemosaic_core::memory::MemoryPolicy::Auto
        );
        assert_eq!(defaults.parallel, 4);
        assert_eq!(defaults.threads, None);
        let explicit = Cli::try_parse_from([
            "vkdemosaic",
            "frame.DNG",
            "--encode-blocks",
            "16",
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
        assert_eq!(explicit.encode_blocks, Some(16));
        assert_eq!(
            explicit.memory_limit,
            vkdemosaic_core::memory::MemoryPolicy::Fixed(1024 * 1024 * 1024)
        );
        assert_eq!(explicit.parallel, 12);
        assert_eq!(explicit.threads, Some(8));
        assert_eq!(
            explicit.gpu_memory_limit,
            Some(vkdemosaic_core::memory::MemoryPolicy::Fixed(
                512 * 1024 * 1024
            ))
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
            .chain(transfer::REGISTRY.iter().map(|t| t.name()))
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
            "--algorithms-info",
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
        ] {
            assert!(!help.contains(removed), "help contains {removed}");
        }
        assert!(
            Cli::try_parse_from(["vkdemosaic", "frame.DNG", "--algorithm", "invalid"]).is_err()
        );
        let error = Cli::try_parse_from(["vkdemosaic"]).err().unwrap();
        assert!(error.to_string().contains("--demosaic-transfer"));
    }
    #[test]
    fn positional_inputs_and_one_output_switch_replace_legacy_switches() {
        let cli =
            Cli::try_parse_from(["vkdemosaic", "one.DNG", "two.DNG", "-o", "renders"]).unwrap();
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
        ] {
            assert!(Cli::try_parse_from(["vkdemosaic", option, "raw"]).is_err());
        }
        for old_command in ["convert", "list"] {
            assert_eq!(
                Cli::try_parse_from(["vkdemosaic", old_command])
                    .unwrap()
                    .paths,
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
            "vkdemosaic",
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
        let named = ["vkdemosaic", "--gamut", "egamut2", "frame.DNG"];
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
            "vkdemosaic",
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
        for (option, value) in [("-a", "ri"), ("-h", "opposed")] {
            assert!(
                Cli::try_parse_from(["vkdemosaic", "--cfa", option, value, "frame.DNG"]).is_err()
            );
        }
        let cfa =
            Cli::try_parse_from(["vkdemosaic", "--cfa", "-c", "default", "frame.DNG"]).unwrap();
        assert_eq!(cfa.compression, "zips");
        assert_eq!(cfa.crop, "default");
        assert!(cfa.white_balance.is_none());
        assert_eq!(cfa.cfa, Some(CfaMode::Normalized));
        for (args, mode) in [
            (["--cfa", "1"], CfaMode::Raw),
            (["--cfa=3", "-c"], CfaMode::WhiteBalanced),
            (["--cfa", "4"], CfaMode::Gamut),
        ] {
            let mut argv = vec!["vkdemosaic"];
            argv.extend(args);
            argv.push(if args[1] == "-c" { "none" } else { "frame.DNG" });
            if args[1] == "-c" {
                argv.push("frame.DNG");
            }
            assert_eq!(Cli::try_parse_from(argv).unwrap().cfa, Some(mode));
        }
        assert_eq!(
            Cli::try_parse_from(["vkdemosaic", "frame.DNG"])
                .unwrap()
                .cfa,
            None
        );
        for bad in ["0", "5", "x"] {
            assert!(
                Cli::try_parse_from(["vkdemosaic", &format!("--cfa={bad}"), "frame.DNG"]).is_err()
            );
        }
        let balanced =
            Cli::try_parse_from(["vkdemosaic", "--cfa=3", "-w", "5600k", "frame.DNG"]).unwrap();
        assert!(balanced.white_balance.is_some());
    }

    #[test]
    fn highlight_has_short_h_and_help_is_long_only() {
        let cli = Cli::try_parse_from(["vkdemosaic", "-h", "opposed", "frame.DNG"]).unwrap();
        assert_eq!(cli.highlight, "opposed");
        let help = Cli::try_parse_from(["vkdemosaic", "--help"]).err().unwrap();
        assert_eq!(help.kind(), clap::error::ErrorKind::DisplayHelp);
        let text = Cli::command().render_long_help().to_string();
        assert!(text.contains("-h, --highlight") && text.contains("--help"));
        assert!(!text.contains("-h, --help"));
        assert!(!text.contains("(camera native RGB)") && !text.contains("(DaVinci"));
    }
}
