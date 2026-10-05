mod inputs;
use anyhow::{Result, ensure};
use clap::{CommandFactory, Parser, builder::PossibleValuesParser};
use std::{path::PathBuf, sync::atomic::Ordering};
use vkdemosaic_core::{
    algorithms,
    color::{camera::WhiteBalance, gamut::Gamut},
    develop::{CropMode, DevelopOptions},
    encoding::{ExrCompression, ExrSettings},
    highlight,
    scheduling::{self, ScheduleOptions},
    transfer,
};
#[derive(Parser)]
#[command(
    version,
    about = "Scene-linear camera RAW development",
    arg_required_else_help = true
)]
struct Cli {
    #[arg(long,default_value="auto",value_parser=["auto","cpu","vulkan"])]
    backend: String,
    #[arg(
        value_name = "INPUT",
        help = "Raw files, recursive directories, or quoted shell-style globs"
    )]
    paths: Vec<PathBuf>,
    #[arg(long,action=clap::ArgAction::Append)]
    files_from: Vec<PathBuf>,
    #[arg(
        short = 'o',
        long,
        value_name = "PATH",
        help = "Destination file or directory; default is the current directory"
    )]
    output: Option<PathBuf>,
    #[arg(
        long,
        help = "Crop to the DNG active area; default includes all decoded sensor pixels"
    )]
    crop_active_area: bool,
    #[arg(long, default_value = "gdwi", value_parser = PossibleValuesParser::new(algorithms::REGISTRY.iter().map(|a| a.name()).collect::<Vec<_>>()))]
    algorithm: String,
    #[arg(long, default_value = "srgb", value_parser = PossibleValuesParser::new(transfer::REGISTRY.iter().map(|t| t.name()).collect::<Vec<_>>()))]
    demosaic_transfer: String,
    #[arg(long,default_value="as-shot",value_parser=["as-shot","none","gains","kelvin"])]
    white_balance: String,
    #[arg(long,num_args=3,value_names=["R","G","B"],allow_hyphen_values=true)]
    gains: Option<Vec<f64>>,
    #[arg(long)]
    kelvin: Option<f64>,
    #[arg(
        long,
        default_value_t = 0.,
        allow_hyphen_values = true,
        help = "Signed CIE 1960 delta uv; positive toward green"
    )]
    tint: f64,
    #[arg(long, default_value = "blend", value_parser = PossibleValuesParser::new(highlight::REGISTRY.iter().map(|h| h.name()).collect::<Vec<_>>()))]
    highlight: String,
    #[arg(long, default_value = "camera", value_parser = PossibleValuesParser::new(std::iter::once("camera").chain(Gamut::BUILTIN_NAMES.iter().copied()).collect::<Vec<_>>()))]
    gamut: String,
    #[arg(long, conflicts_with = "gamut")]
    gamut_file: Option<PathBuf>,
    #[arg(long, default_value = "dwaa", value_parser = PossibleValuesParser::new(ExrCompression::ALL.map(|c| c.name())))]
    compression: String,
    #[arg(long, default_value_t = 45.)]
    dwa_level: f32,
    #[arg(
        long,
        help = "Maximum concurrent EXR blocks; default adapts to CPU workers and memory budget"
    )]
    encode_blocks: Option<usize>,
    #[arg(long,default_value="4GiB",value_parser=inputs::bytes)]
    memory_limit: usize,
    #[arg(long, default_value_t = 4)]
    max_inflight: usize,
    #[arg(long, help = "CPU workers; default uses all available logical threads")]
    threads: Option<usize>,
    #[arg(long, conflicts_with = "skip_existing")]
    overwrite: bool,
    #[arg(long)]
    skip_existing: bool,
    #[arg(long)]
    fail_fast: bool,
}
fn convert(c: Cli) -> Result<()> {
    let paths = inputs::discover(&c.paths, &c.files_from)?;
    let (jobs, skipped) = inputs::jobs(&paths, c.output.as_deref(), c.overwrite, c.skip_existing)?;
    ensure!(
        c.gains.is_none() || c.white_balance == "gains",
        "--gains requires --white-balance gains"
    );
    ensure!(
        c.kelvin.is_none() || c.white_balance == "kelvin",
        "--kelvin requires --white-balance kelvin"
    );
    ensure!(
        c.tint == 0. || c.white_balance == "kelvin",
        "--tint requires --white-balance kelvin"
    );
    let white_balance = match c.white_balance.as_str() {
        "as-shot" => WhiteBalance::AsShot,
        "none" => WhiteBalance::None,
        "gains" => {
            let v = c
                .gains
                .ok_or_else(|| anyhow::anyhow!("--white-balance gains requires --gains R G B"))?;
            WhiteBalance::Gains([v[0], v[1], v[2]])
        }
        "kelvin" => WhiteBalance::Temperature {
            kelvin: c
                .kelvin
                .ok_or_else(|| anyhow::anyhow!("--white-balance kelvin requires --kelvin"))?,
            tint: c.tint,
        },
        _ => unreachable!(),
    };
    let gamut = if let Some(p) = c.gamut_file {
        Some(Gamut::load(&p)?)
    } else if c.gamut == "camera" {
        None
    } else {
        Some(Gamut::builtin(&c.gamut)?)
    };
    let options = DevelopOptions {
        algorithm: algorithms::lookup(&c.algorithm)?,
        demosaic_transfer: transfer::lookup(&c.demosaic_transfer)?,
        white_balance,
        highlight: highlight::lookup(&c.highlight)?,
        gamut,
        crop: if c.crop_active_area {
            CropMode::ActiveArea
        } else {
            CropMode::Full
        },
    };
    let settings = ExrSettings {
        compression: ExrCompression::parse(&c.compression)?,
        dwa_level: c.dwa_level,
        overwrite: c.overwrite,
        parallel_blocks: c.encode_blocks,
    };
    let mut schedule = ScheduleOptions {
        memory_limit: c.memory_limit,
        max_inflight: c.max_inflight,
        fail_fast: c.fail_fast,
        ..Default::default()
    };
    if let Some(n) = c.threads {
        schedule.threads = n;
    }
    let cancellation = schedule.cancellation.clone();
    ctrlc::set_handler(move || cancellation.store(true, Ordering::Relaxed))?;
    let backend = select_backend(&c.backend)?;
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
        "Elapsed {:.3}s; peak reserved {:.1} MiB / {} frames",
        report.elapsed.as_secs_f64(),
        report.peak_reserved_bytes as f64 / 1048576.,
        report.peak_inflight
    );
    ensure!(
        failures == 0 && !schedule.cancellation.load(Ordering::Relaxed),
        "batch failed ({failures} frame errors)"
    );
    Ok(())
}
fn print_frame(frame: &scheduling::FrameReport) {
    match &frame.result {
        Ok(t) => eprintln!(
            "{} -> {}: decode {:.3}s, demosaic {:.3}s, color {:.3}s, encode {:.3}s",
            frame.job.input.display(),
            frame.job.output.display(),
            t.decode.as_secs_f64(),
            t.demosaic.as_secs_f64(),
            t.color.as_secs_f64(),
            t.encode.as_secs_f64()
        ),
        Err(e) => eprintln!("{}: {e:#}", frame.job.input.display()),
    }
}
fn select_backend(name: &str) -> Result<Box<dyn vkdemosaic_core::backend::ComputeBackend>> {
    if name == "cpu" {
        return Ok(Box::new(vkdemosaic_core::backend::CpuBackend));
    }
    #[cfg(feature = "vulkan")]
    {
        if name == "vulkan" {
            let gpu = vkdemosaic_vulkan::VulkanBackend::new()?;
            eprintln!("Vulkan adapter: {}", gpu.adapter_name());
            return Ok(Box::new(gpu));
        }
        let auto = vkdemosaic_vulkan::AutoBackend::new();
        if let Some(gpu) = &auto.gpu {
            eprintln!("Vulkan adapter: {}", gpu.adapter_name());
        }
        Ok(Box::new(auto))
    }
    #[cfg(not(feature = "vulkan"))]
    {
        ensure!(
            name != "vulkan",
            "this binary was built without Vulkan support"
        );
        Ok(Box::new(vkdemosaic_core::backend::CpuBackend))
    }
}
fn main() -> std::process::ExitCode {
    let cli = Cli::parse();
    if cli.paths.is_empty() && cli.files_from.is_empty() {
        Cli::command().print_help().expect("write help");
        return std::process::ExitCode::SUCCESS;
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
    fn scheduling_defaults_and_overrides_parse() {
        let defaults = Cli::try_parse_from(["vkdemosaic", "frame.DNG"]).unwrap();
        assert_eq!(defaults.encode_blocks, None);
        assert_eq!(
            defaults.memory_limit,
            ScheduleOptions::default().memory_limit
        );
        assert_eq!(defaults.max_inflight, 4);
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
            "--max-inflight",
            "12",
        ])
        .unwrap();
        assert_eq!(explicit.encode_blocks, Some(16));
        assert_eq!(explicit.memory_limit, 1024 * 1024 * 1024);
        assert_eq!(explicit.max_inflight, 12);
        assert_eq!(explicit.threads, Some(8));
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
        for option in ["--glob", "--out-dir"] {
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
        assert!(help.contains("-o, --output"));
    }
}
