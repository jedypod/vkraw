//! `vkraw recompress` subcommand: recompress RAW/DNG/MLV/ProRes RAW files and
//! sequences into compact DNGs with optional XLog bit-depth quantization,
//! BaselineExposure updates, and sidecar copying.

use anyhow::{Context, Result, bail, ensure};
use clap::{CommandFactory, Parser, ValueEnum};
use std::{
    collections::{HashMap, HashSet},
    ffi::OsString,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use vkraw_app::{
    discovery::{self, DiscoveredInput},
    output::{self, Action, Collisions, Destination},
    sequence,
    sequence_name::{self, Naming, Template},
    settings::Existing,
    sidecars::{self, SidecarScope},
};
use vkraw_core::{
    dng::{
        self, BaselineExposurePolicy, BatchJob, BatchOutcome, Compression, Quantization,
        RecompressOptions, SequenceEncoding,
    },
    memory::MemoryPolicy,
    scheduling::{ScheduleOptions, SharedResources},
};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CodecArg {
    Lj92,
    Jxl,
    Uncompressed,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum BitDepthArg {
    Source,
    #[value(name = "16")]
    Bits16,
    #[value(name = "14")]
    Bits14,
    #[value(name = "12")]
    Bits12,
    #[value(name = "10")]
    Bits10,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum LinearizationArg {
    Auto,
    Log,
    None,
}

#[derive(Parser, Debug)]
#[command(
    name = "vkraw recompress",
    about = "Recompress RAW/DNG/MLV/ProRes RAW files and sequences to compact DNG",
    arg_required_else_help = true,
    next_line_help = true
)]
struct RecompressCli {
    #[arg(
        value_name = "INPUT",
        help = "RAW files, clip files (MLV, ProRes RAW), directories (searched recursively), or quoted globs"
    )]
    paths: Vec<PathBuf>,

    #[arg(
        short = 'o',
        long,
        value_name = "PATH",
        help_heading = "Output",
        help = "Output DNG file, or a directory for one DNG per input [default: current directory]"
    )]
    output: Option<PathBuf>,

    #[arg(
        short = 'O',
        long,
        help_heading = "Output",
        help = "Overwrite existing output DNGs and sidecars instead of skipping them"
    )]
    overwrite: bool,

    #[arg(
        short = 'c',
        long,
        default_value = "lj92",
        value_enum,
        help_heading = "Compression",
        help = "DNG compression codec"
    )]
    compression: CodecArg,

    #[arg(
        short = 'b',
        long,
        default_value = "source",
        value_enum,
        help_heading = "Compression",
        help = "Target bit depth (source keeps the original bit depth)"
    )]
    bit_depth: BitDepthArg,

    #[arg(
        long,
        default_value = "auto",
        value_enum,
        help_heading = "Compression",
        help = "Linearization table mode when reducing bit depth (auto = XLog when compressing, none = linear)"
    )]
    linearization: LinearizationArg,

    #[arg(
        long,
        default_value_t = 7,
        value_name = "1..7",
        help_heading = "Compression",
        help = "LJ92 lossless JPEG predictor (1–7)"
    )]
    predictor: u8,

    #[arg(
        long,
        default_value_t = 0.0,
        value_name = "DIST",
        help_heading = "JPEG XL",
        help = "JPEG XL butteraugli distance (0 = lossless modular, >0 = lossy 16-bit XYB)"
    )]
    jxl_distance: f32,

    #[arg(
        long,
        default_value_t = 3,
        value_name = "1..9",
        help_heading = "JPEG XL",
        help = "JPEG XL encoder effort (1–9; 3 is the lossless speed/size sweet spot)"
    )]
    jxl_effort: u8,

    #[arg(
        long,
        default_value_t = 4,
        value_name = "1..4",
        help_heading = "JPEG XL",
        help = "JPEG XL decoding speed for lossy compression (1–4)"
    )]
    jxl_decode_speed: u8,

    #[arg(
        long,
        allow_hyphen_values = true,
        value_name = "EV",
        help_heading = "Metadata",
        help = "Set DNG BaselineExposure to this absolute EV (omitted preserves source tag)"
    )]
    baseline_exposure: Option<f64>,

    #[arg(
        long,
        help_heading = "Metadata",
        help = "Write an embedded RGB thumbnail in IFD0 (off by default)"
    )]
    thumbnail: bool,

    #[arg(
        long,
        help_heading = "Metadata",
        help = "Write a JPEG preview SubIFD (off by default)"
    )]
    preview: bool,

    #[arg(
        long,
        default_value_t = true,
        action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new(),
        help_heading = "Output",
        help = "Copy recognized sidecar files (.wav, .xmp, .gcsv, .json, .pp3, .cube, .txt)"
    )]
    copy_sidecars: bool,

    #[arg(
        long,
        help_heading = "Output",
        help = "Disable detection of image sequences with trailing frame numbers"
    )]
    no_sequences: bool,

    #[arg(
        long,
        value_name = "TEMPLATE",
        help_heading = "Output",
        help = "Rename sequence frames using a template (default preserves original DNG filenames)"
    )]
    sequence_name: Option<String>,

    #[arg(
        long,
        value_name = "N|auto",
        help_heading = "Output",
        help = "First output frame number when renaming sequences"
    )]
    start_frame: Option<String>,

    #[arg(
        long,
        help_heading = "Output",
        help = "Leave file modification times as the write time instead of capture time"
    )]
    ignore_capture_time: bool,

    #[arg(
        short = 'p',
        long,
        value_name = "N",
        help_heading = "Performance",
        help = "Maximum frames in flight concurrently [default: 4]"
    )]
    parallel: Option<usize>,

    #[arg(
        long,
        value_name = "N",
        help_heading = "Performance",
        help = "Compute thread count [default: all cores]"
    )]
    threads: Option<usize>,

    #[arg(
        long,
        value_name = "SIZE",
        help_heading = "Performance",
        help = "Host memory budget (e.g. 4G, auto)"
    )]
    memory_limit: Option<String>,
}

pub fn run(args: Vec<OsString>) -> Result<()> {
    let cli = RecompressCli::parse_from(args);
    if cli.paths.is_empty() {
        RecompressCli::command().print_help()?;
        return Ok(());
    }
    execute(cli)
}

fn build_options(cli: &RecompressCli) -> Result<RecompressOptions> {
    let compression = match cli.compression {
        CodecArg::Lj92 => Compression::Lj92 {
            predictor: cli.predictor,
        },
        CodecArg::Jxl => {
            if cli.jxl_distance == 0.0 {
                Compression::JxlLossless {
                    effort: cli.jxl_effort,
                }
            } else {
                Compression::JxlLossy {
                    distance: cli.jxl_distance,
                    effort: cli.jxl_effort,
                    decode_speed: cli.jxl_decode_speed,
                }
            }
        }
        CodecArg::Uncompressed => Compression::Uncompressed,
    };

    let quantization = match cli.bit_depth {
        BitDepthArg::Source => {
            ensure!(
                matches!(cli.linearization, LinearizationArg::Auto),
                "--linearization requires an explicit --bit-depth (10, 12, 14, or 16)"
            );
            Quantization::Preserve
        }
        depth => {
            let bits = match depth {
                BitDepthArg::Bits16 => 16,
                BitDepthArg::Bits14 => 14,
                BitDepthArg::Bits12 => 12,
                BitDepthArg::Bits10 => 10,
                BitDepthArg::Source => unreachable!(),
            };
            match cli.linearization {
                LinearizationArg::Auto => Quantization::Auto { bits },
                LinearizationArg::Log => Quantization::XLog { bits },
                LinearizationArg::None => Quantization::Linear { bits },
            }
        }
    };

    let baseline_exposure = match cli.baseline_exposure {
        Some(ev) => BaselineExposurePolicy::Set(ev),
        None => BaselineExposurePolicy::Preserve,
    };

    let options = RecompressOptions {
        compression,
        quantization,
        baseline_exposure,
        thumbnail: cli.thumbnail,
        preview: cli.preview,
        overwrite: cli.overwrite,
        capture_time: !cli.ignore_capture_time,
        verify_digest: true,
    };
    options.validate()?;
    if options.compression.is_jxl() {
        dng::jxl_available().context("JPEG XL compression requires libjxl >= 0.11 (set RAWLER_LIBJXL if installed under another soname)")?;
    }
    Ok(options)
}

fn parse_start(text: Option<&str>) -> Result<Option<u64>> {
    match text {
        None => Ok(None),
        Some(s) if s.eq_ignore_ascii_case("auto") => Ok(None),
        Some(s) => {
            Ok(Some(s.parse::<u64>().with_context(|| {
                format!("invalid --start-frame value {s:?}")
            })?))
        }
    }
}

fn parse_memory_policy(text: Option<&str>) -> Result<MemoryPolicy> {
    match text {
        None => Ok(MemoryPolicy::default()),
        Some(s) => vkraw_app::units::memory_policy(s),
    }
}

fn apply_dng_names(
    inputs: &mut [DiscoveredInput],
    sequences: &[sequence::Sequence<usize>],
    explicit_template: Option<&str>,
    start: Option<u64>,
) -> Result<()> {
    let preserve = explicit_template.is_none() && start.is_none();
    let template = match explicit_template {
        Some(t) => Template::parse(t)?,
        None => Template::parse(sequence_name::DEFAULT)?,
    };
    let naming = Naming {
        template,
        start,
        extension: "dng",
    };
    let groups = sequence_name::groups(sequences, Some);
    sequence_name::apply_dng(inputs, &naming, &groups, preserve)
}

fn execute(cli: RecompressCli) -> Result<()> {
    let options = build_options(&cli)?;
    let start = parse_start(cli.start_frame.as_deref())?;
    let memory_policy = parse_memory_policy(cli.memory_limit.as_deref())?;

    let mut inputs = discovery::discover(&cli.paths)?;
    ensure!(!inputs.is_empty(), "no supported RAW inputs found");

    let sequences = sequence::detect(
        inputs
            .iter()
            .enumerate()
            .filter(|(_, i)| !cli.no_sequences || i.source.index.is_some())
            .map(|(i, input)| (i, input.located.as_path(), input.source.index)),
    );

    apply_dng_names(&mut inputs, &sequences, cli.sequence_name.as_deref(), start)?;

    let destination = match cli.output.as_deref() {
        Some(p) if inputs.len() == 1 && !p.is_dir() && p.extension().is_some() => {
            Destination::File(p)
        }
        Some(p) => Destination::Directory(p),
        None => Destination::Directory(Path::new(".")),
    };
    let existing = if cli.overwrite {
        Existing::Replace
    } else {
        Existing::Skip
    };

    let plan = output::plan(&inputs, destination, existing, Collisions::Reject)?;

    // Map each input index to its sequence index (if any).
    let mut seq_of: HashMap<usize, usize> = HashMap::new();
    for (seq_idx, seq) in sequences.iter().enumerate() {
        for m in &seq.members {
            seq_of.insert(m.id, seq_idx);
        }
    }

    // Plan sidecar copies alongside frame outputs (rejecting any collision up front).
    let planned_sidecars = if cli.copy_sidecars {
        let mut scopes = Vec::new();
        let mut handled_seqs = HashSet::new();
        for (i, (input, entry)) in inputs.iter().zip(&plan.entries).enumerate() {
            let Some(src_dir) = input.source.path.parent() else {
                continue;
            };
            let Some(dst_dir) = entry.output.parent() else {
                continue;
            };
            if let Some(&seq_idx) = seq_of.get(&i) {
                if handled_seqs.insert(seq_idx) && !sequences[seq_idx].key.clip {
                    scopes.push(SidecarScope {
                        src_dir: src_dir.to_path_buf(),
                        dst_dir: dst_dir.to_path_buf(),
                        only_matching_files: None,
                        group: Some(seq_idx),
                    });
                }
            } else {
                scopes.push(SidecarScope {
                    src_dir: src_dir.to_path_buf(),
                    dst_dir: dst_dir.to_path_buf(),
                    only_matching_files: Some(vec![input.source.path.clone()]),
                    group: None,
                });
            }
        }
        let frame_outputs: Vec<PathBuf> = plan.entries.iter().map(|e| e.output.clone()).collect();
        sidecars::plan(&scopes, &frame_outputs, cli.overwrite)?
    } else {
        Vec::new()
    };

    plan.create_directories()?;

    // Resolve one SequenceEncoding per sequence from its first readable frame.
    let mut seq_encodings: Vec<Option<Arc<SequenceEncoding>>> = vec![None; sequences.len()];
    if options.quantization != Quantization::Preserve {
        for (seq_idx, seq) in sequences.iter().enumerate() {
            for m in &seq.members {
                if let Ok(enc) = SequenceEncoding::resolve_from_source(
                    &inputs[m.id].source,
                    options.quantization,
                ) {
                    seq_encodings[seq_idx] = Some(Arc::new(enc));
                    break;
                }
            }
        }
    }

    let mut jobs = Vec::new();
    let mut job_seq: Vec<Option<usize>> = Vec::new();
    let mut skipped = 0usize;
    let mut succeeded_seqs: HashSet<usize> = HashSet::new();

    for (i, entry) in plan.entries.iter().enumerate() {
        let sidx = seq_of.get(&i).copied();
        if entry.action == Action::Skip {
            skipped += 1;
            if let Some(s) = sidx {
                succeeded_seqs.insert(s);
            }
            continue;
        }
        jobs.push(BatchJob {
            source: entry.input.clone(),
            output: entry.output.clone(),
            options: options.clone(),
            sequence: sidx.and_then(|s| seq_encodings[s].clone()),
        });
        job_seq.push(sidx);
    }

    let cancel = Arc::new(AtomicBool::new(false));
    {
        let c = Arc::clone(&cancel);
        let _ = ctrlc::set_handler(move || {
            c.store(true, Ordering::Relaxed);
        });
    }

    let mut schedule = ScheduleOptions::default();
    if let Some(p) = cli.parallel {
        schedule.max_inflight = p;
    }
    if let Some(t) = cli.threads {
        schedule.threads = t;
    }
    schedule.memory_policy = memory_policy;
    if let MemoryPolicy::Fixed(limit) = memory_policy {
        schedule.memory_limit = limit;
    }
    let shared = SharedResources::new(&schedule)?;

    let total_write = jobs.len();
    let mut done = 0usize;
    let summary = dng::run_batch(&jobs, &shared, &cancel, |idx, outcome| {
        done += 1;
        let job = &jobs[idx];
        match outcome {
            BatchOutcome::Succeeded(r) => {
                if let Some(s) = job_seq[idx] {
                    succeeded_seqs.insert(s);
                }
                let pct = if r.input_bytes > 0 {
                    100.0 * (r.output_bytes as f64) / (r.input_bytes as f64)
                } else {
                    100.0
                };
                let ms = (r.decode + r.quantize + r.encode).as_secs_f64() * 1000.0;
                eprintln!(
                    "[{done}/{total_write}] {} -> {:.2} MB ({pct:.1}%, {}b, {ms:.0} ms)",
                    job.output.display(),
                    r.output_bytes as f64 / 1e6,
                    r.dst_bps,
                );
                for w in &r.warnings {
                    eprintln!("  warning: {w}");
                }
            }
            BatchOutcome::Failed(err) => {
                eprintln!("[{done}/{total_write}] FAILED {}: {err}", job.source);
            }
            BatchOutcome::Cancelled => {}
        }
    });

    let sc_summary = if !cancel.load(Ordering::Relaxed) && !planned_sidecars.is_empty() {
        sidecars::execute(&planned_sidecars, &succeeded_seqs, cli.overwrite)
    } else {
        sidecars::CopySummary::default()
    };
    for err in &sc_summary.errors {
        eprintln!("sidecar error: {err}");
    }

    let ratio = if summary.input_bytes > 0 {
        100.0 * (summary.output_bytes as f64) / (summary.input_bytes as f64)
    } else {
        0.0
    };
    eprintln!(
        "done: {} ok, {} skipped, {} failed, {} cancelled | {:.2} MB -> {:.2} MB ({ratio:.1}%) in {:.2}s{}",
        summary.succeeded,
        skipped,
        summary.failed,
        summary.cancelled,
        summary.input_bytes as f64 / 1e6,
        summary.output_bytes as f64 / 1e6,
        summary.elapsed.as_secs_f64(),
        if sc_summary.copied > 0 || sc_summary.skipped > 0 {
            format!(
                " | sidecars: {} copied, {} skipped",
                sc_summary.copied, sc_summary.skipped
            )
        } else {
            String::new()
        }
    );

    if summary.failed > 0 || !sc_summary.errors.is_empty() {
        bail!(
            "{} frame(s) and {} sidecar(s) failed",
            summary.failed,
            sc_summary.errors.len()
        );
    }
    if cancel.load(Ordering::Relaxed) {
        bail!("cancelled");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_recompress_flags_including_negative_baseline_exposure() {
        let cli = RecompressCli::try_parse_from([
            "vkraw recompress",
            "shot.dng",
            "-o",
            "out",
            "-c",
            "lj92",
            "-b",
            "10",
            "--baseline-exposure",
            "-1.5",
            "-p",
            "2",
        ])
        .unwrap();
        let opts = build_options(&cli).unwrap();
        assert_eq!(opts.compression, Compression::Lj92 { predictor: 7 });
        assert_eq!(opts.quantization, Quantization::Auto { bits: 10 });
        assert_eq!(opts.baseline_exposure, BaselineExposurePolicy::Set(-1.5));
        assert_eq!(cli.parallel, Some(2));
    }

    #[test]
    fn rejects_lossy_jxl_combined_with_bit_depth() {
        let cli = RecompressCli::try_parse_from([
            "vkraw recompress",
            "shot.dng",
            "-c",
            "jxl",
            "--jxl-distance",
            "0.5",
            "-b",
            "10",
        ])
        .unwrap();
        assert!(build_options(&cli).is_err());
    }
}
