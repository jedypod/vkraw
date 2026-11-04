//! cargo run --release -p vkraw-vulkan --example benchmark -- dwi,mlri synthetic 5 --profile
//!
//! With `--profile`, each GPU demosaic asks for GPU timing and its profile
//! is printed: per-stage GPU times, host intervals and the arena's ledger.
//!
//! With `--lanes N`, develop the frame `repeats` times (half output with the
//! colour epilogue), first one at a time and then from N threads, and report
//! both wall times: the develop stage's throughput when one frame's download
//! is copied out while the next frame records and computes. With
//! `--preview`, time decode and develop of the RAW file through the
//! scheduler's preview path instead, timed on the GPU with `--profile`,
//! which also prints the last preview's trace.
use anyhow::Context;
use std::{
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};
use vkraw_core::{
    algorithms,
    backend::{ComputeBackend, CpuBackend, Route},
    color::processing::PixelColor,
    develop::DevelopOptions,
    encoding::{ExrSampleType, ExrSettings},
    image::{BayerPattern, CfaImage, Linear, Plane, Size},
    raw, scheduling,
    transfer::{self, LOG},
};
use vkraw_vulkan::VulkanBackend;

/// Time `repeats` previews of the file `source` through the scheduler's
/// preview path, which decodes and develops one frame in memory.
fn preview_latency(
    gpu: &VulkanBackend,
    names: &str,
    source: &Path,
    repeats: usize,
    gpu_timing: bool,
) -> anyhow::Result<()> {
    let schedule = scheduling::ScheduleOptions::default();
    let shared = scheduling::SharedResources::new(&schedule)?;
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    println!("algorithm,previews,median_ms,min_ms");
    for name in names.split(',') {
        let algorithm = algorithms::lookup(name)?;
        let options = DevelopOptions {
            algorithm: algorithms::configure(algorithm, &algorithm.setting_values())?,
            gpu_timing,
            ..Default::default()
        };
        let mut times = Vec::new();
        let mut trace = None;
        for _ in 0..=repeats {
            let start = Instant::now();
            let preview = scheduling::develop_preview(
                &source.into(),
                &options,
                &ExrSettings::default(),
                &schedule,
                gpu,
                &shared,
                &cancel,
                None,
                |_| Ok(((), 0)),
                |_| {},
            )?;
            times.push(start.elapsed().as_secs_f64() * 1000.);
            trace = Some(preview.timings.trace);
        }
        if gpu_timing && let Some(trace) = trace {
            eprintln!("TRACE {name} {trace:#?}");
        }
        // The first preview compiles and allocates; report warm ones.
        let mut warm = times.split_off(1);
        warm.sort_by(f64::total_cmp);
        println!("{name},{repeats},{:.1},{:.1}", warm[repeats / 2], warm[0]);
    }
    Ok(())
}
/// Develop `input` `frames` times from one thread, then from `lanes`.
fn develop_throughput(
    gpu: &VulkanBackend,
    names: &str,
    input: &CfaImage<Linear>,
    frames: usize,
    lanes: usize,
) -> anyhow::Result<()> {
    let identity = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let color = PixelColor::new([1.; 3], identity);
    println!("algorithm,frames,lanes,serial_ms,overlapped_ms,speedup");
    for name in names.split(',') {
        let algorithm = algorithms::lookup(name)?;
        let develop = || -> anyhow::Result<()> {
            gpu.try_develop(algorithm, input, &LOG, &color, ExrSampleType::Half)?
                .context("no device route")?;
            Ok(())
        };
        develop()?;
        let run = |threads: usize| -> anyhow::Result<f64> {
            let next = AtomicUsize::new(0);
            let start = Instant::now();
            std::thread::scope(|scope| {
                let workers: Vec<_> = (0..threads)
                    .map(|_| {
                        scope.spawn(|| -> anyhow::Result<()> {
                            while next.fetch_add(1, Ordering::Relaxed) < frames {
                                develop()?;
                            }
                            Ok(())
                        })
                    })
                    .collect();
                workers.into_iter().try_for_each(|worker| {
                    worker
                        .join()
                        .map_err(|_| anyhow::anyhow!("develop worker panicked"))?
                })
            })?;
            Ok(start.elapsed().as_secs_f64() * 1000.)
        };
        let serial = run(1)?;
        let overlapped = run(lanes)?;
        println!(
            "{name},{frames},{lanes},{serial:.1},{overlapped:.1},{:.2}",
            serial / overlapped
        );
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let names = args.first().map_or("dwi", String::as_str);
    let source = args.get(1).map_or("synthetic", String::as_str);
    let repeats = args.get(2).map_or(Ok(5), |v| v.parse::<usize>())?;
    anyhow::ensure!(repeats > 0, "repeats must be positive");
    let profiling = args.iter().any(|s| s == "--profile");
    let gpu_only = args.iter().any(|s| s == "--gpu-only");
    let dump = args
        .windows(2)
        .find(|v| v[0] == "--dump")
        .map(|v| Path::new(&v[1]));
    let mut reference = None;
    let gpu = VulkanBackend::new()?;
    if args.iter().any(|s| s == "--preview") {
        return preview_latency(&gpu, names, Path::new(source), repeats, profiling);
    }
    let demosaic =
        |algorithm, input| gpu.demosaic_routed(algorithm, input, &mut Route::timed(profiling));
    let input = if source == "synthetic" {
        let pattern = BayerPattern::Rggb;
        CfaImage::new(
            Plane::from_fn(Size::new(1024, 768)?, |x, y| {
                let edge = if x > y * 4 / 3 { 0.4 } else { 0.05 };
                edge + [0.1, 0.2, 0.3][pattern.channel(x, y)]
                    + ((x * 17 + y * 31) % 97) as f32 * 0.001
            }),
            pattern,
        )?
    } else {
        raw::load(Path::new(source))?.mosaic
    };
    if let Some(lanes) = args.windows(2).find(|v| v[0] == "--lanes") {
        let lanes = lanes[1].parse::<usize>()?;
        anyhow::ensure!(lanes > 0, "lanes must be positive");
        return develop_throughput(&gpu, names, &input, repeats, lanes);
    }
    let input = transfer::encode_bayer(input, &LOG);
    eprintln!(
        "{}; {}x{}; log; {repeats} warm repetitions",
        gpu.adapter_name(),
        input.size().width,
        input.size().height
    );
    println!(
        "algorithm,cpu_cold_ms,gpu_cold_ms,cpu_warm_median_ms,gpu_warm_median_ms,max_linear_error,admitted_bytes"
    );
    if gpu_only {
        eprintln!("GPU-only: error compares warm output to cold GPU output, not CPU reference");
    }
    for name in names.split(',') {
        let algorithm = algorithms::lookup(name)?;
        anyhow::ensure!(
            gpu.supports(algorithm),
            "{name} requires unavailable GPU capabilities"
        );
        let start = Instant::now();
        if !gpu_only {
            let _ = CpuBackend.demosaic(algorithm, &input)?;
        }
        let cpu_cold = if gpu_only {
            f64::NAN
        } else {
            start.elapsed().as_secs_f64() * 1000.
        };
        let start = Instant::now();
        let cold = demosaic(algorithm, &input)?;
        let gpu_cold = start.elapsed().as_secs_f64() * 1000.;
        if gpu_only {
            let linear = transfer::decode_rgb(cold, &LOG);
            if let Some(path) = dump {
                let values: Vec<f32> = linear
                    .planes()
                    .iter()
                    .flat_map(|p| p.data().iter().copied())
                    .collect();
                std::fs::write(path, bytemuck::cast_slice(&values))?;
            }
            reference = Some(linear);
        }
        if let Some(profile) = gpu.last_benchmark_profile() {
            eprintln!("PROFILE cold {name} {profile:?}");
        }
        let (mut cpu_times, mut gpu_times) = (Vec::new(), Vec::new());
        let mut error = 0_f32;
        for _ in 0..repeats {
            let start = Instant::now();
            let expected = if gpu_only {
                None
            } else {
                Some(CpuBackend.demosaic(algorithm, &input)?)
            };
            cpu_times.push(if gpu_only {
                f64::NAN
            } else {
                start.elapsed().as_secs_f64() * 1000.
            });
            let start = Instant::now();
            let actual = demosaic(algorithm, &input)?;
            gpu_times.push(start.elapsed().as_secs_f64() * 1000.);
            if let Some(profile) = gpu.last_benchmark_profile() {
                eprintln!("PROFILE warm {name} {profile:?}");
            }
            let expected = expected.map(|v| transfer::decode_rgb(v, &LOG));
            let expected = expected.as_ref().or(reference.as_ref()).unwrap();
            let actual = transfer::decode_rgb(actual, &LOG);
            for (a, b) in actual
                .planes()
                .iter()
                .flat_map(|p| p.data())
                .zip(expected.planes().iter().flat_map(|p| p.data()))
            {
                error = error.max((a - b).abs());
            }
        }
        cpu_times.sort_by(f64::total_cmp);
        gpu_times.sort_by(f64::total_cmp);
        println!(
            "{name},{cpu_cold:.3},{gpu_cold:.3},{:.3},{:.3},{error:.9},{}",
            cpu_times[repeats / 2],
            gpu_times[repeats / 2],
            gpu.working_bytes(input.size(), algorithm)?
        );
    }
    Ok(())
}
