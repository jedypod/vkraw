//! cargo run --release -p vkdemosaic-vulkan --example benchmark -- mhc,mlri synthetic 5 --profile
use std::{path::Path, time::Instant};
use vkdemosaic_core::{
    algorithms,
    backend::{ComputeBackend, CpuBackend},
    image::{BayerImage, BayerPattern, Plane, Size},
    raw,
    transfer::{self, SRGB},
};
use vkdemosaic_vulkan::VulkanBackend;

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let names = args.first().map_or("mhc", String::as_str);
    let source = args.get(1).map_or("synthetic", String::as_str);
    let repeats = args.get(2).map_or(Ok(5), |v| v.parse::<usize>())?;
    anyhow::ensure!(repeats > 0, "repeats must be positive");
    let profiling = args.iter().any(|s| s == "--profile");
    let gpu_only = args.iter().any(|s| s == "--gpu-only");
    let dump = args
        .windows(2)
        .find(|v| v[0] == "--dump")
        .map(|v| Path::new(&v[1]));
    let precision = args
        .windows(2)
        .find(|v| v[0] == "--gpu-precision")
        .map_or(Ok(vkdemosaic_vulkan::GpuPrecision::default()), |v| {
            v[1].parse()
        })?;
    let mut reference = None;
    let gpu = if profiling {
        VulkanBackend::new_profiled()?
    } else {
        VulkanBackend::new()?
    }
    .with_precision(precision);
    let input = if source == "synthetic" {
        let pattern = BayerPattern::Rggb;
        BayerImage::new(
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
    let input = transfer::encode_bayer(input, &SRGB);
    eprintln!(
        "{}; {}x{}; sRGB; {repeats} warm repetitions",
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
        let cold = gpu.demosaic(algorithm, &input)?;
        let gpu_cold = start.elapsed().as_secs_f64() * 1000.;
        if gpu_only {
            let linear = transfer::decode_rgb(cold, &SRGB);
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
            let actual = gpu.demosaic(algorithm, &input)?;
            gpu_times.push(start.elapsed().as_secs_f64() * 1000.);
            if let Some(profile) = gpu.last_benchmark_profile() {
                eprintln!("PROFILE warm {name} {profile:?}");
            }
            let expected = expected.map(|v| transfer::decode_rgb(v, &SRGB));
            let expected = expected.as_ref().or(reference.as_ref()).unwrap();
            let actual = transfer::decode_rgb(actual, &SRGB);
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
