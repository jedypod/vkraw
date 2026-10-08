//! Split MHC's CLI demosaic interval into forward, backend and inverse work.
//! Usage: mhc_stages cpu|vulkan frame.DNG [repeats=5] [threads=32] [srgb|linear] [device|host] [float32|float64|half]
use std::{hint::black_box, path::Path, time::Instant};
use vkdemosaic_core::{algorithms::MHC, backend::ComputeBackend, raw, transfer};
use vkdemosaic_vulkan::VulkanBackend;

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    anyhow::ensure!(
        args.len() >= 2,
        "usage: cpu|vulkan frame.DNG [repeats] [threads] [srgb|linear] [device|host] [float32|float64|half]"
    );
    let repeats = args.get(2).map_or(Ok(5), |v| v.parse::<usize>())?;
    let threads = args.get(3).map_or(Ok(32), |v| v.parse::<usize>())?;
    anyhow::ensure!(
        repeats > 0 && threads > 0,
        "positive repeats and threads required"
    );
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let curve = transfer::lookup(args.get(4).map_or("srgb", String::as_str))?;
    let gpu = match args[0].as_str() {
        "cpu" => None,
        "vulkan" => Some(
            VulkanBackend::new_profiled()?.with_precision(
                args.get(6)
                    .map_or(Ok(vkdemosaic_vulkan::GpuPrecision::Float32), |v| v.parse())?,
            ),
        ),
        _ => anyhow::bail!("backend must be cpu or vulkan"),
    };
    let precision = args
        .get(6)
        .map_or(Ok(vkdemosaic_vulkan::GpuPrecision::Float32), |v| v.parse())?;
    let cpu = vkdemosaic_core::backend::CpuTransferBackend(precision);
    let backend: &dyn ComputeBackend = gpu.as_ref().map_or(&cpu, |v| v);
    let device_transfer = args.get(5).map_or("device", String::as_str);
    anyhow::ensure!(
        matches!(device_transfer, "device" | "host"),
        "transfer execution must be device or host"
    );
    let frame = raw::load(Path::new(&args[1]))?;
    let size = frame.mosaic.size();
    eprintln!(
        "{}; {}x{}; {} workers; {}; cold then {repeats} warm runs",
        backend.name(),
        size.width,
        size.height,
        threads,
        curve.name()
    );
    println!(
        "round,forward_ms,backend_ms,inverse_ms,total_ms,gpu_execution_ms,gpu_copies_ms,mapping_wait_ms,host_copy_ms,host_prepare_ms,host_encode_ms,gpu_forward_ms,gpu_inverse_ms,gpu_stencil_ms"
    );
    for round in 0..=repeats {
        // Dataset loading and the input snapshot are outside the measured stage.
        let input = vkdemosaic_core::image::BayerImage::new(
            vkdemosaic_core::image::Plane::new(size, frame.mosaic.samples().to_vec())?,
            frame.mosaic.pattern,
        )?;
        let start = Instant::now();
        let device = if device_transfer == "device" {
            backend.try_demosaic_with_transfer(&MHC, &input, curve)?
        } else {
            None
        };
        let (output, forward, algorithm, inverse) = if let Some(output) = device {
            let algorithm = start.elapsed().as_secs_f64() * 1000.;
            let dropping = Instant::now();
            drop(input);
            (
                output,
                0.,
                algorithm,
                dropping.elapsed().as_secs_f64() * 1000.,
            )
        } else {
            let encoded =
                transfer::encode_bayer_precision(input, curve, backend.transfer_precision());
            let forward = start.elapsed().as_secs_f64() * 1000.;
            let start = Instant::now();
            let output = backend.demosaic(&MHC, &encoded)?;
            let algorithm = start.elapsed().as_secs_f64() * 1000.;
            let start = Instant::now();
            drop(encoded);
            let output =
                transfer::decode_rgb_precision(output, curve, backend.transfer_precision());
            (
                output,
                forward,
                algorithm,
                start.elapsed().as_secs_f64() * 1000.,
            )
        };
        let profile = gpu.as_ref().and_then(|v| v.last_benchmark_profile());
        let metric = |f: fn(&vkdemosaic_vulkan::BenchmarkProfile) -> Option<f64>| {
            profile.as_ref().and_then(f).unwrap_or(f64::NAN)
        };
        let stages = |prefix: &str| {
            profile.as_ref().map_or(f64::NAN, |p| {
                p.stages
                    .iter()
                    .filter(|s| s.name.starts_with(prefix))
                    .filter_map(|s| s.gpu_ms)
                    .sum::<f64>()
            })
        };
        println!(
            "{round},{forward:.6},{algorithm:.6},{inverse:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
            forward + algorithm + inverse,
            metric(|p| p.gpu_execution_ms),
            metric(|p| p.gpu_copies_ms),
            metric(|p| Some(p.mapping_wait_ms)),
            metric(|p| Some(p.host_copy_ms)),
            metric(|p| Some(p.host_allocation_upload_ms)),
            metric(|p| Some(p.host_encode_submit_ms)),
            stages("transfer/forward"),
            stages("transfer/inverse"),
            stages("mhc/stencil")
        );
        black_box(output);
    }
    Ok(())
}
