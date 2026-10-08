use vkdemosaic_core::{
    algorithms::{ARI, ARI2, DWI, GDWI, MHC, MLRI, RI},
    backend::{ComputeBackend, CpuBackend, DemosaicAlgorithm},
    image::{BayerImage, BayerPattern, Plane, Size},
    transfer::{self, DemosaicTransfer, LINEAR, SRGB},
};
use vkdemosaic_vulkan::{AutoBackend, GpuPrecision, VulkanBackend};
#[test]
fn mhc_large_download_preserves_pixels_across_worker_counts() {
    let gpu = match VulkanBackend::new() {
        Ok(g) => g,
        Err(e) => {
            assert!(
                std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                "{e:#}"
            );
            eprintln!("Vulkan test skipped: {e:#}");
            return;
        }
    };
    // Both frames exceed the parallel-copy threshold; odd shapes and changing
    // CFA exercise retained capacity and the final partial copy chunk.
    for (size, pattern) in [
        (Size::new(1025, 513).unwrap(), BayerPattern::Grbg),
        (Size::new(1031, 509).unwrap(), BayerPattern::Gbrg),
    ] {
        let input = transfer::encode_bayer(
            BayerImage::new(
                Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 37. - 0.2),
                pattern,
            )
            .unwrap(),
            &SRGB,
        );
        let cpu = CpuBackend.demosaic(&MHC, &input).unwrap();
        let mut reference = None;
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let actual = pool.install(|| gpu.demosaic(&MHC, &input)).unwrap();
            for ((actual, expected), channel) in actual.planes().iter().zip(cpu.planes()).zip(0..) {
                for (i, (&a, &b)) in actual.data().iter().zip(expected.data()).enumerate() {
                    assert!((a - b).abs() < 1e-5 * b.abs().max(1.));
                    if pattern.channel(i % size.width, i / size.width) == channel {
                        assert_eq!(a.to_bits(), input.samples()[i].to_bits());
                    }
                }
            }
            let bits: Vec<_> = actual
                .planes()
                .iter()
                .flat_map(|p| p.data().iter().map(|v| v.to_bits()))
                .collect();
            if let Some(expected) = &reference {
                assert_eq!(&bits, expected);
            } else {
                reference = Some(bits);
            }
        }
    }
}
#[test]
fn cpu_fallback_without_adapter() {
    let auto = AutoBackend::cpu_only();
    assert!(auto.supports(&GDWI));
    assert_eq!(auto.name(), "cpu");
}
#[test]
fn vulkan_cpu_parity_all_patterns_domains_and_borders() {
    parity(GpuPrecision::Float64);
}
#[test]
fn float32_precision_preserves_samples_and_bounds_rms_all_patterns() {
    parity(GpuPrecision::Float32);
}
#[test]
fn half_precision_preserves_samples_and_bounds_rms_all_patterns() {
    parity(GpuPrecision::Half);
}
fn parity(precision: GpuPrecision) {
    let gpu = match VulkanBackend::new() {
        Ok(g) => g.with_precision(precision),
        Err(e) => {
            if std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_some() {
                panic!("required Vulkan adapter: {e:#}");
            }
            eprintln!("Vulkan test skipped: {e:#}");
            return;
        }
    };
    eprintln!("Testing {}", gpu.adapter_name());
    let mut max = 0f32;
    for algorithm in [
        &DWI as &dyn DemosaicAlgorithm,
        &GDWI,
        &MLRI,
        &MHC,
        &RI,
        &ARI,
        &ARI2,
    ] {
        if !gpu.supports(algorithm) {
            assert!(
                std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                "required {} GPU precision unavailable",
                algorithm.name()
            );
            eprintln!(
                "Skipping {} GPU parity: shader f64 unavailable",
                algorithm.name()
            );
            continue;
        }
        for pattern in BayerPattern::ALL {
            for (w, h) in [(2, 2), (3, 5), (27, 25), (128, 97)] {
                for curve in [&LINEAR as &dyn DemosaicTransfer, &SRGB] {
                    let size = Size::new(w, h).unwrap();
                    let samples: Vec<_> = (0..size.pixels())
                        .map(|i| ((i * 17 + i / w * 31) % 97) as f32 / 37. - 0.2)
                        .collect();
                    let input = transfer::encode_bayer(
                        BayerImage::new(Plane::new(size, samples.clone()).unwrap(), pattern)
                            .unwrap(),
                        curve,
                    );
                    let expected = transfer::decode_rgb(
                        CpuBackend.demosaic(algorithm, &input).unwrap(),
                        curve,
                    );
                    let output =
                        transfer::decode_rgb(gpu.demosaic(algorithm, &input).unwrap(), curve);
                    let mut squared = 0_f64;
                    for y in 0..h {
                        for x in 0..w {
                            let pixel = output.get(x, y);
                            for (a, b) in pixel.into_iter().zip(expected.get(x, y)) {
                                max = max.max((a - b).abs());
                                let scaled = (a - b).abs() / b.abs().max(1.);
                                squared += f64::from(scaled).powi(2);
                                if precision == GpuPrecision::Float64 {
                                    assert!(
                                        scaled
                                            < if matches!(algorithm.name(), "mlri" | "ari" | "ari2")
                                            {
                                                3e-4
                                            } else {
                                                1e-5
                                            },
                                        "{} {pattern:?} {w}x{h} {} ({x},{y}): {a} vs {b}",
                                        algorithm.name(),
                                        curve.name()
                                    );
                                }
                            }
                            let measured = samples[y * w + x];
                            assert!(
                                (pixel[pattern.channel(x, y)] - measured).abs()
                                    < 1e-6 * measured.abs().max(1.)
                            );
                        }
                    }
                    if precision != GpuPrecision::Float64 {
                        let rms = (squared / (w * h * 3) as f64).sqrt();
                        assert!(
                            rms < 0.03,
                            "{} {precision:?} {pattern:?} {w}x{h} {} RMS={rms}",
                            algorithm.name(),
                            curve.name()
                        );
                    }
                }
            }
        }
    }
    eprintln!("Maximum linear RGB CPU/GPU absolute error: {max}");
}

#[test]
fn guided_gpu_handles_flat_ramp_and_near_singular_windows() {
    stress(GpuPrecision::Float64);
}
#[test]
fn float32_precision_handles_flat_ramp_and_near_singular_windows() {
    stress(GpuPrecision::Float32);
}
#[test]
fn half_precision_flat_ramp_and_near_singular_windows() {
    stress(GpuPrecision::Half);
}
fn stress(precision: GpuPrecision) {
    let gpu = match VulkanBackend::new() {
        Ok(g) => g.with_precision(precision),
        Err(e) => {
            if std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_some() {
                panic!("{e:#}");
            }
            return;
        }
    };
    let size = Size::new(43, 39).unwrap();
    for algorithm in [&MLRI as &dyn DemosaicAlgorithm, &MHC, &RI, &ARI, &ARI2] {
        if !gpu.supports(algorithm) {
            assert!(
                std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                "required {} GPU precision unavailable",
                algorithm.name()
            );
            continue;
        }
        for pattern in BayerPattern::ALL {
            for kind in 0..7 {
                let input = BayerImage::new(
                    Plane::from_fn(size, |x, y| {
                        if kind == 0 {
                            [-0.1, 0.6, 1.3][pattern.channel(x, y)]
                        } else if kind == 1 {
                            0.2 + 0.01 * x as f32 + 0.005 * y as f32
                        } else if kind == 2 {
                            0.5 + ((x * 17 + y * 31) % 7) as f32 * 1e-7
                        } else if kind == 3 {
                            if x > y { 1.2 } else { -0.05 }
                        } else if kind == 4 {
                            if (x / 3 + y / 3) % 2 == 0 { 0. } else { 1. }
                        } else if kind == 5 {
                            0.002 + ((x * 17 + y * 31) % 97) as f32 * 1e-5
                        } else {
                            let v = 0.2 + 0.03 * x as f32 + 0.02 * y as f32;
                            (v * ([1.8, 1., 0.7][pattern.channel(x, y)])).min(1.)
                        }
                    }),
                    pattern,
                )
                .unwrap();
                let expected = CpuBackend.demosaic(algorithm, &input).unwrap();
                let output = gpu.demosaic(algorithm, &input).unwrap();
                let mut squared = 0_f64;
                let mut max_scaled = 0_f32;
                for (a, b) in output
                    .planes()
                    .iter()
                    .flat_map(|p| p.data())
                    .zip(expected.planes().iter().flat_map(|p| p.data()))
                {
                    let scaled = (a - b).abs() / b.abs().max(1.);
                    squared += f64::from(scaled).powi(2);
                    max_scaled = max_scaled.max(scaled);
                    if precision == GpuPrecision::Float64 {
                        assert!(
                            scaled < 1e-4,
                            "{} {pattern:?} case {kind}: {a} vs {b}",
                            algorithm.name()
                        );
                    }
                }
                let rms = (squared / (size.pixels() * 3) as f64).sqrt();
                eprintln!(
                    "{} {precision:?} {pattern:?} case {kind}: max={max_scaled}, RMS={rms}",
                    algorithm.name()
                );
                if precision != GpuPrecision::Float64 {
                    assert!(
                        rms < 0.03,
                        "{} {precision:?} {pattern:?} case {kind}: RMS={rms}",
                        algorithm.name()
                    );
                    if kind == 0 || kind == 2 {
                        assert!(
                            max_scaled
                                < if precision == GpuPrecision::Half {
                                    0.03
                                } else {
                                    0.003
                                }
                        );
                    }
                }
            }
        }
    }
}
