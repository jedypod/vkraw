use vkdemosaic_core::{
    algorithms::{ARI, ARI2, DWI, GDWI, MHC, MLRI, RI},
    backend::{ComputeBackend, CpuBackend, DemosaicAlgorithm},
    image::{BayerImage, BayerPattern, Plane, Size},
    transfer::{self, DemosaicTransfer, LINEAR, SRGB},
};
use vkdemosaic_vulkan::{AutoBackend, GpuPrecision, VulkanBackend};
#[test]
fn cpu_fallback_without_adapter() {
    let auto = AutoBackend::cpu_only();
    assert!(auto.supports(&GDWI));
    assert_eq!(auto.name(), "cpu");
}

#[test]
fn mhc_device_transfer_matches_cpu_precision_and_tiled_output() {
    let base = match VulkanBackend::new() {
        Ok(g) => g,
        Err(e) => {
            assert!(
                std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                "{e:#}"
            );
            return;
        }
    };
    eprintln!("MHC device transfer on {}", base.adapter_name());
    for precision in [
        GpuPrecision::Float32,
        GpuPrecision::Half,
        GpuPrecision::Float64,
    ] {
        let gpu = VulkanBackend::new().unwrap().with_precision(precision);
        assert!(gpu.supports(&MHC));
        for pattern in BayerPattern::ALL {
            for (w, h) in [(2, 2), (5, 7), (137, 133)] {
                let size = Size::new(w, h).unwrap();
                let samples: Vec<_> = (0..size.pixels())
                    .map(|i| match i % 13 {
                        0 => -0.,
                        1 => 0.0031308,
                        2 => -0.0031308,
                        3 => f32::from_bits(0.0031308f32.to_bits() + 1),
                        4 => f32::from_bits(0.0031308f32.to_bits() - 1),
                        _ => ((i * 17 + i / w * 31) % 97) as f32 / 4. - 12.,
                    })
                    .collect();
                let input =
                    BayerImage::new(Plane::new(size, samples.clone()).unwrap(), pattern).unwrap();
                for curve in [&LINEAR as &dyn DemosaicTransfer, &SRGB] {
                    let encoded = transfer::encode_bayer_precision(
                        BayerImage::new(Plane::new(size, samples.clone()).unwrap(), pattern)
                            .unwrap(),
                        curve,
                        precision,
                    );
                    let expected = transfer::decode_rgb_precision(
                        CpuBackend.demosaic(&MHC, &encoded).unwrap(),
                        curve,
                        precision,
                    );
                    let actual = gpu
                        .try_demosaic_with_transfer(&MHC, &input, curve)
                        .unwrap()
                        .unwrap();
                    for y in 0..h {
                        for x in 0..w {
                            for (a, b) in actual.get(x, y).into_iter().zip(expected.get(x, y)) {
                                assert!(
                                    (a - b).abs()
                                        < if precision == GpuPrecision::Half {
                                            0.04
                                        } else {
                                            2e-5
                                        } * b.abs().max(1.),
                                    "{precision:?} {pattern:?} {w}x{h} {} ({x},{y}): {a} vs {b}",
                                    curve.name()
                                );
                            }
                            let a = actual.get(x, y)[pattern.channel(x, y)];
                            let b = samples[y * w + x];
                            assert!(
                                (a - b).abs() < 1e-6 * b.abs().max(1.),
                                "sample {precision:?} {a} vs {b}"
                            );
                            if b == 0. {
                                assert_eq!(a.to_bits(), b.to_bits());
                            }
                        }
                    }
                    if w == 137 {
                        let limited = VulkanBackend::new()
                            .unwrap()
                            .with_precision(precision)
                            .with_memory_limit(30000)
                            .unwrap();
                        let limited = vkdemosaic_core::tiling::MemoryLimitedBackend {
                            inner: &limited,
                            workspace_limit: gpu.working_bytes(size, &MHC).unwrap(),
                        };
                        let tiled = limited
                            .try_demosaic_with_transfer(&MHC, &input, curve)
                            .unwrap()
                            .unwrap();
                        for (a, b) in actual
                            .planes()
                            .iter()
                            .flat_map(|p| p.data())
                            .zip(tiled.planes().iter().flat_map(|p| p.data()))
                        {
                            assert!((a - b).abs() < 1e-6 * b.abs().max(1.));
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn device_transfer_wraps_every_algorithm_and_preserves_custom_curve_fallback() {
    let gpu = match VulkanBackend::new() {
        Ok(g) => g,
        Err(e) => {
            assert!(
                std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                "{e:#}"
            );
            return;
        }
    };
    struct Custom;
    impl DemosaicTransfer for Custom {
        fn name(&self) -> &'static str {
            "custom-test"
        }
        fn revision(&self) -> u32 {
            1
        }
        fn forward(&self, s: &mut [f32]) {
            for v in s {
                *v *= 2.;
            }
        }
        fn inverse(&self, s: &mut [f32]) {
            for v in s {
                *v *= 0.5;
            }
        }
    }
    for algorithm in [
        &MHC as &dyn DemosaicAlgorithm,
        &DWI,
        &GDWI,
        &MLRI,
        &RI,
        &ARI,
        &ARI2,
    ] {
        assert!(gpu.supports_transfer(algorithm, &SRGB));
        for pattern in BayerPattern::ALL {
            let size = Size::new(35, 31).unwrap();
            let samples: Vec<_> = (0..size.pixels())
                .map(|i| ((i * 17 + i / size.width * 31) % 97) as f32 / 40. - 0.2)
                .collect();
            let input =
                BayerImage::new(Plane::new(size, samples.clone()).unwrap(), pattern).unwrap();
            for curve in [&LINEAR as &dyn DemosaicTransfer, &SRGB] {
                let encoded = transfer::encode_bayer(
                    BayerImage::new(Plane::new(size, samples.clone()).unwrap(), pattern).unwrap(),
                    curve,
                );
                let expected =
                    transfer::decode_rgb(gpu.demosaic(algorithm, &encoded).unwrap(), curve);
                let actual = gpu
                    .try_demosaic_with_transfer(algorithm, &input, curve)
                    .unwrap()
                    .unwrap();
                let mut squared = 0f64;
                let mut maximum = 0f32;
                for (a, b) in actual
                    .planes()
                    .iter()
                    .flat_map(|p| p.data())
                    .zip(expected.planes().iter().flat_map(|p| p.data()))
                {
                    let error = (a - b).abs() / b.abs().max(1.);
                    maximum = maximum.max(error);
                    squared += f64::from(error).powi(2);
                }
                let rms = (squared / (size.pixels() * 3) as f64).sqrt();
                eprintln!(
                    "transfer {} {pattern:?} {} max={maximum} RMS={rms}",
                    algorithm.name(),
                    curve.name()
                );
                assert!(
                    rms < 3e-4 && maximum < 0.02,
                    "{} RMS={rms}",
                    algorithm.name()
                );
                for y in 0..size.height {
                    for x in 0..size.width {
                        let sample = samples[y * size.width + x];
                        assert!(
                            (actual.get(x, y)[pattern.channel(x, y)] - sample).abs()
                                < 1e-6 * sample.abs().max(1.)
                        );
                    }
                }
                if pattern == BayerPattern::Rggb {
                    let adaptive = matches!(algorithm.name(), "ari" | "ari2");
                    let size = if adaptive {
                        Size::new(773, 11).unwrap()
                    } else {
                        Size::new(157, 151).unwrap()
                    };
                    let input = BayerImage::new(
                        Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 40. - 0.2),
                        pattern,
                    )
                    .unwrap();
                    let full = gpu
                        .try_demosaic_with_transfer(algorithm, &input, curve)
                        .unwrap()
                        .unwrap();
                    let layout = vkdemosaic_core::tiling::TileLayout::new(
                        size,
                        if adaptive {
                            Size::new(387, 7).unwrap()
                        } else {
                            Size::new(79, 77).unwrap()
                        },
                        algorithm.tiling_radius().unwrap(),
                    )
                    .unwrap();
                    let tiled = layout
                        .render(&input, |tile| {
                            Ok(gpu
                                .try_demosaic_with_transfer(algorithm, tile, curve)?
                                .unwrap())
                        })
                        .unwrap();
                    for (a, b) in tiled
                        .planes()
                        .iter()
                        .flat_map(|p| p.data())
                        .zip(full.planes().iter().flat_map(|p| p.data()))
                    {
                        assert!(
                            (a - b).abs() < 1e-5 * b.abs().max(1.),
                            "{} {} tile {a} != {b}",
                            algorithm.name(),
                            curve.name()
                        );
                    }
                }
            }
            assert!(!gpu.supports_transfer(algorithm, &Custom));
            assert!(
                gpu.try_demosaic_with_transfer(algorithm, &input, &Custom)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(input.samples(), samples);
        }
    }
}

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

#[test]
fn float32_ari_fine_lines_match_cpu_with_host_and_device_transfer() {
    let gpu = match VulkanBackend::new_profiled() {
        Ok(gpu) => gpu.with_precision(GpuPrecision::Float32),
        Err(error) => {
            assert!(
                std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                "{error:#}"
            );
            return;
        }
    };
    eprintln!("Fine-line regression on {}", gpu.adapter_name());
    for (w, h) in [(128, 96), (129, 97)] {
        let size = Size::new(w, h).unwrap();
        for pattern in BayerPattern::ALL {
            for shallow in [false, true] {
                let samples: Vec<_> = (0..size.pixels())
                    .map(|i| {
                        let (x, y) = ((i % w) as f64, (i / w) as f64);
                        let coverage = if shallow {
                            (1.2 - (y - (30. + 0.13 * x)).abs()).clamp(0., 1.)
                        } else {
                            (1.3 - (x - (35. + 0.31 * y)).abs()).clamp(0., 1.)
                        };
                        (0.03 + 0.77 * coverage) as f32
                    })
                    .collect();
                for curve in [&LINEAR as &dyn DemosaicTransfer, &SRGB] {
                    let input =
                        BayerImage::new(Plane::new(size, samples.clone()).unwrap(), pattern)
                            .unwrap();
                    let encoded = transfer::encode_bayer_precision(
                        BayerImage::new(Plane::new(size, samples.clone()).unwrap(), pattern)
                            .unwrap(),
                        curve,
                        GpuPrecision::Float32,
                    );
                    for algorithm in [&ARI as &dyn DemosaicAlgorithm, &ARI2] {
                        let expected = transfer::decode_rgb_precision(
                            CpuBackend.demosaic(algorithm, &encoded).unwrap(),
                            curve,
                            GpuPrecision::Float32,
                        );
                        let host = transfer::decode_rgb_precision(
                            gpu.demosaic(algorithm, &encoded).unwrap(),
                            curve,
                            GpuPrecision::Float32,
                        );
                        let device = gpu
                            .try_demosaic_with_transfer(algorithm, &input, curve)
                            .unwrap()
                            .unwrap();
                        for (path, output) in [("host", host), ("device", device)] {
                            let mut maximum = 0_f32;
                            let mut squared = 0_f64;
                            for y in 0..h {
                                for x in 0..w {
                                    for (a, b) in
                                        output.get(x, y).into_iter().zip(expected.get(x, y))
                                    {
                                        assert!(a.is_finite());
                                        maximum = maximum.max((a - b).abs());
                                        squared += f64::from(a - b).powi(2);
                                    }
                                    let measured = samples[y * w + x];
                                    assert!(
                                        (output.get(x, y)[pattern.channel(x, y)] - measured).abs()
                                            < 1e-6
                                    );
                                }
                            }
                            let rms = (squared / (size.pixels() * 3) as f64).sqrt();
                            eprintln!(
                                "{} {pattern:?} {w}x{h} shallow={shallow} {} {path}: max={maximum}, RMS={rms}",
                                algorithm.name(),
                                curve.name()
                            );
                            // The previous scalar/contracted paths reached 0.038
                            // despite passing the broad whole-image RMS gates.
                            assert!(
                                maximum < 1e-5 && rms < 1e-6,
                                "{} {pattern:?} {} {path}: max={maximum}, RMS={rms}",
                                algorithm.name(),
                                curve.name()
                            );
                        }
                        assert_eq!(gpu.last_benchmark_profile().unwrap().precision, "float32");
                    }
                }
            }
        }
    }
}
