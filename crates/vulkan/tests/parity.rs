use vkdemosaic_core::{
    algorithms::{DWI, GDWI, MLRI},
    backend::{ComputeBackend, CpuBackend, DemosaicAlgorithm},
    image::{BayerImage, BayerPattern, Plane, Size},
    transfer::{self, DemosaicTransfer, LINEAR, SRGB},
};
use vkdemosaic_vulkan::{AutoBackend, VulkanBackend};
#[test]
fn cpu_fallback_without_adapter() {
    let auto = AutoBackend::cpu_only();
    assert!(auto.supports(&GDWI));
    assert_eq!(auto.name(), "cpu");
}
#[test]
fn vulkan_cpu_parity_all_patterns_domains_and_borders() {
    let gpu = match VulkanBackend::new() {
        Ok(g) => g,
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
    for algorithm in [&DWI as &dyn DemosaicAlgorithm, &GDWI, &MLRI] {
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
                    for y in 0..h {
                        for x in 0..w {
                            let pixel = output.get(x, y);
                            for (a, b) in pixel.into_iter().zip(expected.get(x, y)) {
                                max = max.max((a - b).abs());
                                assert!(
                                    (a - b).abs()
                                        < (if algorithm.name() == "mlri" {
                                            3e-4
                                        } else {
                                            1e-5
                                        }) * b.abs().max(1.),
                                    "{pattern:?} {w}x{h} {} ({x},{y}): {a} vs {b}",
                                    curve.name()
                                );
                            }
                            let measured = samples[y * w + x];
                            assert!(
                                (pixel[pattern.channel(x, y)] - measured).abs()
                                    < 1e-6 * measured.abs().max(1.)
                            );
                        }
                    }
                }
            }
        }
    }
    eprintln!("Maximum linear RGB CPU/GPU absolute error: {max}");
}

#[test]
fn mlri_gpu_handles_flat_ramp_and_near_singular_windows() {
    let gpu = match VulkanBackend::new() {
        Ok(g) => g,
        Err(e) => {
            if std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_some() {
                panic!("{e:#}");
            }
            return;
        }
    };
    let size = Size::new(43, 39).unwrap();
    for pattern in BayerPattern::ALL {
        for kind in 0..3 {
            let input = BayerImage::new(
                Plane::from_fn(size, |x, y| {
                    if kind == 0 {
                        [-0.1, 0.6, 1.3][pattern.channel(x, y)]
                    } else if kind == 1 {
                        0.2 + 0.01 * x as f32 + 0.005 * y as f32
                    } else {
                        0.5 + ((x * 17 + y * 31) % 7) as f32 * 1e-7
                    }
                }),
                pattern,
            )
            .unwrap();
            let expected = CpuBackend.demosaic(&MLRI, &input).unwrap();
            let output = gpu.demosaic(&MLRI, &input).unwrap();
            for (a, b) in output
                .planes()
                .iter()
                .flat_map(|p| p.data())
                .zip(expected.planes().iter().flat_map(|p| p.data()))
            {
                assert!(
                    (a - b).abs() < 1e-4 * b.abs().max(1.),
                    "{pattern:?} case {kind}: {a} vs {b}"
                );
            }
        }
    }
}
