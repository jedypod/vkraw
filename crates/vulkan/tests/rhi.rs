use vkraw_core::{
    backend::CpuBackend,
    highlight::{
        HighlightReconstruction,
        rhi::{Rhi, Settings},
    },
    image::{BayerPattern, CfaImage, Linear, Plane, Rect, Size, XTransPattern},
};
use vkraw_vulkan::VulkanBackend;
#[test]
fn rhi_actual_device_matches_cpu_and_preserves_measured_samples() {
    let gpu = match VulkanBackend::new() {
        // Numerical fixtures need under 1 MiB. Use an explicit small cap so
        // unrelated Nuke VRAM use does not turn the auto headroom into zero.
        Ok(gpu) => gpu.with_memory_limit(64 * 1024 * 1024).unwrap(),
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            return;
        }
    };
    for pattern in BayerPattern::ALL {
        let size = Size::new(129, 97).unwrap();
        let plane = Plane::from_fn(size, |x, y| {
            let c = pattern.channel(x, y);
            let l = if (30..99).contains(&x) && (20..77).contains(&y) {
                3.
            } else {
                0.18 + 0.5 * x as f32 / 129.
            };
            (l * [1., 0.9, 0.6][c]).min(1.)
        });
        let raw = CfaImage::<Linear>::new(plane, pattern).unwrap();
        // Defaults (per-component start, exact small regions) and extrapolation (tone dome).
        for (max_iterations, dome_peak) in [(0, 0.), (1, 0.), (8, 0.), (20, 0.), (8, 2.)] {
            let settings = Settings {
                max_iterations,
                tolerance: 0.0001,
                dome_peak,
                ..Settings::default()
            };
            let mut cpu = CfaImage::<Linear>::new(
                Plane::new(raw.size(), raw.samples().to_vec()).unwrap(),
                raw.pattern,
            )
            .unwrap();
            let mut device = CfaImage::<Linear>::new(
                Plane::new(raw.size(), raw.samples().to_vec()).unwrap(),
                raw.pattern,
            )
            .unwrap();
            Rhi { settings }
                .apply_cfa(
                    &mut cpu,
                    Rect::full(raw.size()),
                    [1.; 3],
                    [1.; 3],
                    &vkraw_core::highlight::Solver::new(&CpuBackend),
                )
                .unwrap()
                .unwrap();
            Rhi { settings }
                .apply_cfa(
                    &mut device,
                    Rect::full(raw.size()),
                    [1.; 3],
                    [1.; 3],
                    &vkraw_core::highlight::Solver::new(&gpu),
                )
                .unwrap()
                .unwrap();
            let error = cpu
                .samples()
                .iter()
                .zip(device.samples())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.))
                .fold(0f32, f32::max);
            assert!(
                error < 0.001,
                "pattern={pattern:?} cap={max_iterations} dome={dome_peak} error={error}"
            );
            for (a, b) in raw.samples().iter().zip(device.samples()) {
                if *a <= 0.96 {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
            eprintln!(
                "RHI_ACTUAL_VULKAN pattern={pattern:?} cap={max_iterations} dome={dome_peak} max_relative_error={error}"
            );
        }
    }
}

#[test]
fn rhi_xtrans_directional_solves_on_the_device_match_cpu() {
    let gpu = match VulkanBackend::new() {
        Ok(gpu) => gpu.with_memory_limit(64 * 1024 * 1024).unwrap(),
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            return;
        }
    };
    let fuji = XTransPattern::from_name("GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG").unwrap();
    // Several tile phases and odd sizes; a large clipped region (multigrid,
    // diagonal slots on every level) and small ones (exact solves).
    for (i, phase) in [0, 7, 14, 21, 35].into_iter().enumerate() {
        let pattern = fuji.shifted(phase % 6, phase / 6);
        let size = Size::new(129 + i % 2, 97 + i % 2).unwrap();
        let plane = Plane::from_fn(size, |x, y| {
            let c = pattern.channel(x, y);
            let large = (30..99).contains(&x) && (20..77).contains(&y);
            let small = x % 23 < 4 && y % 19 < 4;
            let l = if large || small {
                3.
            } else {
                0.18 + 0.5 * x as f32 / 129.
            };
            (l * [1., 0.9, 0.6][c]).min(1.)
        });
        let raw = CfaImage::<Linear>::new(plane, pattern).unwrap();
        for (max_iterations, dome_peak) in [(0, 0.), (1, 0.), (8, 0.), (20, 0.), (16, 1.)] {
            let settings = Settings {
                max_iterations,
                tolerance: 0.0001,
                dome_peak,
                ..Settings::default()
            };
            let copy = || {
                CfaImage::<Linear>::new(
                    Plane::new(raw.size(), raw.samples().to_vec()).unwrap(),
                    raw.pattern,
                )
                .unwrap()
            };
            let (mut cpu, mut device) = (copy(), copy());
            Rhi { settings }
                .apply_cfa(
                    &mut cpu,
                    Rect::full(raw.size()),
                    [1.; 3],
                    [1.; 3],
                    &vkraw_core::highlight::Solver::new(&CpuBackend),
                )
                .unwrap()
                .unwrap();
            Rhi { settings }
                .apply_cfa(
                    &mut device,
                    Rect::full(raw.size()),
                    [1.; 3],
                    [1.; 3],
                    &vkraw_core::highlight::Solver::new(&gpu),
                )
                .unwrap()
                .unwrap();
            let error = cpu
                .samples()
                .iter()
                .zip(device.samples())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.))
                .fold(0f32, f32::max);
            assert!(
                error < 0.001,
                "phase={phase} cap={max_iterations} dome={dome_peak} error={error}"
            );
            let raised = raw
                .samples()
                .iter()
                .zip(device.samples())
                .filter(|(a, b)| b > a)
                .count();
            assert!(max_iterations == 0 || raised > 1000, "{raised}");
            for (a, b) in raw.samples().iter().zip(device.samples()) {
                if *a <= 0.96 {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
            eprintln!(
                "RHI_ACTUAL_VULKAN xtrans phase={phase} cap={max_iterations} dome={dome_peak} max_relative_error={error}"
            );
        }
    }
}
