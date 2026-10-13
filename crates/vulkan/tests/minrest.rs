use vkdemosaic_core::{
    backend::CpuBackend,
    highlight::{
        HighlightReconstruction,
        minrest::{Minrest, Settings},
    },
    image::{BayerImage, BayerPattern, Linear, Plane, Size},
};
use vkdemosaic_vulkan::VulkanBackend;
#[test]
fn minrest_actual_device_matches_cpu_and_preserves_measured_samples() {
    let gpu = match VulkanBackend::new() {
        // Numerical fixtures need under 1 MiB. Use an explicit small cap so
        // unrelated Nuke VRAM use does not turn the auto headroom into zero.
        Ok(gpu) => gpu.with_memory_limit(64 * 1024 * 1024).unwrap(),
        Err(e) => {
            assert!(
                std::env::var_os("VKDEMOSAIC_REQUIRE_VULKAN").is_none(),
                "{e:#}"
            );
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
        let raw = BayerImage::<Linear>::new(plane, pattern).unwrap();
        for max_iterations in [0, 1, 8, 20] {
            let settings = Settings {
                max_iterations,
                tolerance: 0.0001,
                ..Settings::default()
            };
            let mut cpu = BayerImage::<Linear>::new(
                Plane::new(raw.size(), raw.samples().to_vec()).unwrap(),
                raw.pattern,
            )
            .unwrap();
            let mut device = BayerImage::<Linear>::new(
                Plane::new(raw.size(), raw.samples().to_vec()).unwrap(),
                raw.pattern,
            )
            .unwrap();
            Minrest { settings }
                .apply_bayer(&mut cpu, [1.; 3], [1.; 3], &CpuBackend)
                .unwrap();
            Minrest { settings }
                .apply_bayer(&mut device, [1.; 3], [1.; 3], &gpu)
                .unwrap();
            let error = cpu
                .samples()
                .iter()
                .zip(device.samples())
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.))
                .fold(0f32, f32::max);
            assert!(
                error < 0.001,
                "pattern={pattern:?} cap={max_iterations} error={error}"
            );
            for (a, b) in raw.samples().iter().zip(device.samples()) {
                if *a <= 0.96 {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
            eprintln!(
                "MINREST_ACTUAL_VULKAN pattern={pattern:?} cap={max_iterations} max_relative_error={error}"
            );
        }
    }
}
