//! The workgroup-tiled stencil kernels (DWI, GDWI, MLRI) against the CPU on
//! frames narrower or shorter than a workgroup, spanning partial workgroups,
//! and as small as the 2x2 minimum, so every tile halo is mostly reflected
//! border.
use vkraw_core::{
    algorithms::{DWI, GDWI, MLRI},
    backend::{ComputeBackend, CpuBackend, DemosaicAlgorithm},
    image::{BayerPattern, CfaImage, Plane, Size},
    transfer::{self, LOG},
};
use vkraw_vulkan::VulkanBackend;

#[test]
fn tiled_kernels_match_cpu_on_odd_and_tiny_frames() {
    let gpu = match VulkanBackend::new() {
        Ok(g) => g,
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            eprintln!("Vulkan unavailable; tiled border test skipped: {e:#}");
            return;
        }
    };
    let sides = [2, 3, 17, 33];
    for algorithm in [&DWI as &dyn DemosaicAlgorithm, &GDWI, &MLRI] {
        for pattern in BayerPattern::ALL {
            for (w, h) in sides.iter().flat_map(|&w| sides.map(|h| (w, h))) {
                let size = Size::new(w, h).unwrap();
                let mosaic = Plane::from_fn(size, |x, y| {
                    let edge = if x * 3 > y * 4 { 0.6 } else { 0.03 };
                    edge + ((x * 37 + y * 91 + x * y) % 101) as f32 * 0.004
                        + [0.1, 0.25, 0.05][pattern.channel(x, y)]
                });
                let input = transfer::encode_bayer(CfaImage::new(mosaic, pattern).unwrap(), &LOG);
                let expected = CpuBackend.demosaic(algorithm, &input).unwrap();
                let actual = gpu.demosaic(algorithm, &input).unwrap();
                for y in 0..h {
                    for x in 0..w {
                        for (a, b) in actual.get(x, y).into_iter().zip(expected.get(x, y)) {
                            assert!(
                                (a - b).abs() < 1e-5 * b.abs().max(1.),
                                "{} {pattern:?} {w}x{h} ({x},{y}): {a} vs {b}",
                                algorithm.name()
                            );
                        }
                    }
                }
            }
        }
    }
}
