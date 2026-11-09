//! DMOD device parity with the CPU port, with and without the diagonal
//! candidates and the post-filter, through both transfers, tiled and half.
use std::sync::Arc;
use vkraw_core::{
    algorithms::{DMOD, Dmod},
    backend::{Algorithm, ComputeBackend, CpuBackend, Output},
    image::{BayerPattern, CfaImage, Plane, Size},
    postfilter::{Filtered, PostFilter},
    transfer::{self, DemosaicTransfer, LINEAR, LOG},
};
use vkraw_vulkan::VulkanBackend;

#[test]
fn dmod_device_parity_settings_post_filter_tiling_and_half_output() {
    let gpu = match VulkanBackend::new() {
        Ok(g) => g,
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            eprintln!("Vulkan unavailable; DMOD device test skipped: {e:#}");
            return;
        }
    };
    eprintln!("DMOD device validation on {}", gpu.adapter_name());
    let variants: [Algorithm; 4] = [
        Arc::new(DMOD),
        Arc::new(Dmod { diag: false }),
        Filtered::wrap(Arc::new(DMOD), PostFilter::DEFAULT),
        Filtered::wrap(Arc::new(Dmod { diag: false }), PostFilter { sharpen: 0.7 }),
    ];
    for algorithm in &variants {
        let algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm = algorithm.as_ref();
        assert!(gpu.supports(algorithm));
        let label = format!(
            "dmod diag={} post={:?}",
            algorithm.setting_values()[0],
            algorithm.post_filter()
        );
        for pattern in BayerPattern::ALL {
            for (w, h) in [(2, 2), (5, 7), (137, 133)] {
                let size = Size::new(w, h).unwrap();
                let plane = Plane::from_fn(size, |x, y| match (x + y * w) % 13 {
                    0 => -0.,
                    1 => -0.01,
                    _ => ((3 * x * x + 5 * y * y + 7 * x * y + x * 17 + y * 31) % 97) as f32 / 49.,
                });
                let input = CfaImage::new(plane.clone(), pattern).unwrap();
                for curve in [&LINEAR as &dyn DemosaicTransfer, &LOG] {
                    let encoded = transfer::encode_bayer(
                        CfaImage::new(plane.clone(), pattern).unwrap(),
                        curve,
                    );
                    let expected = transfer::decode_rgb(
                        CpuBackend.demosaic(algorithm, &encoded).unwrap(),
                        curve,
                    );
                    let actual = gpu
                        .try_demosaic_with_transfer(
                            algorithm,
                            &input,
                            curve,
                            &mut Default::default(),
                        )
                        .unwrap()
                        .unwrap();
                    actual.ensure_finite().unwrap();
                    let mut worst = 0f32;
                    for y in 0..h {
                        for x in 0..w {
                            for (a, b) in actual.get(x, y).into_iter().zip(expected.get(x, y)) {
                                worst = worst.max((a - b).abs() / b.abs().max(1.));
                                // A 2x2 frame is periodic under reflection, so every
                                // candidate's roughness is exactly zero and the blend
                                // is decided by ε against rounding; only finiteness
                                // and the measured samples are checked there.
                                assert!(
                                    w * h < 16 || (a - b).abs() < 2e-5 * b.abs().max(1.),
                                    "{label} {pattern:?} {w}x{h} {} {x},{y}: {a} vs {b}",
                                    curve.name()
                                );
                            }
                            if algorithm.post_filter().is_none() {
                                let measured = actual.get(x, y)[pattern.channel(x, y)];
                                let source = plane.get(x, y);
                                assert!((measured - source).abs() < 4e-6 * source.abs().max(1.));
                                if source == 0. {
                                    assert_eq!(measured.to_bits(), source.to_bits());
                                }
                            }
                        }
                    }
                    if w == 137 {
                        eprintln!(
                            "{label} {pattern:?} {}: worst relative difference {worst:e}",
                            curve.name()
                        );
                        let color = vkraw_core::color::processing::PixelColor::new(
                            [1.2, 1., 1.1],
                            [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
                        );
                        let half = gpu
                            .try_develop(algorithm, &input, curve, &color, Output::Half)
                            .unwrap()
                            .unwrap()
                            .into_half()
                            .unwrap();
                        let mut host =
                            vkraw_core::image::RgbImage::from_planes(std::array::from_fn(|c| {
                                actual.planes()[c].clone()
                            }))
                            .unwrap();
                        color.apply(&mut host).unwrap();
                        let host = vkraw_core::image::HalfRgbImage::from_rgb(&host);
                        for (a, b) in half
                            .planes()
                            .iter()
                            .flatten()
                            .zip(host.planes().iter().flatten())
                        {
                            let ordered = |v: u16| {
                                if v & 0x8000 != 0 {
                                    -i32::from(v & 0x7fff)
                                } else {
                                    i32::from(v)
                                }
                            };
                            assert!(
                                (ordered(*a) - ordered(*b)).abs() <= 1,
                                "{label} fused half {a:#06x} vs {b:#06x}"
                            );
                        }
                        let limited = VulkanBackend::new()
                            .unwrap()
                            .with_memory_limit(100_000)
                            .unwrap();
                        let tiled = vkraw_core::tiling::MemoryLimitedBackend::new(
                            &limited,
                            gpu.working_bytes(size, algorithm).unwrap(),
                        );
                        let tiled = tiled
                            .try_demosaic_with_transfer(
                                algorithm,
                                &input,
                                curve,
                                &mut Default::default(),
                            )
                            .unwrap()
                            .unwrap();
                        for (a, b) in actual
                            .planes()
                            .iter()
                            .flat_map(|p| p.data())
                            .zip(tiled.planes().iter().flat_map(|p| p.data()))
                        {
                            assert!(
                                (a - b).abs() < 1e-6 * b.abs().max(1.),
                                "{label} tiled {a} vs {b}"
                            );
                        }
                    }
                }
            }
        }
    }
}
