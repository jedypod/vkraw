//! DMOD-X device parity with the CPU port, with and without the multi-carrier
//! candidate, in several phases of the X-Trans layout, through both
//! transfers, whole and tiled.
use std::sync::Arc;
use vkraw_core::{
    algorithms::{DMODX, Dmodx},
    backend::{Algorithm, ComputeBackend, CpuBackend, DemosaicAlgorithm},
    color::processing::PixelColor,
    encoding::ExrSampleType,
    image::{CfaImage, HalfRgbImage, Linear, Plane, RgbImage, Size, XTransPattern},
    transfer::{self, DemosaicTransfer, LINEAR, LOG},
};
use vkraw_vulkan::VulkanBackend;

const FUJI: &str = "GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG";

fn gpu() -> Option<VulkanBackend> {
    match VulkanBackend::new() {
        Ok(g) => Some(g),
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            eprintln!("Vulkan unavailable; DMOD-X device test skipped: {e:#}");
            None
        }
    }
}
fn mosaic(size: Size) -> Plane {
    let w = size.width;
    Plane::from_fn(size, |x, y| match (x + y * w) % 13 {
        0 => -0.,
        1 => -0.01,
        _ => ((3 * x * x + 5 * y * y + 7 * x * y + x * 17 + y * 31) % 97) as f32 / 49.,
    })
}
/// The worst relative difference, asserting `tolerance` relative to max(1, |b|).
fn compare(
    actual: &RgbImage<Linear>,
    expected: &RgbImage<Linear>,
    tolerance: f32,
    label: &str,
) -> f32 {
    let mut worst = 0f32;
    let size = expected.size();
    for y in 0..size.height {
        for x in 0..size.width {
            for (a, b) in actual.get(x, y).into_iter().zip(expected.get(x, y)) {
                let d = (a - b).abs() / b.abs().max(1.);
                worst = worst.max(d);
                assert!(d < tolerance, "{label} ({x},{y}): {a} vs {b}");
            }
        }
    }
    worst
}

#[test]
fn dmodx_device_parity_phases_transfers_and_tiling() {
    let Some(gpu) = gpu() else { return };
    eprintln!("DMOD-X device validation on {}", gpu.adapter_name());
    let fuji = XTransPattern::from_name(FUJI).unwrap();
    // Too small for a 137x133 frame: the tiled runs below take several tiles.
    let limited = VulkanBackend::new()
        .unwrap()
        .with_memory_limit(600_000)
        .unwrap();
    assert!(
        limited
            .validate_frame(Size::new(137, 133).unwrap(), &DMODX)
            .is_err()
    );
    let variants: [Algorithm; 2] = [Arc::new(DMODX), Arc::new(Dmodx { hq: false })];
    for algorithm in &variants {
        let algorithm: &dyn DemosaicAlgorithm = algorithm.as_ref();
        assert!(gpu.supports(algorithm));
        let label = format!("dmodx hq={}", algorithm.setting_values()[0]);
        for (ox, oy) in [(0, 0), (1, 0), (2, 5), (3, 3), (5, 4)] {
            let pattern = fuji.shifted(ox, oy);
            for (w, h) in [(6, 6), (7, 13), (137, 133)] {
                let size = Size::new(w, h).unwrap();
                let plane = mosaic(size);
                let input = CfaImage::new(plane.clone(), pattern).unwrap();
                for curve in [&LINEAR as &dyn DemosaicTransfer, &LOG] {
                    let label = format!("{label} phase ({ox},{oy}) {w}x{h} {}", curve.name());
                    let encoded = transfer::encode_bayer(
                        CfaImage::new(plane.clone(), pattern).unwrap(),
                        curve,
                    );
                    let expected = transfer::decode_rgb(
                        CpuBackend.demosaic(algorithm, &encoded).unwrap(),
                        curve,
                    );
                    let expected = RgbImage::from_planes(expected.into_planes()).unwrap();
                    let actual = gpu
                        .try_demosaic_with_transfer(algorithm, &input, curve)
                        .unwrap()
                        .unwrap();
                    actual.ensure_finite().unwrap();
                    let worst = compare(&actual, &expected, 2e-5, &label);
                    for y in 0..h {
                        for x in 0..w {
                            let measured = actual.get(x, y)[pattern.channel(x, y)];
                            let source = plane.get(x, y);
                            assert!(
                                (measured - source).abs() < 4e-6 * source.abs().max(1.),
                                "{label} sample ({x},{y}): {measured} vs {source}"
                            );
                            if source == 0. {
                                assert_eq!(measured.to_bits(), source.to_bits());
                            }
                        }
                    }
                    if w == 137 {
                        eprintln!("{label}: worst relative difference {worst:e}");
                        let tiled = vkraw_core::tiling::MemoryLimitedBackend::new(
                            &limited,
                            gpu.working_bytes(size, algorithm).unwrap(),
                        )
                        .try_demosaic_with_transfer(algorithm, &input, curve)
                        .unwrap()
                        .unwrap();
                        let worst = compare(&tiled, &expected, 2e-5, &format!("{label} tiled"));
                        eprintln!("{label} tiled: worst relative difference {worst:e}");
                        compare(&tiled, &actual, 1e-6, &format!("{label} tiled vs whole"));
                        half_matches(&gpu, algorithm, &input, curve, &actual, &label);
                    }
                }
            }
        }
    }
}

/// The fused colour epilogue with binary16 output agrees with the host's
/// rounding of the device's f32 result within one binary16 step.
fn half_matches(
    gpu: &VulkanBackend,
    algorithm: &dyn DemosaicAlgorithm,
    input: &CfaImage<Linear>,
    curve: &dyn DemosaicTransfer,
    actual: &RgbImage<Linear>,
    label: &str,
) {
    let color = PixelColor::new([1.2, 1., 1.1], [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
    let half = gpu
        .try_develop(algorithm, input, curve, &color, ExrSampleType::Half)
        .unwrap()
        .unwrap()
        .into_half();
    let mut host =
        RgbImage::from_planes(std::array::from_fn(|c| actual.planes()[c].clone())).unwrap();
    color.apply(&mut host).unwrap();
    let host = HalfRgbImage::from_rgb(&host);
    let ordered = |v: u16| {
        if v & 0x8000 != 0 {
            -i32::from(v & 0x7fff)
        } else {
            i32::from(v)
        }
    };
    for (a, b) in half
        .planes()
        .iter()
        .flatten()
        .zip(host.planes().iter().flatten())
    {
        assert!(
            (ordered(*a) - ordered(*b)).abs() <= 1,
            "{label} fused half {a:#06x} vs {b:#06x}"
        );
    }
}
