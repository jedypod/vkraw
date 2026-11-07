//! ProRes RAW mosaics decoded on the GPU: through the source front door, on
//! the Vulkan and auto backends, the frame equals the host decode's sample
//! for sample, in every orientation and Bayer pattern, with its copy parked
//! for the demosaic; and a frame so decoded develops exactly as the host
//! decode's, highlight reconstruction, hot pixel repair and the masked
//! border's mirror patching the parked copy.
#[path = "../../../tests/support/prores_raw.rs"]
mod prores_raw;
use prores_raw::{display_matrix, set_display_matrix, spec, write_clip};
use proresraw_rs::synth::Spec;
use std::path::Path;
use vkraw_core::{
    backend::{ComputeBackend, CpuBackend},
    develop::{self, CropMode, DevelopOptions, DevelopedPixels},
    encoding::ExrSampleType,
    image::OrientOptions,
    raw::{DecodeRequest, Decoded, Normalize, RawFrame, Samples},
    source::{self, FrameSource},
    trace::{Ran, Route},
};
use vkraw_vulkan::{AutoBackend, VulkanBackend};

fn gpu() -> Option<VulkanBackend> {
    match VulkanBackend::new() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            None
        }
    }
}

fn mosaic(path: &Path, index: u32, backend: &dyn ComputeBackend) -> (RawFrame, Route) {
    let request = DecodeRequest {
        normalize: Normalize::Yes,
        orient: OrientOptions::default(),
        samples: Samples::Mosaic,
    };
    let mut route = Route::default();
    let decoded = source::decode_on(
        &FrameSource::clip_frame(path, index),
        request,
        backend,
        &mut route,
    )
    .unwrap();
    match decoded {
        Decoded::Cfa(frame) => (frame, route),
        _ => panic!("a full-size ProRes RAW frame is its mosaic"),
    }
}

fn assert_same(gpu: &RawFrame, host: &RawFrame, what: &str) {
    let differ = gpu
        .mosaic
        .samples()
        .iter()
        .zip(host.mosaic.samples())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(gpu.mosaic.size(), host.mosaic.size(), "{what}");
    assert_eq!(differ, 0, "{what}: {differ} samples differ");
    assert_eq!(gpu.mosaic.pattern, host.mosaic.pattern, "{what}");
    assert_eq!(gpu.crop, host.crop, "{what}");
    assert_eq!(gpu.active_area, host.active_area, "{what}");
    assert_eq!(gpu.clipping, host.clipping, "{what}");
    assert_eq!(gpu.white_level, host.white_level, "{what}");
    assert_eq!(gpu.applied_orientation, host.applied_orientation, "{what}");
    assert_eq!(gpu.metadata.warnings, host.metadata.warnings, "{what}");
    assert_eq!(gpu.metadata.exif, host.metadata.exif, "{what}");
    assert_eq!(gpu.metadata.tags, host.metadata.tags, "{what}");
}

/// Every orientation, every Bayer pattern and a frame with invalid tiles:
/// the GPU's mosaic is the host's, and its copy is parked.
#[test]
fn gpu_decoded_mosaics_equal_the_host_decode() {
    let Some(gpu) = gpu() else { return };
    let auto = AutoBackend::new();
    let dir = tempfile::tempdir().unwrap();
    for (i, pattern) in [
        proresraw_rs::BayerPattern::Rggb,
        proresraw_rs::BayerPattern::Grbg,
        proresraw_rs::BayerPattern::Gbrg,
        proresraw_rs::BayerPattern::Bggr,
    ]
    .into_iter()
    .enumerate()
    {
        for exif in 1..=8u8 {
            let path = dir.path().join(format!("{i}_{exif}.mov"));
            let spec = Spec {
                width: 64,
                height: 48,
                // Odd frames have invalid tiles.
                valid_tiles: exif % 2 == 0,
                ..Spec { pattern, ..spec() }
            };
            write_clip(&path, &spec, 1, (25, 1));
            set_display_matrix(&path, display_matrix(exif));
            let (host, _) = mosaic(&path, 0, &CpuBackend);
            for backend in [&gpu as &dyn ComputeBackend, &auto] {
                let what = format!("{pattern:?} turned {exif} on {}", backend.name());
                let (decoded, route) = mosaic(&path, 0, backend);
                assert_eq!(route.ran, Ran::Gpu, "{what}");
                assert!(decoded.gpu_resident.is_some(), "{what}: not parked");
                assert_same(&decoded, &host, &what);
            }
        }
    }
}

/// A frame decoded on the GPU develops exactly as the host decode's, on the
/// same backend: the demosaic claims the parked copy patched with what the
/// host stages rewrote (RHI, the masked border's mirror), or uploads after
/// a stage that rewrote the plane (hot pixel repair).
#[test]
fn gpu_decoded_frames_develop_as_host_decoded_ones() {
    let Some(gpu) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("A001.mov");
    let spec = Spec {
        width: 256,
        height: 192,
        crop: proresraw_rs::Crop {
            left: 8,
            right: 8,
            top: 4,
            bottom: 4,
        },
        ..spec()
    };
    write_clip(&path, &spec, 1, (25, 1));
    let cases = [
        ("defaults", DevelopOptions::default()),
        (
            "active-area crop",
            DevelopOptions {
                crop: CropMode::ActiveArea,
                ..Default::default()
            },
        ),
        (
            "hot pixels",
            DevelopOptions {
                hot_pixels: Some(Default::default()),
                ..Default::default()
            },
        ),
    ];
    for (what, options) in cases {
        for sample_type in [ExrSampleType::Float, ExrSampleType::Half] {
            let (decoded, _) = mosaic(&path, 0, &gpu);
            assert!(decoded.gpu_resident.is_some());
            let (host, _) = mosaic(&path, 0, &CpuBackend);
            let a = develop::develop_for_output(decoded, &options, &gpu, sample_type).unwrap();
            let b = develop::develop_for_output(host, &options, &gpu, sample_type).unwrap();
            let bits = |p: &DevelopedPixels| -> Vec<u32> {
                match p {
                    DevelopedPixels::Rgb(rgb) => rgb
                        .planes()
                        .iter()
                        .flat_map(|p| p.data().iter().map(|v| v.to_bits()))
                        .collect(),
                    DevelopedPixels::RgbHalf(half) => half
                        .planes()
                        .iter()
                        .flat_map(|p| p.iter().map(|&v| u32::from(v)))
                        .collect(),
                    _ => panic!("RGB output"),
                }
            };
            assert_eq!(bits(&a.pixels), bits(&b.pixels), "{what} {sample_type:?}");
            // The GPU-decoded frame's demosaic claimed its copy, unless hot
            // pixel repair rewrote the plane; the host-decoded one uploaded.
            let claimed = |frame: &develop::DevelopedFrame| -> u64 {
                frame
                    .trace
                    .steps
                    .iter()
                    .filter_map(|s| s.gpu.as_ref())
                    .map(|g| g.claimed)
                    .sum()
            };
            assert_eq!(claimed(&a) > 0, what != "hot pixels", "{what} {sample_type:?}");
            assert_eq!(claimed(&b), 0, "{what}");
            assert_eq!(a.crop, b.crop, "{what}");
        }
    }
}
