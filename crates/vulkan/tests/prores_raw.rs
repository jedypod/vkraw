//! ProRes RAW decoder demosaic on the GPU: the frames the clip delivers
//! through the Vulkan and auto backends are the host's, bit for bit.
#[path = "../../../tests/support/prores_raw.rs"]
mod prores_raw;
use prores_raw::{set_display_matrix, spec, write_clip};
use proresraw_rs::synth::Spec;
use std::path::Path;
use vkraw_core::{
    backend::{ComputeBackend, CpuBackend},
    image::OrientOptions,
    raw::{DecodeRequest, Decoded, Normalize, RgbFrame, Samples},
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

/// Frame `index` of `path` as decoder RGB through `backend`, and where it
/// ran.
fn decoder_rgb(path: &Path, index: u32, backend: &dyn ComputeBackend) -> (RgbFrame, Route) {
    let request = DecodeRequest {
        normalize: Normalize::Yes,
        orient: OrientOptions::default(),
        samples: Samples::DecoderRgb,
        resident: false,
    };
    let mut route = Route::default();
    let source = FrameSource::clip_frame(path, index);
    match source::decode_on(&source, request, backend, &mut route).unwrap() {
        Decoded::Rgb(rgb) => (rgb, route),
        _ => panic!("asked the decoder for RGB"),
    }
}

fn assert_identical(gpu: &RgbFrame, host: &RgbFrame) {
    assert_eq!(gpu.rgb.size(), host.rgb.size());
    for (c, (g, h)) in gpu.rgb.planes().iter().zip(host.rgb.planes()).enumerate() {
        let differ = g
            .data()
            .iter()
            .zip(h.data())
            .position(|(g, h)| g.to_bits() != h.to_bits());
        assert_eq!(differ, None, "plane {c}");
    }
    assert_eq!(gpu.crop, host.crop);
    assert_eq!(gpu.applied_orientation, host.applied_orientation);
    assert_eq!(gpu.metadata.warnings, host.metadata.warnings);
    assert_eq!(gpu.metadata.exif, host.metadata.exif);
}

#[test]
fn clip_frames_develop_on_the_gpu_as_on_the_host() {
    let Some(gpu) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gpu.mov");
    let spec = Spec {
        crop: proresraw_rs::Crop {
            left: 16,
            right: 8,
            top: 4,
            bottom: 2,
        },
        // Random tile headers: some tiles are invalid and skipped.
        valid_tiles: false,
        ..Spec::new(240, 176, proresraw_rs::BayerPattern::Gbrg)
    };
    write_clip(&path, &spec, 3, (25, 1));
    // A quarter turn, as an iPhone held upright records.
    set_display_matrix(&path, [0, 0x1_0000, -0x1_0000, 0]);
    let auto = AutoBackend::new();
    let mut warned = false;
    for index in 0..3 {
        let (host, route) = decoder_rgb(&path, index, &CpuBackend);
        warned |= host.metadata.warnings.iter().any(|w| w.contains("tiles"));
        assert_eq!(route.ran, Ran::Cpu);
        let (on_gpu, route) = decoder_rgb(&path, index, &gpu);
        assert_eq!(route.ran, Ran::Gpu);
        assert!(route.gpu.is_some_and(|d| d.uploaded > 0));
        assert_eq!(on_gpu.demosaic, format!("{} (GPU)", host.demosaic));
        assert_identical(&on_gpu, &host);
        let (automatic, route) = decoder_rgb(&path, index, &auto);
        assert_eq!(route.ran, Ran::Gpu);
        assert_identical(&automatic, &host);
    }
    assert!(warned, "no frame had invalid tiles");
}

/// Reduced decodes and the mosaic stay on the host whatever the backend.
#[test]
fn reduced_decodes_and_the_mosaic_stay_on_the_host() {
    let Some(gpu) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("host.mov");
    write_clip(&path, &spec(), 1, (25, 1));
    for samples in [
        Samples::Mosaic,
        Samples::Reduced(vkraw_core::raw::Reduction::Half),
    ] {
        let request = DecodeRequest {
            normalize: Normalize::Yes,
            orient: OrientOptions::default(),
            samples,
            resident: false,
        };
        let mut route = Route::default();
        let source = FrameSource::clip_frame(&path, 0);
        source::decode_on(&source, request, &gpu, &mut route).unwrap();
        assert_eq!(route.ran, Ran::Cpu, "{samples:?}");
    }
}
