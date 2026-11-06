//! ProRes RAW decoder demosaic on the GPU: the frames the clip delivers
//! through the Vulkan and auto backends are the host's, bit for bit, and so
//! are the packets developed whole on the GPU.
#[path = "../../../tests/support/prores_raw.rs"]
mod prores_raw;
use prores_raw::{display_matrix, set_display_matrix, spec, write_clip};
use proresraw_rs::synth::Spec;
use std::path::Path;
use vkraw_core::{
    backend::{ComputeBackend, CpuBackend},
    develop::{DevelopOptions, DevelopedFrame, DevelopedPixels, develop_packet, develop_rgb},
    encoding::ExrSampleType,
    image::{HalfRgbImage, OrientOptions},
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

/// Frame `index` of `path` as a packet for a develop to decode.
fn packet(path: &Path, index: u32) -> vkraw_core::raw::PacketFrame {
    let request = DecodeRequest {
        normalize: Normalize::Yes,
        orient: OrientOptions::default(),
        samples: Samples::DecoderRgb,
        resident: true,
    };
    match source::decode(&FrameSource::clip_frame(path, index), request).unwrap() {
        Decoded::Packet(packet) => packet,
        _ => panic!("asked for a packet"),
    }
}

/// `options` with highlight reconstruction off and the decoder demosaic:
/// a develop that leaves nothing for the host.
fn decoder_options() -> DevelopOptions {
    DevelopOptions {
        samples: Samples::DecoderRgb,
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    }
}

/// Whether `developed`'s output is `host`'s f32 output bit for bit, or for
/// half output its EXR rounding: None, or where they first differ.
fn first_difference(developed: &DevelopedFrame, host: &DevelopedFrame) -> Option<(usize, usize)> {
    let DevelopedPixels::Rgb(expected) = &host.pixels else {
        panic!("the host develops f32")
    };
    match &developed.pixels {
        DevelopedPixels::RgbHalf(half) => {
            let expected = HalfRgbImage::from_rgb(expected);
            assert_eq!(half.size(), expected.size());
            (0..3).find_map(|c| {
                let (a, b) = (&half.planes()[c], &expected.planes()[c]);
                a.iter().zip(b).position(|(a, b)| a != b).map(|i| (c, i))
            })
        }
        DevelopedPixels::Rgb(rgb) => {
            assert_eq!(rgb.size(), expected.size());
            (0..3).find_map(|c| {
                let (a, b) = (rgb.planes()[c].data(), expected.planes()[c].data());
                a.iter()
                    .zip(b)
                    .position(|(a, b)| a.to_bits() != b.to_bits())
                    .map(|i| (c, i))
            })
        }
        DevelopedPixels::Cfa { .. } => panic!("RGB output"),
    }
}

/// A synthetic clip with a crop and invalid tiles, stored turned by `exif`.
fn turned_clip(dir: &Path, exif: u8) -> std::path::PathBuf {
    let path = dir.join(format!("{exif}.mov"));
    let spec = Spec {
        crop: proresraw_rs::Crop {
            left: 16,
            right: 8,
            top: 4,
            bottom: 2,
        },
        valid_tiles: false,
        ..Spec::new(240, 176, proresraw_rs::BayerPattern::Grbg)
    };
    write_clip(&path, &spec, 3, (25, 1));
    set_display_matrix(&path, display_matrix(exif));
    path
}

/// A packet developed in one GPU submission, in any of the eight
/// orientations, half or f32, gives the host's develop of the host's
/// decode bit for bit, with its metadata but for the backend and its
/// warnings, skipped tiles included; through the auto backend too.
#[test]
fn packets_develop_on_the_gpu_as_the_host_develops_its_frames() {
    let Some(gpu) = gpu() else { return };
    let auto = AutoBackend::new();
    let dir = tempfile::tempdir().unwrap();
    let options = decoder_options();
    let mut warned = false;
    for exif in 1..=8 {
        let path = turned_clip(dir.path(), exif);
        for index in 0..3 {
            let (frame, _) = decoder_rgb(&path, index, &CpuBackend);
            let host = develop_rgb(frame, &options, &CpuBackend).unwrap();
            warned |= host.warnings.iter().any(|w| w.contains("tiles"));
            for sample_type in [ExrSampleType::Half, ExrSampleType::Float] {
                for backend in [&gpu as &dyn ComputeBackend, &auto] {
                    let developed =
                        develop_packet(packet(&path, index), &options, backend, sample_type)
                            .unwrap();
                    let what = format!("orientation {exif}, frame {index}, {sample_type:?}");
                    let step = developed.trace.step("ProRes RAW develop").expect(&what);
                    assert_eq!(step.ran, Ran::Gpu, "{what}");
                    assert!(step.gpu.as_ref().is_some_and(|d| d.uploaded > 0), "{what}");
                    assert_eq!(
                        matches!(developed.pixels, DevelopedPixels::RgbHalf(_)),
                        sample_type == ExrSampleType::Half,
                        "{what}"
                    );
                    assert_eq!(first_difference(&developed, &host), None, "{what}");
                    assert_eq!(developed.crop, host.crop, "{what}");
                    assert_eq!(developed.warnings, host.warnings, "{what}");
                    let mut expected = host.metadata.clone();
                    expected.insert("backend".into(), backend.name().into());
                    expected.insert(
                        "demosaic".into(),
                        "proresraw_rs Apple-compatible demosaic (GPU)".into(),
                    );
                    assert_eq!(developed.metadata, expected, "{what}");
                }
            }
        }
    }
    assert!(warned, "no frame had invalid tiles");
}

/// With a known lateral CA solve, a frame shown as stored is warped in the
/// same submission by the demosaic routes' warp, which matches the host's
/// to its usual tolerance rather than bit for bit; a turned frame leaves the
/// correction to the host and matches exactly.
#[test]
fn packets_with_a_known_lateral_ca_solve_warp_on_the_gpu_when_shown_as_stored() {
    let Some(gpu) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let solve: vkraw_core::lateral_ca::Solve = "0.002 0.0005 0 0.4 -0.2 -0.0015 0 0.0003 -0.1 0.3"
        .parse()
        .unwrap();
    let options = DevelopOptions {
        lateral_ca: Some(Default::default()),
        lateral_ca_source: vkraw_core::lateral_ca::Source::Fixed(solve),
        ..decoder_options()
    };
    for exif in [1, 3, 6] {
        let path = turned_clip(dir.path(), exif);
        let (frame, _) = decoder_rgb(&path, 0, &CpuBackend);
        let host = develop_rgb(frame, &options, &CpuBackend).unwrap();
        let developed =
            develop_packet(packet(&path, 0), &options, &gpu, ExrSampleType::Float).unwrap();
        assert_eq!(
            developed.metadata["lateral-ca-model"],
            host.metadata["lateral-ca-model"]
        );
        assert_eq!(
            developed.metadata["lateral-ca"],
            host.metadata["lateral-ca"]
        );
        if exif != 1 {
            // Decoded on the GPU, read back and developed on the host.
            assert!(developed.trace.step("ProRes RAW develop").is_none());
            let decode = developed.trace.step("ProRes RAW decode").unwrap();
            assert_eq!(decode.ran, Ran::Gpu);
            assert_eq!(first_difference(&developed, &host), None, "{exif}");
            continue;
        }
        let step = developed.trace.step("ProRes RAW develop").unwrap();
        assert_eq!(step.ran, Ran::Gpu);
        let (DevelopedPixels::Rgb(a), DevelopedPixels::Rgb(b)) = (&developed.pixels, &host.pixels)
        else {
            panic!("f32 output")
        };
        let worst = a
            .planes()
            .iter()
            .zip(b.planes())
            .flat_map(|(a, b)| a.data().iter().zip(b.data()).map(|(a, b)| (a - b).abs()))
            .fold(0f32, f32::max);
        eprintln!("lateral CA on the GPU against the host: worst {worst}");
        assert!(worst < 1e-4, "worst {worst}");
        // Green is not warped, so it stays exact.
        assert_eq!(a.planes()[1].data(), b.planes()[1].data());
    }
}

/// A GPU memory limit the packet's develop does not fit leaves the frame to
/// the host route, which then gives the host's develop exactly.
#[test]
fn a_packet_beyond_the_gpu_memory_limit_develops_on_the_host() {
    let Some(gpu) = gpu() else { return };
    let gpu = gpu.with_memory_limit(1 << 20).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = turned_clip(dir.path(), 6);
    let options = decoder_options();
    let (frame, _) = decoder_rgb(&path, 0, &CpuBackend);
    let host = develop_rgb(frame, &options, &CpuBackend).unwrap();
    let developed = develop_packet(packet(&path, 0), &options, &gpu, ExrSampleType::Half).unwrap();
    assert!(developed.trace.step("ProRes RAW develop").is_none());
    let decode = developed.trace.step("ProRes RAW decode").unwrap();
    assert_eq!(decode.ran, Ran::Cpu);
    assert_eq!(first_difference(&developed, &host), None);
    assert_eq!(developed.metadata, host.metadata);
    assert_eq!(developed.warnings, host.warnings);
}

/// The first clip in `root` (or a directory in it) whose file name contains
/// one of `names`, case-insensitively.
fn dataset_clip(root: &Path, names: &[&str]) -> Option<std::path::PathBuf> {
    let mut clips = Vec::new();
    for entry in std::fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            clips.extend(std::fs::read_dir(&path).unwrap().map(|e| e.unwrap().path()));
        } else {
            clips.push(path);
        }
    }
    clips.sort();
    clips.into_iter().find(|p| {
        source::supported(p)
            && p.file_name().is_some_and(|f| {
                let f = f.to_string_lossy().to_lowercase();
                names.iter().any(|name| f.contains(name))
            })
    })
}

/// Real clips, when `VKRAW_PRORES_RAW_DATASET` names a directory of them:
/// the first frame of the FX6, a7S III, iPhone (stored turned) and S5 clips
/// developed whole on the GPU, half and f32, equals the host's develop of
/// the host's decode bit for bit. Run it in release.
#[test]
fn dataset_packets_develop_as_the_host() {
    let Some(root) = std::env::var_os("VKRAW_PRORES_RAW_DATASET") else {
        return;
    };
    let Some(gpu) = gpu() else { return };
    let options = decoder_options();
    for names in [
        &["fx6"][..],
        &["a7s"],
        &["iphone", "a001"],
        &["s5", "prores_raw_test"],
    ] {
        let Some(path) = dataset_clip(root.as_ref(), names) else {
            eprintln!("no clip named like {names:?} in the dataset; skipped");
            continue;
        };
        let start = std::time::Instant::now();
        let (frame, _) = decoder_rgb(&path, 0, &CpuBackend);
        let host = develop_rgb(frame, &options, &CpuBackend).unwrap();
        let host_time = start.elapsed();
        for sample_type in [ExrSampleType::Half, ExrSampleType::Float] {
            let start = std::time::Instant::now();
            let developed = develop_packet(packet(&path, 0), &options, &gpu, sample_type).unwrap();
            eprintln!(
                "{}: host {host_time:.1?}, GPU {sample_type:?} {:.1?}",
                path.display(),
                start.elapsed()
            );
            let what = format!("{} {sample_type:?}", path.display());
            let step = developed.trace.step("ProRes RAW develop").expect(&what);
            assert_eq!(step.ran, Ran::Gpu, "{what}");
            assert_eq!(first_difference(&developed, &host), None, "{what}");
            assert_eq!(developed.warnings, host.warnings, "{what}");
        }
    }
}
