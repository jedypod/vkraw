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

fn try_mosaic(
    path: &Path,
    index: u32,
    backend: &dyn ComputeBackend,
) -> anyhow::Result<(RawFrame, Route)> {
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
    )?;
    match decoded {
        Decoded::Cfa(frame) => Ok((frame, route)),
        _ => panic!("a full-size ProRes RAW frame is its mosaic"),
    }
}

fn mosaic(path: &Path, index: u32, backend: &dyn ComputeBackend) -> (RawFrame, Route) {
    try_mosaic(path, index, backend).unwrap()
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
            let a =
                develop::develop_for_output(decoded, &options, &gpu, sample_type.into()).unwrap();
            let b = develop::develop_for_output(host, &options, &gpu, sample_type.into()).unwrap();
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
            assert_eq!(
                claimed(&a) > 0,
                what != "hot pixels",
                "{what} {sample_type:?}"
            );
            assert_eq!(claimed(&b), 0, "{what}");
            assert_eq!(a.crop, b.crop, "{what}");
        }
    }
}

/// A frame at each decoder downscale level, deferred to the develop and
/// decoded and developed on the GPU in one go, equals the CPU's decode and
/// develop of the same level: its geometry and metadata, and its output
/// bit for bit (the table holds the host's values and the colour runs
/// unfused), in every orientation, f32 and half. With the default
/// post-filter, which runs in the log transfer, the device's log2 and exp2
/// round a few ulps off the host's: f32 output within 1e-5 of the larger of
/// the value and 1, half within one binary16 step.
#[test]
fn deferred_levels_develop_as_on_the_cpu() {
    use vkraw_core::raw::Level;
    let Some(gpu) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let defaults = DevelopOptions {
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    };
    let unfiltered = DevelopOptions {
        algorithm: defaults.algorithm.unfiltered().unwrap().clone(),
        ..defaults.clone()
    };
    for (exif, filtered) in [1u8, 3, 6, 8]
        .into_iter()
        .flat_map(|e| [(e, false), (e, true)])
    {
        let options = if filtered { &defaults } else { &unfiltered };
        let path = dir.path().join(format!("A{exif}.mov"));
        let spec = Spec {
            width: 256,
            height: 128,
            crop: proresraw_rs::Crop {
                left: 16,
                right: 8,
                top: 8,
                bottom: 4,
            },
            ..spec()
        };
        write_clip(&path, &spec, 1, (25, 1));
        set_display_matrix(&path, display_matrix(exif));
        let source = FrameSource::clip_frame(&path, 0);
        for level in Level::ALL {
            let options = DevelopOptions {
                samples: Samples::Downscaled(level),
                ..options.clone()
            };
            let request = DecodeRequest::for_options(&options);
            let Decoded::Rgb(host) = source::decode(&source, request).unwrap() else {
                panic!("a level is RGB");
            };
            for sample_type in [ExrSampleType::Float, ExrSampleType::Half] {
                let what = format!(
                    "level {} turned {exif} {sample_type:?} filtered {filtered}",
                    level.number()
                );
                let mut route = Route::default();
                let Decoded::Deferred(deferred) =
                    source::decode_deferred(&source, request, &gpu, &mut route).unwrap()
                else {
                    panic!("{what}: a level defers");
                };
                assert_eq!(deferred.oriented_size(), host.rgb.size(), "{what}");
                assert_eq!(deferred.crop, host.crop, "{what}");
                assert_eq!(deferred.active_area, host.active_area, "{what}");
                assert_eq!(deferred.clipping, host.clipping, "{what}");
                assert_eq!(deferred.demosaic, host.demosaic, "{what}");
                assert_eq!(deferred.metadata.exif, host.metadata.exif, "{what}");
                let developed =
                    develop::develop_deferred(deferred, &options, &gpu, sample_type.into())
                        .unwrap();
                let mut cpu = develop::develop_rgb(host.clone(), &options, &CpuBackend).unwrap();
                if sample_type == ExrSampleType::Half
                    && let DevelopedPixels::Rgb(rgb) = &cpu.pixels
                {
                    cpu.pixels =
                        DevelopedPixels::RgbHalf(vkraw_core::image::HalfRgbImage::from_rgb(rgb));
                }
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
                let (a, b) = (bits(&developed.pixels), bits(&cpu.pixels));
                assert_eq!(a.len(), b.len(), "{what}");
                if filtered {
                    let off = a
                        .iter()
                        .zip(&b)
                        .filter(|&(&a, &b)| match sample_type {
                            ExrSampleType::Float => {
                                let (a, b) = (f32::from_bits(a), f32::from_bits(b));
                                (a - b).abs() > b.abs().max(1.) * 1e-5
                            }
                            ExrSampleType::Half => a.abs_diff(b) > 1,
                        })
                        .count();
                    assert_eq!(off, 0, "{what}");
                } else {
                    assert_eq!(a, b, "{what}");
                }
                assert_eq!(developed.crop, cpu.crop, "{what}");
                let step = developed.trace.step("decode and develop").unwrap();
                assert_eq!(step.ran, Ran::Gpu, "{what}");
            }
        }
    }
}

/// A full-size frame deferred as a mosaic for a develop with RHI (the
/// default), on `gpu`.
fn deferred_mosaic(path: &Path, gpu: &VulkanBackend) -> vkraw_core::raw::DeferredFrame {
    let options = DevelopOptions::default();
    assert!(develop::defers_sparse(&options, gpu));
    let allow = source::Deferral {
        rgb: false,
        mosaic: true,
    };
    let mut route = Route::default();
    match source::decode_deferred_with(
        &FrameSource::clip_frame(path, 0),
        DecodeRequest::for_options(&options),
        allow,
        gpu,
        &mut route,
    )
    .unwrap()
    {
        Decoded::Deferred(frame) => frame,
        _ => panic!("a full-size frame defers as a mosaic"),
    }
}

/// Bright synthetic frames (a low white level clips much of the noise), in
/// four orientations.
fn bright_clips(dir: &Path) -> Vec<std::path::PathBuf> {
    [1u8, 3, 6, 8]
        .into_iter()
        .map(|exif| {
            let path = dir.join(format!("bright{exif}.mov"));
            let spec = Spec {
                width: 256,
                height: 160,
                white_level: 1200,
                ..spec()
            };
            write_clip(&path, &spec, 1, (25, 1));
            set_display_matrix(&path, display_matrix(exif));
            path
        })
        .collect()
}

/// The clip estimator's samples taken on the GPU from the parked mosaic are
/// the host's samples of the host-decoded mosaic, bit for bit, and the
/// gathered tiles hold the host's mosaic, zeros elsewhere.
#[test]
fn parked_mosaics_give_the_hosts_samples_and_tiles() {
    use vkraw_core::{
        backend::{ClipSampling, HotTiles, MosaicJob},
        highlight::clipping::{self, SampleGrid},
    };
    let Some(gpu) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    for path in bright_clips(dir.path()) {
        let frame = deferred_mosaic(&path, &gpu);
        let (host, _) = mosaic(&path, 0, &CpuBackend);
        let vkraw_core::backend::DecodeJob::ProResRawMosaic {
            packet,
            table,
            size,
            orientation,
            pattern,
            margins,
        } = &frame.job
        else {
            panic!("a mosaic job");
        };
        assert_eq!(*pattern, host.mosaic.pattern);
        assert_eq!(*margins, host.clipping);
        let header = proresraw_rs::parse_header(packet).unwrap();
        let active = frame.active_area;
        let sampling = ClipSampling {
            grid: SampleGrid::new(active).unwrap(),
            ranges: SampleGrid::flat_ranges(*margins),
            channels: [0, 1, 2, 3].map(|p| pattern.channel(p % 2, p / 2)),
        };
        let job = MosaicJob::ProResRaw {
            packet,
            header: &header,
            table,
            size: *size,
            orientation: *orientation,
        };
        let mut route = Route::default();
        let parked = gpu
            .try_park_mosaic(job, Some(&sampling), &mut route)
            .unwrap()
            .expect("the GPU parks the mosaic");
        assert!(parked.resident.is_sparse());
        let expected = clipping::sample(&host.mosaic, active, *margins);
        let samples = parked.samples.unwrap();
        assert_eq!(samples.values.len(), expected.values.len());
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&samples.values),
            bits(&expected.values),
            "{}",
            path.display()
        );
        assert_eq!(samples.flat, expected.flat, "{}", path.display());
        // Tiles above a threshold half way up the range, grown by one.
        let tiles = HotTiles {
            size: host.mosaic.size(),
            tile: 32,
            thresholds: [0.5; 4],
            grow: 1,
        };
        let plane = gpu
            .try_gather_tiles(&parked.resident, &tiles, &mut route)
            .unwrap()
            .expect("the parked mosaic is claimable");
        let width = host.mosaic.size().width;
        let (mut kept, mut zeroed) = (0, 0);
        for (i, (&g, &h)) in plane.data().iter().zip(host.mosaic.samples()).enumerate() {
            if g.to_bits() == h.to_bits() {
                kept += 1;
            } else {
                assert_eq!(g, 0., "sample ({}, {})", i % width, i / width);
                zeroed += 1;
            }
        }
        assert!(kept > 0, "{}", path.display());
        // Every sample above the threshold is in a gathered tile.
        for (&g, &h) in plane.data().iter().zip(host.mosaic.samples()) {
            if h > 0.5 {
                assert_eq!(g.to_bits(), h.to_bits());
            }
        }
        eprintln!("{}: {kept} gathered, {zeroed} not", path.display());
        // The parked copy stays claimable for the demosaic.
        assert!(
            gpu.try_gather_tiles(&parked.resident, &tiles, &mut route)
                .unwrap()
                .is_some()
        );
    }
}

/// A full-size frame developed with RHI from a parked mosaic and only its
/// highlight tiles equals the frame decoded in full and developed on the
/// same GPU, bit for bit, in every orientation, f32 and half.
#[test]
fn sparse_develops_equal_the_full_develop() {
    let Some(gpu) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let options = DevelopOptions::default();
    // The bright frames exceed binary16; frames at the default white level
    // develop to half output too.
    let normal = dir.path().join("normal.mov");
    write_clip(
        &normal,
        &Spec {
            width: 256,
            height: 160,
            ..spec()
        },
        1,
        (25, 1),
    );
    let cases = bright_clips(dir.path())
        .into_iter()
        .map(|p| (p, ExrSampleType::Float))
        .chain([
            (normal.clone(), ExrSampleType::Float),
            (normal, ExrSampleType::Half),
        ]);
    for (path, sample_type) in cases {
        {
            let what = format!("{} {sample_type:?}", path.display());
            let sparse = develop::develop_deferred(
                deferred_mosaic(&path, &gpu),
                &options,
                &gpu,
                sample_type.into(),
            )
            .unwrap();
            let (host, _) = mosaic(&path, 0, &CpuBackend);
            let full =
                develop::develop_for_output(host, &options, &gpu, sample_type.into()).unwrap();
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
            assert_eq!(bits(&sparse.pixels), bits(&full.pixels), "{what}");
            assert_eq!(sparse.crop, full.crop, "{what}");
            for key in ["highlight-clipping", "highlight-clipping-source"] {
                assert_eq!(
                    sparse.metadata.get(key),
                    full.metadata.get(key),
                    "{what} {key}"
                );
            }
            let steps: Vec<_> = sparse
                .trace
                .steps
                .iter()
                .map(|s| (s.name, s.note.clone()))
                .collect();
            assert!(
                sparse.trace.step("decode (sparse)").is_some(),
                "{what}: {steps:?}"
            );
            let claimed: u64 = sparse
                .trace
                .steps
                .iter()
                .filter_map(|s| s.gpu.as_ref())
                .map(|g| g.claimed)
                .sum();
            assert!(
                claimed > 0,
                "{what}: the demosaic claimed the parked mosaic"
            );
        }
    }
}

/// Frames whose decoder levels clip in places, in every orientation: what a
/// develop with RHI repairs, within binary16's range after it.
fn bright_level_clips(dir: &Path) -> Vec<(std::path::PathBuf, u8)> {
    [1u8, 3, 6, 8]
        .into_iter()
        .map(|exif| {
            let path = dir.join(format!("bright-level{exif}.mov"));
            let spec = Spec {
                width: 512,
                height: 320,
                white_level: 30000,
                ..spec()
            };
            write_clip(&path, &spec, 1, (25, 1));
            set_display_matrix(&path, display_matrix(exif));
            (path, exif)
        })
        .collect()
}

/// A level of `path` deferred for a develop with `options`, on `gpu`.
fn deferred_level(
    path: &Path,
    options: &DevelopOptions,
    gpu: &VulkanBackend,
) -> vkraw_core::raw::DeferredFrame {
    assert!(develop::defers(options, gpu));
    let mut route = Route::default();
    match source::decode_deferred(
        &FrameSource::clip_frame(path, 0),
        DecodeRequest::for_options(options),
        gpu,
        &mut route,
    )
    .unwrap()
    {
        Decoded::Deferred(frame) => frame,
        _ => panic!("a level with RHI defers"),
    }
}

/// A decoder level developed with RHI (the default) from parked RGB and
/// only its highlight tiles equals the level decoded on the host and
/// developed on the same GPU: bit for bit without the post-filter (the
/// level decode and the repair are the host's, the colour unfused), within
/// the transfer's rounding with it; in every orientation, f32 and half,
/// with the host route's highlight metadata and the parked route's steps.
#[test]
fn parked_levels_with_rhi_develop_as_the_host_decode() {
    use vkraw_core::raw::Level;
    let Some(gpu) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let filtered = DevelopOptions::default();
    let unfiltered = DevelopOptions {
        algorithm: filtered.algorithm.unfiltered().unwrap().clone(),
        ..filtered.clone()
    };
    for (path, exif) in bright_level_clips(dir.path()) {
        for level in [Level::ALL[0], Level::ALL[1]] {
            for (options, filter) in [(&unfiltered, false), (&filtered, true)] {
                let options = DevelopOptions {
                    samples: Samples::Downscaled(level),
                    ..options.clone()
                };
                for sample_type in [ExrSampleType::Float, ExrSampleType::Half] {
                    let what = format!(
                        "level {} turned {exif} {sample_type:?} filtered {filter}",
                        level.number()
                    );
                    let parked = develop::develop_deferred(
                        deferred_level(&path, &options, &gpu),
                        &options,
                        &gpu,
                        sample_type.into(),
                    )
                    .unwrap();
                    let source = FrameSource::clip_frame(&path, 0);
                    let Decoded::Rgb(host) =
                        source::decode(&source, DecodeRequest::for_options(&options)).unwrap()
                    else {
                        panic!("a level is RGB");
                    };
                    let mut full = develop::develop_rgb(host, &options, &gpu).unwrap();
                    if sample_type == ExrSampleType::Half
                        && let DevelopedPixels::Rgb(rgb) = &full.pixels
                    {
                        full.pixels = DevelopedPixels::RgbHalf(
                            vkraw_core::image::HalfRgbImage::from_rgb(rgb),
                        );
                    }
                    let steps: Vec<_> = parked
                        .trace
                        .steps
                        .iter()
                        .map(|s| (s.name, s.ran, s.note.clone()))
                        .collect();
                    for step in ["decode (sparse)", "highlights", "develop"] {
                        assert!(parked.trace.step(step).is_some(), "{what}: {steps:?}");
                    }
                    assert_eq!(parked.trace.step("develop").unwrap().ran, Ran::Gpu);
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
                    let (a, b) = (bits(&parked.pixels), bits(&full.pixels));
                    assert_eq!(a.len(), b.len(), "{what}");
                    let off = a
                        .iter()
                        .zip(&b)
                        .filter(|&(&a, &b)| match (filter, sample_type) {
                            (false, _) => a != b,
                            (true, ExrSampleType::Float) => {
                                let (a, b) = (f32::from_bits(a), f32::from_bits(b));
                                (a - b).abs() > b.abs().max(1.) * 1e-5
                            }
                            (true, ExrSampleType::Half) => a.abs_diff(b) > 1,
                        })
                        .count();
                    assert_eq!(off, 0, "{what}: {off} of {} differ", a.len());
                    // RHI repaired the frame: without it, samples differ.
                    let off_options = DevelopOptions {
                        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
                        ..options.clone()
                    };
                    let unrepaired = develop::develop_deferred(
                        deferred_level(&path, &off_options, &gpu),
                        &off_options,
                        &gpu,
                        sample_type.into(),
                    )
                    .unwrap();
                    let repaired = bits(&unrepaired.pixels)
                        .iter()
                        .zip(&a)
                        .filter(|(a, b)| a != b)
                        .count();
                    assert!(repaired > 100, "{what}: RHI changed {repaired} samples");
                    assert_eq!(parked.crop, full.crop, "{what}");
                    assert_eq!(parked.warnings, full.warnings, "{what}");
                    for (key, value) in &full.metadata {
                        if key == "demosaic" || key == "backend" {
                            continue;
                        }
                        assert_eq!(parked.metadata.get(key), Some(value), "{what} {key}");
                    }
                }
            }
        }
    }
}

/// The tiles gathered from parked RGB are the host decode's, zeros
/// elsewhere ([`vkraw_core::backend::RgbHotTiles::gather`]), in every
/// orientation; and once the parked copy is evicted, the gather and the
/// develop decline.
#[test]
fn parked_rgb_gives_the_hosts_tiles_until_it_is_evicted() {
    use vkraw_core::{backend::RgbHotTiles, color::processing::PixelColor, raw::Level};
    let Some(gpu) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let options = DevelopOptions {
        samples: Samples::Downscaled(Level::ALL[0]),
        ..Default::default()
    };
    let color = PixelColor::new([1.; 3], vkraw_core::color::matrix::IDENTITY);
    for (path, exif) in bright_level_clips(dir.path()) {
        let frame = deferred_level(&path, &options, &gpu);
        let Decoded::Rgb(host) = source::decode(
            &FrameSource::clip_frame(&path, 0),
            DecodeRequest::for_options(&options),
        )
        .unwrap() else {
            panic!("a level is RGB");
        };
        let tiles = RgbHotTiles {
            size: frame.oriented_size(),
            tile: 32,
            thresholds: [0.9; 3],
            grow: 2,
        };
        let expected = tiles.gather(&host.rgb).unwrap();
        let hot = expected
            .planes()
            .iter()
            .flat_map(|p| p.data())
            .filter(|&&v| v != 0.)
            .count();
        assert!(
            hot > 0 && hot < 3 * frame.oriented_size().pixels(),
            "{exif}: {hot}"
        );
        let mut route = Route::default();
        let parked = gpu
            .try_park_rgb(&frame.job, frame.applied_orientation, &mut route)
            .unwrap()
            .expect("the level parks");
        let gathered = gpu
            .try_gather_rgb_tiles(&parked.resident, &tiles, &mut route)
            .unwrap()
            .expect("the parked RGB is there");
        for (a, b) in gathered.planes().iter().zip(expected.planes()) {
            let differ = a
                .data()
                .iter()
                .zip(b.data())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(differ, 0, "turned {exif}");
        }
        gpu.release_workspace();
        assert!(
            gpu.try_gather_rgb_tiles(&parked.resident, &tiles, &mut route)
                .unwrap()
                .is_none(),
            "turned {exif}: gathered after eviction"
        );
        assert!(
            gpu.try_develop_parked_rgb(
                &parked.resident,
                &gathered,
                &color,
                vkraw_core::backend::Output::Float,
                None,
                None,
                &mut route,
            )
            .unwrap()
            .is_none(),
            "turned {exif}: developed after eviction"
        );
    }
}

/// Trimming idle storage, as the scheduler does before each develop, keeps a
/// parked frame that another develop still needs, and frees it once nothing
/// does.
#[test]
fn a_trim_keeps_a_parked_frame_until_it_is_dropped() {
    use vkraw_core::raw::Level;
    let Some(gpu) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let options = DevelopOptions {
        samples: Samples::Downscaled(Level::ALL[0]),
        ..Default::default()
    };
    let (path, _) = bright_level_clips(dir.path()).remove(0);
    let frame = deferred_level(&path, &options, &gpu);
    let size = frame.oriented_size();
    let tiles = vkraw_core::backend::RgbHotTiles {
        size,
        tile: 32,
        thresholds: [0.9; 3],
        grow: 2,
    };
    let mut route = Route::default();
    let parked = gpu
        .try_park_rgb(&frame.job, frame.applied_orientation, &mut route)
        .unwrap()
        .expect("the level parks");
    gpu.trim_workspace(0, size);
    assert!(
        gpu.try_gather_rgb_tiles(&parked.resident, &tiles, &mut route)
            .unwrap()
            .is_some(),
        "the trim took a parked frame"
    );
    drop(parked);
    gpu.trim_workspace(0, size);
    assert_eq!(gpu.cached_workspace_bytes(), 0);
}

/// A movie exported from decoder levels with RHI through the scheduler,
/// which wraps the backend for its develops: every frame takes the parked
/// route (decoded, repaired from its tiles and developed on the GPU) and
/// is converted to Y'CbCr in the develop.
#[test]
fn a_scheduled_export_of_levels_with_rhi_parks_every_frame() {
    use std::sync::Arc;
    use vkraw_core::color::output::Transform;
    use vkraw_core::{
        color::curve::{Curve, CurveTable},
        prores::{
            ColorTags, FrameRate,
            encode::{Profile, Settings},
            movie::{self, Movie},
        },
        raw::Level,
        scheduling::{Job, ScheduleOptions},
    };
    let Some(gpu) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bright.mov");
    let spec = Spec {
        width: 512,
        height: 320,
        white_level: 30000,
        ..spec()
    };
    write_clip(&path, &spec, 3, (25, 1));
    let jobs: Vec<_> = (0..3)
        .map(|i| Job {
            input: FrameSource::clip_frame(&path, i),
            output: dir.path().join("unused.exr"),
        })
        .collect();
    let options = DevelopOptions {
        samples: Samples::Downscaled(Level::ALL[0]),
        ..Default::default()
    };
    let report = movie::run(
        &Movie {
            jobs: &jobs,
            slots: &[0, 1, 2],
            frames: 3,
            output: &dir.path().join("levels.mov"),
            overwrite: true,
        },
        &options,
        &Settings {
            profile: Profile::Hq,
            rate: FrameRate::new(25, 1).unwrap(),
            tags: ColorTags {
                primaries: 1,
                transfer: 1,
                matrix: 1,
            },
            pixel_aspect: vkraw_core::image::PixelAspect::Auto,
            framing: vkraw_core::framing::Framing::default(),
            capture_time: false,
        },
        &Arc::new(Transform {
            curve: CurveTable::new(Curve::LogC3),
            cube: None,
        }),
        &ScheduleOptions {
            threads: 4,
            max_inflight: 2,
            ..Default::default()
        },
        &gpu,
        None,
        |_| {},
    )
    .unwrap();
    assert_eq!(report.batch.frames.len(), 3);
    for frame in &report.batch.frames {
        let trace = &frame.result.as_ref().unwrap().trace;
        let steps: Vec<_> = trace
            .steps
            .iter()
            .map(|s| (s.name, s.ran, s.note.clone()))
            .collect();
        let parked = trace.step("decode (sparse)");
        assert!(parked.is_some_and(|s| s.ran == Ran::Gpu), "{steps:?}");
        assert!(trace.step(develop::VIDEO_STEP).is_some(), "{steps:?}");
    }
}

/// Metal shaders compile without wgpu's loop counter, so `proresraw_rs`'s
/// bitstream loop (`decode_streams`) must terminate and match the host bit
/// for bit on any corrupt entropy payload, including sparse-bit streams that
/// produce over-long 64-bit codewords (which shift the bit window by zero).
#[test]
fn corrupt_streams_terminate_and_match_the_host_decode() {
    use proresraw_rs::synth::Rng;
    let Some(gpu) = gpu() else { return };
    let dir = tempfile::tempdir().unwrap();
    let base_path = dir.path().join("base.mov");
    let packets = write_clip(&base_path, &spec(), 1, (25, 1));
    let packet = &packets[0];
    let base_file = std::fs::read(&base_path).unwrap();
    let packet_at = base_file
        .windows(packet.len())
        .position(|w| w == packet.as_slice())
        .expect("packet bytes in clip");
    let parsed = proresraw_rs::parse_frame(packet).unwrap();
    let mut stream_ranges = Vec::new();
    let mut tile_at = packet_at + proresraw_rs::header_len(packet).unwrap() + 2 * parsed.grid.len();
    for (i, tile) in parsed.tiles.iter().enumerate() {
        let parsed_tile = proresraw_rs::tile::Tile::parse(tile, i).unwrap();
        let mut pos = tile_at + usize::from(tile[0] >> 3);
        for s in parsed_tile.streams {
            stream_ranges.push(pos..pos + s.len());
            pos += s.len();
        }
        tile_at += tile.len();
    }
    assert!(!stream_ranges.is_empty());

    enum Payload {
        Fill(u8),
        Every4(u8),
        Prefix(&'static [u8]),
        BitStride(usize),
        Random { seed: u64, bias: u8 },
    }
    let kinds: &[(&str, &[(&str, Payload)])] = &[
        ("all-0x00", &[("zeros", Payload::Fill(0x00))]),
        ("all-0xff", &[("ones", Payload::Fill(0xff))]),
        (
            "isolated-bits",
            &[
                ("every4-0x01", Payload::Every4(0x01)),
                ("every4-0x02", Payload::Every4(0x02)),
                ("every4-0x04", Payload::Every4(0x04)),
                // FIRST_DC reads 13 bits (1 + 12 zeros), leaving 30 leading
                // zeros before bit 43 (0x10): LN_INITIAL and AC_INITIAL both
                // decode 64-bit codewords that drop zero bits from the window.
                ("ln-initial-64", Payload::Prefix(&[0x80, 0, 0, 0, 0, 0x10])),
                // Same 13-bit FIRST_DC, leaving 29 leading zeros (bit 42):
                // DC_RESET decodes a 64-bit codeword in multi-block tiles.
                ("dc-reset-64", Payload::Prefix(&[0x80, 0, 0, 0, 0, 0x20])),
                // Reaches RN_CB[25] (0x032) then 30 leading zeros: zeros run
                // wraps n backward (revisiting = true in decode_streams).
                (
                    "rn-wrap",
                    Payload::Prefix(&[0x80, 0x07, 0x94, 0x0c, 0xd0, 0, 0, 0, 0x20, 0, 0, 0, 0x10]),
                ),
                ("bit-stride-31", Payload::BitStride(31)),
                ("bit-stride-30", Payload::BitStride(30)),
            ],
        ),
        (
            "pseudo-random",
            &[
                ("seed-1", Payload::Random { seed: 1, bias: 1 }),
                ("seed-2", Payload::Random { seed: 2, bias: 1 }),
                ("seed-3", Payload::Random { seed: 3, bias: 1 }),
                ("sparse-4", Payload::Random { seed: 4, bias: 3 }),
                ("sparse-5", Payload::Random { seed: 5, bias: 3 }),
                ("sparse-6", Payload::Random { seed: 6, bias: 4 }),
            ],
        ),
    ];

    for (kind, cases) in kinds {
        let mut decoded_in_kind = 0usize;
        for (name, payload) in *cases {
            let mut file = base_file.clone();
            let mut rng = match *payload {
                Payload::Random { seed, .. } => Some(Rng::new(seed)),
                _ => None,
            };
            for range in &stream_ranges {
                let s = &mut file[range.clone()];
                match *payload {
                    Payload::Fill(byte) => s.fill(byte),
                    Payload::Every4(byte) => {
                        s.fill(0);
                        for b in s.iter_mut().skip(3).step_by(4) {
                            *b = byte;
                        }
                    }
                    Payload::Prefix(prefix) => {
                        s.fill(0);
                        let n = s.len().min(prefix.len());
                        s[..n].copy_from_slice(&prefix[..n]);
                    }
                    Payload::BitStride(stride) => {
                        s.fill(0);
                        let mut bit = 0;
                        while bit < s.len() * 8 {
                            s[bit / 8] |= 0x80 >> (bit % 8);
                            bit += stride;
                        }
                    }
                    Payload::Random { bias, .. } => {
                        let rng = rng.as_mut().unwrap();
                        for b in s.iter_mut() {
                            *b = (0..bias).fold(u32::MAX, |acc, _| acc & rng.next_u32()) as u8;
                        }
                    }
                }
            }
            let path = dir.path().join(format!("{kind}_{name}.mov"));
            std::fs::write(&path, &file).unwrap();
            let what = format!("{kind}/{name}");
            match (
                try_mosaic(&path, 0, &CpuBackend),
                try_mosaic(&path, 0, &gpu),
            ) {
                (Ok((host, _)), Ok((decoded, route))) => {
                    assert!(
                        host.metadata.warnings.is_empty(),
                        "{what}: unexpected warnings {:?}",
                        host.metadata.warnings
                    );
                    assert_eq!(route.ran, Ran::Gpu, "{what}");
                    assert_same(&decoded, &host, &what);
                    decoded_in_kind += 1;
                }
                (Err(_), Err(_)) => {}
                (Ok(_), Err(e)) => panic!("{what}: host decoded it, GPU failed: {e:#}"),
                (Err(e), Ok(_)) => panic!("{what}: host rejected it ({e:#}), GPU decoded it"),
            }
        }
        assert!(
            decoded_in_kind > 0,
            "{kind}: no damaged case decoded on host"
        );
    }
}
