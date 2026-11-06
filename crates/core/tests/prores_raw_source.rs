//! ProRes RAW clips decode through the source front door: levels, pattern,
//! crop, metadata, other movies, concurrent frames and a full batch.
#[path = "../../../tests/support/prores_raw.rs"]
mod prores_raw;
use prores_raw::{display_matrix, set_display_matrix, spec, write_clip, write_movie};
use proresraw_rs::{BLACK_LEVEL, synth::Spec};
use std::path::Path;
use vkraw_core::{
    backend::CpuBackend,
    develop::{CfaMode, DevelopOptions},
    encoding::ExrSettings,
    image::{BayerPattern, CfaPattern, OrientOptions, Orientation, Rect, Size},
    raw::{DecodeRequest, Decoded, Layout, Level, Normalize, Probed, RgbFrame, Samples},
    scheduling::{self, Job, ScheduleOptions},
    source::{self, FrameSource},
};

/// The mosaic of `source`, as every develop before decoder demosaic asked.
fn decode(
    source: &FrameSource,
    normalize: Normalize,
    orient: OrientOptions,
) -> anyhow::Result<Decoded> {
    let request = DecodeRequest {
        normalize,
        orient,
        samples: Samples::Mosaic,
        resident: false,
    };
    source::decode(source, request)
}

fn frame(path: &Path, index: u32) -> FrameSource {
    FrameSource::clip_frame(path, index)
}
fn mosaic(path: &Path, index: u32, normalize: Normalize) -> vkraw_core::raw::RawFrame {
    oriented(path, index, normalize, OrientOptions::default())
}
fn oriented(
    path: &Path,
    index: u32,
    normalize: Normalize,
    orient: OrientOptions,
) -> vkraw_core::raw::RawFrame {
    match decode(&frame(path, index), normalize, orient).unwrap() {
        Decoded::Cfa(raw) => raw,
        _ => panic!("a ProRes RAW frame is a mosaic"),
    }
}

#[test]
fn frames_decode_to_the_linearized_sensels() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("A001.mov");
    let spec = Spec {
        white_level: 4095 + BLACK_LEVEL,
        wb: (1.5, 0.75),
        color_matrix: [[0.7, 0.2, 0.1], [0.3, 1.0, -0.3], [0.0, -0.4, 1.5]],
        gain: 8.,
        wb_cct: 5235,
        ..spec()
    };
    let packets = write_clip(&path, &spec, 3, (24000, 1001));
    let clip = source::open_clip(&path).unwrap();
    let size = Size::new(48, 32).unwrap();
    assert_eq!(clip.summary().frames, 3);
    assert_eq!(clip.summary().fps, (24000, 1001));
    assert_eq!(clip.summary().size, size);
    assert_eq!(
        source::probe(&frame(&path, 1), Samples::Mosaic)
            .unwrap()
            .unwrap()
            .size,
        size
    );
    let white = f32::from(spec.white_level);
    for (index, packet) in packets.iter().enumerate() {
        let expected = proresraw_rs::decode_frame(packet).unwrap().linearize();
        let raw = mosaic(&path, index as u32, Normalize::Yes);
        assert_eq!(raw.mosaic.pattern, CfaPattern::Bayer(BayerPattern::Rggb));
        assert_eq!(raw.active_area, Rect::full(size));
        assert_eq!(raw.crop, Rect::full(size));
        assert_eq!(raw.white_level, white);
        let scale = white - f32::from(BLACK_LEVEL);
        for (got, s) in raw.mosaic.samples().iter().zip(&expected) {
            assert_eq!(*got, (f32::from(*s) - f32::from(BLACK_LEVEL)) / scale);
        }
        let m = &raw.metadata;
        assert_eq!(m.make, "test");
        assert_eq!(m.as_shot_gains, Some([1.5, 1., 0.75]));
        assert_eq!(m.tags[&50778], [21.]);
        // The tag is XYZ to camera: the inverse of the header matrix.
        let inverse = &m.tags[&50721];
        assert_eq!(inverse.len(), 9);
        for r in 0..3 {
            for c in 0..3 {
                let product: f64 = (0..3)
                    .map(|k| f64::from(spec.color_matrix[r][k]) * inverse[3 * k + c])
                    .sum();
                let identity = if r == c { 1. } else { 0. };
                assert!((product - identity).abs() < 1e-6, "{product}");
            }
        }
        assert_eq!(m.exif["prores-raw/frame"], index.to_string());
        assert_eq!(m.exif["prores-raw/fps"], "24000/1001");
        assert_eq!(m.exif["prores-raw/white-level"], "4351");
        assert_eq!(m.exif["prores-raw/gain"], "8");
        assert_eq!(m.exif["prores-raw/baseline-exposure-ev"], "3.0000");
        assert_eq!(m.exif["prores-raw/wb-cct"], "5235");
        assert!(m.warnings.is_empty(), "{:?}", m.warnings);
        assert_eq!(
            source::stored_bytes(&frame(&path, index as u32)).unwrap(),
            packet.len()
        );
    }
    let codes = mosaic(&path, 0, Normalize::RawCodes);
    let first = proresraw_rs::decode_frame(&packets[0]).unwrap().linearize()[0];
    assert_eq!(codes.mosaic.samples()[0], f32::from(first) / white);
    let shot = source::shot_info(&frame(&path, 2)).unwrap();
    assert_eq!(shot.make, "test");
    assert_eq!(shot.size, Some(size));
}

#[test]
fn the_display_matrix_turns_the_frames() {
    const ONE: i32 = 0x1_0000;
    let dir = tempfile::tempdir().unwrap();
    let spec = Spec {
        crop: proresraw_rs::Crop {
            left: 16,
            right: 8,
            top: 4,
            bottom: 2,
        },
        ..spec()
    };
    let stored = dir.path().join("stored.mov");
    write_clip(&stored, &spec, 1, (30, 1));
    let reference = mosaic(&stored, 0, Normalize::Yes);
    assert_eq!(reference.source_orientation, Orientation::IDENTITY);
    let size = reference.mosaic.size();
    for (matrix, orientation, pattern) in [
        // Blackmagic Cam's iPhone clips: stored upside down.
        ([-ONE, 0, 0, -ONE], 3, BayerPattern::Bggr),
        // An iPhone held upright: a quarter turn clockwise.
        ([0, ONE, -ONE, 0], 6, BayerPattern::Grbg),
    ] {
        let path = dir.path().join(format!("{orientation}.mov"));
        std::fs::copy(&stored, &path).unwrap();
        set_display_matrix(&path, matrix);
        let orientation = Orientation(orientation);
        let raw = mosaic(&path, 0, Normalize::Yes);
        assert_eq!(raw.source_orientation, orientation);
        assert_eq!(raw.applied_orientation, orientation);
        assert_eq!(raw.mosaic.size(), orientation.output_size(size));
        assert_eq!(raw.mosaic.pattern, CfaPattern::Bayer(pattern));
        let out = raw.mosaic.size();
        for y in 0..out.height {
            for x in 0..out.width {
                let (sx, sy) = orientation.source_pixel(x, y, size);
                assert_eq!(
                    raw.mosaic.samples()[y * out.width + x],
                    reference.mosaic.samples()[sy * size.width + sx]
                );
            }
        }
        // The recommended crop turns with the frame.
        let (left, top) = orientation.output_pixel(16, 4, size);
        let (right, bottom) = orientation.output_pixel(size.width - 9, size.height - 3, size);
        assert_eq!(
            raw.crop,
            Rect {
                x: left.min(right),
                y: top.min(bottom),
                width: left.abs_diff(right) + 1,
                height: top.abs_diff(bottom) + 1,
            }
        );
        // Ignoring the recorded orientation shows the frames as stored.
        let ignore = OrientOptions {
            ignore_metadata: true,
        };
        let raw = oriented(&path, 0, Normalize::Yes, ignore);
        assert_eq!(raw.source_orientation, orientation);
        assert_eq!(raw.applied_orientation, Orientation::IDENTITY);
        assert_eq!(raw.mosaic.samples(), reference.mosaic.samples());
    }
}

fn request(samples: Samples, orient: OrientOptions) -> DecodeRequest {
    DecodeRequest {
        normalize: Normalize::Yes,
        orient,
        samples,
        resident: false,
    }
}
fn rgb(path: &Path, samples: Samples) -> RgbFrame {
    match source::decode(&frame(path, 0), request(samples, OrientOptions::default())).unwrap() {
        Decoded::Rgb(rgb) => rgb,
        _ => panic!("asked the decoder for RGB"),
    }
}

#[test]
fn the_decoder_demosaics_on_request() {
    const ONE: i32 = 0x1_0000;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("turned.mov");
    let spec = Spec {
        crop: proresraw_rs::Crop {
            left: 16,
            right: 8,
            top: 4,
            bottom: 2,
        },
        ..spec()
    };
    let packets = write_clip(&path, &spec, 1, (30, 1));
    // A quarter turn clockwise, as an iPhone held upright records.
    set_display_matrix(&path, [0, ONE, -ONE, 0]);
    let orientation = Orientation(6);
    let size = Size::new(48, 32).unwrap();
    assert_eq!(
        source::probe(&frame(&path, 0), Samples::DecoderRgb)
            .unwrap()
            .unwrap(),
        Probed {
            size,
            layout: Layout::Rgb
        }
    );
    let decoded = rgb(&path, Samples::DecoderRgb);
    assert_eq!(decoded.rgb.size(), orientation.output_size(size));
    assert_eq!(decoded.applied_orientation, orientation);
    assert_eq!(decoded.clipping, Some([1.; 3]));
    assert_eq!(decoded.demosaic, "proresraw_rs Apple-compatible demosaic");
    assert_eq!(
        decoded.metadata.as_shot_gains,
        Some([spec.wb.0.into(), 1., spec.wb.1.into()])
    );
    let (left, top) = orientation.output_pixel(16, 4, size);
    let (right, bottom) = orientation.output_pixel(size.width - 9, size.height - 3, size);
    assert_eq!(
        decoded.crop,
        Rect {
            x: left.min(right),
            y: top.min(bottom),
            width: left.abs_diff(right) + 1,
            height: top.abs_diff(bottom) + 1,
        }
    );
    // The crate's conversion, turned with the frame.
    let packet = &packets[0];
    let coded = proresraw_rs::decode_frame(packet).unwrap();
    let expected = proresraw_rs::develop(&coded, proresraw_rs::Stage::Demosaiced);
    let out = decoded.rgb.size();
    for y in 0..out.height {
        for x in 0..out.width {
            let (sx, sy) = orientation.source_pixel(x, y, size);
            let at = (sy * size.width + sx) * 3;
            assert_eq!(decoded.rgb.get(x, y), expected.data[at..at + 3]);
        }
    }
    // As stored, the crate's planes become the frame without a turn.
    let ignore = OrientOptions {
        ignore_metadata: true,
    };
    let stored = match source::decode(&frame(&path, 0), request(Samples::DecoderRgb, ignore)) {
        Ok(Decoded::Rgb(rgb)) => rgb,
        _ => panic!("asked the decoder for RGB"),
    };
    assert_eq!(stored.applied_orientation, Orientation::IDENTITY);
    assert_eq!(stored.rgb.size(), size);
    for y in 0..size.height {
        for x in 0..size.width {
            let at = (y * size.width + x) * 3;
            assert_eq!(stored.rgb.get(x, y), expected.data[at..at + 3]);
        }
    }
    // A CFA export takes the mosaic whatever the option says.
    let options = DevelopOptions {
        cfa: Some(CfaMode::Normalized),
        samples: Samples::DecoderRgb,
        ..Default::default()
    };
    let cfa = source::decode(&frame(&path, 0), DecodeRequest::for_options(&options)).unwrap();
    assert!(matches!(cfa, Decoded::Cfa(_)));
}

#[test]
fn reduced_decodes_come_straight_from_the_bitstream() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reduced.mov");
    let spec = Spec {
        crop: proresraw_rs::Crop {
            left: 16,
            right: 8,
            top: 4,
            bottom: 2,
        },
        ..spec()
    };
    let packets = write_clip(&path, &spec, 1, (30, 1));
    let white = f32::from(spec.white_level);
    let black = f32::from(BLACK_LEVEL);
    for (reduction, scale) in [
        (Level::One, proresraw_rs::Scale::Half),
        (Level::Two, proresraw_rs::Scale::Quarter),
        (Level::Three, proresraw_rs::Scale::Eighth),
    ] {
        let f = 2 << reduction.index();
        let size = Size::new(48 / f, 32 / f).unwrap();
        let samples = Samples::Downscaled(reduction);
        assert_eq!(
            source::probe(&frame(&path, 0), samples).unwrap().unwrap(),
            Probed {
                size,
                layout: Layout::Rgb
            }
        );
        let decoded = rgb(&path, samples);
        assert_eq!(decoded.rgb.size(), size);
        // Each edge of the crop (16..40 by 4..30) divided, rounded down.
        assert_eq!(
            decoded.crop,
            Rect {
                x: 16 / f,
                y: 4 / f,
                width: 40 / f - 16 / f,
                height: 30 / f - 4 / f,
            }
        );
        assert_eq!(decoded.active_area, Rect::full(size));
        assert_eq!(decoded.clipping, Some([1.; 3]));
        assert_eq!(decoded.white_level, white);
        assert_eq!(
            decoded.metadata.exif["decoder-downscale"],
            reduction.number().to_string()
        );
        assert!(
            decoded
                .demosaic
                .contains(&format!("level {}", reduction.number())),
            "{}",
            decoded.demosaic
        );
        let expected = proresraw_rs::decode_frame_reduced(&packets[0], scale)
            .unwrap()
            .to_packed();
        for y in 0..size.height {
            for x in 0..size.width {
                let at = (y * size.width + x) * 3;
                let want: [f32; 3] = std::array::from_fn(|c| {
                    (f32::from(expected[at + c]) - black) / (white - black)
                });
                assert_eq!(decoded.rgb.get(x, y), want);
            }
        }
    }
}

#[test]
fn every_bayer_pattern_and_the_recommended_crop_are_kept() {
    let dir = tempfile::tempdir().unwrap();
    let patterns = [
        (proresraw_rs::BayerPattern::Rggb, BayerPattern::Rggb),
        (proresraw_rs::BayerPattern::Grbg, BayerPattern::Grbg),
        (proresraw_rs::BayerPattern::Gbrg, BayerPattern::Gbrg),
        (proresraw_rs::BayerPattern::Bggr, BayerPattern::Bggr),
    ];
    for (i, (coded, pattern)) in patterns.into_iter().enumerate() {
        let path = dir.path().join(format!("{i}.MOV"));
        let spec = Spec {
            pattern: coded,
            crop: proresraw_rs::Crop {
                left: 16,
                right: 8,
                top: 4,
                bottom: 2,
            },
            ..spec()
        };
        write_clip(&path, &spec, 1, (25, 1));
        let raw = mosaic(&path, 0, Normalize::Yes);
        assert_eq!(raw.mosaic.pattern, CfaPattern::Bayer(pattern));
        assert_eq!(
            raw.crop,
            Rect {
                x: 16,
                y: 4,
                width: 48 - 24,
                height: 32 - 6
            }
        );
        assert_eq!(raw.active_area, Rect::full(Size::new(48, 32).unwrap()));
        assert_eq!(raw.metadata.exif["prores-raw/crop-left"], "16");
    }
}

#[test]
fn invalid_tiles_are_reported_on_the_frame() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiles.mov");
    let mut packets = write_clip(&path, &spec(), 1, (25, 1));
    // Zero the first tile's qscale: Apple's decoder skips such a tile.
    let packet = &mut packets[0];
    let parsed = proresraw_rs::parse_frame(packet).unwrap();
    let first_tile = parsed.tiles[0].as_ptr() as usize - packet.as_ptr() as usize;
    packet[first_tile + 1] = 0;
    assert_eq!(
        proresraw_rs::decode_frame(packet).unwrap().skipped_tiles,
        [0]
    );
    let packets = packets.clone();
    let spec = spec();
    let format = vkraw_core::prores::mov::VideoFormat {
        fourcc: *b"aprh",
        compressor: "Apple ProRes RAW HQ",
        width: spec.width,
        height: spec.height,
        rate: vkraw_core::prores::FrameRate::new(25, 1).unwrap(),
        color: vkraw_core::prores::ColorTags::UNSPECIFIED,
    };
    let mut writer = vkraw_core::prores::mov::MovWriter::create(&path, format, 1, true).unwrap();
    writer.write(0, &packets[0]).unwrap();
    writer.finish().unwrap().finish().unwrap();
    let raw = mosaic(&path, 0, Normalize::Yes);
    assert_eq!(
        raw.metadata.warnings.len(),
        1,
        "{:?}",
        raw.metadata.warnings
    );
    assert!(
        raw.metadata.warnings[0].contains("1 tiles of frame 0"),
        "{:?}",
        raw.metadata.warnings
    );
}

#[test]
fn bad_requests_fail_clearly() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("A001.mov");
    write_clip(&path, &spec(), 2, (25, 1));
    let Err(error) = decode(&frame(&path, 2), Normalize::Yes, OrientOptions::default()) else {
        panic!("frame 2 of 2 decoded");
    };
    assert!(format!("{error:#}").contains("has 2 frames"), "{error:#}");
    let error = source::probe(&FrameSource::still(&path), Samples::Mosaic).unwrap_err();
    assert!(format!("{error:#}").contains("is a clip"), "{error:#}");
    assert!(source::supported(&path) && source::is_clip(&path));
    assert!(!source::is_companion(&path));
}

#[test]
fn other_movies_are_not_supported_and_say_what_they_are() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("render.mov");
    write_movie(&path, b"apch", &spec(), 1, (25, 1));
    // By extension it could be a clip; by content it is not an input.
    assert!(source::is_clip(&path));
    assert!(!source::supported(&path));
    let Err(error) = source::open_clip(&path) else {
        panic!("a ProRes 422 movie opened as a clip");
    };
    assert!(format!("{error:#}").contains("apch"), "{error:#}");
    assert!(
        format!("{error:#}").contains("not a ProRes RAW"),
        "{error:#}"
    );
    std::fs::write(&path, b"not a movie at all").unwrap();
    assert!(!source::supported(&path));
    assert!(source::open_clip(&path).is_err());
}

#[test]
fn clips_are_reopened_when_the_file_changes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cached.mov");
    write_clip(&path, &spec(), 2, (25, 1));
    let first = source::open_clip(&path).unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &first,
        &source::open_clip(&path).unwrap()
    ));
    write_clip(&path, &spec(), 4, (25, 1));
    let reopened = source::open_clip(&path).unwrap();
    assert!(!std::sync::Arc::ptr_eq(&first, &reopened));
    assert_eq!(reopened.summary().frames, 4);
}

#[test]
fn frames_decode_concurrently() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("threads.mov");
    let packets = write_clip(&path, &spec(), 6, (50, 1));
    std::thread::scope(|s| {
        for (index, packet) in packets.iter().enumerate() {
            let path = &path;
            s.spawn(move || {
                let raw = mosaic(path, index as u32, Normalize::RawCodes);
                let expected = proresraw_rs::decode_frame(packet).unwrap().linearize();
                let white = f32::from(spec().white_level);
                for (got, s) in raw.mosaic.samples().iter().zip(&expected) {
                    assert_eq!(*got, f32::from(*s) / white);
                }
            });
        }
    });
}

#[test]
fn clip_frames_run_through_a_batch() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("batch.mov");
    write_clip(&path, &spec(), 3, (25, 1));
    let jobs: Vec<_> = (0..3)
        .map(|i| Job {
            input: frame(&path, i),
            output: dir.path().join(format!("batch.{i:05}.exr")),
        })
        .collect();
    let report = scheduling::run(
        &jobs,
        &DevelopOptions::default(),
        &ExrSettings::default(),
        &ScheduleOptions {
            threads: 2,
            ..Default::default()
        },
        &CpuBackend,
    )
    .unwrap();
    for frame in &report.frames {
        assert!(frame.result.is_ok(), "{:?}", frame.result);
    }
    assert!(jobs.iter().all(|j| j.output.is_file()));
}

#[test]
fn decoder_rgb_develops_with_its_origin_in_the_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("decoded.mov");
    write_clip(&path, &spec(), 2, (25, 1));
    for (samples, demosaic, reduction) in [
        (
            Samples::DecoderRgb,
            "proresraw_rs Apple-compatible demosaic",
            None,
        ),
        (
            Samples::Downscaled(Level::One),
            "proresraw_rs decoder downscale level 1 (1 pixel per 2×2 sensels)",
            Some("1"),
        ),
    ] {
        let options = DevelopOptions {
            samples,
            ..Default::default()
        };
        let developed =
            vkraw_core::develop::develop_rgb(rgb(&path, samples), &options, &CpuBackend).unwrap();
        let metadata = &developed.metadata;
        assert_eq!(metadata["source-layout"], "demosaiced linear RGB");
        assert_eq!(metadata["demosaic"], demosaic);
        assert_eq!(metadata["highlight-clipping-source"], "decoder");
        assert_eq!(
            metadata.get("decoder-downscale").map(String::as_str),
            reduction
        );
        // And through a batch, planned from the delivered size.
        let jobs: Vec<_> = (0..2)
            .map(|i| Job {
                input: frame(&path, i),
                output: dir.path().join(format!("{}.{i:05}.exr", demosaic.len())),
            })
            .collect();
        let report = scheduling::run(
            &jobs,
            &options,
            &ExrSettings::default(),
            &ScheduleOptions::default(),
            &CpuBackend,
        )
        .unwrap();
        for frame in &report.frames {
            assert!(frame.result.is_ok(), "{:?}", frame.result);
        }
    }
}

/// A backend standing in for a GPU: it "develops" every ProRes RAW frame
/// into planes of a ramp, reporting `skipped` tiles, or declines it.
struct Planted {
    develops: bool,
    skipped: usize,
}
impl vkraw_core::backend::ComputeBackend for Planted {
    fn try_develop_prores_raw(
        &self,
        _: &[u8],
        header: &proresraw_rs::FrameHeader,
        stage: proresraw_rs::Stage,
        route: &mut vkraw_core::trace::Route,
    ) -> anyhow::Result<Option<vkraw_core::backend::DecoderPlanes>> {
        assert_eq!(stage, proresraw_rs::Stage::Demosaiced);
        if !self.develops {
            route.note = Some("declined".into());
            return Ok(None);
        }
        route.ran_on_gpu();
        let n = usize::from(header.width) * usize::from(header.height);
        Ok(Some(vkraw_core::backend::DecoderPlanes {
            planes: std::array::from_fn(|c| (0..n).map(|i| (i * 3 + c) as f32 / 1e4).collect()),
            skipped_tiles: self.skipped,
        }))
    }
    fn name(&self) -> &'static str {
        "planted"
    }
    fn supports(&self, _: &dyn vkraw_core::backend::DemosaicAlgorithm) -> bool {
        true
    }
    fn working_bytes(
        &self,
        size: Size,
        algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm,
    ) -> anyhow::Result<usize> {
        CpuBackend.working_bytes(size, algorithm)
    }
    fn demosaic(
        &self,
        algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm,
        input: &vkraw_core::image::CfaImage<vkraw_core::image::Interpolation>,
    ) -> anyhow::Result<vkraw_core::image::RgbImage<vkraw_core::image::Interpolation>> {
        CpuBackend.demosaic(algorithm, input)
    }
}

/// The decoder demosaic asks the backend first: planes it returns become
/// the frame, marked as the GPU's, with its skipped tiles warned about and
/// the decode step traced where it ran; a backend that declines leaves the
/// frame to the host, with the same result as the CPU backend's.
#[test]
fn the_decoder_demosaic_takes_a_backends_planes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gpu.mov");
    write_clip(&path, &spec(), 2, (25, 1));
    let size = Size::new(48, 32).unwrap();
    let decode_on = |backend: &Planted, route: &mut vkraw_core::trace::Route| {
        let request = request(Samples::DecoderRgb, OrientOptions::default());
        match source::decode_on(&frame(&path, 0), request, backend, route).unwrap() {
            Decoded::Rgb(rgb) => rgb,
            _ => panic!("asked the decoder for RGB"),
        }
    };
    let gpu = Planted {
        develops: true,
        skipped: 2,
    };
    let mut route = vkraw_core::trace::Route::default();
    let planted = decode_on(&gpu, &mut route);
    assert_eq!(route.ran, vkraw_core::trace::Ran::Gpu);
    assert_eq!(
        planted.demosaic,
        "proresraw_rs Apple-compatible demosaic (GPU)"
    );
    assert_eq!(planted.rgb.size(), size);
    for (c, plane) in planted.rgb.planes().iter().enumerate() {
        for (i, v) in plane.data().iter().enumerate() {
            assert_eq!(*v, (i * 3 + c) as f32 / 1e4);
        }
    }
    assert_eq!(planted.metadata.exif["prores-raw/frame"], "0");
    assert!(
        planted
            .metadata
            .warnings
            .iter()
            .any(|w| w.contains("2 tiles of frame 0")),
        "{:?}",
        planted.metadata.warnings
    );

    let declined = Planted {
        develops: false,
        skipped: 0,
    };
    let mut route = vkraw_core::trace::Route::default();
    let host = decode_on(&declined, &mut route);
    assert_eq!(route.ran, vkraw_core::trace::Ran::Cpu);
    assert_eq!(route.note.as_deref(), Some("declined"));
    let cpu = rgb(&path, Samples::DecoderRgb);
    assert_eq!(host.demosaic, cpu.demosaic);
    for (h, c) in host.rgb.planes().iter().zip(cpu.rgb.planes()) {
        assert_eq!(h.data(), c.data());
    }
    assert!(host.metadata.warnings.is_empty());

    // A batch traces the decode where it ran.
    let options = DevelopOptions {
        samples: Samples::DecoderRgb,
        ..Default::default()
    };
    for (backend, ran) in [
        (&gpu, vkraw_core::trace::Ran::Gpu),
        (&declined, vkraw_core::trace::Ran::Cpu),
    ] {
        let jobs = [Job {
            input: frame(&path, 1),
            output: dir.path().join(format!("{}.exr", ran.label())),
        }];
        let report = scheduling::run(
            &jobs,
            &options,
            &ExrSettings::default(),
            &ScheduleOptions::default(),
            backend,
        )
        .unwrap();
        let timings = report.frames[0].result.as_ref().unwrap();
        let decode = timings.trace.step("decode").unwrap();
        assert_eq!(decode.ran, ran);
    }
}

/// A backend that would develop ProRes RAW frames from their packets on a
/// GPU, for the requests developing on it makes.
struct Resident;
impl vkraw_core::backend::ComputeBackend for Resident {
    fn develops_prores_raw_resident(&self) -> bool {
        true
    }
    fn name(&self) -> &'static str {
        "resident"
    }
    fn supports(&self, _: &dyn vkraw_core::backend::DemosaicAlgorithm) -> bool {
        true
    }
    fn working_bytes(
        &self,
        size: Size,
        algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm,
    ) -> anyhow::Result<usize> {
        CpuBackend.working_bytes(size, algorithm)
    }
    fn demosaic(
        &self,
        algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm,
        input: &vkraw_core::image::CfaImage<vkraw_core::image::Interpolation>,
    ) -> anyhow::Result<vkraw_core::image::RgbImage<vkraw_core::image::Interpolation>> {
        CpuBackend.demosaic(algorithm, input)
    }
}

/// A develop asks for a packet only from a backend that develops one on
/// its GPU, for full-resolution decoder RGB, when nothing on the host reads
/// the pixels: no CFA export, no highlight method reading clip levels, no
/// axial CA, and no lateral CA solve still to measure.
#[test]
fn develops_ask_for_packets_only_when_no_host_stage_reads_the_pixels() {
    use vkraw_core::lateral_ca::{Shared, Source};
    let full = DevelopOptions {
        samples: Samples::DecoderRgb,
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    };
    let resident = |options: &DevelopOptions| DecodeRequest::for_develop(options, &Resident);
    assert!(resident(&full).resident);
    assert_eq!(
        DecodeRequest {
            resident: false,
            ..resident(&full)
        },
        DecodeRequest::for_options(&full)
    );
    assert!(!DecodeRequest::for_develop(&full, &CpuBackend).resident);
    assert!(!DecodeRequest::for_options(&full).resident);
    let solve: vkraw_core::lateral_ca::Solve = "0.001 0 0 0 0 -0.001 0 0 0 0".parse().unwrap();
    let solved = Shared::default();
    let _ = solved.set(solve.clone());
    for (source, expected) in [
        (Source::Measure, false),
        (Source::Fixed(solve), true),
        (Source::Shared(Shared::default()), false),
        (Source::Shared(solved), true),
    ] {
        let options = DevelopOptions {
            lateral_ca: Some(Default::default()),
            lateral_ca_source: source.clone(),
            ..full.clone()
        };
        assert_eq!(resident(&options).resident, expected, "{source:?}");
    }
    for declined in [
        // RHI reads the clip levels and rewrites the planes on the host.
        DevelopOptions {
            highlight: DevelopOptions::default().highlight,
            ..full.clone()
        },
        DevelopOptions {
            axial_ca: Some(Default::default()),
            ..full.clone()
        },
        DevelopOptions {
            cfa: Some(CfaMode::Normalized),
            ..full.clone()
        },
        DevelopOptions {
            samples: Samples::Mosaic,
            ..full.clone()
        },
        DevelopOptions {
            samples: Samples::Downscaled(Level::One),
            ..full.clone()
        },
    ] {
        assert!(!resident(&declined).resident);
    }
}

/// A resident request gets the frame's packet with the geometry and
/// metadata of its decoder RGB, in every orientation; decoding it gives the
/// frame the clip delivers otherwise, bit for bit, on the host and on a
/// backend's GPU, with the warning for skipped tiles.
#[test]
fn packets_materialize_as_the_clip_decodes_its_frames() {
    let dir = tempfile::tempdir().unwrap();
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
    let stored = dir.path().join("stored.mov");
    write_clip(&stored, &spec, 3, (25, 1));
    let mut warned = false;
    for exif in 1..=8 {
        let path = dir.path().join(format!("{exif}.mov"));
        std::fs::copy(&stored, &path).unwrap();
        set_display_matrix(&path, display_matrix(exif));
        for index in 0..3 {
            let packet_request = DecodeRequest {
                resident: true,
                ..request(Samples::DecoderRgb, OrientOptions::default())
            };
            let decoded = source::decode(&frame(&path, index), packet_request).unwrap();
            let expected = rgb_frame(&path, index);
            warned |= expected
                .metadata
                .warnings
                .iter()
                .any(|w| w.contains("tiles"));
            assert_eq!(decoded.size(), expected.rgb.size());
            assert_eq!(decoded.layout(), Layout::Rgb);
            let Decoded::Packet(packet) = decoded else {
                panic!("asked for a packet")
            };
            assert_eq!(packet.size, Size::new(240, 176).unwrap());
            assert_eq!(packet.crop, expected.crop);
            assert_eq!(packet.active_area, expected.active_area);
            assert_eq!(packet.applied_orientation, Orientation(exif));
            assert_eq!(packet.source_orientation, expected.source_orientation);
            assert_eq!(packet.white_level, expected.white_level);
            assert_eq!(Some(packet.clipping), expected.clipping);
            assert_eq!(packet.demosaic, expected.demosaic);
            assert_eq!(packet.metadata.exif, expected.metadata.exif);
            assert!(
                packet
                    .metadata
                    .warnings
                    .iter()
                    .all(|w| !w.contains("tiles"))
            );
            for (backend, ran) in [
                (
                    &CpuBackend as &dyn vkraw_core::backend::ComputeBackend,
                    vkraw_core::trace::Ran::Cpu,
                ),
                (
                    &Planted {
                        develops: false,
                        skipped: 0,
                    },
                    vkraw_core::trace::Ran::Cpu,
                ),
            ] {
                let mut route = vkraw_core::trace::Route::default();
                let materialized = packet.clone().materialize(backend, &mut route).unwrap();
                assert_eq!(route.ran, ran);
                assert_same_frame(&materialized, &expected);
            }
            // A backend's GPU planes become the frame as the clip turns them.
            let gpu = Planted {
                develops: true,
                skipped: 3,
            };
            let mut route = vkraw_core::trace::Route::default();
            let materialized = packet.clone().materialize(&gpu, &mut route).unwrap();
            let mut route = vkraw_core::trace::Route::default();
            let request = request(Samples::DecoderRgb, OrientOptions::default());
            let Decoded::Rgb(planted) =
                source::decode_on(&frame(&path, index), request, &gpu, &mut route).unwrap()
            else {
                panic!("asked the decoder for RGB")
            };
            assert_same_frame(&materialized, &planted);
        }
    }
    assert!(warned, "no frame had invalid tiles");
}
/// A backend that develops ProRes RAW packets on a pretend GPU: into black
/// half output reporting `skipped` tiles, or declining them. It records the
/// orientation and whether a lateral CA correction came with each, allows
/// `lanes` develops at once, and counts the most that ran at once.
struct Developing {
    develops: bool,
    skipped: usize,
    calls: std::sync::Mutex<Vec<(Orientation, bool)>>,
    lanes: usize,
    running: std::sync::atomic::AtomicUsize,
    most: std::sync::atomic::AtomicUsize,
}
impl Developing {
    fn new(develops: bool, skipped: usize) -> Self {
        Self {
            develops,
            skipped,
            calls: Default::default(),
            lanes: 1,
            running: Default::default(),
            most: Default::default(),
        }
    }
    fn with_lanes(self, lanes: usize) -> Self {
        Self { lanes, ..self }
    }
    /// Count a develop running while it holds the result, and keep it
    /// running until as many develops as the lanes allow have overlapped,
    /// or for a moment with one lane, so overlap is seen without timing
    /// luck.
    fn overlap(&self) -> impl Drop + '_ {
        use std::sync::atomic::Ordering::SeqCst;
        struct Running<'a>(&'a std::sync::atomic::AtomicUsize);
        impl Drop for Running<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, SeqCst);
            }
        }
        let now = self.running.fetch_add(1, SeqCst) + 1;
        self.most.fetch_max(now, SeqCst);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        if self.lanes == 1 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        while self.lanes > 1
            && self.most.load(SeqCst) < self.lanes
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Running(&self.running)
    }
}
impl vkraw_core::backend::ComputeBackend for Developing {
    fn try_develop_prores_raw_resident(
        &self,
        _: &[u8],
        header: &proresraw_rs::FrameHeader,
        orientation: Orientation,
        _: &vkraw_core::color::processing::PixelColor,
        sample_type: vkraw_core::encoding::ExrSampleType,
        correction: Option<vkraw_core::lateral_ca::Correction>,
        route: &mut vkraw_core::trace::Route,
    ) -> anyhow::Result<Option<vkraw_core::backend::GpuDeveloped>> {
        assert_eq!(sample_type, vkraw_core::encoding::ExrSampleType::Half);
        let _running = self.overlap();
        self.calls
            .lock()
            .unwrap()
            .push((orientation, correction.is_some()));
        if !self.develops {
            route.note = Some("declined".into());
            return Ok(None);
        }
        route.ran_on_gpu();
        let size = Size::new(header.width.into(), header.height.into()).unwrap();
        let size = orientation.output_size(size);
        let half = vkraw_core::image::HalfRgbImage::new(
            size,
            std::array::from_fn(|_| vec![0; size.pixels()]),
        )
        .unwrap();
        Ok(Some(vkraw_core::backend::GpuDeveloped {
            developed: vkraw_core::backend::Developed::Half(half),
            skipped_tiles: self.skipped,
        }))
    }
    fn develops_prores_raw_resident(&self) -> bool {
        true
    }
    fn prores_raw_resident_lanes(&self, _: &proresraw_rs::FrameHeader, _: usize, _: bool) -> usize {
        self.lanes
    }
    fn name(&self) -> &'static str {
        "developing"
    }
    fn supports(&self, _: &dyn vkraw_core::backend::DemosaicAlgorithm) -> bool {
        true
    }
    fn working_bytes(
        &self,
        size: Size,
        algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm,
    ) -> anyhow::Result<usize> {
        CpuBackend.working_bytes(size, algorithm)
    }
    fn demosaic(
        &self,
        algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm,
        input: &vkraw_core::image::CfaImage<vkraw_core::image::Interpolation>,
    ) -> anyhow::Result<vkraw_core::image::RgbImage<vkraw_core::image::Interpolation>> {
        CpuBackend.demosaic(algorithm, input)
    }
}

/// A packet develops on a backend that takes it with the host route's
/// metadata but for the backend and the demosaic, and the skipped tiles it
/// reports warned about where the host warns; a backend that declines it,
/// or a correction the GPU cannot warp, leaves the frame to the host, whose
/// develop it then matches exactly.
#[test]
fn packets_develop_on_the_gpu_or_as_the_host_develops_their_frames() {
    use vkraw_core::{develop::DevelopedPixels, encoding::ExrSampleType, lateral_ca::Source};
    let dir = tempfile::tempdir().unwrap();
    let spec = Spec {
        crop: proresraw_rs::Crop {
            left: 16,
            right: 8,
            top: 4,
            bottom: 2,
        },
        ..Spec::new(240, 176, proresraw_rs::BayerPattern::Rggb)
    };
    let stored = dir.path().join("stored.mov");
    write_clip(&stored, &spec, 1, (25, 1));
    let solve: vkraw_core::lateral_ca::Solve = "0.001 0 0 0 0 -0.001 0 0 0 0".parse().unwrap();
    let off = DevelopOptions {
        samples: Samples::DecoderRgb,
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    };
    let lateral = DevelopOptions {
        lateral_ca: Some(Default::default()),
        lateral_ca_source: Source::Fixed(solve),
        ..off.clone()
    };
    for (exif, options, gpu) in [
        (1, &off, true),
        (6, &off, true),
        (1, &lateral, true),
        // The GPU warps the planes as stored: a turned frame's correction
        // is the host's.
        (3, &lateral, false),
    ] {
        let path = dir.path().join(format!("{exif}.mov"));
        std::fs::copy(&stored, &path).unwrap();
        set_display_matrix(&path, display_matrix(exif));
        let packet = |path: &Path| {
            let request = DecodeRequest {
                resident: true,
                ..request(Samples::DecoderRgb, OrientOptions::default())
            };
            match source::decode(&frame(path, 0), request).unwrap() {
                Decoded::Packet(packet) => packet,
                _ => panic!("asked for a packet"),
            }
        };
        // The host's develop of the frame the GPU would decode: its planes
        // and three skipped tiles.
        let planted = Planted {
            develops: true,
            skipped: 3,
        };
        let mut route = vkraw_core::trace::Route::default();
        let host = vkraw_core::develop::develop_rgb(
            packet(&path).materialize(&planted, &mut route).unwrap(),
            options,
            &CpuBackend,
        )
        .unwrap();
        let backend = Developing::new(true, 3);
        let developed = vkraw_core::develop::develop_packet(
            packet(&path),
            options,
            &backend,
            ExrSampleType::Half,
        )
        .unwrap();
        let calls = backend.calls.into_inner().unwrap();
        if !gpu {
            assert!(calls.is_empty(), "{exif}");
            assert!(matches!(developed.pixels, DevelopedPixels::Rgb(_)));
            continue;
        }
        assert_eq!(
            calls,
            [(Orientation(exif), options.lateral_ca.is_some())],
            "{exif}"
        );
        let DevelopedPixels::RgbHalf(half) = &developed.pixels else {
            panic!("the backend's half output")
        };
        assert_eq!(half.size(), Orientation(exif).output_size(spec_size(&spec)));
        assert_eq!(developed.crop, host.crop);
        assert_eq!(developed.applied_orientation, host.applied_orientation);
        assert_eq!(developed.warnings, host.warnings);
        assert!(
            developed
                .warnings
                .iter()
                .any(|w| w.contains("3 tiles of frame 0"))
        );
        assert_eq!(developed.metadata["backend"], "developing");
        assert_eq!(
            developed.metadata["demosaic"],
            "proresraw_rs Apple-compatible demosaic (GPU)"
        );
        assert_eq!(developed.metadata["demosaic"], host.metadata["demosaic"]);
        let mut expected = host.metadata.clone();
        expected.insert("backend".into(), "developing".into());
        assert_eq!(developed.metadata, expected);
        if options.lateral_ca.is_some() {
            assert!(developed.metadata.contains_key("lateral-ca-model"));
        }
        let step = developed.trace.step("ProRes RAW develop").unwrap();
        assert_eq!(step.ran, vkraw_core::trace::Ran::Gpu);
    }

    // Declined: the host decodes and develops the frame, exactly as the
    // clip's own frame develops.
    let path = dir.path().join("1.mov");
    for options in [&off, &lateral] {
        let declining = Developing::new(false, 0);
        let request = DecodeRequest {
            resident: true,
            ..request(Samples::DecoderRgb, OrientOptions::default())
        };
        let Decoded::Packet(packet) = source::decode(&frame(&path, 0), request).unwrap() else {
            panic!("asked for a packet")
        };
        let developed =
            vkraw_core::develop::develop_packet(packet, options, &declining, ExrSampleType::Half)
                .unwrap();
        let host =
            vkraw_core::develop::develop_rgb(rgb_frame(&path, 0), options, &CpuBackend).unwrap();
        let (DevelopedPixels::Rgb(a), DevelopedPixels::Rgb(b)) = (&developed.pixels, &host.pixels)
        else {
            panic!("the host's f32 output")
        };
        for (a, b) in a.planes().iter().zip(b.planes()) {
            assert!(
                a.data()
                    .iter()
                    .zip(b.data())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        assert_eq!(developed.metadata, host.metadata);
        assert_eq!(developed.warnings, host.warnings);
        let decode = developed.trace.step("ProRes RAW decode").unwrap();
        assert_eq!(decode.ran, vkraw_core::trace::Ran::Cpu);
        assert_eq!(decode.note.as_deref(), Some("declined"));
    }
}
/// A batch develops two packets at once on a backend that allows two
/// lanes, and one at a time on a backend that allows one.
#[test]
fn batches_develop_packets_in_the_lanes_the_backend_allows() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lanes.mov");
    write_clip(&path, &spec(), 6, (25, 1));
    let options = DevelopOptions {
        samples: Samples::DecoderRgb,
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    };
    let settings = ExrSettings {
        sample_type: vkraw_core::encoding::ExrSampleType::Half,
        ..Default::default()
    };
    for lanes in [1, 2] {
        let jobs: Vec<Job> = (0..6)
            .map(|index| Job {
                input: frame(&path, index),
                output: dir.path().join(format!("{lanes}.{index}.exr")),
            })
            .collect();
        let backend = Developing::new(true, 0).with_lanes(lanes);
        let report = scheduling::run(
            &jobs,
            &options,
            &settings,
            &ScheduleOptions::default(),
            &backend,
        )
        .unwrap();
        for frame in &report.frames {
            let timings = frame.result.as_ref().unwrap();
            assert_eq!(
                timings.trace.step("ProRes RAW develop").unwrap().ran,
                vkraw_core::trace::Ran::Gpu
            );
        }
        assert_eq!(backend.calls.lock().unwrap().len(), jobs.len());
        let most = backend.most.load(std::sync::atomic::Ordering::SeqCst);
        assert_eq!(most, lanes, "develops at once with {lanes} lanes");
    }
}

fn spec_size(spec: &Spec) -> Size {
    Size::new(spec.width.into(), spec.height.into()).unwrap()
}

/// A batch on a backend that develops packets decodes nothing before the
/// develop, which then runs on the GPU or, declined, decodes on the host.
#[test]
fn batches_hand_packets_to_the_develop() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("batch.mov");
    write_clip(&path, &spec(), 1, (25, 1));
    let options = DevelopOptions {
        samples: Samples::DecoderRgb,
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    };
    let settings = ExrSettings {
        sample_type: vkraw_core::encoding::ExrSampleType::Half,
        ..Default::default()
    };
    for (develops, step) in [(true, "ProRes RAW develop"), (false, "ProRes RAW decode")] {
        let jobs = [Job {
            input: frame(&path, 0),
            output: dir.path().join(format!("{develops}.exr")),
        }];
        let backend = Developing::new(develops, 0);
        let report = scheduling::run(
            &jobs,
            &options,
            &settings,
            &ScheduleOptions::default(),
            &backend,
        )
        .unwrap();
        let timings = report.frames[0].result.as_ref().unwrap();
        assert_eq!(
            timings.trace.step("decode").unwrap().ran,
            vkraw_core::trace::Ran::Cpu
        );
        let ran = timings.trace.step(step).unwrap().ran;
        assert_eq!(ran == vkraw_core::trace::Ran::Gpu, develops, "{step}");
        assert_eq!(backend.calls.lock().unwrap().len(), 1);
        assert!(jobs[0].output.exists());
    }
}
fn rgb_frame(path: &Path, index: u32) -> RgbFrame {
    let request = request(Samples::DecoderRgb, OrientOptions::default());
    match source::decode(&frame(path, index), request).unwrap() {
        Decoded::Rgb(rgb) => rgb,
        _ => panic!("asked the decoder for RGB"),
    }
}
fn assert_same_frame(a: &RgbFrame, b: &RgbFrame) {
    assert_eq!(a.rgb.size(), b.rgb.size());
    for (a, b) in a.rgb.planes().iter().zip(b.rgb.planes()) {
        let differ = a
            .data()
            .iter()
            .zip(b.data())
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(differ, None);
    }
    assert_eq!(a.crop, b.crop);
    assert_eq!(a.active_area, b.active_area);
    assert_eq!(a.source_orientation, b.source_orientation);
    assert_eq!(a.applied_orientation, b.applied_orientation);
    assert_eq!(a.white_level, b.white_level);
    assert_eq!(a.clipping, b.clipping);
    assert_eq!(a.demosaic, b.demosaic);
    assert_eq!(a.metadata.warnings, b.metadata.warnings);
    assert_eq!(a.metadata.exif, b.metadata.exif);
    assert_eq!(a.metadata.tags, b.metadata.tags);
}

/// Real clips, when `VKRAW_PRORES_RAW_DATASET` names a directory of them
/// (one level of subdirectories is searched): every clip's first and last
/// frames decode to the clip's size, with the header's levels.
#[test]
fn dataset_clips_decode() {
    let Some(root) = std::env::var_os("VKRAW_PRORES_RAW_DATASET") else {
        return;
    };
    let mut clips = Vec::new();
    for entry in std::fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            clips.extend(std::fs::read_dir(&path).unwrap().map(|e| e.unwrap().path()));
        } else {
            clips.push(path);
        }
    }
    clips.retain(|p| p.is_file() && source::supported(p));
    assert!(!clips.is_empty(), "no ProRes RAW clips in the dataset");
    for path in clips {
        let clip = source::open_clip(&path).unwrap();
        let frames = clip.summary().frames;
        for index in [0, frames - 1] {
            let raw = mosaic(&path, index, Normalize::Yes);
            assert_eq!(
                raw.mosaic.size(),
                raw.applied_orientation.output_size(clip.summary().size),
                "{}",
                path.display()
            );
            assert!(raw.metadata.tags.contains_key(&50721));
            assert!(raw.white_level > f32::from(BLACK_LEVEL));
        }
        eprintln!(
            "{}: {frames} frames at {}/{}, {:?}",
            path.display(),
            clip.summary().fps.0,
            clip.summary().fps.1,
            clip.summary().size
        );
    }
}

/// The first clip in `VKRAW_PRORES_RAW_DATASET` whose file name contains
/// `name` (case-insensitively), searched like [`dataset_clips_decode`].
fn dataset_clip(name: &str) -> Option<std::path::PathBuf> {
    let root = std::env::var_os("VKRAW_PRORES_RAW_DATASET")?;
    let mut clips = Vec::new();
    for entry in std::fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            clips.extend(std::fs::read_dir(&path).unwrap().map(|e| e.unwrap().path()));
        } else {
            clips.push(path);
        }
    }
    let name = name.to_lowercase();
    let found = clips.into_iter().find(|p| {
        source::supported(p)
            && p.file_name()
                .is_some_and(|f| f.to_string_lossy().to_lowercase().contains(&name))
    });
    if found.is_none() {
        eprintln!("no clip named like {name} in the dataset; skipped");
    }
    found
}
/// Mean of each channel over the `block`-square tiles of `rgb` whose
/// channels all vary by less than `flat` of their mean, keyed by tile.
fn flat_means(
    rgb: &vkraw_core::image::RgbImage<vkraw_core::image::Linear>,
    block: usize,
    flat: f32,
) -> Vec<((usize, usize), [f32; 3])> {
    let size = rgb.size();
    let mut out = Vec::new();
    for ty in 0..size.height / block {
        for tx in 0..size.width / block {
            let mut sum = [0f64; 3];
            let mut squares = [0f64; 3];
            for y in ty * block..(ty + 1) * block {
                for x in tx * block..(tx + 1) * block {
                    for (c, v) in rgb.get(x, y).into_iter().enumerate() {
                        sum[c] += f64::from(v);
                        squares[c] += f64::from(v) * f64::from(v);
                    }
                }
            }
            let n = (block * block) as f64;
            let mean = sum.map(|s| s / n);
            let is_flat = (0..3).all(|c| {
                let deviation = (squares[c] / n - mean[c] * mean[c]).max(0.).sqrt();
                mean[c] > 0.02 && mean[c] < 0.5 && deviation < f64::from(flat) * mean[c]
            });
            if is_flat {
                out.push(((tx, ty), mean.map(|m| m as f32)));
            }
        }
    }
    out
}
/// The largest relative difference of the flat tiles `a` shares with `b`,
/// and how many there were.
fn worst_difference(
    a: &[((usize, usize), [f32; 3])],
    b: &[((usize, usize), [f32; 3])],
) -> (f32, usize) {
    let b: std::collections::HashMap<_, _> = b.iter().copied().collect();
    let mut worst = 0f32;
    let mut shared = 0;
    for (tile, mean) in a {
        if let Some(other) = b.get(tile) {
            shared += 1;
            for c in 0..3 {
                worst = worst.max((mean[c] - other[c]).abs() / other[c]);
            }
        }
    }
    (worst, shared)
}

/// Real clips: vkraw's demosaic and the decoder's agree where the picture is
/// flat (the mean of each 16x16 tile whose channels vary by under 2%); a half-size decode is the decoder's full result box-filtered there
/// too; a reduced decode has the size the probe promised. Bit parity with
/// Apple is the crate's job.
#[test]
fn dataset_decoder_demosaic_agrees_with_vkraws() {
    let Some(path) = dataset_clip("a7s") else {
        return;
    };
    let options = DevelopOptions {
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    };
    let pixels = |developed: vkraw_core::develop::DevelopedFrame| match developed.pixels {
        vkraw_core::develop::DevelopedPixels::Rgb(rgb) => rgb,
        _ => panic!("expected RGB"),
    };
    let ours = pixels(
        vkraw_core::develop::develop(mosaic(&path, 0, Normalize::Yes), &options, &CpuBackend)
            .unwrap(),
    );
    let full = pixels(
        vkraw_core::develop::develop_rgb(rgb(&path, Samples::DecoderRgb), &options, &CpuBackend)
            .unwrap(),
    );
    assert_eq!(ours.size(), full.size());
    let (worst, tiles) =
        worst_difference(&flat_means(&ours, 16, 0.02), &flat_means(&full, 16, 0.02));
    eprintln!(
        "off vs full: {tiles} flat 16x16 tiles, worst channel mean differs by {:.3}%",
        worst * 100.
    );
    assert!(tiles > 100, "only {tiles} flat tiles");
    // Measured 0.08% on the a7S III clip (2026-11-05).
    assert!(worst < 0.005, "{worst}");
    // Half size against the full result averaged over each 2x2 cell.
    let half = pixels(
        vkraw_core::develop::develop_rgb(
            rgb(&path, Samples::Downscaled(Level::One)),
            &options,
            &CpuBackend,
        )
        .unwrap(),
    );
    let size = half.size();
    let boxed = vkraw_core::image::RgbImage::<vkraw_core::image::Linear>::from_planes(
        std::array::from_fn(|c| {
            vkraw_core::image::Plane::from_fn(size, |x, y| {
                let at = |dx, dy| full.get(2 * x + dx, 2 * y + dy)[c];
                (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) / 4.
            })
        }),
    )
    .unwrap();
    let (worst, tiles) =
        worst_difference(&flat_means(&half, 8, 0.02), &flat_means(&boxed, 8, 0.02));
    eprintln!(
        "half vs boxed full: {tiles} flat 8x8 tiles, worst channel mean differs by {:.3}%",
        worst * 100.
    );
    assert!(tiles > 100, "only {tiles} flat tiles");
    // Measured 0.38%: the half decode takes one green of the two.
    assert!(worst < 0.02, "{worst}");
    if let Some(fx6) = dataset_clip("fx6") {
        let clip = source::open_clip(&fx6).unwrap();
        for reduction in Level::ALL {
            let samples = Samples::Downscaled(reduction);
            let decoded = rgb(&fx6, samples);
            let f = 2 << reduction.index();
            let expected = Size::new(
                clip.summary().size.width / f,
                clip.summary().size.height / f,
            )
            .unwrap();
            assert_eq!(
                decoded.rgb.size(),
                decoded.applied_orientation.output_size(expected)
            );
            assert_eq!(
                source::probe(&frame(&fx6, 0), samples)
                    .unwrap()
                    .unwrap()
                    .size,
                expected
            );
        }
    }
}
