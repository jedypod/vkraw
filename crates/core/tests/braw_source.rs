//! Blackmagic RAW clips decode through the source front door. The clips are
//! fixture samples in movies written by vkraw's own writer; every test skips
//! without `BRAW_FIXTURES`.
#[path = "../../../tests/support/braw.rs"]
mod braw;
use braw::{Meta, clip_metadata, coded_size, fixture, fixtures, write_clip, write_movie};
use braw_rs::fixtures::Fixture;
use std::path::Path;
use vkraw_core::{
    backend::CpuBackend,
    develop::{self, CfaMode, DevelopOptions, DevelopedPixels},
    encoding::ExrSettings,
    image::{OrientOptions, Orientation, Rect, Size},
    raw::{DecodeRequest, Decoded, Layout, Level, Normalize, Probed, RgbFrame, Samples},
    scheduling::{self, Job, ScheduleOptions},
    source::{self, FrameSource, Layouts},
};

/// The movies the tests build are ones braw_rs reads: the `brxq` track, the
/// sample table in frame order and the clip metadata.
#[test]
fn braw_rs_reads_the_test_movies() {
    let Some(dir) = fixtures("braw_rs_reads_the_test_movies") else {
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    for f in [fixture("pocket4k"), fixture("cc6k_c116")] {
        let path = temp.path().join(format!("{}.braw", f.name));
        let sample = write_clip(&dir, &path, f, 3);
        let mut clip = braw_rs::Clip::open(&path).unwrap();
        assert_eq!(&clip.fourcc(), b"brxq");
        assert_eq!(clip.frame_count(), 3);
        assert_eq!(clip.timescale(), f.timescale);
        assert_eq!(clip.sample_duration(2), Some(f.frame_duration));
        for i in 0..3 {
            assert_eq!(clip.read_frame(i).unwrap(), sample, "{} frame {i}", f.name);
        }
        let meta = clip.metadata();
        assert_eq!(meta.camera_type(), Some(f.camera_type));
        assert_eq!(meta.manufacturer(), Some(f.manufacturer));
        assert_eq!(meta.crop_origin(), Some(f.crop_origin));
        assert_eq!(meta.crop_size(), Some(f.crop_size));
        assert_eq!(meta.viewing_bmdgen(), Some(f.viewing_bmdgen));
        assert_eq!(meta.anamorphic(), f.anamorphic);
    }
}

fn frame(path: &Path, index: u32) -> FrameSource {
    FrameSource::clip_frame(path, index)
}
fn request(samples: Samples, normalize: Normalize) -> DecodeRequest {
    DecodeRequest {
        normalize,
        orient: OrientOptions::default(),
        samples,
    }
}
fn rgb(path: &Path, index: u32, samples: Samples, normalize: Normalize) -> RgbFrame {
    match source::decode(&frame(path, index), request(samples, normalize)).unwrap() {
        Decoded::Rgb(rgb) => rgb,
        _ => panic!("a Blackmagic RAW frame is RGB"),
    }
}
/// The as-shot white-balance gains of fixture frame `sample`, which the
/// shadow stage of four-colour sensors follows.
fn as_shot_gains(f: &Fixture, sample: &[u8]) -> [f64; 3] {
    let cc = f.camera().calibration(f.viewing_bmdgen as u8).unwrap();
    let settings = braw_rs::FrameMetadata::parse(sample)
        .unwrap()
        .map(|m| braw_rs::PipelineSettings::from_frame_metadata(&m))
        .unwrap_or_default();
    braw_rs::color::white_balance_gains(cc, settings.kelvin as f32, settings.tint)
}
/// The analog gain fixture frame `sample` was recorded at.
fn frame_gain(f: &Fixture, sample: &[u8]) -> f32 {
    let meta = braw_rs::FrameMetadata::parse(sample).unwrap();
    f.camera()
        .analog_gain(meta.as_ref(), &braw_rs::ClipMetadata::default())
}
/// braw_rs's own reconstruction of `sample` at full size: interleaved RGB
/// of the clip's crop, and the sensor's black level.
fn reconstruction(f: &Fixture, sample: &[u8]) -> (Vec<f32>, f32) {
    let decoded = braw_rs::decode_frame(sample).unwrap();
    let params = f
        .camera()
        .params(
            decoded.header.mode,
            as_shot_gains(f, sample),
            frame_gain(f, sample),
        )
        .unwrap();
    let crop = braw_rs::reconstruct::Rect {
        x: f.crop_origin[0] as usize,
        y: f.crop_origin[1] as usize,
        width: f.crop_size[0] as usize,
        height: f.crop_size[1] as usize,
    };
    let rgb = braw_rs::reconstruct_rgb(&decoded, &params, crop).unwrap();
    (rgb.data, params.black)
}
/// The planes of `frame` hold `expected` (interleaved) mapped by `map`.
fn assert_planes(frame: &RgbFrame, expected: &[f32], map: impl Fn(f32) -> f32) {
    for (c, plane) in frame.rgb.planes().iter().enumerate() {
        for (i, got) in plane.data().iter().enumerate() {
            let want = map(expected[3 * i + c]);
            assert!(
                (got - want).abs() <= 1e-6 * want.abs().max(1.),
                "channel {c} pixel {i}: {got} != {want}"
            );
        }
    }
}

#[test]
fn frames_decode_to_braw_rs_reconstruction() {
    let Some(dir) = fixtures("frames_decode_to_braw_rs_reconstruction") else {
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    for (name, method) in [("pocket4k", "luma-guided"), ("cc6k_c116", "colour-ratio")] {
        let f = fixture(name);
        let path = temp.path().join(format!("{name}.braw"));
        let sample = write_clip(&dir, &path, f, 2);
        let size = Size::new(f.crop_size[0] as usize, f.crop_size[1] as usize).unwrap();
        let clip = source::open_clip(&path).unwrap();
        let summary = clip.summary();
        assert_eq!(summary.frames, 2);
        assert_eq!(
            summary.fps,
            (f.timescale, f.frame_duration),
            "{name}: fps already reduced"
        );
        assert_eq!(summary.size, size);
        // Every request yields the decoder's RGB at the crop's size.
        assert_eq!(
            source::probe(&frame(&path, 1), Samples::Mosaic)
                .unwrap()
                .unwrap(),
            Probed {
                size,
                layout: Layout::Rgb
            },
            "{name}"
        );
        let (expected, black) = reconstruction(f, &sample);
        let scale = 65535. - black;
        for index in 0..2 {
            let decoded = rgb(&path, index, Samples::Mosaic, Normalize::Yes);
            assert_eq!(decoded.rgb.size(), size, "{name}");
            assert_eq!(decoded.crop, Rect::full(size));
            assert_eq!(decoded.active_area, Rect::full(size));
            assert_eq!(decoded.white_level, 65535.);
            assert_eq!(decoded.demosaic, format!("braw_rs {method} reconstruction"));
            assert_eq!(decoded.source_orientation, Orientation::IDENTITY);
            assert_planes(&decoded, &expected, |v| (v - black) / scale);
            let m = &decoded.metadata;
            assert_eq!(m.make, f.manufacturer);
            assert_eq!(m.model, f.camera_type);
            assert_eq!(m.exif["braw/frame"], index.to_string());
            assert_eq!(m.exif["braw/camera-type"], f.camera_type);
            assert_eq!(
                m.exif["braw/fps"],
                format!("{}/{}", f.timescale, f.frame_duration)
            );
            assert_eq!(
                m.exif["braw/crop-size"],
                format!("{}x{}", f.crop_size[0], f.crop_size[1])
            );
            assert!(m.exif.contains_key("braw/kelvin"), "{name}");
            // The squeeze is the pixel aspect ratio, not a warning: the
            // frames keep the sensor's pixels at the crop's size.
            assert!(m.warnings.is_empty(), "{name}: {:?}", m.warnings);
            match f.anamorphic {
                None => assert_eq!(m.pixel_aspect, None, "{name}"),
                Some(squeeze) => {
                    assert_eq!(m.exif["braw/anamorphic"], squeeze);
                    let ratio = squeeze.trim_end_matches('x').parse().ok();
                    assert_eq!(m.pixel_aspect, ratio, "{name}: {squeeze}");
                }
            }
            assert_eq!(
                source::stored_bytes(&frame(&path, index)).unwrap(),
                sample.len()
            );
        }
        // A mosaic request (a CFA export) gets the same RGB.
        let mosaic = rgb(&path, 0, Samples::Mosaic, Normalize::Yes);
        assert_planes(&mosaic, &expected, |v| (v - black) / scale);
        // Raw codes keep the black level: the 16-bit values over the top.
        let codes = rgb(&path, 0, Samples::Mosaic, Normalize::RawCodes);
        assert_eq!(codes.clipping, None);
        assert_planes(&codes, &expected, |v| v / 65535.);
        let shot = source::shot_info(&frame(&path, 1)).unwrap();
        assert_eq!(shot.make, f.manufacturer);
        assert_eq!(shot.model, f.camera_type);
        assert_eq!(shot.size, Some(size));
        let metadata = braw_rs::FrameMetadata::parse(&sample).unwrap().unwrap();
        assert_eq!(shot.iso, metadata.iso());
    }
}

#[test]
fn clips_without_a_crop_deliver_the_coded_picture() {
    let Some(dir) = fixtures("clips_without_a_crop_deliver_the_coded_picture") else {
        return;
    };
    let f = fixture("pocket4k");
    let sample = f.read(&dir).unwrap();
    let (width, height) = coded_size(&sample);
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("nocrop.braw");
    let metadata: Vec<_> = clip_metadata(f)
        .into_iter()
        .filter(|(key, _)| !key.starts_with("crop"))
        .collect();
    write_movie(&path, &[sample], (24, 1), &metadata);
    let size = Size::new(width.into(), height.into()).unwrap();
    assert_eq!(source::open_clip(&path).unwrap().summary().size, size);
    let decoded = rgb(&path, 0, Samples::Mosaic, Normalize::Yes);
    assert_eq!(decoded.rgb.size(), size);
    assert!(
        decoded.metadata.warnings[0].contains("records no crop"),
        "{:?}",
        decoded.metadata.warnings
    );
}

#[test]
fn bad_clips_and_requests_fail_clearly() {
    let Some(dir) = fixtures("bad_clips_and_requests_fail_clearly") else {
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    let pocket = fixture("pocket4k");
    let path = temp.path().join("A001.braw");
    let sample = write_clip(&dir, &path, pocket, 2);
    assert!(source::supported(&path) && source::is_clip(&path));
    assert!(!source::is_companion(&path));
    assert!(source::supported_extensions().any(|e| e == "braw"));
    let request = request(Samples::Mosaic, Normalize::Yes);
    let Err(error) = source::decode(&frame(&path, 2), request) else {
        panic!("the frame decoded");
    };
    assert!(format!("{error:#}").contains("has 2 frames"), "{error:#}");

    // A camera braw_rs has no sensor parameters for cannot open.
    let unknown = temp.path().join("unknown.braw");
    let mut metadata = clip_metadata(pocket);
    metadata[1].1 = Meta::Str("Test Camera 99K".into());
    write_movie(&unknown, std::slice::from_ref(&sample), (24, 1), &metadata);
    let Err(error) = source::open_clip(&unknown) else {
        panic!("a clip of an unknown camera opened");
    };
    assert!(
        format!("{error:#}").contains("no sensor parameters for the camera \"Test Camera 99K\""),
        "{error:#}"
    );

    // Every frame must share the first frame's layout and size.
    let mixed = temp.path().join("mixed.braw");
    let banded = fixture("cc6k_c116").read(&dir).unwrap();
    write_movie(&mixed, &[sample, banded], (24, 1), &clip_metadata(pocket));
    rgb(&mixed, 0, Samples::Mosaic, Normalize::Yes);
    let Err(error) = source::decode(&frame(&mixed, 1), request) else {
        panic!("the frame decoded");
    };
    assert!(
        format!("{error:#}")
            .contains("frame 1 is coded in the banded layout, the clip in the classic"),
        "{error:#}"
    );

    std::fs::write(&path, b"not a movie at all").unwrap();
    assert!(source::open_clip(&path).is_err());
}

#[test]
fn clips_are_reopened_when_the_file_changes() {
    let Some(dir) = fixtures("clips_are_reopened_when_the_file_changes") else {
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("cached.braw");
    let f = fixture("pocket4k");
    write_clip(&dir, &path, f, 2);
    let first = source::open_clip(&path).unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &first,
        &source::open_clip(&path).unwrap()
    ));
    write_clip(&dir, &path, f, 4);
    let reopened = source::open_clip(&path).unwrap();
    assert!(!std::sync::Arc::ptr_eq(&first, &reopened));
    assert_eq!(reopened.summary().frames, 4);
}

#[test]
fn frames_decode_concurrently() {
    let Some(dir) = fixtures("frames_decode_concurrently") else {
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("threads.braw");
    let f = fixture("pocket4k");
    let sample = write_clip(&dir, &path, f, 4);
    let (expected, _) = reconstruction(f, &sample);
    std::thread::scope(|s| {
        for index in 0..4 {
            let (path, expected) = (&path, &expected);
            s.spawn(move || {
                let codes = rgb(path, index, Samples::Mosaic, Normalize::RawCodes);
                assert_planes(&codes, expected, |v| v / 65535.);
            });
        }
    });
}

/// On the methods that clamp codes before linearising, a blown highlight
/// sits exactly at the clip level the frame reports, in every channel that
/// clipped.
#[test]
fn clipped_highlights_sit_at_the_reported_level() {
    let Some(dir) = fixtures("clipped_highlights_sit_at_the_reported_level") else {
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    // A luma-guided Pocket 4K frame whose green and blue clipped, and a
    // colour-ratio Cinema Camera 6K frame where all three did.
    for (name, clipped) in [("hadefilms", [false, true, true]), ("cc6k_c013", [true; 3])] {
        let path = temp.path().join(format!("{name}.braw"));
        write_clip(&dir, &path, fixture(name), 1);
        let decoded = rgb(&path, 0, Samples::Mosaic, Normalize::Yes);
        let level = decoded.clipping.expect("a clip level");
        assert!(level[0] > 0.999 && level[0] < 1., "{name}: {level:?}");
        for (c, plane) in decoded.rgb.planes().iter().enumerate() {
            let max = plane.data().iter().copied().fold(f32::MIN, f32::max);
            assert!(max <= level[c], "{name} channel {c}: {max} > {}", level[c]);
            if clipped[c] {
                assert_eq!(max, level[c], "{name} channel {c}");
            }
        }
    }
    // The four-colour lattice converts linear planes: no level is claimed.
    let path = temp.path().join("lattice.braw");
    write_clip(&dir, &path, fixture("ump_a001"), 1);
    let decoded = rgb(&path, 0, Samples::Mosaic, Normalize::Yes);
    assert_eq!(decoded.clipping, None);
}

/// Frames carry the camera's colour as DNG tags and as-shot gains from
/// braw_rs's calibration, and develop, alone and through a batch.
#[test]
fn frames_carry_braw_rs_colour_and_develop() {
    let Some(dir) = fixtures("frames_carry_braw_rs_colour_and_develop") else {
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    let f = fixture("pocket4k");
    let path = temp.path().join("colour.braw");
    let sample = write_clip(&dir, &path, f, 2);
    let settings = braw_rs::PipelineSettings::from_frame_metadata(
        &braw_rs::FrameMetadata::parse(&sample).unwrap().unwrap(),
    );
    let cc = braw_rs::color::calibration(f.camera_type, f.viewing_bmdgen as u8).unwrap();
    let gains = braw_rs::color::white_balance_gains(cc, settings.kelvin as f32, settings.tint);
    let decoded = rgb(&path, 0, Samples::Mosaic, Normalize::Yes);
    let m = &decoded.metadata;
    assert_eq!(m.as_shot_gains, Some(gains));
    let flat =
        |rows: [[f32; 3]; 3]| -> Vec<f64> { rows.iter().flatten().map(|&v| v.into()).collect() };
    assert_eq!(m.tags[&50721], flat(cc.color_matrix1));
    assert_eq!(m.tags[&50722], flat(cc.color_matrix2));
    assert!(m.tags.contains_key(&50778) && m.tags.contains_key(&50779));
    assert!(m.tags.contains_key(&50964) && m.tags.contains_key(&50965));
    assert_eq!(m.exif["braw/base-iso"], cc.base_iso.to_string());
    assert!(m.exif.contains_key("braw/wb-gains"));
    assert!(m.exif.contains_key("braw/baseline-exposure-ev"));
    let recorded: f64 = m.exif["braw/baseline-exposure-ev"].parse().unwrap();
    assert!((m.exposure_ev.unwrap() - recorded).abs() < 1e-4);

    let options = DevelopOptions {
        samples: Samples::Mosaic,
        ..Default::default()
    };
    let developed = develop::develop_rgb(decoded, &options, &CpuBackend).unwrap();
    assert_eq!(
        developed.metadata["demosaic"],
        "braw_rs luma-guided reconstruction"
    );
    assert_eq!(developed.metadata["highlight-clipping-source"], "decoder");
    // A CFA export writes the RGB, saying so.
    let raw = DevelopOptions {
        cfa: Some(CfaMode::Raw),
        ..Default::default()
    };
    let codes = rgb(&path, 0, Samples::Mosaic, Normalize::RawCodes);
    let exported = develop::develop_rgb(codes, &raw, &CpuBackend).unwrap();
    assert!(
        exported.warnings[0].contains("instead of a CFA"),
        "{:?}",
        exported.warnings
    );

    let jobs: Vec<_> = (0..2)
        .map(|i| Job {
            input: frame(&path, i),
            output: temp.path().join(format!("colour.{i:05}.exr")),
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

/// Decoder downscale levels come straight from braw_rs's scaled decode,
/// at the sizes the probe plans: a half, a quarter and an eighth in the
/// classic layout, a half and a quarter in the banded and four-colour ones,
/// two thirds, a third and a sixth in the large-block layout. A level the
/// layout lacks decodes at its smallest.
#[test]
fn decoder_downscale_levels_follow_the_codec_layout() {
    let Some(dir) = fixtures("decoder_downscale_levels_follow_the_codec_layout") else {
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    for (name, ratios) in [
        ("pocket4k", &[(1, 2), (1, 4), (1, 8)][..]),
        ("cc6k_c116", &[(1, 2), (1, 4)][..]),
        ("ump_a001", &[(1, 2), (1, 4)][..]),
        ("ump12k_beach", &[(2, 3), (1, 3), (1, 6)][..]),
    ] {
        let f = fixture(name);
        let path = temp.path().join(format!("{name}.braw"));
        let sample = write_clip(&dir, &path, f, 1);
        let clip = source::open_clip(&path).unwrap();
        let size = clip.summary().size;
        let Layouts::Rgb { levels } = clip.summary().layouts else {
            panic!("{name}: {:?}", clip.summary().layouts);
        };
        let smallest = Level::ALL[ratios.len() - 1];
        for l in Level::ALL {
            let (level, planned) = levels.resolve(l).unwrap();
            assert_eq!(level, l.min(smallest), "{name} level {}", l.number());
            // Within the crop's rounding of the layout's ratio.
            let (n, d) = ratios[level.index()];
            for (got, full) in [(planned.width, size.width), (planned.height, size.height)] {
                assert!(
                    got.abs_diff(full * n / d) <= 1,
                    "{name} level {}: {got} of {full}",
                    l.number()
                );
            }
            let probed = source::probe(&frame(&path, 0), Samples::Downscaled(l))
                .unwrap()
                .unwrap();
            assert_eq!(probed.size, planned, "{name} level {}", l.number());
            // Decoding big frames in full is slow unoptimized: the coarsest
            // level of each layout is enough.
            if l != smallest {
                continue;
            }
            let decoded = rgb(&path, 0, Samples::Downscaled(l), Normalize::RawCodes);
            assert_eq!(
                decoded.rgb.size(),
                probed.size,
                "{name} level {}",
                l.number()
            );
            assert_eq!(
                decoded.metadata.exif["decoder-downscale"],
                l.number().to_string()
            );
            assert!(decoded.demosaic.ends_with(&format!(
                "at decoder downscale level {} ({}x{})",
                l.number(),
                planned.width,
                planned.height
            )));
            let scale = [
                braw_rs::Scale::Half,
                braw_rs::Scale::Quarter,
                braw_rs::Scale::Eighth,
            ][level.index()];
            let frame = braw_rs::decode_frame_scaled(&sample, scale).unwrap();
            let params = f
                .camera()
                .params(
                    frame.header.mode,
                    as_shot_gains(f, &sample),
                    frame_gain(f, &sample),
                )
                .unwrap();
            let meta = braw_rs::ClipMetadata {
                entries: vec![
                    (
                        "crop_origin".into(),
                        braw_rs::MetaValue::Point(f.crop_origin),
                    ),
                    ("crop_size".into(), braw_rs::MetaValue::Point(f.crop_size)),
                ],
            };
            let crop = meta.crop_rect(frame.header.mode, frame.scale).unwrap();
            let expected = braw_rs::reconstruct_rgb(&frame, &params, crop).unwrap();
            assert_planes(&decoded, &expected.data, |v| v / 65535.);
        }
    }
}

/// Every `.braw` file under `VKRAW_BRAW_DATASET`, following links.
fn dataset_clips() -> Option<Vec<std::path::PathBuf>> {
    let root = std::env::var_os("VKRAW_BRAW_DATASET")?;
    let mut clips = Vec::new();
    let mut dirs = vec![std::path::PathBuf::from(root)];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.is_file()
                && path
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("braw"))
            {
                clips.push(path);
            }
        }
    }
    clips.sort();
    assert!(!clips.is_empty(), "no Blackmagic RAW clips in the dataset");
    Some(clips)
}

/// Every clip of the dataset either opens and decodes its first and last
/// frames, or, when braw_rs cannot read it or has no parameters for its
/// camera, fails to open and says why.
#[test]
fn dataset_clips_decode() {
    let Some(clips) = dataset_clips() else {
        eprintln!("VKRAW_BRAW_DATASET not set; dataset_clips_decode skipped");
        return;
    };
    for path in clips {
        let name = path.display();
        let camera = match braw_rs::Clip::open(&path) {
            Ok(clip) => braw_rs::Camera::from_clip(&clip),
            Err(_) => {
                assert!(source::open_clip(&path).is_err(), "{name}");
                eprintln!("{name}: not a clip braw_rs reads");
                continue;
            }
        };
        if camera.sensor().is_none() {
            let Err(error) = source::open_clip(&path) else {
                panic!("{name}: a clip of an unknown camera opened");
            };
            assert!(
                format!("{error:#}").contains("no sensor parameters"),
                "{name}: {error:#}"
            );
            eprintln!("{name}: {error:#}");
            continue;
        }
        let clip = source::open_clip(&path).unwrap();
        let summary = clip.summary().clone();
        for index in [0, summary.frames - 1] {
            let decoded = rgb(&path, index, Samples::Mosaic, Normalize::Yes);
            assert_eq!(decoded.rgb.size(), summary.size, "{name}");
            assert!(decoded.metadata.tags.contains_key(&50964), "{name}");
        }
        eprintln!(
            "{name}: {} {} frames at {}/{}, {:?}",
            camera.camera_type(),
            summary.frames,
            summary.fps.0,
            summary.fps.1,
            summary.size
        );
    }
}

/// One frame of each camera and codec layout in the dataset, developed with
/// its as-shot white balance into Blackmagic Wide Gamut with highlight
/// reconstruction off, against braw_rs's own white balance and conversion
/// on the same reconstruction, scaled to vkraw's normalized range.
#[test]
fn dataset_wide_gamut_matches_braw_rs() {
    let Some(clips) = dataset_clips() else {
        eprintln!("VKRAW_BRAW_DATASET not set; dataset_wide_gamut_matches_braw_rs skipped");
        return;
    };
    let wide = vkraw_core::color::gamut::Gamut::builtin("bmdwg5").unwrap();
    let options = DevelopOptions {
        samples: Samples::Mosaic,
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        gamut: Some(wide),
        ..Default::default()
    };
    let mut seen = std::collections::BTreeSet::new();
    for path in clips {
        let Ok(mut clip) = braw_rs::Clip::open(&path) else {
            continue;
        };
        let meta = clip.metadata().clone();
        let camera = braw_rs::Camera::from_clip(&clip);
        let sample = clip.read_frame(0).unwrap();
        let decoded = braw_rs::decode_frame(&sample).unwrap();
        if camera.sensor().is_none() {
            continue;
        }
        if !seen.insert((
            camera.camera_type().to_owned(),
            format!("{:?}", decoded.header.mode),
        )) {
            continue;
        }
        let generation = meta.viewing_bmdgen().unwrap_or(5) as u8;
        let cc = camera.calibration(generation).unwrap();
        let settings = braw_rs::FrameMetadata::parse(&sample)
            .unwrap()
            .map(|m| braw_rs::PipelineSettings::from_frame_metadata(&m))
            .unwrap_or_default();
        let gains = braw_rs::color::white_balance_gains(cc, settings.kelvin as f32, settings.tint);
        let frame_meta = braw_rs::FrameMetadata::parse(&sample).unwrap();
        let gain = camera.analog_gain(frame_meta.as_ref(), &meta);
        let params = camera.params(decoded.header.mode, gains, gain).unwrap();
        let crop = meta
            .crop_rect(decoded.header.mode, decoded.scale)
            .unwrap_or_else(|| decoded.rect());
        let reconstructed = braw_rs::reconstruct_rgb(&decoded, &params, crop).unwrap();
        let pipeline = braw_rs::color::Pipeline::from_calibration(
            cc,
            f64::from(params.black),
            settings.kelvin,
            settings.tint,
            settings.iso,
            0.,
            braw_rs::color::Gamut::BlackmagicWide,
            braw_rs::color::Transfer::Linear,
            false,
        );
        let balanced = pipeline.white_balance(&reconstructed);
        let expected = pipeline.encode(&pipeline.to_gamut(&balanced));
        // braw_rs's scene-linear scale over vkraw's: the code range, the
        // exposure scale and its green gain (vkraw's is 1).
        let factor = (65535. - f64::from(params.black)) * pipeline.scale * pipeline.gains[1];
        let developed = develop::develop_rgb(
            rgb(&path, 0, Samples::Mosaic, Normalize::Yes),
            &options,
            &CpuBackend,
        )
        .unwrap();
        let DevelopedPixels::Rgb(image) = developed.pixels else {
            panic!("expected RGB");
        };
        let planes = image.planes();
        let mut worst = 0f64;
        for i in 0..crop.width * crop.height {
            // Pixels braw_rs clamped after white balance differ by design.
            if balanced.data[3 * i..3 * i + 3].iter().any(|&v| v >= 65535.) {
                continue;
            }
            for (plane, &want) in planes.iter().zip(&expected.data[3 * i..3 * i + 3]) {
                let want = f64::from(want) / factor;
                worst = worst.max((f64::from(plane.data()[i]) - want).abs());
            }
        }
        // Between the two calibration illuminants vkraw blends the matrices
        // as braw_rs does (measured within 5e-7). Outside them braw_rs
        // extrapolates the blend up to the calibration's temperature
        // limits while vkraw holds the nearer illuminant's matrices
        // (measured 4.7e-4 on an EVA1 clip at 5600 K against a 5500 K
        // calibration): a looser bound, documented in TESTING.md.
        let range = cc.cct1.min(cc.cct2)..=cc.cct1.max(cc.cct2);
        let bound = if range.contains(&(settings.kelvin as f32)) {
            1e-6
        } else {
            1e-3
        };
        eprintln!(
            "{}: {} {:?} at {} K tint {} (calibrated {range:?}): worst {worst:.2e} (bound {bound:.0e})",
            path.display(),
            camera.camera_type(),
            decoded.header.mode,
            settings.kelvin,
            settings.tint
        );
        assert!(worst < bound, "{}: {worst:.2e}", path.display());
    }
    assert!(!seen.is_empty(), "no camera braw_rs knows in the dataset");
}

/// A backend standing in for a GPU: it "develops" every full-size
/// Blackmagic RAW frame with braw_rs on the host from exactly what the clip
/// hands it, reporting `incomplete` tiles, or declines; it counts its calls.
struct Planted {
    develops: bool,
    incomplete: usize,
    calls: std::sync::atomic::AtomicUsize,
}
impl Planted {
    fn new(develops: bool, incomplete: usize) -> Self {
        Self {
            develops,
            incomplete,
            calls: Default::default(),
        }
    }
    fn calls(&self) -> usize {
        self.calls.load(std::sync::atomic::Ordering::Relaxed)
    }
}
impl vkraw_core::backend::ComputeBackend for Planted {
    fn try_develop_braw(
        &self,
        sample: &[u8],
        params: &braw_rs::reconstruct::CameraParams,
        crop: braw_rs::reconstruct::Rect,
        route: &mut vkraw_core::trace::Route,
    ) -> anyhow::Result<Option<vkraw_core::backend::DecoderPlanes>> {
        self.calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if !self.develops {
            route.note = Some("declined".into());
            return Ok(None);
        }
        route.ran_on_gpu();
        let frame = braw_rs::decode_frame(sample)?;
        let planes = braw_rs::reconstruct::interpolate(&frame, params)?;
        let rgb = braw_rs::reconstruct::convert_planar(&planes, params, crop)?;
        Ok(Some(vkraw_core::backend::DecoderPlanes {
            planes: rgb.planes,
            skipped_tiles: self.incomplete,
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

fn decode_with(
    path: &Path,
    samples: Samples,
    backend: &dyn vkraw_core::backend::ComputeBackend,
) -> (RgbFrame, vkraw_core::trace::Route) {
    let mut route = vkraw_core::trace::Route::default();
    let decoded = source::decode_on(
        &frame(path, 0),
        request(samples, Normalize::Yes),
        backend,
        &mut route,
    )
    .unwrap();
    match decoded {
        Decoded::Rgb(rgb) => (rgb, route),
        _ => panic!("a Blackmagic RAW frame is RGB"),
    }
}
fn same_planes(a: &RgbFrame, b: &RgbFrame, what: &str) {
    for (c, (a, b)) in a.rgb.planes().iter().zip(b.rgb.planes()).enumerate() {
        assert!(
            a.data()
                .iter()
                .zip(b.data())
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "{what}: channel {c} differs"
        );
    }
}

/// A full-size frame goes to the backend with the clip's parameters and
/// crop, and its planes come out as the host's would, marked as the GPU's;
/// a backend that declines leaves the frame to the host, and reduced
/// decodes never ask it.
#[test]
fn full_size_frames_ask_the_backend() {
    let Some(dir) = fixtures("full_size_frames_ask_the_backend") else {
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    // classic, banded (2:1 anamorphic) and four-colour layouts
    for name in ["pocket4k", "cc6k_c116", "ump12kolpf"] {
        let f = fixture(name);
        let path = temp.path().join(format!("{name}.braw"));
        write_clip(&dir, &path, f, 1);
        let (host, _) = decode_with(&path, Samples::Mosaic, &CpuBackend);

        let gpu = Planted::new(true, 0);
        let (developed, route) = decode_with(&path, Samples::Mosaic, &gpu);
        assert_eq!(gpu.calls(), 1, "{name}");
        assert_eq!(route.ran, vkraw_core::trace::Ran::Gpu, "{name}");
        assert_eq!(developed.demosaic, format!("{} (GPU)", host.demosaic));
        assert_eq!(developed.rgb.size(), host.rgb.size(), "{name}");
        assert_eq!(developed.metadata.warnings, host.metadata.warnings);
        same_planes(&developed, &host, name);

        let declining = Planted::new(false, 0);
        let (fallback, route) = decode_with(&path, Samples::Mosaic, &declining);
        assert_eq!(declining.calls(), 1, "{name}");
        assert_eq!(route.note.as_deref(), Some("declined"));
        assert_eq!(fallback.demosaic, host.demosaic);
        same_planes(&fallback, &host, name);
    }
    let f = fixture("pocket4k");
    let path = temp.path().join("reduced.braw");
    write_clip(&dir, &path, f, 1);
    let gpu = Planted::new(true, 0);
    let (reduced, _) = decode_with(&path, Samples::Downscaled(Level::One), &gpu);
    assert_eq!(gpu.calls(), 0);
    assert!(!reduced.demosaic.contains("GPU"), "{}", reduced.demosaic);
}

/// Incomplete tiles the GPU decode reports are warned about as on the host.
#[test]
fn gpu_incomplete_tiles_are_warned_about() {
    let Some(dir) = fixtures("gpu_incomplete_tiles_are_warned_about") else {
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("A001.braw");
    write_clip(&dir, &path, fixture("pocket4k"), 1);
    let (frame, _) = decode_with(&path, Samples::Mosaic, &Planted::new(true, 3));
    assert!(
        frame
            .metadata
            .warnings
            .iter()
            .any(|w| w.contains("3 tiles of frame 0 were incomplete")),
        "{:?}",
        frame.metadata.warnings
    );
}

/// A backend standing in for a GPU that develops deferred frames: it takes
/// every one and returns a black frame of the planned size with `incomplete`
/// tiles, or declines; it records the jobs' frame sizes.
struct Deferring {
    develops: bool,
    incomplete: usize,
    jobs: std::sync::Mutex<Vec<(usize, usize)>>,
}
impl Deferring {
    fn new(develops: bool, incomplete: usize) -> Self {
        Self {
            develops,
            incomplete,
            jobs: Default::default(),
        }
    }
    fn jobs(&self) -> Vec<(usize, usize)> {
        self.jobs.lock().unwrap().clone()
    }
}
impl vkraw_core::backend::ComputeBackend for Deferring {
    fn develops_deferred(&self) -> bool {
        true
    }
    fn try_develop_deferred(
        &self,
        job: &vkraw_core::backend::DecodeJob,
        orientation: Orientation,
        _color: &vkraw_core::color::processing::PixelColor,
        _output: vkraw_core::backend::Output,
        _correction: Option<vkraw_core::lateral_ca::Correction>,
        _post: Option<vkraw_core::postfilter::RgbPostFilter>,
        route: &mut vkraw_core::trace::Route,
    ) -> anyhow::Result<Option<vkraw_core::backend::GpuDeveloped>> {
        let vkraw_core::backend::DecodeJob::Braw { crop, .. } = job else {
            panic!("a Blackmagic RAW job");
        };
        self.jobs.lock().unwrap().push((crop.width, crop.height));
        if !self.develops {
            route.note = Some("declined".into());
            return Ok(None);
        }
        route.ran_on_gpu();
        let size = orientation.output_size(Size::new(crop.width, crop.height)?);
        let plane = || vkraw_core::image::Plane::new(size, vec![0.; size.pixels()]);
        Ok(Some(vkraw_core::backend::GpuDeveloped {
            developed: vkraw_core::backend::Developed::Rgb(
                vkraw_core::image::RgbImage::from_planes([plane()?, plane()?, plane()?])?,
            ),
            skipped_tiles: self.incomplete,
        }))
    }
    fn name(&self) -> &'static str {
        "deferring"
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

/// Options under which no host stage reads the RGB.
fn deferrable() -> DevelopOptions {
    DevelopOptions {
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    }
}

/// Only a backend that develops deferred frames, with nothing on the host
/// reading the RGB, has them deferred.
#[test]
fn deferral_needs_a_willing_backend_and_no_host_stage() {
    assert!(develop::defers(&deferrable(), &Deferring::new(true, 0)));
    assert!(!develop::defers(&deferrable(), &CpuBackend));
    // RHI, the default, reads clip levels on the host.
    assert!(!develop::defers(
        &DevelopOptions::default(),
        &Deferring::new(true, 0)
    ));
    let cfa = DevelopOptions {
        cfa: Some(CfaMode::Normalized),
        ..deferrable()
    };
    assert!(!develop::defers(&cfa, &Deferring::new(true, 0)));
    let axial = DevelopOptions {
        axial_ca: Some(Default::default()),
        ..deferrable()
    };
    assert!(!develop::defers(&axial, &Deferring::new(true, 0)));
}

/// A deferred frame knows what the decoded frame knows but its pixels, in
/// every orientation and at every decoder downscale level.
#[test]
fn deferred_frames_carry_the_decoded_frames_geometry_and_metadata() {
    let Some(dir) = fixtures("deferred_frames_carry_the_decoded_frames_geometry_and_metadata")
    else {
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("A001.braw");
    write_clip(&dir, &path, fixture("cc6k_c116"), 1);
    let source = frame(&path, 0);
    let backend = Deferring::new(true, 0);
    for orient in [
        OrientOptions::default(),
        OrientOptions {
            ignore_metadata: true,
        },
    ] {
        let request = DecodeRequest {
            orient,
            ..request(Samples::Mosaic, Normalize::Yes)
        };
        let mut route = vkraw_core::trace::Route::default();
        let Decoded::Deferred(deferred) =
            source::decode_deferred(&source, request, &backend, &mut route).unwrap()
        else {
            panic!("a full-size frame defers");
        };
        let Decoded::Rgb(host) = source::decode(&source, request).unwrap() else {
            panic!("a Blackmagic RAW frame is RGB");
        };
        assert_eq!(deferred.oriented_size(), host.rgb.size());
        assert_eq!(deferred.crop, host.crop);
        assert_eq!(deferred.active_area, host.active_area);
        assert_eq!(deferred.source_orientation, host.source_orientation);
        assert_eq!(deferred.applied_orientation, host.applied_orientation);
        assert_eq!(deferred.white_level, host.white_level);
        assert_eq!(deferred.clipping, host.clipping);
        assert_eq!(deferred.demosaic, host.demosaic);
        assert_eq!(deferred.metadata.exif, host.metadata.exif);
        assert_eq!(deferred.metadata.tags, host.metadata.tags);
        assert_eq!(deferred.metadata.warnings, host.metadata.warnings);
        assert_eq!(deferred.request, request);
        assert_eq!(deferred.source, source);
    }
    // Levels defer too, at their own size and with the host's metadata.
    for l in Level::ALL {
        let level = request(Samples::Downscaled(l), Normalize::Yes);
        let mut route = vkraw_core::trace::Route::default();
        let Decoded::Deferred(deferred) =
            source::decode_deferred(&source, level, &backend, &mut route).unwrap()
        else {
            panic!("level {} defers", l.number());
        };
        let Decoded::Rgb(host) = source::decode(&source, level).unwrap() else {
            panic!("a Blackmagic RAW frame is RGB");
        };
        assert_eq!(deferred.oriented_size(), host.rgb.size());
        assert_eq!(deferred.demosaic, host.demosaic);
        assert_eq!(deferred.metadata.exif, host.metadata.exif);
        assert_eq!(deferred.clipping, host.clipping);
        let vkraw_core::backend::DecodeJob::Braw { scale, crop, .. } = &deferred.job else {
            panic!("a Blackmagic RAW job");
        };
        assert_ne!(*scale, braw_rs::Scale::Full);
        assert_eq!(
            (crop.width, crop.height),
            (host.rgb.size().width, host.rgb.size().height)
        );
    }
}

/// A deferred frame the backend develops gets the host develop's metadata
/// but for the backend and "(GPU)", with the decode's incomplete tiles
/// warned about in place; one it declines is decoded and developed on the
/// host exactly as an undeferred frame.
#[test]
fn deferred_frames_develop_on_the_gpu_or_as_on_the_host() {
    let Some(dir) = fixtures("deferred_frames_develop_on_the_gpu_or_as_on_the_host") else {
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("A001.braw");
    write_clip(&dir, &path, fixture("pocket4k"), 1);
    let source = frame(&path, 0);
    let options = deferrable();
    let request = DecodeRequest::for_options(&options);
    let host = develop::develop_rgb(
        rgb(&path, 0, Samples::Mosaic, Normalize::Yes),
        &options,
        &CpuBackend,
    )
    .unwrap();
    let deferred = |backend: &Deferring| {
        let mut route = vkraw_core::trace::Route::default();
        match source::decode_deferred(&source, request, backend, &mut route).unwrap() {
            Decoded::Deferred(frame) => frame,
            _ => panic!("a full-size frame defers"),
        }
    };
    let pixels = |frame: &develop::DevelopedFrame| match &frame.pixels {
        DevelopedPixels::Rgb(rgb) => rgb
            .planes()
            .iter()
            .flat_map(|p| p.data().iter().map(|v| v.to_bits()))
            .collect::<Vec<_>>(),
        _ => panic!("f32 output"),
    };
    let declining = Deferring::new(false, 0);
    let fallback = develop::develop_deferred(
        deferred(&declining),
        &options,
        &declining,
        vkraw_core::backend::Output::Float,
    )
    .unwrap();
    assert_eq!(declining.jobs().len(), 1);
    assert_eq!(pixels(&fallback), pixels(&host));
    assert_eq!(fallback.crop, host.crop);
    assert_eq!(fallback.warnings, host.warnings);
    let without_backend = |m: &vkraw_core::encoding::Metadata| {
        let mut m = m.clone();
        m.remove("backend");
        m
    };
    assert_eq!(
        without_backend(&fallback.metadata),
        without_backend(&host.metadata)
    );

    let gpu = Deferring::new(true, 2);
    let developed = develop::develop_deferred(
        deferred(&gpu),
        &options,
        &gpu,
        vkraw_core::backend::Output::Float,
    )
    .unwrap();
    assert_eq!(
        gpu.jobs(),
        [(host_size(&host).width, host_size(&host).height)]
    );
    assert_eq!(developed.crop, host.crop);
    assert_eq!(developed.metadata["backend"], "deferring");
    assert_eq!(
        developed.metadata["demosaic"],
        format!("{} (GPU)", host.metadata["demosaic"])
    );
    for key in ["white-balance", "output-gamut", "highlight"] {
        assert_eq!(developed.metadata.get(key), host.metadata.get(key), "{key}");
    }
    assert!(
        developed
            .warnings
            .iter()
            .any(|w| w.contains("2 tiles of frame 0 were incomplete")),
        "{:?}",
        developed.warnings
    );
}
fn host_size(frame: &develop::DevelopedFrame) -> Size {
    match &frame.pixels {
        DevelopedPixels::Rgb(rgb) => rgb.size(),
        _ => panic!("f32 output"),
    }
}

/// A batch on a backend that takes deferred frames hands them to it without
/// decoding their pixels first, and develops every frame; with RHI (the
/// default) frames decode as before.
#[test]
fn batches_hand_deferred_frames_to_the_develop() {
    let Some(dir) = fixtures("batches_hand_deferred_frames_to_the_develop") else {
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("A001.braw");
    write_clip(&dir, &path, fixture("pocket4k"), 2);
    for (run, (options, deferred)) in [(deferrable(), 2), (DevelopOptions::default(), 0)]
        .into_iter()
        .enumerate()
    {
        let jobs: Vec<_> = (0..2)
            .map(|i| Job {
                input: frame(&path, i),
                output: temp.path().join(format!("out{run}.{i:05}.exr")),
            })
            .collect();
        let backend = Deferring::new(true, 0);
        let report = scheduling::run(
            &jobs,
            &options,
            &ExrSettings::default(),
            &ScheduleOptions::default(),
            &backend,
        )
        .unwrap();
        for frame in &report.frames {
            assert!(frame.result.is_ok(), "{:?}", frame.result);
        }
        assert_eq!(backend.jobs().len(), deferred);
    }
}

/// A 2x anamorphic clip (cc6k_c116) exports its squeezed pixels as stored,
/// at the crop's size, and declares a pixel aspect ratio of 2 in the EXR
/// header and metadata; a spherical clip declares 1.
#[test]
fn anamorphic_clips_declare_their_squeeze_in_the_exr() {
    let Some(dir) = fixtures("anamorphic_clips_declare_their_squeeze_in_the_exr") else {
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    for (name, aspect) in [("cc6k_c116", 2.), ("pocket4k", 1.)] {
        let f = fixture(name);
        let path = temp.path().join(format!("{name}.braw"));
        write_clip(&dir, &path, f, 1);
        let output = temp.path().join(format!("{name}.exr"));
        let jobs = [Job {
            input: frame(&path, 0),
            output: output.clone(),
        }];
        let report = scheduling::run(
            &jobs,
            &DevelopOptions::default(),
            &ExrSettings::default(),
            &ScheduleOptions::default(),
            &CpuBackend,
        )
        .unwrap();
        assert!(
            report.frames[0].result.is_ok(),
            "{:?}",
            report.frames[0].result
        );
        let meta = exr::meta::MetaData::read_from_file(&output, false).unwrap();
        let header = &meta.headers[0];
        assert_eq!(header.shared_attributes.pixel_aspect, aspect, "{name}");
        let size = header.layer_size;
        assert_eq!(
            [size.width(), size.height()].map(|v| v as f32),
            f.crop_size,
            "{name}"
        );
        let text = |key: &str| match header
            .own_attributes
            .other
            .get(&exr::meta::attribute::Text::from(key))?
        {
            exr::meta::attribute::AttributeValue::Text(t) => Some(t.to_string()),
            other => panic!("{key}: {other:?}"),
        };
        assert_eq!(text("vkraw/pixel-aspect"), Some(aspect.to_string()));
        assert_eq!(
            text("vkraw/source-pixel-aspect"),
            f.anamorphic.map(|_| aspect.to_string()),
            "{name}"
        );
    }
}
