//! MLV clips decode through the source front door: geometry, levels,
//! metadata, the clip cache and a full batch.
#[path = "../../../tests/support/mlv.rs"]
mod mlv;
use mlv::{Geometry, MlvWriter};
use std::{path::Path, sync::Arc};
use vkraw_core::{
    backend::CpuBackend,
    develop::DevelopOptions,
    encoding::ExrSettings,
    image::{BayerPattern, CfaPattern, OrientOptions, Rect, Size},
    raw::{DecodeRequest, Decoded, Layout, Level, Normalize, Samples},
    scheduling::{self, Job, ScheduleOptions},
    source::{self, FrameSource},
};

const W: u16 = 32;
const H: u16 = 24;
const BLACK: i32 = 2048;
const WHITE: i32 = 15000;
/// A frame at (6, 4) in a 64x40 buffer whose active area starts at (4, 2):
/// the frame lies inside it, one column and row off the CFA origin's parity.
const GEOMETRY: Geometry = Geometry {
    crop_pos: (5, 3),
    active_area: [2, 4, 40, 64],
};

fn samples(frame: u16) -> Vec<u16> {
    (0..W * H)
        .map(|i| BLACK as u16 + (i * 37 + frame * 101) % 12000)
        .collect()
}
fn clip(path: &Path, frames: u16) {
    let mut w = MlvWriter::new(24000, 1001);
    w.rawi((W, H), (64, 40), 14, (BLACK, WHITE), GEOMETRY)
        .idnt("Canon EOS 60D", "21FE1CD5")
        .expo(1, 400, 20000)
        .wbal(2, [458, 1024, 600]);
    for f in 0..frames {
        // Recorded out of order: timestamps decide playback order.
        let t = 1000 * u64::from(frames - f);
        w.vidf(
            t,
            u32::from(frames - 1 - f),
            GEOMETRY,
            &samples(frames - 1 - f),
            14,
        );
    }
    std::fs::write(path, w.finish()).unwrap();
}
/// `source` decoded as a develop asks by default: the mosaic.
fn decode(
    source: &FrameSource,
    normalize: Normalize,
    orient: OrientOptions,
) -> anyhow::Result<Decoded> {
    let request = DecodeRequest {
        normalize,
        orient,
        samples: Samples::Mosaic,
    };
    source::decode(source, request)
}

fn frame(path: &Path, index: u32) -> FrameSource {
    FrameSource::clip_frame(path, index)
}

#[test]
fn frames_decode_normalized_in_frame_coordinates() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("A001.MLV");
    clip(&path, 3);
    let clip = source::open_clip(&path).unwrap();
    let summary = clip.summary();
    assert_eq!(summary.frames, 3);
    assert_eq!(summary.fps, (24000, 1001));
    let size = Size::new(W.into(), H.into()).unwrap();
    assert_eq!(
        source::probe(&frame(&path, 1), Samples::Mosaic)
            .unwrap()
            .unwrap()
            .size,
        size
    );
    for index in 0..3u32 {
        let Decoded::Cfa(raw) = decode(
            &frame(&path, index),
            Normalize::Yes,
            OrientOptions::default(),
        )
        .unwrap() else {
            panic!("an MLV frame is a mosaic");
        };
        // (5, 3) from the active origin (4, 2) is odd in both directions.
        assert_eq!(raw.mosaic.pattern, CfaPattern::Bayer(BayerPattern::Bggr));
        assert_eq!(raw.active_area, Rect::full(size));
        assert_eq!(raw.crop, Rect::full(size));
        let expected = samples(index as u16);
        let scale = (WHITE - BLACK) as f32;
        for (got, s) in raw.mosaic.samples().iter().zip(&expected) {
            assert_eq!(*got, (f32::from(*s) - BLACK as f32) / scale);
        }
        assert_eq!(raw.white_level, WHITE as f32);
        let m = &raw.metadata;
        assert_eq!((m.make.as_str(), m.model.as_str()), ("Canon", "EOS 60D"));
        assert_eq!(m.as_shot_gains, Some([1024. / 458., 1., 1024. / 600.]));
        assert_eq!(m.tags[&50721].len(), 9);
        assert_eq!(m.tags[&50778], [21.]);
        assert_eq!(m.exif["mlv/frame-number"], index.to_string());
    }
    let Decoded::Cfa(codes) = decode(
        &frame(&path, 0),
        Normalize::RawCodes,
        OrientOptions::default(),
    )
    .unwrap() else {
        panic!("an MLV frame is a mosaic");
    };
    assert_eq!(
        codes.mosaic.samples()[0],
        f32::from(samples(0)[0]) / WHITE as f32
    );
    let shot = source::shot_info(&frame(&path, 2)).unwrap();
    assert_eq!(shot.iso, Some(400));
    assert_eq!(shot.exposure_time, Some(0.02));
    assert_eq!(shot.size, Some(size));
    // Packed 14-bit: 7 bytes per 4 samples.
    assert_eq!(
        source::stored_bytes(&frame(&path, 0)).unwrap(),
        usize::from(W) * usize::from(H) * 14 / 8
    );
}

#[test]
fn mlv_clips_give_their_mosaic_whatever_is_asked() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("A001.mlv");
    clip(&path, 1);
    let size = Size::new(W.into(), H.into()).unwrap();
    for samples in Level::ALL.map(Samples::Downscaled) {
        let request = DecodeRequest {
            normalize: Normalize::Yes,
            orient: OrientOptions::default(),
            samples,
        };
        let decoded = source::decode(&frame(&path, 0), request).unwrap();
        assert!(matches!(decoded, Decoded::Cfa(_)));
        assert_eq!(decoded.size(), size);
        let probed = source::probe(&frame(&path, 0), samples).unwrap().unwrap();
        assert_eq!((probed.size, probed.layout), (size, Layout::Mosaic));
    }
}

#[test]
fn bad_requests_fail_clearly() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("A001.mlv");
    clip(&path, 2);
    let Err(error) = decode(&frame(&path, 2), Normalize::Yes, OrientOptions::default()) else {
        panic!("frame 2 of 2 decoded");
    };
    assert!(format!("{error:#}").contains("has 2 frames"), "{error:#}");
    let error = source::probe(&FrameSource::still(&path), Samples::Mosaic).unwrap_err();
    assert!(format!("{error:#}").contains("is a clip"), "{error:#}");
    assert!(source::supported(&path) && source::is_clip(&path));
    assert!(source::is_companion(Path::new("A001.M00")));
    assert!(source::is_companion(Path::new("a001.m42")));
    assert!(!source::is_companion(&path) && !source::is_companion(Path::new("A001.MOV")));
}

#[test]
fn clips_are_indexed_once_until_the_file_changes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cached.MLV");
    clip(&path, 2);
    let first = source::open_clip(&path).unwrap();
    assert!(Arc::ptr_eq(&first, &source::open_clip(&path).unwrap()));
    clip(&path, 4);
    let reopened = source::open_clip(&path).unwrap();
    assert!(!Arc::ptr_eq(&first, &reopened));
    assert_eq!(reopened.summary().frames, 4);
}

/// Overwrite `MLVI.videoFrameCount`.
fn record_frames(path: &Path, frames: u32) {
    let mut bytes = std::fs::read(path).unwrap();
    bytes[36..40].copy_from_slice(&frames.to_le_bytes());
    std::fs::write(path, bytes).unwrap();
}
fn warnings(path: &Path, index: u32) -> Vec<String> {
    let Decoded::Cfa(cfa) = decode(
        &frame(path, index),
        Normalize::Yes,
        OrientOptions::default(),
    )
    .unwrap() else {
        panic!("expected a mosaic");
    };
    cfa.metadata.warnings
}

#[test]
fn opening_a_clip_reads_its_headers_not_its_frames() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("headers.MLV");
    clip(&path, 3);
    // Only a walk of the blocks would find the real count.
    record_frames(&path, 7);
    assert_eq!(source::open_clip(&path).unwrap().summary().frames, 7);
}

#[test]
fn a_recording_interrupted_before_its_count_was_written_is_counted_by_walking() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("interrupted.MLV");
    clip(&path, 3);
    record_frames(&path, 0);
    let clip = source::open_clip(&path).unwrap();
    assert_eq!(clip.summary().frames, 3);
    assert_eq!(clip.summary().fps, (24000, 1001));
    assert_eq!(clip.summary().size, Size::new(32, 24).unwrap());
}

#[test]
fn split_clips_count_the_frames_of_every_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("split.MLV");
    let chunk = dir.path().join("split.M00");
    clip(&path, 3);
    clip(&chunk, 2);
    let mut bytes = std::fs::read(&chunk).unwrap();
    bytes[24..26].copy_from_slice(&1u16.to_le_bytes()); // fileNum
    std::fs::write(&chunk, bytes).unwrap();
    assert_eq!(source::open_clip(&path).unwrap().summary().frames, 5);
}

#[test]
fn a_split_clip_interrupted_in_its_first_file_is_counted_by_walking() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("split-interrupted.MLV");
    let chunk = dir.path().join("split-interrupted.M00");
    clip(&path, 3);
    clip(&chunk, 3);
    let mut bytes = std::fs::read(&chunk).unwrap();
    bytes[24..26].copy_from_slice(&1u16.to_le_bytes()); // fileNum
    std::fs::write(&chunk, bytes).unwrap();
    record_frames(&path, 0);
    // Both chunks repeat frame numbers 0 to 2; indexing keeps one of each.
    assert_eq!(source::open_clip(&path).unwrap().summary().frames, 3);
}

#[test]
fn a_header_that_disagrees_with_the_clip_warns_on_every_frame() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stale.MLV");
    clip(&path, 3);
    assert_eq!(warnings(&path, 0), Vec::<String>::new());
    record_frames(&path, 2);
    let found = warnings(&path, 0);
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].contains("record 2 frames"), "{found:?}");
    assert!(found[0].contains("holds 3"), "{found:?}");
}

#[test]
fn clip_frames_run_through_a_batch() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("batch.MLV");
    clip(&path, 3);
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

/// A clip recording its sensor readout (RAWC) gives the stored pixels'
/// aspect ratio: sensor columns over sensor rows per pixel. A 1x3 readout
/// (every column, one row in three) is a third; 3x3 binning is square; a
/// clip without the block records none. The batch declares it in the EXR.
#[test]
fn the_sensor_readout_is_the_pixel_aspect_ratio() {
    let dir = tempfile::tempdir().unwrap();
    // A file per clip: the clip cache keeps a path it has opened.
    let aspect = |readout: Option<[u8; 4]>| {
        let name = readout.map_or("none".into(), |r| format!("{r:?}"));
        let path = dir.path().join(format!("{name}.MLV"));
        let mut w = MlvWriter::new(24000, 1001);
        w.rawi((W, H), (64, 40), 14, (BLACK, WHITE), GEOMETRY)
            .idnt("Canon EOS 5D Mark III", "1")
            .wbal(0, [458, 1024, 600]);
        if let Some(readout) = readout {
            w.rawc(readout);
        }
        w.vidf(0, 0, GEOMETRY, &samples(0), 14);
        std::fs::write(&path, w.finish()).unwrap();
        let Decoded::Cfa(raw) =
            decode(&frame(&path, 0), Normalize::Yes, OrientOptions::default()).unwrap()
        else {
            panic!("an MLV frame is a mosaic");
        };
        raw.metadata.pixel_aspect
    };
    assert_eq!(aspect(Some([1, 0, 1, 2])), Some(1. / 3.));
    assert_eq!(aspect(Some([3, 0, 1, 2])), Some(1.));
    assert_eq!(aspect(Some([1, 2, 1, 0])), Some(3.));
    assert_eq!(aspect(Some([0, 0, 0, 0])), None);
    assert_eq!(aspect(None), None);

    let output = dir.path().join("readout.exr");
    let jobs = [Job {
        input: frame(&dir.path().join("[1, 0, 1, 2].MLV"), 0),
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
    assert_eq!(meta.headers[0].shared_attributes.pixel_aspect, 1. / 3.);
}

/// Real clips, when `VKRAW_MLV_DATASET` names a directory of them: every
/// clip's first and last frames decode to the clip's size.
#[test]
fn dataset_clips_decode() {
    let Some(root) = std::env::var_os("VKRAW_MLV_DATASET") else {
        return;
    };
    for entry in std::fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path();
        if !source::is_clip(&path) {
            continue;
        }
        let clip = source::open_clip(&path).unwrap();
        let frames = clip.summary().frames;
        for index in [0, frames - 1] {
            let decoded = decode(
                &frame(&path, index),
                Normalize::Yes,
                OrientOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{}: {e:#}", path.display()));
            assert_eq!(decoded.size(), clip.summary().size);
        }
    }
}
