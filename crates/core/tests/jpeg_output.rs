//! A batch of DNGs written as JPEG files: one per frame, through the output
//! transform, with the pixel aspect ratio declared and failures reported.
#[path = "../../../tests/support/dng.rs"]
#[allow(dead_code)]
mod dng;
use std::sync::Arc;
use vkraw_core::{
    backend::CpuBackend,
    color::{
        curve::{Curve, CurveTable},
        output::Transform,
    },
    develop::DevelopOptions,
    image::PixelAspect,
    jpeg::{self, Settings, Subsampling},
    scheduling::{Job, ScheduleOptions},
};

#[test]
fn each_frame_becomes_a_jpeg_and_failures_are_reported() {
    let dir = tempfile::tempdir().unwrap();
    let jobs: Vec<_> = ["a", "b", "broken"]
        .into_iter()
        .map(|name| {
            let input = dir.path().join(format!("{name}.DNG"));
            let data = match name {
                "broken" => b"not a raw file".to_vec(),
                _ => dng::fixture_with_size(64, 48),
            };
            std::fs::write(&input, data).unwrap();
            Job {
                input: input.into(),
                output: dir.path().join(format!("{name}.jpg")),
            }
        })
        .collect();
    let settings = Settings {
        quality: 90,
        subsampling: Subsampling::S420,
        progressive: true,
        optimize_huffman: false,
        pixel_aspect: PixelAspect::Custom(1.5),
        framing: vkraw_core::framing::Framing::default(),
        capture_time: false,
    };
    let transform = Arc::new(Transform {
        curve: CurveTable::new(Curve::LogC3),
        cube: None,
    });
    let report = jpeg::run(
        &jobs,
        &DevelopOptions::default(),
        &settings,
        &transform,
        false,
        &ScheduleOptions {
            threads: 2,
            max_inflight: 2,
            ..Default::default()
        },
        &CpuBackend,
        None,
        |_| {},
    )
    .unwrap();
    let failed: Vec<_> = report
        .frames
        .iter()
        .filter(|f| f.result.is_err())
        .map(|f| f.index)
        .collect();
    assert_eq!(failed, [2]);
    // The two files and nothing else: no temporary files are left behind.
    let mut left: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|name| !name.ends_with(".DNG"))
        .collect();
    left.sort();
    assert_eq!(left, ["a.jpg", "b.jpg"]);

    let data = std::fs::read(dir.path().join("a.jpg")).unwrap();
    let mut decoder = jpeg_decoder::Decoder::new(data.as_slice());
    let pixels = decoder.decode().unwrap();
    let info = decoder.info().unwrap();
    // The fixture's active area, turned upright by its quarter turn (EXIF 6).
    assert_eq!((info.width, info.height), (47, 63));
    // The custom 1.5 is declared reciprocal after the quarter turn, as in
    // EXR and movie output: JFIF density X 3, Y 2.
    assert_eq!(&data[13..18], &[0, 0, 3, 0, 2]);
    let mean = pixels.iter().map(|&v| f64::from(v)).sum::<f64>() / pixels.len() as f64;
    assert!((20. ..235.).contains(&mean), "mean code {mean}");

    // Existing files are kept unless overwriting.
    let again = jpeg::run(
        &jobs[..1],
        &DevelopOptions::default(),
        &settings,
        &transform,
        false,
        &ScheduleOptions::default(),
        &CpuBackend,
        None,
        |_| {},
    )
    .unwrap();
    assert!(again.frames[0].result.is_err());
}
