//! Output framing across formats: a crop to a display aspect ratio, a
//! resize and square pixels, on the fixture's 47x63 upright active area.
#[path = "../../../tests/support/dng.rs"]
#[allow(dead_code)]
mod dng;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use vkraw_core::{
    backend::CpuBackend,
    color::{
        curve::{Curve, CurveTable},
        output::Transform,
    },
    develop::DevelopOptions,
    encoding::ExrSettings,
    framing::{Filter, Framing, Resize},
    image::PixelAspect,
    jpeg,
    prores::{
        ColorTags, FrameRate,
        encode::{Profile, Settings},
        movie::{self, Movie},
    },
    scheduling::{self, Job, ScheduleOptions},
};

fn job(dir: &Path, output: &str) -> Job {
    let input = dir.join("frame.DNG");
    std::fs::write(&input, dng::fixture_with_size(64, 48)).unwrap();
    Job {
        input: input.into(),
        output: dir.join(output),
    }
}
fn transform() -> Arc<Transform> {
    Arc::new(Transform {
        curve: CurveTable::new(Curve::LogC3),
        cube: None,
    })
}
fn exr(framing: Framing, pixel_aspect: PixelAspect) -> exr::meta::header::Header {
    let dir = tempfile::tempdir().unwrap();
    let job = job(dir.path(), "frame.exr");
    let settings = ExrSettings {
        framing,
        pixel_aspect,
        ..ExrSettings::default()
    };
    let report = scheduling::run(
        std::slice::from_ref(&job),
        &DevelopOptions::default(),
        &settings,
        &ScheduleOptions::default(),
        &CpuBackend,
    )
    .unwrap();
    report.frames[0].result.as_ref().unwrap();
    let meta = exr::meta::MetaData::read_from_file(&job.output, false).unwrap();
    meta.headers.into_iter().next().unwrap()
}
fn text(header: &exr::meta::header::Header, key: &str) -> Option<String> {
    let key = exr::meta::attribute::Text::from(format!("vkraw/{key}").as_str());
    match header.own_attributes.other.get(&key)? {
        exr::meta::attribute::AttributeValue::Text(t) => Some(t.to_string()),
        other => panic!("{key}: {other:?}"),
    }
}

#[test]
fn an_exr_is_cropped_resized_and_records_how() {
    let header = exr(
        Framing {
            crop_aspect: Some(1.),
            resize: Resize::Scale(0.5),
            filter: Filter::BlackmanHarris,
            ..Framing::default()
        },
        PixelAspect::Custom(1.),
    );
    // 47x63 to a centred 47x47, then half: 23.5 rounds to 24.
    assert_eq!((header.layer_size.x(), header.layer_size.y()), (24, 24));
    assert_eq!(text(&header, "crop-aspect").as_deref(), Some("1"));
    assert_eq!(text(&header, "resize").as_deref(), Some("0.5"));
    assert_eq!(
        text(&header, "resize-filter").as_deref(),
        Some("blackman-harris")
    );
}

#[test]
fn square_pixels_stretch_anamorphic_frames_and_record_one_to_one() {
    // 0.5 becomes 2 after the fixture's quarter turn: twice as wide.
    let framing = Framing {
        square_pixels: true,
        ..Framing::default()
    };
    let header = exr(framing, PixelAspect::Custom(0.5));
    assert_eq!((header.layer_size.x(), header.layer_size.y()), (94, 63));
    assert_eq!(header.shared_attributes.pixel_aspect, 1.);
    // Without it the ratio is only declared.
    let header = exr(Framing::default(), PixelAspect::Custom(0.5));
    assert_eq!((header.layer_size.x(), header.layer_size.y()), (47, 63));
    assert_eq!(header.shared_attributes.pixel_aspect, 2.);
}

#[test]
fn jpegs_crop_without_resampling_and_resize_on_log_codes() {
    let written = |framing: Framing| {
        let dir = tempfile::tempdir().unwrap();
        let job = job(dir.path(), "frame.jpg");
        let settings = jpeg::Settings {
            pixel_aspect: PixelAspect::Custom(1.),
            framing,
            ..jpeg::Settings::default()
        };
        let report = jpeg::run(
            std::slice::from_ref(&job),
            &DevelopOptions::default(),
            &settings,
            &transform(),
            false,
            &ScheduleOptions::default(),
            &CpuBackend,
            None,
            |_| {},
        )
        .unwrap();
        report.frames[0].result.as_ref().unwrap();
        let data = std::fs::read(&job.output).unwrap();
        let mut decoder = jpeg_decoder::Decoder::new(data.as_slice());
        let pixels = decoder.decode().unwrap();
        let info = decoder.info().unwrap();
        (info.width, info.height, pixels)
    };
    let (_, _, native) = written(Framing::default());
    let (w, h, cropped) = written(Framing {
        crop_aspect: Some(2.),
        ..Framing::default()
    });
    // 47 wide, 23.5 rounds to 24 rows from row 19 on.
    assert_eq!((w, h), (47, 24));
    // A crop copies pixels: its rows are the native image's from row 19,
    // up to JPEG's own loss, and match there best.
    let error = |offset: usize| {
        let native = &native[offset * 47 * 3..][..cropped.len()];
        let sum: u32 = native
            .iter()
            .zip(&cropped)
            .map(|(a, b)| u32::from(a.abs_diff(*b)))
            .sum();
        sum as f64 / cropped.len() as f64
    };
    let best = (15..=23).min_by(|&a, &b| error(a).total_cmp(&error(b)));
    assert_eq!(best, Some(19));
    // About 3 codes on the noisy fixture; a row off is nearer 18.
    assert!(error(19) < 6., "{}", error(19));
    let (w, h, _) = written(Framing {
        resize: Resize::LongEdge(32),
        ..Framing::default()
    });
    assert_eq!((w, h), (24, 32));
}

#[test]
fn a_framed_movie_is_converted_on_the_host_at_its_new_size() {
    let dir = tempfile::tempdir().unwrap();
    let jobs = [job(dir.path(), "unused.exr")];
    let output: PathBuf = dir.path().join("clip.mov");
    let settings = Settings {
        profile: Profile::Hq,
        rate: FrameRate::new(25, 1).unwrap(),
        tags: ColorTags {
            primaries: 2,
            transfer: 2,
            matrix: 1,
        },
        pixel_aspect: PixelAspect::Custom(1.),
        framing: Framing {
            crop_aspect: Some(1.),
            resize: Resize::Scale(2.),
            ..Framing::default()
        },
        capture_time: false,
    };
    let report = movie::run(
        &Movie {
            jobs: &jobs,
            slots: &[0],
            frames: 1,
            output: &output,
            overwrite: false,
        },
        &DevelopOptions::default(),
        &settings,
        &transform(),
        &ScheduleOptions::default(),
        &CpuBackend,
        None,
        |_| {},
    )
    .unwrap();
    report.batch.frames[0].result.as_ref().unwrap();
    if Command::new("ffprobe").arg("-version").output().is_err() {
        eprintln!("skipped ffprobe checks: not installed");
        return;
    }
    let probe = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0"])
        .args(["-show_entries", "stream=width,height", "-of", "csv=p=0"])
        .arg(&output)
        .output()
        .unwrap();
    // 47x47, doubled.
    assert_eq!(String::from_utf8(probe.stdout).unwrap().trim(), "94,94");
}
