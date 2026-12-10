//! A sequence with a gap and an undecodable member becomes one movie with black frames
//! and the pixel aspect ratio it was given.
#[path = "../../../tests/support/dng.rs"]
#[allow(dead_code)]
mod dng;
use std::process::Command;
use vkraw_core::color::output::Transform;
use vkraw_core::{
    backend::CpuBackend,
    color::curve::{Curve, CurveTable},
    develop::DevelopOptions,
    image::PixelAspect,
    prores::{
        ColorTags, FrameRate,
        encode::{Profile, Settings},
        movie::{self, Movie},
    },
    scheduling::{Job, ScheduleOptions},
};

fn settings() -> Settings {
    Settings {
        profile: Profile::Hq,
        rate: FrameRate::new(25, 1).unwrap(),
        tags: ColorTags {
            primaries: 2,
            transfer: 2,
            matrix: 1,
        },
        pixel_aspect: PixelAspect::Custom(1.5),
        framing: vkraw_core::framing::Framing::default(),
        capture_time: false,
    }
}
fn transform() -> std::sync::Arc<Transform> {
    std::sync::Arc::new(Transform {
        curve: CurveTable::new(Curve::LogC3),
        cube: None,
    })
}

#[test]
fn gaps_and_failures_become_black_frames() {
    let dir = tempfile::tempdir().unwrap();
    // Movie frames 0, 2 and 4 are DNGs, frame 3 is not a raw file, frame 1 is a gap.
    let slots = [0, 2, 3, 4];
    let jobs: Vec<_> = slots
        .iter()
        .map(|slot| {
            let input = dir.path().join(format!("clip_{slot:04}.DNG"));
            let data = if *slot == 3 {
                b"not a raw file".to_vec()
            } else {
                dng::fixture_with_size(64, 48)
            };
            std::fs::write(&input, data).unwrap();
            Job {
                input: input.into(),
                output: dir.path().join("unused.exr"),
            }
        })
        .collect();
    let output = dir.path().join("clip.mov");
    let report = movie::run(
        &Movie {
            jobs: &jobs,
            slots: &slots,
            frames: 5,
            output: &output,
            overwrite: false,
        },
        &DevelopOptions::default(),
        &settings(),
        &transform(),
        &ScheduleOptions {
            threads: 2,
            max_inflight: 3,
            ..Default::default()
        },
        &CpuBackend,
        None,
        |_| {},
    )
    .unwrap();
    assert_eq!(report.black, [1, 3]);
    let failed: Vec<_> = report
        .batch
        .frames
        .iter()
        .filter(|f| f.result.is_err())
        .map(|f| f.index)
        .collect();
    assert_eq!(failed, [2]);
    assert!(output.is_file());
    // Nothing but the movie is left behind.
    let left: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|name| !name.ends_with(".DNG"))
        .collect();
    assert_eq!(left, ["clip.mov"]);

    if Command::new("ffprobe").arg("-version").output().is_err() {
        eprintln!("skipped ffprobe checks: not installed");
        return;
    }
    let probe = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries"])
        .arg("stream=codec_name,codec_tag_string,sample_aspect_ratio,r_frame_rate,nb_frames:packet=size")
        .args(["-of", "compact"])
        .arg(&output)
        .output()
        .unwrap();
    let text = String::from_utf8(probe.stdout).unwrap();
    for expected in [
        "codec_name=prores",
        "codec_tag_string=apch",
        // The custom 1.5 written as `pasp`, reciprocal because the
        // fixtures record a quarter turn (EXIF 6), as EXRs do.
        "sample_aspect_ratio=2:3",
        "r_frame_rate=25/1",
        "nb_frames=5",
    ] {
        assert!(text.contains(expected), "missing {expected} in\n{text}");
    }
    // Every frame's mean luma. ffmpeg expands video range to full-range gray, so the
    // black frames' video black (code 64) decodes to 0; the images sit well above it.
    let Ok(decoded) = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&output)
        .args(["-f", "rawvideo", "-pix_fmt", "gray10le", "-"])
        .output()
    else {
        eprintln!("skipped decode check: ffmpeg not installed");
        return;
    };
    assert!(
        decoded.status.success(),
        "{}",
        String::from_utf8_lossy(&decoded.stderr)
    );
    let samples: Vec<u16> = decoded
        .stdout
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect();
    let frame_len = samples.len() / 5;
    let means: Vec<f64> = samples
        .chunks_exact(frame_len)
        .map(|f| f.iter().map(|&v| f64::from(v)).sum::<f64>() / frame_len as f64)
        .collect();
    for (slot, mean) in means.iter().enumerate() {
        if [1, 3].contains(&slot) {
            assert!(*mean < 1., "frame {slot} mean {mean}");
        } else {
            assert!(*mean > 50., "frame {slot} mean {mean}");
        }
    }
}

#[test]
fn a_sequence_with_no_developed_frame_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("bad_0001.DNG");
    std::fs::write(&input, b"no").unwrap();
    let output = dir.path().join("bad.mov");
    let jobs = [Job {
        input: input.into(),
        output: dir.path().join("unused.exr"),
    }];
    let result = movie::run(
        &Movie {
            jobs: &jobs,
            slots: &[0],
            frames: 1,
            output: &output,
            overwrite: false,
        },
        &DevelopOptions::default(),
        &settings(),
        &transform(),
        &ScheduleOptions::default(),
        &CpuBackend,
        None,
        |_| {},
    );
    assert!(result.is_err());
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}
