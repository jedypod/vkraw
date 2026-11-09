//! Source EXIF, native/output colour transforms and post-demosaic crop semantics.
#[path = "../../../tests/support/dng.rs"]
mod dng;
use vkraw_core::{
    color::{
        gamut::Gamut,
        matrix::{self, D50},
    },
    develop::{self, CfaMode, CropMode, DevelopOptions, DevelopedPixels},
    encoding::{self, ExrCompression, ExrSettings},
    image::Rect,
    raw,
};
fn values(value: &str) -> Vec<f64> {
    value
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect()
}
#[test]
fn exif_and_gamut_metadata_survive_rgb_and_bayer_encoding() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("frame.DNG");
    std::fs::write(&source, dng::fixture()).unwrap();
    for bayer in [false, true] {
        let raw = raw::load(&source).unwrap();
        assert_eq!(raw.metadata.exif["exif/artist"], "Test Artist");
        assert_eq!(raw.metadata.exif["exif/exposure_time"], "1/200");
        let mut frame = develop::develop_cpu(
            raw,
            &DevelopOptions {
                cfa: bayer.then_some(CfaMode::Normalized),
                gamut: (!bayer).then(|| Gamut::builtin("egamut2").unwrap()),
                ..Default::default()
            },
        )
        .unwrap();
        let comment = "Café / カメラ";
        frame
            .metadata
            .insert("exif/user_comment".into(), comment.into());
        assert_eq!(frame.metadata["exif/iso_speed_ratings"], "400");
        assert!(frame.metadata.contains_key("camera-gamut_primaries"));
        if !bayer {
            assert_eq!(frame.metadata["output-gamut_name"], "egamut2");
            assert_eq!(
                values(&frame.metadata["output-gamut_primaries"]),
                vec![0.83, 0.31, 0.15, 0.95, 0.065, -0.0805, 0.3127, 0.329]
            );
            let native = values(&frame.metadata["camera-rgb_to_xyz"]);
            let native: matrix::Matrix =
                std::array::from_fn(|i| std::array::from_fn(|j| native[i * 3 + j]));
            let chromaticities = Gamut::from_matrix("native", native)
                .unwrap()
                .chromaticities()
                .unwrap();
            assert_eq!(
                values(&frame.metadata["camera-gamut_primaries"]),
                chromaticities
            );
            for (a, b) in chromaticities[6..].iter().zip(D50) {
                assert!((a - b).abs() < 1e-12);
            }
            let expected = matrix::multiply(
                matrix::inverse(frame.output_gamut.as_ref().unwrap().rgb_to_xyz).unwrap(),
                matrix::multiply(matrix::bradford(D50, matrix::D65).unwrap(), native),
            );
            for (a, b) in values(&frame.metadata["camera-to-output"])
                .into_iter()
                .zip(expected.into_iter().flatten())
            {
                assert!((a - b).abs() < 1e-12);
            }
            for removed in [
                "gamut",
                "gamut-primaries",
                "gamut-white-point",
                "gamut-rgb-to-xyz",
                "camera-to-output-matrix",
            ] {
                assert!(!frame.metadata.contains_key(removed));
            }
        }
        let path = dir.path().join(format!("{bayer}.exr"));
        let settings = ExrSettings {
            compression: ExrCompression::Piz,
            ..Default::default()
        };
        match &frame.pixels {
            DevelopedPixels::Rgb(rgb) => encoding::write(
                &path,
                rgb,
                frame.crop,
                &settings,
                &frame.metadata,
                frame.output_gamut.as_ref(),
            )
            .unwrap(),
            DevelopedPixels::RgbHalf(rgb) => encoding::write_half(
                &path,
                rgb,
                frame.crop,
                &settings,
                &frame.metadata,
                frame.output_gamut.as_ref(),
            )
            .unwrap(),
            DevelopedPixels::Gpu(_) | DevelopedPixels::Video(_) => unreachable!("a host develop"),
            DevelopedPixels::Cfa {
                plane,
                pattern,
                matrix,
            } => encoding::write_bayer(
                &path,
                plane,
                *pattern,
                *matrix,
                frame.crop,
                &settings,
                &frame.metadata,
                frame.output_gamut.as_ref(),
            )
            .unwrap(),
        }
        let decoded = exr::prelude::read_first_flat_layer_from_file(&path).unwrap();
        let attributes = &decoded.layer_data.attributes.other;
        assert_eq!(
            attributes[&exr::prelude::Text::from("vkraw/exif/exposure_time")],
            exr::meta::attribute::AttributeValue::Text(exr::prelude::Text::from("1/200"))
        );
        assert_eq!(
            attributes[&exr::prelude::Text::from("vkraw/exif/user_comment")],
            exr::meta::attribute::AttributeValue::Text(exr::prelude::Text::from_slice_unchecked(
                comment.as_bytes()
            ))
        );
        if let Some(python) = std::env::var_os("VKRAW_OPENEXR_PYTHON") {
            assert!(
                std::process::Command::new(python)
                    .arg("-c")
                    .arg(
                        r#"
import sys, OpenEXR
h = OpenEXR.File(sys.argv[1]).header()
assert h['vkraw/exif/exposure_time'] == '1/200'
assert h['vkraw/exif/artist'] == 'Test Artist'
assert h['vkraw/exif/user_comment'] == 'Café / カメラ'
assert len(h['vkraw/camera-gamut_primaries'].split()) == 8
assert len(h['vkraw/camera-rgb_to_xyz'].split()) == 9
if h['vkraw/output-gamut_name'] == 'egamut2':
    assert len(h['vkraw/output-gamut_primaries'].split()) == 8
    assert len(h['vkraw/camera-to-output'].split()) == 9
    assert 'chromaticities' in h
"#
                    )
                    .arg(&path)
                    .status()
                    .unwrap()
                    .success()
            );
        }
    }
}
#[test]
fn three_crops_have_distinct_rectangles_and_the_cropped_modes_share_demosaic_pixels() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("crop.DNG");
    std::fs::write(&path, dng::fixture_with_crop(9, 7, [1, 1], [6, 4])).unwrap();
    let mut reference = None;
    for (crop, expected) in [
        (
            CropMode::Full,
            Rect {
                x: 0,
                y: 0,
                width: 9,
                height: 7,
            },
        ),
        (
            CropMode::ActiveArea,
            Rect {
                x: 1,
                y: 1,
                width: 8,
                height: 6,
            },
        ),
        (
            CropMode::Default,
            Rect {
                x: 2,
                y: 2,
                width: 6,
                height: 4,
            },
        ),
    ] {
        let frame = develop::develop_cpu(
            raw::load(&path).unwrap(),
            &DevelopOptions {
                crop,
                ..Default::default()
            },
        )
        .unwrap();
        // The fixture records orientation 6: the developed crop is in output
        // orientation, while metadata keeps sensor coordinates.
        let sensor = vkraw_core::image::Size::new(9, 7).unwrap();
        assert_eq!(
            frame.crop,
            vkraw_core::image::Orientation(6).rect(expected, sensor)
        );
        assert_eq!(frame.metadata["output-crop"], format!("{expected:?}"));
        let DevelopedPixels::Rgb(rgb) = frame.pixels else {
            panic!("RGB")
        };
        let pixels: Vec<_> = rgb
            .planes()
            .iter()
            .flat_map(|p| p.data())
            .copied()
            .collect();
        // Full keeps the masked border as decoded; the cropped modes mirror
        // the active area into it before interpolating.
        if crop == CropMode::Full {
            continue;
        }
        if let Some(reference) = &reference {
            assert_eq!(&pixels, reference);
        } else {
            reference = Some(pixels);
        }
    }
}

#[test]
fn native_output_uses_camera_chromaticities_and_unavailable_profiles_still_export() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("native.DNG");
    std::fs::write(&path, dng::fixture()).unwrap();
    let frame =
        develop::develop_cpu(raw::load(&path).unwrap(), &DevelopOptions::default()).unwrap();
    assert_eq!(frame.metadata["output-gamut_name"], "native");
    assert_eq!(
        frame.metadata["output-gamut_primaries"],
        frame.metadata["camera-gamut_primaries"]
    );
    assert_eq!(
        values(&frame.metadata["camera-to-output"]),
        matrix::IDENTITY.into_iter().flatten().collect::<Vec<_>>()
    );
    let mut raw = raw::load(&path).unwrap();
    raw.metadata.tags.clear();
    let frame = develop::develop_cpu(raw, &DevelopOptions::default()).unwrap();
    assert!(frame.output_gamut.is_none());
    assert!(!frame.metadata.contains_key("camera-rgb_to_xyz"));
}

#[test]
fn active_and_none_ignore_an_invalid_default_rectangle() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("frame.DNG");
    std::fs::write(&path, dng::fixture()).unwrap();
    for crop in [CropMode::Full, CropMode::ActiveArea, CropMode::Default] {
        let mut raw = raw::load(&path).unwrap();
        raw.crop = Rect::full(raw.mosaic.size());
        let frame = develop::develop_cpu(
            raw,
            &DevelopOptions {
                crop,
                ..Default::default()
            },
        );
        assert_eq!(frame.is_err(), matches!(crop, CropMode::Default));
    }
}

#[test]
fn shot_info_reads_the_headers() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("frame.DNG");
    std::fs::write(&source, dng::fixture_with_size(40, 30)).unwrap();
    let info = raw::shot_info(&source).unwrap();
    assert_eq!(
        (info.make.as_str(), info.model.as_str()),
        ("Synthetic", "Bayer")
    );
    assert_eq!(info.exposure_time, Some(1. / 200.));
    assert_eq!(info.f_number, Some(2.8));
    assert_eq!(info.iso, Some(400));
    assert_eq!(info.size.map(|s| (s.width, s.height)), Some((40, 30)));
}
