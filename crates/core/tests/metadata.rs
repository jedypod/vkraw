//! Post-demosaic crop semantics.
#[path = "../../../tests/support/dng.rs"]
mod dng;
use vkdemosaic_core::{
    develop::{self, CropMode, DevelopOptions, DevelopedPixels},
    image::Rect,
    raw,
};
#[test]
fn three_crops_have_distinct_rectangles_and_identical_demosaic_pixels() {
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
        assert_eq!(frame.crop, expected);
        let DevelopedPixels::Rgb(rgb) = frame.pixels else {
            panic!("RGB")
        };
        let pixels: Vec<_> = rgb
            .planes()
            .iter()
            .flat_map(|p| p.data())
            .copied()
            .collect();
        if let Some(reference) = &reference {
            assert_eq!(&pixels, reference);
        } else {
            reference = Some(pixels);
        }
    }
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
