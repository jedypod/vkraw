//! A hand-written uncompressed DNG fixture, independent of rawler's writer.
//! Exercises linearization, odd sensor size, active-area CFA origin, repeating
//! black levels, black deltas, as-shot neutral, crop and EXIF orientation.
use vkdemosaic_core::{image::BayerPattern, raw};
#[path = "../../../tests/support/dng.rs"]
mod dng;
use dng::fixture;
#[test]
fn dimension_probe_uses_dng_contents_without_decoding_samples() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("metadata-only.NEF");
    let mut bytes = fixture();
    // Keep every metadata tag but omit the entire sample strip. The filename
    // deliberately claims another format; decoder selection follows contents.
    bytes.truncate(bytes.len() - 5 * 5 * 2);
    std::fs::write(&path, bytes).unwrap();
    assert_eq!(
        raw::probe(&path).unwrap(),
        Some(vkdemosaic_core::image::Size::new(5, 5).unwrap())
    );
    assert!(raw::load(&path).is_err());
}
#[test]
fn decode_dng_preserves_linear_samples_and_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("synthetic.DNG");
    std::fs::write(&path, fixture()).unwrap();
    let size = raw::probe(&path).unwrap().unwrap();
    assert_eq!((size.width, size.height), (5, 5));
    let frame = raw::load(&path).unwrap();
    assert_eq!(frame.mosaic.pattern, BayerPattern::Bggr);
    assert_eq!(frame.orientation.0, 6);
    assert_eq!(
        (
            frame.crop.x,
            frame.crop.y,
            frame.crop.width,
            frame.crop.height
        ),
        (1, 1, 4, 4)
    );
    let delta_h = [0., 0.25, -0.25, 0.5];
    let delta_v = [0., 1., 0., 2.];
    let scale = 8191. - 69.5;
    for y in 1..5 {
        for x in 1..5 {
            let black = [64., 65., 66., 67.][((y - 1) % 2) * 2 + (x - 1) % 2]
                + delta_h[x - 1]
                + delta_v[y - 1];
            let decoded = ((16 + (y * 5 + x) * 211) / 100 * 200) as f32;
            let expected = (decoded - black) / scale;
            assert!(
                (frame.mosaic.samples()[y * 5 + x] - expected).abs() < 1e-7,
                "({x},{y}): {} vs {expected}",
                frame.mosaic.samples()[y * 5 + x]
            );
        }
    }
    assert!(frame.mosaic.samples()[0] < 0.);
    assert!(frame.mosaic.samples()[24] > 1.);
    assert_eq!(frame.metadata.tags[&50728], [0.5, 1., 2. / 3.]);
}

#[test]
fn export_coverage_supports_full_and_active_area_after_demosaic() {
    use vkdemosaic_core::{
        develop::{self, CropMode, DevelopOptions},
        encoding::{self, ExrCompression, ExrSettings},
        image::{Orientation, Size},
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("synthetic.DNG");
    std::fs::write(&path, fixture()).unwrap();
    for orientation in 1..=8 {
        let mut options = DevelopOptions {
            crop: CropMode::Full,
            ..Default::default()
        };
        let mut full_frame = raw::load(&path).unwrap();
        full_frame.orientation = Orientation(orientation);
        let full = develop::develop_cpu(full_frame, &options).unwrap();
        assert_eq!(
            full.crop,
            vkdemosaic_core::image::Rect::full(Size::new(5, 5).unwrap())
        );
        options.crop = CropMode::ActiveArea;
        let mut active_frame = raw::load(&path).unwrap();
        active_frame.orientation = Orientation(orientation);
        let active = develop::develop_cpu(active_frame, &options).unwrap();
        assert_eq!(
            (
                active.crop.x,
                active.crop.y,
                active.crop.width,
                active.crop.height
            ),
            (1, 1, 4, 4)
        );
        for c in 0..3 {
            assert_eq!(
                rgb(&full).planes()[c].data(),
                rgb(&active).planes()[c].data()
            );
        }
        for (name, frame, width) in [("full", full, 5), ("active", active, 4)] {
            let output = dir.path().join(format!("{name}-{orientation}.exr"));
            encoding::write(
                &output,
                rgb(&frame),
                frame.crop,
                frame.orientation,
                &ExrSettings {
                    compression: ExrCompression::Zip,
                    ..Default::default()
                },
                &frame.metadata,
                None,
            )
            .unwrap();
            let decoded = exr::prelude::read_first_rgba_layer_from_file(
                &output,
                move |size, _| {
                    assert_eq!(size, exr::prelude::Vec2(width, width));
                },
                |_, _, _: (f32, f32, f32, f32)| {},
            )
            .unwrap();
            assert_eq!(
                decoded.layer_data.attributes.other
                    [&exr::prelude::Text::from("vkdemosaic/output-crop-mode")],
                exr::prelude::AttributeValue::Text(exr::prelude::Text::from(if name == "full" {
                    "none"
                } else {
                    "active"
                }))
            );
        }
    }
}

fn rgb(
    frame: &vkdemosaic_core::develop::DevelopedFrame,
) -> &vkdemosaic_core::image::RgbImage<vkdemosaic_core::image::Linear> {
    match &frame.pixels {
        vkdemosaic_core::develop::DevelopedPixels::Rgb(rgb) => rgb,
        _ => panic!("expected RGB"),
    }
}
