//! The pixel aspect ratio an EXR declares: recorded by the source (DNG
//! DefaultScale) or custom, inverted by a quarter turn, written to the
//! standard header attribute and the vkraw metadata, never resampled.
#[path = "../../../tests/support/dng.rs"]
mod dng;
use std::path::Path;
use vkraw_core::{
    develop::DevelopOptions,
    encoding::ExrSettings,
    image::{OrientOptions, PixelAspect},
    raw,
    scheduling::{self, Job, ScheduleOptions},
};

/// The written header's pixel aspect ratio, `vkraw/` metadata and size.
fn header(path: &Path) -> (f32, exr::meta::header::Header) {
    let meta = exr::meta::MetaData::read_from_file(path, false).unwrap();
    let header = meta.headers.into_iter().next().unwrap();
    (header.shared_attributes.pixel_aspect, header)
}
fn text(header: &exr::meta::header::Header, key: &str) -> Option<String> {
    let key = exr::meta::attribute::Text::from(format!("vkraw/{key}").as_str());
    match header.own_attributes.other.get(&key)? {
        exr::meta::attribute::AttributeValue::Text(t) => Some(t.to_string()),
        other => panic!("{key}: {other:?}"),
    }
}
/// Export `bytes` with `aspect` and `orient`; the written header.
fn export(
    bytes: Vec<u8>,
    aspect: PixelAspect,
    orient: OrientOptions,
) -> (f32, exr::meta::header::Header) {
    let d = tempfile::tempdir().unwrap();
    let input = d.path().join("frame.DNG");
    std::fs::write(&input, bytes).unwrap();
    let output = d.path().join("frame.exr");
    let jobs = [Job {
        input: input.into(),
        output: output.clone(),
    }];
    let batch = scheduling::run_cpu(
        &jobs,
        &DevelopOptions {
            orient,
            ..Default::default()
        },
        &ExrSettings {
            pixel_aspect: aspect,
            ..Default::default()
        },
        &ScheduleOptions::default(),
    )
    .unwrap();
    assert!(
        batch.frames[0].result.is_ok(),
        "{:?}",
        batch.frames[0].result
    );
    header(&output)
}
const IGNORE: OrientOptions = OrientOptions {
    ignore_metadata: true,
};

#[test]
fn dng_default_scale_is_the_recorded_ratio() {
    let d = tempfile::tempdir().unwrap();
    let path = d.path().join("scaled.DNG");
    for (scale, expected) in [
        ([(2, 1), (1, 1)], Some(2.)),
        ([(4, 3), (1, 1)], Some(4. / 3.)),
        ([(1, 1), (2, 1)], Some(0.5)),
        ([(1, 1), (1, 1)], Some(1.)),
        // Zero is not a scale.
        ([(0, 1), (1, 1)], None),
    ] {
        std::fs::write(&path, dng::fixture_with_default_scale(8, 6, 1, scale)).unwrap();
        assert_eq!(raw::load(&path).unwrap().metadata.pixel_aspect, expected);
    }
    std::fs::write(&path, dng::fixture_with_size(8, 6)).unwrap();
    assert_eq!(raw::load(&path).unwrap().metadata.pixel_aspect, None);
}

#[test]
fn auto_writes_the_recorded_ratio_and_a_quarter_turn_inverts_it() {
    let squeezed =
        |orientation| dng::fixture_with_default_scale(8, 6, orientation, [(2, 1), (1, 1)]);
    let default = OrientOptions::default();
    let (aspect, h) = export(squeezed(1), PixelAspect::Auto, default);
    assert_eq!(aspect, 2.);
    assert_eq!(text(&h, "pixel-aspect").as_deref(), Some("2"));
    assert_eq!(text(&h, "pixel-aspect-mode").as_deref(), Some("auto"));
    assert_eq!(text(&h, "source-pixel-aspect").as_deref(), Some("2"));
    // The pixels are not resampled: the stored size is the crop (the
    // fixture's DefaultCrop is one photosite short of each edge).
    let size = h.layer_size;
    assert_eq!((size.width(), size.height()), (7, 5));
    // Turned a quarter, the stored pixel is twice as tall as it is wide.
    let (aspect, h) = export(squeezed(6), PixelAspect::Auto, default);
    assert_eq!(aspect, 0.5);
    assert_eq!((h.layer_size.width(), h.layer_size.height()), (5, 7));
    assert_eq!(export(squeezed(6), PixelAspect::Auto, IGNORE).0, 2.);
    // Upside down keeps it.
    assert_eq!(export(squeezed(3), PixelAspect::Auto, default).0, 2.);
}

#[test]
fn custom_overrides_the_source_and_auto_without_metadata_is_square() {
    let plain = || dng::fixture_with_default_scale(8, 6, 1, [(1, 1), (1, 1)]);
    let (aspect, h) = export(dng::fixture_with_size(8, 6), PixelAspect::Auto, IGNORE);
    assert_eq!(aspect, 1.);
    assert_eq!(text(&h, "source-pixel-aspect"), None);
    let (aspect, h) = export(plain(), PixelAspect::Custom(1.33), IGNORE);
    assert_eq!(aspect, 1.33);
    assert_eq!(text(&h, "pixel-aspect-mode").as_deref(), Some("custom"));
    assert_eq!(text(&h, "source-pixel-aspect").as_deref(), Some("1"));
    // A custom ratio describes the sensor too; the fixture records 6.
    let (aspect, _) = export(
        dng::fixture(),
        PixelAspect::Custom(2.),
        OrientOptions::default(),
    );
    assert_eq!(aspect, 0.5);
}
