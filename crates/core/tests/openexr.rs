use vkdemosaic_core::{
    encoding::{self, ExrCompression, ExrSettings, Metadata},
    image::{Orientation, Plane, Rect, RgbImage, Size},
};
#[test]
fn reference_openexr_interoperability() {
    let Some(python) = std::env::var_os("VKDEMOSAIC_OPENEXR_PYTHON") else {
        eprintln!(
            "Set VKDEMOSAIC_OPENEXR_PYTHON for independent native OpenEXR checks (required in CI)"
        );
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let size = Size::new(40, 33).unwrap();
    let image = RgbImage::from_planes(std::array::from_fn(|c| {
        Plane::from_fn(size, |x, y| {
            ((x * 17 + y * 31 + c * 7) % 97) as f32 / 37. - 0.2
        })
    }))
    .unwrap();
    let mut bytes = Vec::new();
    for y in 0..33 {
        for x in 0..40 {
            for v in image.get(x, y) {
                bytes.extend(exr::prelude::f16::from_f32(v).to_bits().to_le_bytes());
            }
        }
    }
    let expected = dir.path().join("expected.bin");
    std::fs::write(&expected, bytes).unwrap();
    for compression in [
        ExrCompression::Dwaa,
        ExrCompression::Piz,
        ExrCompression::Zips,
        ExrCompression::Zip,
    ] {
        let path = dir.path().join(format!("{}.exr", compression.name()));
        let mut metadata = Metadata::new();
        metadata.insert("output-transfer".into(), "linear".into());
        encoding::write(
            &path,
            &image,
            Rect::full(size),
            Orientation(1),
            &ExrSettings {
                compression,
                ..Default::default()
            },
            &metadata,
            None,
        )
        .unwrap();
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/openexr_reference.py");
        assert!(
            std::process::Command::new(&python)
                .arg(script)
                .arg(path)
                .arg(&expected)
                .arg(compression.name())
                .status()
                .unwrap()
                .success(),
            "reference OpenEXR rejected {}",
            compression.name()
        );
    }
}

#[test]
fn crop_and_orientation_are_applied_once() {
    let dir = tempfile::tempdir().unwrap();
    let size = Size::new(4, 3).unwrap();
    let image = RgbImage::from_planes(std::array::from_fn(|_| {
        Plane::from_fn(size, |x, y| (x + y * 4) as f32)
    }))
    .unwrap();
    let path = dir.path().join("crop.exr");
    encoding::write(
        &path,
        &image,
        Rect {
            x: 1,
            y: 1,
            width: 3,
            height: 2,
        },
        Orientation(6),
        &ExrSettings {
            compression: ExrCompression::Zip,
            ..Default::default()
        },
        &Metadata::new(),
        None,
    )
    .unwrap();
    let decoded = exr::prelude::read_first_rgba_layer_from_file(
        path,
        |size, _| {
            assert_eq!(size, exr::prelude::Vec2(2, 3));
            vec![0.; 6]
        },
        |v: &mut Vec<f32>, p, (r, _, _, _): (f32, f32, f32, f32)| v[p.y() * 2 + p.x()] = r,
    )
    .unwrap();
    assert_eq!(
        decoded.layer_data.channel_data.pixels,
        [9., 5., 10., 6., 11., 7.]
    );
}
#[test]
fn failed_publication_leaves_destination_and_no_temporary() {
    let dir = tempfile::tempdir().unwrap();
    let destination = dir.path().join("directory.exr");
    std::fs::create_dir(&destination).unwrap();
    let size = Size::new(2, 2).unwrap();
    let image =
        RgbImage::from_planes(std::array::from_fn(|_| Plane::from_fn(size, |_, _| 0.2))).unwrap();
    assert!(
        encoding::write(
            &destination,
            &image,
            Rect::full(size),
            Orientation(1),
            &ExrSettings {
                overwrite: true,
                ..Default::default()
            },
            &Metadata::new(),
            None
        )
        .is_err()
    );
    assert!(destination.is_dir());
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}
