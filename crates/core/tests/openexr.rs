use vkraw_core::{
    encoding::{self, ExrCompression, ExrSettings, Metadata},
    image::{PixelAspect, Plane, Rect, RgbImage, Size},
};
#[test]
fn reference_openexr_interoperability() {
    let Some(python) = std::env::var_os("VKRAW_OPENEXR_PYTHON") else {
        eprintln!(
            "Set VKRAW_OPENEXR_PYTHON for independent native OpenEXR checks (required in CI)"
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
    for compression in ExrCompression::ALL {
        let path = dir.path().join(format!("{}.exr", compression.name()));
        let mut metadata = Metadata::new();
        metadata.insert("output-transfer".into(), "linear".into());
        encoding::write(
            &path,
            &image,
            Rect::full(size),
            &ExrSettings {
                compression,
                // The reference reads the standard attribute back.
                pixel_aspect: PixelAspect::Custom(2.),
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
/// Orientation is applied at decode; the writer only crops.
fn crops_are_applied_once() {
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
            assert_eq!(size, exr::prelude::Vec2(3, 2));
            vec![0.; 6]
        },
        |v: &mut Vec<f32>, p, (r, _, _, _): (f32, f32, f32, f32)| v[p.y() * 3 + p.x()] = r,
    )
    .unwrap();
    assert_eq!(
        decoded.layer_data.channel_data.pixels,
        [5., 6., 7., 9., 10., 11.]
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

#[test]
fn bounded_parallel_encoding_preserves_serial_bytes_for_all_codecs_and_shapes() {
    let dir = tempfile::tempdir().unwrap();
    let size = Size::new(37, 135).unwrap();
    // Tall and wide frames, as quarter-turn orientations produce.
    let shapes = [false, true].map(|wide| {
        let size = if wide {
            Size::new(size.height, size.width).unwrap()
        } else {
            size
        };
        let image = RgbImage::from_planes(std::array::from_fn(|c| {
            Plane::from_fn(size, |x, y| {
                ((x * 19 + y * 13 + c * 7) % 101) as f32 / 41. - 0.5
            })
        }))
        .unwrap();
        let crop = Rect {
            x: 1,
            y: 2,
            width: size.width - 2,
            height: size.height - 4,
        };
        (image, crop)
    });
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for compression in ExrCompression::ALL {
        for (shape, (image, crop)) in shapes.iter().enumerate() {
            let crop = *crop;
            let serial = dir.path().join("serial.exr");
            let parallel = dir.path().join("parallel.exr");
            for (path, parallel_blocks) in [(&serial, Some(1)), (&parallel, None)] {
                pool.install(|| {
                    encoding::write(
                        path,
                        image,
                        crop,
                        &ExrSettings {
                            compression,
                            parallel_blocks,
                            overwrite: true,
                            ..Default::default()
                        },
                        &Metadata::new(),
                        None,
                    )
                })
                .unwrap();
            }
            assert_eq!(
                std::fs::read(&serial).unwrap(),
                std::fs::read(&parallel).unwrap(),
                "{} shape {shape}",
                compression.name()
            );
        }
    }
}

#[test]
fn invalid_block_limits_and_samples_do_not_create_files() {
    let dir = tempfile::tempdir().unwrap();
    let size = Size::new(2, 2).unwrap();
    for value in [f32::NAN, f32::INFINITY, 65505.] {
        let image =
            RgbImage::from_planes(std::array::from_fn(|_| Plane::from_fn(size, |_, _| value)))
                .unwrap();
        assert!(
            encoding::write(
                &dir.path().join("invalid.exr"),
                &image,
                Rect::full(size),
                &ExrSettings::default(),
                &Metadata::new(),
                None
            )
            .is_err()
        );
    }
    let image =
        RgbImage::from_planes(std::array::from_fn(|_| Plane::from_fn(size, |_, _| 0.1))).unwrap();
    assert!(
        encoding::write(
            &dir.path().join("invalid.exr"),
            &image,
            Rect::full(size),
            &ExrSettings {
                parallel_blocks: Some(0),
                ..Default::default()
            },
            &Metadata::new(),
            None
        )
        .is_err()
    );
    for quality in [0., 151., f32::NAN] {
        assert!(
            encoding::write(
                &dir.path().join("invalid.exr"),
                &image,
                Rect::full(size),
                &ExrSettings {
                    compression: ExrCompression::Lj2k,
                    lj2k_quality: quality,
                    ..Default::default()
                },
                &Metadata::new(),
                None
            )
            .is_err()
        );
    }
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    assert!(ExrCompression::Dwaa.allowance(size, 0).is_err());
    assert!(ExrCompression::Dwaa.allowance(size, usize::MAX).is_err());
    assert_eq!(
        ExrCompression::Dwaa
            .allowance(Size::new(37, 135).unwrap(), 4)
            .unwrap(),
        ExrCompression::Dwaa
            .allowance(Size::new(135, 37).unwrap(), 4)
            .unwrap()
    );
}
