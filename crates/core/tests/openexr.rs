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
