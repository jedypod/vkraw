//! Raw bypass and precision, checked against decoded samples and native OpenEXR.
#[path = "../../../tests/support/dng.rs"]
mod dng;
use vkdemosaic_core::{
    backend::{ComputeBackend, DemosaicAlgorithm},
    color::camera::WhiteBalance,
    develop::{self, CropMode, DevelopOptions, DevelopedPixels},
    encoding::{self, ExrCompression, ExrSampleType, ExrSettings, Metadata},
    image::{BayerImage, BayerPattern, Interpolation, Plane, Rect, RgbImage, Size},
    raw,
};
struct UnusedBackend;
impl ComputeBackend for UnusedBackend {
    fn name(&self) -> &'static str {
        panic!("raw bypass must not consult GPU")
    }
    fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
        panic!("raw bypass")
    }
    fn working_bytes(&self, _: Size, _: &dyn DemosaicAlgorithm) -> anyhow::Result<usize> {
        panic!("raw estimate")
    }
    fn demosaic(
        &self,
        _: &dyn DemosaicAlgorithm,
        _: &BayerImage<Interpolation>,
    ) -> anyhow::Result<RgbImage<Interpolation>> {
        panic!("raw demosaic")
    }
}
#[test]
fn bayer_bypasses_color_and_backend_and_keeps_sensor_coordinates() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("fixture.DNG");
    std::fs::write(&source, dng::fixture()).unwrap();
    {
        for crop in [CropMode::Full, CropMode::ActiveArea] {
            let mut raw = raw::load(&source).unwrap();
            let expected = raw.mosaic.samples().to_vec();
            // As-shot balancing would fail without these gains; None bypasses it.
            raw.metadata.as_shot_gains = None;
            raw.metadata.tags.clear();
            let options = DevelopOptions {
                bayer: true,
                white_balance: WhiteBalance::None,
                crop,
                ..Default::default()
            };
            let frame = develop::develop(raw, &options, &UnusedBackend).unwrap();
            assert_eq!(frame.orientation.0, 1);
            assert_eq!(frame.metadata["source-orientation"], "6");
            assert_eq!(
                frame.metadata["cfa-pattern"],
                if matches!(crop, CropMode::Full) {
                    "BGGR"
                } else {
                    "RGGB"
                }
            );
            assert!(frame.demosaic_time.is_zero() && frame.color_time.is_zero());
            let DevelopedPixels::Bayer { plane, pattern } = frame.pixels else {
                panic!("expected Bayer")
            };
            assert_eq!(plane.data(), expected);
            for sample_type in [ExrSampleType::Half, ExrSampleType::Float] {
                let settings = ExrSettings {
                    compression: ExrCompression::Piz,
                    sample_type,
                    ..Default::default()
                };
                vkdemosaic_core::scheduling::estimate(
                    plane.size(),
                    2000,
                    &options,
                    &settings,
                    &UnusedBackend,
                )
                .unwrap();
                let path = dir.path().join("raw.exr");
                encoding::write_bayer(
                    &path,
                    &plane,
                    pattern,
                    frame.crop,
                    &settings,
                    &frame.metadata,
                )
                .unwrap();
                let decoded = exr::prelude::read_first_flat_layer_from_file(&path).unwrap();
                let list = &decoded.layer_data.channel_data.list;
                assert_eq!(list.len(), 3);
                let values: Vec<Vec<f32>> = list
                    .iter()
                    .zip(["B", "G", "R"])
                    .map(|(channel, name)| {
                        assert_eq!(channel.name.to_string(), name);
                        match &channel.sample_data {
                            exr::prelude::FlatSamples::F16(v) => {
                                assert_eq!(sample_type, ExrSampleType::Half);
                                v.iter().map(|v| v.to_f32()).collect()
                            }
                            exr::prelude::FlatSamples::F32(v) => {
                                assert_eq!(sample_type, ExrSampleType::Float);
                                v.clone()
                            }
                            _ => panic!("unexpected channel type"),
                        }
                    })
                    .collect();
                for y in 0..frame.crop.height {
                    for x in 0..frame.crop.width {
                        let v = plane.get(x + frame.crop.x, y + frame.crop.y);
                        let site = pattern.channel(x + frame.crop.x, y + frame.crop.y);
                        for (slot, channel) in [(2, 0), (1, 1), (0, 2)] {
                            // Channels are stored alphabetically: B, G, R.
                            let got = values[slot][y * frame.crop.width + x];
                            let expected = if channel != site {
                                0.
                            } else if sample_type == ExrSampleType::Half {
                                exr::prelude::f16::from_f32(v).to_f32()
                            } else {
                                v
                            };
                            assert_eq!(got, expected);
                        }
                    }
                }
                if let Some(python) = std::env::var_os("VKDEMOSAIC_OPENEXR_PYTHON") {
                    let status = std::process::Command::new(python).args(["-c", "import OpenEXR,numpy as np,sys; f=OpenEXR.File(sys.argv[1]); p=f.channels()['G'].pixels; assert p.dtype==np.dtype(sys.argv[2]); assert p.size==int(sys.argv[3])"])
                        .arg(&path).arg(if sample_type == ExrSampleType::Half { "float16" } else { "float32" }).arg(values[0].len().to_string()).status().unwrap();
                    assert!(status.success());
                }
                std::fs::remove_file(path).unwrap();
            }
        }
    }
}
#[test]
fn bayer_export_applies_white_balance_only_when_requested() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("fixture.DNG");
    std::fs::write(&source, dng::fixture()).unwrap();
    let raw = raw::load(&source).unwrap();
    let expected = raw.mosaic.samples().to_vec();
    let pattern = raw.mosaic.pattern;
    let size = raw.mosaic.size();
    let gains = [2., 1., 1.5];
    let options = DevelopOptions {
        bayer: true,
        crop: CropMode::Full,
        white_balance: WhiteBalance::Gains(gains),
        ..Default::default()
    };
    let frame = develop::develop(raw, &options, &UnusedBackend).unwrap();
    assert_eq!(
        frame.metadata["rgb-gains"],
        format!("{:?}", [2f32, 1., 1.5])
    );
    let DevelopedPixels::Bayer { plane, .. } = frame.pixels else {
        panic!("expected Bayer")
    };
    for y in 0..size.height {
        for x in 0..size.width {
            let gain = gains[pattern.channel(x, y)] as f32;
            assert_eq!(plane.get(x, y), expected[y * size.width + x] * gain);
        }
    }
}
#[test]
fn half_storage_requires_finite_range() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixture.DNG");
    std::fs::write(&path, dng::fixture()).unwrap();
    let plane = Plane::new(Size::new(2, 2).unwrap(), vec![0., 65535., 65504., -1.]).unwrap();
    let output = dir.path().join("counts.exr");
    assert!(
        encoding::write_bayer(
            &output,
            &plane,
            BayerPattern::Rggb,
            Rect::full(plane.size()),
            &ExrSettings::default(),
            &Metadata::new()
        )
        .is_err()
    );
    assert!(!output.exists());
    encoding::write_bayer(
        &output,
        &plane,
        BayerPattern::Rggb,
        Rect::full(plane.size()),
        &ExrSettings {
            sample_type: ExrSampleType::Float,
            compression: ExrCompression::Zip,
            ..Default::default()
        },
        &Metadata::new(),
    )
    .unwrap();
}
