//! Raw bypass and precision, checked against decoded samples and native OpenEXR.
#[path = "../../../tests/support/dng.rs"]
mod dng;
use vkraw_core::{
    backend::{ComputeBackend, DemosaicAlgorithm},
    color::{camera::WhiteBalance, gamut::Gamut, matrix::IDENTITY},
    develop::{self, CfaMode, CropMode, DevelopOptions, DevelopedPixels},
    encoding::{self, ExrCompression, ExrSampleType, ExrSettings, Metadata},
    image::{BayerImage, BayerPattern, Interpolation, Orientation, Plane, Rect, RgbImage, Size},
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
fn cfa_layout_crops_the_oriented_output_to_the_requested_pattern() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("fixture.DNG");
    std::fs::write(&source, dng::fixture()).unwrap();
    for crop in [CropMode::Full, CropMode::ActiveArea] {
        for layout in BayerPattern::ALL {
            let mut raw = raw::load(&source).unwrap();
            let expected = raw.mosaic.samples().to_vec();
            raw.metadata.as_shot_gains = None;
            raw.metadata.tags.clear();
            let options = DevelopOptions {
                cfa: Some(CfaMode::Normalized),
                cfa_layout: Some(layout),
                white_balance: WhiteBalance::None,
                crop,
                ..Default::default()
            };
            let frame = develop::develop(raw, &options, &UnusedBackend).unwrap();
            assert_eq!(frame.metadata["cfa-pattern"], layout.name());
            assert!(frame.metadata["cfa-layout"].starts_with(layout.name()));
            let DevelopedPixels::Bayer { plane, pattern, .. } = frame.pixels else {
                panic!("expected Bayer")
            };
            // Only the crop changes; samples are never resampled.
            assert_eq!(plane.data(), expected);
            let size = Size::new(frame.crop.width, frame.crop.height).unwrap();
            let out = frame.orientation.output_size(size);
            for y in 0..out.height {
                for x in 0..out.width {
                    let (sx, sy) = frame.orientation.source_pixel(x, y, size);
                    assert_eq!(
                        pattern.channel(sx + frame.crop.x, sy + frame.crop.y),
                        layout.channel(x, y)
                    );
                }
            }
        }
    }
}
#[test]
fn bayer_bypasses_color_and_backend_and_follows_output_orientation() {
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
                cfa: Some(CfaMode::Normalized),
                white_balance: WhiteBalance::None,
                crop,
                ..Default::default()
            };
            let frame = develop::develop(raw, &options, &UnusedBackend).unwrap();
            assert_eq!(frame.orientation.0, 6);
            assert_eq!(frame.metadata["source-orientation"], "6");
            let output_pattern = BayerPattern::ALL
                .into_iter()
                .find(|p| p.name() == frame.metadata["cfa-pattern"])
                .unwrap();
            assert!(frame.demosaic_time.is_zero() && frame.color_time.is_zero());
            let DevelopedPixels::Bayer {
                plane,
                pattern,
                matrix,
            } = frame.pixels
            else {
                panic!("expected Bayer")
            };
            assert_eq!(plane.data(), expected);
            for sample_type in [ExrSampleType::Half, ExrSampleType::Float] {
                let settings = ExrSettings {
                    compression: ExrCompression::Piz,
                    sample_type,
                    ..Default::default()
                };
                vkraw_core::scheduling::estimate(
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
                    matrix,
                    frame.crop,
                    frame.orientation,
                    &settings,
                    &frame.metadata,
                    frame.output_gamut.as_ref(),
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
                let crop_size = Size::new(frame.crop.width, frame.crop.height).unwrap();
                let out = frame.orientation.output_size(crop_size);
                assert_eq!(decoded.layer_data.size.x(), out.width);
                for y in 0..out.height {
                    for x in 0..out.width {
                        let (sx, sy) = frame.orientation.source_pixel(x, y, crop_size);
                        let (sx, sy) = (sx + frame.crop.x, sy + frame.crop.y);
                        let v = plane.get(sx, sy);
                        let site = pattern.channel(sx, sy);
                        // The recorded pattern describes the oriented output.
                        assert_eq!(output_pattern.channel(x, y), site);
                        for (slot, channel) in [(2, 0), (1, 1), (0, 2)] {
                            // Channels are stored alphabetically: B, G, R.
                            let got = values[slot][y * out.width + x];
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
                if let Some(python) = std::env::var_os("VKRAW_OPENEXR_PYTHON") {
                    // Request separate channels; the Python reader otherwise
                    // groups this CFA RGB export into a single RGB entry.
                    let status = std::process::Command::new(python).args(["-c", "import OpenEXR,numpy as np,sys; f=OpenEXR.File(sys.argv[1], separate_channels=True); p=f.channels()['G'].pixels; assert p.dtype==np.dtype(sys.argv[2]); assert p.size==int(sys.argv[3])"])
                        .arg(&path).arg(if sample_type == ExrSampleType::Half { "float16" } else { "float32" }).arg(values[0].len().to_string()).status().unwrap();
                    assert!(status.success());
                }
                std::fs::remove_file(path).unwrap();
            }
        }
    }
}
#[test]
fn cfa_mode_three_applies_white_balance() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("fixture.DNG");
    std::fs::write(&source, dng::fixture()).unwrap();
    let raw = raw::load(&source).unwrap();
    let expected = raw.mosaic.samples().to_vec();
    let pattern = raw.mosaic.pattern;
    let size = raw.mosaic.size();
    let gains = [2., 1., 1.5];
    let options = DevelopOptions {
        cfa: Some(CfaMode::WhiteBalanced),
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
fn cfa_clip_normalize_divides_by_the_lowest_estimated_clip_level() {
    let size = Size::new(513, 511).unwrap();
    let pattern = BayerPattern::Grbg;
    let levels = [1.3f32, 1.18, 1.08];
    let sample = |x: usize, y: usize| {
        let ramp = 0.15 + 1.9 * x as f32 / 512. + 0.3 * y as f32 / 510.;
        let n = (x as u32).wrapping_mul(1664525) ^ (y as u32).wrapping_mul(1013904223);
        ramp.min(levels[pattern.channel(x, y)]) + 0.001 * (((n >> 8) % 17) as f32 / 16. - 0.5)
    };
    let frame = || raw::RawFrame {
        mosaic: BayerImage::new(Plane::from_fn(size, sample), pattern).unwrap(),
        crop: Rect::full(size),
        active_area: Rect::full(size),
        orientation: Orientation(1),
        clipping: [1.; 3],
        white_level: 1.,
        metadata: raw::CameraMetadata::default(),
    };
    let gains = [2., 1., 1.5];
    for (mode, white_balance) in [
        (CfaMode::Normalized, WhiteBalance::None),
        (CfaMode::WhiteBalanced, WhiteBalance::Gains(gains)),
    ] {
        let options = DevelopOptions {
            cfa: Some(mode),
            cfa_clip_normalize: true,
            white_balance,
            crop: CropMode::Full,
            ..Default::default()
        };
        let frame = develop::develop(frame(), &options, &UnusedBackend).unwrap();
        assert_eq!(
            frame.metadata["highlight-clipping-source"],
            "plateau plateau plateau"
        );
        let divisor: f32 = frame.metadata["cfa-clip-normalization"]
            .strip_prefix("divided by estimated clip level ")
            .unwrap()
            .parse()
            .unwrap();
        assert!((divisor - 1.08).abs() < 0.001, "{divisor}");
        let DevelopedPixels::Bayer { plane, .. } = frame.pixels else {
            panic!("expected Bayer")
        };
        for y in 0..size.height {
            for x in 0..size.width {
                let c = pattern.channel(x, y);
                let gain = if mode == CfaMode::Normalized {
                    1.
                } else {
                    gains[c] as f32
                };
                assert_eq!(plane.get(x, y), sample(x, y) * (gain / divisor));
            }
        }
    }
    let options = DevelopOptions {
        cfa: Some(CfaMode::Raw),
        cfa_clip_normalize: true,
        white_balance: WhiteBalance::None,
        ..Default::default()
    };
    assert!(develop::develop(frame(), &options, &UnusedBackend).is_err());
    let options = DevelopOptions {
        cfa: Some(CfaMode::Normalized),
        white_balance: WhiteBalance::None,
        crop: CropMode::Full,
        ..Default::default()
    };
    let frame = develop::develop(frame(), &options, &UnusedBackend).unwrap();
    assert_eq!(frame.metadata["cfa-clip-normalization"], "off");
    assert!(!frame.metadata.contains_key("highlight-clipping"));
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
            IDENTITY,
            Rect::full(plane.size()),
            Orientation(1),
            &ExrSettings::default(),
            &Metadata::new(),
            None
        )
        .is_err()
    );
    assert!(!output.exists());
    encoding::write_bayer(
        &output,
        &plane,
        BayerPattern::Rggb,
        IDENTITY,
        Rect::full(plane.size()),
        Orientation(1),
        &ExrSettings {
            sample_type: ExrSampleType::Float,
            compression: ExrCompression::Zip,
            ..Default::default()
        },
        &Metadata::new(),
        None,
    )
    .unwrap();
}
#[test]
fn cfa_mode_one_scales_raw_values_by_white_level_and_mode_four_applies_the_gamut_matrix() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("fixture.DNG");
    std::fs::write(&source, dng::fixture()).unwrap();
    let normalized = raw::load(&source).unwrap();
    let raw_frame = raw::load_with(&source, false).unwrap();
    let (scale, black) = {
        // Raw and normalized samples are related by one affine map per frame.
        let (a, b) = (raw_frame.mosaic.samples(), normalized.mosaic.samples());
        let i = (0..a.len()).find(|&i| b[i] != b[0]).unwrap();
        let scale = (a[i] - a[0]) / (b[i] - b[0]);
        (scale, a[0] - b[0] * scale)
    };
    assert!(
        black != 0. || scale != 1.,
        "fixture must exercise black/scale"
    );
    for (&r, &n) in raw_frame
        .mosaic
        .samples()
        .iter()
        .zip(normalized.mosaic.samples())
    {
        assert!((r - (n * scale + black)).abs() < 1e-2 * scale.max(1.));
    }
    // Raw codes are divided by the white level, keeping the black offset.
    let white = raw_frame.white_level;
    assert_eq!(white, 8191.);
    assert!(raw_frame.mosaic.samples().iter().all(|&v| {
        let code = v * white;
        v >= 0. && (code - code.round()).abs() < 1e-3
    }));
    let options = DevelopOptions {
        cfa: Some(CfaMode::Raw),
        crop: CropMode::Full,
        ..Default::default()
    };
    let expected = raw_frame.mosaic.samples().to_vec();
    let frame = develop::develop(raw_frame, &options, &UnusedBackend).unwrap();
    assert_eq!(frame.metadata["bayer"], "raw");
    assert!(frame.metadata["raw-linearization"].contains(&format!("white level {white}")));
    let DevelopedPixels::Bayer { plane, matrix, .. } = frame.pixels else {
        panic!("expected Bayer")
    };
    assert_eq!(plane.data(), expected);
    assert_eq!(matrix, IDENTITY);

    let gamut = Gamut::builtin("egamut2").unwrap();
    let options = DevelopOptions {
        cfa: Some(CfaMode::Gamut),
        crop: CropMode::Full,
        gamut: Some(gamut),
        ..Default::default()
    };
    let frame = develop::develop(normalized, &options, &UnusedBackend).unwrap();
    assert_eq!(frame.metadata["bayer"], "gamut");
    assert_eq!(frame.metadata["output-gamut_name"], "egamut2");
    let DevelopedPixels::Bayer { matrix, .. } = frame.pixels else {
        panic!("expected Bayer")
    };
    assert_ne!(matrix, IDENTITY);
    assert!(frame.output_gamut.is_some());
}
