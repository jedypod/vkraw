use vkraw_core::{
    backend::CpuBackend,
    color::camera::WhiteBalance,
    develop::{self, DevelopOptions, DevelopedPixels},
    encoding::ExrSettings,
    highlight::{self, GAINMATCH, OFF},
    image::{BayerPattern, CfaImage, CfaPattern, Orientation, Plane, Rect, Size, XTransPattern},
    raw::{CameraMetadata, RawFrame},
    scheduling,
};

fn frame(size: Size, value: f32) -> RawFrame {
    frame_with(size, value, BayerPattern::Gbrg.into())
}

fn frame_with(size: Size, value: f32, pattern: CfaPattern) -> RawFrame {
    RawFrame {
        mosaic: CfaImage::new(Plane::from_fn(size, |_, _| value), pattern).unwrap(),
        crop: Rect::full(size),
        active_area: Rect::full(size),
        source_orientation: Orientation(1),
        applied_orientation: Orientation(1),
        clipping: [1.; 3],
        white_level: 1.,
        lateral_ca: None,
        metadata: CameraMetadata::default(),
        gpu_resident: None,
        trace: Default::default(),
    }
}

fn centre(highlight: highlight::Method, value: f32) -> ([f32; 3], develop::DevelopedFrame) {
    let size = Size::new(16, 12).unwrap();
    let options = DevelopOptions {
        highlight,
        white_balance: WhiteBalance::Gains([2., 1., 1.5]),
        ..Default::default()
    };
    let developed = develop::develop(frame(size, value), &options, &CpuBackend).unwrap();
    let DevelopedPixels::Rgb(rgb) = &developed.pixels else {
        panic!("expected RGB")
    };
    (rgb.get(8, 6), developed)
}

#[test]
fn gainmatch_neutralizes_clipped_white_before_demosaic() {
    let (off, _) = centre(std::sync::Arc::new(OFF), 1.);
    for (a, b) in off.into_iter().zip([2., 1., 1.5]) {
        assert!((a - b).abs() <= 1e-5, "{off:?}");
    }
    let (repaired, developed) = centre(highlight::lookup("gainmatch").unwrap(), 1.);
    // Clipped white lifts every channel to the lead (red) gain.
    for v in repaired {
        assert!((v - 2.).abs() <= 1e-5, "{repaired:?}");
    }
    assert_eq!(developed.metadata["highlight"], "gainmatch");
    assert_eq!(developed.metadata["highlight-stage"], "linear-bayer");
    assert_eq!(developed.metadata["highlight-luminance-threshold"], "0.4");
    assert_eq!(developed.metadata["highlight-chrominance-threshold"], "0.4");
    // Below the luminance threshold nothing changes.
    let (dark_off, _) = centre(std::sync::Arc::new(OFF), 0.3);
    let (dark, _) = centre(std::sync::Arc::new(GAINMATCH), 0.3);
    assert_eq!(dark, dark_off);
}

#[test]
fn gainmatch_neutralizes_clipped_white_on_xtrans() {
    let size = Size::new(24, 18).unwrap();
    let tile = XTransPattern::from_name("GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG").unwrap();
    let options = DevelopOptions {
        highlight: highlight::lookup("gainmatch").unwrap(),
        white_balance: WhiteBalance::Gains([2., 1., 1.5]),
        ..Default::default()
    };
    let developed =
        develop::develop(frame_with(size, 1., tile.into()), &options, &CpuBackend).unwrap();
    let DevelopedPixels::Rgb(rgb) = &developed.pixels else {
        panic!("expected RGB")
    };
    let repaired = rgb.get(12, 9);
    for v in repaired {
        assert!((v - 2.).abs() <= 1e-4, "{repaired:?}");
    }
    assert_eq!(developed.metadata["highlight"], "gainmatch");
    assert_eq!(developed.metadata["highlight-stage"], "linear-xtrans");
    // Normalization references: the plateau estimator reads Bayer phases.
    assert!(!developed.metadata.contains_key("highlight-clipping"));
    assert!(developed.warnings.is_empty());
}

#[test]
fn scheduler_admits_gainmatch_scratch_within_existing_phases() {
    let size = Size::new(103, 97).unwrap();
    let settings = ExrSettings {
        parallel_blocks: Some(1),
        ..Default::default()
    };
    let mut options = DevelopOptions {
        highlight: std::sync::Arc::new(OFF),
        ..Default::default()
    };
    let baseline = scheduling::estimate(size, 1234, &options, &settings, &CpuBackend).unwrap();
    options.highlight = std::sync::Arc::new(GAINMATCH);
    let gainmatch = scheduling::estimate(size, 1234, &options, &settings, &CpuBackend).unwrap();
    assert_eq!(gainmatch, baseline);
}
