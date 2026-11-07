use vkraw_core::{
    backend::CpuBackend,
    color::{camera::WhiteBalance, exposure::ClipExposure},
    develop::{self, CfaMode, DevelopOptions, DevelopedFrame, DevelopedPixels},
    highlight,
    image::{BayerPattern, CfaImage, Orientation, Plane, Rect, RgbImage, Size},
    raw::{CameraMetadata, RawFrame, RgbFrame},
    source::FrameSource,
};

fn rgb_frame(recorded: Option<f64>) -> RgbFrame {
    let size = Size::new(4, 3).unwrap();
    RgbFrame {
        rgb: RgbImage::from_planes(std::array::from_fn(|c| {
            Plane::from_fn(size, |x, y| (c + x + y) as f32 / 8.)
        }))
        .unwrap(),
        crop: Rect::full(size),
        active_area: Rect::full(size),
        source_orientation: Orientation(1),
        applied_orientation: Orientation(1),
        white_level: 1.,
        clipping: None,
        demosaic: String::new(),
        metadata: CameraMetadata {
            exposure_ev: recorded,
            ..Default::default()
        },
        trace: Default::default(),
    }
}
fn bayer_frame(recorded: Option<f64>) -> RawFrame {
    let size = Size::new(16, 12).unwrap();
    RawFrame {
        mosaic: CfaImage::new(Plane::from_fn(size, |_, _| 0.25), BayerPattern::Rggb).unwrap(),
        crop: Rect::full(size),
        active_area: Rect::full(size),
        source_orientation: Orientation(1),
        applied_orientation: Orientation(1),
        clipping: [1.; 3],
        white_level: 1.,
        lateral_ca: None,
        metadata: CameraMetadata {
            exposure_ev: recorded,
            ..Default::default()
        },
        gpu_resident: None,
        trace: Default::default(),
    }
}
fn options(clip_exposure: ClipExposure) -> DevelopOptions {
    DevelopOptions {
        white_balance: WhiteBalance::None,
        highlight: std::sync::Arc::new(highlight::OFF),
        clip_exposure,
        ..Default::default()
    }
}
fn pixel(developed: &DevelopedFrame, x: usize, y: usize) -> [f32; 3] {
    let DevelopedPixels::Rgb(rgb) = &developed.pixels else {
        panic!("expected f32 RGB");
    };
    rgb.get(x, y)
}

#[test]
fn rgb_sources_scale_by_the_exposure_in_stops() {
    let at = |exposure, recorded| {
        develop::develop_rgb(rgb_frame(recorded), &options(exposure), &CpuBackend).unwrap()
    };
    let off = at(ClipExposure::Off, Some(2.));
    let base = pixel(&off, 3, 2);
    for (exposure, recorded, stops) in [
        (ClipExposure::Off, Some(2.), 0.),
        (ClipExposure::Metadata, Some(2.), 2.),
        (ClipExposure::Metadata, Some(-1.), -1.),
        (ClipExposure::Metadata, None, 0.),
        (ClipExposure::Custom(1.), Some(2.), 1.),
        (ClipExposure::Custom(-6.), None, -6.),
    ] {
        let developed = at(exposure, recorded);
        let expected = base.map(|v| v * (stops as f32).exp2());
        assert_eq!(
            pixel(&developed, 3, 2),
            expected,
            "{exposure:?} {recorded:?}"
        );
        assert_eq!(developed.metadata["clip-exposure-ev"], stops.to_string());
        assert_eq!(
            developed.metadata["clip-exposure-source"],
            exposure.source()
        );
    }
}

#[test]
fn bayer_sources_scale_by_the_exposure_in_stops() {
    let at = |exposure, recorded| {
        develop::develop(bayer_frame(recorded), &options(exposure), &CpuBackend).unwrap()
    };
    let base = pixel(&at(ClipExposure::Off, Some(1.5)), 8, 6);
    let metadata = at(ClipExposure::Metadata, Some(1.5));
    assert_eq!(pixel(&metadata, 8, 6), base.map(|v| v * 1.5f32.exp2()));
    assert_eq!(metadata.metadata["clip-exposure-ev"], "1.5");
    assert_eq!(metadata.metadata["clip-exposure-source"], "metadata");
    let custom = at(ClipExposure::Custom(2.), Some(1.5));
    assert_eq!(pixel(&custom, 8, 6), base.map(|v| v * 4.));
    assert_eq!(custom.metadata["clip-exposure-source"], "custom");
}

#[test]
fn cfa_exports_stay_sensor_referred() {
    let exposed = DevelopOptions {
        cfa: Some(CfaMode::Normalized),
        ..options(ClipExposure::Custom(3.))
    };
    let plain = DevelopOptions {
        clip_exposure: ClipExposure::Off,
        ..exposed.clone()
    };
    let (a, b) = (
        develop::develop(bayer_frame(Some(2.)), &exposed, &CpuBackend).unwrap(),
        develop::develop(bayer_frame(Some(2.)), &plain, &CpuBackend).unwrap(),
    );
    let (DevelopedPixels::Cfa { plane: a, .. }, DevelopedPixels::Cfa { plane: b, .. }) =
        (&a.pixels, &b.pixels)
    else {
        panic!("expected a CFA");
    };
    assert_eq!(a.data(), b.data());
    let rgb = develop::develop_rgb(rgb_frame(Some(2.)), &exposed, &CpuBackend).unwrap();
    assert!(!rgb.metadata.contains_key("clip-exposure-ev"));
    assert_eq!(pixel(&rgb, 1, 2), [3. / 8., 4. / 8., 5. / 8.]);
}

#[test]
fn a_clip_with_its_own_exposure_overrides_the_default_for_its_frames_only() {
    let options = DevelopOptions {
        clip_exposure_overrides: std::sync::Arc::new(
            [("/clips/a.braw".into(), 2.)].into_iter().collect(),
        ),
        ..options(ClipExposure::Metadata)
    };
    for index in [0, 7] {
        let own = FrameSource::clip_frame("/clips/a.braw", index);
        assert_eq!(
            options.for_frame(&own).clip_exposure,
            ClipExposure::Custom(2.)
        );
    }
    for other in [
        FrameSource::clip_frame("/clips/b.braw", 0),
        FrameSource::still("/clips/a.braw.dng"),
    ] {
        assert_eq!(
            options.for_frame(&other).clip_exposure,
            ClipExposure::Metadata
        );
    }
    let own = FrameSource::still("/clips/a.braw");
    let developed =
        develop::develop_rgb(rgb_frame(Some(-3.)), &options.for_frame(&own), &CpuBackend).unwrap();
    assert_eq!(developed.metadata["clip-exposure-ev"], "2");
    assert_eq!(developed.metadata["clip-exposure-source"], "custom");
}
