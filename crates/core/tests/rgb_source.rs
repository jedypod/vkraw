use vkraw_core::{
    backend::CpuBackend,
    color::camera::WhiteBalance,
    develop::{self, CfaMode, DevelopOptions, DevelopedPixels},
    highlight,
    image::{Orientation, Plane, Rect, RgbImage, Size},
    raw::{CameraMetadata, RgbFrame},
};

fn frame() -> RgbFrame {
    let size = Size::new(4, 3).unwrap();
    RgbFrame {
        rgb: RgbImage::from_planes(std::array::from_fn(|c| {
            Plane::from_fn(size, |x, y| (c + x + y) as f32 / 8.)
        }))
        .unwrap(),
        crop: Rect::full(size),
        active_area: Rect::full(size),
        source_orientation: Orientation(6),
        applied_orientation: Orientation(6),
        white_level: 1.,
        clipping: None,
        demosaic: String::new(),
        metadata: CameraMetadata::default(),
        trace: Default::default(),
    }
}

#[test]
fn demosaiced_sources_bypass_demosaic_but_keep_highlights_color_and_orientation() {
    let options = DevelopOptions {
        white_balance: WhiteBalance::Gains([2., 1., 0.5]),
        ..Default::default()
    };
    let developed = develop::develop_rgb(frame(), &options, &CpuBackend).unwrap();
    // Every frame names the configured demosaic it skipped; RHI runs on the
    // RGB samples (this frame has no plateau, so it changes nothing).
    assert_eq!(
        developed.warnings,
        ["source is stored demosaiced; DMOD demosaic is not applied"]
    );
    assert_eq!(developed.metadata["highlight"], "rhi");
    assert_eq!(developed.metadata["highlight-stage"], "linear-rgb");
    assert_eq!(developed.applied_orientation.0, 6);
    let DevelopedPixels::Rgb(rgb) = developed.pixels else {
        panic!("expected RGB");
    };
    assert_eq!(rgb.get(3, 2), [1.25, 6. / 8., 7. / 16.]);
}

#[test]
fn cfa_modes_write_the_rgb_samples_with_a_warning() {
    for mode in [CfaMode::Raw, CfaMode::Normalized] {
        let options = DevelopOptions {
            cfa: Some(mode),
            ..Default::default()
        };
        let developed = develop::develop_rgb(frame(), &options, &CpuBackend).unwrap();
        assert!(developed.warnings[0].contains("instead of a CFA"));
        let DevelopedPixels::Rgb(rgb) = developed.pixels else {
            panic!("expected RGB");
        };
        assert_eq!(rgb.get(1, 2), [3. / 8., 4. / 8., 5. / 8.]);
    }
}

/// A dark gradient with a 20x20 block clipped in every channel at `clip`.
fn clipped(clip: [f32; 3]) -> RgbFrame {
    let size = Size::new(64, 48).unwrap();
    let block = |x: usize, y: usize| (20..40).contains(&x) && (10..30).contains(&y);
    RgbFrame {
        rgb: RgbImage::from_planes(std::array::from_fn(|c| {
            Plane::from_fn(size, |x, y| {
                if block(x, y) {
                    clip[c]
                } else {
                    0.05 + 0.2 * clip[c] * (x + y) as f32 / 112.
                }
            })
        }))
        .unwrap(),
        crop: Rect::full(size),
        active_area: Rect::full(size),
        source_orientation: Orientation(1),
        applied_orientation: Orientation(1),
        white_level: 65535.,
        clipping: None,
        demosaic: String::new(),
        metadata: CameraMetadata::default(),
        trace: Default::default(),
    }
}

#[test]
fn gainmatch_neutralizes_the_measured_clip_of_rgb_sources() {
    let options = DevelopOptions {
        white_balance: WhiteBalance::Gains([2., 1., 0.5]),
        highlight: highlight::lookup("gainmatch").unwrap(),
        ..Default::default()
    };
    let source = clipped([0.8, 1.4, 0.8]);
    let shadow = source.rgb.get(2, 2);
    let developed = develop::develop_rgb(source, &options, &CpuBackend).unwrap();
    assert_eq!(
        developed.warnings,
        ["source is stored demosaiced; DMOD demosaic is not applied"]
    );
    assert_eq!(developed.metadata["highlight"], "gainmatch");
    assert_eq!(
        developed.metadata["highlight-clipping"],
        "[Some(0.8), Some(1.4), Some(0.8)]"
    );
    let DevelopedPixels::Rgb(rgb) = developed.pixels else {
        panic!("expected RGB");
    };
    // White balance alone would give (1.6, 1.4, 0.4): the gains' cast.
    for v in rgb.get(30, 20) {
        assert!((v - 1.6).abs() < 1e-5, "{:?}", rgb.get(30, 20));
    }
    // Dark samples are white balanced as recorded.
    assert_eq!(rgb.get(2, 2), [shadow[0] * 2., shadow[1], shadow[2] * 0.5]);
}

#[test]
fn rgb_sources_without_a_plateau_are_left_as_recorded() {
    let options = DevelopOptions {
        highlight: highlight::lookup("gainmatch").unwrap(),
        white_balance: WhiteBalance::Gains([1., 1., 1.]),
        ..Default::default()
    };
    let developed = develop::develop_rgb(frame(), &options, &CpuBackend).unwrap();
    assert_eq!(
        developed.metadata["highlight-clipping"],
        "[None, None, None]"
    );
    let DevelopedPixels::Rgb(rgb) = developed.pixels else {
        panic!("expected RGB");
    };
    assert_eq!(rgb.get(3, 2), [5. / 8., 6. / 8., 7. / 8.]);
}

#[test]
fn rgb_sources_use_the_clips_their_decoder_reports() {
    let options = DevelopOptions {
        white_balance: WhiteBalance::Gains([2., 1., 0.5]),
        highlight: highlight::lookup("gainmatch").unwrap(),
        ..Default::default()
    };
    // The plateau sits at 0.8, 1.4 and 0.8; the decoder says every channel
    // clips at 1.4, so red and blue are unclipped and keep their values.
    let source = RgbFrame {
        clipping: Some([1.4; 3]),
        ..clipped([0.8, 1.4, 0.8])
    };
    let developed = develop::develop_rgb(source, &options, &CpuBackend).unwrap();
    let metadata = &developed.metadata;
    assert_eq!(
        metadata["highlight-clipping"],
        "[Some(1.4), Some(1.4), Some(1.4)]"
    );
    assert_eq!(metadata["highlight-clipping-estimator"], "decoder");
    assert_eq!(metadata["highlight-clipping-source"], "decoder");
    let estimated = develop::develop_rgb(clipped([0.8, 1.4, 0.8]), &options, &CpuBackend).unwrap();
    assert_eq!(estimated.metadata["highlight-clipping-source"], "estimated");
}
