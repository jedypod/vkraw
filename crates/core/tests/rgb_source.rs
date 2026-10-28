use vkraw_core::{
    color::camera::WhiteBalance,
    develop::{self, CfaMode, DevelopOptions, DevelopedPixels},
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
        metadata: CameraMetadata::default(),
    }
}

#[test]
fn demosaiced_sources_bypass_demosaic_and_highlights_but_keep_color_and_orientation() {
    let options = DevelopOptions {
        white_balance: WhiteBalance::Gains([2., 1., 0.5]),
        ..Default::default()
    };
    let developed = develop::develop_rgb(frame(), &options).unwrap();
    // Every frame names the configured demosaic it skipped, whatever the
    // highlight method.
    assert_eq!(
        developed.warnings,
        [
            "source is stored demosaiced; DMOD demosaic is not applied",
            "source is stored demosaiced; highlight reconstruction (rhi) is disabled",
        ]
    );
    assert_eq!(developed.metadata["highlight"], "bypass");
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
        let developed = develop::develop_rgb(frame(), &options).unwrap();
        assert!(developed.warnings[0].contains("instead of a CFA"));
        let DevelopedPixels::Rgb(rgb) = developed.pixels else {
            panic!("expected RGB");
        };
        assert_eq!(rgb.get(1, 2), [3. / 8., 4. / 8., 5. / 8.]);
    }
}
