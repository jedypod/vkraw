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

/// The default options without the post-filter, for tests of the other
/// stages' exact values.
fn unfiltered() -> DevelopOptions {
    let defaults = DevelopOptions::default();
    DevelopOptions {
        algorithm: defaults.algorithm.unfiltered().unwrap().clone(),
        ..defaults
    }
}

#[test]
fn demosaiced_sources_bypass_demosaic_but_keep_highlights_color_and_orientation() {
    let options = DevelopOptions {
        white_balance: WhiteBalance::Gains([2., 1., 0.5]),
        ..unfiltered()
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
        ..unfiltered()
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
        ..unfiltered()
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

/// Green shows soft edges and texture; red and blue show them scaled about
/// the centre, as a lens with lateral CA records them.
fn aberrated(size: Size, red: f32, blue: f32) -> RgbFrame {
    let (cx, cy) = ((size.width - 1) as f32 / 2., (size.height - 1) as f32 / 2.);
    let scene = |x: f32, y: f32| {
        let texture = (x / 7.3).sin() * (y / 5.1).sin();
        let e1 = ((x / 23. + y / 31.).sin() * 6.).tanh();
        let e2 = ((x / 29. - y / 19.).sin() * 6.).tanh();
        0.42 + 0.06 * texture + 0.12 * e1 + 0.12 * e2
    };
    let plane = |scale: f32| {
        Plane::from_fn(size, |x, y| {
            scene(cx + (x as f32 - cx) * scale, cy + (y as f32 - cy) * scale)
        })
    };
    RgbFrame {
        rgb: RgbImage::from_planes([plane(red), plane(1.), plane(blue)]).unwrap(),
        crop: Rect::full(size),
        active_area: Rect::full(size),
        source_orientation: Orientation(1),
        applied_orientation: Orientation(1),
        white_level: 1.,
        clipping: None,
        demosaic: String::new(),
        metadata: CameraMetadata::default(),
        trace: Default::default(),
    }
}
/// RMS difference of `plane` from green away from the frame edge.
fn misalignment(rgb: &RgbImage<vkraw_core::image::Linear>, plane: usize) -> f32 {
    let size = rgb.size();
    let (mut sum, mut n) = (0f64, 0f64);
    for y in (48..size.height - 48).step_by(3) {
        for x in (48..size.width - 48).step_by(3) {
            let [r, g, b] = rgb.get(x, y);
            let c = [r, g, b][plane];
            sum += f64::from(c - g).powi(2);
            n += 1.;
        }
    }
    (sum / n).sqrt() as f32
}

#[test]
fn lateral_ca_is_corrected_on_rgb_sources() {
    let size = Size::new(960, 720).unwrap();
    let options = DevelopOptions {
        white_balance: WhiteBalance::Gains([1., 1., 1.]),
        highlight: highlight::lookup("off").unwrap(),
        lateral_ca: Some(Default::default()),
        ..Default::default()
    };
    let source = aberrated(size, 1.0015, 0.9985);
    let before = [misalignment(&source.rgb, 0), misalignment(&source.rgb, 2)];
    let developed = develop::develop_rgb(source, &options, &CpuBackend).unwrap();
    assert!(developed.metadata["lateral-ca"].starts_with("demosaiced; "));
    assert!(developed.metadata.contains_key("lateral-ca-model"));
    assert!(developed.trace.step("lateral CA").is_some());
    let DevelopedPixels::Rgb(rgb) = developed.pixels else {
        panic!("expected RGB");
    };
    let after = [misalignment(&rgb, 0), misalignment(&rgb, 2)];
    for (before, after) in before.into_iter().zip(after) {
        assert!(after < before / 3., "error {before} became {after}");
    }
    // Off, the metadata says so and the channels are left as they are.
    let off = DevelopOptions {
        lateral_ca: None,
        ..options
    };
    let developed =
        develop::develop_rgb(aberrated(size, 1.0015, 0.9985), &off, &CpuBackend).unwrap();
    assert_eq!(developed.metadata["lateral-ca"], "off");
}

/// The lowpass/sharpen post-filter, on by default, runs on an RGB source
/// too: after highlight reconstruction, in the interpolation transfer, before
/// colour. The metadata records it and the transfer.
#[test]
fn rgb_sources_take_the_post_filter_in_the_interpolation_transfer() {
    let options = DevelopOptions {
        highlight: highlight::lookup("gainmatch").unwrap(),
        white_balance: WhiteBalance::Gains([2., 1., 0.5]),
        ..Default::default()
    };
    let post = options.rgb_post_filter().expect("on by default");
    assert_eq!(post.transfer.name(), "log");
    let source = clipped([0.8, 1.4, 0.8]).rgb;
    let filtered = post.apply(source.clone());
    assert_ne!(filtered.get(20, 10), source.get(20, 10), "edges change");
    let developed = develop::develop_rgb(clipped([0.8, 1.4, 0.8]), &options, &CpuBackend).unwrap();
    // No plateau is reconstructed here: gainmatch scales the clipped block
    // only, which a separate run checks; compare away from it.
    let DevelopedPixels::Rgb(rgb) = developed.pixels else {
        panic!("expected RGB");
    };
    for (x, y) in [(2, 2), (50, 40), (5, 44)] {
        let [r, g, b] = filtered.get(x, y);
        let expected = [r * 2., g, b * 0.5];
        for (a, b) in rgb.get(x, y).into_iter().zip(expected) {
            assert!((a - b).abs() <= 1e-6, "({x}, {y}): {a} against {b}");
        }
    }
    assert_eq!(developed.metadata["post-filter"], post.filter.describe());
    assert_eq!(developed.metadata["demosaic-transfer"], "log");
    // Off, or for a CFA export, the RGB is left alone and so recorded.
    for options in [
        unfiltered(),
        DevelopOptions {
            cfa: Some(CfaMode::Normalized),
            ..Default::default()
        },
    ] {
        let options = DevelopOptions {
            white_balance: WhiteBalance::Gains([1.; 3]),
            ..options
        };
        assert!(options.rgb_post_filter().is_none());
        let developed = develop::develop_rgb(frame(), &options, &CpuBackend).unwrap();
        assert_eq!(developed.metadata["post-filter"], "off");
        assert_eq!(developed.metadata["demosaic-transfer"], "bypass");
    }
}

/// A scheduled develop's backend fails its checkpoints once the develop is
/// cancelled, so a superseded develop of an RGB source stops between its
/// stages instead of filtering and colouring a frame nobody waits for.
#[test]
fn a_cancelled_develop_of_an_rgb_source_stops_at_a_checkpoint() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use vkraw_core::{scheduling::Cancelled, tiling::MemoryLimitedBackend};
    let cancel = AtomicBool::new(false);
    let backend = MemoryLimitedBackend {
        cancel: Some(&cancel),
        ..MemoryLimitedBackend::new(&CpuBackend, usize::MAX)
    };
    let options = DevelopOptions {
        white_balance: WhiteBalance::Gains([2., 1., 0.5]),
        ..Default::default()
    };
    develop::develop_rgb(frame(), &options, &backend).expect("not cancelled");
    cancel.store(true, Ordering::Relaxed);
    let error = develop::develop_rgb(frame(), &options, &backend)
        .err()
        .expect("a cancelled develop fails");
    assert!(error.downcast_ref::<Cancelled>().is_some(), "{error:#}");
}

/// The post-filter of an RGB source asks before its encode, each channel
/// and its decode whether to go on, and stops with the answer's error;
/// left to finish, it filters as `apply` does.
#[test]
fn the_rgb_post_filter_stops_between_its_steps() {
    use std::cell::Cell;
    let post = DevelopOptions::default()
        .rgb_post_filter()
        .expect("on by default");
    let source = frame().rgb;
    let asked = Cell::new(0);
    let whole = post
        .apply_between(source.clone(), &|| {
            asked.set(asked.get() + 1);
            Ok(())
        })
        .unwrap();
    assert_eq!(asked.get(), 5);
    assert_eq!(whole.get(3, 2), post.apply(source.clone()).get(3, 2));
    for stop_at in 1..=5 {
        asked.set(0);
        let stopped = post.apply_between(source.clone(), &|| {
            asked.set(asked.get() + 1);
            anyhow::ensure!(asked.get() < stop_at, "stopped");
            Ok(())
        });
        assert!(stopped.is_err());
        assert_eq!(asked.get(), stop_at, "nothing ran after the stop");
    }
}
