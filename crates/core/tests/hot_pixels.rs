use vkraw_core::{
    backend::CpuBackend,
    color::camera::WhiteBalance,
    develop::{self, CfaMode, DevelopOptions, DevelopedPixels},
    hot_pixels::{self, Settings},
    image::{BayerImage, BayerPattern, Linear, Orientation, Plane, Rect, Size},
    raw::{CameraMetadata, RawFrame},
};

fn image(
    size: Size,
    pattern: BayerPattern,
    f: impl Fn(usize, usize) -> f32 + Sync,
) -> BayerImage<Linear> {
    BayerImage::new(Plane::from_fn(size, f), pattern).unwrap()
}

#[test]
fn hot_and_cold_defects_at_every_site_including_all_borders_and_phases() {
    for (w, h) in [(8, 8), (13, 12), (12, 13)] {
        let size = Size::new(w, h).unwrap();
        for pattern in BayerPattern::ALL {
            for y in 0..h {
                for x in 0..w {
                    for value in [0., 1.] {
                        let input =
                            image(
                                size,
                                pattern,
                                |i, j| if (i, j) == (x, y) { value } else { 0.1 },
                            );
                        let filtered = hot_pixels::filter(&input, Settings::default()).unwrap();
                        assert!(
                            filtered.data().iter().all(|&v| v == 0.1),
                            "{pattern:?} {x},{y}: {value}"
                        );
                        assert_eq!(input.samples()[y * w + x], value, "input changed");
                    }
                }
            }
        }
    }
}

#[test]
fn quincunx_green_and_green_supported_rb_features_survive() {
    let size = Size::new(17, 15).unwrap();
    for pattern in BayerPattern::ALL {
        for y in 6..8 {
            for x in 6..8 {
                let green = pattern.channel(x, y) == 1;
                let input = image(size, pattern, |i, j| {
                    let distance = i.abs_diff(x) + j.abs_diff(y);
                    if (i, j) == (x, y) || (green && i.abs_diff(x) == 1 && j.abs_diff(y) == 1) {
                        0.3
                    } else if !green && distance == 1 {
                        1.
                    } else {
                        0.1
                    }
                });
                let output = hot_pixels::filter(&input, Settings::default()).unwrap();
                assert_eq!(output.get(x, y), 0.3, "{pattern:?} ({x},{y}) green={green}");
            }
        }
    }
}

#[test]
fn threshold_validation_and_passthrough_contracts() {
    assert!(DevelopOptions::default().hot_pixels.is_none());
    assert_eq!(Settings::default().threshold, 0.02);
    for threshold in [-0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(Settings { threshold }.validate().is_err());
    }
    for (w, h) in [(2, 2), (7, 13), (13, 7)] {
        let input = image(Size::new(w, h).unwrap(), BayerPattern::Gbrg, |x, y| {
            ((x + y * 7) % 5) as f32
        });
        assert_eq!(
            hot_pixels::filter(&input, Settings::default())
                .unwrap()
                .data(),
            input.samples()
        );
    }
    let size = Size::new(16, 16).unwrap();
    for value in [-0.01, 0., 0.1, 2.] {
        let input = image(size, BayerPattern::Bggr, |_, _| value);
        assert_eq!(
            hot_pixels::filter(&input, Settings::default())
                .unwrap()
                .data(),
            input.samples()
        );
    }
    let input = image(size, BayerPattern::Bggr, |x, y| {
        if (x, y) == (8, 8) { 0.15 } else { 0.1 }
    });
    assert_eq!(
        hot_pixels::filter(&input, Settings { threshold: 0.1 })
            .unwrap()
            .get(8, 8),
        0.15
    );
    assert_eq!(
        hot_pixels::filter(&input, Settings::default())
            .unwrap()
            .get(8, 8),
        0.1
    );
}

#[test]
fn cpu_prepass_fits_decode_budget_and_raw_exports_keep_the_original_budget() {
    use vkraw_core::{encoding::ExrSettings, scheduling};
    let size = Size::new(2048, 1024).unwrap();
    let mut options = DevelopOptions {
        cfa: Some(CfaMode::Normalized),
        ..Default::default()
    };
    let settings = ExrSettings {
        parallel_blocks: Some(1),
        ..Default::default()
    };
    let baseline = scheduling::estimate(size, 100, &options, &settings, &CpuBackend).unwrap();
    options.hot_pixels = Some(Settings::default());
    let filtered = scheduling::estimate(size, 100, &options, &settings, &CpuBackend).unwrap();
    assert_eq!(filtered, baseline);
    assert!(filtered >= size.pixels() * 8);
    options.cfa = Some(CfaMode::Raw);
    let raw = scheduling::estimate(size, 100, &options, &settings, &CpuBackend).unwrap();
    options.hot_pixels = None;
    assert_eq!(
        raw,
        scheduling::estimate(size, 100, &options, &settings, &CpuBackend).unwrap()
    );
}

#[test]
fn normalized_exports_filter_once_raw_exports_and_default_remain_unchanged() {
    let size = Size::new(19, 17).unwrap();
    for mode in [CfaMode::Raw, CfaMode::Normalized, CfaMode::WhiteBalanced] {
        for enabled in [false, true] {
            let input = image(size, BayerPattern::Grbg, |x, y| {
                if (x, y) == (8, 8) { 1. } else { 0.1 }
            });
            let raw = RawFrame {
                mosaic: input,
                crop: Rect::full(size),
                active_area: Rect::full(size),
                source_orientation: Orientation(1),
                applied_orientation: Orientation(1),
                clipping: [1.; 3],
                white_level: 1.,
                metadata: CameraMetadata::default(),
            };
            let options = DevelopOptions {
                cfa: Some(mode),
                hot_pixels: enabled.then(Settings::default),
                white_balance: WhiteBalance::None,
                ..Default::default()
            };
            let result = develop::develop(raw, &options, &CpuBackend).unwrap();
            let DevelopedPixels::Bayer { plane, .. } = result.pixels else {
                panic!("CFA export")
            };
            assert_eq!(
                plane.get(8, 8),
                if enabled && mode != CfaMode::Raw {
                    0.1
                } else {
                    1.
                }
            );
            assert_eq!(
                result.metadata["hot-pixels"] == "off",
                !enabled || mode == CfaMode::Raw
            );
        }
    }
}

#[allow(dead_code)]
#[path = "../../../tests/support/dng.rs"]
mod dng;

#[test]
fn scheduler_filters_once_before_highlight_scratch_measurement_and_processing() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use vkraw_core::{
        backend::{ComputeBackend, DemosaicAlgorithm},
        encoding::ExrSettings,
        highlight::{self, HighlightReconstruction},
        image::{Interpolation, RgbImage},
        scheduling,
    };
    struct Backend(AtomicUsize);
    impl ComputeBackend for Backend {
        fn name(&self) -> &'static str {
            "test"
        }
        fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
            true
        }
        fn working_bytes(&self, s: Size, a: &dyn DemosaicAlgorithm) -> anyhow::Result<usize> {
            CpuBackend.working_bytes(s, a)
        }
        fn try_filter_hot_pixels(
            &self,
            input: &BayerImage<Linear>,
            s: Settings,
        ) -> anyhow::Result<Option<Plane>> {
            assert!(
                rayon::current_thread_index().is_none(),
                "device serialization must wait outside the shared worker pool"
            );
            self.0.fetch_add(1, Ordering::SeqCst);
            hot_pixels::filter(input, s).map(Some)
        }
        fn demosaic(
            &self,
            a: &dyn DemosaicAlgorithm,
            i: &BayerImage<Interpolation>,
        ) -> anyhow::Result<RgbImage<Interpolation>> {
            CpuBackend.demosaic(a, i)
        }
    }
    struct Observe {
        expected: Vec<f32>,
        clipping: [f32; 3],
        calls: Arc<AtomicUsize>,
    }
    impl HighlightReconstruction for Observe {
        fn name(&self) -> &'static str {
            "observe"
        }
        fn measures_scratch(&self) -> bool {
            true
        }
        fn scratch_bytes(&self, i: &BayerImage<Linear>, c: [f32; 3]) -> anyhow::Result<usize> {
            assert_eq!(i.samples(), self.expected);
            assert_eq!(c, self.clipping);
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(0)
        }
        fn apply_bayer(
            &self,
            i: &mut BayerImage<Linear>,
            c: [f32; 3],
            _: [f32; 3],
            _: &dyn ComputeBackend,
        ) -> anyhow::Result<bool> {
            assert_eq!(i.samples(), self.expected);
            assert_eq!(c, self.clipping);
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(true)
        }
        fn apply(&self, _: &mut RgbImage<Linear>, _: [f32; 3]) -> anyhow::Result<()> {
            panic!("Bayer method")
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.dng");
    std::fs::write(&path, dng::fixture_with_size(19, 17)).unwrap();
    let raw = vkraw_core::raw::load(&path).unwrap();
    let filtered = hot_pixels::filter(&raw.mosaic, Settings::default()).unwrap();
    assert_ne!(filtered.data(), raw.mosaic.samples());
    let reference = BayerImage::new(filtered, raw.mosaic.pattern).unwrap();
    let clipping = highlight::clipping::estimate(&reference, raw.active_area, raw.clipping)
        .unwrap()
        .levels;
    let calls = Arc::new(AtomicUsize::new(0));
    let backend = Backend(AtomicUsize::new(0));
    let options = DevelopOptions {
        hot_pixels: Some(Settings::default()),
        white_balance: WhiteBalance::None,
        highlight: Arc::new(Observe {
            expected: reference.samples().to_vec(),
            clipping,
            calls: calls.clone(),
        }),
        ..Default::default()
    };
    let report = scheduling::run(
        &[scheduling::Job {
            input: path,
            output: dir.path().join("test.exr"),
        }],
        &options,
        &ExrSettings::default(),
        &scheduling::ScheduleOptions::default(),
        &backend,
    )
    .unwrap();
    assert!(
        report.frames[0].result.is_ok(),
        "{:?}",
        report.frames[0].result
    );
    assert_eq!(backend.0.load(Ordering::SeqCst), 1);
    assert!(calls.load(Ordering::SeqCst) >= 2);
}
