use vkraw_core::{
    backend::CpuBackend,
    color::camera::WhiteBalance,
    develop::{self, CfaMode, DevelopOptions, DevelopedPixels},
    hot_pixels::{self, Settings},
    image::{
        BayerPattern, CfaImage, CfaPattern, Linear, Orientation, Plane, Rect, Size, XTransPattern,
    },
    raw::{CameraMetadata, RawFrame},
};

fn image(
    size: Size,
    pattern: BayerPattern,
    f: impl Fn(usize, usize) -> f32 + Sync,
) -> CfaImage<Linear> {
    CfaImage::new(Plane::from_fn(size, f), pattern).unwrap()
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
                        let filtered = hot_pixels::filter(
                            &input,
                            Rect::full(input.size()),
                            Settings::default(),
                        )
                        .unwrap();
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
fn an_area_repairs_defects_at_its_borders_from_its_own_samples_only() {
    // A dark masked border around a bright active area, as on a sensor whose
    // highlights clip at the frame edge.
    let size = Size::new(19, 16).unwrap();
    let area = Rect {
        x: 3,
        y: 1,
        width: 13,
        height: 12,
    };
    let inside = |x: usize, y: usize| {
        (area.x..area.x + area.width).contains(&x) && (area.y..area.y + area.height).contains(&y)
    };
    let patterns = BayerPattern::ALL
        .map(CfaPattern::from)
        .into_iter()
        .chain(xtrans_phases().map(CfaPattern::from));
    for pattern in patterns {
        for y in area.y..area.y + area.height {
            for x in area.x..area.x + area.width {
                for value in [0.3, 1.] {
                    let flat = |i, j| if inside(i, j) { 0.8 } else { 0. };
                    let plane =
                        Plane::from_fn(
                            size,
                            |i, j| {
                                if (i, j) == (x, y) { value } else { flat(i, j) }
                            },
                        );
                    let input = CfaImage::<Linear>::new(plane, pattern).unwrap();
                    let filtered = hot_pixels::filter(&input, area, Settings::default()).unwrap();
                    assert_eq!(
                        filtered.data(),
                        Plane::from_fn(size, flat).data(),
                        "{pattern:?} {x},{y}: {value}"
                    );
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
                let output =
                    hot_pixels::filter(&input, Rect::full(input.size()), Settings::default())
                        .unwrap();
                assert_eq!(output.get(x, y), 0.3, "{pattern:?} ({x},{y}) green={green}");
                if !green {
                    let unguided = hot_pixels::filter(
                        &input,
                        Rect::full(input.size()),
                        Settings {
                            color_difference: false,
                            ..Settings::default()
                        },
                    )
                    .unwrap();
                    assert_eq!(unguided.get(x, y), 0.1);
                }
            }
        }
    }
}

#[test]
fn threshold_validation_and_passthrough_contracts() {
    assert!(DevelopOptions::default().hot_pixels.is_none());
    assert_eq!(Settings::default().threshold, 0.02);
    for threshold in [-0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(
            Settings {
                threshold,
                ..Settings::default()
            }
            .validate()
            .is_err()
        );
    }
    for (w, h) in [(2, 2), (7, 13), (13, 7)] {
        let input = image(Size::new(w, h).unwrap(), BayerPattern::Gbrg, |x, y| {
            ((x + y * 7) % 5) as f32
        });
        assert_eq!(
            hot_pixels::filter(&input, Rect::full(input.size()), Settings::default())
                .unwrap()
                .data(),
            input.samples()
        );
    }
    let size = Size::new(16, 16).unwrap();
    for value in [-0.01, 0., 0.1, 2.] {
        let input = image(size, BayerPattern::Bggr, |_, _| value);
        assert_eq!(
            hot_pixels::filter(&input, Rect::full(input.size()), Settings::default())
                .unwrap()
                .data(),
            input.samples()
        );
    }
    let input = image(size, BayerPattern::Bggr, |x, y| {
        if (x, y) == (8, 8) { 0.15 } else { 0.1 }
    });
    assert_eq!(
        hot_pixels::filter(
            &input,
            Rect::full(input.size()),
            Settings {
                threshold: 0.1,
                color_difference: true
            }
        )
        .unwrap()
        .get(8, 8),
        0.15
    );
    assert_eq!(
        hot_pixels::filter(&input, Rect::full(input.size()), Settings::default())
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
                lateral_ca: None,
                metadata: CameraMetadata::default(),
                gpu_resident: None,
                trace: Default::default(),
            };
            let options = DevelopOptions {
                cfa: Some(mode),
                hot_pixels: enabled.then(Settings::default),
                white_balance: WhiteBalance::None,
                ..Default::default()
            };
            let result = develop::develop(raw, &options, &CpuBackend).unwrap();
            let DevelopedPixels::Cfa { plane, .. } = result.pixels else {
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
        encoding::ExrSettings,
        highlight::{self, HighlightReconstruction},
        scheduling,
    };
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
        fn scratch_bytes(
            &self,
            i: &CfaImage<Linear>,
            _: Rect,
            c: [f32; 3],
        ) -> anyhow::Result<usize> {
            assert_eq!(i.samples(), self.expected);
            assert_eq!(c, self.clipping);
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(0)
        }
        fn apply_cfa(
            &self,
            i: &mut CfaImage<Linear>,
            _: Rect,
            c: [f32; 3],
            _: [f32; 3],
            _: &vkraw_core::highlight::Solver<'_>,
        ) -> anyhow::Result<Option<Vec<(String, String)>>> {
            assert_eq!(i.samples(), self.expected);
            assert_eq!(c, self.clipping);
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(Some(Vec::new()))
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.dng");
    std::fs::write(&path, dng::fixture_with_size(19, 17)).unwrap();
    let raw = vkraw_core::raw::load(&path).unwrap();
    let filtered = hot_pixels::filter(&raw.mosaic, raw.active_area, Settings::default()).unwrap();
    assert_ne!(filtered.data(), raw.mosaic.samples());
    let reference = CfaImage::new(filtered, raw.mosaic.pattern).unwrap();
    let clipping = highlight::clipping::estimate(&reference, raw.active_area, raw.clipping)
        .unwrap()
        .levels;
    let calls = Arc::new(AtomicUsize::new(0));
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
            input: path.into(),
            output: dir.path().join("test.exr"),
        }],
        &options,
        &ExrSettings::default(),
        &scheduling::ScheduleOptions::default(),
        &vkraw_core::backend::CpuBackend,
    )
    .unwrap();
    assert!(
        report.frames[0].result.is_ok(),
        "{:?}",
        report.frames[0].result
    );
    assert!(calls.load(Ordering::SeqCst) >= 2);
}

const FUJI: &str = "GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG";

fn xtrans_phases() -> impl Iterator<Item = XTransPattern> {
    let fuji = XTransPattern::from_name(FUJI).unwrap();
    (0..36).map(move |i| fuji.shifted(i % 6, i / 6))
}

fn xtrans(
    size: Size,
    pattern: XTransPattern,
    f: impl Fn(usize, usize) -> f32 + Sync,
) -> CfaImage<Linear> {
    CfaImage::new(Plane::from_fn(size, f), pattern).unwrap()
}

#[test]
fn xtrans_hot_and_cold_defects_at_every_site_border_and_phase() {
    for (w, h) in [(6, 6), (13, 12), (12, 13)] {
        let size = Size::new(w, h).unwrap();
        for pattern in xtrans_phases() {
            for y in 0..h {
                for x in 0..w {
                    for value in [0., 1.] {
                        let input =
                            xtrans(
                                size,
                                pattern,
                                |i, j| if (i, j) == (x, y) { value } else { 0.1 },
                            );
                        let filtered = hot_pixels::filter(
                            &input,
                            Rect::full(input.size()),
                            Settings::default(),
                        )
                        .unwrap();
                        assert!(
                            filtered.data().iter().all(|&v| v == 0.1),
                            "{} {x},{y}: {value}",
                            pattern.name()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn xtrans_one_photosite_lines_survive_in_every_direction_and_phase() {
    let size = Size::new(19, 19).unwrap();
    for pattern in xtrans_phases() {
        for (dx, dy) in [(1, 0), (0, 1), (1, 1), (1, -1)] {
            for offset in -6..=6 {
                // the line through (9 + offset, 9) or (9, 9 + offset) along (dx, dy)
                let on = |x: usize, y: usize| {
                    let (x, y) = (x as isize - 9, y as isize - 9);
                    match (dx, dy) {
                        (1, 0) => y == offset,
                        (0, 1) => x == offset,
                        (1, 1) => x - y == offset,
                        _ => x + y == offset,
                    }
                };
                for (line, background) in [(0.5, 0.1), (0.02, 0.3)] {
                    let input = xtrans(
                        size,
                        pattern,
                        |x, y| if on(x, y) { line } else { background },
                    );
                    let output =
                        hot_pixels::filter(&input, Rect::full(input.size()), Settings::default())
                            .unwrap();
                    assert_eq!(
                        output.data(),
                        input.samples(),
                        "{} line ({dx},{dy}) offset {offset}: {line} on {background}",
                        pattern.name()
                    );
                }
            }
        }
    }
}

#[test]
fn xtrans_flat_mosaics_pass_through() {
    let fuji = XTransPattern::from_name(FUJI).unwrap();
    for value in [-0.01, 0., 0.1, 2.] {
        let input = xtrans(Size::new(16, 16).unwrap(), fuji, |_, _| value);
        assert_eq!(
            hot_pixels::filter(&input, Rect::full(input.size()), Settings::default())
                .unwrap()
                .data(),
            input.samples()
        );
    }
}

/// Against fixtures generated by the Python reference through
/// tests/reference/generate_hot_pixels_xtrans.py, not this port: listed sites
/// are the ones the reference changed; every other site must be unchanged.
#[test]
fn xtrans_matches_the_python_reference_in_every_layout() {
    use std::collections::HashMap;
    // (layout, width, height) -> the changed sites (x, y, value)
    type Changed = Vec<(usize, usize, f32)>;
    let mut expected: HashMap<(String, usize, usize), Changed> = HashMap::new();
    for line in include_str!("data/hot-pixels-xtrans.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let cells: Vec<_> = line.split(',').collect();
        let n: Vec<usize> = cells[1..5].iter().map(|s| s.parse().unwrap()).collect();
        expected
            .entry((cells[0].to_string(), n[0], n[1]))
            .or_default()
            .push((n[2], n[3], cells[5].parse().unwrap()));
    }
    let fuji = XTransPattern::from_name(FUJI).unwrap();
    let mut worst = 0f32;
    let mut images = 0;
    for (sx, sy) in [(0, 0), (1, 0), (0, 2), (4, 5), (2, 1)] {
        let pattern = fuji.shifted(sx, sy);
        for (w, h) in [(6, 6), (7, 13), (37, 31), (64, 50)] {
            let input = xtrans(Size::new(w, h).unwrap(), pattern, |x, y| {
                let v = if (7 * x + 11 * y) % 23 == 0 {
                    256
                } else if (5 * x + 3 * y) % 29 == 0 {
                    0
                } else if y == h / 3 {
                    // 0.05 is not a multiple of 1/256; the reference stores it as float32
                    return 0.05;
                } else if x == w / 2 {
                    192
                } else {
                    64 + (3 * x + 5 * y) % 32 + (3 * x * x + 5 * y * y + 7 * x * y) % 13
                };
                v as f32 / 256.
            });
            let output =
                hot_pixels::filter(&input, Rect::full(input.size()), Settings::default()).unwrap();
            let changed = expected.remove(&(pattern.name(), w, h)).unwrap_or_default();
            let mut listed = vec![false; w * h];
            for &(x, y, value) in &changed {
                listed[y * w + x] = true;
                worst = worst.max((output.get(x, y) - value).abs());
                assert!(
                    (output.get(x, y) - value).abs() < 2e-6,
                    "{} {w}x{h} ({x},{y}): {} vs {value}",
                    pattern.name(),
                    output.get(x, y)
                );
            }
            for (i, (&out, &inp)) in output.data().iter().zip(input.samples()).enumerate() {
                assert!(
                    listed[i] || out == inp,
                    "{} {w}x{h} site {i} changed",
                    pattern.name()
                );
            }
            images += 1;
        }
    }
    assert!(
        expected.is_empty(),
        "fixture images not run: {:?}",
        expected.keys()
    );
    assert_eq!(images, 20);
    eprintln!("largest difference from the reference {worst:e}");
}

#[test]
fn disabling_color_difference_removes_cross_plane_dependence() {
    let patterns = BayerPattern::ALL
        .map(CfaPattern::from)
        .into_iter()
        .chain(xtrans_phases().map(CfaPattern::from));
    for pattern in patterns {
        let size = Size::new(24, 24).unwrap();
        let make = |green: f32| {
            CfaImage::<Linear>::new(
                Plane::from_fn(size, |x, y| {
                    if pattern.channel(x, y) == 1 {
                        green
                    } else if (x * 7 + y * 11) % 13 == 0 {
                        0.
                    } else {
                        0.3
                    }
                }),
                pattern,
            )
            .unwrap()
        };
        let a = make(0.);
        let b = make(1.);
        let settings = Settings {
            color_difference: false,
            ..Settings::default()
        };
        let a = hot_pixels::filter(&a, Rect::full(size), settings).unwrap();
        let b = hot_pixels::filter(&b, Rect::full(size), settings).unwrap();
        for y in 0..size.height {
            for x in 0..size.width {
                if pattern.channel(x, y) != 1 {
                    assert_eq!(a.get(x, y), b.get(x, y));
                }
            }
        }
    }
}
