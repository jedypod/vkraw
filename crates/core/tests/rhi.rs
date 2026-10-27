use vkraw_core::{
    backend::{ComputeBackend, CpuBackend},
    highlight::{
        HighlightReconstruction, RHI,
        rhi::{Rhi, Settings},
    },
    image::{BayerPattern, CfaImage, Linear, Plane, Rect, Size},
};
/// The CFA stage over the whole mosaic; true when it ran.
trait ApplyFull {
    fn apply_full(
        &self,
        image: &mut CfaImage<Linear>,
        clipping: [f32; 3],
        gains: [f32; 3],
        backend: &dyn ComputeBackend,
    ) -> anyhow::Result<bool>;
}
impl<T: HighlightReconstruction> ApplyFull for T {
    fn apply_full(
        &self,
        image: &mut CfaImage<Linear>,
        clipping: [f32; 3],
        gains: [f32; 3],
        backend: &dyn ComputeBackend,
    ) -> anyhow::Result<bool> {
        let area = Rect::full(image.size());
        Ok(self
            .apply_cfa(image, area, clipping, gains, backend)?
            .is_some())
    }
}
fn image(w: usize, h: usize, pattern: BayerPattern, data: Vec<f32>) -> CfaImage<Linear> {
    CfaImage::new(Plane::new(Size::new(w, h).unwrap(), data).unwrap(), pattern).unwrap()
}
#[test]
fn zero_and_one_iteration_are_finite_previews_and_settings_are_validated() {
    let size = Size::new(63, 51).unwrap();
    let plane = Plane::from_fn(size, |x, y| {
        if (10..53).contains(&x) && (8..43).contains(&y) {
            1.
        } else {
            [0.7, 0.5, 0.3][BayerPattern::Rggb.channel(x, y)]
        }
    });
    let raw = CfaImage::<Linear>::new(plane, BayerPattern::Rggb).unwrap();
    for max_iterations in [0, 1, 8, 32] {
        let mut out = CfaImage::<Linear>::new(
            Plane::new(raw.size(), raw.samples().to_vec()).unwrap(),
            raw.pattern,
        )
        .unwrap();
        let settings = Settings {
            max_iterations,
            tolerance: 0.0001,
            ..Settings::default()
        };
        Rhi { settings }
            .apply_full(&mut out, [1.; 3], [4., 1., 2.], &CpuBackend)
            .unwrap();
        assert!(out.samples().iter().all(|v| v.is_finite()));
        for (a, b) in raw.samples().iter().zip(out.samples()) {
            if *a <= 0.96 {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
    for tolerance in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(
            Settings {
                max_iterations: 8,
                tolerance,
                ..Settings::default()
            }
            .validate()
            .is_err()
        );
    }
}
#[test]
fn no_donors_and_nonpositive_min_remain_exact() {
    for pattern in BayerPattern::ALL {
        let mut all = image(27, 19, pattern, vec![1.; 27 * 19]);
        let before = all.samples().to_vec();
        RHI.apply_full(&mut all, [1.; 3], [1.; 3], &CpuBackend)
            .unwrap();
        assert!(all.samples().iter().all(|v| v.is_finite()));
        // Uniform saturated data is also a uniform observed ratio, so it stays flat.
        assert_eq!(all.samples(), before);
        let plane = Plane::from_fn(Size::new(17, 13).unwrap(), |x, y| {
            match pattern.channel(x, y) {
                0 => 1.,
                1 => -0.1,
                _ => -0.,
            }
        });
        let mut dark = CfaImage::<Linear>::new(plane, pattern).unwrap();
        let bits: Vec<_> = dark.samples().iter().map(|v| v.to_bits()).collect();
        RHI.apply_full(&mut dark, [1.; 3], [1.; 3], &CpuBackend)
            .unwrap();
        assert_eq!(
            bits,
            dark.samples()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }
}
#[test]
fn white_balance_does_not_change_raw_reconstruction_and_channel_clips_are_honored() {
    let pattern = BayerPattern::Grbg;
    let plane = Plane::from_fn(Size::new(41, 29).unwrap(), |x, y| {
        (0.2 + 1.8 * x as f32 / 40.).min(1.) * [1., 0.8, 0.5][pattern.channel(x, y)]
    });
    let mut a = CfaImage::<Linear>::new(plane, pattern).unwrap();
    let mut b = CfaImage::<Linear>::new(
        Plane::new(a.size(), a.samples().to_vec()).unwrap(),
        a.pattern,
    )
    .unwrap();
    RHI.apply_full(&mut a, [1.; 3], [1.; 3], &CpuBackend)
        .unwrap();
    RHI.apply_full(&mut b, [1.; 3], [8., 1., 3.], &CpuBackend)
        .unwrap();
    assert_eq!(a.samples(), b.samples());
    let raw = b.samples().to_vec();
    let clips = [0.8, 1.1, 1.4];
    RHI.apply_full(&mut b, clips, [1.; 3], &CpuBackend).unwrap();
    for (p, &v) in raw.iter().enumerate() {
        if v as f64 <= 0.96 * clips[pattern.channel(p % 41, p / 41)] as f64 {
            assert_eq!(v.to_bits(), b.samples()[p].to_bits());
        }
    }
}

#[test]
fn guidance_threshold_and_donor_minimum_are_validated() {
    let valid = |s: Settings| s.validate().is_ok();
    for guide_sigma in [0., -0.1, f32::NAN, f32::INFINITY] {
        assert!(!valid(Settings {
            guide_sigma,
            ..Default::default()
        }));
    }
    for threshold in [0.49, 1.01, f32::NAN] {
        assert!(!valid(Settings {
            threshold,
            ..Default::default()
        }));
    }
    for donor_minimum in [-0.01, 0.96, f32::NAN] {
        assert!(!valid(Settings {
            donor_minimum,
            ..Default::default()
        }));
    }
    assert!(valid(Settings {
        guide_sigma: 0.5,
        threshold: 0.5,
        donor_minimum: 0.95,
        ..Default::default()
    }));
}

#[test]
fn rejected_boundary_donors_leave_unanchored_regions_unchanged() {
    let input: Vec<_> = (0..17 * 17)
        .map(|i| {
            if (5..12).contains(&(i % 17)) && (5..12).contains(&(i / 17)) {
                1.
            } else {
                0.5
            }
        })
        .collect();
    let mut out = image(17, 17, BayerPattern::Rggb, input.clone());
    Rhi {
        settings: Settings {
            donor_minimum: 0.6,
            dome_peak: 0.,
            ..Settings::DEFAULT
        },
    }
    .apply_full(&mut out, [1.; 3], [1.; 3], &CpuBackend)
    .unwrap();
    assert_eq!(out.samples(), input);
}

#[test]
fn a_lower_threshold_repairs_ratios_that_converge_below_the_clip() {
    // RGGB: green twice red and blue outside; inside, green has compressed
    // toward red and blue without reaching the default threshold.
    let inside = |i: usize| (6..14).contains(&(i % 20)) && (6..14).contains(&(i / 20));
    let green = |i: usize| (i % 20 + i / 20) % 2 == 1;
    let input: Vec<f32> = (0..20 * 20)
        .map(|i| match (inside(i), green(i)) {
            (false, false) => 0.2,
            (false, true) => 0.4,
            (true, false) => 0.85,
            (true, true) => 0.9,
        })
        .collect();
    let run = |threshold| {
        let mut out = image(20, 20, BayerPattern::Rggb, input.clone());
        Rhi {
            settings: Settings {
                threshold,
                dome_peak: 0.,
                ..Settings::DEFAULT
            },
        }
        .apply_full(&mut out, [1.; 3], [1.; 3], &CpuBackend)
        .unwrap();
        out.samples().to_vec()
    };
    assert_eq!(run(0.96), input);
    let out = run(0.8);
    for (i, (&before, &after)) in input.iter().zip(&out).enumerate() {
        assert!(after >= before);
        if before <= 0.8 {
            assert_eq!(before.to_bits(), after.to_bits());
        }
        // Edge MIN sees the dark surround; check the interior.
        let core = (8..12).contains(&(i % 20)) && (8..12).contains(&(i / 20));
        if core && green(i) {
            assert!(after > 1., "{i}: {after}");
        }
    }
}

#[test]
fn only_the_active_area_informs_or_receives_repairs() {
    // A highlight leaving the active area's right edge, beside a saturated
    // strip of non-image photosites (as on Canon CR3): the strip must not
    // join the highlight. Odd offsets exercise the CFA phase mapping.
    let (w, h) = (53, 37);
    let area = Rect {
        x: 3,
        y: 1,
        width: 44,
        height: 33,
    };
    for pattern in BayerPattern::ALL {
        let plane = Plane::from_fn(Size::new(w, h).unwrap(), |x, y| {
            if x >= area.x + area.width {
                return 1.;
            }
            let c = pattern.channel(x, y) as f32;
            let sky = 0.3 + 0.1 * c + 0.01 * ((x * 7 + y * 3) % 5) as f32;
            if x > 30 && (12..24).contains(&y) {
                (sky * 4.).min(1.)
            } else {
                sky
            }
        });
        let full = CfaImage::<Linear>::new(plane, pattern).unwrap();
        let mut within = CfaImage::<Linear>::new(
            Plane::new(full.size(), full.samples().to_vec()).unwrap(),
            pattern,
        )
        .unwrap();
        RHI.apply_cfa(&mut within, area, [1.; 3], [1.; 3], &CpuBackend)
            .unwrap()
            .unwrap();
        let mut cropped = CfaImage::<Linear>::new(
            Plane::from_fn(Size::new(area.width, area.height).unwrap(), |x, y| {
                full.samples()[(area.y + y) * w + area.x + x]
            }),
            pattern.shifted(area.x, area.y),
        )
        .unwrap();
        RHI.apply_full(&mut cropped, [1.; 3], [1.; 3], &CpuBackend)
            .unwrap();
        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                let expected = if (area.x..area.x + area.width).contains(&x)
                    && (area.y..area.y + area.height).contains(&y)
                {
                    cropped.samples()[(y - area.y) * area.width + x - area.x]
                } else {
                    full.samples()[p]
                };
                assert_eq!(
                    within.samples()[p].to_bits(),
                    expected.to_bits(),
                    "{pattern:?} ({x},{y})"
                );
            }
        }
        // The highlight was repaired, and the strip would have changed it.
        assert!(
            within
                .samples()
                .iter()
                .zip(full.samples())
                .any(|(a, b)| a > b)
        );
        let mut unrestricted = CfaImage::<Linear>::new(
            Plane::new(full.size(), full.samples().to_vec()).unwrap(),
            pattern,
        )
        .unwrap();
        RHI.apply_full(&mut unrestricted, [1.; 3], [1.; 3], &CpuBackend)
            .unwrap();
        assert_ne!(unrestricted.samples(), within.samples(), "{pattern:?}");
    }
}

#[test]
fn worker_count_does_not_change_bits() {
    // One large disc, many small discs and a thin diagonal: parallel
    // labelling on every shape.
    let (w, h) = (400, 300);
    let input: Vec<_> = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let disc = |cx: f32, cy: f32, r: f32| (x - cx).powi(2) + (y - cy).powi(2) < r * r;
            let small = disc(
                (x / 20.).floor() * 20. + 10.,
                (y / 20.).floor() * 20. + 10.,
                1. + (x / 20.) % 4.,
            );
            if disc(120., 150., 70.) || (x > 250. && small) || (x - y - 100.).abs() < 1.5 {
                1.2
            } else {
                0.3 + 0.5 * x / w as f32 + 0.1 * (i % 3) as f32
            }
        })
        .collect();
    let run = |threads: usize| {
        let mut out = image(w, h, BayerPattern::Rggb, input.clone());
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                Rhi {
                    settings: Settings {
                        dome_peak: 0.,
                        ..Settings::DEFAULT
                    },
                }
                .apply_full(&mut out, [1.; 3], [1.; 3], &CpuBackend)
                .unwrap()
            });
        out.samples().to_vec()
    };
    let one = run(1);
    assert_ne!(one, input, "repaired nothing");
    assert!(
        one.iter()
            .zip(run(8))
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "worker count changed bits"
    );
}
