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
// Float32 cannot promise bit-identical trajectories to this float64 reference.
// Keep a tight image-value gate, plus exact constraints on every measured donor.
fn accepted_cpp_reference_all_patterns_edges_and_caps() {
    let mut lines = include_str!("reference/rhi.txt")
        .lines()
        .filter(|s| !s.starts_with('#'));
    let mut largest_error = 0f32;
    while let Some(header) = lines.next() {
        let fields: Vec<_> = header.split_whitespace().collect();
        assert_eq!(fields[0], "case");
        let w: usize = fields[2].parse().unwrap();
        let h: usize = fields[3].parse().unwrap();
        let pattern = [
            BayerPattern::Rggb,
            BayerPattern::Bggr,
            BayerPattern::Grbg,
            BayerPattern::Gbrg,
        ][fields[4].parse::<usize>().unwrap()];
        let mut input = Vec::new();
        let mut expected = Vec::new();
        for _ in 0..w * h {
            let parts: Vec<f32> = lines
                .next()
                .unwrap()
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            input.push(parts[0]);
            expected.push(parts[1]);
        }
        let mut out = image(w, h, pattern, input.clone());
        assert!(
            Rhi {
                // The frozen reference is the original model: global start,
                // no exact regions, no dome.
                settings: Settings {
                    edge_floor: 0.02,
                    ..Settings::ORIGINAL
                }
            }
            .apply_full(&mut out, [1.; 3], [1.; 3], &CpuBackend)
            .unwrap()
        );
        for (p, (&v, &e)) in out.samples().iter().zip(&expected).enumerate() {
            // The frozen reference predates the lower bound, which applies after the blend.
            let e = e.max(input[p]);
            assert!(
                v >= input[p],
                "{} p={p} lowered {} -> {v}",
                fields[1],
                input[p]
            );
            largest_error = largest_error.max((v - e).abs() / e.abs().max(1.));
            assert!(
                (v - e).abs() < 1e-4 * e.abs().max(1.),
                "{} p={p} rust={v} cpp={e}",
                fields[1]
            );
            if input[p] <= 0.96 {
                assert_eq!(v.to_bits(), input[p].to_bits());
            }
        }
    }
    eprintln!(
        "Float32 versus frozen float64 reference: maximum normalized error {largest_error:e}"
    );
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
fn edge_floor_is_positive_and_configurable() {
    for edge_floor in [0., -0.01, 1.01, f32::NAN, f32::INFINITY] {
        assert!(
            Settings {
                edge_floor,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
    }
    for edge_floor in [0.001, 0.01, 0.02, 1.] {
        assert!(
            Settings {
                edge_floor,
                ..Default::default()
            }
            .validate()
            .is_ok()
        );
    }
    assert_eq!(Settings::default().edge_floor, 0.01);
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
