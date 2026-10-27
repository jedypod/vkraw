use vkraw_core::{
    highlight::clipping,
    image::{BayerPattern, CfaImage, Linear, Plane, Rect, Size},
};

fn image(pattern: BayerPattern, sample: impl Fn(usize, usize) -> f32 + Sync) -> CfaImage<Linear> {
    CfaImage::new(
        Plane::from_fn(Size::new(513, 511).unwrap(), sample),
        pattern,
    )
    .unwrap()
}

fn ramp(x: usize, y: usize) -> f32 {
    0.15 + 1.9 * x as f32 / 512. + 0.3 * y as f32 / 510.
}

fn noise(x: usize, y: usize) -> f32 {
    let n = (x as u32).wrapping_mul(1664525) ^ (y as u32).wrapping_mul(1013904223);
    ((n >> 8) % 17) as f32 / 16. - 0.5
}

#[test]
fn detects_independent_plateaus_in_every_bayer_phase_without_modifying_samples() {
    for pattern in BayerPattern::ALL {
        let expected = [1.3, 1.18, 1.08];
        let raw = image(pattern, |x, y| {
            ramp(x, y).min(expected[pattern.channel(x, y)]) + 0.001 * noise(x, y)
        });
        let original = raw.samples().to_vec();
        let result = clipping::estimate(&raw, Rect::full(raw.size()), [1.; 3]).unwrap();
        assert_eq!(result.changed, [true; 3], "{pattern:?}: {result:?}");
        for (a, b) in result.levels.into_iter().zip(expected) {
            assert!((a - b).abs() < 0.001, "{result:?}");
        }
        assert_eq!(raw.samples(), &original);
        assert_eq!(
            clipping::estimate(&raw, Rect::full(raw.size()), [1.; 3])
                .unwrap()
                .levels,
            result.levels
        );
    }
}

#[test]
fn dark_flat_ramp_and_isolated_defects_fall_back_exactly() {
    let cases: [fn(usize, usize) -> f32; 7] = [
        |x, y| 0.02 + 0.002 * noise(x, y),
        |_, _| 0.99,
        |_, _| 1.3,
        ramp,
        // Clipping exactly at the declared level needs no estimate.
        |x, y| ramp(x, y).min(1.),
        |x, y| if x % 8 == 2 && y % 8 == 2 { 1.3 } else { 0.02 },
        |x, y| {
            if x > 256 {
                1.3 + 0.001 * noise(x, y)
            } else {
                0.02
            }
        },
    ];
    for sample in cases {
        let raw = image(BayerPattern::Rggb, sample);
        let result = clipping::estimate(&raw, Rect::full(raw.size()), [1.; 3]).unwrap();
        assert_eq!(result.levels, [1.; 3], "{result:?}");
        assert_eq!(result.changed, [false; 3]);
    }
}

#[test]
fn partial_clipping_does_not_infer_other_channels() {
    let pattern = BayerPattern::Grbg;
    let raw = image(pattern, |x, y| {
        if pattern.channel(x, y) == 0 {
            ramp(x, y).min(1.3)
        } else {
            0.1 * ramp(x, y)
        }
    });
    let result = clipping::estimate(&raw, Rect::full(raw.size()), [1.; 3]).unwrap();
    assert_eq!(result.changed, [true, false, false], "{result:?}");
    assert!((result.levels[0] - 1.3).abs() < 0.001);
    assert_eq!(result.levels[1..], [1., 1.]);
}

#[test]
fn disagreeing_greens_and_lower_plateaus_keep_declared_references() {
    let raw = image(BayerPattern::Rggb, |x, y| {
        let levels = [0.92, 1.3, 1.1, 0.98];
        ramp(x, y).min(levels[(y % 2) * 2 + x % 2])
    });
    let result = clipping::estimate(&raw, Rect::full(raw.size()), [1.; 3]).unwrap();
    assert!(
        result.phases[1].is_some() && result.phases[2].is_some(),
        "{result:?}"
    );
    assert_eq!(result.levels, [1.; 3]);
}

#[test]
fn masked_borders_cannot_supply_evidence() {
    let raw = image(BayerPattern::Bggr, |x, y| {
        if x < 128 || y < 128 {
            ramp(x * 4, y * 4).min(1.3)
        } else {
            0.01
        }
    });
    let active = Rect {
        x: 129,
        y: 129,
        width: 383,
        height: 381,
    };
    let result = clipping::estimate(&raw, active, [1.; 3]).unwrap();
    assert_eq!(result.changed, [false; 3]);
}

#[test]
fn sparse_compression_overshoots_do_not_set_the_reference() {
    let raw = image(BayerPattern::Rggb, |x, y| {
        let value = ramp(x, y).min(1.068);
        if x > 300 && x % 64 == 2 && y % 64 == 2 {
            1.09
        } else {
            value
        }
    });
    let result = clipping::estimate(&raw, Rect::full(raw.size()), [1.; 3]).unwrap();
    assert_eq!(result.changed, [true; 3], "{result:?}");
    for v in result.levels {
        assert!((v - 1.068).abs() < 0.001);
    }
}

#[test]
fn a_supported_higher_plateau_is_not_mistaken_for_compression_overshoot() {
    let raw = image(BayerPattern::Rggb, |x, y| {
        ramp(x, y).min(if y >= 465 { 1.31 } else { 1.3 })
    });
    let result = clipping::estimate(&raw, Rect::full(raw.size()), [1.; 3]).unwrap();
    assert_eq!(result.changed, [false; 3], "{result:?}");
}

#[test]
fn references_remain_in_camera_units_with_nonuniform_fallback() {
    let pattern = BayerPattern::Gbrg;
    let fallback = [0.9, 1.1, 0.8];
    let raw = image(pattern, |x, y| {
        ramp(x, y).min(1.3) * fallback[pattern.channel(x, y)]
    });
    let result = clipping::estimate(&raw, Rect::full(raw.size()), fallback).unwrap();
    assert_eq!(result.changed, [true; 3]);
    for (level, declared) in result.levels.into_iter().zip(fallback) {
        assert!((level - declared * 1.3).abs() < 0.001);
    }
}

#[test]
fn small_raises_and_plateaus_just_above_the_search_floor_are_found() {
    // Canon frames clip 1.6% above their declared level; 1.008 lies a few
    // bins above the search floor, so its shoulder extends under the floor.
    for level in [1.016, 1.008] {
        for pattern in BayerPattern::ALL {
            let raw = image(pattern, |x, y| ramp(x, y).min(level));
            let result = clipping::estimate(&raw, Rect::full(raw.size()), [1.; 3]).unwrap();
            assert_eq!(result.changed, [true; 3], "{level} {pattern:?}: {result:?}");
            for v in result.levels {
                assert!((v - level).abs() < 0.001, "{result:?}");
            }
        }
    }
}
