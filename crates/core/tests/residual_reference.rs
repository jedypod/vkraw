//! Independent supplied demosaic-rs defaults at revision 00cf31927529735d9f27b23fac46b3bfc892580b.
use std::collections::HashMap;
use vkdemosaic_core::{
    algorithms::{ARI, MHC, RI},
    backend::{ComputeBackend, CpuBackend, DemosaicAlgorithm},
    image::{BayerImage, BayerPattern, Plane, Size},
    transfer::{self, DemosaicTransfer, LINEAR, SRGB},
};
#[test]
fn mhc_matches_independent_reference() {
    let mut images = HashMap::new();
    for line in include_str!("data/mhc-linear.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let cells: Vec<_> = line.split(',').collect();
        let pattern = BayerPattern::ALL
            .into_iter()
            .find(|p| p.name() == cells[0])
            .unwrap();
        let dims: Vec<usize> = cells[1..5].iter().map(|s| s.parse().unwrap()).collect();
        let (w, h, x, y) = (dims[0], dims[1], dims[2], dims[3]);
        let output = images.entry((pattern.name(), w, h)).or_insert_with(|| {
            let size = Size::new(w, h).unwrap();
            MHC.run_cpu(
                &BayerImage::new(
                    Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 63. - 0.3),
                    pattern,
                )
                .unwrap(),
            )
            .unwrap()
        });
        for (actual, expected) in output.get(x, y).into_iter().zip(&cells[5..]) {
            let expected: f32 = expected.parse().unwrap();
            assert!(
                (actual - expected).abs() < 2e-5,
                "{line}: {actual} vs {expected}"
            );
        }
    }
    assert_eq!(images.len(), 12);
}
#[test]
fn ri_matches_independent_reference() {
    let mut images = HashMap::new();
    for line in include_str!("data/ri-linear.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let cells: Vec<_> = line.split(',').collect();
        let pattern = BayerPattern::ALL
            .into_iter()
            .find(|p| p.name() == cells[0])
            .unwrap();
        let dims: Vec<usize> = cells[1..5].iter().map(|s| s.parse().unwrap()).collect();
        let (w, h, x, y) = (dims[0], dims[1], dims[2], dims[3]);
        let output = images.entry((pattern.name(), w, h)).or_insert_with(|| {
            let size = Size::new(w, h).unwrap();
            RI.run_cpu(
                &BayerImage::new(
                    Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 63. - 0.3),
                    pattern,
                )
                .unwrap(),
            )
            .unwrap()
        });
        for (actual, expected) in output.get(x, y).into_iter().zip(&cells[5..]) {
            let expected: f32 = expected.parse().unwrap();
            assert!(
                (actual - expected).abs() < 2e-5,
                "{line}: {actual} vs {expected}"
            );
        }
    }
    assert_eq!(images.len(), 12);
}
#[test]
fn ari_matches_independent_reference() {
    let mut images = HashMap::new();
    for line in include_str!("data/ari-linear.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let cells: Vec<_> = line.split(',').collect();
        let pattern = BayerPattern::ALL
            .into_iter()
            .find(|p| p.name() == cells[0])
            .unwrap();
        let dims: Vec<usize> = cells[1..5].iter().map(|s| s.parse().unwrap()).collect();
        let (w, h, x, y) = (dims[0], dims[1], dims[2], dims[3]);
        let output = images.entry((pattern.name(), w, h)).or_insert_with(|| {
            let size = Size::new(w, h).unwrap();
            ARI.run_cpu(
                &BayerImage::new(
                    Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 63. - 0.3),
                    pattern,
                )
                .unwrap(),
            )
            .unwrap()
        });
        for (actual, expected) in output.get(x, y).into_iter().zip(&cells[5..]) {
            let expected: f32 = expected.parse().unwrap();
            assert!(
                (actual - expected).abs() < 2e-5,
                "{line}: {actual} vs {expected}"
            );
        }
    }
    assert_eq!(images.len(), 12);
}
#[test]
fn new_algorithms_preserve_samples_and_signed_flat_fields() {
    for algo in [&MHC as &dyn DemosaicAlgorithm, &RI, &ARI] {
        for pattern in BayerPattern::ALL {
            for (w, h) in [(2, 2), (3, 5), (33, 29)] {
                for curve in [&LINEAR as &dyn DemosaicTransfer, &SRGB] {
                    let size = Size::new(w, h).unwrap();
                    for kind in 0..3 {
                        let sample = |x, y| match kind {
                            0 => [-0.1, 0.6, 1.3][pattern.channel(x, y)],
                            1 => ((x * 17 + y * 31) % 97) as f32 / 37. - 0.2,
                            _ => 0.5 + ((x * 17 + y * 31) % 7) as f32 * 1e-7,
                        };
                        let input = transfer::encode_bayer(
                            BayerImage::new(Plane::from_fn(size, sample), pattern).unwrap(),
                            curve,
                        );
                        let output =
                            transfer::decode_rgb(CpuBackend.demosaic(algo, &input).unwrap(), curve);
                        output.ensure_finite().unwrap();
                        for y in 0..h {
                            for x in 0..w {
                                let rgb = output.get(x, y);
                                assert!(
                                    (rgb[pattern.channel(x, y)] - sample(x, y)).abs() < 2e-6,
                                    "{} {pattern:?} {w}x{h}",
                                    algo.name()
                                );
                                if kind == 0 {
                                    for (a, b) in rgb.into_iter().zip([-0.1, 0.6, 1.3]) {
                                        assert!(
                                            (a - b).abs() < 2e-4,
                                            "{} {pattern:?} {w}x{h}: {a} vs {b}",
                                            algo.name()
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
