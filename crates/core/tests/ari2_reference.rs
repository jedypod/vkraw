//! Independent adapted MATLAB/IPOL oracle. Regenerate with tests/reference/ari2.py.
use std::collections::HashMap;
use vkdemosaic_core::{
    algorithms::{ARI2, lookup},
    backend::DemosaicAlgorithm,
    image::{BayerImage, BayerPattern, Plane, Size},
};

#[test]
fn ari2_matches_independent_oracle_and_preserves_photosites() {
    let mut images = HashMap::new();
    for line in include_str!("data/ari2-linear.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let fields: Vec<_> = line.split(',').collect();
        let pattern = BayerPattern::ALL
            .into_iter()
            .find(|p| p.name() == fields[0])
            .unwrap();
        let dims: Vec<usize> = fields[1..6].iter().map(|s| s.parse().unwrap()).collect();
        let (w, h, k, x, y) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
        let output = images.entry((pattern.name(), w, h, k)).or_insert_with(|| {
            let input = BayerImage::new(
                Plane::from_fn(Size::new(w, h).unwrap(), |x, y| sample(pattern, k, x, y)),
                pattern,
            )
            .unwrap();
            let output = ARI2.run_cpu(&input).unwrap();
            output.ensure_finite().unwrap();
            for y in 0..h {
                for x in 0..w {
                    assert_eq!(
                        output.get(x, y)[pattern.channel(x, y)],
                        sample(pattern, k, x, y)
                    );
                }
            }
            output
        });
        for (a, b) in output.get(x, y).into_iter().zip(&fields[6..]) {
            let b: f32 = b.parse().unwrap();
            assert!((a - b).abs() <= 2e-5, "{line}: {a} versus {b}");
        }
    }
    assert_eq!(images.len(), 40);
    assert_eq!(lookup("ari2").unwrap().name(), "ari2");
}

fn sample(pattern: BayerPattern, k: usize, x: usize, y: usize) -> f32 {
    match k {
        0 => ((x * 17 + y * 31) % 97) as f32 / 63. - 0.3,
        1 => [-0.1, 0.6, 1.3][pattern.channel(x, y)],
        2 => 0.5 + ((x * 17 + y * 31) % 7) as f32 * 1e-7,
        3 => -0.2 + x as f32 * 0.013 + y as f32 * 0.007,
        4 => {
            if x > y {
                1.4
            } else {
                -0.25
            }
        }
        5 => {
            if (x / 2 + y / 2) % 2 == 1 {
                2.
            } else {
                -0.5
            }
        }
        _ => ((x * 17 + y * 31) % 97) as f32 / 7. - 1.,
    }
}
