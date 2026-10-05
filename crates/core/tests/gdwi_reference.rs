//! Reference samples from the supplied demosaic-rs GDWI, in the linear bypass.
use vkdemosaic_core::{
    algorithms::GDWI,
    backend::DemosaicAlgorithm,
    image::{BayerImage, BayerPattern, Plane, Size},
};
#[test]
fn matches_reference_equations() {
    for line in include_str!("data/gdwi-linear.csv").lines() {
        let s: Vec<_> = line.split(',').collect();
        let pattern = BayerPattern::ALL
            .into_iter()
            .find(|p| p.name() == s[0])
            .unwrap();
        let dims: Vec<usize> = s[1..5].iter().map(|s| s.parse().unwrap()).collect();
        let (w, h, x, y) = (dims[0], dims[1], dims[2], dims[3]);
        let size = Size::new(w, h).unwrap();
        let data = (0..w * h)
            .map(|i| ((i * 17 + i / w * 31) % 97) as f32 / 37. - 0.2)
            .collect();
        let image = GDWI
            .run_cpu(&BayerImage::new(Plane::new(size, data).unwrap(), pattern).unwrap())
            .unwrap();
        for (a, b) in image
            .get(x, y)
            .into_iter()
            .zip(s[5..].iter().map(|s| s.parse::<f32>().unwrap()))
        {
            assert!((a - b).abs() < 1e-6 * b.abs().max(1.), "{line}: {a} vs {b}");
        }
    }
}
