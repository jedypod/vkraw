use vkraw_core::{
    color::{
        matrix::{IDENTITY, Matrix},
        processing::{self, PixelColor},
    },
    image::{Interpolation, Linear, Plane, RgbImage, Size},
    transfer,
};

fn image(size: Size) -> RgbImage<Linear> {
    RgbImage::from_planes(std::array::from_fn(|c| {
        Plane::from_fn(size, |x, y| {
            let values = [-0., -0.25, 0., 0.94, 0.95, 0.95000005, 1., 1.5, 2., 4.];
            values[(x * 17 + y * 31 + c * 7) % values.len()]
        })
    }))
    .unwrap()
}
/// White balance, then the gamut matrix rounded once to f32, as two
/// materialized passes.
fn sequential(image: &RgbImage<Linear>, gains: [f32; 3], matrix: Matrix) -> RgbImage<Linear> {
    let m = matrix.map(|row| row.map(|v| v as f32));
    let size = image.size();
    let [r, g, b] = image.planes().each_ref().map(|p| p.data());
    let balanced: Vec<[f32; 3]> = (0..size.pixels())
        .map(|i| [r[i] * gains[0], g[i] * gains[1], b[i] * gains[2]])
        .collect();
    RgbImage::from_planes(std::array::from_fn(|c| {
        let data = balanced
            .iter()
            .map(|v| m[c].into_iter().zip(*v).map(|(a, b)| a * b).sum::<f32>())
            .collect();
        Plane::new(size, data).unwrap()
    }))
    .unwrap()
}
#[test]
fn fused_identity_matches_materialized_stages_bit_for_bit() {
    for (w, h) in [(1, 1), (3, 5), (257, 193)] {
        for gains in [[1.; 3], [2., 1., 1.5]] {
            for matrix in [
                IDENTITY,
                [
                    [1.123456789, -0.2, 0.15],
                    [-0.03, 0.97, 0.06],
                    [0.11, -0.31, 1.21],
                ],
            ] {
                let mut actual = image(Size::new(w, h).unwrap());
                let expected = sequential(&actual, gains, matrix);
                PixelColor::new(gains, matrix).apply(&mut actual).unwrap();
                for (a, b) in actual.planes().iter().zip(expected.planes()) {
                    assert!(
                        a.data()
                            .iter()
                            .zip(b.data())
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{w}x{h}"
                    );
                }
            }
        }
    }
}
#[test]
fn parallel_and_fused_validation_reject_nonfinite_in_every_plane() {
    let size = Size::new(257, 193).unwrap();
    for c in 0..3 {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut planes =
                std::array::from_fn(|_| Plane::new(size, vec![0.2; size.pixels()]).unwrap());
            planes[c].data_mut()[size.pixels() - 1] = value;
            let mut image = RgbImage::from_planes(planes).unwrap();
            assert!(image.ensure_finite().is_err());
            assert!(
                PixelColor::new([1.; 3], IDENTITY)
                    .apply(&mut image)
                    .is_err()
            );
        }
    }
}
#[test]
fn fused_inverse_transfer_matches_decode_then_colour_bit_for_bit() {
    let matrix = [
        [1.123456789, -0.2, 0.15],
        [-0.03, 0.97, 0.06],
        [0.11, -0.31, 1.21],
    ];
    let color = processing::PixelColor::new([2., 1., 1.5], matrix);
    // Chunk-sized and odd frames, so chunk tails are covered.
    for (w, h) in [(1, 1), (64, 64), (4099, 3)] {
        for curve in transfer::REGISTRY {
            let size = Size::new(w, h).unwrap();
            let planes = image(size).into_planes();
            let encoded = RgbImage::<Interpolation>::from_planes(planes.clone()).unwrap();
            let mut expected = transfer::decode_rgb(
                RgbImage::<Interpolation>::from_planes(planes).unwrap(),
                curve,
            );
            color.apply(&mut expected).unwrap();
            let actual = color.apply_encoded(encoded, curve).unwrap();
            for (a, b) in actual.planes().iter().zip(expected.planes()) {
                assert!(
                    a.data()
                        .iter()
                        .zip(b.data())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{} {w}x{h}",
                    curve.name()
                );
            }
        }
    }
}
#[test]
fn fused_inverse_transfer_rejects_nonfinite_in_every_plane() {
    let size = Size::new(257, 193).unwrap();
    let color = processing::PixelColor::new([1.; 3], IDENTITY);
    for curve in transfer::REGISTRY {
        for c in 0..3 {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut planes =
                    std::array::from_fn(|_| Plane::new(size, vec![0.2; size.pixels()]).unwrap());
                planes[c].data_mut()[size.pixels() - 1] = value;
                let image = RgbImage::<Interpolation>::from_planes(planes).unwrap();
                assert!(color.apply_encoded(image, curve).is_err());
            }
        }
    }
}
