use vkdemosaic_core::{
    color::{
        matrix::{IDENTITY, Matrix},
        processing,
    },
    highlight::{self, HighlightReconstruction},
    image::{Linear, Plane, RgbImage, Size},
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
fn sequential(
    image: &mut RgbImage<Linear>,
    gains: [f32; 3],
    clipping: [f32; 3],
    highlight: &dyn HighlightReconstruction,
    matrix: Matrix,
) -> anyhow::Result<()> {
    image.apply_gains(gains);
    highlight.apply(image, clipping)?;
    image.transform(matrix);
    image.ensure_finite()
}
#[test]
fn fused_builtins_match_materialized_stages_bit_for_bit() {
    for (w, h) in [(1, 1), (3, 5), (257, 193)] {
        for gains in [[1.; 3], [2., 1., 1.5]] {
            for clipping in [[1.; 3], [2., 1., 1.5], [0.4, 1.2, 2.]] {
                for matrix in [
                    IDENTITY,
                    [
                        [1.123456789, -0.2, 0.15],
                        [-0.03, 0.97, 0.06],
                        [0.11, -0.31, 1.21],
                    ],
                ] {
                    for highlight in [
                        &highlight::OFF as &dyn HighlightReconstruction,
                        &highlight::BLEND,
                    ] {
                        let mut expected = image(Size::new(w, h).unwrap());
                        let mut actual =
                            RgbImage::from_planes((*expected.planes()).clone()).unwrap();
                        sequential(&mut expected, gains, clipping, highlight, matrix).unwrap();
                        processing::apply(&mut actual, gains, clipping, highlight, matrix).unwrap();
                        for (a, b) in actual.planes().iter().zip(expected.planes()) {
                            assert!(
                                a.data()
                                    .iter()
                                    .zip(b.data())
                                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                                "{w}x{h} {}",
                                highlight.name()
                            );
                        }
                    }
                }
            }
        }
    }
}
struct WholeImage;
impl HighlightReconstruction for WholeImage {
    fn name(&self) -> &'static str {
        "blend"
    } // Same name must not select the builtin.
    fn apply(&self, image: &mut RgbImage<Linear>, _: [f32; 3]) -> anyhow::Result<()> {
        let mean = image.planes()[0].data().iter().sum::<f32>() / image.size().pixels() as f32;
        image.apply_gains([mean, 1., 1.]);
        Ok(())
    }
}
#[test]
fn custom_image_wide_highlight_keeps_the_sequential_contract() {
    let mut expected = image(Size::new(97, 43).unwrap());
    let mut actual = RgbImage::from_planes((*expected.planes()).clone()).unwrap();
    sequential(
        &mut expected,
        [2., 1., 1.5],
        [2., 1., 1.5],
        &WholeImage,
        IDENTITY,
    )
    .unwrap();
    processing::apply(
        &mut actual,
        [2., 1., 1.5],
        [2., 1., 1.5],
        &WholeImage,
        IDENTITY,
    )
    .unwrap();
    for (a, b) in actual.planes().iter().zip(expected.planes()) {
        assert_eq!(a.data(), b.data());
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
                processing::apply(&mut image, [1.; 3], [1.; 3], &highlight::OFF, IDENTITY).is_err()
            );
        }
    }
    for clipping in [[0., 1., 1.], [-1., 1., 1.], [f32::NAN, 1., 1.]] {
        assert!(
            processing::apply(
                &mut image(size),
                [1.; 3],
                clipping,
                &highlight::BLEND,
                IDENTITY
            )
            .is_err()
        );
    }
}
