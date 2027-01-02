//! Parity of the axial CA correction with its numpy prototype
//! (`experiments/proto/axial_ca.py` of the axial-ca workspace), on a 128×128
//! synthetic scene: demosaiced RGB through `correct`, an RGGB mosaic through
//! `correct_mosaic`. The fixtures hold the prototype's input and output.
use vkraw_core::{
    axial_ca::{self, Mode, Settings},
    image::{BayerPattern, CfaImage, Interpolation, Linear, Plane, RgbImage, Size},
    transfer,
};

const N: usize = 128;

fn rows(text: &str) -> Vec<Vec<f32>> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').map(|c| c.trim().parse().unwrap()).collect())
        .collect()
}

fn rgb(text: &str) -> RgbImage<Interpolation> {
    let rows = rows(text);
    assert_eq!(rows.len(), 3 * N);
    let plane = |c: usize| {
        Plane::new(
            Size::new(N, N).unwrap(),
            rows[c * N..(c + 1) * N].iter().flatten().copied().collect(),
        )
        .unwrap()
    };
    RgbImage::from_planes([plane(0), plane(1), plane(2)]).unwrap()
}

fn plane(text: &str) -> Plane {
    let rows = rows(text);
    assert_eq!(rows.len(), N);
    Plane::new(
        Size::new(N, N).unwrap(),
        rows.into_iter().flatten().collect(),
    )
    .unwrap()
}

/// Mean and maximum absolute difference, in the prototype's toe-log stops.
fn compare(got: &[f32], want: &[f32]) -> (f32, f32) {
    let log = |x: f32| x.signum() * (1. + x.abs() * 1024.).log2();
    let (mut sum, mut max) = (0f64, 0f32);
    for (&g, &w) in got.iter().zip(want) {
        let d = (log(g) - log(w)).abs();
        sum += d as f64;
        max = max.max(d);
    }
    ((sum / got.len() as f64) as f32, max)
}

/// The prototype has the edge transfer only.
fn transfer_only() -> Settings {
    Settings {
        mode: Mode::Transfer,
        ..Settings::default()
    }
}

#[test]
fn demosaiced_route_matches_the_prototype() {
    let input = rgb(include_str!("reference/axial_ca_rgb_in.csv"));
    let want = rgb(include_str!("reference/axial_ca_rgb_out.csv"));
    let got = axial_ca::correct(input.clone(), &transfer::LINEAR, None, &transfer_only()).unwrap();
    for c in 0..3 {
        let (mean, max) = compare(got.planes()[c].data(), want.planes()[c].data());
        let (before, _) = compare(input.planes()[c].data(), want.planes()[c].data());
        assert!(
            mean < 0.01 && max < 0.2,
            "channel {c}: mean {mean} max {max} stops from the prototype (uncorrected {before})"
        );
    }
}

#[test]
fn mosaic_route_matches_the_prototype() {
    let input = plane(include_str!("reference/axial_ca_mosaic_in.csv"));
    let want = plane(include_str!("reference/axial_ca_mosaic_out.csv"));
    let mosaic = CfaImage::<Linear>::new(input.clone(), BayerPattern::Rggb).unwrap();
    let got = axial_ca::correct_mosaic(&mosaic, [1.; 3], &transfer_only()).unwrap();
    let (mean, max) = compare(got.data(), want.data());
    let (before, _) = compare(input.data(), want.data());
    assert!(
        mean < 0.01 && max < 0.2,
        "mean {mean} max {max} stops from the prototype (uncorrected {before})"
    );
    // Green sites are untouched.
    for y in 0..N {
        for x in 0..N {
            if (x + y) % 2 == 1 {
                assert_eq!(got.get(x, y), input.get(x, y));
            }
        }
    }
}

#[test]
fn transfer_corrects_a_noiseless_edge_between_flat_regions() {
    let size = Size::new(N, N).unwrap();
    let edge = |x: usize, y: usize, width: f32| {
        let x = x as f32 - 64.;
        let y = y as f32 - 64.;
        0.4 + 0.38 * ((x + 0.31 * y - 0.3) / width).tanh()
    };
    let input = Plane::from_fn(size, |x, y| {
        let green = BayerPattern::Rggb.channel(x, y) == 1;
        edge(x, y, if green { 0.8 } else { 4.5 })
    });
    assert_eq!(axial_ca::green_noise(input.data(), size, 0, 0), 0.);
    let mosaic = CfaImage::<Linear>::new(input.clone(), BayerPattern::Rggb).unwrap();
    let error = |p: &Plane| {
        p.data()
            .iter()
            .enumerate()
            .map(|(i, &v)| (v - edge(i % N, i / N, 0.8)).abs())
            .sum::<f32>()
    };
    for settings in [transfer_only(), Settings::default()] {
        let got = axial_ca::correct_mosaic(&mosaic, [1.; 3], &settings).unwrap();
        assert!(got.data().iter().all(|v| v.is_finite()), "{settings:?}");
        assert!(error(&got) < error(&input));
    }
}

#[test]
fn transfer_preserves_black_with_zero_noise_and_zero_residual() {
    let black = Plane::new(Size::new(32, 32).unwrap(), vec![0.; 32 * 32]).unwrap();
    let input = RgbImage::from_planes([black.clone(), black.clone(), black.clone()]).unwrap();
    let got = axial_ca::correct(input, &transfer::LINEAR, None, &transfer_only()).unwrap();
    for p in got.planes() {
        assert!(p.data().iter().all(|&v| v == 0.));
    }
}
