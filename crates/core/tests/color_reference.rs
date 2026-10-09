//! Forward-matrix golden computed independently with NumPy from DNG 1.7.1,
//! chapter 6. Noncommuting calibration and analog matrices exercise ordering.
use vkdemosaic_core::{
    color::{
        camera::{self, CameraProfile, WhiteBalance},
        matrix::D65,
    },
    raw::CameraMetadata,
};
#[test]
fn dng_forward_matrix_numpy_reference() {
    let mut meta = CameraMetadata::default();
    for (tag, values) in [
        (50721, vec![1., 0., 0., 0., 1., 0., 0., 0., 1.]),
        (50778, vec![21.]),
        (
            50723,
            vec![1.05, 0.02, -0.01, 0.01, 0.98, 0.03, -0.02, 0.01, 1.03],
        ),
        (50727, vec![1.2, 0.95, 1.1]),
        (
            50964,
            vec![
                0.5,
                0.3,
                0.1642119944211994,
                0.2,
                0.7,
                0.1,
                0.1,
                0.2,
                0.5251882845188288,
            ],
        ),
    ] {
        meta.tags.insert(tag, values);
    }
    let matrix = CameraProfile::from_metadata(&meta)
        .unwrap()
        .camera_to_xyz_d50([2., 1., 1.5], D65)
        .unwrap();
    let expected = [
        [0.5200710583443723, 0.27643748200637874, 0.16770345407044832],
        [0.20611904340085135, 0.702270255215249, 0.09161070138389965],
        [0.10995937435690334, 0.1891560583637151, 0.5260728517982103],
    ];
    for (a, b) in matrix
        .into_iter()
        .flatten()
        .zip(expected.into_iter().flatten())
    {
        assert!((a - b).abs() < 1e-12);
    }
}
#[test]
fn as_shot_neutral_and_white_xy() {
    let mut meta = CameraMetadata {
        as_shot_gains: Some([3., 1., 2.]),
        ..Default::default()
    };
    meta.tags.insert(50728, vec![0.5, 1., 2. / 3.]);
    assert_eq!(
        camera::compile(&meta, &WhiteBalance::AsShot, None)
            .unwrap()
            .0,
        [2., 1., 1.5]
    );
    meta.tags.remove(&50728);
    meta.tags
        .insert(50721, vec![1., 0., 0., 0., 1., 0., 0., 0., 1.]);
    meta.tags.insert(50729, D65.to_vec());
    let actual = camera::compile(&meta, &WhiteBalance::AsShot, None)
        .unwrap()
        .0;
    for (a, b) in actual
        .into_iter()
        .zip([0.329 / 0.3127, 1., 0.329 / (1. - 0.3127 - 0.329)])
    {
        assert!((a as f64 - b).abs() < 1e-6);
    }
}

#[test]
fn custom_matrix_has_standard_primaries() {
    use vkdemosaic_core::color::gamut::Gamut;
    let g = Gamut::builtin("rec2020").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("gamut.toml");
    let matrix: Vec<_> = g.rgb_to_xyz.into_iter().flatten().collect();
    std::fs::write(
        &path,
        format!("name = 'Custom2020'\nwhite_point = [0.3127, 0.329]\nrgb_to_xyz = {matrix:?}\n"),
    )
    .unwrap();
    let custom = Gamut::load(&path).unwrap();
    for (a, b) in custom
        .primaries
        .unwrap()
        .into_iter()
        .flatten()
        .zip(g.primaries.unwrap().into_iter().flatten())
    {
        assert!((a - b).abs() < 1e-12);
    }
    std::fs::write(
        path,
        "name='bad'\nwhite_point=[0.3,0.3]\nrgb_to_xyz=[0,0,0,0,0,0,0,0,0]\n",
    )
    .unwrap();
    assert!(Gamut::load(&dir.path().join("gamut.toml")).is_err());
}
