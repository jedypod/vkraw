//! The clip exposure: a scene-linear gain in stops, applied last in linear
//! light, just before the output gamut conversion.
use super::matrix::Matrix;

/// Where a clip's exposure comes from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ClipExposure {
    /// No exposure change.
    #[default]
    Off,
    /// The exposure the source records
    /// ([`crate::raw::CameraMetadata::exposure_ev`]); none gives 0 stops.
    Metadata,
    /// An exposure chosen for this clip, in stops.
    Custom(f64),
}
impl ClipExposure {
    /// The stops a custom exposure may be set to.
    pub const RANGE: std::ops::RangeInclusive<f64> = -6.0..=6.0;
    /// The exposure to apply, in stops, to a source recording `recorded`.
    pub fn stops(self, recorded: Option<f64>) -> f64 {
        match self {
            Self::Off => 0.,
            Self::Metadata => recorded.unwrap_or(0.),
            Self::Custom(ev) => ev,
        }
    }
    /// The name the output metadata gives where the exposure comes from.
    pub fn source(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Metadata => "metadata",
            Self::Custom(_) => "custom",
        }
    }
}
/// `matrix` with its output scaled by `2^stops`. A gain is a scalar, so it
/// commutes with the matrix: scaling the matrix equals scaling the linear
/// RGB before it, with no extra pass. Zero stops leave `matrix` unchanged.
pub fn scale_output(matrix: Matrix, stops: f64) -> Matrix {
    let gain = stops.exp2();
    matrix.map(|row| row.map(|v| v * gain))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::matrix::{IDENTITY, vector};
    #[test]
    fn exposure_comes_from_its_source() {
        assert_eq!(ClipExposure::Off.stops(Some(3.)), 0.);
        assert_eq!(ClipExposure::Metadata.stops(Some(-1.5)), -1.5);
        assert_eq!(ClipExposure::Metadata.stops(None), 0.);
        assert_eq!(ClipExposure::Custom(2.).stops(Some(3.)), 2.);
        assert_eq!(ClipExposure::default(), ClipExposure::Off);
    }
    #[test]
    fn a_stop_doubles_linear_light_after_the_matrix_too() {
        let matrix = [[0.5, 0.25, 0.], [0., 1., 0.], [0.125, 0., 2.]];
        let rgb = [0.2, 0.4, 0.8];
        for stops in [-6., -1., 0., 1., 6.] {
            let scaled = vector(scale_output(matrix, stops), rgb);
            let after = vector(matrix, rgb).map(|v| v * stops.exp2());
            for (a, b) in scaled.into_iter().zip(after) {
                assert!((a - b).abs() <= 1e-12 * b.abs(), "{stops}: {a} {b}");
            }
        }
        assert_eq!(scale_output(IDENTITY, 0.), IDENTITY);
    }
}
