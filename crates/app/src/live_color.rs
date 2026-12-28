//! Colour edits shown at once, while their develop runs.
//!
//! White balance, clip exposure and gamut are one matrix `C`, the last linear step of a
//! develop, and the viewer's pyramid is box-filtered in linear light. So the
//! matrix `C_new * inverse(C_applied)` on the displayed samples gives the
//! colour a develop with the new settings would, at every pyramid level, up to
//! rounding. It is exact only when nothing earlier read the white balance; a
//! highlight method that does makes it an approximation until the develop
//! finishes. This only ever affects what the viewer draws.
use anyhow::Result;
use vkraw_core::{
    color::{
        camera::{WhiteBalance, compile_with_camera},
        exposure::scale_output,
        gamut::Gamut,
        matrix::{IDENTITY, Matrix, inverse, multiply},
    },
    develop::DevelopOptions,
    raw::CameraMetadata,
    source::FrameSource,
};

/// A matrix from displayed samples to the colour of newer settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Correction(pub [[f32; 3]; 3]);
impl Correction {
    pub fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        self.0
            .map(|row| row[0] * rgb[0] + row[1] * rgb[1] + row[2] * rgb[2])
    }
    /// Whether every entry matches the identity matrix within float rounding.
    pub fn is_identity(&self) -> bool {
        self.0.iter().zip(IDENTITY.iter()).all(|(r, i)| {
            r.iter()
                .zip(i.iter())
                .all(|(a, b)| (*a - *b as f32).abs() < 1e-6)
        })
    }
}

/// How displayed linear samples map into a preview LUT's shaper gamut.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum LutGamut {
    /// Already in the shaper gamut (or no image yet): no matrix needed.
    #[default]
    Identity,
    /// Multiply displayed linear RGB by this matrix before the shaper curve.
    Matrix(Correction),
    /// The displayed image cannot be converted to the shaper gamut (CFA view,
    /// or a camera without usable colour calibration).
    Unavailable,
}

/// What a developed preview needs to follow later colour edits.
pub struct LiveColor {
    camera: CameraMetadata,
    /// The frame shown, whose clip may have an exposure of its own.
    source: FrameSource,
    /// White balance and clip exposure `undo` inverts, so a gamut-only
    /// transform (such as a preview LUT's shaper) keeps the preview's own
    /// colour while another frame or non-colour edit develops.
    white_balance: WhiteBalance,
    clip_exposure_stops: f64,
    /// Output colour back to camera RGB, before white balance.
    undo: Matrix,
}
impl LiveColor {
    /// None for a CFA view, which is not developed colour, and for a colour
    /// transform that cannot be undone.
    pub fn new(
        camera: CameraMetadata,
        source: FrameSource,
        develop: &DevelopOptions,
    ) -> Option<Self> {
        if develop.cfa.is_some() {
            return None;
        }
        let applied = develop.for_frame(&source);
        let undo = inverse(colour_matrix(&camera, &applied).ok()?).ok()?;
        let clip_exposure_stops = applied.clip_exposure.stops(camera.exposure_ev);
        Some(Self {
            camera,
            source,
            white_balance: applied.white_balance.clone(),
            clip_exposure_stops,
            undo,
        })
    }
    /// The exposure the shown frame's source records, in stops.
    pub fn recorded_exposure(&self) -> Option<f64> {
        self.camera.exposure_ev
    }
    /// The matrix from this preview's colour to `develop`'s, when it compiles.
    pub fn correction(&self, develop: &DevelopOptions) -> Option<Correction> {
        let develop = develop.for_frame(&self.source);
        matrix_to_correction(multiply(
            colour_matrix(&self.camera, &develop).ok()?,
            self.undo,
        ))
    }
    /// The matrix from this preview's colour to `develop`'s colour in `gamut`.
    pub fn correction_in_gamut(
        &self,
        develop: &DevelopOptions,
        gamut: &Gamut,
    ) -> Option<Correction> {
        let mut target = develop.for_frame(&self.source).into_owned();
        target.gamut = Some(gamut.clone());
        matrix_to_correction(multiply(
            colour_matrix(&self.camera, &target).ok()?,
            self.undo,
        ))
    }
    /// The matrix from this preview's colour to `gamut`, keeping the
    /// preview's own white balance and clip exposure.
    pub fn to_gamut(&self, gamut: &Gamut) -> Option<Correction> {
        let color = compile_with_camera(&self.camera, &self.white_balance, Some(gamut)).ok()?;
        let target = scale_output(color.camera_to_output, self.clip_exposure_stops)
            .map(|row| std::array::from_fn(|c| row[c] * f64::from(color.gains[c])));
        matrix_to_correction(multiply(target, self.undo))
    }
}

fn matrix_to_correction(matrix: Matrix) -> Option<Correction> {
    let matrix = matrix.map(|row| row.map(|v| v as f32));
    matrix
        .iter()
        .flatten()
        .all(|v| v.is_finite())
        .then_some(Correction(matrix))
}

/// `PixelColor`'s transform as one matrix: gains first, then the output
/// matrix, which carries the clip exposure.
fn colour_matrix(camera: &CameraMetadata, develop: &DevelopOptions) -> Result<Matrix> {
    let color = compile_with_camera(camera, &develop.white_balance, develop.gamut.as_ref())?;
    let stops = develop.clip_exposure.stops(camera.exposure_ev);
    Ok(scale_output(color.camera_to_output, stops)
        .map(|row| std::array::from_fn(|c| row[c] * f64::from(color.gains[c]))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use vkraw_core::color::{camera::WhiteBalance, exposure::ClipExposure};

    fn develop(clip_exposure: ClipExposure) -> DevelopOptions {
        DevelopOptions {
            white_balance: WhiteBalance::None,
            clip_exposure,
            ..Default::default()
        }
    }
    #[test]
    fn an_exposure_edit_is_a_gain_on_the_displayed_colour() {
        let camera = CameraMetadata {
            exposure_ev: Some(1.),
            ..Default::default()
        };
        let live = LiveColor::new(
            camera,
            FrameSource::still("/clips/a.dng"),
            &develop(ClipExposure::Off),
        )
        .unwrap();
        let rgb = [0.1, 0.2, 0.4];
        for (to, stops) in [
            (ClipExposure::Custom(2.), 2.),
            (ClipExposure::Custom(-1.), -1.),
            (ClipExposure::Metadata, 1.),
            (ClipExposure::Off, 0.),
        ] {
            let correction = live.correction(&develop(to)).unwrap();
            let expected = rgb.map(|v| v * (stops as f32).exp2());
            assert_eq!(correction.apply(rgb), expected, "{to:?}");
        }
    }
    #[test]
    fn a_clip_with_its_own_exposure_is_corrected_from_that_exposure() {
        let camera = CameraMetadata::default();
        let (own, other) = (
            FrameSource::still("/clips/a.dng"),
            FrameSource::still("/clips/b.dng"),
        );
        let mut options = develop(ClipExposure::Off);
        options.clip_exposure_overrides = std::sync::Arc::new([("/clips/a.dng".into(), 1.)].into());
        let rgb = [0.1, 0.2, 0.4];
        // Shown with the override, then the default is edited to 3 stops.
        let target = DevelopOptions {
            clip_exposure: ClipExposure::Custom(3.),
            ..options.clone()
        };
        let live = LiveColor::new(camera.clone(), own, &options).unwrap();
        assert_eq!(live.correction(&target).unwrap().apply(rgb), rgb);
        let live = LiveColor::new(camera, other, &options).unwrap();
        assert_eq!(
            live.correction(&target).unwrap().apply(rgb),
            rgb.map(|v| v * 8.)
        );
    }
    #[test]
    fn to_gamut_maps_exr_and_native_previews_into_a_lut_shaper_gamut() {
        let mut camera = CameraMetadata::default();
        // A valid DNG ColorMatrix1 (D65) so native and builtin gamuts compile.
        camera.tags.insert(
            50721,
            vec![0.67, -0.15, -0.05, -0.45, 1.25, 0.22, -0.09, 0.16, 0.72],
        );
        camera.tags.insert(50778, vec![21.]);
        let source = FrameSource::still("/clips/a.dng");
        let awg4 = Gamut::builtin("awg4").unwrap();
        let egamut2 = Gamut::builtin("egamut2").unwrap();
        let cam_rgb = [0.2f32, 0.35, 0.15];
        let direct = colour_matrix(
            &camera,
            &DevelopOptions {
                white_balance: WhiteBalance::None,
                gamut: Some(awg4.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let expected = direct.map(|r| {
            (r[0] * f64::from(cam_rgb[0])
                + r[1] * f64::from(cam_rgb[1])
                + r[2] * f64::from(cam_rgb[2])) as f32
        });
        for start_gamut in [None, Some(egamut2), Some(awg4.clone())] {
            let options = DevelopOptions {
                white_balance: WhiteBalance::None,
                gamut: start_gamut.clone(),
                ..Default::default()
            };
            let start_m = colour_matrix(&camera, &options).unwrap();
            let displayed = start_m.map(|r| {
                (r[0] * f64::from(cam_rgb[0])
                    + r[1] * f64::from(cam_rgb[1])
                    + r[2] * f64::from(cam_rgb[2])) as f32
            });
            let live = LiveColor::new(camera.clone(), source.clone(), &options).unwrap();
            let to_awg4 = live.to_gamut(&awg4).unwrap();
            if start_gamut.as_ref().is_some_and(|g| g.name == "awg4") {
                assert!(to_awg4.is_identity());
            }
            let mapped = to_awg4.apply(displayed);
            for c in 0..3 {
                assert!(
                    (mapped[c] - expected[c]).abs() < 1e-5,
                    "start={:?} c={c}: got {} expected {}",
                    start_gamut.as_ref().map(|g| &g.name),
                    mapped[c],
                    expected[c]
                );
            }
        }
        // Without a camera color profile, Native cannot convert to a shaper gamut.
        let uncalibrated = LiveColor::new(
            CameraMetadata::default(),
            source,
            &develop(ClipExposure::Off),
        )
        .unwrap();
        assert!(uncalibrated.to_gamut(&awg4).is_none());
    }
}
