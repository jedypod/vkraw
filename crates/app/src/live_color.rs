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
        camera::compile_with_camera,
        exposure::scale_output,
        matrix::{Matrix, inverse, multiply},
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
}

/// What a developed preview needs to follow later colour edits.
pub struct LiveColor {
    camera: CameraMetadata,
    /// The frame shown, whose clip may have an exposure of its own.
    source: FrameSource,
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
        let undo = inverse(colour_matrix(&camera, &develop.for_frame(&source)).ok()?).ok()?;
        Some(Self {
            camera,
            source,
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
        let matrix = multiply(colour_matrix(&self.camera, &develop).ok()?, self.undo);
        let matrix = matrix.map(|row| row.map(|v| v as f32));
        matrix
            .iter()
            .flatten()
            .all(|v| v.is_finite())
            .then_some(Correction(matrix))
    }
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
}
