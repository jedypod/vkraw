//! Colour edits shown at once, while their develop runs.
//!
//! White balance and gamut are one matrix `C`, the last linear step of a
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
        matrix::{Matrix, inverse, multiply},
    },
    develop::DevelopOptions,
    raw::CameraMetadata,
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
    /// Output colour back to camera RGB, before white balance.
    undo: Matrix,
}
impl LiveColor {
    /// None for a CFA view, which is not developed colour, and for a colour
    /// transform that cannot be undone.
    pub fn new(camera: CameraMetadata, develop: &DevelopOptions) -> Option<Self> {
        if develop.cfa.is_some() {
            return None;
        }
        let undo = inverse(colour_matrix(&camera, develop).ok()?).ok()?;
        Some(Self { camera, undo })
    }
    /// The matrix from this preview's colour to `develop`'s, when it compiles.
    pub fn correction(&self, develop: &DevelopOptions) -> Option<Correction> {
        let matrix = multiply(colour_matrix(&self.camera, develop).ok()?, self.undo);
        let matrix = matrix.map(|row| row.map(|v| v as f32));
        matrix
            .iter()
            .flatten()
            .all(|v| v.is_finite())
            .then_some(Correction(matrix))
    }
}

/// `PixelColor`'s transform as one matrix: gains first, then the output matrix.
fn colour_matrix(camera: &CameraMetadata, develop: &DevelopOptions) -> Result<Matrix> {
    let color = compile_with_camera(camera, &develop.white_balance, develop.gamut.as_ref())?;
    Ok(color
        .camera_to_output
        .map(|row| std::array::from_fn(|c| row[c] * f64::from(color.gains[c]))))
}
