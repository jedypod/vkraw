//! One image traversal for pointwise WB, highlights, gamut and validation.
use super::matrix::Matrix;
use crate::{
    highlight::{HighlightReconstruction, PixelHighlight},
    image::{Linear, RgbImage},
};
use anyhow::{Result, ensure};
use rayon::prelude::*;

/// The pointwise white balance, highlight and gamut step with the exact f32
/// coefficients `apply` uses, for backends that fuse it into their output
/// stage. Each sample is `matrix * highlight(rgb * gains)`, summed in row
/// order. Device stages fuse only an identity highlight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelColor {
    pub gains: [f32; 3],
    pub matrix: [[f32; 3]; 3],
    pub highlight: PixelHighlight,
}
impl PixelColor {
    pub fn new(gains: [f32; 3], matrix: Matrix) -> Self {
        // Matrix construction, inversion and composition stay FP64. Convert
        // the final coefficients once, exactly as RgbImage::transform does.
        Self {
            gains,
            matrix: matrix.map(|row| row.map(|v| v as f32)),
            highlight: PixelHighlight::IDENTITY,
        }
    }
    pub fn with_highlight(self, highlight: PixelHighlight) -> Self {
        Self { highlight, ..self }
    }
    /// Apply this step to every pixel of `image`, rejecting nonfinite output.
    pub fn apply(&self, image: &mut RgbImage<Linear>) -> Result<()> {
        let Self {
            gains,
            matrix,
            highlight,
        } = *self;
        let [r, g, b] = &mut image.planes;
        r.data_mut()
            .par_chunks_mut(4096)
            .zip(g.data_mut().par_chunks_mut(4096))
            .zip(b.data_mut().par_chunks_mut(4096))
            .try_for_each(|((r, g), b)| -> Result<()> {
                for i in 0..r.len() {
                    // Retain the FP32 gain and highlight materialization boundaries;
                    // folding gains into the matrix would change rounding/order.
                    let rgb = [r[i] * gains[0], g[i] * gains[1], b[i] * gains[2]];
                    let rgb = highlight.apply(rgb);
                    let out =
                        matrix.map(|row| row.into_iter().zip(rgb).map(|(a, b)| a * b).sum::<f32>());
                    ensure!(
                        out.into_iter().all(f32::is_finite),
                        "processing produced nonfinite RGB"
                    );
                    [r[i], g[i], b[i]] = out;
                }
                Ok(())
            })
    }
}

/// Apply the existing WB -> highlight -> gamut sequence. `clipping` contains
/// gain-adjusted sensor clipping levels, as required by highlight reconstruction.
/// Matrix coefficients are constructed in FP64 and rounded once to FP32 here.
pub fn apply(
    image: &mut RgbImage<Linear>,
    gains: [f32; 3],
    clipping: [f32; 3],
    highlight: &dyn HighlightReconstruction,
    matrix: Matrix,
) -> Result<()> {
    let Some(highlight) = highlight.compile_pixel(clipping)? else {
        // Preserve extensibility: a neighborhood/image-wide method still gets
        // the complete white-balanced image and its original apply contract.
        image.apply_gains(gains);
        highlight.apply(image, clipping)?;
        image.transform(matrix);
        return image.ensure_finite();
    };
    PixelColor::new(gains, matrix)
        .with_highlight(highlight)
        .apply(image)
}
