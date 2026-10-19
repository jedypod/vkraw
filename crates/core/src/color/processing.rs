//! One image traversal for pointwise WB, gamut and validation.
use super::matrix::Matrix;
use crate::{
    highlight::HighlightReconstruction,
    image::{Interpolation, Linear, Plane, RgbImage},
    transfer::DemosaicTransfer,
};
use anyhow::{Result, ensure};
use rayon::prelude::*;

/// The pointwise white balance and gamut step with the exact f32
/// coefficients `apply` uses, for backends that fuse it into their output
/// stage. Each sample is `matrix * (rgb * gains)`, summed in row order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelColor {
    pub gains: [f32; 3],
    pub matrix: [[f32; 3]; 3],
}
impl PixelColor {
    pub fn new(gains: [f32; 3], matrix: Matrix) -> Self {
        // Matrix construction, inversion and composition stay FP64. Convert
        // the final coefficients once, exactly as RgbImage::transform does.
        Self {
            gains,
            matrix: matrix.map(|row| row.map(|v| v as f32)),
        }
    }
    /// Apply this step to every pixel of `image`, rejecting nonfinite output.
    pub fn apply(&self, image: &mut RgbImage<Linear>) -> Result<()> {
        self.sweep(&mut image.planes, |_| {})
    }
    /// Invert the demosaic transfer and apply this step in one traversal:
    /// each chunk is decoded while it is still in cache. Samples equal
    /// [`crate::transfer::decode_rgb`] followed by [`Self::apply`].
    pub fn apply_encoded(
        &self,
        mut image: RgbImage<Interpolation>,
        curve: &dyn DemosaicTransfer,
    ) -> Result<RgbImage<Linear>> {
        self.sweep(&mut image.planes, |samples| curve.inverse_chunk(samples))?;
        Ok(image.into_domain())
    }
    fn sweep(&self, [r, g, b]: &mut [Plane; 3], decode: impl Fn(&mut [f32]) + Sync) -> Result<()> {
        let Self { gains, matrix } = *self;
        r.data_mut()
            .par_chunks_mut(4096)
            .zip(g.data_mut().par_chunks_mut(4096))
            .zip(b.data_mut().par_chunks_mut(4096))
            .try_for_each(|((r, g), b)| -> Result<()> {
                decode(r);
                decode(g);
                decode(b);
                for i in 0..r.len() {
                    // Retain the FP32 gain materialization boundary; folding
                    // gains into the matrix would change rounding/order.
                    let rgb = [r[i] * gains[0], g[i] * gains[1], b[i] * gains[2]];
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
    if highlight.rgb_identity() {
        return PixelColor::new(gains, matrix).apply(image);
    }
    // Preserve extensibility: an RGB method gets the complete white-balanced
    // image and its original apply contract.
    image.apply_gains(gains);
    highlight.apply(image, clipping)?;
    image.transform(matrix);
    image.ensure_finite()
}
