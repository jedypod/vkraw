//! Reversible demosaic-only transfers. Dispatch occurs once per buffer.
use crate::{
    backend::Parameter,
    image::{BayerImage, Interpolation, Linear, RgbImage},
};
mod formula;
use anyhow::Result;
use formula::{decode, encode};
use rayon::prelude::*;

pub trait DemosaicTransfer: Send + Sync {
    /// Explicit built-in identity; custom curves retain their CPU implementation.
    fn builtin(&self) -> Option<BuiltinTransfer> {
        None
    }
    fn requirements(&self) -> crate::backend::Requirements {
        crate::backend::Requirements {
            radius: 0,
            local: true,
            scratch_bytes_per_pixel: self.scratch_bytes_per_pixel(),
            patterns: &crate::image::BayerPattern::ALL,
        }
    }
    /// Stable identifier.
    fn name(&self) -> &'static str;
    /// Short presentation name; defaults to the identifier.
    fn label(&self) -> &'static str {
        self.name()
    }
    /// One-sentence summary for choosers and tooltips.
    fn description(&self) -> &'static str {
        ""
    }
    fn revision(&self) -> u32;
    fn parameters(&self) -> &'static [Parameter] {
        &[]
    }
    fn scratch_bytes_per_pixel(&self) -> usize {
        0
    }
    fn forward(&self, samples: &mut [f32]);
    fn inverse(&self, samples: &mut [f32]);
    /// [`Self::inverse`] for one cache-sized chunk, on the calling thread:
    /// the caller is already parallel. Must match [`Self::inverse`].
    fn inverse_chunk(&self, samples: &mut [f32]) {
        self.inverse(samples);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinTransfer {
    Linear,
    Srgb,
}
impl BuiltinTransfer {
    /// GPU program generated from the same float32 scalar expressions as the CPU evaluator.
    /// Identity needs no dispatch.
    pub fn wgsl(self) -> Option<String> {
        match self {
            Self::Linear => None,
            Self::Srgb => Some(formula::srgb_wgsl()),
        }
    }
}

pub struct LinearTransfer;
pub struct SrgbTransfer;
pub static LINEAR: LinearTransfer = LinearTransfer;
pub static SRGB: SrgbTransfer = SrgbTransfer;
pub static REGISTRY: [&dyn DemosaicTransfer; 2] = [&SRGB, &LINEAR];
pub fn lookup(name: &str) -> Result<&'static dyn DemosaicTransfer> {
    REGISTRY
        .iter()
        .copied()
        .find(|curve| curve.name() == name)
        .ok_or_else(|| anyhow::anyhow!("unknown demosaic transfer: {name}"))
}
impl DemosaicTransfer for LinearTransfer {
    fn builtin(&self) -> Option<BuiltinTransfer> {
        Some(BuiltinTransfer::Linear)
    }
    fn name(&self) -> &'static str {
        "linear"
    }
    fn label(&self) -> &'static str {
        "Linear"
    }
    fn description(&self) -> &'static str {
        "Interpolate the scene-linear mosaic directly."
    }
    fn revision(&self) -> u32 {
        1
    }
    fn forward(&self, _: &mut [f32]) {}
    fn inverse(&self, _: &mut [f32]) {}
    fn inverse_chunk(&self, _: &mut [f32]) {}
}
impl DemosaicTransfer for SrgbTransfer {
    fn builtin(&self) -> Option<BuiltinTransfer> {
        Some(BuiltinTransfer::Srgb)
    }
    fn name(&self) -> &'static str {
        "srgb"
    }
    fn label(&self) -> &'static str {
        "Signed sRGB"
    }
    fn description(&self) -> &'static str {
        "Interpolate through a signed, extended sRGB curve, inverted afterwards."
    }
    fn revision(&self) -> u32 {
        1
    }
    fn forward(&self, s: &mut [f32]) {
        s.par_iter_mut().for_each(|v| *v = encode(*v));
    }
    fn inverse(&self, s: &mut [f32]) {
        s.par_iter_mut().for_each(|v| *v = decode(*v));
    }
    fn inverse_chunk(&self, s: &mut [f32]) {
        s.iter_mut().for_each(|v| *v = decode(*v));
    }
}
pub fn encode_bayer(
    mut image: BayerImage<Linear>,
    curve: &dyn DemosaicTransfer,
) -> BayerImage<Interpolation> {
    curve.forward(image.plane.data_mut());
    image.into_domain()
}
pub fn decode_rgb(
    mut image: RgbImage<Interpolation>,
    curve: &dyn DemosaicTransfer,
) -> RgbImage<Linear> {
    for plane in &mut image.planes {
        curve.inverse(plane.data_mut());
    }
    image.into_domain()
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        algorithms::GDWI,
        backend::DemosaicAlgorithm,
        image::{BayerPattern, Plane, Size},
    };
    fn near(a: f32, b: f32) {
        assert!((a - b).abs() <= 1e-6 * b.abs().max(1.), "{a} != {b}");
    }

    #[test]
    fn reference_values_and_boundaries() {
        for (x, y) in [
            (0., 0.),
            (0.0031308, 0.040449936),
            (0.18, 0.46135613),
            (1., 1.),
            (4., 1.8247963),
        ] {
            near(encode(x), y);
            near(encode(-x), -y);
            near(decode(y), x);
        }
        for b in [0.0031308f32, 0.04045] {
            for x in [
                f32::from_bits(b.to_bits() - 1),
                b,
                f32::from_bits(b.to_bits() + 1),
            ] {
                near(decode(encode(x)), x);
                near(encode(decode(x)), x);
            }
        }
        assert!(encode(-0.).is_sign_negative());
    }
    #[test]
    fn monotonic_roundtrips_negative_and_headroom() {
        let mut previous = f32::NEG_INFINITY;
        for i in 0..=100_000 {
            let x = -16. + 32. * i as f32 / 100_000.;
            let y = encode(x);
            assert!(y >= previous);
            previous = y;
            near(decode(y), x);
            near(encode(decode(x)), x);
        }
    }
    #[test]
    fn measured_photosites_survive_both_domains() {
        for pattern in BayerPattern::ALL {
            for curve in [&SRGB as &dyn DemosaicTransfer, &LINEAR] {
                let size = Size::new(13, 17).unwrap();
                let samples: Vec<_> = (0..size.pixels()).map(|i| i as f32 / 31. - 0.1).collect();
                let input =
                    BayerImage::new(Plane::new(size, samples.clone()).unwrap(), pattern).unwrap();
                let encoded = encode_bayer(input, curve);
                let output = decode_rgb(GDWI.run_cpu(&encoded).unwrap(), curve);
                for y in 0..size.height {
                    for x in 0..size.width {
                        near(
                            output.get(x, y)[pattern.channel(x, y)],
                            samples[y * size.width + x],
                        );
                    }
                }
            }
        }
    }
}
