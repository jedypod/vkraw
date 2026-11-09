//! Reversible demosaic-only transfers. Dispatch occurs once per buffer.
use crate::image::{CfaImage, Interpolation, Linear, RgbImage};
mod formula;
use anyhow::Result;
use formula::{decode, encode};
use rayon::prelude::*;

pub trait DemosaicTransfer: Send + Sync {
    /// The built-in curve whose device program matches this transfer; None
    /// keeps the transfer on the CPU.
    fn builtin(&self) -> Option<BuiltinTransfer> {
        None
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
    Log,
}
impl BuiltinTransfer {
    /// GPU program generated from the same float32 scalar expressions as the CPU evaluator.
    /// Identity needs no dispatch.
    pub fn wgsl(self) -> Option<String> {
        match self {
            Self::Linear => None,
            Self::Log => Some(formula::log_wgsl()),
        }
    }
}

pub struct LinearTransfer;
pub struct LogTransfer;
pub static LINEAR: LinearTransfer = LinearTransfer;
pub static LOG: LogTransfer = LogTransfer;
pub static REGISTRY: [&dyn DemosaicTransfer; 2] = [&LOG, &LINEAR];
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
impl DemosaicTransfer for LogTransfer {
    fn builtin(&self) -> Option<BuiltinTransfer> {
        Some(BuiltinTransfer::Log)
    }
    fn name(&self) -> &'static str {
        "log"
    }
    fn label(&self) -> &'static str {
        "Signed log"
    }
    fn description(&self) -> &'static str {
        "Interpolate through a signed log curve with a 0.004 toe, inverted afterwards."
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
    mut image: CfaImage<Linear>,
    curve: &dyn DemosaicTransfer,
) -> CfaImage<Interpolation> {
    // The identity must not touch the samples: a mosaic shared with the
    // decoded-frame cache would be copied whole just to be left alone.
    if curve.builtin() != Some(BuiltinTransfer::Linear) {
        curve.forward(image.plane.data_mut());
    }
    image.into_domain()
}
/// Encode linear `image` to `curve`, as [`encode_bayer`] does a mosaic.
pub fn encode_rgb(
    mut image: RgbImage<Linear>,
    curve: &dyn DemosaicTransfer,
) -> RgbImage<Interpolation> {
    if curve.builtin() != Some(BuiltinTransfer::Linear) {
        for plane in &mut image.planes {
            curve.forward(plane.data_mut());
        }
    }
    image.into_domain()
}
pub fn decode_rgb(
    mut image: RgbImage<Interpolation>,
    curve: &dyn DemosaicTransfer,
) -> RgbImage<Linear> {
    if curve.builtin() != Some(BuiltinTransfer::Linear) {
        for plane in &mut image.planes {
            curve.inverse(plane.data_mut());
        }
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

    /// One float32 ulp of the encoded value is amplified about 8x (log2(251)) by the
    /// decode exponent, so round trips are checked at 4e-6 rather than the 1e-6 of
    /// direct reference values.
    fn near_roundtrip(a: f32, b: f32) {
        assert!((a - b).abs() <= 4e-6 * b.abs().max(1.), "{a} != {b}");
    }

    #[test]
    fn linear_encode_leaves_a_shared_mosaic_uncopied() {
        let size = Size {
            width: 4,
            height: 4,
        };
        let plane = Plane::new(size, vec![0.5; 16]).unwrap();
        let shared = plane.clone();
        let image = CfaImage::new(plane, BayerPattern::ALL[0]).unwrap();
        let encoded = encode_bayer(image, &LINEAR);
        assert!(std::ptr::eq(encoded.plane.data(), shared.data()));
    }

    #[test]
    fn reference_values_and_toe() {
        for (x, y) in [
            (0., 0.),
            (0.004, 0.125_446_22),
            (0.01, 0.226_725_84),
            (0.18, 0.692_909_96),
            (1., 1.),
            (4., 1.250_351),
            (16., 1.501_107_6),
        ] {
            near(encode(x), y);
            near(encode(-x), -y);
            near_roundtrip(decode(y), x);
        }
        for x in [1e-7f32, 0.002, 0.004, 0.006] {
            near_roundtrip(decode(encode(x)), x);
            near_roundtrip(decode(encode(-x)), -x);
        }
        assert!(encode(-0.).is_sign_negative());
        assert!(decode(-0.).is_sign_negative());
    }
    #[test]
    fn monotonic_roundtrips_negative_and_headroom() {
        let mut previous = f32::NEG_INFINITY;
        for i in 0..=100_000 {
            let x = -16. + 32. * i as f32 / 100_000.;
            let y = encode(x);
            assert!(y >= previous);
            previous = y;
            near_roundtrip(decode(y), x);
        }
        // Encoded values beyond ±2 decode past float32 range; the curve is not used there.
        for i in 0..=100_000 {
            let y = -2. + 4. * i as f32 / 100_000.;
            near_roundtrip(encode(decode(y)), y);
        }
    }
    #[test]
    fn measured_photosites_survive_both_domains() {
        for pattern in BayerPattern::ALL {
            for curve in [&LOG as &dyn DemosaicTransfer, &LINEAR] {
                let size = Size::new(13, 17).unwrap();
                let samples: Vec<_> = (0..size.pixels()).map(|i| i as f32 / 31. - 0.1).collect();
                let input =
                    CfaImage::new(Plane::new(size, samples.clone()).unwrap(), pattern).unwrap();
                let encoded = encode_bayer(input, curve);
                let output = decode_rgb(GDWI.run_cpu(&encoded).unwrap(), curve);
                for y in 0..size.height {
                    for x in 0..size.width {
                        near_roundtrip(
                            output.get(x, y)[pattern.channel(x, y)],
                            samples[y * size.width + x],
                        );
                    }
                }
            }
        }
    }
}
