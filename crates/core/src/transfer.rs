//! Reversible demosaic-only transfers. Dispatch occurs once per buffer.
use crate::{
    backend::Parameter,
    image::{BayerImage, Interpolation, Linear, RgbImage},
};
mod formula;
use anyhow::Result;
use formula::{decode, decode_f64, encode, encode_f64};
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
    fn name(&self) -> &'static str;
    fn revision(&self) -> u32;
    fn parameters(&self) -> &'static [Parameter] {
        &[]
    }
    fn scratch_bytes_per_pixel(&self) -> usize {
        0
    }
    fn forward(&self, samples: &mut [f32]);
    fn inverse(&self, samples: &mut [f32]);
    fn forward_precision(&self, samples: &mut [f32], _: crate::backend::GpuPrecision) {
        self.forward(samples);
    }
    fn inverse_precision(&self, samples: &mut [f32], _: crate::backend::GpuPrecision) {
        self.inverse(samples);
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinTransfer {
    Linear,
    Srgb,
}
impl BuiltinTransfer {
    /// Convert an interpolation-domain half safeguard to the linear input domain.
    pub fn linear_input_limit(self, limit: f32) -> f32 {
        match self {
            Self::Linear => limit,
            Self::Srgb => decode(limit),
        }
    }

    /// GPU program generated from the same scalar expressions as the CPU evaluator.
    /// Identity needs no dispatch. Storage stays FP32 at either calculation precision.
    pub fn wgsl(self, precision: crate::backend::GpuPrecision) -> Option<String> {
        match self {
            Self::Linear => None,
            Self::Srgb => {
                let source = formula::srgb_wgsl();
                Some(if precision == crate::backend::GpuPrecision::Float64 {
                    source
                        .replace("alias Calc = f32", "alias Calc = f64")
                        .replace(
                            "fn transfer_pow(a:Calc, b:Calc)->Calc { return pow(a,b); }",
                            include_str!("transfer/pow64.wgsl"),
                        )
                } else {
                    source
                })
            }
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
    fn revision(&self) -> u32 {
        1
    }
    fn forward(&self, _: &mut [f32]) {}
    fn inverse(&self, _: &mut [f32]) {}
}
impl DemosaicTransfer for SrgbTransfer {
    fn builtin(&self) -> Option<BuiltinTransfer> {
        Some(BuiltinTransfer::Srgb)
    }
    fn name(&self) -> &'static str {
        "srgb"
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
    fn forward_precision(&self, s: &mut [f32], precision: crate::backend::GpuPrecision) {
        if precision == crate::backend::GpuPrecision::Float64 {
            s.par_iter_mut().for_each(|v| *v = encode_f64(*v));
        } else {
            self.forward(s);
        }
    }
    fn inverse_precision(&self, s: &mut [f32], precision: crate::backend::GpuPrecision) {
        if precision == crate::backend::GpuPrecision::Float64 {
            s.par_iter_mut().for_each(|v| *v = decode_f64(*v));
        } else {
            self.inverse(s);
        }
    }
}
pub fn encode_bayer(
    image: BayerImage<Linear>,
    curve: &dyn DemosaicTransfer,
) -> BayerImage<Interpolation> {
    encode_bayer_precision(image, curve, crate::backend::GpuPrecision::Float32)
}
pub fn encode_bayer_precision(
    mut image: BayerImage<Linear>,
    curve: &dyn DemosaicTransfer,
    precision: crate::backend::GpuPrecision,
) -> BayerImage<Interpolation> {
    curve.forward_precision(image.plane.data_mut(), precision);
    image.into_domain()
}
pub fn decode_rgb(
    image: RgbImage<Interpolation>,
    curve: &dyn DemosaicTransfer,
) -> RgbImage<Linear> {
    decode_rgb_precision(image, curve, crate::backend::GpuPrecision::Float32)
}
pub fn decode_rgb_precision(
    mut image: RgbImage<Interpolation>,
    curve: &dyn DemosaicTransfer,
    precision: crate::backend::GpuPrecision,
) -> RgbImage<Linear> {
    for plane in &mut image.planes {
        curve.inverse_precision(plane.data_mut(), precision);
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
    fn precision_selection_uses_fp32_by_default_and_fp64_only_when_requested() {
        use crate::backend::GpuPrecision;
        let samples: Vec<_> = (0..10001).map(|i| -16. + 32. * i as f32 / 10000.).collect();
        let mut fp32 = samples.clone();
        let mut half = samples.clone();
        let mut fp64 = samples.clone();
        SRGB.forward(&mut fp32);
        SRGB.forward_precision(&mut half, GpuPrecision::Half);
        SRGB.forward_precision(&mut fp64, GpuPrecision::Float64);
        assert_eq!(fp32, half);
        assert!(
            fp32.iter()
                .zip(&fp64)
                .any(|(a, b)| a.to_bits() != b.to_bits())
        );
        for (&actual, &sample) in fp32.iter().zip(&samples) {
            assert_eq!(actual.to_bits(), encode(sample).to_bits());
            near(actual, encode_f64(sample));
        }
        SRGB.inverse(&mut fp32);
        SRGB.inverse_precision(&mut fp64, GpuPrecision::Float64);
        for ((a, b), sample) in fp32.into_iter().zip(fp64).zip(samples) {
            near(a, sample);
            near(b, sample);
        }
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
