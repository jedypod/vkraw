//! Lu & Tan (2003), DOI 10.1109/TIP.2003.816004, equations 1–13.
//! Ported from Jed Smith's demosaic-rs dwi.rs; interpolation only (post=0).
//! The sequential median post-process is intentionally excluded: measured
//! photosites survive and both CPU and Vulkan use the same local stages.
use super::gdwi::{AXIAL, chroma, sample};
use crate::{
    backend::{DemosaicAlgorithm, Descriptor, DeviceKernel, DeviceLayout},
    image::{BayerImage, BayerPattern, Interpolation, Plane, RgbImage},
};
use anyhow::Result;
pub struct Dwi;
pub static DWI: Dwi = Dwi;
impl DemosaicAlgorithm for Dwi {
    fn name(&self) -> &'static str {
        "dwi"
    }
    fn label(&self) -> &'static str {
        "DWI"
    }
    fn description(&self) -> &'static str {
        "Directional weighted interpolation: compact and local; a good general default."
    }
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            halo: Some(6),
            scratch_bytes_per_pixel: 8,
            patterns: &BayerPattern::ALL,
            device: Some(DeviceLayout {
                // Bayer, five planes and the RGB readback.
                kernel: DeviceKernel::Dwi,
                bytes_per_pixel: 36,
                fixed_bytes: 16,
                padding: None,
            }),
            downsample: 1,
            linear: false,
        }
    }
    fn run_cpu(&self, input: &BayerImage<Interpolation>) -> Result<RgbImage<Interpolation>> {
        let green = Plane::from_fn(input.size(), |x, y| {
            if input.pattern.channel(x, y) == 1 {
                return input.plane.get(x, y);
            }
            let mut sum = 0.;
            let mut total = 0.;
            for d in AXIAL {
                let p = |i, j| sample(input.plane.window(x, y), d, i, j);
                let estimate = p(-1, 0) + (p(0, 0) - p(-2, 0)) / 2.;
                let gradient = (p(1, 0) - p(-1, 0)).abs()
                    + (p(-1, 0) - p(-3, 0)).abs()
                    + (p(0, 0) - p(-2, 0)).abs()
                    + (p(0, -1) - p(-2, -1)).abs() / 2.
                    + (p(0, 1) - p(-2, 1)).abs() / 2.;
                let weight = 1. / (1. + 255. * gradient);
                sum += weight * estimate;
                total += weight;
            }
            sum / total
        });
        let red = chroma(input, &green, 0);
        let blue = chroma(input, &green, 2);
        RgbImage::from_planes([red, green, blue])
    }
}
