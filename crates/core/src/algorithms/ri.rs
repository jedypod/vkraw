//! Kiku, Monno, Tanaka & Okutomi, ICIP 2013, DOI 10.1109/ICIP.2013.6738475.
//! Ported from Jed Smith's demosaic-rs ri.rs. Reference defaults, no clamps.
use super::{
    mlri_residual::{self, Direction},
    ri_filter::rect_guided_filter,
};
use crate::{
    backend::{DemosaicAlgorithm, Descriptor, DeviceKernel, DeviceLayout, Parameter},
    image::{BayerImage, BayerPattern, Interpolation, RgbImage},
};
use anyhow::Result;
pub struct Ri;
pub static RI: Ri = Ri;
const PARAMETERS: [Parameter; 3] = [
    Parameter {
        name: "sigma",
        default: 1.,
    },
    Parameter {
        name: "gradius",
        default: 5.,
    },
    Parameter {
        name: "radius",
        default: 5.,
    },
];
impl DemosaicAlgorithm for Ri {
    fn name(&self) -> &'static str {
        "ri"
    }
    fn label(&self) -> &'static str {
        "RI"
    }
    fn description(&self) -> &'static str {
        "Residual interpolation guided by tentative estimates and local gradients."
    }
    fn parameters(&self) -> &'static [Parameter] {
        &PARAMETERS
    }
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            halo: Some(28),
            scratch_bytes_per_pixel: 224,
            patterns: &BayerPattern::ALL,
            device: Some(DeviceLayout {
                kernel: DeviceKernel::Ri,
                bytes_per_pixel: 132,
                fixed_bytes: 8192,
                padding: None,
            }),
            downsample: 1,
            linear: false,
        }
    }
    fn run_cpu(&self, input: &BayerImage<Interpolation>) -> Result<RgbImage<Interpolation>> {
        let [dh, dv] = Direction::BOTH.map(|direction| {
            mlri_residual::directional_differences(
                input,
                direction,
                1.,
                &|guide, samples, mask, d| {
                    let (sx, sy) = d.step();
                    rect_guided_filter(guide, samples, mask, 5 * sx as usize, 5 * sy as usize, 1e-5)
                },
            )
        });
        let mut taps = std::array::from_fn(|k| (-((k * k) as f64) / 2.).exp());
        let sum: f64 = taps.iter().sum();
        taps.iter_mut().for_each(|v| *v /= sum);
        let green = mlri_residual::gbtf_green(input, &dh, &dv, taps, 2, 1e-32 / (255. * 255.));
        let chroma = |c| {
            mlri_residual::red_blue(input, &green, c, &|g, s, m| {
                rect_guided_filter(g, s, m, 5, 5, 1e-5)
            })
        };
        let red = chroma(0);
        let blue = chroma(2);
        RgbImage::from_planes([red, green, blue])
    }
}
