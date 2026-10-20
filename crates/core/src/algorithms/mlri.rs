//! Kiku, Monno, Tanaka & Okutomi, TIP 2016, DOI 10.1109/TIP.2016.2518082.
//! Ported from Jed Smith's demosaic-rs mlri.rs (MLRI+wei / MLRI2).
//! Fixed reference defaults: sigma=1, directional radius=3, chroma radius=5.
//! Preserve the documented corrections in the supplied source/MLRI README:
//! seven/eleven-pixel windows, own-side directional weights, five Gaussian
//! taps, floors in 0..1 units, epsilon 1e-13, reflected borders and no clamps.
use super::{
    mlri_filter::{Laplacian, weighted_minimized_laplacian_filter},
    mlri_residual::{self, Direction},
};
use crate::{
    backend::{DemosaicAlgorithm, Descriptor, DeviceKernel, DeviceLayout, Parameter},
    image::{BayerImage, BayerPattern, Interpolation, Plane, RgbImage},
};
use anyhow::Result;
pub struct Mlri;
pub static MLRI: Mlri = Mlri;
const PARAMETERS: [Parameter; 3] = [
    Parameter {
        name: "sigma",
        default: 1.,
    },
    Parameter {
        name: "gradius",
        default: 3.,
    },
    Parameter {
        name: "radius",
        default: 5.,
    },
];
fn filter(guide: &Plane, samples: &Plane, mask: &Plane, kind: Laplacian, radius: usize) -> Plane {
    weighted_minimized_laplacian_filter(
        guide,
        samples,
        mask,
        kind,
        radius,
        1e-13,
        0.01 / (255. * 255.),
        0.01 * 255. * 255.,
    )
}
impl DemosaicAlgorithm for Mlri {
    fn name(&self) -> &'static str {
        "mlri"
    }
    fn label(&self) -> &'static str {
        "MLRI"
    }
    fn description(&self) -> &'static str {
        "Weighted minimized-Laplacian residual interpolation; smoother residuals around difficult detail."
    }
    fn parameters(&self) -> &'static [Parameter] {
        &PARAMETERS
    }
    fn descriptor(&self) -> Descriptor {
        // Includes live directional estimates and banded f64 filter moments.
        Descriptor {
            halo: Some(27),
            scratch_bytes_per_pixel: 224,
            patterns: &BayerPattern::ALL,
            device: Some(DeviceLayout {
                // 128 B/px of device buffers plus the 12 B/px readback.
                kernel: DeviceKernel::Mlri,
                bytes_per_pixel: 140,
                fixed_bytes: 2048,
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
                &|guide, samples, mask, d| filter(guide, samples, mask, d.laplacian(), 3),
            )
        });
        let mut taps = std::array::from_fn(|k| (-((k * k) as f64) / 2.).exp());
        let sum: f64 = taps.iter().sum();
        taps.iter_mut().for_each(|v| *v /= sum);
        let green = mlri_residual::gbtf_green(input, &dh, &dv, taps, 1, 1e-2 / (255. * 255.));
        let chroma = |channel| {
            mlri_residual::red_blue(input, &green, channel, &|guide, samples, mask| {
                filter(guide, samples, mask, Laplacian::Cross, 5)
            })
        };
        let red = chroma(0);
        let blue = chroma(2);
        RgbImage::from_planes([red, green, blue])
    }
}
