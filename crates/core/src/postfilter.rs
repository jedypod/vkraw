//! The lowpass/sharpen post-filter, a separable 9-tap filter applied to every
//! channel after interpolation, in the interpolation transfer domain.
//!
//! Designed with DMOD (demosaic-dev/SCD_v1) and available to every algorithm:
//! a raised-cosine low-pass flat to 0.25 cycles/pixel and zero at 0.5, the
//! 2x2 Bayer-grid frequency where zipper and green imbalance live, plus
//! `sharpen` (k, 0..1) times sin²(2πf), a zero-sum second difference over the
//! two-pixel same-colour pitch (taps −k/4, k/2, −k/4 at −2, 0, +2) that gives
//! the mid band back. Rows then columns, so the 2-D kernel is the outer
//! product. Measured photosites change when it is on. Borders mirror like the
//! algorithms' (phase-preserving reflection).
use crate::{
    backend::{Algorithm, DemosaicAlgorithm, Descriptor, Setting, SettingKind},
    image::{CfaImage, Interpolation, Plane, RgbImage, correlate, extend_row, reflect},
};
use anyhow::Result;
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PostFilter {
    /// Gain of the two-pixel unsharp term, 0..1; 0 is the low-pass alone.
    pub sharpen: f32,
}
/// The 9 taps as float32, shared by the CPU filter and the device shader.
pub type Taps = [f32; 9];
impl PostFilter {
    pub const DEFAULT: Self = Self { sharpen: 0.15 };
    /// Dependency radius each pass adds per side.
    pub const RADIUS: usize = 4;
    /// Where the raised cosine starts and ends, in cycles per pixel.
    const F1: f64 = 0.25;
    const F2: f64 = 0.5;
    pub fn new(sharpen: f32) -> Result<Self> {
        SHARPEN.check(f64::from(sharpen))?;
        Ok(Self { sharpen })
    }
    /// The filter taps for offsets −4..4, computed in f64 and rounded once.
    pub fn taps(&self) -> Taps {
        let (fm, w) = ((Self::F1 + Self::F2) / 2., Self::F2 - Self::F1);
        let sinc = |x: f64| {
            if x == 0. {
                1.
            } else {
                (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
            }
        };
        let mut low = [0f64; 9];
        for (i, tap) in low.iter_mut().enumerate() {
            let m = i as f64 - 4.;
            let den = 1. - (2. * w * m).powi(2);
            *tap = if den.abs() < 1e-9 {
                2. * fm * sinc(2. * fm * m) * std::f64::consts::PI / 4.
            } else {
                2. * fm * sinc(2. * fm * m) * (std::f64::consts::PI * w * m).cos() / den
            };
        }
        let sum: f64 = low.iter().sum();
        let mut h = low.map(|t| t / sum);
        let k = f64::from(self.sharpen);
        h[4] += k / 2.;
        h[2] -= k / 4.;
        h[6] -= k / 4.;
        h.map(|t| t as f32)
    }
    /// The filter as two passes around another operation: the lowpass alone,
    /// then the sharpen term alone (identity plus its second difference).
    /// Above 0.25 cycles/pixel the product differs a little from the fused
    /// filter, which sharpens there without the lowpass's roll-off.
    pub fn split(self) -> (Self, Option<Taps>) {
        let k = self.sharpen;
        let mut sharpen = [0f32; 9];
        sharpen[4] = 1. + k / 2.;
        sharpen[2] = -k / 4.;
        sharpen[6] = -k / 4.;
        (Self { sharpen: 0. }, (k > 0.).then_some(sharpen))
    }
    /// The filter over one plane: rows into a temporary plane, then columns.
    pub fn apply(&self, plane: &Plane) -> Plane {
        Self::apply_taps(&self.taps(), plane)
    }
    pub fn apply_taps(taps: &Taps, plane: &Plane) -> Plane {
        let size = plane.size();
        let (w, h, r) = (size.width, size.height, Self::RADIUS);
        let mut rows = vec![0f32; w * h];
        rows.par_chunks_mut(w)
            .zip(plane.data().par_chunks(w))
            .for_each_init(
                || vec![0f32; w + 2 * r],
                |pad, (out, row)| {
                    extend_row(row, r, pad);
                    correlate(pad, taps, out);
                },
            );
        let mut out = vec![0f32; w * h];
        out.par_chunks_mut(w).enumerate().for_each(|(y, dst)| {
            for (k, t) in taps.iter().enumerate() {
                let sy = reflect(y as isize + k as isize - r as isize, h);
                for (d, s) in dst.iter_mut().zip(&rows[sy * w..(sy + 1) * w]) {
                    *d += t * s;
                }
            }
        });
        Plane::new(size, out).expect("filtered plane size")
    }
    pub fn apply_rgb(&self, rgb: RgbImage<Interpolation>) -> RgbImage<Interpolation> {
        Self::apply_taps_rgb(&self.taps(), rgb)
    }
    pub fn apply_taps_rgb(taps: &Taps, rgb: RgbImage<Interpolation>) -> RgbImage<Interpolation> {
        RgbImage::from_planes(rgb.planes().each_ref().map(|p| Self::apply_taps(taps, p)))
            .expect("filtered RGB size")
    }
    /// The value recorded in output metadata.
    pub fn describe(&self) -> String {
        format!("lowpass; sharpen={}", crate::backend::widen(self.sharpen))
    }
}
/// The post-filter of a source that arrives as RGB (stored so, or
/// demosaiced by its decoder), and the transfer it runs in: the configured
/// interpolation transfer, as a mosaic's filter runs in its demosaic's.
#[derive(Clone, Copy)]
pub struct RgbPostFilter {
    pub filter: PostFilter,
    pub transfer: &'static dyn crate::transfer::DemosaicTransfer,
}
impl RgbPostFilter {
    /// Filter linear `rgb`: encode it to the transfer, filter, decode.
    pub fn apply(&self, rgb: RgbImage<crate::image::Linear>) -> RgbImage<crate::image::Linear> {
        self.apply_between(rgb, &|| Ok(()))
            .expect("nothing stops the filter")
    }
    /// [`Self::apply`], calling `between` before the encode, each channel's
    /// filter and the decode, and stopping with its error: on a large frame
    /// the whole takes long enough to keep a cancelled develop's successor
    /// waiting.
    pub fn apply_between(
        &self,
        rgb: RgbImage<crate::image::Linear>,
        between: &dyn Fn() -> Result<()>,
    ) -> Result<RgbImage<crate::image::Linear>> {
        between()?;
        let encoded = crate::transfer::encode_rgb(rgb, self.transfer);
        let taps = self.filter.taps();
        let mut planes = Vec::with_capacity(3);
        for plane in encoded.planes() {
            between()?;
            planes.push(PostFilter::apply_taps(&taps, plane));
        }
        drop(encoded);
        between()?;
        let [red, green, blue]: [Plane; 3] = planes
            .try_into()
            .map_err(|_| anyhow::anyhow!("an RGB image has three planes"))?;
        let filtered = RgbImage::from_planes([red, green, blue])?;
        Ok(crate::transfer::decode_rgb(filtered, self.transfer))
    }
}
impl std::fmt::Debug for RgbPostFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RgbPostFilter")
            .field("filter", &self.filter)
            .field("transfer", &self.transfer.name())
            .finish()
    }
}
/// The user-facing description of the strength setting.
pub static SHARPEN: Setting = Setting {
    id: "sharpen",
    label: "Sharpen",
    help: "Gain of the lowpass filter's two-pixel sharpen term, 0 (off) to 0.5; 0 is the low-pass alone.",
    kind: SettingKind::Float {
        min: 0.,
        max: 1.,
        min_exclusive: false,
        log: false,
    },
    default: 0.15,
    unit: "",
    slider: Some((0., 0.5)),
};
pub const LOWPASS_HELP: &str = "Post-demosaic filter on every channel, two parts: a Bayer-grid lowpass that removes zipper and maze artifacts, plus the sharpen term. Applied in the demosaic transfer domain (linear for half size). Measured photosites change when it is on. Sources that arrive as RGB (Blackmagic RAW, a decoder downscale level, Canon sRAW, linear DNG) get it after highlight reconstruction, in the configured transfer.";

/// An algorithm followed by the post-filter. Everything is forwarded; the
/// halo grows by the filter radius and both backends' working sets by one
/// plane, so tiling and admission see the filter without further changes.
pub struct Filtered {
    inner: Algorithm,
    filter: PostFilter,
}
impl Filtered {
    /// `inner` followed by `filter`, at `inner`'s output resolution.
    pub fn wrap(inner: Algorithm, filter: PostFilter) -> Algorithm {
        std::sync::Arc::new(Self { inner, filter })
    }
}
impl DemosaicAlgorithm for Filtered {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn label(&self) -> &'static str {
        self.inner.label()
    }
    fn description(&self) -> &'static str {
        self.inner.description()
    }

    fn settings(&self) -> &'static [Setting] {
        self.inner.settings()
    }
    fn setting_values(&self) -> Vec<f64> {
        self.inner.setting_values()
    }
    fn configure(&self, values: &[f64]) -> Result<Algorithm> {
        Ok(Self::wrap(self.inner.configure(values)?, self.filter))
    }
    fn post_filter(&self) -> Option<PostFilter> {
        Some(self.filter)
    }
    fn unfiltered(&self) -> Option<&Algorithm> {
        Some(&self.inner)
    }
    fn descriptor(&self) -> Descriptor {
        let mut d = self.inner.descriptor();
        d.halo = d.halo.map(|h| h + PostFilter::RADIUS);
        d.scratch_bytes_per_pixel += 4;
        if let Some(device) = &mut d.device {
            // One scratch plane and the taps.
            device.bytes_per_pixel += 4;
            device.fixed_bytes += 64;
        }
        d
    }
    fn run_cpu(&self, input: &CfaImage<Interpolation>) -> Result<RgbImage<Interpolation>> {
        Ok(self.filter.apply_rgb(self.inner.run_cpu(input)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Size;
    #[test]
    fn taps_match_the_reference_and_sum_to_one() {
        // demosaic_dmod.dmod.post_taps(0.2) in float64.
        let expected = [
            9.655672211e-18,
            0.04205042506,
            -0.1738487248,
            0.2102521253,
            0.8430923488,
            0.2102521253,
            -0.1738487248,
            0.04205042506,
            9.655672211e-18,
        ];
        let taps = PostFilter::new(0.2).unwrap().taps();
        for (t, e) in taps.iter().zip(expected) {
            assert!((f64::from(*t) - e).abs() < 1e-7, "{t} vs {e}");
        }
        for sharpen in [0., 0.2, 1.] {
            let sum: f32 = PostFilter::new(sharpen).unwrap().taps().iter().sum();
            assert!((sum - 1.).abs() < 1e-6, "{sharpen}: {sum}");
        }
        assert!(PostFilter::new(1.1).is_err());
        assert!(PostFilter::new(-0.1).is_err());
    }
    #[test]
    fn flat_planes_pass_and_the_bayer_grid_frequency_is_removed() {
        let size = Size::new(23, 17).unwrap();
        let flat = PostFilter::DEFAULT.apply(&Plane::from_fn(size, |_, _| 0.7));
        assert!(flat.data().iter().all(|v| (v - 0.7).abs() < 1e-6));
        // The 2x2 grid modulation: (−1)^(x+y) around a mean. Nine taps hold
        // the zero at 0.5 cycles/pixel to about 1e-4 of the modulation.
        let grid = Plane::from_fn(size, |x, y| {
            0.5 + 0.1 * if (x + y) % 2 == 0 { 1. } else { -1. }
        });
        let out = PostFilter { sharpen: 0.6 }.apply(&grid);
        for y in 4..13 {
            for x in 4..19 {
                assert!((out.get(x, y) - 0.5).abs() < 2e-5, "{}", out.get(x, y));
            }
        }
    }
    #[test]
    fn half_size_output_is_filtered_at_its_own_resolution() {
        use crate::{
            algorithms::{HALF, HALFX},
            image::{BayerPattern, CfaPattern, XTransPattern},
        };
        let size = Size::new(19, 14).unwrap();
        let mosaic = Plane::from_fn(size, |x, y| ((x * 7 + y * 13) % 11) as f32 / 10.);
        let xtrans = XTransPattern::from_name("GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG").unwrap();
        for (half, pattern) in [
            (&HALF, CfaPattern::Bayer(BayerPattern::Rggb)),
            (&HALFX, xtrans.into()),
        ] {
            let input = CfaImage::<Interpolation>::new(mosaic.clone(), pattern).unwrap();
            let algorithm = crate::algorithms::configure(half, &[]).unwrap();
            let filtered = Filtered::wrap(algorithm, PostFilter::DEFAULT);
            assert_eq!(filtered.post_filter(), Some(PostFilter::DEFAULT));
            assert_eq!(filtered.descriptor().downsample, 2);
            let expected = PostFilter::DEFAULT.apply_rgb(half.run_cpu(&input).unwrap());
            let out = filtered.run_cpu(&input).unwrap();
            assert_eq!(out.size(), Size::new(10, 7).unwrap());
            for (a, b) in out.planes().iter().zip(expected.planes()) {
                assert_eq!(a.data(), b.data());
            }
        }
    }
}
