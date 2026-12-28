//! The viewer's presentation contract, independent of any toolkit.
//!
//! For a finite scene-linear sample L: apply exposure L·2^E, optionally
//! compress highlights with the piecewise hyperbolic tonescale, clamp to
//! [0, 1], then apply display gamma G in [0.2, 4] as X^(1/G).
//! The result is the encoded SDR value at the final presentation boundary.
//!
//! With a preview LUT active, the scaled sample is encoded by the LUT's shaper
//! curve table and looked up in the 3D LUT instead of being tonescaled, then
//! clamped to [0, 1] and encoded by the post-LUT display gamma (`lut_gamma`,
//! default 1.0). The LUT can be switched off to see the tonescale and linear
//! gamma (`gamma`, default 2.2) again.
//! Display controls never change processing or exports.
use vkraw_core::color::output::Transform;

const TONESCALE_T0: f32 = 0.18;
const TONESCALE_A: f32 = (TONESCALE_T0 - 1.) * (TONESCALE_T0 - 1.);
const TONESCALE_B: f32 = 2. * TONESCALE_T0 - 1.;

/// Preview highlight compression, with coefficients evaluated at compile time.
pub fn tonescale(x: f32) -> f32 {
    if x < TONESCALE_T0 {
        x
    } else {
        TONESCALE_A / (TONESCALE_B - x) + 1.
    }
}

pub const GAMMA_MIN: f32 = 0.2;
pub const GAMMA_MAX: f32 = 4.0;
pub const GAMMA_DEFAULT: f32 = 2.2;
pub const LUT_GAMMA_DEFAULT: f32 = 1.0;
pub const EXPOSURE_MIN: f32 = -6.;
pub const EXPOSURE_MAX: f32 = 6.;
/// Slider ticks in stops; quarter-track positions.
pub const EXPOSURE_TICKS: [f32; 5] = [-6., -2., 0., 2., 6.];

/// Exposure in stops for a slider position u in [-1, 1]: the first half of
/// travel from the centre covers two stops, the remaining half four more.
pub fn exposure_from_slider(u: f32) -> f32 {
    let u = u.clamp(-1., 1.);
    let a = u.abs();
    if a <= 0.5 {
        4. * u
    } else {
        u.signum() * (2. + 8. * (a - 0.5))
    }
}
/// Inverse of [`exposure_from_slider`] for exposures in [-6, 6].
pub fn slider_from_exposure(e: f32) -> f32 {
    let a = e.abs();
    if a <= 2. {
        e / 4.
    } else {
        e.signum() * (0.5 + (a - 2.) / 8.)
    }
}
/// Validate typed exposure: finite and within the slider's [-6, +6] stops.
pub fn parse_exposure(text: &str) -> Result<f32, String> {
    let value: f32 = text
        .trim()
        .trim_end_matches(|c: char| c.is_ascii_alphabetic() || c.is_whitespace())
        .parse()
        .map_err(|_| "enter a number of stops".to_string())?;
    if !value.is_finite() || !(EXPOSURE_MIN..=EXPOSURE_MAX).contains(&value) {
        return Err(format!(
            "exposure must be from {EXPOSURE_MIN} to +{EXPOSURE_MAX} stops"
        ));
    }
    Ok(value)
}
pub fn parse_gamma(text: &str) -> Result<f32, String> {
    let value: f32 = text
        .trim()
        .parse()
        .map_err(|_| "enter a number".to_string())?;
    if !value.is_finite() || !(GAMMA_MIN..=GAMMA_MAX).contains(&value) {
        return Err(format!("gamma must be from {GAMMA_MIN} to {GAMMA_MAX}"));
    }
    Ok(value)
}

/// Which channels are shown. A single channel is replicated to grey before
/// the same exposure, tonescale and gamma.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Channels {
    #[default]
    Rgb,
    Red,
    Green,
    Blue,
}
impl Channels {
    pub const ALL: [Self; 4] = [Self::Rgb, Self::Red, Self::Green, Self::Blue];
    pub fn label(self) -> &'static str {
        match self {
            Self::Rgb => "RGB",
            Self::Red => "R",
            Self::Green => "G",
            Self::Blue => "B",
        }
    }
    /// Shader selector: 0 RGB, 1–3 a single channel.
    pub fn index(self) -> u32 {
        self as u32
    }
    pub fn select(self, rgb: [f32; 3]) -> [f32; 3] {
        match self {
            Self::Rgb => rgb,
            Self::Red => [rgb[0]; 3],
            Self::Green => [rgb[1]; 3],
            Self::Blue => [rgb[2]; 3],
        }
    }
}
/// Viewer-local display preferences, restored across frames and sessions.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, rename_all = "kebab-case")]
pub struct Display {
    pub exposure: f32,
    pub gamma: f32,
    /// Post-LUT display gamma (default 1.0), applied after the 3D LUT while
    /// LUT preview is active. Separate from `gamma` (default 2.2) so toggling
    /// the LUT on and off preserves each mode's gamma.
    pub lut_gamma: f32,
    pub tonescale: bool,
    pub channels: Channels,
    /// Apply the preview LUT, when one is loaded, in place of tonescale.
    pub lut: bool,
}
impl Default for Display {
    fn default() -> Self {
        Self {
            exposure: 0.,
            gamma: GAMMA_DEFAULT,
            lut_gamma: LUT_GAMMA_DEFAULT,
            tonescale: true,
            channels: Channels::Rgb,
            lut: true,
        }
    }
}
impl Display {
    /// 2^E, applied before tonescale and gamma.
    pub fn scale(&self) -> f32 {
        self.exposure.exp2()
    }
    /// D for one channel; None for a nonfinite sample (shown as a marker).
    pub fn encode(&self, linear: f32) -> Option<f32> {
        linear.is_finite().then(|| {
            let x = linear * self.scale();
            let x = if self.tonescale { tonescale(x) } else { x };
            encode(x, 1., self.gamma)
        })
    }
}
impl Display {
    /// D for one pixel through a LUT: exposure before the shaper curve and
    /// 3D LUT, clamp to [0, 1], then post-LUT gamma (`lut_gamma`); None for a
    /// nonfinite sample.
    pub fn encode_lut(&self, rgb: [f32; 3], transform: &Transform) -> Option<[f32; 3]> {
        rgb.iter().all(|v| v.is_finite()).then(|| {
            let scale = self.scale();
            let x = self.channels.select(rgb).map(|v| v * scale);
            transform.apply(x).map(|d| encode(d, 1., self.lut_gamma))
        })
    }
}
/// clamp(L·scale)^(1/G).
pub fn encode(linear: f32, scale: f32, gamma: f32) -> f32 {
    (linear * scale).clamp(0., 1.).powf(1. / gamma)
}
pub fn linear_to_srgb(linear: f32) -> f32 {
    if linear <= 0.0031308 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1. / 2.4) - 0.055
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The sRGB EOTF.
    fn srgb_to_linear(encoded: f32) -> f32 {
        if encoded <= 0.04045 {
            encoded / 12.92
        } else {
            ((encoded + 0.055) / 1.055).powf(2.4)
        }
    }
    #[test]
    fn default_tonescale_compresses_highlights_after_exposure_before_gamma() {
        let display = Display {
            exposure: 1.,
            gamma: 2.,
            ..Default::default()
        };
        // Independent f64 oracle for the requested piecewise curve.
        for linear in [-1., 0., 0.001, 0.08999, 0.09, 0.09001, 0.25, 0.5, 2., 1000.] {
            let x = linear as f64 * 2.;
            let mapped = if x < 0.18 {
                x
            } else {
                0.6724 / (-0.64 - x) + 1.
            };
            let expected = mapped.clamp(0., 1.).sqrt() as f32;
            assert!(
                (display.encode(linear).unwrap() - expected).abs() < 1e-6,
                "L={linear}"
            );
        }
    }
    #[test]
    fn tonescale_is_continuous_monotonic_and_preserves_shadows() {
        assert!(Display::default().tonescale);
        for x in [-100., -0.64, 0., 0.001, 0.17] {
            assert_eq!(tonescale(x), x);
        }
        assert!((tonescale(0.18) - 0.18).abs() < 1e-6);
        assert!((tonescale(1.) - 0.59).abs() < 1e-6);
        let mut previous = tonescale(0.18);
        for i in 1..=1000 {
            let x = 0.18 + i as f32 / 100.;
            let y = tonescale(x);
            assert!(y >= previous && y < 1. && y < x);
            previous = y;
        }
    }
    #[test]
    fn tonescale_preferences_round_trip_and_old_sessions_default_on() {
        let old: Display =
            toml::from_str("exposure = 0.0\ngamma = 2.2\nchannels = \"rgb\"\n").unwrap();
        assert!(old.tonescale);
        for tonescale in [false, true] {
            let display = Display {
                tonescale,
                ..Default::default()
            };
            let text = toml::to_string(&display).unwrap();
            assert_eq!(toml::from_str::<Display>(&text).unwrap(), display);
        }
    }
    #[test]
    fn a_lut_replaces_the_tonescale_and_the_gamma() {
        use vkraw_core::color::{
            cube::Cube,
            curve::{Curve, CurveTable},
        };
        // A LUT that swaps red and blue.
        let mut text = "LUT_3D_SIZE 2\n".to_string();
        for i in 0..8 {
            text += &format!("{} {} {}\n", i >> 2 & 1, i >> 1 & 1, i & 1);
        }
        let transform = Transform {
            curve: CurveTable::new(Curve::LogC3),
            cube: Some(Cube::parse(&text).unwrap()),
        };
        let mut display = Display {
            exposure: 1.,
            gamma: 2.4,
            ..Default::default()
        };
        let rgb = [0.05, 0.09, 0.4];
        let codes = [0.8, 0.18, 0.1].map(|v| transform.curve.apply(v));
        // Default lut_gamma is 1.0, so non-LUT gamma (2.4) does not double-gamma the LUT.
        let shown = display.encode_lut(rgb, &transform).unwrap();
        for (a, b) in shown.into_iter().zip(codes) {
            assert!((a - b).abs() < 1e-6, "{shown:?} vs {codes:?}");
        }
        // Adjusting lut_gamma applies power-law gamma after the LUT.
        display.lut_gamma = 2.0;
        let gamma_shown = display.encode_lut(rgb, &transform).unwrap();
        for (a, b) in gamma_shown.into_iter().zip(codes) {
            let expected = b.clamp(0., 1.).sqrt();
            assert!((a - expected).abs() < 1e-6, "{gamma_shown:?} vs {expected}");
        }
        display.lut_gamma = LUT_GAMMA_DEFAULT;
        display.channels = Channels::Green;
        let grey = display.encode_lut(rgb, &transform).unwrap();
        assert_eq!(grey, [transform.curve.apply(0.18); 3]);
        assert!(display.encode_lut([f32::NAN, 0., 0.], &transform).is_none());
        // Sessions written before the LUT switch apply a loaded LUT, and ones
        // that saved a gamma to restore after it still load with lut_gamma 1.0.
        let old: Display =
            toml::from_str("exposure = 0.0\ngamma = 1.0\ngamma-before-lut = 2.2\n").unwrap();
        assert!(old.lut);
        assert_eq!(old.lut_gamma, 1.0);
        for lut in [false, true] {
            let display = Display {
                lut,
                ..Default::default()
            };
            let text = toml::to_string(&display).unwrap();
            assert_eq!(toml::from_str::<Display>(&text).unwrap(), display);
        }
    }
    #[test]
    fn exposure_mapping_ticks_inverse_symmetry_and_fine_centre() {
        for (u, e) in [(-1., -6.), (-0.5, -2.), (0., 0.), (0.5, 2.), (1., 6.)] {
            assert_eq!(exposure_from_slider(u), e);
            assert_eq!(slider_from_exposure(e), u);
        }
        let mut previous = exposure_from_slider(-1.);
        for i in 1..=2000 {
            let u = -1. + i as f32 / 1000.;
            let e = exposure_from_slider(u);
            assert!(e >= previous && e - previous < 0.0081, "continuous at {u}");
            assert!((exposure_from_slider(-u) + e).abs() < 1e-5, "symmetric");
            assert!((slider_from_exposure(e) - u).abs() < 1e-5, "round trip");
            previous = e;
        }
        // Finer control near zero: stops per unit of travel.
        let centre = exposure_from_slider(0.1) - exposure_from_slider(0.);
        let edge = exposure_from_slider(1.) - exposure_from_slider(0.9);
        assert!(centre < edge);
        assert_eq!(Display::default().exposure, 0.);
        assert!(parse_exposure("6.1").is_err() && parse_exposure("nan").is_err());
        assert_eq!(parse_exposure("-1.5 EV").unwrap(), -1.5);
        assert!(parse_gamma("0.19").is_err() && parse_gamma("inf").is_err());
        assert_eq!(parse_gamma("4").unwrap(), 4.);
    }
    #[test]
    fn display_formula_is_clamped_power_law_not_srgb() {
        let cases: [(f32, f32, f32); 10] = [
            (-0.5, 0., 0.),
            (0., 0., 0.),
            (0.18, 0., 0.18f32.powf(1. / 2.2)),
            (0.001, 0., 0.001f32.powf(1. / 2.2)),
            (1., 0., 1.),
            (4., 0., 1.),
            // Reducing exposure recovers values above 1.
            (4., -2., 1.),
            (8., -2., 1.),
            (3., -2., 0.75f32.powf(1. / 2.2)),
            (0.25, 1., 0.5f32.powf(1. / 2.2)),
        ];
        for (l, e, d) in cases {
            let display = Display {
                exposure: e,
                tonescale: false,
                ..Default::default()
            };
            assert!((display.encode(l).unwrap() - d).abs() < 1e-6, "{l} {e}");
        }
        // 0.001 and 0.18 distinguish gamma 2.2 from piecewise sRGB: by 0.031
        // and 0.0027 (about 0.7 of an 8-bit code value).
        assert!((encode(0.001, 1., 2.2) - linear_to_srgb(0.001)).abs() > 0.03);
        assert!((encode(0.18, 1., 2.2) - linear_to_srgb(0.18)).abs() > 0.0025);
        for g in [0.2f32, 1.0, 2.2, 4.0] {
            for l in [0.001f32, 0.18, 0.5, 0.9] {
                assert!((encode(l, 1., g) - l.powf(1. / g)).abs() < 1e-6);
            }
        }
        assert!(Display::default().encode(f32::NAN).is_none());
        assert!(Display::default().encode(f32::INFINITY).is_none());
        for d in [0.0f32, 0.002, 0.04, 0.5, 1.0] {
            assert!((linear_to_srgb(srgb_to_linear(d)) - d).abs() < 1e-6);
        }
    }
}
