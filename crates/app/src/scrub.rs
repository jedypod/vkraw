//! Cheap previews for scrubbing through a clip or file sequence.
//!
//! While the user drags through frames only white balance, exposure and the
//! gamut conversion matter, so the frame is developed as small and as plainly
//! as its source allows: at one of its decoder's reduced levels, with the
//! half-size demosaic, or for a mosaic near [`TARGET`] already at full size
//! with the fast MHC demosaic, aiming at [`TARGET`] pixels across, with highlight
//! reconstruction, chromatic aberration correction, hot pixel repair and the
//! post-filter off. The result has its own processing key, so it never
//! stands in for the full development, which replaces it when the drag ends.
use crate::settings::{DecoderDownscale, LateralCaMode, Mode, Settings};
use vkraw_core::{
    raw::{Layout, Level, Samples},
    source::{self, FrameSource},
};

/// The width, in pixels, a scrubbing preview aims for.
pub const TARGET: usize = 1920;

/// How a clip is developed while scrubbing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The decoder level to decode at, if the decoder gives RGB there.
    pub decoder: DecoderDownscale,
    /// How a mosaic at full size is demosaiced; [`Demosaic::Settings`] for
    /// RGB from the decoder.
    pub demosaic: Demosaic,
}
/// The demosaic a scrubbing preview runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Demosaic {
    /// The configured one (unused: the decoder gives RGB).
    Settings,
    /// Half size: each 2x2 site one pixel.
    Half,
    /// MHC at full size, for a mosaic whose full size is nearer [`TARGET`]
    /// than its half (up to about 2700 pixels across): a single 5x5 pass,
    /// cheaper than any other full-size demosaic. Bayer only; an X-Trans
    /// frame would run DMOD's X-Trans form instead, but X-Trans sensors are
    /// far wider than that, so they always take half size.
    Fast,
}
/// The algorithm [`Demosaic::Fast`] runs.
pub const FAST_ALGORITHM: &str = "mhc";
impl Plan {
    /// The cheapest development of `source` whose width is nearest
    /// [`TARGET`] in ratio; None if its size cannot be probed.
    pub fn of(source: &FrameSource) -> Option<Self> {
        let full = source::probe(source, Samples::Mosaic).ok()??;
        let width = |s: vkraw_core::image::Size| s.width.max(s.height);
        // A decoder's reduced levels come first: they arrive as RGB with no
        // demosaic at all, so at equal size they beat the half-size demosaic
        // ([`Iterator::min_by`] keeps the first of equal candidates).
        let mut candidates: Vec<(Self, usize)> = Vec::new();
        for (decoder, level) in [
            (DecoderDownscale::Level1, Level::One),
            (DecoderDownscale::Level2, Level::Two),
            (DecoderDownscale::Level3, Level::Three),
        ] {
            let Ok(Some(probed)) = source::probe(source, Samples::Downscaled(level)) else {
                continue;
            };
            // A level the clip lacks gives its smallest: keep the first
            // request that reaches each size.
            if probed.layout == Layout::Rgb
                && candidates.iter().all(|(_, w)| *w != width(probed.size))
            {
                candidates.push((
                    Self {
                        decoder,
                        demosaic: Demosaic::Settings,
                    },
                    width(probed.size),
                ));
            }
        }
        candidates.extend(Self::full(full.layout, width(full.size)));
        candidates
            .into_iter()
            .filter(|(_, w)| *w > 0)
            .min_by(|(_, a), (_, b)| distance(*a).total_cmp(&distance(*b)))
            .map(|(plan, _)| plan)
    }
    /// The candidates at the decoder's full size, `width` across, with the
    /// width each develops to.
    fn full(layout: Layout, width: usize) -> Vec<(Self, usize)> {
        let plan = |demosaic| Self {
            decoder: DecoderDownscale::Full,
            demosaic,
        };
        match layout {
            Layout::Mosaic => vec![
                (plan(Demosaic::Half), width / 2),
                (plan(Demosaic::Fast), width),
            ],
            // A decoder that only gives RGB, at full size.
            Layout::Rgb => vec![(plan(Demosaic::Settings), width)],
        }
    }
}
/// How far `width` is from [`TARGET`], as the log of their ratio.
fn distance(width: usize) -> f64 {
    (width as f64 / TARGET as f64).ln().abs()
}

impl Settings {
    /// These settings for a scrubbing preview under `plan`; None for a CFA
    /// export, which shows the mosaic as it is.
    pub fn scrubbing(&self, plan: Plan) -> Option<Self> {
        if self.mode != Mode::Developed {
            return None;
        }
        let mut s = self.clone();
        s.decoder_downscale = plan.decoder;
        match plan.demosaic {
            Demosaic::Settings => {}
            Demosaic::Half => s.algorithm = "half".into(),
            Demosaic::Fast => s.algorithm = FAST_ALGORITHM.into(),
        }
        s.lowpass = false;
        // The half-size demosaic averages, so a log round trip would only
        // cost two passes over the frame. MHC keeps the configured transfer:
        // in linear its fixed filters ring green and magenta along every
        // fine dark edge against a bright sky.
        if plan.demosaic != Demosaic::Fast {
            s.demosaic_transfer = "linear".into();
        }
        s.highlight = "off".into();
        s.hot_pixels = false;
        s.lateral_ca = LateralCaMode::Off;
        s.axial_ca = false;
        Some(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::Registries;

    #[test]
    fn the_nearest_size_in_ratio_wins() {
        // 4K halved is 2048, nearer HD than its quarter; 17K at its
        // smallest level is 2190, nearer than any larger one.
        assert!(distance(2048) < distance(1024));
        assert!(distance(2048) < distance(4096));
        assert!(distance(2190) < distance(4380));
        assert!(distance(1920) < distance(2048));
    }
    /// The mosaic at full size and the plan [`Plan::of`] picks for it.
    fn pick(width: usize) -> (Demosaic, usize) {
        Plan::full(Layout::Mosaic, width)
            .into_iter()
            .min_by(|(_, a), (_, b)| distance(*a).total_cmp(&distance(*b)))
            .map(|(plan, w)| (plan.demosaic, w))
            .unwrap()
    }
    #[test]
    fn a_mosaic_near_the_target_keeps_full_size_with_the_fast_demosaic() {
        // A 2.5K raw would halve to 1280; at full size it is nearer.
        assert_eq!(pick(2560), (Demosaic::Fast, 2560));
        assert_eq!(pick(1512), (Demosaic::Fast, 1512));
        assert_eq!(pick(2700), (Demosaic::Fast, 2700));
        // From about 2715 (1920 times the square root of 2) half is nearer.
        assert_eq!(pick(2732), (Demosaic::Half, 1366));
        assert_eq!(pick(3464), (Demosaic::Half, 1732));
        assert_eq!(pick(6144), (Demosaic::Half, 3072));
        let fast = Plan {
            decoder: DecoderDownscale::Full,
            demosaic: Demosaic::Fast,
        };
        let settings = Settings::default().scrubbing(fast).unwrap();
        assert_eq!(settings.algorithm, FAST_ALGORITHM);
        assert_eq!(
            settings.demosaic_transfer,
            Settings::default().demosaic_transfer
        );
        settings.resolve(&Registries::BUILTIN).unwrap();
    }
    #[test]
    fn scrubbing_settings_keep_colour_and_drop_the_heavy_stages() {
        let mut settings = Settings {
            hot_pixels: true,
            lateral_ca: LateralCaMode::Auto,
            axial_ca: true,
            lowpass: true,
            ..Default::default()
        };
        settings.clip_exposure_ev = 1.;
        let plan = Plan {
            decoder: DecoderDownscale::Full,
            demosaic: Demosaic::Half,
        };
        let scrub = settings.scrubbing(plan).unwrap();
        assert_eq!(scrub.algorithm, "half");
        assert_eq!(scrub.highlight, "off");
        assert!(!scrub.hot_pixels && !scrub.axial_ca && !scrub.lowpass);
        assert_eq!(scrub.lateral_ca, LateralCaMode::Off);
        assert_eq!(scrub.clip_exposure_ev, 1.);
        assert_eq!(scrub.white_balance, settings.white_balance);
        assert_eq!(scrub.gamut, settings.gamut);
        // It resolves, under a key of its own.
        let full = settings.resolve(&Registries::BUILTIN).unwrap();
        let low = scrub.resolve(&Registries::BUILTIN).unwrap();
        assert_ne!(full.processing_key(), low.processing_key());
        let level = Plan {
            decoder: DecoderDownscale::Level2,
            demosaic: Demosaic::Settings,
        };
        assert_eq!(
            settings.scrubbing(level).unwrap().decoder_downscale,
            DecoderDownscale::Level2
        );
        assert_eq!(
            settings.scrubbing(level).unwrap().algorithm,
            settings.algorithm
        );
        let cfa = Settings {
            mode: Mode::Cfa,
            ..Default::default()
        };
        assert!(cfa.scrubbing(plan).is_none());
    }
}
