//! Which preview stage each processing setting feeds, for the preview cache:
//! a cached frame is reused only while every setting of the stages up to its
//! boundary is unchanged ([`vkraw_core::scheduling::StageKeys`]).
//!
//! Settings are classified by the ids [`Settings::resolve`] records in
//! [`Effective::processing`], the same list whose hash tells the viewer that
//! preview pixels can change, so an unclassified setting cannot be missed:
//! it is treated as feeding the first stage.
//!
//! [`Settings::resolve`]: crate::settings::Settings::resolve
use crate::settings::Effective;
use std::hash::{DefaultHasher, Hash, Hasher};
use vkraw_core::scheduling::StageKeys;

/// Preview stages in pipeline order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    /// Read, decode, normalization and orientation, and any other
    /// preparation that depends on the file alone.
    Decode,
    /// Pre-demosaic: hot pixel repair and the lateral CA measurement.
    Sensor,
    /// Clipping analysis and the camera-space part of highlight
    /// reconstruction.
    Solve,
    /// The rest of highlight reconstruction, which may read the white balance.
    Tint,
    /// Interpolation.
    Demosaic,
    /// Post-filter, colour and output geometry.
    Develop,
}

/// The white balance settings a preview records.
fn white_balance_id(id: &str) -> bool {
    matches!(id, "white-balance" | "wb-gains" | "wb-kelvin" | "wb-tint")
}

/// Whether a recorded setting only changes the colour matrix a develop ends
/// with ([`crate::live_color`]).
pub fn colour_matrix_id(id: &str) -> bool {
    white_balance_id(id)
        || matches!(
            id,
            "gamut" | "clip-exposure" | "clip-exposure-ev" | "clip-exposure-clips"
        )
}

/// The first stage a recorded processing setting feeds, or None for an id
/// this table does not know.
pub fn processing_stage(id: &str) -> Option<Stage> {
    // RHI's neutralize runs after its solve.
    if id == "highlight.rhi.neutralize" {
        return Some(Stage::Tint);
    }
    // Algorithm and method settings are recorded as `algorithm.<id>.<setting>`
    // and `highlight.<id>.<setting>`.
    let stem = id.split('.').next().unwrap_or(id);
    Some(match stem {
        // A level-1 CFA export decodes raw codes; orientation applies at
        // decode, and so does a decoder's downscale.
        "mode" | "ignore-orientation" | "decoder-downscale" => Stage::Decode,
        // Repair is bounded by the crop's area. Lateral CA is measured on
        // the repaired mosaic here, though applied at the start of the
        // highlight stage; a preview records its clip's solve revision as
        // lateral-ca-solve.
        "hot-pixels"
        | "hot-pixel-color-difference"
        | "crop"
        | "lateral-ca"
        | "lateral-ca-model"
        | "lateral-ca-solve" => Stage::Sensor,
        // Reconstruction solves on the backend; clip normalization reads the
        // analysis. The axial CA pass corrects a Bayer mosaic at the start
        // of the highlight stage, before the solve (X-Trans frames run it
        // after the demosaic, which this earlier stage also covers).
        "highlight" | "backend" | "cfa-clip-normalize" | "axial-ca" => Stage::Solve,
        // Only a method that reads it ([`effective_stage`]).
        "white-balance" | "wb-gains" | "wb-kelvin" | "wb-tint" => Stage::Tint,
        "algorithm" | "demosaic-transfer" | "cfa-layout" => Stage::Demosaic,
        "lowpass"
        | "sharpen"
        | "gamut"
        | "colorspace"
        | "clip-exposure"
        | "clip-exposure-ev"
        | "clip-exposure-clips" => Stage::Develop,
        _ => return None,
    })
}

/// The first stage a setting feeds under `effective`. White balance reaches
/// the mosaic only through a highlight method that reads it; otherwise it
/// first matters in the develop stage's colour.
fn effective_stage(id: &str, effective: &Effective) -> Stage {
    if white_balance_id(id) && !effective.develop.highlight.uses_white_balance() {
        return Stage::Develop;
    }
    processing_stage(id).unwrap_or(Stage::Decode)
}

/// The cumulative keys of `effective`'s processing settings at each cache
/// boundary.
pub fn stage_keys(effective: &Effective) -> StageKeys {
    let upto = |last: Stage| {
        let mut hasher = DefaultHasher::new();
        for (id, value) in &effective.processing {
            if effective_stage(id, effective) <= last {
                (id, value).hash(&mut hasher);
            }
        }
        hasher.finish()
    };
    StageKeys {
        decoded: upto(Stage::Decode),
        sensor: upto(Stage::Sensor),
        solved: upto(Stage::Solve),
        highlighted: upto(Stage::Tint),
        demosaiced: upto(Stage::Demosaic),
        developed: upto(Stage::Develop),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        registry::Registries,
        settings::{
            ClipExposureMode, Crop, Format, GamutMode, LateralCaMode, Mode, Settings,
            WhiteBalanceMode,
        },
    };

    fn resolved(settings: &Settings) -> Effective {
        settings
            .resolve(&Registries::BUILTIN)
            .unwrap_or_else(|issues| panic!("{issues:?}"))
    }
    /// Settings that between them record every processing id.
    fn variants() -> Vec<Settings> {
        let base = Settings::default();
        let mut all = vec![base.clone()];
        let mut with = |f: &dyn Fn(&mut Settings)| {
            let mut s = base.clone();
            f(&mut s);
            all.push(s);
        };
        with(&|s| s.hot_pixels = true);
        with(&|s| s.lateral_ca = LateralCaMode::Auto);
        with(&|s| {
            s.lateral_ca = LateralCaMode::Fixed;
            s.lateral_ca_model = vec![0.001; 10];
        });
        for mode in vkraw_core::axial_ca::Mode::ALL {
            with(&|s| {
                s.axial_ca = true;
                s.axial_ca_mode = mode.id().into();
                s.axial_ca_sharp_gate = true;
            });
        }
        with(&|s| s.lowpass = !s.lowpass);
        with(&|s| s.crop = Crop::Full);
        with(&|s| s.orientation.ignore_metadata = true);
        with(&|s| s.format = Format::ProRes);
        for algorithm in Registries::BUILTIN.algorithms {
            with(&|s| s.algorithm = algorithm.name().into());
        }
        for method in Registries::BUILTIN.highlights {
            with(&|s| s.highlight = method.name().into());
        }
        for mode in [
            WhiteBalanceMode::Camera,
            WhiteBalanceMode::None,
            WhiteBalanceMode::Gains,
            WhiteBalanceMode::Kelvin,
        ] {
            with(&|s| s.white_balance.mode = mode);
        }
        for mode in ClipExposureMode::ALL {
            with(&|s| {
                s.clip_exposure = mode;
                s.clip_exposure_ev = 1.5;
            });
        }
        for mode in [
            GamutMode::Native,
            GamutMode::Builtin,
            GamutMode::Primaries,
            GamutMode::Matrix,
        ] {
            with(&|s| s.gamut.mode = mode);
        }
        for level in 1..=4 {
            with(&|s| {
                s.mode = Mode::Cfa;
                s.cfa_level = level;
                s.cfa_layout = Some("RGGB".into());
                s.cfa_clip_normalize = true;
                s.hot_pixels = true;
            });
        }
        all
    }

    #[test]
    fn every_recorded_processing_setting_feeds_a_known_stage() {
        let mut seen = std::collections::BTreeSet::new();
        for settings in variants() {
            for (id, _) in resolved(&settings).processing {
                assert!(
                    processing_stage(&id).is_some(),
                    "processing setting {id} is not classified to a preview stage"
                );
                seen.insert(id.split('.').next().unwrap().to_owned());
            }
        }
        // The variants reach every classified stem, so the table has no
        // entries the settings never record.
        for stem in [
            "mode",
            "ignore-orientation",
            "decoder-downscale",
            "hot-pixels",
            "lateral-ca",
            "lateral-ca-model",
            "axial-ca",
            "crop",
            "highlight",
            "white-balance",
            "wb-gains",
            "wb-kelvin",
            "wb-tint",
            "clip-exposure",
            "clip-exposure-ev",
            "backend",
            "cfa-clip-normalize",
            "algorithm",
            "lowpass",
            "sharpen",
            "demosaic-transfer",
            "gamut",
            "colorspace",
            "cfa-layout",
        ] {
            assert!(seen.contains(stem), "{stem} is never recorded");
        }
        // Recorded by the GUI's previews, not by resolve: a clip's solve
        // revision changes what the sensor stage measures.
        assert_eq!(processing_stage("lateral-ca-solve"), Some(Stage::Sensor));
        assert_eq!(processing_stage("decoder-downscale"), Some(Stage::Decode));
    }

    #[test]
    fn clip_exposures_feed_only_the_develop_stage_and_the_live_colour() {
        use crate::{
            clip_exposure::{ClipExposures, ClipKey},
            queue::Queue,
        };
        assert_eq!(
            processing_stage("clip-exposure-clips"),
            Some(Stage::Develop)
        );
        assert!(colour_matrix_id("clip-exposure-clips"));
        let base = resolved(&Settings::default());
        let mut exposures = ClipExposures::default();
        exposures.set(ClipKey::File("/clips/a.braw".into()), -2.);
        let (a, b) = (
            stage_keys(&base),
            stage_keys(&base.clone().with_clip_exposures(&exposures, &Queue::new())),
        );
        assert_eq!(a.demosaiced, b.demosaiced);
        assert_ne!(a.developed, b.developed);
    }

    #[test]
    fn unknown_settings_invalidate_every_boundary() {
        assert_eq!(processing_stage("new-setting"), None);
        let base = resolved(&Settings::default());
        let mut changed = base.clone();
        changed.processing.push(("new-setting".into(), "1".into()));
        let (a, b) = (stage_keys(&base), stage_keys(&changed));
        assert_ne!(a.decoded, b.decoded);
        assert_ne!(a.sensor, b.sensor);
        assert_ne!(a.solved, b.solved);
        assert_ne!(a.highlighted, b.highlighted);
    }

    /// Each edit changes the keys of its own stage's boundary and later ones,
    /// never earlier ones.
    #[test]
    fn edits_change_the_keys_from_their_stage_on() {
        let base = Settings::default();
        let keys = |f: &dyn Fn(&mut Settings)| {
            let mut s = base.clone();
            f(&mut s);
            stage_keys(&resolved(&s))
        };
        let before = keys(&|_| {});
        let orientation = keys(&|s| s.orientation.ignore_metadata = true);
        assert_ne!(orientation.decoded, before.decoded);
        let hot = keys(&|s| s.hot_pixels = true);
        assert_eq!(hot.decoded, before.decoded);
        assert_ne!(hot.sensor, before.sensor);
        assert_ne!(hot.highlighted, before.highlighted);
        let unguided = keys(&|s| {
            s.hot_pixels = true;
            s.hot_pixel_color_difference = false;
        });
        assert_eq!(unguided.decoded, hot.decoded);
        assert_ne!(unguided.sensor, hot.sensor);
        assert_eq!(keys(&|s| s.hot_pixel_color_difference = false), before);
        let solve = keys(&|s| s.highlight = "gainmatch".into());
        assert_eq!(solve.sensor, before.sensor);
        assert_ne!(solve.solved, before.solved);
        let neutralize = keys(&|s| {
            let rhi = s.highlight_settings.entry("rhi".into()).or_default();
            rhi.insert("neutralize".into(), 0.5);
        });
        assert_eq!(neutralize.solved, before.solved);
        assert_ne!(neutralize.highlighted, before.highlighted);
        // The axial pass corrects the mosaic at the start of the highlight
        // stage, so a stored solve carries it: an axial edit redoes the solve.
        let axial = keys(&|s| s.axial_ca = true);
        assert_eq!(axial.sensor, before.sensor);
        assert_ne!(axial.solved, before.solved);
        let algorithm = keys(&|s| s.algorithm = "dwi".into());
        assert_eq!(algorithm.highlighted, before.highlighted);
        assert_ne!(algorithm.demosaiced, before.demosaiced);
        let develop_only = |edited: StageKeys| {
            assert_eq!(edited.demosaiced, before.demosaiced);
            assert_ne!(edited.developed, before.developed);
        };
        develop_only(keys(&|s| s.lowpass = !s.lowpass));
        develop_only(keys(&|s| s.sharpen = 0.3));
        develop_only(keys(&|s| s.gamut.mode = GamutMode::Builtin));
        develop_only(keys(&|s| s.clip_exposure = ClipExposureMode::Off));
        develop_only(keys(&|s| {
            s.clip_exposure = ClipExposureMode::Custom;
            s.clip_exposure_ev = 1.;
        }));
        // RHI reads no white balance until neutralize is on.
        develop_only(keys(&|s| s.white_balance.mode = WhiteBalanceMode::None));
    }

    /// A white balance edit reaches the demosaic input only through a
    /// highlight method that reads the gains.
    #[test]
    fn white_balance_reaches_the_mosaic_through_its_readers_only() {
        let keys = |f: &dyn Fn(&mut Settings)| {
            let mut s = Settings::default();
            f(&mut s);
            let base = stage_keys(&resolved(&s));
            s.white_balance.mode = WhiteBalanceMode::None;
            let edited = stage_keys(&resolved(&s));
            assert_eq!(edited.solved, base.solved);
            assert_ne!(edited.developed, base.developed);
            edited.highlighted != base.highlighted
        };
        assert!(!keys(&|_| {}));
        assert!(!keys(&|s| s.highlight = "off".into()));
        assert!(keys(&|s| s.highlight = "gainmatch".into()));
        assert!(keys(&|s| {
            let rhi = s.highlight_settings.entry("rhi".into()).or_default();
            rhi.insert("neutralize".into(), 0.5);
        }));
    }
}
