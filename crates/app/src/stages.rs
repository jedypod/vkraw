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
use vkraw_core::scheduling::{Boundary, StageKeys};

/// Preview stages in pipeline order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    /// Read, decode, normalization and orientation, and any other
    /// preparation that depends on the file alone.
    Decode,
    /// Sensor cleanup: hot pixel repair.
    Sensor,
    /// Clipping analysis and highlight reconstruction on the mosaic.
    Highlights,
    /// Demosaic, colour and output geometry.
    Develop,
}

/// The first stage a recorded processing setting feeds, or None for an id
/// this table does not know.
pub fn processing_stage(id: &str) -> Option<Stage> {
    // Algorithm and method settings are recorded as `algorithm.<id>.<setting>`
    // and `highlight.<id>.<setting>`.
    let stem = id.split('.').next().unwrap_or(id);
    Some(match stem {
        // A level-1 CFA export decodes raw codes; orientation applies at decode.
        "mode" | "ignore-orientation" => Stage::Decode,
        // Repair is bounded by the crop's area.
        "hot-pixels" | "crop" => Stage::Sensor,
        // Reconstruction weighs the mosaic by the selected white balance and
        // solves on the backend; clip normalization reads the analysis.
        "highlight" | "white-balance" | "wb-gains" | "wb-kelvin" | "wb-tint" | "backend"
        | "cfa-clip-normalize" => Stage::Highlights,
        "algorithm" | "lowpass" | "sharpen" | "demosaic-transfer" | "gamut" | "colorspace"
        | "cfa-layout" => Stage::Develop,
        _ => return None,
    })
}

/// The cumulative keys of `effective`'s processing settings at each cache
/// boundary.
pub fn stage_keys(effective: &Effective) -> StageKeys {
    let upto = |last: Stage| {
        let mut hasher = DefaultHasher::new();
        for (id, value) in &effective.processing {
            if processing_stage(id).unwrap_or(Stage::Decode) <= last {
                (id, value).hash(&mut hasher);
            }
        }
        hasher.finish()
    };
    StageKeys {
        decoded: upto(Stage::Decode),
        sensor: upto(Stage::Sensor),
        highlighted: upto(Stage::Highlights),
        developed: upto(Stage::Develop),
    }
}

/// The settings of one preview request, to compare with the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Requested {
    pub keys: StageKeys,
    pub processing_key: u64,
    pub keep: Boundary,
}
impl Requested {
    /// The next request, keeping the input of the earliest stage it edits
    /// (the previous choice when it edits none), so repeating that edit
    /// starts there. The first keeps the demosaic input.
    pub fn next(previous: Option<&Self>, effective: &Effective) -> Self {
        let keys = stage_keys(effective);
        let processing_key = effective.processing_key();
        let keep = match previous {
            None => Boundary::Highlighted,
            Some(p) if p.keys.sensor != keys.sensor => Boundary::Decoded,
            Some(p) if p.keys.highlighted != keys.highlighted => Boundary::Sensor,
            Some(p) if p.processing_key != processing_key => Boundary::Highlighted,
            Some(p) => p.keep,
        };
        Self {
            keys,
            processing_key,
            keep,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        registry::Registries,
        settings::{Crop, Format, GamutMode, Mode, Settings, WhiteBalanceMode},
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
            "hot-pixels",
            "crop",
            "highlight",
            "white-balance",
            "wb-gains",
            "wb-kelvin",
            "wb-tint",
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
        let wb = keys(&|s| s.white_balance.mode = WhiteBalanceMode::None);
        assert_eq!(wb.sensor, before.sensor);
        assert_ne!(wb.highlighted, before.highlighted);
        assert_ne!(wb.developed, before.developed);
        let develop_only = |edited: StageKeys| {
            assert_eq!(edited.highlighted, before.highlighted);
            assert_ne!(edited.developed, before.developed);
        };
        develop_only(keys(&|s| s.algorithm = "dwi".into()));
        develop_only(keys(&|s| s.gamut.mode = GamutMode::Builtin));
    }

    #[test]
    fn the_kept_boundary_follows_the_earliest_edited_stage() {
        let base = Settings::default();
        let effective = |f: &dyn Fn(&mut Settings)| {
            let mut s = base.clone();
            f(&mut s);
            resolved(&s)
        };
        let first = Requested::next(None, &effective(&|_| {}));
        assert_eq!(first.keep, Boundary::Highlighted);
        let wb = Requested::next(
            Some(&first),
            &effective(&|s| s.white_balance.mode = WhiteBalanceMode::None),
        );
        assert_eq!(wb.keep, Boundary::Sensor);
        // Unchanged settings (another image) keep the choice.
        assert_eq!(
            Requested::next(
                Some(&wb),
                &effective(&|s| { s.white_balance.mode = WhiteBalanceMode::None })
            )
            .keep,
            Boundary::Sensor
        );
        let algorithm = Requested::next(
            Some(&wb),
            &effective(&|s| {
                s.white_balance.mode = WhiteBalanceMode::None;
                s.algorithm = "dwi".into();
            }),
        );
        assert_eq!(algorithm.keep, Boundary::Highlighted);
        let hot = Requested::next(Some(&algorithm), &effective(&|s| s.hot_pixels = true));
        assert_eq!(hot.keep, Boundary::Decoded);
    }
}
