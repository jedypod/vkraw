//! Exposures chosen for individual clips, in stops, keyed by the clip's
//! canonical file path (a still or a clip file; the frames of a file
//! sequence are separate files, so each is keyed). Only values the user
//! changed are held: a clip without an entry takes the default of the
//! `clip-exposure` setting.
use crate::{
    queue::{FrameId, Queue},
    settings::{ClipExposureMode, Settings},
};
use std::{collections::BTreeMap, path::Path, path::PathBuf, sync::Arc};
use vkraw_core::color::exposure::ClipExposure;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClipExposures(BTreeMap<PathBuf, f64>);
impl ClipExposures {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn get(&self, path: &Path) -> Option<f64> {
        self.0.get(path).copied()
    }
    /// Give `path` its own exposure, limited to the slider's range; a
    /// nonfinite value leaves it as it was.
    pub fn set(&mut self, path: PathBuf, stops: f64) {
        if stops.is_finite() {
            let range = ClipExposure::RANGE;
            self.0
                .insert(path, stops.clamp(*range.start(), *range.end()));
        }
    }
    /// Return `path` to the default.
    pub fn reset(&mut self, path: &Path) {
        self.0.remove(path);
    }
    /// Give every path of a clip the same exposure.
    pub fn set_all(&mut self, paths: &[PathBuf], stops: f64) {
        for path in paths {
            self.set(path.clone(), stops);
        }
    }
    /// Return every path of a clip to the default.
    pub fn reset_all(&mut self, paths: &[PathBuf]) {
        for path in paths {
            self.reset(path);
        }
    }
    pub fn iter(&self) -> impl Iterator<Item = (&Path, f64)> {
        self.0.iter().map(|(path, stops)| (path.as_path(), *stops))
    }
    /// The overrides as develop options carry them.
    pub fn develop(&self) -> Arc<BTreeMap<PathBuf, f64>> {
        Arc::new(self.0.clone())
    }
    /// A string that changes when any override does, for the processing key.
    pub fn describe(&self) -> String {
        self.0
            .iter()
            .map(|(path, stops)| format!("{}={stops}", path.display()))
            .collect::<Vec<_>>()
            .join(";")
    }
}

/// The files that make up the clip `frame` belongs to: every frame file of
/// a file sequence, or the one file of a clip or a still.
pub fn clip_paths(queue: &Queue, frame: FrameId) -> Vec<PathBuf> {
    match queue.sequence_for(frame) {
        Some(sequence) if !sequence.key.clip => sequence
            .members
            .iter()
            .filter_map(|m| queue.frame(m.id))
            .map(|f| f.source.path.clone())
            .collect(),
        _ => queue
            .frame(frame)
            .map(|f| vec![f.source.path.clone()])
            .unwrap_or_default(),
    }
}
/// Where the exposure a clip shows comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// What the clip records.
    Metadata,
    /// The setting is off.
    Off,
    /// The setting's custom exposure for all clips.
    Setting,
    /// Chosen for this clip.
    Clip,
}
impl Origin {
    pub fn label(self) -> &'static str {
        match self {
            Self::Metadata => "metadata",
            Self::Off => "off",
            Self::Setting => "setting",
            Self::Clip => "custom",
        }
    }
}
/// The exposure of one clip as the clip exposure control shows it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipExposureView {
    /// The exposure the clip develops with, in stops.
    pub stops: f64,
    /// What it would be without a choice of its own.
    pub default: f64,
    pub origin: Origin,
}
impl ClipExposureView {
    /// The view of a clip whose files are `paths` and whose source records
    /// `recorded`, under `settings` and the clips' own `exposures`.
    pub fn new(
        settings: &Settings,
        exposures: &ClipExposures,
        paths: &[PathBuf],
        recorded: Option<f64>,
    ) -> Self {
        let (default, origin) = match settings.clip_exposure {
            ClipExposureMode::Metadata => (recorded.unwrap_or(0.), Origin::Metadata),
            ClipExposureMode::Off => (0., Origin::Off),
            ClipExposureMode::Custom => (settings.clip_exposure_ev, Origin::Setting),
        };
        match paths.iter().find_map(|p| exposures.get(p)) {
            Some(stops) => Self {
                stops,
                default,
                origin: Origin::Clip,
            },
            None => Self {
                stops: default,
                default,
                origin,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overrides_are_set_clamped_and_reset_by_path() {
        let mut exposures = ClipExposures::default();
        assert!(exposures.is_empty());
        let (a, b) = (
            PathBuf::from("/clips/a.braw"),
            PathBuf::from("/clips/b.braw"),
        );
        exposures.set(a.clone(), 1.5);
        exposures.set(b.clone(), 40.);
        assert_eq!(exposures.get(&a), Some(1.5));
        assert_eq!(exposures.get(&b), Some(6.));
        exposures.set(a.clone(), f64::NAN);
        assert_eq!(exposures.get(&a), Some(1.5));
        let before = exposures.describe();
        exposures.reset(&a);
        assert_eq!(exposures.get(&a), None);
        assert_ne!(exposures.describe(), before);
        assert_eq!(exposures.develop().len(), 1);
        assert_eq!(exposures.iter().collect::<Vec<_>>(), [(b.as_path(), 6.)]);
    }
    #[test]
    fn a_clips_view_follows_its_choice_then_the_setting_then_the_metadata() {
        let paths = [PathBuf::from("/clips/a.braw")];
        let mut settings = Settings::default();
        let mut exposures = ClipExposures::default();
        let view = |s: &Settings, e: &ClipExposures, recorded| {
            ClipExposureView::new(s, e, &paths, recorded)
        };
        let v = view(&settings, &exposures, Some(2.));
        assert_eq!((v.stops, v.default, v.origin), (2., 2., Origin::Metadata));
        assert_eq!(view(&settings, &exposures, None).stops, 0.);
        settings.clip_exposure = ClipExposureMode::Off;
        let v = view(&settings, &exposures, Some(2.));
        assert_eq!((v.stops, v.origin), (0., Origin::Off));
        settings.clip_exposure = ClipExposureMode::Custom;
        settings.clip_exposure_ev = -1.;
        let v = view(&settings, &exposures, Some(2.));
        assert_eq!((v.stops, v.origin), (-1., Origin::Setting));
        exposures.set_all(&paths, 3.);
        let v = view(&settings, &exposures, Some(2.));
        assert_eq!((v.stops, v.default, v.origin), (3., -1., Origin::Clip));
        exposures.reset_all(&paths);
        assert_eq!(view(&settings, &exposures, None).origin, Origin::Setting);
    }
    #[test]
    fn a_file_sequence_is_one_clip_and_a_clip_file_is_its_own() {
        use crate::queue::{Added, Candidate};
        use vkraw_core::source::FrameSource;
        let mut queue = Queue::new();
        let mut add = |path: &str, index| {
            let source = match index {
                Some(i) => FrameSource::clip_frame(path, i),
                None => FrameSource::still(path),
            };
            let Added::New(id) = queue.add(Candidate {
                located: PathBuf::from(path),
                source,
            }) else {
                panic!("added once")
            };
            id
        };
        let shots: Vec<_> = (1..=3)
            .map(|n| add(&format!("/s/f_{n:04}.dng"), None))
            .collect();
        let clip: Vec<_> = (0..3).map(|i| add("/s/a.braw", Some(i))).collect();
        let lone = add("/s/lone.dng", None);
        assert_eq!(
            clip_paths(&queue, shots[1]),
            ["/s/f_0001.dng", "/s/f_0002.dng", "/s/f_0003.dng"].map(PathBuf::from)
        );
        assert_eq!(clip_paths(&queue, clip[2]), [PathBuf::from("/s/a.braw")]);
        assert_eq!(clip_paths(&queue, lone), [PathBuf::from("/s/lone.dng")]);
    }
}
