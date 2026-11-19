//! Exposures chosen for individual clips, in stops. A still or a clip file
//! is keyed by its canonical file path; a file sequence by one entry for the
//! whole sequence, named like `/shoot/A_%04d.dng`, so a long sequence costs
//! one entry rather than one per frame. Only values the user changed are
//! held: a clip without an entry takes the default of the `clip-exposure`
//! setting.
use crate::{
    queue::{FrameId, Queue},
    sequence::{self, Sequence},
    settings::{ClipExposureMode, Settings},
};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::Arc,
};
use vkraw_core::color::exposure::ClipExposure;

/// What an exposure belongs to: one file, or every frame of a file sequence.
#[derive(Clone, Debug)]
pub enum ClipKey {
    File(PathBuf),
    /// The sequence's identity, with the padding its frame numbers are
    /// written with. The padding only shapes [`Self::pattern`]; two keys
    /// that differ in it are the same sequence.
    Sequence(sequence::Key, usize),
}
impl ClipKey {
    /// The key of the clip `frame` belongs to: its file sequence if the
    /// queue groups it into one, else its file.
    pub fn of(queue: &Queue, frame: FrameId) -> Option<Self> {
        match queue.sequence_for(frame) {
            Some(sequence) if !sequence.key.clip => Some(Self::of_sequence(sequence)),
            _ => Some(Self::File(queue.frame(frame)?.source.path.clone())),
        }
    }
    /// Every clip key currently represented by at least one frame in `queue`.
    pub fn present_in(queue: &Queue) -> BTreeSet<Self> {
        queue
            .frames()
            .filter_map(|frame| Self::of(queue, frame.id))
            .collect()
    }
    fn of_sequence<T>(sequence: &Sequence<T>) -> Self {
        Self::Sequence(sequence.key.clone(), sequence.members[0].padding)
    }
    /// How the key is written in a session: a file's path, or a sequence's
    /// path with the frame number as `%0Nd`, as in `/shoot/A_%04d.dng`.
    pub fn pattern(&self) -> PathBuf {
        match self {
            Self::File(path) => path.clone(),
            Self::Sequence(key, padding) => {
                let mut name = key.prefix.clone();
                name.push(format!("%0{padding}d."));
                name.push(&key.extension);
                key.directory.join(name)
            }
        }
    }
    /// The key a session's `text` names: a sequence if it holds a `%0Nd`,
    /// `%d` or run of `#` frame number before the extension.
    pub fn parse(text: &Path) -> Self {
        Self::parse_sequence(text).unwrap_or_else(|| Self::File(text.to_owned()))
    }
    fn parse_sequence(path: &Path) -> Option<Self> {
        let name = path.file_name()?.to_str()?;
        let (stem, extension) = name.rsplit_once('.')?;
        let (prefix, padding) = if let Some(at) = stem.rfind('%') {
            let spec = stem[at + 1..].strip_suffix('d')?;
            let padding = match spec.strip_prefix('0') {
                Some(width) => width.parse().ok()?,
                None if spec.is_empty() => 0,
                None => return None,
            };
            (&stem[..at], padding)
        } else {
            let prefix = stem.trim_end_matches('#');
            let hashes = stem.len() - prefix.len();
            (prefix, (hashes > 0).then_some(hashes)?)
        };
        Some(Self::Sequence(
            sequence::Key {
                directory: path.parent()?.to_owned(),
                prefix: prefix.into(),
                extension: extension.to_ascii_lowercase().into(),
                clip: false,
            },
            padding,
        ))
    }
    fn identity(&self) -> (u8, &Path, Option<(&std::ffi::OsStr, &std::ffi::OsStr)>) {
        match self {
            Self::File(path) => (0, path, None),
            Self::Sequence(key, _) => (1, &key.directory, Some((&key.prefix, &key.extension))),
        }
    }
}
impl PartialEq for ClipKey {
    fn eq(&self, other: &Self) -> bool {
        self.identity() == other.identity()
    }
}
impl Eq for ClipKey {}
impl PartialOrd for ClipKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for ClipKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.identity().cmp(&other.identity())
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClipExposures(BTreeMap<ClipKey, f64>);
impl ClipExposures {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn get(&self, key: &ClipKey) -> Option<f64> {
        self.0.get(key).copied()
    }
    /// Give `key` its own exposure, limited to the slider's range; a
    /// nonfinite value leaves it as it was.
    pub fn set(&mut self, key: ClipKey, stops: f64) {
        if stops.is_finite() {
            let range = ClipExposure::RANGE;
            self.0
                .insert(key, stops.clamp(*range.start(), *range.end()));
        }
    }
    /// Return `key` to the default.
    pub fn reset(&mut self, key: &ClipKey) {
        self.0.remove(key);
    }
    /// Drop entries whose clips are no longer in `queue`. Returns whether any
    /// entry was removed.
    pub fn retain_in_queue(&mut self, queue: &Queue) -> bool {
        if self.0.is_empty() {
            return false;
        }
        let present = ClipKey::present_in(queue);
        let before = self.0.len();
        self.0.retain(|key, _| present.contains(key));
        self.0.len() != before
    }
    pub fn iter(&self) -> impl Iterator<Item = (&ClipKey, f64)> {
        self.0.iter().map(|(key, stops)| (key, *stops))
    }
    /// The overrides as develop options carry them, one per frame file:
    /// a sequence's entry reaches every queued frame the queue groups into
    /// that sequence.
    pub fn develop(&self, queue: &Queue) -> Arc<BTreeMap<PathBuf, f64>> {
        let mut files = BTreeMap::new();
        for (key, stops) in self.iter() {
            match key {
                ClipKey::File(path) => {
                    files.insert(path.clone(), stops);
                }
                ClipKey::Sequence(..) => {}
            }
        }
        if self.0.keys().any(|k| matches!(k, ClipKey::Sequence(..))) {
            for sequence in queue.sequences().iter().filter(|s| !s.key.clip) {
                if let Some(stops) = self.get(&ClipKey::of_sequence(sequence)) {
                    for member in &sequence.members {
                        if let Some(frame) = queue.frame(member.id) {
                            files.insert(frame.source.path.clone(), stops);
                        }
                    }
                }
            }
        }
        Arc::new(files)
    }
    /// A string that changes when any override does, for the processing key.
    pub fn describe(&self) -> String {
        self.0
            .iter()
            .map(|(key, stops)| format!("{}={stops}", key.pattern().display()))
            .collect::<Vec<_>>()
            .join(";")
    }
    /// Whether any entry covers a file sequence, so queue changes matter.
    pub fn has_sequences(&self) -> bool {
        self.0.keys().any(|k| matches!(k, ClipKey::Sequence(..)))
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
    /// The view of the clip `key` whose source records `recorded`, under
    /// `settings` and the clips' own `exposures`.
    pub fn new(
        settings: &Settings,
        exposures: &ClipExposures,
        key: &ClipKey,
        recorded: Option<f64>,
    ) -> Self {
        let (default, origin) = match settings.clip_exposure {
            ClipExposureMode::Metadata => (recorded.unwrap_or(0.), Origin::Metadata),
            ClipExposureMode::Off => (0., Origin::Off),
            ClipExposureMode::Custom => (settings.clip_exposure_ev, Origin::Setting),
        };
        match exposures.get(key) {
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
    fn file(path: &str) -> ClipKey {
        ClipKey::File(path.into())
    }
    #[test]
    fn overrides_are_set_clamped_and_reset_by_key() {
        let mut exposures = ClipExposures::default();
        assert!(exposures.is_empty());
        let (a, b) = (file("/clips/a.braw"), file("/clips/b.braw"));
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
        assert_eq!(exposures.develop(&Queue::new()).len(), 1);
        assert_eq!(exposures.iter().collect::<Vec<_>>(), [(&b, 6.)]);
    }
    #[test]
    fn a_clips_view_follows_its_choice_then_the_setting_then_the_metadata() {
        let key = file("/clips/a.braw");
        let mut settings = Settings::default();
        let mut exposures = ClipExposures::default();
        let view =
            |s: &Settings, e: &ClipExposures, recorded| ClipExposureView::new(s, e, &key, recorded);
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
        exposures.set(key.clone(), 3.);
        let v = view(&settings, &exposures, Some(2.));
        assert_eq!((v.stops, v.default, v.origin), (3., -1., Origin::Clip));
        exposures.reset(&key);
        assert_eq!(view(&settings, &exposures, None).origin, Origin::Setting);
    }
    #[test]
    fn sequence_patterns_round_trip_and_ignore_padding() {
        let key = ClipKey::parse(Path::new("/s/f_%04d.DNG"));
        let ClipKey::Sequence(inner, 4) = &key else {
            panic!("{key:?}")
        };
        assert_eq!(inner.prefix, "f_");
        assert_eq!(inner.extension, "dng");
        assert_eq!(key.pattern(), PathBuf::from("/s/f_%04d.dng"));
        assert_eq!(
            ClipKey::parse(Path::new("/s/f_######.dng")).pattern(),
            PathBuf::from("/s/f_%06d.dng")
        );
        assert_eq!(
            ClipKey::parse(Path::new("/s/f_%d.dng")).pattern(),
            PathBuf::from("/s/f_%00d.dng")
        );
        // The same sequence whatever its padding; not the same as a file.
        assert_eq!(key, ClipKey::parse(Path::new("/s/f_%06d.dng")));
        assert_ne!(key, file("/s/f_%04d.dng"));
        // Plain paths, including odd ones, stay files.
        for plain in ["/s/a.braw", "/s/100%.dng", "/s/f_#.x/a.dng", "/s/noext"] {
            assert_eq!(ClipKey::parse(Path::new(plain)), file(plain), "{plain}");
        }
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
        let sequence = ClipKey::of(&queue, shots[1]).unwrap();
        assert_eq!(sequence.pattern(), PathBuf::from("/s/f_%04d.dng"));
        assert_eq!(ClipKey::of(&queue, shots[0]), Some(sequence.clone()));
        assert_eq!(ClipKey::of(&queue, clip[2]), Some(file("/s/a.braw")));
        assert_eq!(ClipKey::of(&queue, lone), Some(file("/s/lone.dng")));
        // One entry reaches every frame file of the sequence, and no others.
        let mut exposures = ClipExposures::default();
        exposures.set(sequence, 1.);
        exposures.set(file("/s/a.braw"), 2.);
        assert_eq!(exposures.iter().count(), 2);
        let files = exposures.develop(&queue);
        assert_eq!(
            files
                .iter()
                .map(|(p, s)| (p.to_str().unwrap(), *s))
                .collect::<Vec<_>>(),
            [
                ("/s/a.braw", 2.),
                ("/s/f_0001.dng", 1.),
                ("/s/f_0002.dng", 1.),
                ("/s/f_0003.dng", 1.)
            ]
        );
        // Removing a clip or sequence drops its exposure entry when pruned.
        queue.remove(&clip);
        assert!(exposures.retain_in_queue(&queue));
        assert_eq!(exposures.get(&file("/s/a.braw")), None);
        assert_eq!(
            exposures.get(&ClipKey::of(&queue, shots[0]).unwrap()),
            Some(1.)
        );
        assert!(!exposures.retain_in_queue(&queue));
        queue.remove(&shots);
        assert!(exposures.retain_in_queue(&queue));
        assert!(exposures.is_empty());
    }
}
