//! Exposures chosen for individual clips, in stops, keyed by the clip's
//! canonical file path (a still or a clip file; the frames of a file
//! sequence are separate files, so each is keyed). Only values the user
//! changed are held: a clip without an entry takes the default of the
//! `clip-exposure` setting.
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
}
