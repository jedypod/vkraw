//! Lateral CA solves held for a project's image sequences. Each sequence
//! (a clip) has one slot that its first frame fills and every frame reads,
//! so a clip is corrected with one field and no frame-to-frame jitter.
//! Previews and exports share the slots, so whichever runs first solves the
//! clip for both; a reset empties a clip's slot for the viewed frame to fill.
use crate::{
    persist::StoredPath,
    sequence::{Key, Sequence},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, OnceLock},
};
use vkraw_core::{
    develop::DevelopOptions,
    lateral_ca::{Keyed, Shared, Solve, Source},
    raw::{DecodeRequest, Decoded},
    source::{self, FrameSource},
};

#[derive(Default)]
pub struct ClipSolves {
    slots: HashMap<Key, Shared>,
    /// How often each clip's slot was reset, which previews record so a new
    /// solve reaches frames the preview cache holds.
    revisions: HashMap<Key, u64>,
    reset_revision: u64,
}

/// The completed fields of a project's sequence slots, keyed by sequence
/// identity rather than queue IDs or frame ranges.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct StoredSolves(Vec<StoredSolve>);

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
struct StoredSolve {
    directory: StoredPath,
    prefix: StoredPath,
    extension: StoredPath,
    clip: bool,
    coefficients: [f64; 10],
}

impl StoredSolve {
    fn key(&self) -> Option<Key> {
        Some(Key {
            directory: self.directory.path().ok()?,
            prefix: self.prefix.os().ok()?,
            extension: self.extension.os().ok()?,
            clip: self.clip,
        })
    }
}

impl StoredSolves {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// Retain only solves belonging to the project's current sequences.
    pub fn retain_sequences<T>(&mut self, sequences: &[Arc<Sequence<T>>]) {
        let keys: HashSet<_> = sequences.iter().map(|sequence| &sequence.key).collect();
        self.0
            .retain(|entry| entry.key().is_some_and(|key| keys.contains(&key)));
    }
}

impl ClipSolves {
    pub fn snapshot(&self) -> StoredSolves {
        let mut held: Vec<_> = self
            .slots
            .iter()
            .filter_map(|(key, slot)| Some((key, slot.get()?)))
            .collect();
        held.sort_unstable_by_key(|(key, _)| *key);
        StoredSolves(
            held.into_iter()
                .filter(|(_, solve)| solve.validate().is_ok())
                .map(|(key, solve)| StoredSolve {
                    directory: StoredPath::new(&key.directory),
                    prefix: StoredPath::from_os(&key.prefix),
                    extension: StoredPath::from_os(&key.extension),
                    clip: key.clip,
                    coefficients: solve.numbers(),
                })
                .collect(),
        )
    }
    pub fn from_snapshot(stored: StoredSolves) -> Self {
        let slots = stored
            .0
            .into_iter()
            .filter_map(|entry| {
                let key = entry.key()?;
                let solve = Solve::from_numbers(&entry.coefficients).ok()?;
                Some((key, Arc::new(OnceLock::from(solve))))
            })
            .collect();
        Self {
            slots,
            ..Self::default()
        }
    }
    /// Only an explicit reset contributes to the project's edit revision.
    pub fn reset_revision(&self) -> u64 {
        self.reset_revision
    }
    /// An explicit replacement is waiting for measurement in a current clip.
    pub fn has_pending_reset<T>(&self, sequences: &[Arc<Sequence<T>>]) -> bool {
        sequences.iter().any(|sequence| {
            let key = &sequence.key;
            self.revisions.contains_key(key) && self.slots[key].get().is_none()
        })
    }
    /// The clip's slot, made empty when it has none.
    pub fn slot(&mut self, key: &Key) -> Shared {
        self.slots.entry(key.clone()).or_default().clone()
    }
    /// The solve the clip's frames share, once one is held.
    pub fn solve(&self, key: &Key) -> Option<Solve> {
        self.slots.get(key)?.get().cloned()
    }
    pub fn revision(&self, key: &Key) -> u64 {
        self.revisions.get(key).copied().unwrap_or(0)
    }
    /// Empty the clip's slot, so the next frame of it to be corrected
    /// measures and its solve serves the clip from then on.
    pub fn reset(&mut self, key: &Key) -> Shared {
        *self.revisions.entry(key.clone()).or_default() += 1;
        self.reset_revision += 1;
        let slot = Shared::default();
        self.slots.insert(key.clone(), slot.clone());
        slot
    }
    /// A source under which each of `sequences` reads its slot here and a
    /// frame outside all of them is measured alone. `source_of` names a
    /// member's frame.
    pub fn source<T: Copy>(
        &mut self,
        sequences: &[Arc<Sequence<T>>],
        source_of: impl Fn(T) -> Option<FrameSource>,
    ) -> Source {
        let mut keys = HashMap::new();
        let mut slots = HashMap::new();
        for (index, sequence) in sequences.iter().enumerate() {
            let index = index as u64;
            slots.insert(index, self.slot(&sequence.key));
            for member in &sequence.members {
                if let Some(source) = source_of(member.id) {
                    keys.insert(source, index);
                }
            }
        }
        Source::Keyed(Arc::new(Keyed::with_slots(
            move |input| keys.get(input).copied(),
            slots,
        )))
    }
}

/// Fill `slot` with the solve of `first` exactly as its own develop under
/// `develop` would measure it, unless the slot already holds one: the frame
/// is decoded and run through the sensor stage, where the measurement of
/// the repaired mosaic fills the slot. A source that arrives as RGB (stored
/// so, or demosaiced by its decoder) is measured on that RGB, before the
/// highlight reconstruction its develop runs first. An X-Trans frame has no
/// mosaic solve and leaves the slot for the frames' post-demosaic
/// correction to fill.
pub fn presolve(
    slot: &Shared,
    first: &FrameSource,
    develop: &DevelopOptions,
) -> anyhow::Result<()> {
    if slot.get().is_some() {
        return Ok(());
    }
    let options = DevelopOptions {
        lateral_ca_source: Source::Shared(slot.clone()),
        ..develop.clone()
    };
    let solve = match source::decode(first, DecodeRequest::for_options(develop))? {
        Decoded::Cfa(frame) => vkraw_core::develop::solve_lateral_ca(frame, &options)?,
        Decoded::Rgb(frame) => vkraw_core::develop::solve_lateral_ca_rgb(frame, &options)?,
        Decoded::Deferred(_) => anyhow::bail!("a lateral CA solve needs the frame's pixels"),
    };
    if let Some(solve) = solve {
        let _ = slot.set(solve);
    }
    Ok(())
}

/// Solve the first frame of each sequence whose slot under `develop` is
/// still empty, so the whole sequence is corrected with its first frame's
/// field whatever order its frames are developed in. Failures are left for
/// the frame's own develop to report.
pub fn presolve_sequences<'a>(
    develop: &DevelopOptions,
    firsts: impl IntoIterator<Item = &'a FrameSource>,
) {
    if develop.lateral_ca.is_none() {
        return;
    }
    for first in firsts {
        if let Source::Shared(slot) = develop.lateral_ca_source.for_frame(first) {
            let _ = presolve(&slot, first, develop);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_prores_raw::{spec, write_clip};
    use proresraw_rs::synth::Spec;
    use vkraw_core::{backend::CpuBackend, raw::Samples};

    #[derive(Serialize, Deserialize)]
    struct Project {
        clip_solves: StoredSolves,
    }

    fn round_trip(clip_solves: StoredSolves) -> StoredSolves {
        let text = toml::to_string(&Project { clip_solves }).unwrap();
        toml::from_str::<Project>(&text).unwrap().clip_solves
    }

    #[test]
    fn only_completed_current_solves_round_trip() {
        let a = std::path::Path::new("shoot/A001.mov");
        let b = std::path::Path::new("shoot/A002.mov");
        let sequences: Vec<_> = crate::sequence::detect([(0, a, Some(0)), (1, b, Some(0))])
            .into_iter()
            .map(Arc::new)
            .collect();
        let a = &sequences[0].key;
        let b = &sequences[1].key;
        let mut runtime = ClipSolves::default();
        let original_slot = runtime.slot(a);
        let original = Solve::from_numbers(&[0.01; 10]).unwrap();
        original_slot.set(original.clone()).unwrap();
        let _ = runtime.slot(b);
        assert_eq!(runtime.reset_revision(), 0);
        let held = runtime.snapshot();
        assert_eq!(held.0.len(), 1);
        assert_eq!(ClipSolves::from_snapshot(held).solve(a), Some(original));
        let replacement = runtime.reset(a);
        assert!(runtime.snapshot().is_empty());
        assert!(runtime.has_pending_reset(&sequences));
        assert_eq!(runtime.reset_revision(), 1);

        let chosen = Solve::from_numbers(&[0.012345678123456789; 10]).unwrap();
        replacement.set(chosen.clone()).unwrap();
        assert!(!runtime.has_pending_reset(&sequences));
        runtime.slot(b).set(Solve::default()).unwrap();
        let mut held = runtime.snapshot();
        held.retain_sequences(&sequences[..1]);
        let restored = ClipSolves::from_snapshot(round_trip(held));
        assert_eq!(restored.solve(a), Some(chosen));
        assert_eq!(restored.solve(b), None);
        assert_eq!(restored.reset_revision(), 0);
        assert!(!restored.has_pending_reset(&sequences));
    }

    #[test]
    fn invalid_persisted_coefficients_leave_the_slot_cold() {
        let key = crate::sequence::parse(std::path::Path::new("shoot/RAW_001.dng"))
            .unwrap()
            .0;
        let mut runtime = ClipSolves::default();
        runtime.slot(&key).set(Solve::default()).unwrap();
        let mut held = runtime.snapshot();
        held.0[0].coefficients[0] = f64::NAN;
        let mut restored = ClipSolves::from_snapshot(held);
        assert!(restored.slot(&key).get().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn held_solves_keep_native_sequence_names() {
        use std::{ffi::OsStr, os::unix::ffi::OsStrExt, path::Path};

        let path = Path::new(OsStr::from_bytes(b"shoot/\xff/RAW_\xfe001.dng"));
        let (key, _, _) = crate::sequence::parse(path).unwrap();
        let mut runtime = ClipSolves::default();
        runtime.slot(&key).set(Solve::default()).unwrap();
        let stored = round_trip(runtime.snapshot());
        let restored = ClipSolves::from_snapshot(stored);
        assert_eq!(restored.solve(&key), Some(Solve::default()));
    }

    #[test]
    fn a_downscaled_clip_is_solved_from_its_first_frame() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("A001.mov");
        let spec = Spec {
            width: 128,
            height: 96,
            ..spec()
        };
        write_clip(&path, &spec, 2, (25, 1));
        let develop = DevelopOptions {
            lateral_ca: Some(Default::default()),
            samples: Samples::Downscaled(vkraw_core::raw::Level::One),
            ..Default::default()
        };
        let sequence = crate::sequence::detect([(0, path.as_path(), Some(0))])
            .pop()
            .unwrap();
        let mut runtime = ClipSolves::default();
        let slot = runtime.slot(&sequence.key);
        presolve(&slot, &FrameSource::clip_frame(&path, 0), &develop).unwrap();
        let solve = slot.get().cloned().expect("the first frame fills the slot");
        let mut reopened = ClipSolves::from_snapshot(runtime.snapshot());
        // The second frame applies the first frame's solve after reopening.
        let options = DevelopOptions {
            lateral_ca_source: Source::Shared(reopened.slot(&sequence.key)),
            ..develop
        };
        let second = FrameSource::clip_frame(&path, 1);
        let Decoded::Rgb(frame) =
            source::decode(&second, DecodeRequest::for_options(&options)).unwrap()
        else {
            panic!("asked the decoder for RGB");
        };
        let developed = vkraw_core::develop::develop_rgb(frame, &options, &CpuBackend).unwrap();
        assert_eq!(developed.metadata["lateral-ca-model"], solve.to_string());
        assert!(developed.metadata["lateral-ca"].starts_with("demosaiced; "));
    }
}
