//! Lateral CA solves held for a session's image sequences. Each sequence
//! (a clip) has one slot that its first frame fills and every frame reads,
//! so a clip is corrected with one field and no frame-to-frame jitter.
//! Previews and exports share the slots, so whichever runs first solves the
//! clip for both; a reset empties a clip's slot for the viewed frame to fill.
use crate::sequence::{Key, Sequence};
use std::{collections::HashMap, sync::Arc};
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
}

impl ClipSolves {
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
        let slot = Shared::default();
        presolve(&slot, &FrameSource::clip_frame(&path, 0), &develop).unwrap();
        let solve = slot.get().cloned().expect("the first frame fills the slot");
        // The second frame applies the first frame's solve, not its own.
        let options = DevelopOptions {
            lateral_ca_source: Source::Shared(slot.clone()),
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
