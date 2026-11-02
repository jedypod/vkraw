//! Lateral CA solves held for a session's image sequences. Each sequence
//! (a clip) has one slot that its first frame fills and every frame reads,
//! so a clip is corrected with one field and no frame-to-frame jitter.
//! Previews and exports share the slots, so whichever runs first solves the
//! clip for both; a reset empties a clip's slot for the viewed frame to fill.
use crate::sequence::{Key, Sequence};
use std::{collections::HashMap, sync::Arc};
use vkraw_core::{
    develop::DevelopOptions,
    lateral_ca::{Keyed, Shared, Solve, Source, mosaic},
    raw::{Decoded, Normalize},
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

/// Fill `slot` with the solve of `first`, measured on its mosaic as
/// `--lateral-ca-solve` does, unless it already holds one. Decoded with the
/// develop's orientation, which the solve's translation terms follow. An
/// X-Trans frame has no mosaic solve and leaves the slot for the frames'
/// post-demosaic correction to fill.
pub fn presolve(
    slot: &Shared,
    first: &FrameSource,
    develop: &DevelopOptions,
) -> anyhow::Result<()> {
    if slot.get().is_some() {
        return Ok(());
    }
    let settings = develop.lateral_ca.unwrap_or_default();
    let decoded = source::decode(first, Normalize::Yes, develop.orient)?;
    let Decoded::Cfa(frame) = decoded else {
        return Ok(());
    };
    if let Some(solve) = mosaic::solve(&frame.mosaic, frame.active_area, frame.clipping, settings)?
    {
        let _ = slot.set(solve);
    }
    Ok(())
}

/// Solve the first frame of each sequence whose slot under `develop` is
/// still empty, so the whole sequence is corrected with its first frame's
/// field whatever order its frames are developed in. Decode failures are
/// left for the frame's own develop to report.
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
