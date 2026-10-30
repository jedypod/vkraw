//! Frames kept between previews, so an edit or a step to a neighbouring image
//! restarts the pipeline at a stage boundary instead of at the file.
//!
//! Each entry is a frame as it leaves one stage, keyed on its source (path,
//! clip index, file length and modification time) and on a cumulative hash of
//! the settings of every stage up to that boundary ([`StageKeys`]), so a frame
//! is served only to a request that would have produced the same data. The
//! viewed image keeps a [`Boundary::Decoded`] anchor and one movable slot at a
//! deeper boundary; neighbours keep an anchor only. Entries are charged
//! against the shared admission budget as retained bytes and are evicted,
//! neighbours first, before an admission would wait or fail.
use super::{Budget, State};
use crate::{develop::Reconstructed, raw, source::FrameSource};
use std::{collections::HashMap, time::SystemTime};

/// Where a cached frame leaves the preview pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Boundary {
    /// Read and decoded, with file-only preparation (normalization,
    /// orientation); before hot pixel repair.
    Decoded,
    /// After sensor cleanup (hot pixels); before clipping analysis.
    Sensor,
    /// After highlight reconstruction: the demosaic input.
    Highlighted,
}

/// Cumulative keys of the settings that determine a frame at each boundary:
/// each covers every stage up to and including its own, so equal keys mean
/// equal frames for one source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StageKeys {
    pub decoded: u64,
    pub sensor: u64,
    pub highlighted: u64,
}
impl StageKeys {
    pub fn at(&self, boundary: Boundary) -> u64 {
        match boundary {
            Boundary::Decoded => self.decoded,
            Boundary::Sensor => self.sensor,
            Boundary::Highlighted => self.highlighted,
        }
    }
}

/// How a preview uses the cache: the keys of its settings, and the boundary
/// whose frame it keeps for the next edit (the input of the stage last
/// edited). [`Boundary::Decoded`] keeps the anchor alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheUse {
    pub keys: StageKeys,
    pub keep: Boundary,
}

/// What a file looked like when its frames were cached.
pub(crate) type Identity = (u64, Option<SystemTime>);

/// How an image is used, which orders eviction: neighbours go first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Neighbour,
    Viewed,
}

pub(crate) struct Entry {
    pub boundary: Boundary,
    pub key: u64,
    pub frame: raw::Decoded,
    /// The highlight stage's measurements, for a [`Boundary::Highlighted`]
    /// frame.
    pub reconstructed: Option<Reconstructed>,
}
impl Entry {
    fn bytes(&self) -> usize {
        match &self.frame {
            raw::Decoded::Cfa(f) => std::mem::size_of_val(f.mosaic.samples()),
            raw::Decoded::Rgb(f) => f.rgb.size().pixels() * 3 * std::mem::size_of::<f32>(),
        }
    }
}

struct Image {
    identity: Identity,
    role: Role,
    anchor: Option<Entry>,
    slot: Option<Entry>,
}

#[derive(Default)]
pub(crate) struct Cache {
    images: HashMap<FrameSource, Image>,
}

/// A frame taken from the cache, and where in the pipeline it starts.
pub(crate) struct Hit {
    pub boundary: Boundary,
    pub frame: raw::Decoded,
    pub reconstructed: Option<Reconstructed>,
}

impl Budget {
    fn uncharge_cached(&self, s: &mut State, bytes: usize) {
        s.bytes -= bytes;
        s.retained -= bytes;
        s.cached -= bytes;
        self.changed.notify_all();
    }
    fn drop_entry(&self, entry: Option<Entry>) {
        if let Some(entry) = entry {
            let bytes = entry.bytes();
            let mut s = self.state.lock().unwrap();
            self.uncharge_cached(&mut s, bytes);
            drop(s);
            drop(entry);
        }
    }
    /// Keep entries for `viewed` and `neighbours` only; neighbours keep their
    /// anchor alone.
    pub(crate) fn cache_focus(&self, viewed: &FrameSource, neighbours: &[FrameSource]) {
        let mut cache = self.cache.lock().unwrap();
        let mut dropped = Vec::new();
        cache.images.retain(|source, image| {
            if source == viewed {
                image.role = Role::Viewed;
                true
            } else if neighbours.contains(source) {
                image.role = Role::Neighbour;
                dropped.push(image.slot.take());
                true
            } else {
                dropped.push(image.anchor.take());
                dropped.push(image.slot.take());
                false
            }
        });
        drop(cache);
        for entry in dropped {
            self.drop_entry(entry);
        }
    }
    /// The image's entries, after dropping all of them when the file
    /// changed and any that `keys` no longer match.
    fn cache_image<'a>(
        &self,
        cache: &'a mut Cache,
        source: &FrameSource,
        identity: Identity,
        keys: Option<&StageKeys>,
        dropped: &mut Vec<Option<Entry>>,
    ) -> Option<&'a mut Image> {
        let image = cache.images.get_mut(source)?;
        let moved = image.identity != identity;
        for place in [&mut image.anchor, &mut image.slot] {
            let stale = place
                .as_ref()
                .zip(keys)
                .is_some_and(|(e, k)| e.key != k.at(e.boundary));
            if moved || stale {
                dropped.push(place.take());
            }
        }
        image.identity = identity;
        Some(image)
    }
    /// Drop the image's entries that `keys` no longer match, releasing their
    /// charge before the request is admitted.
    pub(crate) fn cache_prune(&self, source: &FrameSource, identity: Identity, keys: &StageKeys) {
        let mut dropped = Vec::new();
        let mut cache = self.cache.lock().unwrap();
        self.cache_image(&mut cache, source, identity, Some(keys), &mut dropped);
        drop(cache);
        for entry in dropped {
            self.drop_entry(entry);
        }
    }
    /// The deepest frame valid for `keys`. A slot shallower than `keep` is
    /// moved out, since the request replaces it on the way; other entries
    /// stay and the request works on a copy.
    pub(crate) fn cache_take(
        &self,
        source: &FrameSource,
        identity: Identity,
        cache_use: &CacheUse,
    ) -> Option<Hit> {
        let mut dropped = Vec::new();
        let mut cache = self.cache.lock().unwrap();
        let image = self.cache_image(
            &mut cache,
            source,
            identity,
            Some(&cache_use.keys),
            &mut dropped,
        );
        let mut moved = 0;
        let hit = image.and_then(|image| {
            if image
                .slot
                .as_ref()
                .is_some_and(|e| e.boundary < cache_use.keep)
            {
                let entry = image.slot.take()?;
                moved = entry.bytes();
                return Some(Hit {
                    boundary: entry.boundary,
                    frame: entry.frame,
                    reconstructed: entry.reconstructed,
                });
            }
            let entry = image.slot.as_ref().or(image.anchor.as_ref())?;
            Some(Hit {
                boundary: entry.boundary,
                frame: entry.frame.clone(),
                reconstructed: entry.reconstructed.clone(),
            })
        });
        drop(cache);
        if moved > 0 {
            let mut s = self.state.lock().unwrap();
            self.uncharge_cached(&mut s, moved);
        }
        for entry in dropped {
            self.drop_entry(entry);
        }
        hit
    }
    /// Whether the image holds an anchor valid for `key`.
    pub(crate) fn cache_has_anchor(
        &self,
        source: &FrameSource,
        identity: Identity,
        key: u64,
    ) -> bool {
        let cache = self.cache.lock().unwrap();
        cache.images.get(source).is_some_and(|image| {
            image.identity == identity && image.anchor.as_ref().is_some_and(|e| e.key == key)
        })
    }
    /// Keep `entry` as the image's anchor (a [`Boundary::Decoded`] frame) or
    /// its slot, replacing the one there, when its bytes fit under the
    /// ceiling without waiting. A new image starts as a neighbour unless
    /// `viewed`. Returns whether it was kept.
    pub(crate) fn cache_insert(
        &self,
        source: &FrameSource,
        identity: Identity,
        viewed: bool,
        entry: Entry,
    ) -> bool {
        let bytes = entry.bytes();
        let mut dropped = Vec::new();
        let mut cache = self.cache.lock().unwrap();
        if self
            .cache_image(&mut cache, source, identity, None, &mut dropped)
            .is_none()
        {
            cache.images.insert(
                source.clone(),
                Image {
                    identity,
                    role: Role::Neighbour,
                    anchor: None,
                    slot: None,
                },
            );
        }
        let image = cache.images.get_mut(source).expect("inserted above");
        if viewed {
            image.role = Role::Viewed;
        }
        // A neighbour keeps its anchor only.
        if entry.boundary != Boundary::Decoded && image.role == Role::Neighbour {
            return false;
        }
        let place = if entry.boundary == Boundary::Decoded {
            &mut image.anchor
        } else {
            &mut image.slot
        };
        let previous = place.take();
        let mut s = self.state.lock().unwrap();
        if let Some(previous) = &previous {
            self.uncharge_cached(&mut s, previous.bytes());
        }
        let kept = s.bytes + bytes <= self.ceiling(self.limits(), &s, 0);
        if kept {
            s.bytes += bytes;
            s.retained += bytes;
            s.cached += bytes;
            s.peak_bytes = s.peak_bytes.max(s.bytes);
            *place = Some(entry);
        }
        drop(s);
        drop(cache);
        drop(previous);
        for entry in dropped {
            self.drop_entry(entry);
        }
        kept
    }
    /// Drop one entry to make room: a neighbour's, then the viewed image's
    /// slot, then its anchor. Returns false when the cache is empty.
    pub(crate) fn cache_evict(&self) -> bool {
        let mut cache = self.cache.lock().unwrap();
        let images = &mut cache.images;
        let pick = |role: Role, slot: bool, images: &mut HashMap<FrameSource, Image>| {
            images.values_mut().find_map(|image| {
                let place = if slot {
                    &mut image.slot
                } else {
                    &mut image.anchor
                };
                (image.role == role && place.is_some())
                    .then(|| place.take())
                    .flatten()
            })
        };
        let entry = pick(Role::Neighbour, false, images)
            .or_else(|| pick(Role::Neighbour, true, images))
            .or_else(|| pick(Role::Viewed, true, images))
            .or_else(|| pick(Role::Viewed, false, images));
        drop(cache);
        let evicted = entry.is_some();
        self.drop_entry(entry);
        evicted
    }
    pub(crate) fn cached_bytes(&self) -> usize {
        self.state.lock().unwrap().cached
    }
}
