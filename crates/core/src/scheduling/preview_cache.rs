//! Frames kept between previews, so an edit or a step to a neighbouring image
//! restarts the pipeline at a stage boundary instead of at the file.
//!
//! Each entry is a frame as it leaves one stage, keyed on its source (path,
//! clip index, file length and modification time) and on a cumulative hash of
//! the settings of every stage up to that boundary ([`StageKeys`]), so a frame
//! is served only to a request that would have produced the same data. The
//! viewed image keeps a [`Boundary::Decoded`] anchor and one movable slot at a
//! deeper boundary; neighbours keep an anchor only, and may also hold a
//! finished preview ([`Boundary::Developed`]). Entries are charged against the
//! shared admission budget as retained bytes and are evicted, finished previews
//! first, before an admission would wait or fail.
use super::{Budget, Lease, Retention, Share, State};
use crate::{
    develop::Reconstructed,
    raw,
    source::{FrameSource, Identity},
};
use std::{
    any::Any,
    collections::HashMap,
    sync::{Arc, atomic::AtomicBool},
};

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
    /// A finished preview: no stage runs.
    Developed,
}

/// Cumulative keys of the settings that determine a frame at each boundary:
/// each covers every stage up to and including its own, so equal keys mean
/// equal frames for one source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StageKeys {
    pub decoded: u64,
    pub sensor: u64,
    pub highlighted: u64,
    pub developed: u64,
}
impl StageKeys {
    pub fn at(&self, boundary: Boundary) -> u64 {
        match boundary {
            Boundary::Decoded => self.decoded,
            Boundary::Sensor => self.sensor,
            Boundary::Highlighted => self.highlighted,
            Boundary::Developed => self.developed,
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

/// A finished preview, opaque here: the caller owns its type.
struct Developed {
    key: u64,
    bytes: usize,
    value: Arc<dyn Any + Send + Sync>,
}

struct Image {
    identity: Identity,
    role: Role,
    anchor: Option<Entry>,
    slot: Option<Entry>,
    developed: Option<Developed>,
}

/// Entries taken out under the cache lock, released after it.
#[derive(Default)]
struct Dropped {
    entries: Vec<Option<Entry>>,
    developed: Vec<Option<Developed>>,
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
    /// Charge `bytes` when they fit under the ceiling without waiting.
    fn charge_cached(&self, s: &mut State, bytes: usize) -> bool {
        let fits = s.bytes + bytes <= self.ceiling(self.limits(), s, 0);
        if fits {
            s.bytes += bytes;
            s.retained += bytes;
            s.cached += bytes;
            s.peak_bytes = s.peak_bytes.max(s.bytes);
        }
        fits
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
    fn drop_developed(&self, developed: Option<Developed>) {
        if let Some(developed) = developed {
            let mut s = self.state.lock().unwrap();
            self.uncharge_cached(&mut s, developed.bytes);
            drop(s);
            drop(developed);
        }
    }
    fn release(&self, dropped: Dropped) {
        for entry in dropped.entries {
            self.drop_entry(entry);
        }
        for developed in dropped.developed {
            self.drop_developed(developed);
        }
    }
    /// Keep entries for `viewed` and `neighbours` only; neighbours keep their
    /// anchor, and only a finished preview matching `developed` survives.
    pub(crate) fn cache_focus(
        &self,
        viewed: &FrameSource,
        neighbours: &[FrameSource],
        developed: u64,
    ) {
        let mut cache = self.cache.lock().unwrap();
        let mut dropped = Dropped::default();
        cache.images.retain(|source, image| {
            if image.developed.as_ref().is_some_and(|d| d.key != developed) {
                dropped.developed.push(image.developed.take());
            }
            if source == viewed {
                image.role = Role::Viewed;
                true
            } else if neighbours.contains(source) {
                image.role = Role::Neighbour;
                dropped.entries.push(image.slot.take());
                true
            } else {
                dropped.entries.push(image.anchor.take());
                dropped.entries.push(image.slot.take());
                dropped.developed.push(image.developed.take());
                false
            }
        });
        drop(cache);
        self.release(dropped);
    }
    /// The image's entries, after dropping all of them when the file
    /// changed and any that `keys` no longer match.
    fn cache_image<'a>(
        &self,
        cache: &'a mut Cache,
        source: &FrameSource,
        identity: Identity,
        keys: Option<&StageKeys>,
        dropped: &mut Dropped,
    ) -> Option<&'a mut Image> {
        let image = cache.images.get_mut(source)?;
        let moved = image.identity != identity;
        for place in [&mut image.anchor, &mut image.slot] {
            let stale = place
                .as_ref()
                .zip(keys)
                .is_some_and(|(e, k)| e.key != k.at(e.boundary));
            if moved || stale {
                dropped.entries.push(place.take());
            }
        }
        let stale = image
            .developed
            .as_ref()
            .zip(keys)
            .is_some_and(|(d, k)| d.key != k.developed);
        if moved || stale {
            dropped.developed.push(image.developed.take());
        }
        image.identity = identity;
        Some(image)
    }
    /// The image's entries, created as a neighbour's when it has none.
    fn cache_image_or_new<'a>(
        &self,
        cache: &'a mut Cache,
        source: &FrameSource,
        identity: Identity,
        dropped: &mut Dropped,
    ) -> &'a mut Image {
        if self
            .cache_image(cache, source, identity, None, dropped)
            .is_none()
        {
            cache.images.insert(
                source.clone(),
                Image {
                    identity,
                    role: Role::Neighbour,
                    anchor: None,
                    slot: None,
                    developed: None,
                },
            );
        }
        cache.images.get_mut(source).expect("inserted above")
    }
    /// Drop the image's entries that `keys` no longer match, releasing their
    /// charge before the request is admitted.
    pub(crate) fn cache_prune(&self, source: &FrameSource, identity: Identity, keys: &StageKeys) {
        let mut dropped = Dropped::default();
        let mut cache = self.cache.lock().unwrap();
        self.cache_image(&mut cache, source, identity, Some(keys), &mut dropped);
        drop(cache);
        self.release(dropped);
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
        let mut dropped = Dropped::default();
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
        self.release(dropped);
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
        let mut dropped = Dropped::default();
        let mut cache = self.cache.lock().unwrap();
        let image = self.cache_image_or_new(&mut cache, source, identity, &mut dropped);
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
        let kept = self.charge_cached(&mut s, bytes);
        if kept {
            *place = Some(entry);
        }
        drop(s);
        drop(cache);
        drop(previous);
        self.release(dropped);
        kept
    }
    /// Whether the image holds a finished preview for `key`.
    pub(crate) fn cache_has_developed(
        &self,
        source: &FrameSource,
        identity: Identity,
        key: u64,
    ) -> bool {
        let cache = self.cache.lock().unwrap();
        cache.images.get(source).is_some_and(|image| {
            image.identity == identity && image.developed.as_ref().is_some_and(|d| d.key == key)
        })
    }
    /// Keep a finished preview of `bytes` for `source`, when it fits without
    /// waiting. Returns whether it was kept.
    pub(crate) fn cache_keep_developed(
        &self,
        source: &FrameSource,
        identity: Identity,
        key: u64,
        value: Arc<dyn Any + Send + Sync>,
        bytes: usize,
    ) -> bool {
        let mut dropped = Dropped::default();
        let mut cache = self.cache.lock().unwrap();
        let image = self.cache_image_or_new(&mut cache, source, identity, &mut dropped);
        dropped.developed.push(image.developed.take());
        self.release(std::mem::take(&mut dropped));
        let mut s = self.state.lock().unwrap();
        let kept = self.charge_cached(&mut s, bytes);
        if kept {
            image.developed = Some(Developed { key, bytes, value });
        }
        kept
    }
    /// Move out the image's finished preview for `key`; its charge moves to
    /// the returned retention.
    pub(crate) fn cache_take_developed(
        self: &Arc<Self>,
        source: &FrameSource,
        identity: Identity,
        key: u64,
    ) -> Option<(Arc<dyn Any + Send + Sync>, Retention)> {
        let mut dropped = Dropped::default();
        let mut cache = self.cache.lock().unwrap();
        let image = self.cache_image(&mut cache, source, identity, None, &mut dropped);
        let developed = image.and_then(|i| i.developed.take_if(|d| d.key == key));
        drop(cache);
        self.release(dropped);
        let Developed { bytes, value, .. } = developed?;
        let share = Share {
            host: bytes,
            workspace: 0,
        };
        // The bytes stay charged and retained: only their owner changes.
        let mut s = self.state.lock().unwrap();
        s.cached -= bytes;
        s.bytes -= bytes;
        s.reshare(None, Some(share));
        drop(s);
        let lease = Lease {
            budget: self.clone(),
            share,
            exclusive: false,
            cancel: Arc::new(AtomicBool::new(false)),
            counted: false,
            priority: super::Priority::Preview,
        };
        Some((value, Retention { lease }))
    }
    /// Drop one entry to make room: a finished preview, then a neighbour's
    /// frame, then the viewed image's slot and anchor. Returns false when the
    /// cache is empty.
    pub(crate) fn cache_evict(&self) -> bool {
        let mut cache = self.cache.lock().unwrap();
        let developed = cache.images.values_mut().find_map(|i| i.developed.take());
        if developed.is_some() {
            drop(cache);
            self.drop_developed(developed);
            return true;
        }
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
