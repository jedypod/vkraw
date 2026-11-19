//! In and out points chosen for individual clips: the frames a clip's
//! playback loops over and its export develops. Keyed like clip exposures
//! ([`ClipKey`]): a clip file by its path, a file sequence by one entry.
//! Points are the frame numbers the clip's sequence members carry (a clip
//! file's frame index, a still's file number), both included. Only clips
//! the user marked are held.
use crate::{
    clip_exposure::ClipKey,
    queue::{FrameId, Queue},
};
use std::collections::{BTreeMap, HashSet};

/// A clip's in and out points; None is the clip's own first or last frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InOut {
    pub start: Option<u64>,
    pub end: Option<u64>,
}
impl InOut {
    pub fn contains(&self, number: u64) -> bool {
        self.start.is_none_or(|s| number >= s) && self.end.is_none_or(|e| number <= e)
    }
    pub fn is_full(&self) -> bool {
        self.start.is_none() && self.end.is_none()
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClipRanges(BTreeMap<ClipKey, InOut>);
impl ClipRanges {
    pub fn get(&self, key: &ClipKey) -> InOut {
        self.0.get(key).copied().unwrap_or_default()
    }
    /// Set or with None clear `key`'s in point. An in point after the out
    /// point clears the out point.
    pub fn set_in(&mut self, key: &ClipKey, number: Option<u64>) {
        let mut range = self.get(key);
        range.start = number;
        if number.is_some_and(|n| range.end.is_some_and(|e| e < n)) {
            range.end = None;
        }
        self.put(key, range);
    }
    /// Set or with None clear `key`'s out point. An out point before the in
    /// point clears the in point.
    pub fn set_out(&mut self, key: &ClipKey, number: Option<u64>) {
        let mut range = self.get(key);
        range.end = number;
        if number.is_some_and(|n| range.start.is_some_and(|s| s > n)) {
            range.start = None;
        }
        self.put(key, range);
    }
    /// Clear both of `key`'s points.
    pub fn clear(&mut self, key: &ClipKey) {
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
    fn put(&mut self, key: &ClipKey, range: InOut) {
        if range.is_full() {
            self.0.remove(key);
        } else {
            self.0.insert(key.clone(), range);
        }
    }
    pub fn iter(&self) -> impl Iterator<Item = (&ClipKey, InOut)> {
        self.0.iter().map(|(key, range)| (key, *range))
    }
    /// The queued frames outside their clip's in and out points.
    pub fn outside(&self, queue: &Queue) -> HashSet<FrameId> {
        if self.0.is_empty() {
            return HashSet::new();
        }
        queue
            .sequences()
            .iter()
            .filter_map(|sequence| {
                let key = ClipKey::of(queue, sequence.members.first()?.id)?;
                let range = self.0.get(&key)?;
                Some(
                    sequence
                        .members
                        .iter()
                        .filter(move |m| !range.contains(m.number))
                        .map(|m| m.id),
                )
            })
            .flatten()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::queue::{Added, Candidate};
    use std::path::PathBuf;
    use vkraw_core::source::FrameSource;

    #[test]
    fn points_cross_by_clearing_the_other_and_a_full_range_is_dropped() {
        let key = ClipKey::File("/clips/a.braw".into());
        let mut ranges = ClipRanges::default();
        ranges.set_in(&key, Some(10));
        ranges.set_out(&key, Some(20));
        let range = ranges.get(&key);
        assert_eq!((range.start, range.end), (Some(10), Some(20)));
        assert!(!range.contains(9) && range.contains(10) && range.contains(20));
        assert!(!range.contains(21));
        // An in point past the out point starts a new range to the end.
        ranges.set_in(&key, Some(25));
        assert_eq!(
            ranges.get(&key),
            InOut {
                start: Some(25),
                end: None
            }
        );
        // An out point before the in point ends a range from the start.
        ranges.set_out(&key, Some(5));
        assert_eq!(
            ranges.get(&key),
            InOut {
                start: None,
                end: Some(5)
            }
        );
        ranges.set_out(&key, None);
        assert_eq!(ranges.iter().count(), 0, "a cleared range is not held");
        ranges.set_in(&key, Some(2));
        ranges.set_out(&key, Some(3));
        ranges.clear(&key);
        assert_eq!(ranges.get(&key), InOut::default());
    }

    #[test]
    fn frames_outside_a_clips_range_are_listed_and_other_clips_are_whole() {
        let mut queue = Queue::new();
        let mut add = |path: &str, index: u32| {
            let Added::New(id) = queue.add(Candidate {
                located: PathBuf::from(path),
                source: FrameSource::clip_frame(path, index),
            }) else {
                panic!("added once")
            };
            id
        };
        let a: Vec<_> = (0..6).map(|i| add("/s/a.braw", i)).collect();
        let b: Vec<_> = (0..3).map(|i| add("/s/b.braw", i)).collect();
        let mut ranges = ClipRanges::default();
        assert!(ranges.outside(&queue).is_empty());
        let key = ClipKey::File("/s/a.braw".into());
        ranges.set_in(&key, Some(1));
        ranges.set_out(&key, Some(3));
        let outside = ranges.outside(&queue);
        assert_eq!(outside, HashSet::from([a[0], a[4], a[5]]));
        assert!(b.iter().all(|f| !outside.contains(f)));
        queue.remove(&a);
        assert!(ranges.retain_in_queue(&queue));
        assert_eq!(ranges.iter().count(), 0);
        assert!(!ranges.retain_in_queue(&queue));
    }
}
