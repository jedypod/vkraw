//! Playback of the viewed clip or sequence: J, K and L, the time bar's
//! buttons and the status line's meter. The state machine is
//! [`vkraw_app::playback`]; frames develop ahead in the coordinator's
//! playback lane with the scrubbing development, and pausing develops the
//! frame shown in full at once.
//!
//! Dragging through a clip (the time bar or the image) or stepping through
//! it quickly develops in the same lane: the frame under the pointer joins
//! the lane, frames already developing finish, and each arriving frame the
//! pointer reached later than the one shown replaces it. When the drag
//! ends, the frame it ended on develops in full.
use super::{Level, VKrawApp};
use crate::viewer_ui::{Mark, Meter, Transport, ViewerShared};
use eframe::egui;
use std::{collections::HashMap, sync::Arc, time::Instant};
use vkraw_app::{
    clip_exposure::ClipKey,
    clip_range::InOut,
    coordinator::{PlaybackEvent, PlaybackRequest, PreviewImage},
    playback::{Direction, Playback, Shown, Slot},
    queue::FrameId,
    sequence::{Key, Sequence},
    settings::Effective,
};
use vkraw_core::{prores::FrameRate, source};

/// Frames developed ahead of the playhead, and at once.
const AHEAD: usize = 8;
const WORKERS: usize = 3;

pub(crate) struct Playing {
    playback: Playback<Arc<PreviewImage>>,
    sequence: Arc<Sequence<FrameId>>,
    /// The settings the lane develops with, and their revision.
    processing_key: Option<u64>,
    revision: u64,
    /// The frames last asked of the lane.
    requested: Vec<FrameId>,
    /// The clip's in and out points the timeline was built with.
    range: InOut,
}

/// A drag through a clip, developing in the playback lane.
pub(crate) struct Dragging {
    sequence: Key,
    processing_key: u64,
    revision: u64,
    /// The frame last asked of the lane.
    target: Option<FrameId>,
    /// When each frame still developing was reached, counting targets.
    reached: HashMap<FrameId, u64>,
    targets: u64,
    /// When the frame shown was reached.
    shown: u64,
}

impl VKrawApp {
    /// While `scrubbing`, develop the viewer's target through the playback
    /// lane with `effective` (the scrub development) and return true; the
    /// preview request then waits until the drag ends.
    pub(crate) fn update_drag(
        &mut self,
        viewer: &mut ViewerShared,
        scrubbing: bool,
        effective: Option<&Effective>,
    ) -> bool {
        let target = viewer.state.target().map(|t| t.frame);
        let (true, false, Some(effective), Some(frame), Some(sequence)) = (
            scrubbing,
            self.is_playing(),
            effective,
            target,
            viewer.sequence.as_ref(),
        ) else {
            self.end_drag();
            return false;
        };
        let Some(source) = self.queue.frame(frame).map(|f| f.source.clone()) else {
            self.end_drag();
            return false;
        };
        let key = effective.processing_key();
        let same = self
            .dragging
            .as_ref()
            .is_some_and(|d| d.sequence == sequence.key && d.processing_key == key);
        if !same {
            // A full preview of the frame before the drag would compete
            // with the drag's frames.
            if self.dragging.is_none() {
                self.coordinator.cancel_preview();
            }
            self.dragging = Some(Dragging {
                sequence: sequence.key.clone(),
                processing_key: key,
                revision: viewer.state.next_revision(),
                target: None,
                reached: HashMap::new(),
                targets: 0,
                shown: 0,
            });
        }
        let dragging = self.dragging.as_mut().expect("dragging");
        if dragging.target != Some(frame) {
            dragging.target = Some(frame);
            dragging.targets += 1;
            dragging.reached.insert(frame, dragging.targets);
            self.coordinator.request_playback(PlaybackRequest {
                revision: dragging.revision,
                effective: effective.clone(),
                frames: vec![(frame, source)],
                workers: WORKERS,
                finish_running: true,
            });
        }
        true
    }
    #[cfg(test)]
    pub(crate) fn is_dragging(&self) -> bool {
        self.dragging.is_some()
    }
    /// Stop developing frames for a drag; the target then develops in full.
    pub(crate) fn end_drag(&mut self) {
        if self.dragging.take().is_some() {
            self.coordinator.cancel_playback();
        }
    }
    /// Show a frame developed for the drag if the pointer reached it later
    /// than the frame shown. Returns false for events of no drag.
    fn on_drag_frame(&mut self, event: &PlaybackEvent) -> bool {
        let Some(dragging) = &mut self.dragging else {
            return false;
        };
        match event {
            PlaybackEvent::Ready(image) if image.revision == dragging.revision => {
                let reached = dragging.reached.get(&image.frame).copied().unwrap_or(0);
                if reached <= dragging.shown {
                    return true;
                }
                dragging.shown = reached;
                dragging.reached.retain(|_, r| *r > reached);
                if let Some(f) = self.queue.frame(image.frame) {
                    let target = vkraw_app::viewer::ViewTarget {
                        frame: image.frame,
                        name: f.name(),
                        source: f.source.clone(),
                    };
                    let mut viewer = self.viewer.lock().unwrap();
                    viewer.state.show_passing(image.clone(), target);
                }
                true
            }
            PlaybackEvent::Failed {
                revision,
                frame,
                message,
            } if *revision == dragging.revision => {
                if dragging.target == Some(*frame) {
                    self.info(Level::Warning, format!("Frame not developed: {message}"));
                }
                true
            }
            // A frame of an earlier drag or playback.
            _ => true,
        }
    }
    /// Act on a J, K or L press or a time bar button.
    pub(crate) fn transport(&mut self, command: Transport, viewer: &mut ViewerShared) {
        match command {
            Transport::Pause => self.stop_playback(viewer),
            Transport::Play(direction) => {
                if let Some(playing) = &mut self.playing
                    && Some(&playing.sequence.key) == viewer.sequence.as_ref().map(|s| &s.key)
                {
                    playing.playback.play(direction);
                    playing.requested.clear();
                } else {
                    self.start_playback(viewer, direction);
                }
            }
        }
    }
    fn start_playback(&mut self, viewer: &mut ViewerShared, direction: Direction) {
        self.end_drag();
        self.stop_playback(viewer);
        let (Some(sequence), Some(current)) = (
            viewer.sequence.clone(),
            viewer.state.target().map(|t| t.frame),
        ) else {
            return;
        };
        let range = self.range_of(&sequence);
        let slots = self.slots(&sequence, range);
        // From outside the in and out points, playback starts at the one
        // it moves away from: the slot before it wraps there.
        let playhead = slots
            .iter()
            .position(|s| matches!(s, Slot::Frame(id, _) if *id == current))
            .unwrap_or(match direction {
                Direction::Forward => slots.len().saturating_sub(1),
                Direction::Reverse => 0,
            });
        let rate = self.playback_rate(&sequence);
        match Playback::new(slots, playhead, rate, AHEAD) {
            Ok(mut playback) => {
                playback.play(direction);
                self.playing = Some(Playing {
                    playback,
                    sequence,
                    processing_key: None,
                    revision: 0,
                    requested: Vec::new(),
                    range,
                });
            }
            Err(e) => self.info(Level::Warning, format!("Cannot play: {e:#}")),
        }
    }
    /// Stop where playback is and develop the frame shown in full.
    pub(crate) fn stop_playback(&mut self, viewer: &mut ViewerShared) {
        viewer.playing = None;
        viewer.meter = None;
        viewer.blank = false;
        if self.playing.take().is_none() {
            return;
        }
        self.coordinator.cancel_playback();
        let frame = viewer.state.target().map(|t| t.frame);
        // No settle wait: the full development starts at once.
        self.browse_target = frame;
        self.browse_until = None;
        // The queue follows to the frame shown, unless the user chose another.
        if self.queue_view.active == self.synced_target
            && let Some(frame) = frame
        {
            self.queue_view.navigate(&self.queue, frame);
            self.synced_target = Some(frame);
        }
    }
    pub(crate) fn is_playing(&self) -> bool {
        self.playing.is_some()
    }
    /// Keep frames developing ahead and show the next one when it is due.
    pub(crate) fn update_playback(&mut self, ctx: &egui::Context, viewer: &mut ViewerShared) {
        let Some(first) = self.playing.as_ref().map(|p| p.sequence.members[0].id) else {
            return;
        };
        let Some(effective) = self.scrub_effective(first) else {
            self.stop_playback(viewer);
            return;
        };
        let Some(playing) = &mut self.playing else {
            return;
        };
        let key = effective.processing_key();
        if playing.processing_key != Some(key) {
            playing.processing_key = Some(key);
            playing.revision = viewer.state.next_revision();
            playing.playback.discard_ready();
            playing.requested.clear();
        }
        let wanted = playing.playback.wanted();
        let ids: Vec<FrameId> = wanted.iter().map(|(id, _)| *id).collect();
        if ids != playing.requested {
            playing.requested = ids;
            self.coordinator.request_playback(PlaybackRequest {
                revision: playing.revision,
                effective,
                frames: wanted,
                workers: WORKERS,
                finish_running: false,
            });
        }
        let now = Instant::now();
        match playing.playback.tick(now) {
            Some(Shown::Frame(image)) => {
                viewer.blank = false;
                if let Some(f) = self.queue.frame(image.frame) {
                    let target = vkraw_app::viewer::ViewTarget {
                        frame: image.frame,
                        name: f.name(),
                        source: f.source.clone(),
                    };
                    viewer.set_target(Some(target.clone()), Some(playing.sequence.clone()));
                    viewer.state.restore_cached(image, target);
                }
            }
            Some(Shown::Black) => viewer.blank = true,
            None => {}
        }
        viewer.playing = playing.playback.playing();
        viewer.meter = Some(Meter {
            fps: playing.playback.fps(),
            target: playing.playback.rate().fps(),
        });
        // A frame that arrives wakes the window through the coordinator.
        if let Some(due) = playing.playback.next_due(now) {
            ctx.request_repaint_after(due);
        }
    }
    pub(crate) fn on_playback(&mut self, event: PlaybackEvent) {
        if self.on_drag_frame(&event) {
            return;
        }
        let Some(playing) = &mut self.playing else {
            return;
        };
        match event {
            PlaybackEvent::Ready(image) => {
                if Some(image.processing_key) == playing.processing_key {
                    playing.playback.insert(image.frame, image);
                }
            }
            PlaybackEvent::Failed {
                revision, message, ..
            } if revision == playing.revision => {
                let shared = self.viewer.clone();
                self.stop_playback(&mut shared.lock().unwrap());
                self.info(Level::Warning, format!("Playback stopped: {message}"));
            }
            PlaybackEvent::Failed { .. } => {}
        }
    }
    /// The sequence's frames in order, within its in and out points; a
    /// still sequence's missing numbers are gaps, shown black as a movie
    /// export fills them.
    fn slots(&self, sequence: &Sequence<FrameId>, range: InOut) -> Vec<Slot> {
        let mut slots = Vec::new();
        let mut previous: Option<u64> = None;
        for member in sequence.members.iter().filter(|m| range.contains(m.number)) {
            if !sequence.key.clip
                && let Some(previous) = previous
            {
                let missing = member.number.saturating_sub(previous + 1);
                slots.extend((0..missing).map(|_| Slot::Gap));
            }
            previous = Some(member.number);
            if let Some(f) = self.queue.frame(member.id) {
                slots.push(Slot::Frame(member.id, f.source.clone()));
            }
        }
        slots
    }
    /// The in and out points of `sequence`.
    fn range_of(&self, sequence: &Sequence<FrameId>) -> InOut {
        sequence
            .members
            .first()
            .and_then(|m| ClipKey::of(&self.queue, m.id))
            .map(|key| self.clip_ranges.get(&key))
            .unwrap_or_default()
    }
    /// The viewed clip's in and out points as member indices, for the time
    /// bar.
    pub(crate) fn viewed_in_out(&self, viewer: &ViewerShared) -> [Option<usize>; 2] {
        let Some(sequence) = &viewer.sequence else {
            return [None; 2];
        };
        let range = self.range_of(sequence);
        let members = &sequence.members;
        [
            range
                .start
                .and_then(|n| members.iter().position(|m| m.number >= n)),
            range
                .end
                .and_then(|n| members.iter().rposition(|m| m.number <= n)),
        ]
    }
    /// Set or clear the viewed clip's in or out point. Playback carries on
    /// within the new points.
    pub(crate) fn mark(&mut self, mark: Mark, viewer: &mut ViewerShared) {
        let Some(key) = viewer
            .sequence
            .as_ref()
            .and_then(|s| ClipKey::of(&self.queue, s.members.first()?.id))
        else {
            return;
        };
        match mark {
            Mark::In(number) => self.clip_ranges.set_in(&key, number),
            Mark::Out(number) => self.clip_ranges.set_out(&key, number),
            Mark::Clear => self.clip_ranges.clear(&key),
        }
        if let Some(direction) = viewer.playing
            && let Some(playing) = &self.playing
            && let Some(sequence) = viewer.sequence.clone()
            && playing.range != self.range_of(&sequence)
        {
            self.start_playback(viewer, direction);
        }
    }
    /// The project rate, or the clip's own when it records one and the
    /// project says to use it.
    fn playback_rate(&mut self, sequence: &Sequence<FrameId>) -> FrameRate {
        let global = FrameRate::from_fps(self.settings.fps)
            .or_else(|_| FrameRate::new(24, 1))
            .expect("24 fps is a valid rate");
        if !self.settings.use_clip_fps || !sequence.key.clip {
            return global;
        }
        let rate = *self
            .clip_rates
            .entry(sequence.key.clone())
            .or_insert_with(|| clip_rate(sequence, &self.queue));
        rate.unwrap_or(global)
    }
}
/// The rate a clip records, opening it once.
fn clip_rate(sequence: &Sequence<FrameId>, queue: &vkraw_app::queue::Queue) -> Option<FrameRate> {
    let frame = queue.frame(sequence.members.first()?.id)?;
    let (numerator, denominator) = source::open_clip(&frame.source.path).ok()?.summary().fps;
    FrameRate::new(numerator, denominator).ok()
}
/// What playback needs of a clip it has played before.
pub(crate) type ClipRates = std::collections::HashMap<Key, Option<FrameRate>>;
