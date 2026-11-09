//! Playback of the viewed clip or sequence: J, K and L, the time bar's
//! buttons and the status line's meter. The state machine is
//! [`vkraw_app::playback`]; frames develop ahead in the coordinator's
//! playback lane with the scrubbing development, and pausing develops the
//! frame shown in full at once.
use super::{Level, VKrawApp};
use crate::viewer_ui::{Meter, Transport, ViewerShared};
use eframe::egui;
use std::{sync::Arc, time::Instant};
use vkraw_app::{
    coordinator::{PlaybackEvent, PlaybackRequest, PreviewImage},
    playback::{Direction, Playback, Shown, Slot},
    queue::FrameId,
    sequence::{Key, Sequence},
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
}

impl VKrawApp {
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
        self.stop_playback(viewer);
        let (Some(sequence), Some(current)) = (
            viewer.sequence.clone(),
            viewer.state.target().map(|t| t.frame),
        ) else {
            return;
        };
        let slots = self.slots(&sequence);
        let Some(playhead) = slots
            .iter()
            .position(|s| matches!(s, Slot::Frame(id, _) if *id == current))
        else {
            return;
        };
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
    /// The sequence's frames in order; a still sequence's missing numbers
    /// are gaps, shown black as a movie export fills them.
    fn slots(&self, sequence: &Sequence<FrameId>) -> Vec<Slot> {
        let mut slots = Vec::new();
        let mut previous: Option<u64> = None;
        for member in &sequence.members {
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
