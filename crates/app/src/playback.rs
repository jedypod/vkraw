//! Playback of a clip or sequence: which frames to develop ahead, when the
//! next one is shown and how fast playback runs. Pure: the caller passes the
//! time and the frames as they finish developing ([`T`], the developed image
//! in the application), and shows what [`Playback::tick`] returns.
//!
//! Every frame is shown, in order: the playhead moves only to a frame that is
//! ready, and never sooner than its deadline. Deadlines are fixed
//! (`anchor + n × interval`, in exact rational time), so presenting on a
//! display's refresh does not round each interval up to the next refresh; a
//! frame later than one interval re-anchors the clock there. The ends wrap.
use crate::queue::FrameId;
use anyhow::{Result, ensure};
use std::{
    collections::{HashMap, VecDeque},
    time::{Duration, Instant},
};
use vkraw_core::{prores::FrameRate, source::FrameSource};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Forward,
    Reverse,
}
/// One position on the timeline: a queued frame, or a missing frame of a
/// still sequence, shown black as a movie export fills it.
#[derive(Clone, Debug, PartialEq)]
pub enum Slot {
    Frame(FrameId, FrameSource),
    Gap,
}
/// What to show for the frame the playhead moved to.
#[derive(Clone, Debug, PartialEq)]
pub enum Shown<T> {
    Frame(T),
    Black,
}
/// How long the playback meter averages over.
const METER: Duration = Duration::from_secs(1);

pub struct Playback<T> {
    slots: Vec<Slot>,
    playhead: usize,
    direction: Direction,
    playing: bool,
    rate: FrameRate,
    /// Frames wanted ahead of the playhead.
    ahead: usize,
    ready: HashMap<FrameId, T>,
    /// The time the clock was anchored and the frames shown since.
    clock: Option<(Instant, u64)>,
    shown: VecDeque<Instant>,
}
impl<T: Clone> Playback<T> {
    /// Paused at `playhead` of `slots`, playing at `rate` with `ahead`
    /// frames developed ahead.
    pub fn new(slots: Vec<Slot>, playhead: usize, rate: FrameRate, ahead: usize) -> Result<Self> {
        ensure!(playhead < slots.len(), "playhead outside the timeline");
        ensure!(ahead > 0, "playback needs a frame ahead");
        Ok(Self {
            slots,
            playhead,
            direction: Direction::Forward,
            playing: false,
            rate,
            ahead,
            ready: HashMap::new(),
            clock: None,
            shown: VecDeque::new(),
        })
    }
    pub fn playhead(&self) -> usize {
        self.playhead
    }
    pub fn playing(&self) -> Option<Direction> {
        self.playing.then_some(self.direction)
    }
    /// Start or turn around; the next frame shows as soon as it is ready.
    pub fn play(&mut self, direction: Direction) {
        if self.direction != direction {
            self.ready.clear();
        }
        self.direction = direction;
        self.playing = true;
        self.restart_clock();
    }
    /// Stop at the frame shown; frames developed ahead are dropped.
    pub fn pause(&mut self) {
        self.playing = false;
        self.ready.clear();
        self.restart_clock();
    }
    pub fn set_rate(&mut self, rate: FrameRate) {
        self.rate = rate;
        self.clock = None;
    }
    /// Frames developed for other settings are no longer wanted.
    pub fn discard_ready(&mut self) {
        self.ready.clear();
    }
    /// The frames to develop next, in display order, that are not ready:
    /// none while paused.
    pub fn wanted(&self) -> Vec<(FrameId, FrameSource)> {
        self.window()
            .filter_map(|i| match &self.slots[i] {
                Slot::Frame(id, source) if !self.ready.contains_key(id) => {
                    Some((*id, source.clone()))
                }
                _ => None,
            })
            .collect()
    }
    /// Keep a developed frame if it is still wanted; returns whether it was.
    pub fn insert(&mut self, frame: FrameId, image: T) -> bool {
        let wanted = self
            .window()
            .any(|i| matches!(&self.slots[i], Slot::Frame(id, _) if *id == frame));
        if wanted {
            self.ready.insert(frame, image);
        }
        wanted
    }
    /// Move to the next frame when it is ready and due at `now`.
    pub fn tick(&mut self, now: Instant) -> Option<Shown<T>> {
        if !self.playing {
            return None;
        }
        let next = self.step(self.playhead);
        let shown = match &self.slots[next] {
            Slot::Gap => Shown::Black,
            Slot::Frame(id, _) => Shown::Frame(self.ready.get(id)?.clone()),
        };
        self.clock = match self.clock {
            None => Some((now, 1)),
            Some((anchor, frames)) => {
                let due = anchor + self.after(frames);
                if now < due {
                    return None;
                }
                if now >= due + self.after(1) {
                    Some((now, 1))
                } else {
                    Some((anchor, frames + 1))
                }
            }
        };
        self.playhead = next;
        if let Slot::Frame(id, _) = &self.slots[next] {
            self.ready.remove(id);
        }
        let window: Vec<_> = self.window().collect();
        self.ready.retain(|id, _| {
            window
                .iter()
                .any(|&i| matches!(&self.slots[i], Slot::Frame(f, _) if f == id))
        });
        self.shown.push_back(now);
        while self.shown.front().is_some_and(|&t| now - t > METER) {
            self.shown.pop_front();
        }
        Some(shown)
    }
    /// How long after `now` the next frame is due, when it is ready; None
    /// when nothing is due without a new frame.
    pub fn next_due(&self, now: Instant) -> Option<Duration> {
        if !self.playing {
            return None;
        }
        if let Slot::Frame(id, _) = &self.slots[self.step(self.playhead)]
            && !self.ready.contains_key(id)
        {
            return None;
        }
        Some(match self.clock {
            None => Duration::ZERO,
            Some((anchor, frames)) => (anchor + self.after(frames)).saturating_duration_since(now),
        })
    }
    /// Frames shown per second over the last second, once two were shown.
    pub fn fps(&self) -> Option<f64> {
        let (first, last) = (self.shown.front()?, self.shown.back()?);
        let span = (*last - *first).as_secs_f64();
        (self.shown.len() > 1 && span > 0.).then(|| (self.shown.len() - 1) as f64 / span)
    }
    pub fn rate(&self) -> FrameRate {
        self.rate
    }

    fn restart_clock(&mut self) {
        self.clock = None;
        self.shown.clear();
    }
    /// `frames` intervals, exactly.
    fn after(&self, frames: u64) -> Duration {
        let nanos = u128::from(frames) * 1_000_000_000 * u128::from(self.rate.denominator())
            / u128::from(self.rate.numerator());
        Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
    }
    fn step(&self, i: usize) -> usize {
        let n = self.slots.len();
        match self.direction {
            Direction::Forward => (i + 1) % n,
            Direction::Reverse => (i + n - 1) % n,
        }
    }
    /// The slots ahead of the playhead, nearest first, while playing; at
    /// most every other slot once.
    fn window(&self) -> impl Iterator<Item = usize> + '_ {
        let count = match self.playing {
            true => self.ahead.min(self.slots.len() - 1),
            false => 0,
        };
        std::iter::successors(Some(self.step(self.playhead)), |&i| Some(self.step(i))).take(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slots(n: u64) -> Vec<Slot> {
        (0..n)
            .map(|i| Slot::Frame(i, FrameSource::clip_frame("/clip.braw", i as u32)))
            .collect()
    }
    fn ids(wanted: &[(FrameId, FrameSource)]) -> Vec<FrameId> {
        wanted.iter().map(|(id, _)| *id).collect()
    }
    fn rate(fps: u32) -> FrameRate {
        FrameRate::new(fps, 1).unwrap()
    }
    fn ms(m: u64) -> Duration {
        Duration::from_millis(m)
    }

    #[test]
    fn wants_the_frames_ahead_in_the_play_direction_wrapping_at_the_ends() {
        let mut p = Playback::<u64>::new(slots(10), 8, rate(24), 4).unwrap();
        assert!(p.wanted().is_empty(), "nothing while paused");
        p.play(Direction::Forward);
        assert_eq!(ids(&p.wanted()), [9, 0, 1, 2]);
        assert!(p.insert(0, 0));
        assert!(!p.insert(5, 5), "outside the window");
        assert_eq!(ids(&p.wanted()), [9, 1, 2]);
        p.play(Direction::Reverse);
        assert_eq!(ids(&p.wanted()), [7, 6, 5, 4]);
        // A short timeline wants every other frame once.
        let mut short = Playback::<u64>::new(slots(3), 0, rate(24), 8).unwrap();
        short.play(Direction::Forward);
        assert_eq!(ids(&short.wanted()), [1, 2]);
    }

    #[test]
    fn shows_every_frame_in_order_only_once_ready() {
        let t0 = Instant::now();
        let mut p = Playback::new(slots(4), 0, rate(24), 2).unwrap();
        p.play(Direction::Forward);
        assert_eq!(p.tick(t0), None, "frame 1 not ready");
        assert_eq!(p.next_due(t0), None);
        p.insert(2, 20);
        assert_eq!(p.tick(t0), None, "frame 2 cannot skip frame 1");
        p.insert(1, 10);
        assert_eq!(p.next_due(t0), Some(Duration::ZERO));
        assert_eq!(p.tick(t0), Some(Shown::Frame(10)));
        assert_eq!(p.playhead(), 1);
        // Frame 2 waits for its deadline.
        assert_eq!(p.tick(t0 + ms(20)), None);
        assert_eq!(
            p.next_due(t0 + ms(20)),
            Some(Duration::from_nanos(21_666_666))
        );
        assert_eq!(p.tick(t0 + ms(42)), Some(Shown::Frame(20)));
        assert_eq!(ids(&p.wanted()), [3, 0]);
    }

    #[test]
    fn fixed_deadlines_keep_the_rate_on_a_display_refresh() {
        // 24 fps on a 60 Hz display: rounding each interval up to the next
        // refresh would give 20 fps.
        let t0 = Instant::now();
        let mut p = Playback::new(slots(100), 0, rate(24), 8).unwrap();
        p.play(Direction::Forward);
        let mut times = Vec::new();
        for refresh in 0..600u64 {
            let now = t0 + Duration::from_nanos(refresh * 1_000_000_000 / 60);
            for (id, _) in p.wanted() {
                p.insert(id, id);
            }
            if p.tick(now).is_some() {
                times.push(now);
            }
        }
        // Ten seconds: 240 frames, the clock never drifting a frame.
        assert!((239..=241).contains(&times.len()), "{}", times.len());
        let fps = p.fps().unwrap();
        assert!((23.5..24.5).contains(&fps), "{fps}");
    }

    #[test]
    fn a_stall_re_anchors_the_clock_instead_of_catching_up() {
        let t0 = Instant::now();
        let mut p = Playback::new(slots(10), 0, rate(25), 4).unwrap();
        p.play(Direction::Forward);
        p.insert(1, 1);
        assert!(p.tick(t0).is_some());
        // Frame 2 arrives 200 ms late, then frame 3 at once: 3 still waits
        // a whole interval after 2 rather than following immediately.
        p.insert(2, 2);
        assert!(p.tick(t0 + ms(200)).is_some());
        p.insert(3, 3);
        assert_eq!(p.tick(t0 + ms(201)), None);
        assert!(p.tick(t0 + ms(240)).is_some());
    }

    #[test]
    fn gaps_show_black_without_a_develop() {
        let t0 = Instant::now();
        let mut s = slots(3);
        s.insert(1, Slot::Gap);
        let mut p = Playback::<u64>::new(s, 0, rate(24), 4).unwrap();
        p.play(Direction::Forward);
        assert_eq!(ids(&p.wanted()), [1, 2]);
        assert_eq!(p.tick(t0), Some(Shown::Black));
        assert_eq!(p.playhead(), 1);
    }

    #[test]
    fn the_ends_wrap_and_frames_behind_the_playhead_are_dropped() {
        let t0 = Instant::now();
        let mut p = Playback::new(slots(3), 2, rate(10), 1).unwrap();
        p.play(Direction::Forward);
        p.insert(0, 0);
        assert_eq!(p.tick(t0), Some(Shown::Frame(0)));
        assert_eq!(p.playhead(), 0);
        p.play(Direction::Reverse);
        p.insert(2, 2);
        assert_eq!(p.tick(t0), Some(Shown::Frame(2)));
        assert_eq!(p.playhead(), 2);
        p.pause();
        assert_eq!(p.tick(t0 + ms(500)), None);
        assert!(p.wanted().is_empty());
    }
}
