//! Bounded decode/develop/encode stages, with one shared compute pool.
//! Reservations live until output completion, covering queued frames as well.
mod planning;
mod preview_cache;
use preview_cache::Resume;
pub use preview_cache::{Boundary, CacheUse, StageKeys};

use crate::{
    backend::{ComputeBackend, CpuBackend, Output},
    develop::{self, DevelopOptions},
    encoding::{self, ExrSettings},
    image::{Interpolation, PixelAspect, RgbImage, Size},
    memory::{MemoryPolicy, format_bytes},
    raw::{self, RawFrame},
    source::{self, FrameSource, Identity},
    tiling::MemoryLimitedBackend,
};
use anyhow::{Result, ensure};
use std::{
    any::Any,
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

#[cfg(test)]
#[path = "../../../tests/support/dng.rs"]
mod test_dng;

#[derive(Debug, Clone)]
pub struct Job {
    pub input: FrameSource,
    pub output: PathBuf,
}
#[derive(Clone)]
pub struct ScheduleOptions {
    /// Ceiling resolved when the options were made. Admission enforces
    /// `memory_policy`, and frames are planned with the shared budget's
    /// current limit; explicit values remain a hard cap.
    /// Scheduled frames replace this value with
    /// [`SharedResources::memory_limit`] before planning; callers read it only
    /// to report the configured ceiling.
    pub memory_limit: usize,
    pub memory_policy: MemoryPolicy,
    pub max_inflight: usize,
    pub threads: usize,
    pub fail_fast: bool,
    pub cancellation: Arc<AtomicBool>,
}
impl Default for ScheduleOptions {
    fn default() -> Self {
        Self {
            memory_limit: MemoryPolicy::Auto.host_limit(),
            memory_policy: MemoryPolicy::Auto,
            max_inflight: 4,
            threads: std::thread::available_parallelism().map_or(1, usize::from),
            fail_fast: false,
            cancellation: Arc::new(AtomicBool::new(false)),
        }
    }
}
#[derive(Debug, Default)]
pub struct Timings {
    pub decode: Duration,
    pub demosaic: Duration,
    pub color: Duration,
    pub highlight: Option<Duration>,
    pub encode: Duration,
    pub warnings: Vec<String>,
    /// The steps the frame ran ([`crate::trace`]).
    pub trace: crate::trace::Trace,
}
#[derive(Debug)]
pub struct FrameReport {
    pub index: usize,
    pub job: Job,
    pub result: Result<Timings>,
}
pub struct BatchReport {
    pub frames: Vec<FrameReport>,
    pub peak_reserved_bytes: usize,
    pub peak_inflight: usize,
    pub elapsed: Duration,
}
#[derive(Default)]
struct State {
    bytes: usize,
    count: usize,
    exclusive: bool,
    peak_bytes: usize,
    peak_count: usize,
    workspaces: std::collections::BTreeMap<usize, usize>,
    /// Develop turns in the slot at once; each holds a workspace.
    lanes: usize,
    cache_bytes: usize,
    /// Host bytes charged to retained results. They are already allocated, so
    /// a live reading of available memory has subtracted them once already.
    retained: usize,
    /// The part of `retained` held by the preview cache.
    cached: usize,
    /// Requests blocked in admission.
    turns: Turns,
}
/// Batch and preview requests waiting for one resource. When both kinds
/// wait, admissions alternate, so neither can starve the other.
#[derive(Default)]
struct Turns {
    batch_waiting: usize,
    preview_waiting: usize,
    /// Whether the most recent admission was a preview.
    last_preview: bool,
}
impl Turns {
    fn waiting(&mut self, priority: Priority) -> &mut usize {
        match priority {
            Priority::Batch => &mut self.batch_waiting,
            Priority::Preview | Priority::Prefetch => &mut self.preview_waiting,
        }
    }
    fn enqueue(&mut self, priority: Priority) {
        *self.waiting(priority) += 1;
    }
    fn dequeue(&mut self, priority: Priority) {
        *self.waiting(priority) -= 1;
    }
    /// Whether a `priority` request must let the other kind go first.
    fn yields(&self, priority: Priority) -> bool {
        match priority {
            Priority::Preview | Priority::Prefetch => self.batch_waiting > 0 && self.last_preview,
            Priority::Batch => self.preview_waiting > 0 && !self.last_preview,
        }
    }
    fn admitted(&mut self, priority: Priority) {
        self.last_preview = priority != Priority::Batch;
    }
}
/// The error of a request cancelled while it waited or before it started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;
impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}
impl std::error::Error for Cancelled {}
/// One lease's charge: its own host bytes and its share of the workspace that
/// leases reuse in turn.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Share {
    host: usize,
    workspace: usize,
}
impl Share {
    fn total(self) -> usize {
        self.host + self.workspace
    }
}
impl State {
    /// Shared storage is charged once per develop turn: the largest active
    /// workspace for each turn in the slot, or the backend cache, whichever
    /// is larger.
    fn shared(&self) -> usize {
        self.working().max(self.cache_bytes)
    }
    fn working(&self) -> usize {
        self.active() * self.lanes.max(1)
    }
    fn active(&self) -> usize {
        self.workspaces.last_key_value().map_or(0, |(n, _)| *n)
    }
    /// Move one lease's charge from `from` to `to`; `None` admits a new lease
    /// or releases one. Admission, resize, retention and drop all go through
    /// here, so a reverse move restores the reservation exactly.
    fn reshare(&mut self, from: Option<Share>, to: Option<Share>) {
        let previous = self.shared();
        if let Some(from) = from {
            let count = self.workspaces.get_mut(&from.workspace).unwrap();
            *count -= 1;
            if *count == 0 {
                self.workspaces.remove(&from.workspace);
            }
        }
        if let Some(to) = to {
            *self.workspaces.entry(to.workspace).or_default() += 1;
        }
        let host = |share: Option<Share>| share.map_or(0, |s| s.host);
        self.bytes = self.bytes + host(to) + self.shared() - host(from) - previous;
    }
}
/// A fixed policy is a hard cap; an automatic one is read live by
/// [`Budget::ceiling`], so no stale measurement is kept.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Limits {
    inflight: usize,
    policy: MemoryPolicy,
}
struct Budget {
    state: Mutex<State>,
    changed: Condvar,
    /// Changed only while no processing lease is admitted.
    limits: Mutex<Limits>,
    available: fn() -> Option<usize>,
    /// Frames kept between previews, charged as retained bytes. Lock order:
    /// the cache, then the state.
    cache: Mutex<preview_cache::Cache>,
}
pub(crate) struct Lease {
    budget: Arc<Budget>,
    share: Share,
    exclusive: bool,
    /// Cancellation of the request that owns this lease.
    cancel: Arc<AtomicBool>,
    /// Processing leases count against the in-flight limit; retained results
    /// ([`Retention`]) are charged without occupying a frame slot.
    counted: bool,
    priority: Priority,
}
impl Lease {
    /// Refine one decoded frame before it can allocate its data-dependent graph.
    /// Only the decoder producer calls this, so growing a lease cannot deadlock
    /// with another growing decoder. Processing/encoding leases can finish while
    /// this producer waits; the decoded CFA stays covered by its original lease.
    fn resize_decoded(
        &mut self,
        bytes: usize,
        workspace: usize,
        release_cache: impl Fn(),
    ) -> Result<()> {
        if self.exclusive {
            return self.resolve_exclusive(bytes, workspace);
        }
        ensure!(workspace <= bytes, "workspace exceeds frame reservation");
        let limits = self.budget.limits();
        if let MemoryPolicy::Fixed(limit) = limits.policy {
            ensure!(
                bytes <= limit,
                "{}",
                floor_error("decoded frame", bytes, limit)
            );
        }
        let resized = Share {
            host: bytes - workspace,
            workspace,
        };
        let mut s = self.budget.state.lock().unwrap();
        loop {
            ensure!(!self.cancel.load(Ordering::Relaxed), Cancelled);
            let limit = self.budget.ceiling(limits, &s, self.share.total());
            s.reshare(Some(self.share), Some(resized));
            if s.bytes <= limit {
                s.peak_bytes = s.peak_bytes.max(s.bytes);
                self.share = resized;
                self.budget.changed.notify_all();
                return Ok(());
            }
            s.reshare(Some(resized), Some(self.share));
            ensure!(self.priority != Priority::Prefetch, "no room to prefetch");
            // Cached preview frames give way before anything waits.
            if s.cached > 0 {
                drop(s);
                self.budget.cache_evict();
                s = self.budget.state.lock().unwrap();
                continue;
            }
            // With this decoder as the sole lease, backend cache is idle.
            if s.count == 1 && s.cache_bytes > 0 {
                drop(s);
                release_cache();
                self.budget.set_cache(0);
                s = self.budget.state.lock().unwrap();
                continue;
            }
            ensure!(
                s.count > 1,
                "decoded frame requires {}, available memory budget is {}",
                format_bytes(bytes),
                format_bytes(limit)
            );
            s = self
                .budget
                .changed
                .wait_timeout(s, Duration::from_millis(100))
                .unwrap()
                .0;
        }
    }
    /// End unknown-size decode exclusivity without dropping frame admission.
    /// The decoder still owns the sole lease, so storage can be reclassified
    /// from a full-budget reservation to host bytes and one shared workspace.
    fn resolve_exclusive(&mut self, bytes: usize, workspace: usize) -> Result<()> {
        ensure!(self.exclusive, "frame reservation is not exclusive");
        ensure!(workspace <= bytes, "workspace exceeds frame reservation");
        ensure!(
            bytes <= self.share.total(),
            "resolved frame exceeds its decode reservation"
        );
        let mut s = self.budget.state.lock().unwrap();
        let host = bytes - workspace;
        ensure!(
            host <= s.bytes.saturating_sub(workspace.max(s.cache_bytes)),
            "resolved frame and retained cache exceed the decode reservation"
        );
        let resolved = Share { host, workspace };
        s.reshare(Some(self.share), Some(resolved));
        s.exclusive = false;
        self.share = resolved;
        self.exclusive = false;
        self.budget.changed.notify_all();
        Ok(())
    }
}
impl Lease {
    /// Reduce this reservation to `bytes` of host storage for a result that is
    /// kept after processing. It releases its workspace share and its frame
    /// slot; it never grows, so it cannot wait.
    fn into_retention(mut self, bytes: usize) -> Result<Retention> {
        ensure!(!self.exclusive, "frame reservation is still exclusive");
        let mut s = self.budget.state.lock().unwrap();
        let bytes = bytes.min(self.share.total());
        let retained = Share {
            host: bytes,
            workspace: 0,
        };
        s.reshare(Some(self.share), Some(retained));
        if self.counted {
            s.count -= 1;
        } else {
            s.retained -= self.share.host;
        }
        s.retained += bytes;
        self.share = retained;
        self.counted = false;
        self.budget.changed.notify_all();
        drop(s);
        Ok(Retention { lease: self })
    }
}
/// Host storage charged for a developed result held after processing, such as
/// a viewer's float image. Dropping it releases the charge.
pub struct Retention {
    lease: Lease,
}
impl Retention {
    pub fn bytes(&self) -> usize {
        self.lease.share.host
    }
}
impl Budget {
    fn limits(&self) -> Limits {
        *self.limits.lock().unwrap()
    }
    /// The ceiling that `s.bytes` is charged against. An automatic policy
    /// re-reads host memory; retained results are both charged and absent from
    /// that reading, so they are added back rather than counted twice.
    /// In-flight leases stay counted twice, since they may not have allocated,
    /// except `own`: the requesting lease's share, which a resizing decoder
    /// has allocated and must not be charged against itself.
    fn ceiling(&self, limits: Limits, s: &State, own: usize) -> usize {
        match limits.policy {
            MemoryPolicy::Fixed(n) => n,
            MemoryPolicy::Auto => (self.available)().map_or(crate::memory::FALLBACK_BYTES, |n| {
                crate::memory::headroom(n.saturating_add(s.retained).saturating_add(own), 20)
            }),
        }
    }
    fn set_cache(&self, bytes: usize) {
        let mut s = self.state.lock().unwrap();
        self.charge_cache(&mut s, bytes);
    }
    /// Charge idle backend storage, or release it when keeping it would take
    /// the reservation above the hard limit.
    fn retain_cache(&self, bytes: usize, release: impl FnOnce()) {
        let mut s = self.state.lock().unwrap();
        let working = s.working();
        let previous = s.shared();
        if s.bytes - previous + working.max(bytes) <= self.ceiling(self.limits(), &s, 0) {
            self.charge_cache(&mut s, bytes);
            return;
        }
        drop(s);
        release();
        self.set_cache(0);
    }
    fn charge_cache(&self, s: &mut State, bytes: usize) {
        let working = s.working();
        let previous = s.shared();
        s.cache_bytes = bytes;
        let current = working.max(bytes);
        s.bytes = s.bytes - previous + current;
        s.peak_bytes = s.peak_bytes.max(s.bytes);
        self.changed.notify_all();
    }
    /// Charge `lanes` develop turns a workspace each. Adding a turn fails,
    /// changing nothing, when its workspace would exceed the ceiling.
    fn set_lanes(&self, lanes: usize) -> bool {
        let mut s = self.state.lock().unwrap();
        let (previous, before) = (s.shared(), s.lanes);
        s.lanes = lanes;
        let bytes = s.bytes - previous + s.shared();
        if lanes > before.max(1) && bytes > self.ceiling(self.limits(), &s, 0) {
            s.lanes = before;
            return false;
        }
        s.bytes = bytes;
        s.peak_bytes = s.peak_bytes.max(s.bytes);
        self.changed.notify_all();
        true
    }
    #[cfg(test)]
    fn acquire(self: &Arc<Self>, bytes: usize, exclusive: bool) -> Result<Lease> {
        self.acquire_workspace(bytes, 0, exclusive)
    }
    #[cfg(test)]
    fn acquire_workspace(
        self: &Arc<Self>,
        bytes: usize,
        workspace: usize,
        exclusive: bool,
    ) -> Result<Lease> {
        self.acquire_workspace_with_cache(bytes, workspace, exclusive, || {})
    }
    /// A batch acquisition that is never cancelled.
    #[cfg(test)]
    fn acquire_workspace_with_cache(
        self: &Arc<Self>,
        bytes: usize,
        workspace: usize,
        exclusive: bool,
        release_cache: impl Fn(),
    ) -> Result<Lease> {
        self.acquire_for(
            bytes,
            workspace,
            exclusive,
            release_cache,
            &Arc::new(AtomicBool::new(false)),
            Priority::Batch,
        )
    }
    fn acquire_for(
        self: &Arc<Self>,
        bytes: usize,
        workspace: usize,
        exclusive: bool,
        release_cache: impl Fn(),
        cancel: &Arc<AtomicBool>,
        priority: Priority,
    ) -> Result<Lease> {
        self.acquire_for_inner(
            bytes,
            workspace,
            exclusive,
            Some(&release_cache),
            cancel,
            priority,
        )
    }

    fn acquire_for_inner(
        self: &Arc<Self>,
        bytes: usize,
        workspace: usize,
        exclusive: bool,
        release_cache: Option<&dyn Fn()>,
        cancel: &Arc<AtomicBool>,
        priority: Priority,
    ) -> Result<Lease> {
        ensure!(workspace <= bytes, "workspace exceeds frame reservation");
        let limits = self.limits();
        // An exclusive request's bytes are a placeholder, clamped below.
        if let (MemoryPolicy::Fixed(limit), false) = (limits.policy, exclusive) {
            ensure!(bytes <= limit, "{}", floor_error("frame", bytes, limit));
        }
        let mut s = self.state.lock().unwrap();
        s.turns.enqueue(priority);
        let admitted: Result<(usize, usize)> = loop {
            if cancel.load(Ordering::Relaxed) {
                break Err(Cancelled.into());
            }
            // Refresh before commitments. All pending reservations remain charged
            // against this ceiling, so two decoder admissions cannot spend it twice.
            let available_limit = self.ceiling(limits, &s, 0);
            // Exclusive decode uses a placeholder for the room left under the
            // ceiling, not an estimate of the unknown frame. Refresh it after
            // every wait/cache eviction. Known-size requirements remain
            // immutable actual estimates.
            let bytes = if exclusive {
                bytes.min(available_limit.saturating_sub(s.bytes))
            } else {
                bytes
            };
            let workspace = workspace.min(bytes);
            // A larger workspace is charged once per develop turn.
            let shared = (workspace.max(s.active()) * s.lanes.max(1)).max(s.cache_bytes);
            let additional = bytes - workspace + shared - s.shared();
            // A prefetch takes free room or nothing: it never waits or evicts.
            // It is itself one of the preview requests waiting.
            if priority == Priority::Prefetch
                && (exclusive
                    || s.exclusive
                    || s.count >= limits.inflight
                    || s.turns.batch_waiting + s.turns.preview_waiting > 1
                    || additional > available_limit.saturating_sub(s.bytes))
            {
                break Err(anyhow::anyhow!("no room to prefetch"));
            }
            if let Some(release_cache) = release_cache
                && s.count == 0
                && s.cache_bytes > 0
                && (exclusive || additional > available_limit.saturating_sub(s.bytes))
            {
                // The last output can finish while admission is waiting. No
                // processing worker remains to trim a cache that blocks the
                // next frame, so recheck eviction on every admission attempt.
                // The decoder is the sole admission producer: with no leases,
                // releasing idle backend storage cannot race a new processor.
                drop(s);
                release_cache();
                self.set_cache(0);
                s = self.state.lock().unwrap();
                continue;
            }
            // Cached preview frames give way before a request waits or
            // fails, and before an unknown-size decode sizes its placeholder.
            if s.cached > 0 && (exclusive || additional > available_limit.saturating_sub(s.bytes)) {
                drop(s);
                self.cache_evict();
                s = self.state.lock().unwrap();
                continue;
            }
            if exclusive && s.count == 0 && bytes == 0 {
                break Err(if s.bytes > 0 {
                    anyhow::anyhow!(
                        "no available memory budget for unknown-size decode with {} retained by previews",
                        format_bytes(s.bytes)
                    )
                } else {
                    anyhow::anyhow!("no available memory budget for unknown-size decode")
                });
            }
            if s.count == 0 && bytes > available_limit {
                break Err(anyhow::anyhow!(
                    "frame requires {}, available memory budget is {}",
                    format_bytes(bytes),
                    format_bytes(available_limit)
                ));
            }
            // Without processing leases nothing else will finish, so retained
            // results (or an unreleasable backend workspace) that leave too
            // little room are an error, not a wait.
            if s.count == 0
                && s.bytes > 0
                && (s.cache_bytes == 0 || release_cache.is_none())
                && !exclusive
                && additional > available_limit.saturating_sub(s.bytes)
            {
                break Err(anyhow::anyhow!(
                    "frame requires {}, available memory budget is {} with {} retained by previews",
                    format_bytes(bytes),
                    format_bytes(available_limit),
                    format_bytes(s.bytes)
                ));
            }
            // Alternate when the other kind is also waiting.
            if !s.turns.yields(priority)
                && !s.exclusive
                && (!exclusive || s.count == 0)
                && s.count < limits.inflight
                && additional <= available_limit.saturating_sub(s.bytes)
            {
                break Ok((bytes, workspace));
            }
            s = self
                .changed
                .wait_timeout(s, Duration::from_millis(100))
                .unwrap()
                .0;
        };
        s.turns.dequeue(priority);
        // A request that leaves the queue may unblock the other kind.
        self.changed.notify_all();
        let (bytes, workspace) = admitted?;
        s.turns.admitted(priority);
        let share = Share {
            host: bytes - workspace,
            workspace,
        };
        s.reshare(None, Some(share));
        s.count += 1;
        s.exclusive = exclusive;
        s.peak_bytes = s.peak_bytes.max(s.bytes);
        s.peak_count = s.peak_count.max(s.count);
        Ok(Lease {
            budget: self.clone(),
            share,
            exclusive,
            cancel: cancel.clone(),
            counted: true,
            priority,
        })
    }
}
impl Budget {
    /// Admit `bytes` of host storage at once, or None while another request
    /// waits for admission or the room is short. It never waits, evicts or
    /// releases anything, so opportunistic work cannot displace other work.
    fn try_acquire(self: &Arc<Self>, bytes: usize, cancel: &Arc<AtomicBool>) -> Option<Lease> {
        let limits = self.limits();
        let mut s = self.state.lock().unwrap();
        let room = self.ceiling(limits, &s, 0).saturating_sub(s.bytes);
        if s.turns.batch_waiting + s.turns.preview_waiting > 0
            || s.exclusive
            || s.count >= limits.inflight
            || bytes > room
        {
            return None;
        }
        let share = Share {
            host: bytes,
            workspace: 0,
        };
        s.reshare(None, Some(share));
        s.count += 1;
        s.peak_bytes = s.peak_bytes.max(s.bytes);
        s.peak_count = s.peak_count.max(s.count);
        Some(Lease {
            budget: self.clone(),
            share,
            exclusive: false,
            cancel: cancel.clone(),
            counted: true,
            priority: Priority::Prefetch,
        })
    }
}
impl Lease {
    /// Reconcile an exclusive unknown-size host lease against the actual
    /// post-decode byte requirement before encoding starts.
    pub(crate) fn reconcile_host(&mut self, actual_bytes: usize) -> Result<()> {
        let limits = self.budget.limits();
        let mut s = self.budget.state.lock().unwrap();
        let available_limit = self.budget.ceiling(limits, &s, 0);
        let other_bytes = s.bytes.saturating_sub(self.share.host);
        if actual_bytes > available_limit.saturating_sub(other_bytes) {
            anyhow::bail!(
                "frame requires {}, available memory budget is {}",
                format_bytes(actual_bytes),
                format_bytes(available_limit.saturating_sub(other_bytes))
            );
        }
        let next = Share {
            host: actual_bytes,
            workspace: self.share.workspace,
        };
        s.reshare(Some(self.share), Some(next));
        self.share = next;
        if self.exclusive {
            self.exclusive = false;
            s.exclusive = false;
        }
        s.peak_bytes = s.peak_bytes.max(s.bytes);
        drop(s);
        self.budget.changed.notify_all();
        Ok(())
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        let mut s = self.budget.state.lock().unwrap();
        s.reshare(Some(self.share), None);
        if self.counted {
            s.count -= 1;
        } else {
            s.retained -= self.share.host;
        }
        if self.exclusive {
            s.exclusive = false;
        }
        self.budget.changed.notify_all();
    }
}
/// A frame's smallest workable requirement (efficient tiles, one encoder
/// block) exceeds the hard memory limit.
pub(crate) fn floor_error(frame: &str, bytes: usize, limit: usize) -> String {
    format!(
        "{frame} needs at least {} of memory; memory limit is {}",
        format_bytes(bytes),
        format_bytes(limit)
    )
}
pub fn estimate(
    size: Size,
    file_bytes: usize,
    options: &DevelopOptions,
    settings: &ExrSettings,
    backend: &dyn ComputeBackend,
) -> Result<usize> {
    planning::estimate(size, file_bytes, options, settings, backend)
}
fn guarded<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(_) => anyhow::bail!("decoder or processing worker panicked"),
    }
}
/// Which kind of work requests admission or development. When both kinds
/// wait, they alternate, so a stream of previews cannot starve a batch and a
/// batch cannot indefinitely delay a pending preview.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Priority {
    Batch,
    Preview,
    /// Work nobody asked for yet: it takes free room or is refused.
    Prefetch,
}
/// A frame stage the scheduler has actually entered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Blocked on memory admission or on the shared development stage.
    Waiting,
    /// RAW decode and clipping analysis.
    Decoding,
    /// Highlights, demosaic and colour.
    Developing,
    Encoding,
    /// Durable sync and atomic publication.
    Finalizing,
}
/// Batch progress, delivered on the coordinating thread.
pub enum Event<'a> {
    Stage {
        index: usize,
        stage: Stage,
    },
    /// Terminal: success, failure or cancellation of one job.
    Frame(&'a FrameReport),
}
enum Message {
    Stage(usize, Stage),
    Done(FrameReport),
}
/// The development slot: batch frames and previews take turns in it,
/// alternating when both wait, and a turn owns a processing workspace for
/// its whole development. Usually one turn holds the slot. A backend that
/// reads one frame back while the next records ([`ComputeBackend::develop_lanes`])
/// admits a second turn when the budget can charge it a second workspace.
/// Device backends keep a single internal lock, held only to record and
/// submit, never while waiting for another frame, so turns cannot deadlock
/// on it. Waits for a turn can be cancelled.
#[derive(Default)]
pub struct DevelopSlot {
    state: Mutex<GateState>,
    changed: Condvar,
}
#[derive(Default)]
struct GateState {
    busy: usize,
    /// The fewest lanes any current turn allows.
    width: usize,
    turns: Turns,
}
/// A development turn; dropping it hands the slot to the next waiter.
pub struct DevelopTurn<'a> {
    slot: &'a DevelopSlot,
    budget: Option<&'a Budget>,
}
impl DevelopSlot {
    /// A turn that develops alone.
    pub fn enter(&self, priority: Priority, cancel: &AtomicBool) -> Result<DevelopTurn<'_>> {
        self.enter_beside(priority, cancel, 1, None)
    }
    /// A turn that may develop beside others while every turn allows
    /// `lanes` at once and `budget` can charge the extra workspace.
    fn enter_beside<'a>(
        &'a self,
        priority: Priority,
        cancel: &AtomicBool,
        lanes: usize,
        budget: Option<&'a Budget>,
    ) -> Result<DevelopTurn<'a>> {
        let mut s = self.state.lock().unwrap();
        s.turns.enqueue(priority);
        let entered = loop {
            if cancel.load(Ordering::Relaxed) {
                break false;
            }
            // Lock order: the slot, then the budget; the budget never
            // takes the slot.
            if !s.turns.yields(priority)
                && (s.busy == 0
                    || (s.busy < lanes.min(s.width)
                        && budget.is_some_and(|b| b.set_lanes(s.busy + 1))))
            {
                break true;
            }
            s = self
                .changed
                .wait_timeout(s, Duration::from_millis(100))
                .unwrap()
                .0;
        };
        s.turns.dequeue(priority);
        if entered {
            s.width = if s.busy == 0 {
                lanes
            } else {
                s.width.min(lanes)
            };
            s.busy += 1;
            s.turns.admitted(priority);
        }
        self.changed.notify_all();
        ensure!(entered, Cancelled);
        Ok(DevelopTurn { slot: self, budget })
    }
}
impl Drop for DevelopTurn<'_> {
    fn drop(&mut self) {
        let mut s = self.slot.state.lock().unwrap();
        s.busy -= 1;
        if let Some(budget) = self.budget {
            budget.set_lanes(s.busy);
        }
        drop(s);
        self.slot.changed.notify_all();
    }
}
/// One memory admission, compute pool and development stage shared by
/// successive batches and in-memory previews, so they never exceed one budget
/// or run development concurrently on a serialized backend workspace.
pub struct SharedResources {
    budget: Arc<Budget>,
    pool: Mutex<(usize, Arc<rayon::ThreadPool>)>,
    slot: DevelopSlot,
}
impl SharedResources {
    pub fn new(schedule: &ScheduleOptions) -> Result<Self> {
        ensure!(
            schedule.memory_limit > 0 && schedule.max_inflight > 0 && schedule.threads > 0,
            "memory, in-flight count and thread count must be positive"
        );
        let pool = build_pool(schedule.threads)?;
        Ok(Self {
            budget: Arc::new(Budget {
                state: Mutex::new(State::default()),
                changed: Condvar::new(),
                limits: Mutex::new(Limits {
                    inflight: schedule.max_inflight,
                    policy: schedule.memory_policy,
                }),
                cache: Default::default(),
                available: crate::memory::host_available,
            }),
            pool: Mutex::new((schedule.threads, Arc::new(pool))),
            slot: DevelopSlot::default(),
        })
    }
    /// Whether these resources implement `schedule`'s limits. An automatic
    /// policy is measured live, so `schedule.memory_limit` is not compared.
    pub fn matches(&self, schedule: &ScheduleOptions) -> bool {
        let limits = self.budget.limits();
        limits.inflight == schedule.max_inflight
            && limits.policy == schedule.memory_policy
            && self.pool.lock().unwrap().0 == schedule.threads
    }
    /// Adopt `schedule`'s limits and thread count while no processing frame
    /// is admitted; retained results stay charged. Returns false, changing
    /// nothing, while frames are being processed.
    pub fn reconfigure(&self, schedule: &ScheduleOptions) -> Result<bool> {
        ensure!(
            schedule.memory_limit > 0 && schedule.max_inflight > 0 && schedule.threads > 0,
            "memory, in-flight count and thread count must be positive"
        );
        let s = self.budget.state.lock().unwrap();
        if s.count > 0 {
            return Ok(false);
        }
        let mut pool = self.pool.lock().unwrap();
        if pool.0 != schedule.threads {
            *pool = (schedule.threads, Arc::new(build_pool(schedule.threads)?));
        }
        *self.budget.limits.lock().unwrap() = Limits {
            inflight: schedule.max_inflight,
            policy: schedule.memory_policy,
        };
        drop(s);
        self.budget.changed.notify_all();
        Ok(true)
    }
    /// The shared compute pool.
    pub fn pool(&self) -> Arc<rayon::ThreadPool> {
        self.pool.lock().unwrap().1.clone()
    }
    /// Current maximum in-flight frames limit.
    pub(crate) fn max_inflight(&self) -> usize {
        self.budget.limits().inflight
    }
    /// Reserve host memory for a batch frame (used by DNG recompression).
    /// Passes no backend-workspace release callback so any retained preview
    /// backend storage remains honestly accounted against the budget.
    pub(crate) fn acquire_batch_host(
        &self,
        bytes: usize,
        exclusive: bool,
        cancel: &Arc<AtomicBool>,
    ) -> Result<Lease> {
        self.budget
            .acquire_for_inner(bytes, 0, exclusive, None, cancel, Priority::Batch)
    }
    /// The fixed limit, or the automatic ceiling measured now.
    pub fn memory_limit(&self) -> usize {
        let limits = self.budget.limits();
        let s = self.budget.state.lock().unwrap();
        self.budget.ceiling(limits, &s, 0)
    }
    /// Currently charged bytes, including retained previews and idle cache.
    pub fn reserved_bytes(&self) -> usize {
        self.budget.state.lock().unwrap().bytes
    }
    /// Keep cached preview frames for `viewed` and `neighbours` only;
    /// neighbours keep their [`Boundary::Decoded`] frame and any finished
    /// preview for `developed` ([`backend_keys`]).
    pub fn preview_cache_focus(
        &self,
        viewed: &FrameSource,
        neighbours: &[FrameSource],
        developed: u64,
    ) {
        self.budget.cache_focus(viewed, neighbours, developed);
    }
    /// Whether `source` holds a decoded frame for `key` to prefetch from.
    pub fn has_decoded(&self, source: &FrameSource, identity: Identity, key: u64) -> bool {
        self.budget.cache_has_anchor(source, identity, key)
    }
    /// Whether `source` holds a finished preview for `key`.
    pub fn has_developed(&self, source: &FrameSource, identity: Identity, key: u64) -> bool {
        self.budget.cache_has_developed(source, identity, key)
    }
    /// Keep a finished preview of `bytes` for `source` under `key`
    /// ([`StageKeys::developed`] after [`backend_keys`]), evictable, when it
    /// fits without waiting. Returns whether it was kept.
    pub fn keep_developed<T: Any + Send + Sync>(
        &self,
        source: &FrameSource,
        identity: Identity,
        key: u64,
        value: Arc<T>,
        bytes: usize,
    ) -> bool {
        self.budget
            .cache_keep_developed(source, identity, key, value, bytes)
    }
    /// Move out `source`'s finished preview for `key`, with the charge it now
    /// carries.
    pub fn take_developed<T: Any + Send + Sync>(
        &self,
        source: &FrameSource,
        identity: Identity,
        key: u64,
    ) -> Option<(Arc<T>, Retention)> {
        let (value, retention) = self.budget.cache_take_developed(source, identity, key)?;
        Some((value.downcast().ok()?, retention))
    }
    /// Bytes charged to cached preview frames.
    pub fn preview_cache_bytes(&self) -> usize {
        self.budget.cached_bytes()
    }
    /// Processing frames currently admitted (retained results excluded).
    pub fn active_frames(&self) -> usize {
        self.budget.state.lock().unwrap().count
    }
    /// A develop turn for a frame whose backend allows `lanes` at once.
    fn enter_develop(
        &self,
        priority: Priority,
        cancel: &AtomicBool,
        lanes: usize,
    ) -> Result<DevelopTurn<'_>> {
        self.slot
            .enter_beside(priority, cancel, lanes, Some(&self.budget))
    }
    fn reset_peaks(&self) {
        let mut s = self.budget.state.lock().unwrap();
        s.peak_bytes = s.bytes;
        s.peak_count = s.count;
    }
}
fn build_pool(threads: usize) -> Result<rayon::ThreadPool> {
    Ok(rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("vkraw-{i}"))
        .build()?)
}
struct DecodedFrame {
    frame: raw::Decoded,
    lease: Lease,
    decode_time: Duration,
    resources: planning::ProcessingResources,
    highlights: Prepared,
    /// The cached boundary the frame started from; None for the file.
    start: Option<Boundary>,
    keep: Option<Keep>,
}
/// Highlight preparation measured at decode, for admission, and reused by
/// development.
enum Prepared {
    Cfa(develop::PreparedHighlights),
    /// A cached frame after a highlight method's solve.
    Solved(develop::Solved),
    /// A cached frame whose highlight stage has run.
    Reconstructed(develop::Reconstructed),
    /// A cached frame's interpolation, before the post-filter.
    Demosaiced(develop::Reconstructed, RgbImage<Interpolation>),
    Rgb(develop::PreparedRgb),
    /// A deferred frame: nothing that reads its pixels runs.
    Deferred,
}
impl Prepared {
    fn time(&self) -> Duration {
        match self {
            Self::Cfa(h) => h.time(),
            Self::Solved(_) | Self::Reconstructed(_) | Self::Demosaiced(..) | Self::Deferred => {
                Duration::ZERO
            }
            Self::Rgb(h) => h.time(),
        }
    }
}
/// Where a preview keeps the frames it passes during development.
struct Keep {
    source: FrameSource,
    identity: Identity,
    keys: StageKeys,
}
impl Keep {
    fn store(&self, budget: &Budget, boundary: Boundary, frame: RawFrame, resume: Resume) {
        let entry = preview_cache::Entry {
            boundary,
            key: self.keys.at(boundary),
            frame: raw::Decoded::Cfa(frame),
            resume,
        };
        budget.cache_insert(&self.source, self.identity, true, entry);
    }
}
/// `keys` with the backend's identity in the boundaries it runs: highlight
/// reconstruction solves on the backend, and so does everything after it.
pub fn backend_keys(keys: StageKeys, backend: &dyn ComputeBackend) -> StageKeys {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mix = |key: u64| {
        let mut hasher = DefaultHasher::new();
        (key, backend.name()).hash(&mut hasher);
        hasher.finish()
    };
    StageKeys {
        solved: mix(keys.solved),
        highlighted: mix(keys.highlighted),
        demosaiced: mix(keys.demosaiced),
        developed: mix(keys.developed),
        ..keys
    }
}
/// Plan, admit and decode one frame, then grow its reservation to the
/// measured requirement before development.
#[allow(clippy::too_many_arguments)]
fn decode_frame(
    input: &FrameSource,
    options: &DevelopOptions,
    settings: &ExrSettings,
    schedule: &ScheduleOptions,
    frame_count: usize,
    backend: &dyn ComputeBackend,
    shared: &SharedResources,
    probe: &dyn Fn(&FrameSource) -> Result<Option<raw::Probed>>,
    cancel: &Arc<AtomicBool>,
    priority: Priority,
    cache: Option<&CacheUse>,
    on_stage: &mut dyn FnMut(Stage),
) -> Result<DecodedFrame> {
    ensure!(!cancel.load(Ordering::Relaxed), Cancelled);
    let budget = &shared.budget;
    let cache = match cache {
        Some(c) => {
            let identity = source::identity(input)?;
            let c = CacheUse {
                keys: backend_keys(c.keys, backend),
                ..*c
            };
            // Release stale frames before they count against admission.
            budget.cache_prune(input, identity, &c.keys);
            Some((c, identity))
        }
        None => None,
    };
    let file_bytes = source::stored_bytes(input)?;
    let probed = probe(input)?;
    // Plan against the limit admission enforces, not the caller's reading.
    let schedule = &ScheduleOptions {
        memory_limit: shared.memory_limit(),
        ..schedule.clone()
    };
    let plan = planning::FrameResourcePlan::prepare(
        probed,
        file_bytes,
        options,
        settings,
        schedule,
        frame_count,
        backend,
    )?;
    let requirement = plan.decode_requirement();
    on_stage(Stage::Waiting);
    let mut lease = shared.budget.acquire_for(
        requirement.total_bytes,
        requirement.shared_workspace_bytes,
        requirement.exclusive,
        || backend.release_workspace(),
        cancel,
        priority,
    )?;
    on_stage(Stage::Decoding);
    let start = Instant::now();
    let pool = shared.pool();
    let hit = cache.and_then(|(c, identity)| budget.cache_take(input, identity, &c));
    let start_at = hit.as_ref().map(|h| h.boundary);
    let (mut frame, resume) = match hit {
        Some(mut hit) => {
            // The steps up to the boundary ran for an earlier develop.
            hit.frame.trace_mut().cache();
            (hit.frame, hit.resume)
        }
        None => {
            let request = raw::DecodeRequest::for_options(options);
            let mut route = crate::trace::Route::timed(options.gpu_timing);
            // Previews keep the frames they pass, as pixels.
            let allow = source::Deferral {
                rgb: cache.is_none() && develop::defers(options, backend),
                mosaic: cache.is_none() && develop::defers_sparse(options, backend),
            };
            let mut frame = pool.install(|| match allow.any() {
                true => source::decode_deferred_with(input, request, allow, backend, &mut route),
                false => source::decode_on(input, request, backend, &mut route),
            })?;
            frame.trace_mut().push("decode", route, start.elapsed());
            (frame, Resume::Frame)
        }
    };
    // Keep `frame` at `boundary` when this preview passes it.
    let keep = |boundary: Boundary, frame: &raw::Decoded| {
        if let Some((c, identity)) = &cache
            && start_at < Some(boundary)
            && (boundary == Boundary::Decoded || c.retain)
        {
            let entry = preview_cache::Entry {
                boundary,
                key: c.keys.at(boundary),
                frame: frame.clone(),
                resume: Resume::Frame,
            };
            budget.cache_insert(input, *identity, true, entry);
        }
    };
    keep(Boundary::Decoded, &frame);
    if let raw::Decoded::Cfa(cfa) = &mut frame {
        if start_at < Some(Boundary::Sensor) {
            develop::prepare_sensor(cfa, options, Some(&pool))?;
        }
        if options.hot_pixels.is_some() && options.cfa != Some(develop::CfaMode::Raw) {
            keep(Boundary::Sensor, &frame);
        }
    }
    let (highlights, resources) = match &mut frame {
        raw::Decoded::Cfa(frame) => {
            let (highlights, clipping) = match resume {
                Resume::Frame => {
                    let h = pool.install(|| develop::prepare_highlights(frame, options))?;
                    let clipping = h.clipping;
                    (Prepared::Cfa(h), clipping)
                }
                Resume::Solved(s) => {
                    let clipping = s.clipping();
                    (Prepared::Solved(s.reused()), clipping)
                }
                Resume::Highlighted(r) => {
                    let clipping = r.clipping();
                    (Prepared::Reconstructed(r.reused()), clipping)
                }
                Resume::Demosaiced(r, rgb) => {
                    let clipping = r.clipping();
                    (Prepared::Demosaiced(r.reused(), rgb), clipping)
                }
            };
            let resources = plan.after_decode_raw(frame, clipping, lease.share.total(), backend)?;
            (highlights, resources)
        }
        raw::Decoded::Rgb(frame) => {
            let highlights = pool.install(|| develop::prepare_rgb(frame, options))?;
            let resources =
                plan.after_decode_rgb(frame, highlights.clipping, lease.share.total(), backend)?;
            (Prepared::Rgb(highlights), resources)
        }
        raw::Decoded::Deferred(frame) => {
            let resources = plan.after_decode_deferred(
                frame.oriented_size(),
                frame.layout(),
                lease.share.total(),
                backend,
            )?;
            (Prepared::Deferred, resources)
        }
    };
    // Reservation waits are queueing, not RAW decode work.
    let decode_time = start.elapsed() - highlights.time();
    let keep = cache
        .filter(|(c, _)| c.retain && matches!(frame, raw::Decoded::Cfa(_)))
        .map(|(c, identity)| Keep {
            source: input.clone(),
            identity,
            keys: c.keys,
        });
    if let Some(target) = &resources.reservation_target {
        lease.resize_decoded(target.total_bytes, target.shared_workspace_bytes, || {
            backend.release_workspace()
        })?;
    }
    Ok(DecodedFrame {
        frame,
        lease,
        decode_time,
        resources,
        highlights,
        start: start_at,
        keep,
    })
}
/// A develop turn for a decoded frame, and the lanes its backend allows.
fn enter_develop<'a>(
    frame: &raw::Decoded,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    shared: &'a SharedResources,
    cancel: &AtomicBool,
    priority: Priority,
) -> Result<(DevelopTurn<'a>, usize)> {
    let lanes = match frame {
        raw::Decoded::Cfa(frame) if options.cfa.is_none() => {
            let options = options.for_cfa(frame.mosaic.pattern.kind())?;
            backend.develop_lanes(frame.mosaic.size(), options.algorithm.as_ref())
        }
        raw::Decoded::Deferred(frame) => backend.deferred_lanes(
            &frame.job,
            frame.size,
            options.lateral_ca_rgb_source().is_some(),
            options.rgb_post_filter().is_some(),
            options.highlight.uses_clipping(),
        ),
        _ => 1,
    };
    Ok((shared.enter_develop(priority, cancel, lanes)?, lanes))
}
/// Develop a decoded frame during its turn in the development stage.
#[allow(clippy::too_many_arguments)]
fn develop_frame(
    (_turn, lanes): (DevelopTurn<'_>, usize),
    frame: raw::Decoded,
    highlights: Prepared,
    keep: Option<Keep>,
    resources: &planning::ProcessingResources,
    output: Output,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    shared: &SharedResources,
    cancel: &AtomicBool,
    on_stage: &mut dyn FnMut(Stage),
) -> Result<develop::DevelopedFrame> {
    on_stage(Stage::Developing);
    let workspace_limit = resources.processing_allowance;
    let half_tiles = resources.half_tile_allowance;
    let budget = &shared.budget;
    // Retained storage must fit the workspace of either output, once per
    // lane: overlapping develops keep a workspace each.
    let size = frame.size();
    let trim = half_tiles.map_or(workspace_limit, |half| {
        workspace_limit.min(half.saturating_add(size.pixels() * 6))
    });
    backend.trim_workspace(trim.saturating_mul(lanes), size);
    budget.retain_cache(backend.cached_workspace_bytes(), || {
        backend.release_workspace()
    });
    // The transfer of the algorithm this frame's CFA runs.
    let transfer = match &frame {
        raw::Decoded::Cfa(frame) => options.for_cfa(frame.mosaic.pattern.kind())?.transfer(),
        raw::Decoded::Rgb(_) | raw::Decoded::Deferred(_) => options.transfer(),
    };
    let limited = MemoryLimitedBackend {
        inner: backend,
        workspace_limit,
        half_tiles,
        transfer: options.cfa.is_none().then_some(transfer),
        cancel: Some(cancel),
    };
    let developed = shared.pool().install(|| match (frame, highlights) {
        // Every export and any frame that keeps nothing.
        (raw::Decoded::Cfa(mut frame), Prepared::Cfa(highlights)) if keep.is_none() => {
            let reconstructed =
                develop::reconstruct_highlights(&mut frame, options, &limited, highlights)?;
            ensure!(!cancel.load(Ordering::Relaxed), Cancelled);
            develop::develop_reconstructed(frame, options, &limited, output, reconstructed, None)
        }
        (
            raw::Decoded::Cfa(frame),
            prepared @ (Prepared::Cfa(_)
            | Prepared::Solved(_)
            | Prepared::Reconstructed(_)
            | Prepared::Demosaiced(..)),
        ) => develop_resumed(
            frame,
            prepared,
            keep.as_ref(),
            options,
            &limited,
            budget,
            output,
            cancel,
        ),
        (raw::Decoded::Rgb(frame), Prepared::Rgb(highlights)) => {
            develop::develop_rgb_prepared(frame, options, &limited, highlights)
        }
        (raw::Decoded::Deferred(frame), Prepared::Deferred) => {
            develop::develop_deferred(frame, options, &limited, output)
        }
        _ => unreachable!("highlights prepared for the decoded layout"),
    });
    budget.retain_cache(backend.cached_workspace_bytes(), || {
        backend.release_workspace()
    });
    developed
}
/// A preview's development from `prepared`, keeping the frames it passes.
#[allow(clippy::too_many_arguments)]
fn develop_resumed(
    mut frame: RawFrame,
    prepared: Prepared,
    keep: Option<&Keep>,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    budget: &Budget,
    output: Output,
    cancel: &AtomicBool,
) -> Result<develop::DevelopedFrame> {
    let store = |boundary, frame: &RawFrame, resume| {
        if let Some(keep) = keep {
            keep.store(budget, boundary, frame.clone(), resume);
        }
    };
    let solved = match prepared {
        Prepared::Cfa(mut highlights) => {
            match develop::solve_highlights(&mut frame, options, backend, &mut highlights)? {
                Some(solved) => {
                    store(Boundary::Solved, &frame, Resume::Solved(solved.clone()));
                    Ok(solved)
                }
                None => Err(highlights),
            }
        }
        Prepared::Solved(solved) => Ok(solved),
        Prepared::Reconstructed(reconstructed) => {
            return develop_host(
                frame,
                reconstructed,
                None,
                keep,
                options,
                backend,
                budget,
                output,
            );
        }
        Prepared::Demosaiced(reconstructed, rgb) => {
            return develop_host(
                frame,
                reconstructed,
                Some(rgb),
                keep,
                options,
                backend,
                budget,
                output,
            );
        }
        Prepared::Rgb(_) | Prepared::Deferred => {
            unreachable!("an RGB frame's highlights prepared for a mosaic")
        }
    };
    let reconstructed = match solved {
        Ok(solved) => develop::finish_highlights(&mut frame, options, solved)?,
        Err(highlights) => {
            develop::reconstruct_highlights(&mut frame, options, backend, highlights)?
        }
    };
    ensure!(!cancel.load(Ordering::Relaxed), Cancelled);
    store(
        Boundary::Highlighted,
        &frame,
        Resume::Highlighted(reconstructed.clone()),
    );
    develop_host(
        frame,
        reconstructed,
        None,
        keep,
        options,
        backend,
        budget,
        output,
    )
}
/// [`develop::develop_reconstructed`] on a preview, resuming from or keeping
/// the interpolation where the backend's route allows it.
#[allow(clippy::too_many_arguments)]
fn develop_host(
    frame: RawFrame,
    reconstructed: develop::Reconstructed,
    resume: Option<RgbImage<Interpolation>>,
    keep: Option<&Keep>,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    budget: &Budget,
    output: Output,
) -> Result<develop::DevelopedFrame> {
    let (kept_frame, kept_stage) = (frame.clone(), reconstructed.clone());
    let store = |rgb: &RgbImage<Interpolation>, trace: &crate::trace::Trace| {
        if let Some(keep) = keep {
            let resume = Resume::Demosaiced(kept_stage.clone(), rgb.clone());
            let mut frame = kept_frame.clone();
            frame.trace = trace.clone();
            keep.store(budget, Boundary::Demosaiced, frame, resume);
        }
    };
    let host = match resume {
        Some(rgb) => develop::HostDemosaic::Resume(rgb),
        None => develop::HostDemosaic::Keep(&store),
    };
    develop::develop_reconstructed(frame, options, backend, output, reconstructed, Some(host))
}
/// A frame developed in memory to float32 scene-linear samples, through the
/// same admission, decode and development stages as a batch, then converted
/// by the caller. No file is read back or written.
pub struct Preview<T> {
    pub value: T,
    /// Decode, highlights, demosaic and colour; encode is zero.
    pub timings: Timings,
    pub warnings: Vec<String>,
    /// Charge for the retained result; drop it with the value.
    pub retention: Retention,
    /// The cached boundary the preview started from; None when it read the
    /// file.
    pub start: Option<Boundary>,
    /// The frame's camera metadata, to compile other colour settings for it.
    pub camera: raw::CameraMetadata,
    /// How the source stores its pixels: an RGB source skips vkraw's own
    /// demosaic.
    pub layout: raw::Layout,
}
/// One decoder and one encoder thread per frame that may be in flight.
fn frame_lanes(schedule: &ScheduleOptions, frames: usize) -> usize {
    schedule.max_inflight.min(frames).max(1)
}
/// Record the output settings in `frame`'s metadata and write it to an
/// unpublished file beside `job.output`, on the calling thread's pool.
fn encode_frame(
    job: &Job,
    frame: &mut develop::DevelopedFrame,
    settings: &ExrSettings,
    lanes: usize,
) -> Result<encoding::PendingFile> {
    let mode = match settings.pixel_aspect {
        PixelAspect::Auto => "auto",
        PixelAspect::Custom(_) => "custom",
    };
    // The writer knows no source: hand it this frame's ratio.
    let mut aspect = settings
        .pixel_aspect
        .resolve(frame.pixel_aspect, frame.applied_orientation);
    if let Some(plan) = crate::framing::plan(&settings.framing, frame.crop, aspect)? {
        frame_for_output(frame, &plan, &settings.framing)?;
        aspect = plan.pixel_aspect;
    }
    let settings = &ExrSettings {
        pixel_aspect: PixelAspect::Custom(aspect),
        ..settings.clone()
    };
    if let Some(recorded) = frame.pixel_aspect {
        frame
            .metadata
            .insert("source-pixel-aspect".into(), recorded.to_string());
    }
    for (key, value) in [
        ("pixel-aspect", aspect.to_string()),
        ("pixel-aspect-mode", mode.into()),
        ("source", job.input.to_string()),
        ("compression", settings.compression.name().into()),
        ("dwaa-level", settings.dwa_level.to_string()),
        ("sample-type", settings.sample_type.name().into()),
        (
            "encoder-blocks",
            settings.parallel_blocks.unwrap().to_string(),
        ),
        ("encoder-lanes", lanes.to_string()),
    ] {
        frame.metadata.insert(key.into(), value);
    }
    if settings.compression.uses_lj2k_quality() {
        frame
            .metadata
            .insert("lj2k-quality".into(), settings.lj2k_quality.to_string());
    }
    let modified = settings
        .capture_time
        .then(|| crate::source::captured_at(&job.input))
        .flatten();
    let pending = match &frame.pixels {
        develop::DevelopedPixels::Rgb(rgb) => encoding::write_pending(
            &job.output,
            rgb,
            frame.crop,
            settings,
            &frame.metadata,
            frame.output_gamut.as_ref(),
        ),
        develop::DevelopedPixels::RgbHalf(rgb) => encoding::write_half_pending(
            &job.output,
            rgb,
            frame.crop,
            settings,
            &frame.metadata,
            frame.output_gamut.as_ref(),
        ),
        develop::DevelopedPixels::Gpu(_) => {
            anyhow::bail!("an exported frame was kept on the GPU")
        }
        develop::DevelopedPixels::Video(_) => {
            anyhow::bail!("an exported image frame was converted to Y'CbCr")
        }
        develop::DevelopedPixels::Cfa {
            plane,
            pattern,
            matrix,
        } => encoding::write_bayer_pending(
            &job.output,
            plane,
            *pattern,
            *matrix,
            frame.crop,
            settings,
            &frame.metadata,
            frame.output_gamut.as_ref(),
        ),
    };
    pending.map(|pending| pending.modified(modified))
}
/// Crop `frame` to `plan` or, when it changes size, replace its pixels by
/// the resampled RGB, and record the framing in its metadata.
fn frame_for_output(
    frame: &mut develop::DevelopedFrame,
    plan: &crate::framing::Plan,
    framing: &crate::framing::Framing,
) -> Result<()> {
    crate::framing::ensure_host(&frame.pixels)?;
    if plan.is_crop_only() {
        frame.crop = plan.crop;
    } else {
        let planes = plan.resample(&frame.pixels, framing.filter, None)?;
        let planes = planes.map(|p| crate::image::Plane::new(plan.size, p));
        let [r, g, b] = planes;
        frame.pixels =
            develop::DevelopedPixels::Rgb(crate::image::RgbImage::from_planes([r?, g?, b?])?);
        frame.crop = crate::image::Rect::full(plan.size);
    }
    for (key, value) in crate::framing::metadata(framing) {
        frame.metadata.insert(key.into(), value);
    }
    Ok(())
}
/// Develop `input` for inspection. `settings` contribute encoder choices to
/// planning only; samples stay float32. `keep` converts the developed frame
/// while its processing reservation is still held and returns the bytes it
/// retains, which stay charged against the shared budget until the
/// [`Retention`] is dropped.
#[allow(clippy::too_many_arguments)]
pub fn develop_preview<T>(
    input: &FrameSource,
    options: &DevelopOptions,
    settings: &ExrSettings,
    schedule: &ScheduleOptions,
    backend: &dyn ComputeBackend,
    shared: &SharedResources,
    cancel: &Arc<AtomicBool>,
    cache: Option<&CacheUse>,
    keep: impl FnOnce(develop::DevelopedFrame) -> Result<(T, usize)>,
    on_stage: impl FnMut(Stage),
) -> Result<Preview<T>> {
    develop_preview_to(
        Output::Float,
        input,
        options,
        settings,
        schedule,
        backend,
        shared,
        cancel,
        cache,
        keep,
        on_stage,
    )
}
/// [`develop_preview`] asking the backend for `output`: [`Output::Gpu`]
/// keeps a frame the GPU develops there for a window sharing its device.
#[allow(clippy::too_many_arguments)]
pub fn develop_preview_to<T>(
    output: Output,
    input: &FrameSource,
    options: &DevelopOptions,
    settings: &ExrSettings,
    schedule: &ScheduleOptions,
    backend: &dyn ComputeBackend,
    shared: &SharedResources,
    cancel: &Arc<AtomicBool>,
    cache: Option<&CacheUse>,
    keep: impl FnOnce(develop::DevelopedFrame) -> Result<(T, usize)>,
    on_stage: impl FnMut(Stage),
) -> Result<Preview<T>> {
    develop_at(
        Priority::Preview,
        output,
        input,
        options,
        settings,
        schedule,
        backend,
        shared,
        cancel,
        cache,
        keep,
        on_stage,
    )
}
/// [`develop_preview`] for a neighbour nobody asked for yet, from its cached
/// [`Boundary::Decoded`] frame. It takes free room only: it fails rather than
/// wait for memory or evict anything.
#[allow(clippy::too_many_arguments)]
pub fn prefetch_develop<T>(
    output: Output,
    input: &FrameSource,
    options: &DevelopOptions,
    settings: &ExrSettings,
    schedule: &ScheduleOptions,
    backend: &dyn ComputeBackend,
    shared: &SharedResources,
    cancel: &Arc<AtomicBool>,
    keys: StageKeys,
    keep: impl FnOnce(develop::DevelopedFrame) -> Result<(T, usize)>,
) -> Result<Preview<T>> {
    develop_at(
        Priority::Prefetch,
        output,
        input,
        options,
        settings,
        schedule,
        backend,
        shared,
        cancel,
        Some(&CacheUse {
            keys,
            retain: false,
        }),
        keep,
        |_| {},
    )
}
#[allow(clippy::too_many_arguments)]
fn develop_at<T>(
    priority: Priority,
    output: Output,
    input: &FrameSource,
    options: &DevelopOptions,
    settings: &ExrSettings,
    schedule: &ScheduleOptions,
    backend: &dyn ComputeBackend,
    shared: &SharedResources,
    cancel: &Arc<AtomicBool>,
    cache: Option<&CacheUse>,
    keep: impl FnOnce(develop::DevelopedFrame) -> Result<(T, usize)>,
    mut on_stage: impl FnMut(Stage),
) -> Result<Preview<T>> {
    // Nothing is encoded: plan one encoder block rather than spending the
    // budget on compression workers.
    let settings = ExrSettings {
        sample_type: encoding::ExrSampleType::Float,
        parallel_blocks: Some(1),
        ..settings.clone()
    };
    let frame_options = options.for_frame(input);
    let options = &*frame_options;
    let samples = raw::DecodeRequest::for_options(options).samples;
    guarded(|| {
        let decoded = decode_frame(
            input,
            options,
            &settings,
            schedule,
            1,
            backend,
            shared,
            &|input: &FrameSource| source::probe(input, samples),
            cancel,
            priority,
            cache,
            &mut on_stage,
        )?;
        let DecodedFrame {
            frame,
            lease,
            decode_time,
            resources,
            highlights,
            start,
            keep: keep_frames,
        } = decoded;
        let mut warnings: Vec<_> = match &frame {
            raw::Decoded::Cfa(cfa) => options.algorithm_fallback(cfa.mosaic.pattern.kind()),
            raw::Decoded::Rgb(_) | raw::Decoded::Deferred(_) => None,
        }
        .into_iter()
        .collect();
        let camera = match &frame {
            raw::Decoded::Cfa(frame) => frame.metadata.clone(),
            raw::Decoded::Rgb(frame) => frame.metadata.clone(),
            raw::Decoded::Deferred(frame) => frame.metadata.clone(),
        };
        let layout = frame.layout();
        let turn = enter_develop(&frame, options, backend, shared, cancel, priority)?;
        let frame = develop_frame(
            turn,
            frame,
            highlights,
            keep_frames,
            &resources,
            output,
            options,
            backend,
            shared,
            cancel,
            &mut on_stage,
        )?;
        let mut frame = frame;
        let timings = Timings {
            decode: decode_time,
            demosaic: frame.demosaic_time,
            color: frame.color_time,
            highlight: frame.highlight_time,
            encode: Duration::ZERO,
            warnings: Vec::new(),
            trace: std::mem::take(&mut frame.trace),
        };
        warnings.extend_from_slice(&frame.warnings);
        // Converting a frame nobody waits for would delay its successor.
        ensure!(!cancel.load(Ordering::Relaxed), Cancelled);
        let (value, bytes) = keep(frame)?;
        let retention = lease.into_retention(bytes)?;
        Ok(Preview {
            value,
            timings,
            warnings,
            retention,
            start,
            camera,
            layout,
        })
    })
}
/// Decode `input` into the preview cache as a neighbour's
/// [`Boundary::Decoded`] frame under `key` ([`StageKeys::decoded`]), when its
/// storage fits now. Returns whether a frame was cached. It never waits for,
/// evicts or delays other work beyond its own decode; `cancel` stops it
/// before decoding.
pub fn prefetch_preview(
    input: &FrameSource,
    options: &DevelopOptions,
    shared: &SharedResources,
    cancel: &Arc<AtomicBool>,
    key: u64,
) -> Result<bool> {
    let budget = &shared.budget;
    let identity = source::identity(input)?;
    if budget.cache_has_anchor(input, identity, key) {
        return Ok(false);
    }
    let samples = raw::DecodeRequest::for_options(options).samples;
    let Some(probed) = source::probe(input, samples)? else {
        return Ok(false);
    };
    let bytes = planning::decode_bytes(probed, source::stored_bytes(input)?)?;
    ensure!(!cancel.load(Ordering::Relaxed), Cancelled);
    let Some(lease) = budget.try_acquire(bytes, cancel) else {
        return Ok(false);
    };
    let start = Instant::now();
    let mut frame = guarded(|| {
        shared
            .pool()
            .install(|| source::decode(input, raw::DecodeRequest::for_options(options)))
    })?;
    frame.trace_mut().cpu("decode", start.elapsed());
    drop(lease);
    let entry = preview_cache::Entry {
        boundary: Boundary::Decoded,
        key,
        frame,
        resume: Resume::Frame,
    };
    Ok(budget.cache_insert(input, identity, false, entry))
}
pub fn run(
    jobs: &[Job],
    options: &DevelopOptions,
    settings: &ExrSettings,
    schedule: &ScheduleOptions,
    backend: &dyn ComputeBackend,
) -> Result<BatchReport> {
    run_with_progress(jobs, options, settings, schedule, backend, |_| {})
}
/// Report each completion on the coordinating thread while workers are running.
/// Callbacks receive reports in arrival order; the returned batch remains sorted
/// by input index. Keep callbacks brief so subsequent status delivery is prompt.
pub fn run_with_progress(
    jobs: &[Job],
    options: &DevelopOptions,
    settings: &ExrSettings,
    schedule: &ScheduleOptions,
    backend: &dyn ComputeBackend,
    mut on_frame: impl FnMut(&FrameReport),
) -> Result<BatchReport> {
    run_with_events(jobs, options, settings, schedule, backend, None, |event| {
        if let Event::Frame(frame) = event {
            on_frame(frame)
        }
    })
}
/// [`run_with_progress`] reporting observed stages as well as completions.
/// With `shared`, the batch uses those resources (their limits, not
/// `schedule`'s) alongside any concurrent previews; otherwise it creates its
/// own from `schedule`. `schedule.cancellation` cancels only this batch.
pub fn run_with_events(
    jobs: &[Job],
    options: &DevelopOptions,
    settings: &ExrSettings,
    schedule: &ScheduleOptions,
    backend: &dyn ComputeBackend,
    shared: Option<&SharedResources>,
    on_event: impl FnMut(Event<'_>),
) -> Result<BatchReport> {
    run_with_encoder(
        jobs,
        options,
        settings,
        None,
        schedule,
        backend,
        shared,
        on_event,
        encode_frame,
        |_, pending: encoding::PendingFile| pending.finish(),
    )
}
/// [`run_with_events`] with another output: `encode` turns each developed frame into an
/// `O` on an encoder lane, given the lane count, and `finalize` receives each frame's
/// index and `O` on one thread, in completion order, which may differ from input order.
/// A frame whose `finalize` fails is reported as failed.
#[allow(clippy::too_many_arguments)]
pub fn run_with_encoder<O: Send>(
    jobs: &[Job],
    options: &DevelopOptions,
    settings: &ExrSettings,
    video: Option<&Arc<crate::prores::encode::VideoTarget>>,
    schedule: &ScheduleOptions,
    backend: &dyn ComputeBackend,
    shared: Option<&SharedResources>,
    on_event: impl FnMut(Event<'_>),
    encode: impl Fn(&Job, &mut develop::DevelopedFrame, &ExrSettings, usize) -> Result<O> + Sync,
    finalize: impl FnMut(usize, O) -> Result<()> + Send,
) -> Result<BatchReport> {
    let samples = raw::DecodeRequest::for_options(options).samples;
    run_with_events_and_probe(
        jobs,
        options,
        settings,
        video,
        schedule,
        backend,
        shared,
        on_event,
        |input: &FrameSource| source::probe(input, samples),
        encode,
        finalize,
    )
}
#[cfg(test)]
fn run_with_progress_and_probe(
    jobs: &[Job],
    options: &DevelopOptions,
    settings: &ExrSettings,
    schedule: &ScheduleOptions,
    backend: &dyn ComputeBackend,
    mut on_frame: impl FnMut(&FrameReport),
    probe: impl Fn(&FrameSource) -> Result<Option<raw::Probed>> + Send + Sync,
) -> Result<BatchReport> {
    run_with_events_and_probe(
        jobs,
        options,
        settings,
        None,
        schedule,
        backend,
        None,
        |event| {
            if let Event::Frame(frame) = event {
                on_frame(frame)
            }
        },
        probe,
        encode_frame,
        |_, pending: encoding::PendingFile| pending.finish(),
    )
}
#[allow(clippy::too_many_arguments)]
fn run_with_events_and_probe<O: Send>(
    jobs: &[Job],
    options: &DevelopOptions,
    settings: &ExrSettings,
    video: Option<&Arc<crate::prores::encode::VideoTarget>>,
    schedule: &ScheduleOptions,
    backend: &dyn ComputeBackend,
    shared: Option<&SharedResources>,
    mut on_event: impl FnMut(Event<'_>),
    probe: impl Fn(&FrameSource) -> Result<Option<raw::Probed>> + Send + Sync,
    encode: impl Fn(&Job, &mut develop::DevelopedFrame, &ExrSettings, usize) -> Result<O> + Sync,
    mut finalize: impl FnMut(usize, O) -> Result<()> + Send,
) -> Result<BatchReport> {
    // Batch frames are never timed on the GPU, whatever the options ask.
    let untimed;
    let options = if options.gpu_timing {
        untimed = DevelopOptions {
            gpu_timing: false,
            ..options.clone()
        };
        &untimed
    } else {
        options
    };
    if let Some(settings) = options.hot_pixels {
        settings.validate()?;
    }
    ensure!(
        settings.parallel_blocks != Some(0),
        "parallel EXR block limit must be positive"
    );
    ensure!(
        schedule.memory_limit > 0 && schedule.max_inflight > 0 && schedule.threads > 0,
        "memory, in-flight count and thread count must be positive"
    );
    let owned;
    let shared = match shared {
        Some(shared) => shared,
        None => {
            owned = SharedResources::new(schedule)?;
            &owned
        }
    };
    shared.reset_peaks();
    let (decoded_tx, decoded_rx) = mpsc::sync_channel(schedule.max_inflight);
    let decoded_rx = Mutex::new(decoded_rx);
    let (processed_tx, processed_rx) = mpsc::sync_channel(schedule.max_inflight);
    let processed_rx = Mutex::new(processed_rx);
    let (report_tx, report_rx) = mpsc::channel();
    let start = Instant::now();
    let cancel = &schedule.cancellation;
    let record_failure = |index, job: Job, error: anyhow::Error, tx: &mpsc::Sender<Message>| {
        if schedule.fail_fast {
            cancel.store(true, Ordering::Relaxed);
        }
        let _ = tx.send(Message::Done(FrameReport {
            index,
            job,
            result: Err(error),
        }));
    };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut frames = std::thread::scope(|scope| {
        // Several decoders claim frames in order. Each frame's decode and
        // highlight preparation still runs on one decoder, so overlapping
        // frames keeps single-threaded decoders (LJ92 clips, many RAW
        // formats) from serializing the batch. Admission bounds their memory.
        let next = &next;
        let probe = &probe;
        for _ in 0..frame_lanes(schedule, jobs.len()) {
            let tx = report_tx.clone();
            let failure = &record_failure;
            let decoded_tx = decoded_tx.clone();
            scope.spawn(move || {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(index).cloned() else {
                        break;
                    };
                    let frame_options = options.for_frame(&job.input);
                    let options = &*frame_options;
                    let mut on_stage = |stage| {
                        let _ = tx.send(Message::Stage(index, stage));
                    };
                    let decoded = guarded(|| {
                        decode_frame(
                            &job.input,
                            options,
                            settings,
                            schedule,
                            jobs.len(),
                            backend,
                            shared,
                            probe,
                            cancel,
                            Priority::Batch,
                            None,
                            &mut on_stage,
                        )
                    });
                    match decoded {
                        Ok(decoded) => {
                            let _ = tx.send(Message::Stage(index, Stage::Waiting));
                            if decoded_tx.send((index, job, decoded)).is_err() {
                                break;
                            }
                        }
                        Err(e) => failure(index, job, e, &tx),
                    }
                }
            });
        }
        // The decoders hold the remaining senders: developers stop when
        // every decoder has finished.
        drop(decoded_tx);
        // Two developers, so a backend with two develop lanes develops the
        // next frame while this one's download is copied out. Each takes its
        // turn before it releases the queue: frames enter in decode order.
        let decoded_rx = &decoded_rx;
        for _ in 0..2 {
            let tx = report_tx.clone();
            let failure = &record_failure;
            let processed_tx = processed_tx.clone();
            scope.spawn(move || {
                loop {
                    let (index, job, decoded, turn) = {
                        let queue = decoded_rx.lock().unwrap();
                        let Ok((index, job, decoded)) = queue.recv() else {
                            break;
                        };
                        let turn = enter_develop(
                            &decoded.frame,
                            options,
                            backend,
                            shared,
                            cancel,
                            Priority::Batch,
                        );
                        (index, job, decoded, turn)
                    };
                    let turn = match turn {
                        Ok(turn) => turn,
                        Err(e) => {
                            failure(index, job, e, &tx);
                            continue;
                        }
                    };
                    let DecodedFrame {
                        frame,
                        lease,
                        decode_time,
                        resources,
                        highlights,
                        ..
                    } = decoded;
                    let frame_options = options.for_frame(&jobs[index].input);
                    let options = &*frame_options;
                    let mut on_stage = |stage| {
                        let _ = tx.send(Message::Stage(index, stage));
                    };
                    let developed = guarded(|| {
                        develop_frame(
                            turn,
                            frame,
                            highlights,
                            None,
                            &resources,
                            match video {
                                Some(target) => Output::Video(crate::backend::VideoOutput {
                                    target: target.clone(),
                                    crop: None,
                                }),
                                None => resources.settings.sample_type.into(),
                            },
                            options,
                            backend,
                            shared,
                            cancel,
                            &mut on_stage,
                        )
                    });
                    match developed {
                        Ok(frame) => {
                            if processed_tx
                                .send((index, job, frame, lease, decode_time, resources.settings))
                                .is_err()
                            {
                                break;
                            }
                        }
                        Err(e) => failure(index, job, e, &tx),
                    }
                }
            });
        }
        drop(processed_tx);
        // Storage sync and atomic publication run here, overlapping the next
        // frame's compression. Pixels and their lease are already released.
        let (written_tx, written_rx) = mpsc::sync_channel::<(usize, Job, O, Timings)>(2);
        let tx = report_tx.clone();
        let failure = &record_failure;
        scope.spawn(move || {
            for (index, job, pending, mut timings) in written_rx {
                let _ = tx.send(Message::Stage(index, Stage::Finalizing));
                let start = Instant::now();
                match guarded(|| finalize(index, pending)) {
                    Ok(()) => {
                        timings.encode += start.elapsed();
                        timings.trace.cpu("encode", timings.encode);
                        let _ = tx.send(Message::Done(FrameReport {
                            index,
                            job,
                            result: Ok(timings),
                        }));
                    }
                    Err(e) => failure(index, job, e, &tx),
                }
            }
        });
        // One encoder per frame in flight. A frame's encode mostly waits for
        // the shared pool, so frames compress side by side on it. Completion
        // order may differ from decode order.
        let processed_rx = &processed_rx;
        let lanes = frame_lanes(schedule, jobs.len());
        let encode = &encode;
        for _ in 0..lanes {
            let tx = report_tx.clone();
            let failure = &record_failure;
            let written_tx = written_tx.clone();
            let pool = shared.pool();
            scope.spawn(move || {
                loop {
                    let Ok((index, job, mut frame, lease, decode, frame_settings)) =
                        processed_rx.lock().unwrap().recv()
                    else {
                        break;
                    };
                    let _ = tx.send(Message::Stage(index, Stage::Encoding));
                    let start = Instant::now();
                    let result = guarded(|| {
                        ensure!(!cancel.load(Ordering::Relaxed), Cancelled);
                        pool.install(|| encode(&job, &mut frame, &frame_settings, lanes))
                    });
                    match result {
                        Ok(pending) => {
                            let timings = Timings {
                                decode,
                                demosaic: frame.demosaic_time,
                                color: frame.color_time,
                                highlight: frame.highlight_time,
                                encode: start.elapsed(),
                                warnings: std::mem::take(&mut frame.warnings),
                                trace: std::mem::take(&mut frame.trace),
                            };
                            // The file is complete: release pixels and their lease
                            // before the sync, so the next frame can be admitted.
                            drop(frame);
                            drop(lease);
                            let _ = written_tx.send((index, job, pending, timings));
                        }
                        Err(e) => failure(index, job, e, &tx),
                    }
                }
            });
        }
        drop(written_tx);
        // Receive before scope joins: otherwise status is delayed until every
        // decode/develop/encode worker has exited. Drop the coordinating sender
        // so the last worker sender closes the stream when the batch is done.
        drop(report_tx);
        let mut frames = Vec::new();
        for message in report_rx {
            match message {
                Message::Stage(index, stage) => on_event(Event::Stage { index, stage }),
                Message::Done(frame) => {
                    on_event(Event::Frame(&frame));
                    frames.push(frame);
                }
            }
        }
        frames
    });
    frames.sort_by_key(|f| f.index);
    let state = shared.budget.state.lock().unwrap();
    Ok(BatchReport {
        frames,
        peak_reserved_bytes: state.peak_bytes,
        peak_inflight: state.peak_count,
        elapsed: start.elapsed(),
    })
}
pub fn run_cpu(
    jobs: &[Job],
    options: &DevelopOptions,
    settings: &ExrSettings,
    schedule: &ScheduleOptions,
) -> Result<BatchReport> {
    run(jobs, options, settings, schedule, &CpuBackend)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn budget(limit: usize, count: usize) -> Arc<Budget> {
        Arc::new(Budget {
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
            limits: Mutex::new(Limits {
                inflight: count,
                policy: MemoryPolicy::Fixed(limit),
            }),
            cache: Default::default(),
            available: crate::memory::host_available,
        })
    }
    #[test]
    fn waiting_preview_is_admitted_before_the_next_batch_frame() {
        let budget = budget(100, 1);
        let held = budget.acquire(60, false).unwrap();
        let order = Arc::new(Mutex::new(Vec::new()));
        let spawn = |priority, delay| {
            let (budget, order) = (budget.clone(), order.clone());
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(delay));
                let cancel = Arc::new(AtomicBool::new(false));
                let lease = budget
                    .acquire_for(60, 0, false, || {}, &cancel, priority)
                    .unwrap();
                order.lock().unwrap().push(priority);
                std::thread::sleep(Duration::from_millis(30));
                drop(lease);
            })
        };
        let batch = spawn(Priority::Batch, 0);
        let preview = spawn(Priority::Preview, 30);
        std::thread::sleep(Duration::from_millis(80));
        drop(held);
        batch.join().unwrap();
        preview.join().unwrap();
        assert_eq!(*order.lock().unwrap(), [Priority::Preview, Priority::Batch]);
        assert_eq!(budget.state.lock().unwrap().bytes, 0);
    }

    #[test]
    fn retention_frees_its_slot_and_reports_instead_of_waiting() {
        let budget = budget(100, 1);
        let lease = budget.acquire_workspace(70, 30, false).unwrap();
        let retained = lease.into_retention(50).unwrap();
        {
            let s = budget.state.lock().unwrap();
            assert_eq!((s.bytes, s.count), (50, 0));
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let error = budget
            .acquire_for(60, 0, false, || {}, &cancel, Priority::Batch)
            .err()
            .unwrap();
        assert!(
            error.to_string().contains("retained by previews"),
            "{error}"
        );
        let fits = budget.acquire(50, false).unwrap();
        drop(fits);
        drop(retained);
        assert_eq!(budget.state.lock().unwrap().bytes, 0);
        // Retention never grows a reservation.
        let lease = budget.acquire(10, false).unwrap();
        assert_eq!(lease.into_retention(40).unwrap().bytes(), 10);
    }

    #[test]
    fn reshare_charges_shared_storage_once_and_reverses_exactly() {
        // An idle backend cache, already charged.
        let mut s = State {
            bytes: 25,
            cache_bytes: 25,
            ..State::default()
        };
        let a = Share {
            host: 10,
            workspace: 30,
        };
        let b = Share {
            host: 5,
            workspace: 20,
        };
        s.reshare(None, Some(a));
        s.reshare(None, Some(b));
        // Hosts plus the largest of the workspaces and the cache.
        assert_eq!(s.bytes, 10 + 5 + 30);
        let grown = Share {
            host: 40,
            workspace: 50,
        };
        s.reshare(Some(b), Some(grown));
        assert_eq!(s.bytes, 10 + 40 + 50);
        s.reshare(Some(grown), Some(b));
        assert_eq!(s.bytes, 10 + 5 + 30);
        s.reshare(Some(a), None);
        assert_eq!(s.bytes, 5 + 25);
        s.reshare(Some(b), None);
        assert_eq!(s.bytes, 25);
        assert!(s.workspaces.is_empty());
    }
    #[test]
    fn decoded_resize_waits_for_prior_frames_without_releasing_its_cfa() {
        let budget = Arc::new(Budget {
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
            limits: Mutex::new(Limits {
                inflight: 4,
                policy: MemoryPolicy::Fixed(120),
            }),
            cache: Default::default(),
            available: || Some(120),
        });
        let prior = budget.acquire_workspace(90, 30, false).unwrap();
        let mut decoded = budget.acquire_workspace(30, 10, false).unwrap();
        let (tx, rx) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            decoded.resize_decoded(110, 40, || {}).unwrap();
            tx.send((decoded.share.host, decoded.share.workspace))
                .unwrap();
            decoded
        });
        assert!(rx.recv_timeout(Duration::from_millis(50)).is_err());
        assert_eq!(budget.state.lock().unwrap().count, 2);
        drop(prior);
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), (70, 40));
        let mut decoded = thread.join().unwrap();
        assert_eq!(budget.state.lock().unwrap().bytes, 110);
        assert!(decoded.resize_decoded(121, 0, || {}).is_err());
        decoded.resize_decoded(50, 20, || {}).unwrap();
        assert_eq!(budget.state.lock().unwrap().bytes, 50);
        drop(decoded);
        assert_eq!(budget.state.lock().unwrap().bytes, 0);
    }

    #[test]
    fn unknown_auto_frame_uses_live_admission_and_processing_allowances() {
        use crate::{develop::CfaMode, encoding::ExrCompression, highlight, transfer};
        let mib = 1024 * 1024;
        // The frame's own phases fit the live ceiling; its DWI scratch does not.
        let size = Size::new(1280, 768).unwrap();
        let settings = ExrSettings {
            compression: ExrCompression::Zips,
            ..Default::default()
        };
        let schedule = ScheduleOptions {
            memory_limit: 64 * mib,
            memory_policy: MemoryPolicy::Auto,
            threads: 32,
            ..Default::default()
        };
        for cfa in [None, Some(CfaMode::Normalized)] {
            let options = DevelopOptions {
                cfa,
                demosaic_transfer: &transfer::LINEAR,
                highlight: std::sync::Arc::new(highlight::OFF),
                ..Default::default()
            };
            let b = Arc::new(Budget {
                state: Mutex::new(State::default()),
                changed: Condvar::new(),
                limits: Mutex::new(Limits {
                    inflight: 4,
                    policy: MemoryPolicy::Auto,
                }),
                cache: Default::default(),
                available: || Some(40 * 1024 * 1024), // Live ceiling: 32 MiB.
            });
            // Use the same phase boundaries as the decoder: unknown probe,
            // live admission, decoded dimensions, then atomic lease resolution.
            let plan = planning::FrameResourcePlan::prepare(
                None,
                100,
                &options,
                &settings,
                &schedule,
                1,
                &CpuBackend,
            )
            .unwrap();
            let request = plan.decode_requirement();
            let mut lease = b
                .acquire_workspace(
                    request.total_bytes,
                    request.shared_workspace_bytes,
                    request.exclusive,
                )
                .expect("unknown-size placeholder must adapt to the live ceiling");
            let granted = lease.share.total();
            assert_eq!(granted, 32 * mib);
            assert!(lease.exclusive);
            assert_eq!(
                lease.share.workspace,
                if cfa.is_some() { 0 } else { granted }
            );
            let resources = plan
                .after_decode(size, granted, &CpuBackend)
                .expect("encoder blocks and tiles must fit the granted allowance");
            let target = resources.reservation_target.unwrap();
            assert!(target.total_bytes <= granted);
            if cfa.is_none() {
                // This case cannot fit a full-frame DWI workspace: successful
                // post-decode planning must select tiles inside the live lease.
                let one_block = ExrSettings {
                    parallel_blocks: Some(1),
                    ..settings.clone()
                };
                assert!(estimate(size, 100, &options, &one_block, &CpuBackend).unwrap() > granted);
            }
            lease
                .resolve_exclusive(target.total_bytes, target.shared_workspace_bytes)
                .unwrap();
            assert!(!lease.exclusive);
            assert_eq!(b.state.lock().unwrap().bytes, target.total_bytes);
            assert!(resources.settings.parallel_blocks.unwrap() < schedule.threads);
            drop(lease);
            assert_eq!(b.state.lock().unwrap().bytes, 0);

            // Explicit codec concurrency and genuinely insufficient host
            // budgets must still fail after the unknown dimensions resolve.
            for (allowance, blocks) in [(granted, Some(32)), (mib, None)] {
                let settings = ExrSettings {
                    parallel_blocks: blocks,
                    ..settings.clone()
                };
                let plan = planning::FrameResourcePlan::prepare(
                    None,
                    100,
                    &options,
                    &settings,
                    &schedule,
                    1,
                    &CpuBackend,
                )
                .unwrap();
                assert!(plan.after_decode(size, allowance, &CpuBackend).is_err());
            }
        }
    }

    #[test]
    fn unknown_auto_admission_refreshes_after_wait_and_cache_eviction() {
        use std::sync::atomic::AtomicUsize;
        static FREE: AtomicUsize = AtomicUsize::new(150);
        static CHECKED: Mutex<Option<mpsc::Sender<()>>> = Mutex::new(None);
        for workspace in [0, 120] {
            FREE.store(150, Ordering::SeqCst);
            let b = Arc::new(Budget {
                state: Mutex::new(State::default()),
                changed: Condvar::new(),
                limits: Mutex::new(Limits {
                    inflight: 4,
                    policy: MemoryPolicy::Auto,
                }),
                cache: Default::default(),
                available: || {
                    if let Some(tx) = &*CHECKED.lock().unwrap() {
                        let _ = tx.send(());
                    }
                    Some(FREE.load(Ordering::SeqCst))
                },
            });
            let active = b.acquire_workspace(100, 80, false).unwrap();
            b.set_cache(100);
            let released = Arc::new(AtomicUsize::new(0));
            let evictions = released.clone();
            let shared = b.clone();
            let (checked_tx, checked_rx) = mpsc::channel();
            *CHECKED.lock().unwrap() = Some(checked_tx);
            let (done_tx, done_rx) = mpsc::channel();
            let cancel = Arc::new(AtomicBool::new(false));
            let waiter_cancel = cancel.clone();
            let waiter = std::thread::spawn(move || {
                let result = shared.acquire_for(
                    120,
                    workspace,
                    true,
                    || {
                        assert_eq!(shared.state.lock().unwrap().count, 0);
                        evictions.fetch_add(1, Ordering::Relaxed);
                        // The fresh sample after eviction is lower again.
                        FREE.store(90, Ordering::SeqCst);
                    },
                    &waiter_cancel,
                    Priority::Batch,
                );
                let _ = done_tx.send(result);
            });
            checked_rx.recv_timeout(Duration::from_secs(1)).unwrap();
            FREE.store(100, Ordering::SeqCst);
            drop(active);
            let admitted = done_rx.recv_timeout(Duration::from_secs(1));
            cancel.store(true, Ordering::Relaxed);
            b.changed.notify_all();
            waiter.join().unwrap();
            *CHECKED.lock().unwrap() = None;
            let lease = admitted.expect("unknown admission stalled").unwrap();
            assert_eq!(released.load(Ordering::Relaxed), 1);
            assert_eq!(lease.share.total(), 72);
            assert_eq!(lease.share.workspace, if workspace == 0 { 0 } else { 72 });
            assert_eq!(b.state.lock().unwrap().bytes, 72);
            assert_eq!(b.state.lock().unwrap().peak_bytes, 120);
            drop(lease);
            assert_eq!(b.state.lock().unwrap().bytes, 0);
        }
    }

    #[test]
    fn unknown_auto_admission_rejects_zero_available_budget() {
        let b = Arc::new(Budget {
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
            limits: Mutex::new(Limits {
                inflight: 4,
                policy: MemoryPolicy::Auto,
            }),
            cache: Default::default(),
            available: || Some(0),
        });
        assert!(b.acquire_workspace(120, 120, true).is_err());
        assert_eq!(b.state.lock().unwrap().bytes, 0);
    }

    #[test]
    fn automatic_admission_refreshes_pressure_and_fails_when_empty() {
        use std::sync::atomic::AtomicUsize;
        static FREE: AtomicUsize = AtomicUsize::new(200);
        let b = Arc::new(Budget {
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
            limits: Mutex::new(Limits {
                inflight: 3,
                policy: MemoryPolicy::Auto,
            }),
            cache: Default::default(),
            available: || Some(FREE.load(Ordering::SeqCst)),
        });
        let a = b.acquire(80, false).unwrap();
        FREE.store(80, Ordering::SeqCst);
        let shared = b.clone();
        let (tx, rx) = mpsc::channel();
        let t = std::thread::spawn(move || {
            let lease = shared.acquire(30, false).unwrap();
            tx.send(()).unwrap();
            lease
        });
        assert!(rx.recv_timeout(Duration::from_millis(20)).is_err());
        drop(a);
        rx.recv_timeout(Duration::from_secs(1)).unwrap();
        drop(t.join().unwrap());
        FREE.store(10, Ordering::SeqCst);
        assert!(b.acquire(30, false).is_err());
    }
    #[test]
    fn automatic_admission_does_not_charge_retained_results_twice() {
        use std::sync::atomic::AtomicUsize;
        static FREE: AtomicUsize = AtomicUsize::new(100);
        let b = Arc::new(Budget {
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
            limits: Mutex::new(Limits {
                inflight: 3,
                policy: MemoryPolicy::Auto,
            }),
            cache: Default::default(),
            available: || Some(FREE.load(Ordering::SeqCst)),
        });
        let retained = b.acquire(50, false).unwrap().into_retention(50).unwrap();
        // The host reading now excludes the retained result's allocation.
        FREE.store(50, Ordering::SeqCst);
        // Ceiling: 80% of (50 + 50) = 80, of which 50 is charged.
        drop(b.acquire(30, false).unwrap());
        assert!(b.acquire(31, false).is_err());
        drop(retained);
        assert_eq!(b.state.lock().unwrap().retained, 0);
    }
    #[test]
    fn automatic_ceiling_follows_memory_freed_after_construction() {
        use std::sync::atomic::AtomicUsize;
        static FREE: AtomicUsize = AtomicUsize::new(125);
        // Constructed when 80% of available memory was 100.
        let b = Arc::new(Budget {
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
            limits: Mutex::new(Limits {
                inflight: 3,
                policy: MemoryPolicy::Auto,
            }),
            cache: Default::default(),
            available: || Some(FREE.load(Ordering::SeqCst)),
        });
        FREE.store(250, Ordering::SeqCst);
        // Ceiling: 80% of 250 = 200.
        drop(b.acquire(160, false).unwrap());
        drop(b.acquire_workspace(200, 200, true).unwrap());
        assert!(b.acquire(201, false).is_err());
    }
    #[test]
    fn automatic_resize_does_not_charge_the_lease_its_own_allocation() {
        use std::sync::atomic::AtomicUsize;
        static FREE: AtomicUsize = AtomicUsize::new(125);
        let b = Arc::new(Budget {
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
            limits: Mutex::new(Limits {
                inflight: 3,
                policy: MemoryPolicy::Auto,
            }),
            cache: Default::default(),
            available: || Some(FREE.load(Ordering::SeqCst)),
        });
        // Ceiling at admission: 80% of 125 = 100.
        let mut lease = b.acquire(40, false).unwrap();
        // The decoder has allocated its own 40 bytes.
        FREE.store(85, Ordering::SeqCst);
        assert!(lease.resize_decoded(101, 0, || {}).is_err());
        lease.resize_decoded(80, 0, || {}).unwrap();
        assert_eq!(b.state.lock().unwrap().count, 1);
        assert_eq!(lease.share.total(), 80);
    }
    #[test]
    fn unknown_size_placeholder_is_clamped_to_a_fixed_cap() {
        let b = budget(100, 4);
        let lease = b.acquire_workspace(160, 160, true).unwrap();
        assert_eq!(lease.share.total(), 100);
    }
    #[test]
    fn unknown_size_placeholder_fits_beside_retained_results() {
        let b = budget(100, 4);
        let cancel = Arc::new(AtomicBool::new(false));
        let watchdog = {
            let cancel = cancel.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_secs(1));
                cancel.store(true, Ordering::Relaxed);
            })
        };
        let unknown = || b.acquire_for(100, 100, true, || {}, &cancel, Priority::Batch);
        let retained = b.acquire(50, false).unwrap().into_retention(50).unwrap();
        let lease = unknown().unwrap();
        assert!(lease.share.total() <= 50);
        drop(lease);
        // No room at all is an error, not a wait.
        let full = b.acquire(50, false).unwrap().into_retention(50).unwrap();
        let error = unknown().err().unwrap();
        assert!(
            error.to_string().contains("retained by previews"),
            "{error}"
        );
        drop((retained, full));
        watchdog.join().unwrap();
    }
    #[test]
    fn shared_run_plans_with_the_shared_limit_not_the_schedule() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("frame.DNG");
        let size = Size::new(1024, 8).unwrap();
        std::fs::write(&input, test_dng::fixture_with_size(1024, 8)).unwrap();
        let file_bytes = std::fs::metadata(&input).unwrap().len() as usize;
        let options = DevelopOptions {
            // Pinned planning figures assume the unfiltered DWI working set.
            algorithm: crate::algorithms::configure(&crate::algorithms::DWI, &[]).unwrap(),
            demosaic_transfer: &crate::transfer::LINEAR,
            highlight: std::sync::Arc::new(crate::highlight::OFF),
            ..Default::default()
        };
        let settings = ExrSettings {
            compression: encoding::ExrCompression::Zips,
            overwrite: true,
            ..Default::default()
        };
        let one_block = ExrSettings {
            parallel_blocks: Some(1),
            ..settings.clone()
        };
        let limit =
            estimate(size, file_bytes, &options, &one_block, &CpuBackend).unwrap() + 1024 * 1024;
        let many_blocks = ExrSettings {
            parallel_blocks: Some(32),
            ..settings.clone()
        };
        // Planned against twice the limit, automatic blocks would not fit.
        assert!(estimate(size, file_bytes, &options, &many_blocks, &CpuBackend).unwrap() > limit);
        let shared = SharedResources::new(&ScheduleOptions {
            memory_limit: limit,
            memory_policy: MemoryPolicy::Fixed(limit),
            threads: 32,
            ..Default::default()
        })
        .unwrap();
        // As when a batch is running and a new limit cannot be applied yet.
        let stale = ScheduleOptions {
            memory_limit: 2 * limit,
            memory_policy: MemoryPolicy::Fixed(2 * limit),
            threads: 32,
            ..Default::default()
        };
        for unknown in [false, true] {
            let report = run_with_events_and_probe(
                &[Job {
                    input: input.clone().into(),
                    output: dir.path().join("frame.exr"),
                }],
                &options,
                &settings,
                None,
                &stale,
                &CpuBackend,
                Some(&shared),
                |_| {},
                |_| Ok((!unknown).then_some(raw::Probed::mosaic(size))),
                encode_frame,
                |_, pending: encoding::PendingFile| pending.finish(),
            )
            .unwrap();
            if let Err(e) = &report.frames[0].result {
                panic!("unknown size {unknown}: {e:#}");
            }
            assert!(report.peak_reserved_bytes <= limit);
        }
    }
    #[test]
    fn retained_cache_is_charged_after_output_completion() {
        let b = budget(120, 4);
        let a = b.acquire_workspace(100, 80, false).unwrap();
        b.set_cache(80);
        drop(a);
        assert_eq!(b.state.lock().unwrap().bytes, 80);
        let c = b.acquire_workspace(60, 40, false).unwrap();
        assert_eq!(b.state.lock().unwrap().bytes, 100);
        drop(c);
        b.set_cache(0);
        assert_eq!(b.state.lock().unwrap().bytes, 0);
    }
    #[test]
    fn retained_cache_beyond_the_hard_limit_is_released() {
        let b = budget(120, 4);
        let a = b.acquire_workspace(100, 40, false).unwrap();
        let released = AtomicBool::new(false);
        // 60 host bytes plus a 60-byte cache fit; 70 would exceed 120.
        b.retain_cache(60, || released.store(true, Ordering::Relaxed));
        assert!(!released.load(Ordering::Relaxed));
        assert_eq!(b.state.lock().unwrap().bytes, 120);
        b.retain_cache(70, || released.store(true, Ordering::Relaxed));
        assert!(released.load(Ordering::Relaxed));
        assert_eq!(b.state.lock().unwrap().bytes, 100);
        assert_eq!(b.state.lock().unwrap().peak_bytes, 120);
        drop(a);
    }
    #[test]
    fn idle_cache_is_evicted_before_admission_without_active_frames() {
        let b = budget(120, 4);
        b.set_cache(100);
        let released = std::sync::atomic::AtomicUsize::new(0);
        let lease = b
            .acquire_workspace_with_cache(80, 40, false, || {
                assert_eq!(b.state.lock().unwrap().count, 0);
                released.fetch_add(1, Ordering::Relaxed);
            })
            .unwrap();
        assert_eq!(released.load(Ordering::Relaxed), 1);
        assert_eq!(b.state.lock().unwrap().bytes, 80);
        drop(lease);
        assert_eq!(b.state.lock().unwrap().bytes, 0);
    }
    #[test]
    fn admission_evicts_cache_when_last_active_frame_finishes_during_wait() {
        use std::sync::atomic::AtomicUsize;
        static CHECKED: Mutex<Option<mpsc::Sender<()>>> = Mutex::new(None);

        // Cover both a smaller known frame and an exclusive unknown-size frame.
        for (bytes, workspace, exclusive) in [(80, 40, false), (120, 0, true), (120, 120, true)] {
            let b = Arc::new(Budget {
                state: Mutex::new(State::default()),
                changed: Condvar::new(),
                limits: Mutex::new(Limits {
                    inflight: 4,
                    policy: MemoryPolicy::Auto,
                }),
                cache: Default::default(),
                available: || {
                    if let Some(tx) = &*CHECKED.lock().unwrap() {
                        let _ = tx.send(());
                    }
                    Some(150) // 20% headroom gives the same 120-byte ceiling.
                },
            });
            let active = b.acquire_workspace(100, 80, false).unwrap();
            b.set_cache(100);
            let evictions = Arc::new(AtomicUsize::new(0));
            let shared = b.clone();
            let released = evictions.clone();
            let (checked_tx, checked_rx) = mpsc::channel();
            *CHECKED.lock().unwrap() = Some(checked_tx);
            let (done_tx, done_rx) = mpsc::channel();
            let cancel = Arc::new(AtomicBool::new(false));
            let waiter_cancel = cancel.clone();
            let waiter = std::thread::spawn(move || {
                let result = shared.acquire_for(
                    bytes,
                    workspace,
                    exclusive,
                    || {
                        assert_eq!(shared.state.lock().unwrap().count, 0);
                        released.fetch_add(1, Ordering::Relaxed);
                    },
                    &waiter_cancel,
                    Priority::Batch,
                );
                let _ = done_tx.send(result);
            });
            checked_rx.recv_timeout(Duration::from_secs(1)).unwrap();
            // The admission loop signalled while holding the budget lock.
            // Dropping this lease cannot proceed until the waiter releases it.
            drop(active);
            let admitted = done_rx.recv_timeout(Duration::from_secs(1));
            // A regression must fail promptly without leaving a hung thread.
            cancel.store(true, Ordering::Relaxed);
            b.changed.notify_all();
            waiter.join().unwrap();
            *CHECKED.lock().unwrap() = None;
            let lease = admitted
                .expect("admission stalled behind an idle cache after the last frame finished")
                .unwrap();
            assert_eq!(evictions.load(Ordering::Relaxed), 1);
            assert_eq!(b.state.lock().unwrap().bytes, bytes);
            assert_eq!(b.state.lock().unwrap().cache_bytes, 0);
            drop(lease);
            assert_eq!(b.state.lock().unwrap().bytes, 0);
        }
    }
    #[test]
    fn exclusive_unknown_frame_reservation_covers_newly_retained_cache() {
        let b = budget(120, 4);
        let frame = b.acquire_workspace(120, 120, true).unwrap();
        b.set_cache(100);
        assert_eq!(b.state.lock().unwrap().bytes, 120);
        assert_eq!(b.state.lock().unwrap().peak_bytes, 120);
        drop(frame);
        assert_eq!(b.state.lock().unwrap().bytes, 100);
        assert_eq!(b.state.lock().unwrap().count, 0);
    }
    #[test]
    fn resolving_exclusive_decode_allows_known_frames_to_overlap() {
        // RGB unknown frames initially classify the whole ceiling as workspace;
        // raw Bayer frames reserve it as host storage. Both must release it.
        for initial_workspace in [0, 120] {
            let b = budget(120, 8);
            let mut unknown = b.acquire_workspace(120, initial_workspace, true).unwrap();
            unknown.resolve_exclusive(70, 50).unwrap();
            let known = b.acquire_workspace(100, 80, false).unwrap();
            let s = b.state.lock().unwrap();
            assert_eq!((s.bytes, s.count, s.exclusive), (120, 2, false));
            drop(s);
            drop(known);
            assert_eq!(b.state.lock().unwrap().bytes, 70);
            b.set_cache(50);
            drop(unknown);
            assert_eq!(b.state.lock().unwrap().bytes, 50);
            b.set_cache(0);
            assert_eq!(b.state.lock().unwrap().bytes, 0);
        }
    }
    #[test]
    fn resolving_exclusive_decode_preserves_caps_and_releases_waiters() {
        let b = budget(120, 8);
        let mut unknown = b.acquire_workspace(120, 120, true).unwrap();
        assert!(unknown.resolve_exclusive(121, 50).is_err());
        assert!(unknown.resolve_exclusive(70, 71).is_err());
        assert!(b.state.lock().unwrap().exclusive);
        let shared = b.clone();
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let waiter_cancel = cancel.clone();
        let waiter = std::thread::spawn(move || {
            let lease = shared
                .acquire_for(100, 80, false, || {}, &waiter_cancel, Priority::Batch)
                .unwrap();
            tx.send(()).unwrap();
            lease
        });
        assert!(rx.recv_timeout(Duration::from_millis(20)).is_err());
        unknown.resolve_exclusive(70, 50).unwrap();
        let admitted = rx.recv_timeout(Duration::from_secs(1));
        // Ensure a failed regression does not leave a hung thread.
        cancel.store(true, Ordering::Relaxed);
        b.changed.notify_all();
        let joined = waiter.join();
        admitted.expect("resolved decode kept later admission blocked");
        drop(joined.unwrap());
        assert!(unknown.resolve_exclusive(70, 50).is_err());
        drop(unknown);
        assert_eq!(b.state.lock().unwrap().bytes, 0);
    }
    #[test]
    fn resolving_exclusive_decode_keeps_retained_cache_charged() {
        let b = budget(120, 8);
        let mut unknown = b.acquire_workspace(120, 120, true).unwrap();
        b.set_cache(100);
        assert!(unknown.resolve_exclusive(80, 20).is_err());
        assert!(b.state.lock().unwrap().exclusive);
        unknown.resolve_exclusive(70, 50).unwrap();
        assert_eq!(b.state.lock().unwrap().bytes, 120);
        drop(unknown);
        assert_eq!(b.state.lock().unwrap().bytes, 100);
        b.set_cache(0);
        assert_eq!(b.state.lock().unwrap().bytes, 0);
    }
    #[test]
    fn frames_decode_concurrently() {
        let dir = tempfile::tempdir().unwrap();
        let jobs: Vec<_> = (0..2)
            .map(|index| {
                let input = dir.path().join(format!("{index}.DNG"));
                std::fs::write(&input, test_dng::fixture()).unwrap();
                Job {
                    input: input.into(),
                    output: dir.path().join(format!("{index}.exr")),
                }
            })
            .collect();
        let started = (Mutex::new(false), Condvar::new());
        let batch = run_with_progress_and_probe(
            &jobs,
            &DevelopOptions::default(),
            &ExrSettings::default(),
            &ScheduleOptions {
                max_inflight: 2,
                threads: 2,
                ..Default::default()
            },
            &CpuBackend,
            |_| {},
            |source| {
                if *source == jobs[1].input {
                    *started.0.lock().unwrap() = true;
                    started.1.notify_all();
                }
                if *source == jobs[0].input {
                    // Frame 1 starts while frame 0 is still decoding.
                    let (started, _) = started
                        .1
                        .wait_timeout_while(
                            started.0.lock().unwrap(),
                            Duration::from_secs(10),
                            |started| !*started,
                        )
                        .unwrap();
                    ensure!(*started, "frame 1 waited for frame 0's decode");
                }
                source::probe(source, raw::Samples::Mosaic)
            },
        )
        .unwrap();
        for frame in &batch.frames {
            assert!(frame.result.is_ok(), "{:?}", frame.result);
        }
    }
    #[test]
    fn unknown_decode_resolves_before_later_known_frames_are_processed() {
        struct GatedBackend {
            reached: Mutex<bool>,
            changed: Condvar,
            calls: std::sync::atomic::AtomicUsize,
        }
        impl ComputeBackend for GatedBackend {
            fn name(&self) -> &'static str {
                "gated-cpu"
            }
            fn supports(&self, _: &dyn crate::backend::DemosaicAlgorithm) -> bool {
                true
            }
            fn working_bytes(
                &self,
                size: Size,
                algorithm: &dyn crate::backend::DemosaicAlgorithm,
            ) -> Result<usize> {
                CpuBackend.working_bytes(size, algorithm)
            }
            fn demosaic(
                &self,
                algorithm: &dyn crate::backend::DemosaicAlgorithm,
                input: &crate::image::CfaImage<crate::image::Interpolation>,
            ) -> Result<crate::image::RgbImage<crate::image::Interpolation>> {
                if self.calls.fetch_add(1, Ordering::Relaxed) == 0 {
                    // Reaching the third probe proves frame 2 was already
                    // decoded/admitted while frame 1 remained in processing.
                    let (reached, _) = self
                        .changed
                        .wait_timeout_while(
                            self.reached.lock().unwrap(),
                            Duration::from_secs(5),
                            |reached| !*reached,
                        )
                        .unwrap();
                    ensure!(
                        *reached,
                        "unknown-size lease serialized the batch through output"
                    );
                }
                CpuBackend.demosaic(algorithm, input)
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let jobs: Vec<_> = (0..3)
            .map(|index| {
                let input = dir.path().join(format!("{index}.DNG"));
                std::fs::write(&input, test_dng::fixture()).unwrap();
                Job {
                    input: input.into(),
                    output: dir.path().join(format!("{index}.exr")),
                }
            })
            .collect();
        let backend = GatedBackend {
            reached: Mutex::new(false),
            changed: Condvar::new(),
            calls: std::sync::atomic::AtomicUsize::new(0),
        };
        let limit = 64 * 1024 * 1024;
        let batch = run_with_progress_and_probe(
            &jobs,
            &DevelopOptions::default(),
            &ExrSettings::default(),
            &ScheduleOptions {
                memory_limit: limit,
                memory_policy: MemoryPolicy::Fixed(limit),
                max_inflight: 3,
                threads: 2,
                ..Default::default()
            },
            &backend,
            |_| {},
            |source| {
                if *source == jobs[0].input {
                    return Ok(None);
                }
                if *source == jobs[2].input {
                    *backend.reached.lock().unwrap() = true;
                    backend.changed.notify_all();
                }
                source::probe(source, raw::Samples::Mosaic)
            },
        )
        .unwrap();
        assert!(
            batch.frames.iter().all(|frame| frame.result.is_ok()),
            "{:?}",
            batch.frames
        );
        assert!(batch.peak_inflight >= 2 && batch.peak_inflight <= 3);
        assert!(batch.peak_reserved_bytes <= limit);
        assert!(jobs.iter().all(|job| job.output.is_file()));
    }
    #[test]
    fn planned_processing_keeps_shared_scratch_cache_order_and_encoder_metadata() {
        use crate::{
            backend::{DemosaicAlgorithm, ResourceEstimate},
            image::{CfaImage, Interpolation, RgbImage},
        };
        use std::sync::atomic::AtomicUsize;
        #[derive(Debug, PartialEq)]
        enum Event {
            Trim(usize, Size),
            Cache(usize),
            Demosaic,
        }
        #[derive(Clone, Copy, PartialEq)]
        enum Outcome {
            Success,
            Error,
            Panic,
        }
        struct RecordingBackend {
            events: Mutex<Vec<Event>>,
            cache: AtomicUsize,
            outcome: Outcome,
        }
        impl ComputeBackend for RecordingBackend {
            fn name(&self) -> &'static str {
                "recording-cpu"
            }
            fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
                true
            }
            fn working_bytes(
                &self,
                size: Size,
                algorithm: &dyn DemosaicAlgorithm,
            ) -> Result<usize> {
                CpuBackend.working_bytes(size, algorithm)
            }
            fn resources(
                &self,
                size: Size,
                algorithm: &dyn DemosaicAlgorithm,
            ) -> Result<ResourceEstimate> {
                CpuBackend.resources(size, algorithm)
            }
            fn trim_workspace(&self, allowance: usize, size: Size) {
                self.events
                    .lock()
                    .unwrap()
                    .push(Event::Trim(allowance, size));
            }
            fn cached_workspace_bytes(&self) -> usize {
                let bytes = self.cache.load(Ordering::Relaxed);
                self.events.lock().unwrap().push(Event::Cache(bytes));
                bytes
            }
            fn demosaic(
                &self,
                algorithm: &dyn DemosaicAlgorithm,
                input: &CfaImage<Interpolation>,
            ) -> Result<RgbImage<Interpolation>> {
                self.events.lock().unwrap().push(Event::Demosaic);
                self.cache.store(1024, Ordering::Relaxed);
                match self.outcome {
                    Outcome::Success => CpuBackend.demosaic(algorithm, input),
                    Outcome::Error => anyhow::bail!("injected development error"),
                    Outcome::Panic => panic!("injected development panic"),
                }
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("frame.DNG");
        let bytes = test_dng::fixture_with_size(16, 8);
        std::fs::write(&input, &bytes).unwrap();
        let output = dir.path().join("frame.exr");
        let options = DevelopOptions {
            // Pinned planning figures assume the unfiltered DWI working set.
            algorithm: crate::algorithms::configure(&crate::algorithms::DWI, &[]).unwrap(),
            demosaic_transfer: &crate::transfer::LINEAR,
            highlight: std::sync::Arc::new(crate::highlight::OFF),
            ..Default::default()
        };
        let settings = ExrSettings {
            compression: encoding::ExrCompression::Zips,
            parallel_blocks: Some(2),
            overwrite: true,
            ..Default::default()
        };
        let size = Size::new(16, 8).unwrap();
        for unknown in [false, true] {
            for outcome in [Outcome::Success, Outcome::Error, Outcome::Panic] {
                if output.exists() {
                    std::fs::remove_file(&output).unwrap();
                }
                let backend = RecordingBackend {
                    events: Mutex::new(Vec::new()),
                    cache: AtomicUsize::new(0),
                    outcome,
                };
                let limit = 64 * 1024 * 1024;
                let report = run_with_progress_and_probe(
                    &[Job {
                        input: input.clone().into(),
                        output: output.clone(),
                    }],
                    &options,
                    &settings,
                    &ScheduleOptions {
                        memory_limit: limit,
                        memory_policy: MemoryPolicy::Fixed(limit),
                        threads: 2,
                        ..Default::default()
                    },
                    &backend,
                    |_| {},
                    |_| Ok((!unknown).then_some(raw::Probed::mosaic(size))),
                )
                .unwrap();
                assert_eq!(report.frames[0].result.is_ok(), outcome == Outcome::Success);
                assert_eq!(report.peak_inflight, 1);
                // Linear/OFF DWI with two ZIPS blocks: encoding is the largest
                // phase, above decoding the short source.
                assert_eq!(
                    report.peak_reserved_bytes,
                    if unknown { limit } else { 10_684_928 }
                );
                // The fixture records orientation 6: the decoded frame, and
                // so the workspace trim, is already turned.
                let oriented = crate::image::Orientation(6).output_size(size);
                let mut expected = vec![
                    Event::Trim(3072, oriented),
                    Event::Cache(0),
                    Event::Demosaic,
                ];
                // Ordinary failures update retained cache; caught panics preserve
                // the existing early unwind past the second cache query.
                if outcome != Outcome::Panic {
                    expected.push(Event::Cache(1024));
                }
                assert_eq!(*backend.events.lock().unwrap(), expected);
                if outcome == Outcome::Success {
                    let exr = exr::prelude::read_first_flat_layer_from_file(&output).unwrap();
                    assert_eq!(
                        exr.layer_data.attributes.other
                            [&exr::prelude::Text::from("vkraw/encoder-blocks")],
                        exr::meta::attribute::AttributeValue::Text(exr::prelude::Text::from("2")),
                    );
                } else {
                    assert!(!output.exists());
                }
            }
        }
    }
    #[test]
    fn queued_frames_share_one_processing_workspace() {
        let b = budget(120, 4);
        let a = b.acquire_workspace(100, 80, false).unwrap();
        let c = b.acquire_workspace(100, 80, false).unwrap();
        assert_eq!(b.state.lock().unwrap().bytes, 120);
        drop(a);
        assert_eq!(b.state.lock().unwrap().bytes, 100);
        drop(c);
        assert_eq!(b.state.lock().unwrap().bytes, 0);
        let a = b.acquire_workspace(70, 50, false).unwrap();
        let c = b.acquire_workspace(100, 80, false).unwrap();
        assert_eq!(b.state.lock().unwrap().bytes, 120);
        drop(c);
        assert_eq!(b.state.lock().unwrap().bytes, 70);
        drop(a);
        assert!(b.acquire_workspace(121, 100, false).is_err());
    }
    #[test]
    fn limits_exclusivity_and_backpressure() {
        let b = budget(100, 2);
        assert!(b.acquire(101, false).is_err());
        let a = b.acquire(60, false).unwrap();
        let shared = b.clone();
        let (tx, rx) = mpsc::channel();
        let t = std::thread::spawn(move || {
            let l = shared.acquire(50, false).unwrap();
            tx.send(()).unwrap();
            l
        });
        assert!(rx.recv_timeout(Duration::from_millis(20)).is_err());
        drop(a);
        rx.recv_timeout(Duration::from_secs(1)).unwrap();
        drop(t.join().unwrap());
        let e = b.acquire(100, true).unwrap();
        assert_eq!(b.state.lock().unwrap().count, 1);
        drop(e);
        assert_eq!(b.state.lock().unwrap().bytes, 0);
    }
    #[test]
    fn cancelled_admission_and_corrupt_batch() {
        let b = budget(100, 1);
        let cancel = Arc::new(AtomicBool::new(true));
        let error = b
            .acquire_for(1, 0, false, || {}, &cancel, Priority::Batch)
            .err()
            .unwrap();
        assert!(error.downcast_ref::<Cancelled>().is_some());
        assert_eq!(error.to_string(), "cancelled");
        let dir = tempfile::tempdir().unwrap();
        let bad = dir.path().join("bad.dng");
        std::fs::write(&bad, b"bad raw").unwrap();
        let jobs = vec![
            Job {
                input: bad.clone().into(),
                output: dir.path().join("out.exr"),
            },
            Job {
                input: bad.into(),
                output: dir.path().join("out2.exr"),
            },
        ];
        let report = run_cpu(
            &jobs,
            &DevelopOptions::default(),
            &ExrSettings::default(),
            &ScheduleOptions::default(),
        )
        .unwrap();
        assert_eq!(report.frames.len(), 2);
        assert!(report.frames.iter().all(|r| r.result.is_err()));
        assert!(!jobs[0].output.exists());
    }
    #[test]
    fn each_develop_lane_is_charged_a_workspace_and_reverses_exactly() {
        let b = budget(200, 4);
        let a = b.acquire_workspace(100, 80, false).unwrap();
        let c = b.acquire_workspace(100, 80, false).unwrap();
        assert_eq!(b.state.lock().unwrap().bytes, 120);
        // One turn is already charged; a second needs another workspace.
        assert!(b.set_lanes(1));
        assert_eq!(b.state.lock().unwrap().bytes, 120);
        assert!(b.set_lanes(2));
        assert_eq!(b.state.lock().unwrap().bytes, 200);
        // A third would exceed the limit and changes nothing.
        assert!(!b.set_lanes(3));
        assert_eq!(b.state.lock().unwrap().bytes, 200);
        // An idle cache no larger than two workspaces is already covered.
        b.set_cache(150);
        assert_eq!(b.state.lock().unwrap().bytes, 200);
        b.set_cache(0);
        assert!(b.set_lanes(1));
        assert_eq!(b.state.lock().unwrap().bytes, 120);
        assert!(b.set_lanes(0));
        drop((a, c));
        assert_eq!(b.state.lock().unwrap().bytes, 0);
    }
    /// A backend with two develop lanes develops two batch frames at once
    /// when the budget can charge both workspaces, and one at a time when
    /// it cannot.
    #[test]
    fn batch_frames_overlap_development_when_two_workspaces_fit() {
        use crate::{
            backend::DemosaicAlgorithm,
            image::{CfaImage, Interpolation, RgbImage},
        };
        use std::sync::atomic::AtomicUsize;
        const WORKSPACE: usize = 256 << 20;
        struct OverlappingBackend {
            active: AtomicUsize,
            peak: AtomicUsize,
            wait: Duration,
        }
        impl ComputeBackend for OverlappingBackend {
            fn name(&self) -> &'static str {
                "overlapping"
            }
            fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
                true
            }
            fn working_bytes(
                &self,
                size: Size,
                algorithm: &dyn DemosaicAlgorithm,
            ) -> Result<usize> {
                Ok(CpuBackend.working_bytes(size, algorithm)? + WORKSPACE)
            }
            fn develop_lanes(&self, _: Size, _: &dyn DemosaicAlgorithm) -> usize {
                2
            }
            fn demosaic(
                &self,
                algorithm: &dyn DemosaicAlgorithm,
                input: &CfaImage<Interpolation>,
            ) -> Result<RgbImage<Interpolation>> {
                let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
                self.peak.fetch_max(active, Ordering::SeqCst);
                // Give the other frame time to develop beside this one.
                let start = Instant::now();
                while self.peak.load(Ordering::SeqCst) < 2 && start.elapsed() < self.wait {
                    std::thread::sleep(Duration::from_millis(5));
                }
                let output = CpuBackend.demosaic(algorithm, input);
                self.active.fetch_sub(1, Ordering::SeqCst);
                output
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let jobs: Vec<_> = (0..2)
            .map(|index| {
                let input = dir.path().join(format!("{index}.DNG"));
                std::fs::write(&input, test_dng::fixture()).unwrap();
                Job {
                    input: input.into(),
                    output: dir.path().join(format!("{index}.exr")),
                }
            })
            .collect();
        let options = DevelopOptions {
            highlight: Arc::new(crate::highlight::OFF),
            ..Default::default()
        };
        for (limit, wait, overlapped) in [
            (WORKSPACE * 3, Duration::from_secs(5), true),
            (WORKSPACE * 3 / 2, Duration::from_millis(300), false),
        ] {
            for job in &jobs {
                let _ = std::fs::remove_file(&job.output);
            }
            let backend = OverlappingBackend {
                active: AtomicUsize::new(0),
                peak: AtomicUsize::new(0),
                wait,
            };
            let batch = run(
                &jobs,
                &options,
                &ExrSettings::default(),
                &ScheduleOptions {
                    memory_limit: limit,
                    memory_policy: MemoryPolicy::Fixed(limit),
                    max_inflight: 2,
                    threads: 2,
                    ..Default::default()
                },
                &backend,
            )
            .unwrap();
            assert!(
                batch.frames.iter().all(|frame| frame.result.is_ok()),
                "{:?}",
                batch.frames
            );
            assert_eq!(backend.peak.into_inner() == 2, overlapped, "limit {limit}");
            assert_eq!(batch.peak_inflight, 2);
            assert!(batch.peak_reserved_bytes <= limit);
        }
    }
    /// Each frame in flight has an encoder lane: with two in flight, two
    /// frames encode at once; with one, they encode in turn.
    #[test]
    fn frames_in_flight_encode_side_by_side() {
        use std::sync::atomic::AtomicUsize;
        let dir = tempfile::tempdir().unwrap();
        let jobs: Vec<_> = (0..2)
            .map(|index| {
                let input = dir.path().join(format!("{index}.DNG"));
                std::fs::write(&input, test_dng::fixture()).unwrap();
                Job {
                    input: input.into(),
                    output: dir.path().join(format!("{index}.exr")),
                }
            })
            .collect();
        let options = DevelopOptions {
            highlight: Arc::new(crate::highlight::OFF),
            ..Default::default()
        };
        for (max_inflight, wait, overlapped) in [
            (2, Duration::from_secs(5), true),
            (1, Duration::from_millis(300), false),
        ] {
            for job in &jobs {
                let _ = std::fs::remove_file(&job.output);
            }
            let (active, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let mut encoding = Vec::new();
            let mut peak_encoding = 0;
            let batch = run_with_events_and_probe(
                &jobs,
                &options,
                &ExrSettings::default(),
                None,
                &ScheduleOptions {
                    max_inflight,
                    threads: 2,
                    ..Default::default()
                },
                &CpuBackend,
                None,
                |event| match event {
                    Event::Stage {
                        index,
                        stage: Stage::Encoding,
                    } => {
                        encoding.push(index);
                        peak_encoding = peak_encoding.max(encoding.len());
                    }
                    Event::Stage { index, .. } => encoding.retain(|&i| i != index),
                    Event::Frame(frame) => encoding.retain(|&i| i != frame.index),
                },
                |source: &FrameSource| source::probe(source, raw::Samples::Mosaic),
                |job, frame, settings, lanes| {
                    let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(now, Ordering::SeqCst);
                    // Give the other frame time to start encoding beside this one.
                    let start = Instant::now();
                    while peak.load(Ordering::SeqCst) < 2 && start.elapsed() < wait {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    let pending = encode_frame(job, frame, settings, lanes);
                    active.fetch_sub(1, Ordering::SeqCst);
                    pending
                },
                |_, pending: encoding::PendingFile| pending.finish(),
            )
            .unwrap();
            assert!(
                batch.frames.iter().all(|frame| frame.result.is_ok()),
                "{:?}",
                batch.frames
            );
            assert_eq!(
                peak.into_inner() == 2,
                overlapped,
                "{max_inflight} in flight"
            );
            if overlapped {
                assert_eq!(peak_encoding, 2);
            }
            for job in &jobs {
                let exr = exr::prelude::read_first_flat_layer_from_file(&job.output).unwrap();
                assert_eq!(
                    exr.layer_data.attributes.other
                        [&exr::prelude::Text::from("vkraw/encoder-lanes")],
                    exr::meta::attribute::AttributeValue::Text(exr::prelude::Text::from(
                        max_inflight.to_string().as_str()
                    )),
                );
            }
        }
    }

    #[test]
    fn batch_host_admission_preserves_retained_cache_and_reconciles_unknown_size() {
        let mib = 1024 * 1024;
        let opts = ScheduleOptions {
            memory_policy: MemoryPolicy::Fixed(16 * mib),
            memory_limit: 16 * mib,
            max_inflight: 2,
            threads: 1,
            ..Default::default()
        };
        let shared = SharedResources::new(&opts).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));

        // Simulate 12 MiB of retained backend workspace cache from a preview.
        shared.budget.set_cache(12 * mib);
        assert_eq!(shared.reserved_bytes(), 12 * mib);

        // An 8 MiB batch host request cannot fit alongside 12 MiB retained cache
        // inside a 16 MiB budget, and MUST NOT silently clear cache_bytes.
        assert!(shared.acquire_batch_host(8 * mib, false, &cancel).is_err());
        assert_eq!(shared.reserved_bytes(), 12 * mib);

        // Clearing the backend cache explicitly makes room; an exclusive
        // unknown-size lease must still reject a reconciled size > 16 MiB.
        shared.budget.set_cache(0);
        let mut lease = shared.acquire_batch_host(4 * mib, true, &cancel).unwrap();
        assert!(lease.reconcile_host(20 * mib).is_err());
        lease.reconcile_host(10 * mib).unwrap();
        assert_eq!(shared.reserved_bytes(), 10 * mib);
        drop(lease);
        assert_eq!(shared.reserved_bytes(), 0);
    }
}
