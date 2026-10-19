//! Bounded decode/develop/encode stages, with one shared compute pool.
//! Reservations live until output completion, covering queued frames as well.
mod planning;

use crate::{
    backend::{ComputeBackend, CpuBackend},
    develop::{self, DevelopOptions},
    encoding::{self, ExrSettings},
    image::Size,
    memory::{MemoryPolicy, format_bytes},
    raw,
    tiling::MemoryLimitedBackend,
};
use anyhow::{Result, ensure};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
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
    pub input: PathBuf,
    pub output: PathBuf,
}
#[derive(Clone)]
pub struct ScheduleOptions {
    /// Resolved initial ceiling. Explicit values remain a hard cap.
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
    cache_bytes: usize,
}
struct Budget {
    state: Mutex<State>,
    changed: Condvar,
    limit: usize,
    inflight: usize,
    policy: MemoryPolicy,
    available: fn() -> Option<usize>,
    cancel: Arc<AtomicBool>,
}
struct Lease {
    budget: Arc<Budget>,
    bytes: usize,
    exclusive: bool,
    workspace: usize,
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
        ensure!(
            bytes <= self.budget.limit,
            "{}",
            floor_error("decoded frame", bytes, self.budget.limit)
        );
        let host = bytes - workspace;
        let mut s = self.budget.state.lock().unwrap();
        loop {
            ensure!(!self.budget.cancel.load(Ordering::Relaxed), "cancelled");
            let limit = self.budget.limit.min(match self.budget.policy {
                MemoryPolicy::Fixed(n) => n,
                MemoryPolicy::Auto => (self.budget.available)()
                    .map_or(crate::memory::FALLBACK_BYTES, |n| {
                        crate::memory::headroom(n, 20)
                    }),
            });
            let previous = s
                .workspaces
                .last_key_value()
                .map_or(0, |(n, _)| *n)
                .max(s.cache_bytes);
            let others = s
                .workspaces
                .iter()
                .rev()
                .find_map(|(&n, &count)| (n != self.workspace || count > 1).then_some(n))
                .unwrap_or(0);
            let retained = others.max(workspace).max(s.cache_bytes);
            let next = s.bytes - self.bytes - previous + host + retained;
            if next <= limit {
                let count = s.workspaces.get_mut(&self.workspace).unwrap();
                *count -= 1;
                if *count == 0 {
                    s.workspaces.remove(&self.workspace);
                }
                *s.workspaces.entry(workspace).or_default() += 1;
                s.bytes = next;
                s.peak_bytes = s.peak_bytes.max(next);
                self.bytes = host;
                self.workspace = workspace;
                self.budget.changed.notify_all();
                return Ok(());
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
            bytes <= self.bytes + self.workspace,
            "resolved frame exceeds its decode reservation"
        );
        let mut s = self.budget.state.lock().unwrap();
        let host = bytes - workspace;
        ensure!(
            host <= s.bytes.saturating_sub(workspace.max(s.cache_bytes)),
            "resolved frame and retained cache exceed the decode reservation"
        );
        let previous = (*s.workspaces.last_key_value().unwrap().0).max(s.cache_bytes);
        let count = s.workspaces.get_mut(&self.workspace).unwrap();
        *count -= 1;
        if *count == 0 {
            s.workspaces.remove(&self.workspace);
        }
        *s.workspaces.entry(workspace).or_default() += 1;
        let retained = (*s.workspaces.last_key_value().unwrap().0).max(s.cache_bytes);
        s.bytes = s.bytes - self.bytes - previous + host + retained;
        s.exclusive = false;
        self.bytes = host;
        self.workspace = workspace;
        self.exclusive = false;
        self.budget.changed.notify_all();
        Ok(())
    }
}
impl Budget {
    fn set_cache(&self, bytes: usize) {
        let mut s = self.state.lock().unwrap();
        self.charge_cache(&mut s, bytes);
    }
    /// Charge idle backend storage, or release it when keeping it would take
    /// the reservation above the hard limit.
    fn retain_cache(&self, bytes: usize, release: impl FnOnce()) {
        let mut s = self.state.lock().unwrap();
        let active = s.workspaces.last_key_value().map_or(0, |(n, _)| *n);
        let previous = active.max(s.cache_bytes);
        if s.bytes - previous + active.max(bytes) <= self.limit {
            self.charge_cache(&mut s, bytes);
            return;
        }
        drop(s);
        release();
        self.set_cache(0);
    }
    fn charge_cache(&self, s: &mut State, bytes: usize) {
        let active = s.workspaces.last_key_value().map_or(0, |(n, _)| *n);
        let previous = active.max(s.cache_bytes);
        s.cache_bytes = bytes;
        let current = active.max(bytes);
        s.bytes = s.bytes - previous + current;
        s.peak_bytes = s.peak_bytes.max(s.bytes);
        self.changed.notify_all();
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
    fn acquire_workspace_with_cache(
        self: &Arc<Self>,
        bytes: usize,
        workspace: usize,
        exclusive: bool,
        release_cache: impl Fn(),
    ) -> Result<Lease> {
        ensure!(workspace <= bytes, "workspace exceeds frame reservation");
        ensure!(
            bytes <= self.limit,
            "{}",
            floor_error("frame", bytes, self.limit)
        );
        let mut s = self.state.lock().unwrap();
        let (bytes, workspace) = loop {
            ensure!(!self.cancel.load(Ordering::Relaxed), "cancelled");
            // Refresh before commitments. All pending reservations remain charged
            // against this ceiling, so two decoder admissions cannot spend it twice.
            let available_limit = self.limit.min(match self.policy {
                MemoryPolicy::Fixed(n) => n,
                MemoryPolicy::Auto => (self.available)()
                    .map_or(crate::memory::FALLBACK_BYTES, |n| {
                        crate::memory::headroom(n, 20)
                    }),
            });
            // Exclusive decode uses a ceiling placeholder, not an estimate of
            // the unknown frame. Refresh it after every wait/cache eviction.
            // Known-size requirements remain immutable actual estimates.
            let bytes = if exclusive {
                bytes.min(available_limit)
            } else {
                bytes
            };
            let workspace = workspace.min(bytes);
            let retained = s
                .workspaces
                .last_key_value()
                .map_or(0, |(n, _)| *n)
                .max(s.cache_bytes);
            let additional = bytes - workspace + workspace.saturating_sub(retained);
            if s.count == 0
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
            ensure!(
                !exclusive || s.count > 0 || available_limit > 0,
                "no available memory budget for unknown-size decode"
            );
            ensure!(
                s.count > 0 || bytes <= available_limit,
                "frame requires {}, available memory budget is {}",
                format_bytes(bytes),
                format_bytes(available_limit)
            );
            if !s.exclusive
                && (!exclusive || s.count == 0)
                && s.count < self.inflight
                && additional <= available_limit.saturating_sub(s.bytes)
            {
                break (bytes, workspace);
            }
            s = self
                .changed
                .wait_timeout(s, Duration::from_millis(100))
                .unwrap()
                .0;
        };
        let retained = s
            .workspaces
            .last_key_value()
            .map_or(0, |(n, _)| *n)
            .max(s.cache_bytes);
        s.bytes += bytes - workspace + workspace.saturating_sub(retained);
        *s.workspaces.entry(workspace).or_default() += 1;
        s.count += 1;
        s.exclusive = exclusive;
        s.peak_bytes = s.peak_bytes.max(s.bytes);
        s.peak_count = s.peak_count.max(s.count);
        Ok(Lease {
            budget: self.clone(),
            bytes: bytes - workspace,
            exclusive,
            workspace,
        })
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        let mut s = self.budget.state.lock().unwrap();
        let previous = (*s.workspaces.last_key_value().unwrap().0).max(s.cache_bytes);
        let count = s.workspaces.get_mut(&self.workspace).unwrap();
        *count -= 1;
        if *count == 0 {
            s.workspaces.remove(&self.workspace);
        }
        let retained = s
            .workspaces
            .last_key_value()
            .map_or(0, |(n, _)| *n)
            .max(s.cache_bytes);
        s.bytes -= self.bytes + previous - retained;
        s.count -= 1;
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
    on_frame: impl FnMut(&FrameReport),
) -> Result<BatchReport> {
    run_with_progress_and_probe(
        jobs,
        options,
        settings,
        schedule,
        backend,
        on_frame,
        raw::probe,
    )
}
fn run_with_progress_and_probe(
    jobs: &[Job],
    options: &DevelopOptions,
    settings: &ExrSettings,
    schedule: &ScheduleOptions,
    backend: &dyn ComputeBackend,
    mut on_frame: impl FnMut(&FrameReport),
    probe: impl Fn(&Path) -> Result<Option<Size>> + Send,
) -> Result<BatchReport> {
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
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(schedule.threads)
        .thread_name(|i| format!("vkraw-{i}"))
        .build()?;
    let budget = Arc::new(Budget {
        state: Mutex::new(State::default()),
        changed: Condvar::new(),
        limit: schedule.memory_limit,
        inflight: schedule.max_inflight,
        policy: schedule.memory_policy,
        available: crate::memory::host_available,
        cancel: schedule.cancellation.clone(),
    });
    let (decoded_tx, decoded_rx) = mpsc::sync_channel(schedule.max_inflight);
    let (processed_tx, processed_rx) = mpsc::sync_channel(schedule.max_inflight);
    let (report_tx, report_rx) = mpsc::channel();
    let start = Instant::now();
    let record_failure = |index, job: Job, error: anyhow::Error, tx: &mpsc::Sender<FrameReport>| {
        if schedule.fail_fast {
            schedule.cancellation.store(true, Ordering::Relaxed);
        }
        let _ = tx.send(FrameReport {
            index,
            job,
            result: Err(error),
        });
    };
    let mut frames = std::thread::scope(|scope| {
        let tx = report_tx.clone();
        let decode_budget = budget.clone();
        let pool = &pool;
        let failure = &record_failure;
        scope.spawn(move || {
            for (index, job) in jobs.iter().cloned().enumerate() {
                let decoded = guarded(|| {
                    ensure!(!schedule.cancellation.load(Ordering::Relaxed), "cancelled");
                    let file_bytes = usize::try_from(std::fs::metadata(&job.input)?.len())?;
                    let size = probe(&job.input)?;
                    let plan = planning::FrameResourcePlan::prepare(
                        size,
                        file_bytes,
                        options,
                        settings,
                        schedule,
                        jobs.len(),
                        backend,
                    )?;
                    let requirement = plan.decode_requirement();
                    let mut lease = decode_budget.acquire_workspace_with_cache(
                        requirement.total_bytes,
                        requirement.shared_workspace_bytes,
                        requirement.exclusive,
                        || backend.release_workspace(),
                    )?;
                    let start = Instant::now();
                    let mut frame = pool.install(|| {
                        raw::decode(&job.input, options.cfa != Some(develop::CfaMode::Raw))
                    })?;
                    let (highlights, resources) = match &mut frame {
                        raw::Decoded::Bayer(frame) => {
                            // Wait for device serialization outside the Rayon pool.
                            // CPU fallback alone enters the frame's worker pool.
                            develop::prepare_sensor(frame, options, backend, Some(pool))?;
                            let highlights =
                                pool.install(|| develop::prepare_highlights(frame, options))?;
                            let resources = plan.after_decode_raw(
                                frame,
                                highlights.clipping,
                                lease.bytes + lease.workspace,
                                backend,
                            )?;
                            (Some(highlights), resources)
                        }
                        raw::Decoded::Rgb(frame) => {
                            let resources = plan.after_decode_rgb(
                                frame.rgb.size(),
                                lease.bytes + lease.workspace,
                                backend,
                            )?;
                            (None, resources)
                        }
                    };
                    // Reservation waits are queueing, not RAW decode work.
                    let decode_time =
                        start.elapsed() - highlights.as_ref().map_or(Duration::ZERO, |h| h.time());
                    if let Some(target) = &resources.reservation_target {
                        lease.resize_decoded(
                            target.total_bytes,
                            target.shared_workspace_bytes,
                            || backend.release_workspace(),
                        )?;
                    }
                    Ok((frame, lease, decode_time, resources, highlights))
                });
                match decoded {
                    Ok((frame, lease, decode_time, resources, highlights)) => {
                        if decoded_tx
                            .send((index, job, frame, lease, decode_time, resources, highlights))
                            .is_err()
                        {
                            break;
                        }
                    }
                    Err(e) => failure(index, job, e, &tx),
                }
            }
        });
        let tx = report_tx.clone();
        let failure = &record_failure;
        let budget = budget.clone();
        scope.spawn(move || {
            for (index, job, frame, lease, decode_time, resources, highlights) in decoded_rx {
                let workspace_limit = resources.processing_allowance;
                let half_tiles = resources.half_tile_allowance;
                let frame_settings = resources.settings;
                let developed = guarded(|| {
                    ensure!(!schedule.cancellation.load(Ordering::Relaxed), "cancelled");
                    // Retained storage must fit the workspace of either output.
                    let size = frame.size();
                    let trim = half_tiles.map_or(workspace_limit, |half| {
                        workspace_limit.min(half.saturating_add(size.pixels() * 6))
                    });
                    backend.trim_workspace(trim, size);
                    budget.retain_cache(backend.cached_workspace_bytes(), || {
                        backend.release_workspace()
                    });
                    let limited = MemoryLimitedBackend {
                        inner: backend,
                        workspace_limit,
                        half_tiles,
                        transfer: options.cfa.is_none().then_some(options.demosaic_transfer),
                    };
                    let developed = pool.install(|| match (frame, highlights) {
                        (raw::Decoded::Bayer(frame), Some(highlights)) => {
                            develop::develop_prepared(
                                frame,
                                options,
                                &limited,
                                frame_settings.sample_type,
                                highlights,
                            )
                        }
                        (raw::Decoded::Rgb(frame), _) => develop::develop_rgb(frame, options),
                        (raw::Decoded::Bayer(_), None) => unreachable!("Bayer highlights"),
                    });
                    budget.retain_cache(backend.cached_workspace_bytes(), || {
                        backend.release_workspace()
                    });
                    developed
                });
                match developed {
                    Ok(frame) => {
                        if processed_tx
                            .send((index, job, frame, lease, decode_time, frame_settings))
                            .is_err()
                        {
                            break;
                        }
                    }
                    Err(e) => failure(index, job, e, &tx),
                }
            }
        });
        // Storage sync and atomic publication run here, overlapping the next
        // frame's compression. Pixels and their lease are already released.
        let (written_tx, written_rx) =
            mpsc::sync_channel::<(usize, Job, encoding::PendingFile, Timings)>(2);
        let tx = report_tx.clone();
        let failure = &record_failure;
        scope.spawn(move || {
            for (index, job, pending, mut timings) in written_rx {
                let start = Instant::now();
                match guarded(|| pending.finish()) {
                    Ok(()) => {
                        timings.encode += start.elapsed();
                        let _ = tx.send(FrameReport {
                            index,
                            job,
                            result: Ok(timings),
                        });
                    }
                    Err(e) => failure(index, job, e, &tx),
                }
            }
        });
        let tx = report_tx.clone();
        let failure = &record_failure;
        scope.spawn(move || {
            for (index, job, mut frame, lease, decode, frame_settings) in processed_rx {
                let start = Instant::now();
                frame
                    .metadata
                    .insert("source".into(), job.input.to_string_lossy().into_owned());
                frame
                    .metadata
                    .insert("compression".into(), settings.compression.name().into());
                frame
                    .metadata
                    .insert("dwaa-level".into(), settings.dwa_level.to_string());
                frame.metadata.insert(
                    "sample-type".into(),
                    frame_settings.sample_type.name().into(),
                );
                frame.metadata.insert(
                    "encoder-blocks".into(),
                    frame_settings.parallel_blocks.unwrap().to_string(),
                );
                let result = guarded(|| {
                    ensure!(!schedule.cancellation.load(Ordering::Relaxed), "cancelled");
                    pool.install(|| match &frame.pixels {
                        develop::DevelopedPixels::Rgb(rgb) => encoding::write_pending(
                            &job.output,
                            rgb,
                            frame.crop,
                            frame.orientation,
                            &frame_settings,
                            &frame.metadata,
                            frame.output_gamut.as_ref(),
                        ),
                        develop::DevelopedPixels::RgbHalf(rgb) => encoding::write_half_pending(
                            &job.output,
                            rgb,
                            frame.crop,
                            frame.orientation,
                            &frame_settings,
                            &frame.metadata,
                            frame.output_gamut.as_ref(),
                        ),
                        develop::DevelopedPixels::Bayer {
                            plane,
                            pattern,
                            matrix,
                        } => encoding::write_bayer_pending(
                            &job.output,
                            plane,
                            *pattern,
                            *matrix,
                            frame.crop,
                            frame.orientation,
                            &frame_settings,
                            &frame.metadata,
                            frame.output_gamut.as_ref(),
                        ),
                    })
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
        // Receive before scope joins: otherwise status is delayed until every
        // decode/develop/encode worker has exited. Drop the coordinating sender
        // so the last worker sender closes the stream when the batch is done.
        drop(report_tx);
        report_rx
            .into_iter()
            .inspect(|frame| on_frame(frame))
            .collect::<Vec<_>>()
    });
    frames.sort_by_key(|f| f.index);
    let state = budget.state.lock().unwrap();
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
            limit,
            inflight: count,
            policy: MemoryPolicy::Fixed(limit),
            available: crate::memory::host_available,
            cancel: Arc::new(AtomicBool::new(false)),
        })
    }
    #[test]
    fn decoded_resize_waits_for_prior_frames_without_releasing_its_cfa() {
        let budget = Arc::new(Budget {
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
            limit: 120,
            inflight: 4,
            policy: MemoryPolicy::Fixed(120),
            available: || Some(120),
            cancel: Arc::new(AtomicBool::new(false)),
        });
        let prior = budget.acquire_workspace(90, 30, false).unwrap();
        let mut decoded = budget.acquire_workspace(30, 10, false).unwrap();
        let (tx, rx) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            decoded.resize_decoded(110, 40, || {}).unwrap();
            tx.send((decoded.bytes, decoded.workspace)).unwrap();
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
                limit: schedule.memory_limit,
                inflight: 4,
                policy: MemoryPolicy::Auto,
                available: || Some(40 * 1024 * 1024), // Live ceiling: 32 MiB.
                cancel: Arc::new(AtomicBool::new(false)),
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
            let granted = lease.bytes + lease.workspace;
            assert_eq!(granted, 32 * mib);
            assert!(lease.exclusive);
            assert_eq!(lease.workspace, if cfa.is_some() { 0 } else { granted });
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
                limit: 120,
                inflight: 4,
                policy: MemoryPolicy::Auto,
                available: || {
                    if let Some(tx) = &*CHECKED.lock().unwrap() {
                        let _ = tx.send(());
                    }
                    Some(FREE.load(Ordering::SeqCst))
                },
                cancel: Arc::new(AtomicBool::new(false)),
            });
            let active = b.acquire_workspace(100, 80, false).unwrap();
            b.set_cache(100);
            let released = Arc::new(AtomicUsize::new(0));
            let evictions = released.clone();
            let shared = b.clone();
            let (checked_tx, checked_rx) = mpsc::channel();
            *CHECKED.lock().unwrap() = Some(checked_tx);
            let (done_tx, done_rx) = mpsc::channel();
            let waiter = std::thread::spawn(move || {
                let result = shared.acquire_workspace_with_cache(120, workspace, true, || {
                    assert_eq!(shared.state.lock().unwrap().count, 0);
                    evictions.fetch_add(1, Ordering::Relaxed);
                    // The fresh sample after eviction is lower again.
                    FREE.store(90, Ordering::SeqCst);
                });
                let _ = done_tx.send(result);
            });
            checked_rx.recv_timeout(Duration::from_secs(1)).unwrap();
            FREE.store(100, Ordering::SeqCst);
            drop(active);
            let admitted = done_rx.recv_timeout(Duration::from_secs(1));
            b.cancel.store(true, Ordering::Relaxed);
            b.changed.notify_all();
            waiter.join().unwrap();
            *CHECKED.lock().unwrap() = None;
            let lease = admitted.expect("unknown admission stalled").unwrap();
            assert_eq!(released.load(Ordering::Relaxed), 1);
            assert_eq!(lease.bytes + lease.workspace, 72);
            assert_eq!(lease.workspace, if workspace == 0 { 0 } else { 72 });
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
            limit: 120,
            inflight: 4,
            policy: MemoryPolicy::Auto,
            available: || Some(0),
            cancel: Arc::new(AtomicBool::new(false)),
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
            limit: 100,
            inflight: 3,
            cancel: Arc::new(AtomicBool::new(false)),
            policy: MemoryPolicy::Auto,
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
                limit: 120,
                inflight: 4,
                policy: MemoryPolicy::Auto,
                available: || {
                    if let Some(tx) = &*CHECKED.lock().unwrap() {
                        let _ = tx.send(());
                    }
                    Some(150) // 20% headroom gives the same 120-byte ceiling.
                },
                cancel: Arc::new(AtomicBool::new(false)),
            });
            let active = b.acquire_workspace(100, 80, false).unwrap();
            b.set_cache(100);
            let evictions = Arc::new(AtomicUsize::new(0));
            let shared = b.clone();
            let released = evictions.clone();
            let (checked_tx, checked_rx) = mpsc::channel();
            *CHECKED.lock().unwrap() = Some(checked_tx);
            let (done_tx, done_rx) = mpsc::channel();
            let waiter = std::thread::spawn(move || {
                let result =
                    shared.acquire_workspace_with_cache(bytes, workspace, exclusive, || {
                        assert_eq!(shared.state.lock().unwrap().count, 0);
                        released.fetch_add(1, Ordering::Relaxed);
                    });
                let _ = done_tx.send(result);
            });
            checked_rx.recv_timeout(Duration::from_secs(1)).unwrap();
            // The admission loop signalled while holding the budget lock.
            // Dropping this lease cannot proceed until the waiter releases it.
            drop(active);
            let admitted = done_rx.recv_timeout(Duration::from_secs(1));
            // A regression must fail promptly without leaving a hung thread.
            b.cancel.store(true, Ordering::Relaxed);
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
        let waiter = std::thread::spawn(move || {
            let lease = shared.acquire_workspace(100, 80, false).unwrap();
            tx.send(()).unwrap();
            lease
        });
        assert!(rx.recv_timeout(Duration::from_millis(20)).is_err());
        unknown.resolve_exclusive(70, 50).unwrap();
        let admitted = rx.recv_timeout(Duration::from_secs(1));
        // Ensure a failed regression does not leave a hung thread.
        b.cancel.store(true, Ordering::Relaxed);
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
                input: &crate::image::BayerImage<crate::image::Interpolation>,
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
                    input,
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
            |path| {
                if path == jobs[0].input {
                    return Ok(None);
                }
                if path == jobs[2].input {
                    *backend.reached.lock().unwrap() = true;
                    backend.changed.notify_all();
                }
                raw::probe(path)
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
            image::{BayerImage, Interpolation, RgbImage},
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
                input: &BayerImage<Interpolation>,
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
                        input: input.clone(),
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
                    |_| Ok((!unknown).then_some(size)),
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
                let mut expected = vec![Event::Trim(3072, size), Event::Cache(0), Event::Demosaic];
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
        b.cancel.store(true, Ordering::Relaxed);
        assert!(b.acquire(1, false).is_err());
        let dir = tempfile::tempdir().unwrap();
        let bad = dir.path().join("bad.dng");
        std::fs::write(&bad, b"bad raw").unwrap();
        let jobs = vec![
            Job {
                input: bad.clone(),
                output: dir.path().join("out.exr"),
            },
            Job {
                input: bad,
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
}
