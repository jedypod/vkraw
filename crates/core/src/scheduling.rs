//! Bounded decode/develop/encode stages, with one shared compute pool.
//! Reservations live until output completion, covering queued frames as well.
use crate::{
    backend::{ComputeBackend, CpuBackend},
    develop::{self, DevelopOptions},
    encoding::{self, ExrSettings},
    image::Size,
    memory::{MemoryPolicy, format_bytes},
    raw,
    tiling::MemoryLimitedBackend,
};
use anyhow::{Context, Result, ensure};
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
    pub encode: Duration,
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
            "frame requires {}, exceeding memory limit {}",
            format_bytes(bytes),
            format_bytes(self.limit)
        );
        let mut s = self.state.lock().unwrap();
        loop {
            ensure!(!self.cancel.load(Ordering::Relaxed), "cancelled");
            let retained = s
                .workspaces
                .last_key_value()
                .map_or(0, |(n, _)| *n)
                .max(s.cache_bytes);
            let additional = bytes - workspace + workspace.saturating_sub(retained);
            // Refresh before commitments. All pending reservations remain charged
            // against this ceiling, so two decoder admissions cannot spend it twice.
            let available_limit = self.limit.min(match self.policy {
                MemoryPolicy::Fixed(n) => n,
                MemoryPolicy::Auto => (self.available)()
                    .map_or(crate::memory::FALLBACK_BYTES, |n| {
                        crate::memory::headroom(n, 20)
                    }),
            });
            ensure!(
                s.count > 0 || bytes <= available_limit,
                "frame requires {}, available memory budget is {}",
                format_bytes(bytes),
                format_bytes(available_limit)
            );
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
            if !s.exclusive
                && (!exclusive || s.count == 0)
                && s.count < self.inflight
                && additional <= available_limit.saturating_sub(s.bytes)
            {
                break;
            }
            s = self
                .changed
                .wait_timeout(s, Duration::from_millis(100))
                .unwrap()
                .0;
        }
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
pub fn estimate(
    size: Size,
    file_bytes: usize,
    options: &DevelopOptions,
    settings: &ExrSettings,
    backend: &dyn ComputeBackend,
) -> Result<usize> {
    let working = if options.cfa.is_some() {
        size.pixels()
            .checked_mul(4)
            .context("raw workspace overflow")?
    } else {
        backend.working_bytes(size, options.algorithm)?
    };
    overhead(size, file_bytes, options, settings)?
        .checked_add(working)
        .context("resource estimate overflows")
}

fn overhead(
    size: Size,
    file_bytes: usize,
    options: &DevelopOptions,
    settings: &ExrSettings,
) -> Result<usize> {
    // Decoder storage, transfer/highlight scratch, compressed source, codec
    // and metadata allowances. Mosaic/RGB/algorithm workspace is separate.
    let extra = if options.cfa.is_some() {
        0
    } else {
        options
            .demosaic_transfer
            .scratch_bytes_per_pixel()
            .checked_add(options.highlight.requirements().scratch_bytes_per_pixel)
            .context("scratch overflow")?
    };
    let per_pixel = 4usize.checked_add(extra).context("scratch overflow")?;
    // Scheduled settings are already resolved: do not initialize Rayon's global
    // pool from the decoder/control thread while estimating their reservation.
    let threads = settings
        .parallel_blocks
        .unwrap_or_else(rayon::current_num_threads);
    let codec_bytes = settings
        .compression
        .allowance(size, settings.block_limit(size, threads)?)?;
    size.pixels()
        .checked_mul(per_pixel)
        .and_then(|n| n.checked_add(file_bytes.checked_mul(2)?))
        .and_then(|n| n.checked_add(codec_bytes))
        .and_then(|n| n.checked_add(8 * 1024 * 1024))
        .context("resource estimate overflows")
}
// Keep up to three stages overlapped when the budget permits. Automatic mode
// spends the remaining per-frame allowance on compression workers. Explicit
// limits are capped to available work/workers, but never reduced for the budget.
fn resolve_frame_settings(
    size: Size,
    file_bytes: usize,
    options: &DevelopOptions,
    settings: &ExrSettings,
    schedule: &ScheduleOptions,
    overlap: usize,
    backend: &dyn ComputeBackend,
) -> Result<(ExrSettings, usize)> {
    let limit = settings.block_limit(size, schedule.threads)?;
    let mut resolved = settings.clone();
    resolved.parallel_blocks = Some(1);
    let mut workspace_settings = resolved.clone();
    if settings.parallel_blocks.is_some() {
        workspace_settings.parallel_blocks = Some(limit);
    }
    let backend = MemoryLimitedBackend {
        inner: backend,
        workspace_limit: schedule.memory_limit.saturating_sub(overhead(
            size,
            file_bytes,
            options,
            &workspace_settings,
        )?),
    };
    let minimum = estimate(size, file_bytes, options, &resolved, &backend)?;
    let blocks = if settings.parallel_blocks.is_some() {
        limit
    } else {
        let block_bytes = settings.compression.allowance(size, 1)? - 2 * 1024 * 1024;
        let base = minimum - block_bytes;
        let shared = if options.cfa.is_some() {
            0
        } else {
            backend
                .resources(size, options.algorithm)?
                .workspace_bytes
                .min(base)
        };
        (1..=overlap.clamp(1, 3))
            .rev()
            .find_map(|frames| {
                let available = (schedule.memory_limit.saturating_sub(shared) / frames)
                    .checked_sub(base - shared)?;
                let fit = (available / block_bytes).min(limit);
                (fit > 0).then_some(fit)
            })
            .unwrap_or(1)
    };
    resolved.parallel_blocks = Some(blocks);
    // Resolve outside the pool, but estimate using the same worker count that
    // will encode this frame rather than the unrelated global Rayon pool.
    let bytes = minimum
        .checked_add(
            settings.compression.allowance(size, blocks)?
                - settings.compression.allowance(size, 1)?,
        )
        .context("resource estimate overflows")?;
    Ok((resolved, bytes))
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
        .thread_name(|i| format!("vkdemosaic-{i}"))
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
                    let (frame_settings, bytes) = match size {
                        Some(size) => resolve_frame_settings(
                            size,
                            file_bytes,
                            options,
                            settings,
                            schedule,
                            jobs.len().min(schedule.max_inflight),
                            backend,
                        )?,
                        None => (settings.clone(), schedule.memory_limit),
                    };
                    let shared =
                        if options.cfa.is_some() {
                            0
                        } else if let Some(size) = size {
                            let minimum_codec = ExrSettings {
                                parallel_blocks: Some(1),
                                ..frame_settings.clone()
                            };
                            let limited =
                                MemoryLimitedBackend {
                                    inner: backend,
                                    workspace_limit: schedule.memory_limit.saturating_sub(
                                        overhead(size, file_bytes, options, &minimum_codec)?,
                                    ),
                                };
                            limited
                                .resources(size, options.algorithm)?
                                .workspace_bytes
                                .min(bytes)
                        } else {
                            // Unknown-size decode reserves the whole ceiling,
                            // then resolves its lease before entering processing.
                            schedule.memory_limit
                        };
                    let mut lease = decode_budget.acquire_workspace_with_cache(
                        bytes,
                        shared,
                        size.is_none(),
                        || backend.release_workspace(),
                    )?;
                    let start = Instant::now();
                    let frame = pool.install(|| {
                        raw::load_with(&job.input, options.cfa != Some(develop::CfaMode::Raw))
                    })?;
                    let (frame_settings, actual) = resolve_frame_settings(
                        frame.mosaic.size(),
                        file_bytes,
                        options,
                        &frame_settings,
                        schedule,
                        jobs.len().min(schedule.max_inflight),
                        backend,
                    )?;
                    ensure!(
                        actual <= lease.bytes + lease.workspace,
                        "decoded frame requires {}; admitted estimate was {}",
                        format_bytes(actual),
                        format_bytes(lease.bytes + lease.workspace)
                    );
                    if size.is_none() {
                        let overhead =
                            overhead(frame.mosaic.size(), file_bytes, options, &frame_settings)?;
                        let limited = MemoryLimitedBackend {
                            inner: backend,
                            workspace_limit: actual.saturating_sub(overhead),
                        };
                        let shared = if options.cfa.is_some() {
                            0
                        } else {
                            limited
                                .resources(frame.mosaic.size(), options.algorithm)?
                                .workspace_bytes
                        };
                        lease.resolve_exclusive(actual, shared)?;
                    }
                    let workspace_limit = schedule
                        .memory_limit
                        .min(lease.bytes + lease.workspace)
                        .saturating_sub(overhead(
                            frame.mosaic.size(),
                            file_bytes,
                            options,
                            &frame_settings,
                        )?);
                    Ok((
                        frame,
                        lease,
                        start.elapsed(),
                        frame_settings,
                        workspace_limit,
                    ))
                });
                match decoded {
                    Ok((frame, lease, decode_time, frame_settings, workspace_limit)) => {
                        if decoded_tx
                            .send((
                                index,
                                job,
                                frame,
                                lease,
                                decode_time,
                                frame_settings,
                                workspace_limit,
                            ))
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
            for (index, job, frame, lease, decode_time, frame_settings, workspace_limit) in
                decoded_rx
            {
                let developed = guarded(|| {
                    ensure!(!schedule.cancellation.load(Ordering::Relaxed), "cancelled");
                    backend.trim_workspace(workspace_limit, frame.mosaic.size());
                    budget.set_cache(backend.cached_workspace_bytes());
                    let limited = MemoryLimitedBackend {
                        inner: backend,
                        workspace_limit,
                    };
                    let developed = pool.install(|| develop::develop(frame, options, &limited));
                    budget.set_cache(backend.cached_workspace_bytes());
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
        let tx = report_tx.clone();
        let failure = &record_failure;
        scope.spawn(move || {
            for (index, job, mut frame, _lease, decode, frame_settings) in processed_rx {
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
                        develop::DevelopedPixels::Rgb(rgb) => encoding::write(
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
                        } => encoding::write_bayer(
                            &job.output,
                            plane,
                            *pattern,
                            *matrix,
                            frame.crop,
                            &frame_settings,
                            &frame.metadata,
                            frame.output_gamut.as_ref(),
                        ),
                    })
                });
                match result {
                    Ok(()) => {
                        let _ = tx.send(FrameReport {
                            index,
                            job,
                            result: Ok(Timings {
                                decode,
                                demosaic: frame.demosaic_time,
                                color: frame.color_time,
                                encode: start.elapsed(),
                            }),
                        });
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
    fn automatic_blocks_follow_workers_budget_and_frame_count() {
        let size = Size::new(3464, 2304).unwrap();
        let options = DevelopOptions::default();
        let settings = ExrSettings::default();
        let mut schedule = ScheduleOptions {
            memory_limit: 4 * 1024 * 1024 * 1024,
            memory_policy: MemoryPolicy::Fixed(4 * 1024 * 1024 * 1024),
            threads: 32,
            ..Default::default()
        };
        assert_eq!(schedule.memory_limit, 4usize * 1024 * 1024 * 1024);
        // Deliberately resolve from a different pool than the scheduled workers.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let (resolved, bytes) = pool
            .install(|| {
                resolve_frame_settings(
                    size,
                    24 * 1024 * 1024,
                    &options,
                    &settings,
                    &schedule,
                    4,
                    &CpuBackend,
                )
            })
            .unwrap();
        assert_eq!(resolved.parallel_blocks, Some(32));
        assert!(
            (bytes
                - CpuBackend
                    .resources(size, options.algorithm)
                    .unwrap()
                    .workspace_bytes)
                * 3
                + CpuBackend
                    .resources(size, options.algorithm)
                    .unwrap()
                    .workspace_bytes
                <= schedule.memory_limit
        );
        let block_bytes = settings.compression.allowance(size, 1).unwrap() - 2 * 1024 * 1024;
        let base = bytes - settings.compression.allowance(size, 32).unwrap() + 2 * 1024 * 1024;
        let shared = CpuBackend
            .resources(size, options.algorithm)
            .unwrap()
            .workspace_bytes;
        schedule.memory_limit = (base - shared + 7 * block_bytes) * 3 + shared;
        let (resolved, bytes) = resolve_frame_settings(
            size,
            24 * 1024 * 1024,
            &options,
            &settings,
            &schedule,
            4,
            &CpuBackend,
        )
        .unwrap();
        assert_eq!(resolved.parallel_blocks, Some(7));
        assert_eq!((bytes - shared) * 3 + shared, schedule.memory_limit);
        let (resolved, _) = resolve_frame_settings(
            size,
            24 * 1024 * 1024,
            &options,
            &settings,
            &schedule,
            1,
            &CpuBackend,
        )
        .unwrap();
        assert_eq!(resolved.parallel_blocks, Some(32));
        schedule.memory_limit = base + block_bytes;
        let (resolved, bytes) = resolve_frame_settings(
            size,
            24 * 1024 * 1024,
            &options,
            &settings,
            &schedule,
            4,
            &CpuBackend,
        )
        .unwrap();
        assert_eq!(resolved.parallel_blocks, Some(1));
        assert_eq!(bytes, schedule.memory_limit);
        schedule.memory_limit -= 1;
        let (_, bytes) = resolve_frame_settings(
            size,
            24 * 1024 * 1024,
            &options,
            &settings,
            &schedule,
            4,
            &CpuBackend,
        )
        .unwrap();
        // A budget just below the full-frame minimum now tiles demosaic
        // scratch instead of rejecting a frame that can fit smaller work.
        assert!(bytes <= schedule.memory_limit);
        schedule.memory_limit =
            overhead(size, 24 * 1024 * 1024, &options, &resolved).unwrap() + size.pixels() * 16;
        let (_, bytes) = resolve_frame_settings(
            size,
            24 * 1024 * 1024,
            &options,
            &settings,
            &schedule,
            4,
            &CpuBackend,
        )
        .unwrap();
        assert!(
            budget(schedule.memory_limit, 4)
                .acquire(bytes, false)
                .is_err()
        );
    }
    #[test]
    fn explicit_blocks_keep_their_cap_and_small_images_bound_work() {
        let size = Size::new(3464, 2304).unwrap();
        let options = DevelopOptions::default();
        let mut settings = ExrSettings {
            parallel_blocks: Some(32),
            ..Default::default()
        };
        let schedule = ScheduleOptions {
            threads: 8,
            memory_limit: 1,
            ..Default::default()
        };
        let (resolved, bytes) =
            resolve_frame_settings(size, 0, &options, &settings, &schedule, 4, &CpuBackend)
                .unwrap();
        assert_eq!(resolved.parallel_blocks, Some(8));
        assert!(bytes > schedule.memory_limit); // Explicit mode never silently falls back.
        settings.parallel_blocks = None;
        for compression in [
            encoding::ExrCompression::Dwaa,
            encoding::ExrCompression::Piz,
            encoding::ExrCompression::Zip,
            encoding::ExrCompression::Zips,
        ] {
            settings.compression = compression;
            assert_eq!(
                settings.block_limit(Size::new(1, 1).unwrap(), 32).unwrap(),
                1
            );
            assert_eq!(settings.block_limit(size, 1).unwrap(), 1);
        }
        settings.parallel_blocks = Some(0);
        assert!(settings.block_limit(size, 32).is_err());
        settings.parallel_blocks = None;
        assert!(settings.block_limit(size, 0).is_err());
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
