//! Bounded decode/develop/encode stages, with one shared compute pool.
//! Reservations live until output completion, covering queued frames as well.
use crate::{
    backend::{ComputeBackend, CpuBackend},
    develop::{self, DevelopOptions},
    encoding::{self, ExrSettings},
    image::Size,
    raw,
    tiling::MemoryLimitedBackend,
};
use anyhow::{Context, Result, ensure};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

#[derive(Debug, Clone)]
pub struct Job {
    pub input: PathBuf,
    pub output: PathBuf,
}
pub struct ScheduleOptions {
    pub memory_limit: usize,
    pub max_inflight: usize,
    pub threads: usize,
    pub fail_fast: bool,
    pub cancellation: Arc<AtomicBool>,
}
impl Default for ScheduleOptions {
    fn default() -> Self {
        Self {
            memory_limit: 4usize * 1024 * 1024 * 1024,
            max_inflight: 8,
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
}
struct Budget {
    state: Mutex<State>,
    changed: Condvar,
    limit: usize,
    inflight: usize,
    cancel: Arc<AtomicBool>,
}
struct Lease {
    budget: Arc<Budget>,
    bytes: usize,
    exclusive: bool,
}
impl Budget {
    fn acquire(self: &Arc<Self>, bytes: usize, exclusive: bool) -> Result<Lease> {
        ensure!(
            bytes <= self.limit,
            "frame requires {bytes} bytes, exceeding memory limit {}",
            self.limit
        );
        let mut s = self.state.lock().unwrap();
        loop {
            ensure!(!self.cancel.load(Ordering::Relaxed), "cancelled");
            if !s.exclusive
                && (!exclusive || s.count == 0)
                && s.count < self.inflight
                && bytes <= self.limit - s.bytes
            {
                break;
            }
            s = self
                .changed
                .wait_timeout(s, Duration::from_millis(100))
                .unwrap()
                .0;
        }
        s.bytes += bytes;
        s.count += 1;
        s.exclusive = exclusive;
        s.peak_bytes = s.peak_bytes.max(s.bytes);
        s.peak_count = s.peak_count.max(s.count);
        Ok(Lease {
            budget: self.clone(),
            bytes,
            exclusive,
        })
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        let mut s = self.budget.state.lock().unwrap();
        s.bytes -= self.bytes;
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
    let working = if options.raw_bayer.is_some() {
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
    let extra = if options.raw_bayer.is_some() {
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
        (1..=overlap.clamp(1, 3))
            .rev()
            .find_map(|frames| {
                let available = (schedule.memory_limit / frames).checked_sub(base)?;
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
    mut on_frame: impl FnMut(&FrameReport),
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
        let budget = budget.clone();
        let pool = &pool;
        let failure = &record_failure;
        scope.spawn(move || {
            for (index, job) in jobs.iter().cloned().enumerate() {
                let decoded = guarded(|| {
                    ensure!(!schedule.cancellation.load(Ordering::Relaxed), "cancelled");
                    let file_bytes = usize::try_from(std::fs::metadata(&job.input)?.len())?;
                    let size = raw::probe(&job.input)?;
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
                    let lease = budget.acquire(bytes, size.is_none())?;
                    let start = Instant::now();
                    let frame = pool.install(|| {
                        raw::load_with_mode(&job.input, options.raw_bayer.unwrap_or_default())
                    })?;
                    let (frame_settings, actual) = resolve_frame_settings(
                        frame.mosaic.size(),
                        file_bytes,
                        options,
                        &frame_settings,
                        schedule,
                        1,
                        backend,
                    )?;
                    ensure!(
                        actual <= lease.bytes,
                        "decoded frame requires {actual} bytes; admitted estimate was {}",
                        lease.bytes
                    );
                    let workspace_limit =
                        schedule
                            .memory_limit
                            .min(lease.bytes)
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
        scope.spawn(move || {
            for (index, job, frame, lease, decode_time, frame_settings, workspace_limit) in
                decoded_rx
            {
                let developed = guarded(|| {
                    ensure!(!schedule.cancellation.load(Ordering::Relaxed), "cancelled");
                    let limited = MemoryLimitedBackend {
                        inner: backend,
                        workspace_limit,
                    };
                    pool.install(|| develop::develop(frame, options, &limited))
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
                            options.gamut.as_ref(),
                        ),
                        develop::DevelopedPixels::Bayer { plane, .. } => encoding::write_bayer(
                            &job.output,
                            plane,
                            frame.crop,
                            &frame_settings,
                            &frame.metadata,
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
            cancel: Arc::new(AtomicBool::new(false)),
        })
    }
    #[test]
    fn automatic_blocks_follow_workers_budget_and_frame_count() {
        let size = Size::new(3464, 2304).unwrap();
        let options = DevelopOptions::default();
        let settings = ExrSettings::default();
        let mut schedule = ScheduleOptions {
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
        assert!(bytes * 3 <= schedule.memory_limit);
        let block_bytes = settings.compression.allowance(size, 1).unwrap() - 2 * 1024 * 1024;
        let base = bytes - settings.compression.allowance(size, 32).unwrap() + 2 * 1024 * 1024;
        schedule.memory_limit = (base + 7 * block_bytes) * 3;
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
        assert_eq!(bytes * 3, schedule.memory_limit);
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
