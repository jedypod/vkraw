//! Bounded decode/develop/encode stages, with one shared compute pool.
//! Reservations live until output completion, covering queued frames as well.
use crate::{
    backend::{ComputeBackend, CpuBackend},
    develop::{self, DevelopOptions},
    encoding::{self, ExrSettings},
    image::Size,
    raw,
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
    // Raw decoder storage, normalized mosaic + output + algorithm scratch,
    // source map / compressed input allowance, and codec / metadata allowances.
    let working = backend.working_bytes(size, options.algorithm)?;
    let extra = options
        .demosaic_transfer
        .scratch_bytes_per_pixel()
        .checked_add(options.highlight.requirements().scratch_bytes_per_pixel)
        .context("scratch overflow")?;
    let per_pixel = 4usize.checked_add(extra).context("scratch overflow")?;
    size.pixels()
        .checked_mul(per_pixel)
        .and_then(|n| n.checked_add(working))
        .and_then(|n| n.checked_add(file_bytes.checked_mul(2)?))
        .and_then(|n| {
            n.checked_add(
                settings
                    .compression
                    .allowance(size, settings.parallel_blocks)
                    .ok()?,
            )
        })
        .and_then(|n| n.checked_add(8 * 1024 * 1024))
        .context("resource estimate overflows")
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
    ensure!(
        settings.parallel_blocks > 0,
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
    std::thread::scope(|scope| {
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
                    let bytes = match size {
                        Some(size) => estimate(size, file_bytes, options, settings, backend)?,
                        None => schedule.memory_limit,
                    };
                    let lease = budget.acquire(bytes, size.is_none())?;
                    let start = Instant::now();
                    let frame = pool.install(|| raw::load(&job.input))?;
                    let actual =
                        estimate(frame.mosaic.size(), file_bytes, options, settings, backend)?;
                    ensure!(
                        actual <= lease.bytes,
                        "decoded frame requires {actual} bytes; admitted estimate was {}",
                        lease.bytes
                    );
                    Ok((frame, lease, start.elapsed()))
                });
                match decoded {
                    Ok((frame, lease, decode_time)) => {
                        if decoded_tx
                            .send((index, job, frame, lease, decode_time))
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
            for (index, job, frame, lease, decode_time) in decoded_rx {
                let developed = guarded(|| {
                    ensure!(!schedule.cancellation.load(Ordering::Relaxed), "cancelled");
                    pool.install(|| develop::develop(frame, options, backend))
                });
                match developed {
                    Ok(frame) => {
                        if processed_tx
                            .send((index, job, frame, lease, decode_time))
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
            for (index, job, mut frame, _lease, decode) in processed_rx {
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
                let result = guarded(|| {
                    ensure!(!schedule.cancellation.load(Ordering::Relaxed), "cancelled");
                    pool.install(|| {
                        encoding::write(
                            &job.output,
                            &frame.rgb,
                            frame.crop,
                            frame.orientation,
                            settings,
                            &frame.metadata,
                            options.gamut.as_ref(),
                        )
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
    });
    drop(report_tx);
    let mut frames: Vec<_> = report_rx.into_iter().collect();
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
