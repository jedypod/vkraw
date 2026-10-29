//! A completion must arrive while later processing is still in flight.
#[path = "../../../tests/support/dng.rs"]
mod dng;
use anyhow::{Result, ensure};
use std::{
    sync::{
        Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use vkraw_core::{
    backend::{ComputeBackend, CpuBackend, DemosaicAlgorithm},
    develop::DevelopOptions,
    encoding::ExrSettings,
    image::{CfaImage, Interpolation, RgbImage, Size},
    scheduling::{self, Job, ScheduleOptions},
};
struct GatedBackend {
    calls: AtomicUsize,
    gate_on: usize,
    completed: Mutex<bool>,
    changed: Condvar,
}
impl ComputeBackend for GatedBackend {
    fn name(&self) -> &'static str {
        "gated-cpu"
    }
    fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
        true
    }
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
        CpuBackend.working_bytes(size, algorithm)
    }
    fn demosaic(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Interpolation>,
    ) -> Result<RgbImage<Interpolation>> {
        if self.calls.fetch_add(1, Ordering::Relaxed) == self.gate_on {
            let (completed, _) = self
                .changed
                .wait_timeout_while(
                    self.completed.lock().unwrap(),
                    Duration::from_secs(5),
                    |completed| !*completed,
                )
                .unwrap();
            ensure!(
                *completed,
                "first completion was withheld until the batch ended"
            );
        }
        CpuBackend.demosaic(algorithm, input)
    }
}
#[test]
fn first_completion_is_delivered_before_later_processing_finishes() {
    let d = tempfile::tempdir().unwrap();
    let jobs: Vec<_> = (0..2)
        .map(|index| {
            let input = d.path().join(format!("frame{index}.DNG"));
            std::fs::write(&input, dng::fixture()).unwrap();
            Job {
                input: input.into(),
                output: d.path().join(format!("frame{index}.exr")),
            }
        })
        .collect();
    let backend = GatedBackend {
        calls: AtomicUsize::new(0),
        gate_on: 1,
        completed: Mutex::new(false),
        changed: Condvar::new(),
    };
    let mut received = Vec::new();
    let batch = scheduling::run_with_progress(
        &jobs,
        &DevelopOptions::default(),
        &ExrSettings::default(),
        &ScheduleOptions {
            threads: 2,
            ..Default::default()
        },
        &backend,
        |frame| {
            assert!(frame.result.is_ok(), "{:?}", frame.result);
            assert!(frame.job.output.is_file());
            // Frames decode in parallel, so either may finish first.
            received.push(frame.index);
            *backend.completed.lock().unwrap() = true;
            backend.changed.notify_all();
        },
    )
    .unwrap();
    received.sort();
    assert_eq!(received, [0, 1]);
    assert_eq!(
        batch.frames.iter().map(|f| f.index).collect::<Vec<_>>(),
        [0, 1]
    );
}
#[test]
fn failed_frames_are_reported_once_and_returned_in_input_order() {
    let d = tempfile::tempdir().unwrap();
    let input = d.path().join("corrupt.DNG");
    std::fs::write(&input, b"corrupt").unwrap();
    let jobs: Vec<_> = (0..3)
        .map(|index| Job {
            input: input.clone().into(),
            output: d.path().join(format!("{index}.exr")),
        })
        .collect();
    let mut received = Vec::new();
    let batch = scheduling::run_with_progress(
        &jobs,
        &DevelopOptions::default(),
        &ExrSettings::default(),
        &ScheduleOptions {
            threads: 2,
            ..Default::default()
        },
        &CpuBackend,
        |frame| {
            assert!(frame.result.is_err());
            received.push(frame.index);
        },
    )
    .unwrap();
    received.sort();
    assert_eq!(received, [0, 1, 2]);
    assert_eq!(
        batch.frames.iter().map(|f| f.index).collect::<Vec<_>>(),
        [0, 1, 2]
    );
}

#[test]
fn completion_order_can_differ_from_returned_input_order() {
    let d = tempfile::tempdir().unwrap();
    let good = d.path().join("good.DNG");
    let bad = d.path().join("bad.DNG");
    std::fs::write(&good, dng::fixture()).unwrap();
    std::fs::write(&bad, b"corrupt").unwrap();
    let jobs = [
        Job {
            input: good.into(),
            output: d.path().join("good.exr"),
        },
        Job {
            input: bad.into(),
            output: d.path().join("bad.exr"),
        },
    ];
    let backend = GatedBackend {
        calls: AtomicUsize::new(0),
        gate_on: 0,
        completed: Mutex::new(false),
        changed: Condvar::new(),
    };
    let mut received = Vec::new();
    let batch = scheduling::run_with_progress(
        &jobs,
        &DevelopOptions::default(),
        &ExrSettings::default(),
        &ScheduleOptions {
            threads: 2,
            ..Default::default()
        },
        &backend,
        |frame| {
            received.push(frame.index);
            if frame.index == 1 {
                assert!(frame.result.is_err());
                *backend.completed.lock().unwrap() = true;
                backend.changed.notify_all();
            } else {
                assert!(frame.result.is_ok());
            }
        },
    )
    .unwrap();
    assert_eq!(received, [1, 0]);
    assert_eq!(
        batch.frames.iter().map(|f| f.index).collect::<Vec<_>>(),
        [0, 1]
    );
}
