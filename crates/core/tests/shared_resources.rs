//! Previews and batches sharing one admission, pool and development stage.
#[path = "../../../tests/support/dng.rs"]
mod dng;
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use vkraw_core::{
    backend::CpuBackend,
    develop::{self, DevelopOptions},
    encoding::{ExrSampleType, ExrSettings},
    image::Size,
    memory::MemoryPolicy,
    scheduling::{
        self, DevelopSlot, Event, Job, Priority, ScheduleOptions, SharedResources, Stage,
    },
};

fn schedule() -> ScheduleOptions {
    ScheduleOptions {
        memory_limit: 256 * 1024 * 1024,
        memory_policy: MemoryPolicy::Fixed(256 * 1024 * 1024),
        max_inflight: 2,
        threads: 2,
        ..Default::default()
    }
}

#[test]
fn preview_develops_float_rgb_in_memory_and_retains_a_charge() {
    let d = tempfile::tempdir().unwrap();
    let input = d.path().join("frame.dng");
    std::fs::write(&input, dng::fixture_with_size(32, 24)).unwrap();
    let schedule = schedule();
    let shared = SharedResources::new(&schedule).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let mut stages = Vec::new();
    let preview = scheduling::develop_preview(
        &input.clone().into(),
        &DevelopOptions::default(),
        &ExrSettings::default(),
        &schedule,
        &CpuBackend,
        &shared,
        &cancel,
        None,
        |frame| {
            assert!(matches!(frame.pixels, develop::DevelopedPixels::Rgb(_)));
            Ok((frame.crop, 4096))
        },
        |stage| stages.push(stage),
    )
    .unwrap();
    // The fixture records orientation 6; frames are oriented at decode.
    assert_eq!((preview.value.width, preview.value.height), (23, 31));
    assert_eq!(
        stages,
        [Stage::Waiting, Stage::Decoding, Stage::Developing],
        "observed stages only"
    );
    // Nothing was written next to the input.
    assert_eq!(std::fs::read_dir(d.path()).unwrap().count(), 1);
    assert_eq!(preview.retention.bytes(), 4096);
    assert_eq!(shared.reserved_bytes(), 4096);
    assert_eq!(shared.active_frames(), 0, "retention takes no frame slot");
    // New limits apply in place; the retained charge carries over.
    let smaller = ScheduleOptions {
        memory_limit: 64 * 1024 * 1024,
        memory_policy: MemoryPolicy::Fixed(64 * 1024 * 1024),
        threads: 3,
        ..schedule.clone()
    };
    assert!(!shared.matches(&smaller));
    assert!(shared.reconfigure(&smaller).unwrap());
    assert!(shared.matches(&smaller));
    assert_eq!(shared.memory_limit(), 64 * 1024 * 1024);
    assert_eq!(shared.pool().current_num_threads(), 3);
    assert_eq!(shared.reserved_bytes(), 4096);
    drop(preview);
    assert_eq!(shared.reserved_bytes(), 0);
}

#[test]
fn preview_reserves_one_encoder_block() {
    let d = tempfile::tempdir().unwrap();
    let input = d.path().join("frame.dng");
    std::fs::write(&input, dng::fixture_with_size(1024, 8)).unwrap();
    let file_bytes = std::fs::metadata(&input).unwrap().len() as usize;
    let options = DevelopOptions {
        demosaic_transfer: &vkraw_core::transfer::LINEAR,
        highlight: Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    };
    let schedule = ScheduleOptions {
        threads: 32,
        ..schedule()
    };
    let shared = SharedResources::new(&schedule).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let preview = scheduling::develop_preview(
        &input.clone().into(),
        &options,
        &ExrSettings::default(),
        &schedule,
        &CpuBackend,
        &shared,
        &cancel,
        None,
        // The processing reservation is still held here.
        |_| Ok((shared.reserved_bytes(), 0)),
        |_| {},
    )
    .unwrap();
    let one_block = ExrSettings {
        sample_type: ExrSampleType::Float,
        parallel_blocks: Some(1),
        ..Default::default()
    };
    let size = Size::new(1024, 8).unwrap();
    let estimate =
        scheduling::estimate(size, file_bytes, &options, &one_block, &CpuBackend).unwrap();
    assert!(preview.value <= estimate, "{} > {estimate}", preview.value);
}

#[test]
fn cancelled_preview_is_rejected_before_admission() {
    let d = tempfile::tempdir().unwrap();
    let input = d.path().join("frame.dng");
    std::fs::write(&input, dng::fixture()).unwrap();
    let schedule = schedule();
    let shared = SharedResources::new(&schedule).unwrap();
    let cancel = Arc::new(AtomicBool::new(true));
    let error = scheduling::develop_preview(
        &input.clone().into(),
        &DevelopOptions::default(),
        &ExrSettings::default(),
        &schedule,
        &CpuBackend,
        &shared,
        &cancel,
        None,
        |_| Ok(((), 0)),
        |_| {},
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("cancelled"));
    assert_eq!(shared.reserved_bytes(), 0);
}

#[test]
fn shared_batch_reports_observed_stages_in_order_and_releases_everything() {
    let d = tempfile::tempdir().unwrap();
    let jobs: Vec<_> = (0..3)
        .map(|i| {
            let input = d.path().join(format!("{i}.dng"));
            std::fs::write(&input, dng::fixture_with_size(16, 12)).unwrap();
            Job {
                input: input.into(),
                output: d.path().join(format!("{i}.exr")),
            }
        })
        .collect();
    let schedule = schedule();
    let shared = SharedResources::new(&schedule).unwrap();
    let mut stages = vec![Vec::new(); jobs.len()];
    let mut done = 0;
    let report = scheduling::run_with_events(
        &jobs,
        &DevelopOptions::default(),
        &ExrSettings::default(),
        &schedule,
        &CpuBackend,
        Some(&shared),
        |event| match event {
            Event::Stage { index, stage } => stages[index].push(stage),
            Event::Frame(frame) => {
                assert!(frame.result.is_ok(), "{:?}", frame.result);
                done += 1;
            }
        },
    )
    .unwrap();
    assert_eq!(done, 3);
    assert_eq!(report.frames.len(), 3);
    for stages in stages {
        assert_eq!(
            stages,
            [
                Stage::Waiting,
                Stage::Decoding,
                Stage::Waiting,
                Stage::Developing,
                Stage::Encoding,
                Stage::Finalizing
            ]
        );
    }
    for job in &jobs {
        assert!(job.output.is_file());
    }
    assert_eq!(shared.reserved_bytes(), 0);
    assert_eq!(shared.active_frames(), 0);
}

#[test]
fn development_slot_alternates_when_both_kinds_wait() {
    let slot = Arc::new(DevelopSlot::default());
    let never = AtomicBool::new(false);
    let held = slot.enter(Priority::Batch, &never).unwrap();
    let order = Arc::new(Mutex::new(Vec::new()));
    let mut threads = Vec::new();
    // Two batch entries and two preview entries queue while the slot is held.
    for (priority, delay) in [
        (Priority::Batch, 0),
        (Priority::Batch, 10),
        (Priority::Preview, 20),
        (Priority::Preview, 30),
    ] {
        let (slot, order) = (slot.clone(), order.clone());
        threads.push(std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(delay));
            let never = AtomicBool::new(false);
            let _entered = slot.enter(priority, &never).unwrap();
            order.lock().unwrap().push(priority);
            std::thread::sleep(Duration::from_millis(20));
        }));
    }
    std::thread::sleep(Duration::from_millis(100));
    drop(held);
    for thread in threads {
        thread.join().unwrap();
    }
    let order = order.lock().unwrap().clone();
    // The last entry was a batch, so a waiting preview goes first, then
    // entries alternate while both kinds remain.
    assert_eq!(
        order,
        [
            Priority::Preview,
            Priority::Batch,
            Priority::Preview,
            Priority::Batch
        ]
    );
}

#[test]
fn cancelled_slot_wait_returns_an_error() {
    let slot = DevelopSlot::default();
    let never = AtomicBool::new(false);
    let _held = slot.enter(Priority::Batch, &never).unwrap();
    let cancel = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let waiter = scope.spawn(|| slot.enter(Priority::Preview, &cancel).is_err());
        std::thread::sleep(Duration::from_millis(50));
        cancel.store(true, Ordering::Relaxed);
        assert!(waiter.join().unwrap());
    });
}

/// Batch frames and previews requested at the same time take turns in the
/// development slot: every preview develops while the batch still runs, and
/// two previews never develop back to back while a batch frame waits.
#[test]
fn previews_and_batch_frames_take_turns_under_simultaneous_demand() {
    use vkraw_core::{
        backend::{ComputeBackend, DemosaicAlgorithm},
        image::{CfaImage, Interpolation, RgbImage, Size},
    };
    /// The CPU, slowed down and logging which kind of frame developed.
    struct Logged(Mutex<Vec<&'static str>>);
    impl ComputeBackend for Logged {
        fn name(&self) -> &'static str {
            "cpu"
        }
        fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
            true
        }
        fn working_bytes(&self, s: Size, a: &dyn DemosaicAlgorithm) -> anyhow::Result<usize> {
            CpuBackend.working_bytes(s, a)
        }
        fn demosaic(
            &self,
            a: &dyn DemosaicAlgorithm,
            i: &CfaImage<Interpolation>,
        ) -> anyhow::Result<RgbImage<Interpolation>> {
            // Batch frames (41x31) and previews (25x19) differ in size.
            let kind = if i.size().pixels() > 1000 {
                "batch"
            } else {
                "preview"
            };
            self.0.lock().unwrap().push(kind);
            std::thread::sleep(Duration::from_millis(40));
            CpuBackend.demosaic(a, i)
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let jobs: Vec<_> = (0..6)
        .map(|i| {
            let input = dir.path().join(format!("batch{i}.DNG"));
            std::fs::write(&input, dng::fixture_with_size(41, 31)).unwrap();
            Job {
                input: input.into(),
                output: dir.path().join(format!("batch{i}.exr")),
            }
        })
        .collect();
    let preview_input = dir.path().join("preview.DNG");
    std::fs::write(&preview_input, dng::fixture_with_size(25, 19)).unwrap();
    let schedule = schedule();
    let shared = SharedResources::new(&schedule).unwrap();
    let backend = Logged(Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        let batch = scope.spawn(|| {
            scheduling::run_with_events(
                &jobs,
                &DevelopOptions::default(),
                &ExrSettings::default(),
                &schedule,
                &backend,
                Some(&shared),
                |_| {},
            )
            .unwrap()
        });
        // Wait for the batch to start developing, then ask for previews.
        while backend.0.lock().unwrap().is_empty() {
            std::thread::yield_now();
        }
        // Three viewers ask at once, so previews and batch frames wait together.
        let previews: Vec<_> = (0..3)
            .map(|_| {
                scope.spawn(|| {
                    let cancel = Arc::new(AtomicBool::new(false));
                    scheduling::develop_preview(
                        &preview_input.clone().into(),
                        &DevelopOptions::default(),
                        &ExrSettings::default(),
                        &schedule,
                        &backend,
                        &shared,
                        &cancel,
                        None,
                        |frame| Ok((frame.crop, 4096)),
                        |_| {},
                    )
                    .unwrap();
                })
            })
            .collect();
        for preview in previews {
            preview.join().unwrap();
        }
        let report = batch.join().unwrap();
        assert!(report.frames.iter().all(|f| f.result.is_ok()));
    });
    let log = backend.0.lock().unwrap().clone();
    assert_eq!(log.iter().filter(|k| **k == "preview").count(), 3);
    // The last preview developed before the last batch frame.
    let last_preview = log.iter().rposition(|k| *k == "preview").unwrap();
    assert!(last_preview < log.len() - 1, "{log:?}");
    // Previews never ran back to back while batch frames remained.
    assert!(
        !log.windows(2).any(|w| w == ["preview", "preview"]),
        "{log:?}"
    );
}
