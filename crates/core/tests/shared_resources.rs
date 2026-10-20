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
    encoding::ExrSettings,
    memory::MemoryPolicy,
    scheduling::{
        self, DevelopGate, Event, Job, Priority, ScheduleOptions, SharedResources, Stage,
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
        &input,
        &DevelopOptions::default(),
        &ExrSettings::default(),
        &schedule,
        &CpuBackend,
        &shared,
        &cancel,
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
fn cancelled_preview_is_rejected_before_admission() {
    let d = tempfile::tempdir().unwrap();
    let input = d.path().join("frame.dng");
    std::fs::write(&input, dng::fixture()).unwrap();
    let schedule = schedule();
    let shared = SharedResources::new(&schedule).unwrap();
    let cancel = Arc::new(AtomicBool::new(true));
    let error = scheduling::develop_preview(
        &input,
        &DevelopOptions::default(),
        &ExrSettings::default(),
        &schedule,
        &CpuBackend,
        &shared,
        &cancel,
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
                input,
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
fn development_gate_alternates_when_both_kinds_wait() {
    let gate = Arc::new(DevelopGate::default());
    let never = AtomicBool::new(false);
    let held = gate.enter(Priority::Batch, &never).unwrap();
    let order = Arc::new(Mutex::new(Vec::new()));
    let mut threads = Vec::new();
    // Two batch entries and two preview entries queue while the gate is held.
    for (priority, delay) in [
        (Priority::Batch, 0),
        (Priority::Batch, 10),
        (Priority::Preview, 20),
        (Priority::Preview, 30),
    ] {
        let (gate, order) = (gate.clone(), order.clone());
        threads.push(std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(delay));
            let never = AtomicBool::new(false);
            let _entered = gate.enter(priority, &never).unwrap();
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
fn cancelled_gate_wait_returns_an_error() {
    let gate = DevelopGate::default();
    let never = AtomicBool::new(false);
    let _held = gate.enter(Priority::Batch, &never).unwrap();
    let cancel = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let waiter = scope.spawn(|| gate.enter(Priority::Preview, &cancel).is_err());
        std::thread::sleep(Duration::from_millis(50));
        cancel.store(true, Ordering::Relaxed);
        assert!(waiter.join().unwrap());
    });
}
