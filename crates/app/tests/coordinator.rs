//! Exports and previews through the application service, on synthetic DNGs.
#[path = "../../../tests/support/dng.rs"]
mod dng;
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex, mpsc},
    time::{Duration, Instant},
};
use vkraw_app::{
    coordinator::{
        Coordinator, Event, ExportEvent, FrameOutcome, PREFETCH_DEVELOP_IDLE, PREFETCH_IDLE,
        PlanRequest, PlaybackEvent, PlaybackRequest, PreviewEvent, PreviewImage, PreviewRequest,
        RunKind, RunSpec, RunSummary,
    },
    queue::{Candidate, FrameId, Queue},
    registry::Registries,
    settings::{
        BackendChoice, Existing, Format, GamutMode, LateralCaMode, Mode, SampleType, Settings,
        WhiteBalanceMode,
    },
    viewer::{Presentation, ViewTarget, ViewerState},
};
use vkraw_core::{scheduling::Boundary, trace::Ran};

fn settings() -> Settings {
    Settings {
        backend: BackendChoice::Cpu,
        parallel: 2,
        threads: Some(2),
        memory_limit: Some(512 * 1024 * 1024),
        ..Default::default()
    }
}
/// A coordinator whose events are forwarded to a channel.
struct Harness {
    coordinator: Coordinator,
    wake: mpsc::Receiver<()>,
}
impl Harness {
    fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        let tx = Mutex::new(tx);
        Self {
            coordinator: Coordinator::new(move || {
                let _ = tx.lock().unwrap().send(());
            }),
            wake: rx,
        }
    }
    /// Collect events until `done` returns true.
    fn until(&self, mut done: impl FnMut(&Event) -> bool) -> Vec<Event> {
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut events = Vec::new();
        loop {
            while let Some(event) = self.coordinator.try_event() {
                let finished = done(&event);
                events.push(event);
                if finished {
                    return events;
                }
            }
            assert!(Instant::now() < deadline, "timed out");
            let _ = self.wake.recv_timeout(Duration::from_millis(50));
        }
    }
    fn finish(&self, run: u64) -> (Vec<Event>, RunSummary) {
        let events = self.until(|e| {
            matches!(e, Event::Export(ExportEvent::Finished { run: r, .. }
                | ExportEvent::Rejected { run: r, .. }) if *r == run)
        });
        let summary = match events.last() {
            Some(Event::Export(ExportEvent::Finished { summary, .. })) => summary.clone(),
            _ => RunSummary::default(),
        };
        (events, summary)
    }
}
fn shoot(dir: &Path, names: &[&str]) -> (Queue, Vec<FrameId>) {
    shoot_with(dir, names, |_| dng::fixture_with_size(24, 16))
}
/// [`shoot`] with each named file's bytes from `file(index)`.
fn shoot_with(
    dir: &Path,
    names: &[&str],
    file: impl Fn(usize) -> Vec<u8>,
) -> (Queue, Vec<FrameId>) {
    let root = dir.join("shoot");
    std::fs::create_dir_all(&root).unwrap();
    let mut queue = Queue::new();
    let canonical = root.canonicalize().unwrap();
    queue.add_root(canonical.clone(), "shoot".into());
    let ids = names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let path = canonical.join(name);
            std::fs::write(&path, file(i)).unwrap();
            match queue.add(Candidate {
                source: path.clone().into(),
                located: path,
            }) {
                vkraw_app::queue::Added::New(id) => id,
                _ => panic!(),
            }
        })
        .collect();
    (queue, ids)
}
fn spec(id: u64, queue: &Queue, frames: &[FrameId], directory: PathBuf, s: &Settings) -> RunSpec {
    let sequences = queue.sequences().to_vec();
    let sequence_anchors = sequences
        .iter()
        .map(|seq| {
            seq.members
                .first()
                .and_then(|m| queue.frame(m.id))
                .map(|f| f.source.clone())
        })
        .collect();
    RunSpec {
        id,
        kind: RunKind::Queue,
        frames: frames
            .iter()
            .map(|&f| (f, queue.input(f).unwrap()))
            .collect(),
        sequences,
        sequence_anchors,
        directory,
        effective: s.resolve(&Registries::BUILTIN).unwrap(),
        lateral_ca_source: None,
    }
}
fn files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if entry.path().is_dir() {
                out.extend(files(&entry.path()));
            } else {
                out.push(entry.path());
            }
        }
    }
    out.sort();
    out
}
fn read_exr(path: &Path) -> (Vec<[f32; 3]>, usize, exr::prelude::LayerAttributes) {
    let image = exr::prelude::read_first_rgba_layer_from_file(
        path,
        |size, _| (vec![[0f32; 3]; size.0 * size.1], size.0),
        |(pixels, width), position, (r, g, b, _): (f32, f32, f32, f32)| {
            pixels[position.1 * *width + position.0] = [r, g, b];
        },
    )
    .unwrap();
    let (pixels, width) = image.layer_data.channel_data.pixels;
    (pixels, width, image.layer_data.attributes)
}
fn attribute(attributes: &exr::prelude::LayerAttributes, key: &str) -> String {
    match &attributes.other[&exr::prelude::Text::from(key)] {
        exr::prelude::AttributeValue::Text(text) => text.to_string(),
        other => panic!("{other:?}"),
    }
}

#[test]
fn preview_writes_nothing_and_render_frame_writes_exactly_one_exr() {
    let d = tempfile::tempdir().unwrap();
    let (queue, ids) = shoot(d.path(), &["a.dng", "b.dng"]);
    let out = d.path().join("renders");
    let h = Harness::new();
    let s = settings();
    let mut viewer = ViewerState::default();
    viewer.open = true;
    let frame = queue.frame(ids[0]).unwrap();
    viewer.set_target(Some(ViewTarget {
        frame: ids[0],
        name: frame.name(),
        source: frame.source.clone(),
    }));
    let effective = s.resolve(&Registries::BUILTIN).unwrap();
    assert!(viewer.needs_request(effective.processing_key()));
    h.coordinator
        .request_preview(viewer.request(&effective).unwrap());
    for event in h.until(|e| matches!(e, Event::Preview(PreviewEvent::Ready(_)))) {
        if let Event::Preview(p) = event {
            viewer.apply(p);
        }
    }
    assert!(matches!(
        viewer.presentation(Some(effective.processing_key())),
        Presentation::Image {
            current: true,
            updating: false,
            ..
        }
    ));
    assert!(!out.exists());
    assert_eq!(files(d.path()).len(), 2, "only the sources");

    let mut single = spec(1, &queue, &ids[..1], out.clone(), &s);
    single.kind = RunKind::Selection;
    h.coordinator.submit(single).ok().unwrap();
    let (events, summary) = h.finish(1);
    assert_eq!((summary.submitted, summary.succeeded), (1, 1), "{events:?}");
    assert_eq!(files(&out), [out.join("shoot/a.exr")]);
    // The export's steps run from the decode to the encode, within its total.
    let timings = events
        .iter()
        .find_map(|e| match e {
            Event::Export(ExportEvent::Frame {
                outcome: FrameOutcome::Succeeded(timings),
                ..
            }) => Some(timings),
            _ => None,
        })
        .unwrap();
    let steps = &timings.trace.steps;
    assert_eq!(steps.first().map(|s| s.name), Some("decode"), "{steps:?}");
    assert_eq!(steps.last().map(|s| s.name), Some("encode"));
    assert!(timings.trace.time() <= timings.total());

    // The preview equals production float development at export coordinates.
    let mut float = s.clone();
    float.sample_type = SampleType::Float;
    float.existing = Existing::Replace;
    h.coordinator
        .submit(spec(2, &queue, &ids[..1], out.clone(), &float))
        .ok()
        .unwrap();
    assert_eq!(h.finish(2).1.succeeded, 1);
    let (pixels, width, _) = read_exr(&out.join("shoot/a.exr"));
    let view = &viewer.image().unwrap().view;
    assert_eq!((view.width, pixels.len() / width), (width, view.height));
    assert_eq!(view.levels[0].rgb, pixels);
}

#[test]
fn a_submission_keeps_its_captured_settings_while_the_preview_uses_edits() {
    let d = tempfile::tempdir().unwrap();
    let names: Vec<String> = (0..4).map(|i| format!("f{i}.dng")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let (queue, ids) = shoot(d.path(), &names);
    let out = d.path().join("out");
    let h = Harness::new();
    let mut captured = settings();
    captured.white_balance.mode = WhiteBalanceMode::None;
    h.coordinator
        .submit(spec(7, &queue, &ids, out.clone(), &captured))
        .ok()
        .unwrap();
    // Edit white balance while the run is active.
    let mut edited = captured.clone();
    edited.white_balance.mode = WhiteBalanceMode::Kelvin;
    edited.white_balance.kelvin = 3200.;
    let effective = edited.resolve(&Registries::BUILTIN).unwrap();
    let mut viewer = ViewerState::default();
    viewer.open = true;
    viewer.set_target(Some(ViewTarget {
        frame: ids[0],
        name: "f0.dng".into(),
        source: queue.frame(ids[0]).unwrap().source.clone(),
    }));
    h.coordinator
        .request_preview(viewer.request(&effective).unwrap());
    let mut ready = None;
    let mut finished = false;
    h.until(|e| {
        match e {
            Event::Preview(PreviewEvent::Ready(image)) => ready = Some(image.clone()),
            Event::Export(ExportEvent::Finished { .. }) => finished = true,
            _ => {}
        }
        ready.is_some() && finished
    });
    let image = ready.unwrap();
    assert!(
        image
            .processing
            .contains(&("white-balance".into(), "kelvin".into()))
    );
    // f0..f3 form a sequence that takes shoot/'s place as f/, starting at 1001.
    for i in 0..names.len() {
        let (_, _, attributes) = read_exr(&out.join(format!("f/f.{:05}.exr", 1001 + i)));
        assert_eq!(attribute(&attributes, "vkraw/white-balance"), "None");
    }
}

#[test]
fn collisions_are_rejected_before_any_directory_is_created() {
    let d = tempfile::tempdir().unwrap();
    let mut queue = Queue::new();
    let mut ids = Vec::new();
    for dir in ["one", "two"] {
        let path = d.path().join(dir).join("frame.dng");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, dng::fixture()).unwrap();
        let path = path.canonicalize().unwrap();
        if let vkraw_app::queue::Added::New(id) = queue.add(Candidate {
            source: path.clone().into(),
            located: path,
        }) {
            ids.push(id);
        }
    }
    let out = d.path().join("out/nested");
    let h = Harness::new();
    // The prospective plan reports the same collision without writing.
    h.coordinator.request_plan(PlanRequest {
        revision: 3,
        sequences: queue.sequences().to_vec(),
        naming: Default::default(),
        frames: ids.iter().map(|&f| (f, queue.input(f).unwrap())).collect(),
        directory: out.clone(),
        overwrite: true,
        movie: false,
        dng_preserve_names: None,
    });
    let plan = h.until(|e| matches!(e, Event::Plan(_)));
    let Some(Event::Plan(plan)) = plan.last() else {
        panic!()
    };
    assert_eq!(plan.revision, 3);
    assert!(
        plan.result
            .as_ref()
            .unwrap_err()
            .contains("output collision")
    );
    let mut s = settings();
    s.existing = Existing::Replace;
    h.coordinator
        .submit(spec(1, &queue, &ids, out.clone(), &s))
        .ok()
        .unwrap();
    let (events, _) = h.finish(1);
    assert!(matches!(
        events.last(),
        Some(Event::Export(ExportEvent::Rejected { message, .. })) if message.contains("output collision")
    ));
    assert!(!d.path().join("out").exists());
}

#[test]
fn skipped_and_cancelled_frames_reach_honest_terminal_counts() {
    let d = tempfile::tempdir().unwrap();
    let names: Vec<String> = (0..8).map(|i| format!("f{i}.dng")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let (queue, ids) = shoot(d.path(), &names);
    let out = d.path().join("out");
    std::fs::create_dir_all(out.join("f")).unwrap();
    std::fs::write(out.join("f/f.01001.exr"), b"existing").unwrap();
    let h = Harness::new();
    let mut s = settings();
    s.parallel = 1;
    h.coordinator
        .submit(spec(9, &queue, &ids, out.clone(), &s))
        .ok()
        .unwrap();
    // Only one submission runs at a time.
    assert!(
        h.coordinator
            .submit(spec(10, &queue, &ids, out.clone(), &s))
            .is_err()
    );
    h.until(|e| matches!(e, Event::Export(ExportEvent::Started { .. })));
    h.coordinator.cancel_export();
    let (events, summary) = h.finish(9);
    assert!(summary.cancel_requested);
    assert_eq!(summary.skipped, 1);
    assert_eq!(
        summary.succeeded + summary.failed + summary.cancelled + summary.skipped,
        summary.submitted,
        "{summary:?}"
    );
    assert_eq!(summary.failed, 0, "{events:?}");
    let outcomes: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::Export(ExportEvent::Frame { outcome, .. }) => Some(outcome.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(outcomes.len(), 7);
    // Completed outputs remain; the skipped file is untouched.
    let written = outcomes
        .iter()
        .filter(|o| matches!(o, FrameOutcome::Succeeded(_)))
        .count();
    assert_eq!(files(&out).len(), written + 1);
    assert_eq!(
        std::fs::read(out.join("f/f.01001.exr")).unwrap(),
        b"existing"
    );
    assert!(
        files(&out)
            .iter()
            .all(|p| p.extension().is_some_and(|e| e == "exr")),
        "no abandoned temporary files"
    );
}

#[test]
fn sequence_lateral_ca_shares_one_solve_per_sequence() {
    let d = tempfile::tempdir().unwrap();
    let names = [
        "a_0001.dng",
        "a_0002.dng",
        "b_0001.dng",
        "b_0002.dng",
        "lone.dng",
    ];
    // Each file's red and blue magnified differently, so each would measure
    // its own solve.
    let (queue, ids) = shoot_with(d.path(), &names, |i| {
        let k = (i + 1) as f64;
        dng::fixture_with_magnification(800, 600, 1. + 0.001 * k, 1. - 0.0007 * k)
    });
    assert_eq!(queue.sequences().len(), 2);
    let out = d.path().join("out");
    let h = Harness::new();
    let mut s = settings();
    s.lateral_ca = LateralCaMode::Sequence;
    h.coordinator
        .submit(spec(1, &queue, &ids, out.clone(), &s))
        .ok()
        .unwrap();
    let (events, summary) = h.finish(1);
    assert_eq!(summary.succeeded, names.len(), "{events:?}");
    let mut models = std::collections::HashMap::new();
    for e in &events {
        if let Event::Export(ExportEvent::Frame { frame, output, .. }) = e {
            let (_, _, attributes) = read_exr(output);
            assert_eq!(
                attribute(&attributes, "vkraw/lateral-ca"),
                "mosaic; sequence; radial; tile=100"
            );
            models.insert(*frame, attribute(&attributes, "vkraw/lateral-ca-model"));
        }
    }
    let model = |i: usize| models[&ids[i]].clone();
    assert_eq!(model(0), model(1));
    assert_eq!(model(2), model(3));
    assert_ne!(model(0), model(2));
    assert_ne!(model(4), model(0));
    assert_ne!(model(4), model(2));
}

#[test]
fn rapid_frame_changes_never_show_an_older_frame_under_a_newer_target() {
    let d = tempfile::tempdir().unwrap();
    let (queue, ids) = shoot(d.path(), &["a.dng", "b.dng", "c.dng"]);
    let h = Harness::new();
    let effective = settings().resolve(&Registries::BUILTIN).unwrap();
    let mut viewer = ViewerState::default();
    viewer.open = true;
    for &id in &ids {
        let frame = queue.frame(id).unwrap();
        assert!(viewer.set_target(Some(ViewTarget {
            frame: id,
            name: frame.name(),
            source: frame.source.clone(),
        })));
        assert!(matches!(
            viewer.presentation(Some(effective.processing_key())),
            Presentation::Loading { ref name, .. } if *name == frame.name()
        ));
        h.coordinator
            .request_preview(viewer.request(&effective).unwrap());
    }
    let shown = Arc::new(Mutex::new(Vec::new()));
    h.until(|e| {
        if let Event::Preview(p) = e
            && viewer.apply(p.clone())
        {
            shown.lock().unwrap().push(viewer.image().unwrap().frame);
        }
        matches!(e, Event::Preview(PreviewEvent::Ready(image)) if image.frame == ids[2])
    });
    assert_eq!(*shown.lock().unwrap(), [ids[2]]);
    // A same-frame settings change keeps the image, marked as updating.
    let mut s = settings();
    s.white_balance.mode = WhiteBalanceMode::None;
    let changed = s.resolve(&Registries::BUILTIN).unwrap();
    assert!(viewer.needs_request(changed.processing_key()));
    viewer.request(&changed).unwrap();
    assert!(matches!(
        viewer.presentation(Some(changed.processing_key())),
        Presentation::Image {
            current: false,
            updating: true,
            ..
        }
    ));
    // Restoring a completed comparison rejects the outstanding settings request.
    let cached = viewer.image().unwrap().clone();
    let target = viewer.image_target().unwrap().clone();
    let obsolete = viewer.request(&changed).unwrap();
    viewer.restore_cached(cached.clone(), target);
    assert!(!viewer.needs_request(cached.processing_key));
    assert!(!viewer.apply(PreviewEvent::Failed {
        revision: obsolete.revision,
        frame: obsolete.frame,
        message: "stale".into()
    }));
    assert!(matches!(
        viewer.presentation(Some(cached.processing_key)),
        Presentation::Image {
            current: true,
            updating: false,
            error: None,
            ..
        }
    ));
    assert!(viewer.request(&changed).unwrap().revision > obsolete.revision);
    // A frame passed during a drag is shown without answering the request:
    // a late preview result is not accepted, and the target is requested
    // again once the drag ends.
    let pending = viewer.request(&changed).unwrap();
    let passed = viewer.image_target().unwrap().clone();
    viewer.show_passing(cached.clone(), passed);
    assert!(!viewer.apply(PreviewEvent::Failed {
        revision: pending.revision,
        frame: pending.frame,
        message: "late".into()
    }));
    assert!(viewer.needs_request(cached.processing_key));
    assert!(viewer.next_revision() > pending.revision);
    // Removing the target clears the viewer.
    viewer.set_target(None);
    assert_eq!(viewer.presentation(None), Presentation::Empty);
    assert!(viewer.image().is_none());
}

#[test]
fn navigating_keeps_previous_pixels_until_the_latest_target_is_ready() {
    let d = tempfile::tempdir().unwrap();
    let (queue, ids) = shoot(d.path(), &["take1.dng", "take2.dng", "take3.dng"]);
    let h = Harness::new();
    let effective = settings().resolve(&Registries::BUILTIN).unwrap();
    let mut viewer = ViewerState::default();
    viewer.open = true;
    let target = |id| {
        let frame = queue.frame(id).unwrap();
        Some(ViewTarget {
            frame: id,
            name: frame.name(),
            source: frame.source.clone(),
        })
    };
    viewer.set_target(target(ids[0]));
    h.coordinator
        .request_preview(viewer.request(&effective).unwrap());
    for event in h.until(|e| matches!(e, Event::Preview(PreviewEvent::Ready(_)))) {
        if let Event::Preview(p) = event {
            viewer.apply(p);
        }
    }
    let previous = viewer.image().unwrap().clone();
    let previous_target = viewer.image_target().unwrap().clone();
    viewer.set_target(target(ids[1]));
    assert!(
        viewer.image().is_some_and(|i| Arc::ptr_eq(i, &previous)),
        "keep completed pixels while decoding the next target"
    );
    assert_eq!(viewer.image_target(), Some(&previous_target));
    let obsolete = viewer.request(&effective).unwrap();
    viewer.set_target(target(ids[2]));
    let latest = viewer.request(&effective).unwrap();
    assert!(
        !viewer.apply(PreviewEvent::Ready(previous.clone())),
        "stale results cannot replace the retained image"
    );
    assert!(!viewer.apply(PreviewEvent::Failed {
        revision: obsolete.revision,
        frame: obsolete.frame,
        message: "obsolete failure".into()
    }));
    assert!(matches!(
        viewer.presentation(Some(effective.processing_key())),
        Presentation::Image {
            current: false,
            updating: true,
            error: None,
            ..
        }
    ));
    viewer.apply(PreviewEvent::Failed {
        revision: latest.revision,
        frame: latest.frame,
        message: "decode failed".into(),
    });
    assert!(matches!(
        viewer.presentation(Some(effective.processing_key())),
        Presentation::Image {
            current: false,
            updating: false,
            error: Some(_),
            ..
        }
    ));
    assert!(Arc::ptr_eq(viewer.image().unwrap(), &previous));
    h.coordinator
        .request_preview(viewer.request(&effective).unwrap());
    for event in
        h.until(|e| matches!(e, Event::Preview(PreviewEvent::Ready(i)) if i.frame == ids[2]))
    {
        if let Event::Preview(p) = event {
            viewer.apply(p);
        }
    }
    assert_eq!(viewer.image().unwrap().frame, ids[2]);
    assert_eq!(viewer.image_target().unwrap().frame, ids[2]);
    assert!(matches!(
        viewer.presentation(Some(effective.processing_key())),
        Presentation::Image {
            current: true,
            updating: false,
            ..
        }
    ));
    viewer.set_target(None);
    assert!(viewer.image().is_none());
}

#[test]
fn prores_exports_one_movie_per_sequence_and_skips_other_frames() {
    let d = tempfile::tempdir().unwrap();
    let (queue, ids) = shoot(
        d.path(),
        &[
            "clip_0001.dng",
            "clip_0002.dng",
            "clip_0004.dng",
            "clip_0005.dng",
            "still.dng",
        ],
    );
    let out = d.path().join("out");
    let mut s = settings();
    s.format = Format::ProRes;
    let h = Harness::new();
    h.coordinator.request_plan(PlanRequest {
        revision: 1,
        sequences: queue.sequences().to_vec(),
        naming: Default::default(),
        frames: ids.iter().map(|&f| (f, queue.input(f).unwrap())).collect(),
        directory: out.clone(),
        overwrite: false,
        movie: true,
        dng_preserve_names: None,
    });
    let events = h.until(|e| matches!(e, Event::Plan(_)));
    let Some(Event::Plan(plan)) = events.last() else {
        panic!()
    };
    // A file sequence's movie takes its folder's place.
    let movie = out.join("clip.mov");
    let outputs: Vec<_> = plan
        .result
        .as_ref()
        .unwrap()
        .iter()
        .map(|(_, o, _)| o.clone())
        .collect();
    assert_eq!(
        outputs[..4],
        [movie.clone(), movie.clone(), movie.clone(), movie.clone()]
    );
    assert_eq!(outputs[4], PathBuf::new());
    h.coordinator
        .submit(spec(1, &queue, &ids, out.clone(), &s))
        .ok()
        .unwrap();
    let (_, summary) = h.finish(1);
    assert_eq!(
        (summary.succeeded, summary.skipped, summary.failed),
        (4, 1, 0)
    );
    assert!(
        summary
            .notes
            .iter()
            .any(|n| n.contains("outside any image sequence"))
    );
    assert!(
        summary
            .notes
            .iter()
            .any(|n| n.contains("1 of 5 frame(s) are black"))
    );
    assert_eq!(files(&out), [movie]);
    // Nothing to make a movie of is rejected before anything is written.
    let lone = d.path().join("lone");
    h.coordinator
        .submit(spec(2, &queue, &ids[4..], lone.clone(), &s))
        .ok()
        .unwrap();
    let (events, _) = h.finish(2);
    assert!(matches!(
        events.last(),
        Some(Event::Export(ExportEvent::Rejected { message, .. })) if message.contains("image sequences")
    ));
    assert!(!lone.exists());
}

#[test]
fn jpeg_exports_one_file_per_frame_named_like_exr_frames() {
    let d = tempfile::tempdir().unwrap();
    let (queue, ids) = shoot(
        d.path(),
        &[
            "clip_0001.dng",
            "clip_0002.dng",
            "clip_0004.dng",
            "still.dng",
        ],
    );
    let output_names = |format: Format| {
        let out = d.path().join(format.id());
        let mut s = settings();
        s.format = format;
        let h = Harness::new();
        h.coordinator
            .submit(spec(1, &queue, &ids, out.clone(), &s))
            .ok()
            .unwrap();
        let (_, summary) = h.finish(1);
        assert_eq!(
            (summary.succeeded, summary.skipped, summary.failed),
            (4, 0, 0)
        );
        files(&out)
            .into_iter()
            .map(|f| f.strip_prefix(&out).unwrap().to_path_buf())
            .collect::<Vec<_>>()
    };
    let exr = output_names(Format::Exr);
    let jpeg = output_names(Format::Jpeg);
    assert_eq!(exr.len(), 4);
    let renamed: Vec<_> = exr.iter().map(|p| p.with_extension("jpg")).collect();
    assert_eq!(jpeg, renamed);
    for name in &jpeg {
        let bytes = std::fs::read(d.path().join("jpeg").join(name)).unwrap();
        assert_eq!(bytes[..3], [0xFF, 0xD8, 0xFF], "{name:?}");
    }
}

#[test]
fn dng_export_preserves_names_copies_sidecars_and_writes_clip_baseline_exposure() {
    use vkraw_app::clip_exposure::{ClipExposures, ClipKey};
    use vkraw_app::settings::{DngBitDepth, DngCodec};

    let d = tempfile::tempdir().unwrap();
    // Give frame 1 and frame 2 slightly different black levels (256 vs 258,
    // within the +4 DN sequence drift headroom) so frame 2 succeeds under
    // frame 1's LUT while an independent LUT resolved from frame 2 differs.
    let (queue, ids) = shoot_with(d.path(), &["A001_0001.DNG", "A001_0002.DNG"], |i| {
        dng::fixture_with_black(24, 16, if i == 0 { 256 } else { 258 })
    });
    let src_dir = queue.frame(ids[0]).unwrap().source.path.parent().unwrap();
    std::fs::write(src_dir.join("A001.wav"), b"RIFF0000WAVE").unwrap();
    std::fs::write(src_dir.join("SPP_metadata.xmp"), b"<xmp/>").unwrap();

    let out = d.path().join("dng_out");
    let mut s = settings();
    s.format = Format::Dng;
    s.dng.compression = DngCodec::Lj92;
    s.dng.bit_depth = DngBitDepth::Bits10;
    s.dng.baseline_exposure = true;
    s.dng.preserve_names = true;
    s.dng.copy_sidecars = true;

    let mut exposures = ClipExposures::default();
    let seq_key = ClipKey::of(&queue, ids[0]).unwrap();
    exposures.set(seq_key, 1.75);

    let effective = s
        .resolve(&Registries::BUILTIN)
        .unwrap()
        .with_clip_exposures(&exposures, &queue);
    let h = Harness::new();

    // Prospective plan keeps original uppercase .DNG filenames.
    h.coordinator.request_plan(PlanRequest {
        revision: 7,
        sequences: queue.sequences().to_vec(),
        naming: effective.naming.clone(),
        frames: ids.iter().map(|&f| (f, queue.input(f).unwrap())).collect(),
        directory: out.clone(),
        overwrite: false,
        movie: false,
        dng_preserve_names: Some(true),
    });
    let events = h.until(|e| matches!(e, Event::Plan(_)));
    let Some(Event::Plan(plan)) = events.last() else {
        panic!()
    };
    let planned_names: Vec<_> = plan
        .result
        .as_ref()
        .unwrap()
        .iter()
        .map(|(_, p, _)| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(planned_names, ["A001_0001.DNG", "A001_0002.DNG"]);

    let run_spec = RunSpec {
        id: 1,
        kind: RunKind::Queue,
        frames: ids.iter().map(|&f| (f, queue.input(f).unwrap())).collect(),
        sequences: queue.sequences().to_vec(),
        sequence_anchors: queue
            .sequences()
            .iter()
            .map(|seq| {
                seq.members
                    .first()
                    .and_then(|m| queue.frame(m.id))
                    .map(|f| f.source.clone())
            })
            .collect(),
        directory: out.clone(),
        effective,
        lateral_ca_source: None,
    };
    h.coordinator.submit(run_spec).ok().unwrap();
    let (_, summary) = h.finish(1);
    assert_eq!(
        (summary.succeeded, summary.skipped, summary.failed),
        (2, 0, 0),
        "{summary:?}"
    );

    let out_files = files(&out);
    assert!(out_files.iter().any(|p| p.ends_with("A001_0001.DNG")));
    assert!(out_files.iter().any(|p| p.ends_with("A001_0002.DNG")));
    assert!(out_files.iter().any(|p| p.ends_with("A001.wav")));
    assert!(out_files.iter().any(|p| p.ends_with("SPP_metadata.xmp")));

    let out_dng = out_files
        .iter()
        .find(|p| p.ends_with("A001_0001.DNG"))
        .unwrap();
    let decoded = vkraw_core::raw::load(out_dng).unwrap();
    assert!(
        (decoded.metadata.exposure_ev.unwrap() - 1.75).abs() < 1e-4,
        "{:?}",
        decoded.metadata.exposure_ev
    );

    // Partial selection / retry of only frame 2 must resolve the exact same
    // sequence LUT via `sequence_anchors` (anchored to frame 1).
    let partial_out = d.path().join("dng_partial");
    let partial_spec = spec(2, &queue, &ids[1..2], partial_out.clone(), &s);
    h.coordinator.submit(partial_spec).ok().unwrap();
    let (_, partial_summary) = h.finish(2);
    assert_eq!(partial_summary.succeeded, 1, "{partial_summary:?}");
    let full_f2 = files(&out)
        .into_iter()
        .find(|p| p.ends_with("A001_0002.DNG"))
        .unwrap();
    let part_f2 = files(&partial_out)
        .into_iter()
        .find(|p| p.ends_with("A001_0002.DNG"))
        .unwrap();
    // Partial selection must NOT copy unrelated directory sidecars (e.g. A001.wav / SPP_metadata.xmp).
    assert!(!files(&partial_out).iter().any(|p| p.ends_with("A001.wav")));
    // Verify independently resolved LUTs for frame 1 and frame 2 actually differ,
    // then confirm the partial run of frame 2 exported the exact same
    // LinearizationTable as the full sequence run (anchored to frame 1).
    let quant = vkraw_core::dng::Quantization::Log { bits: Some(10) };
    let enc_f1 = vkraw_core::dng::SequenceEncoding::resolve_from_file(
        &queue.frame(ids[0]).unwrap().source.path,
        quant,
    )
    .unwrap();
    let enc_f2 = vkraw_core::dng::SequenceEncoding::resolve_from_file(
        &queue.frame(ids[1]).unwrap().source.path,
        quant,
    )
    .unwrap();
    assert_ne!(
        enc_f1.solved_toe(),
        enc_f2.solved_toe(),
        "test fixture requires distinct per-frame LUTs to detect anchor substitution"
    );
    let full_lut = vkraw_core::source::decode_dng_input(
        &vkraw_core::source::FrameSource::still(&full_f2),
        false,
        false,
        false,
    )
    .unwrap()
    .0
    .rawimage
    .linearization_table
    .expect("full export LinearizationTable");
    let part_lut = vkraw_core::source::decode_dng_input(
        &vkraw_core::source::FrameSource::still(&part_f2),
        false,
        false,
        false,
    )
    .unwrap()
    .0
    .rawimage
    .linearization_table
    .expect("partial export LinearizationTable");
    assert_eq!(
        full_lut, part_lut,
        "partial selection must reuse sequence anchor LUT"
    );
    assert_eq!(
        vkraw_core::raw::load(&full_f2).unwrap().mosaic.samples(),
        vkraw_core::raw::load(&part_f2).unwrap().mosaic.samples()
    );
}

/// A timed request develops again a frame whose finished preview is
/// cached, the image left behind, so its steps are timed; the pixels are
/// the same.
#[test]
fn timed_previews_develop_past_the_finished_cache() {
    let d = tempfile::tempdir().unwrap();
    let (queue, ids) = shoot(d.path(), &["a.dng", "b.dng"]);
    let h = Harness::new();
    let s = settings();
    let mut revision = 0;
    let mut preview = |frame: usize, gpu_timing| -> Arc<PreviewImage> {
        revision += 1;
        h.coordinator.request_preview(PreviewRequest {
            frame: ids[frame],
            source: queue.frame(ids[frame]).unwrap().source.clone(),
            revision,
            effective: s.resolve(&Registries::BUILTIN).unwrap(),
            neighbours: vec![queue.frame(ids[1 - frame]).unwrap().source.clone()],
            presolve: None,
            gpu_timing,
        });
        let events = h.until(|e| {
            matches!(
                e,
                Event::Preview(PreviewEvent::Ready(_) | PreviewEvent::Failed { .. })
            )
        });
        match events.last() {
            Some(Event::Preview(PreviewEvent::Ready(image))) => image.clone(),
            other => panic!("{other:?}"),
        }
    };
    // Held as the viewer holds what it shows until the next image is ready.
    let first = preview(0, false);
    let shown = preview(1, false);
    let again = preview(0, false);
    assert_eq!(again.start, Some(Boundary::Developed));
    let shown = (shown, again, preview(1, false));
    let timed = preview(0, true);
    assert_ne!(timed.start, Some(Boundary::Developed));
    drop(shown);
    assert_eq!(first.view.levels[0].rgb, timed.view.levels[0].rgb);
    assert!(!timed.timings.trace.steps.is_empty());
    // Turning timing on asks for the shown frame again; off does not.
    let mut viewer = ViewerState::default();
    viewer.open = true;
    let frame = queue.frame(ids[0]).unwrap();
    viewer.set_target(Some(ViewTarget {
        frame: ids[0],
        name: frame.name(),
        source: frame.source.clone(),
    }));
    let effective = s.resolve(&Registries::BUILTIN).unwrap();
    let key = effective.processing_key();
    assert!(!viewer.request(&effective).unwrap().gpu_timing);
    assert!(!viewer.needs_request(key));
    viewer.set_gpu_timing(true);
    assert!(viewer.needs_request(key));
    assert!(viewer.request(&effective).unwrap().gpu_timing);
    viewer.set_gpu_timing(false);
    assert!(!viewer.needs_request(key));
}

/// Edits restart from the frame kept at the input of the stage edited. A step
/// to another image prefetches its neighbours finished, and pixels match a
/// preview from the file; after an edit they are only decoded.
#[test]
fn previews_restart_from_cached_frames_and_prefetch_neighbours() {
    let d = tempfile::tempdir().unwrap();
    let (queue, ids) = shoot(d.path(), &["a.dng", "b.dng"]);
    let h = Harness::new();
    let mut revision = 0;
    let mut preview = |frame: FrameId, s: &Settings, neighbour: FrameId| -> Arc<PreviewImage> {
        revision += 1;
        h.coordinator.request_preview(PreviewRequest {
            frame,
            source: queue.frame(frame).unwrap().source.clone(),
            revision,
            effective: s.resolve(&Registries::BUILTIN).unwrap(),
            neighbours: vec![queue.frame(neighbour).unwrap().source.clone()],
            presolve: None,
            gpu_timing: false,
        });
        let events = h.until(|e| {
            matches!(
                e,
                Event::Preview(PreviewEvent::Ready(_) | PreviewEvent::Failed { .. })
            )
        });
        match events.last() {
            Some(Event::Preview(PreviewEvent::Ready(image))) => image.clone(),
            other => panic!("{other:?}"),
        }
    };
    let idle = PREFETCH_IDLE + PREFETCH_DEVELOP_IDLE + Duration::from_millis(1500);
    let mut s = settings();
    // Held as the viewer holds what it shows until the next image is ready.
    let opened = preview(ids[0], &s, ids[1]);
    assert_eq!(opened.start, None);
    // The neighbour is developed once the worker has been idle.
    std::thread::sleep(idle);
    let first = preview(ids[1], &s, ids[0]);
    assert_eq!(first.start, Some(Boundary::Developed));
    assert_eq!(first.frame, ids[1]);
    let fresh = Harness::new();
    fresh.coordinator.request_preview(PreviewRequest {
        frame: ids[1],
        source: queue.frame(ids[1]).unwrap().source.clone(),
        revision: 1,
        effective: s.resolve(&Registries::BUILTIN).unwrap(),
        neighbours: Vec::new(),
        presolve: None,
        gpu_timing: false,
    });
    let events = fresh.until(|e| matches!(e, Event::Preview(PreviewEvent::Ready(_))));
    let Some(Event::Preview(PreviewEvent::Ready(uncached))) = events.last() else {
        panic!("{events:?}");
    };
    assert_eq!(uncached.start, None);
    assert_eq!(first.view.levels[0].rgb, uncached.view.levels[0].rgb);
    // The image left behind stays finished.
    assert_eq!(preview(ids[0], &s, ids[1]).start, Some(Boundary::Developed));
    assert_eq!(preview(ids[1], &s, ids[0]).start, Some(Boundary::Developed));
    drop((opened, first));
    s.white_balance.mode = WhiteBalanceMode::None;
    assert_eq!(preview(ids[1], &s, ids[0]).start, Some(Boundary::Decoded));
    // Default RHI reads no white balance, so the interpolation stays valid.
    s.white_balance.mode = WhiteBalanceMode::Camera;
    assert_eq!(
        preview(ids[1], &s, ids[0]).start,
        Some(Boundary::Demosaiced)
    );
    // Gainmatch reads it, so its edits restart at the reconstruction.
    s.highlight = "gainmatch".into();
    assert_eq!(preview(ids[1], &s, ids[0]).start, Some(Boundary::Decoded));
    s.white_balance.mode = WhiteBalanceMode::None;
    assert_eq!(preview(ids[1], &s, ids[0]).start, Some(Boundary::Decoded));
    s.algorithm = "dwi".into();
    assert_eq!(
        preview(ids[1], &s, ids[0]).start,
        Some(Boundary::Highlighted)
    );
    s.algorithm = "ri".into();
    assert_eq!(
        preview(ids[1], &s, ids[0]).start,
        Some(Boundary::Highlighted)
    );
    // After an edit the neighbour was only decoded, as settings may still
    // change.
    std::thread::sleep(idle);
    assert_eq!(preview(ids[0], &s, ids[1]).start, Some(Boundary::Decoded));
}

/// Toggling a setting back serves the image shown before it, finished, while
/// the viewer holds the one it replaces.
#[test]
fn toggling_a_setting_back_shows_the_previous_image() {
    let d = tempfile::tempdir().unwrap();
    let (queue, ids) = shoot(d.path(), &["a.dng"]);
    let h = Harness::new();
    let mut revision = 0;
    let mut preview = |s: &Settings| -> Arc<PreviewImage> {
        revision += 1;
        h.coordinator.request_preview(PreviewRequest {
            frame: ids[0],
            source: queue.frame(ids[0]).unwrap().source.clone(),
            revision,
            effective: s.resolve(&Registries::BUILTIN).unwrap(),
            neighbours: Vec::new(),
            presolve: None,
            gpu_timing: false,
        });
        let events = h.until(|e| {
            matches!(
                e,
                Event::Preview(PreviewEvent::Ready(_) | PreviewEvent::Failed { .. })
            )
        });
        match events.last() {
            Some(Event::Preview(PreviewEvent::Ready(image))) => image.clone(),
            other => panic!("{other:?}"),
        }
    };
    let mut s = settings();
    let on = preview(&s);
    assert_eq!(on.start, None);
    let steps = |image: &PreviewImage| -> Vec<(&'static str, Ran)> {
        image
            .timings
            .trace
            .steps
            .iter()
            .map(|s| (s.name, s.ran))
            .collect()
    };
    let ran = steps(&on);
    assert_eq!(ran.first(), Some(&("decode", Ran::Cpu)));
    assert!(ran.iter().all(|(_, ran)| *ran != Ran::Cached), "{ran:?}");
    assert!(on.timings.trace.time() <= on.timings.total());
    s.lowpass = false;
    let off = preview(&s);
    assert_eq!(off.start, Some(Boundary::Demosaiced));
    assert_ne!(on.view.levels[0].rgb, off.view.levels[0].rgb);
    drop(on);
    s.lowpass = true;
    let on = preview(&s);
    assert_eq!(on.start, Some(Boundary::Developed));
    // A finished image is served with the steps that made it, all cached.
    let cached: Vec<_> = ran.iter().map(|(name, _)| (*name, Ran::Cached)).collect();
    assert_eq!(steps(&on), cached);
    assert_eq!(on.timings.trace.time(), Duration::ZERO);
    drop(off);
    s.lowpass = false;
    let off = preview(&s);
    assert_eq!(off.start, Some(Boundary::Developed));
    assert_ne!(on.view.levels[0].rgb, off.view.levels[0].rgb);
}

/// While a white balance or gamut edit develops, the correction shows what the
/// develop will, at every pyramid level. Anything else gets no correction.
#[test]
fn a_correction_matches_the_develop_of_a_colour_edit() {
    let d = tempfile::tempdir().unwrap();
    let (queue, ids) = shoot(d.path(), &["a.dng"]);
    let h = Harness::new();
    let mut revision = 0;
    let mut preview = |s: &Settings| -> Arc<PreviewImage> {
        revision += 1;
        h.coordinator.request_preview(PreviewRequest {
            frame: ids[0],
            source: queue.frame(ids[0]).unwrap().source.clone(),
            revision,
            effective: s.resolve(&Registries::BUILTIN).unwrap(),
            neighbours: Vec::new(),
            presolve: None,
            gpu_timing: false,
        });
        let events = h.until(|e| {
            matches!(
                e,
                Event::Preview(PreviewEvent::Ready(_) | PreviewEvent::Failed { .. })
            )
        });
        match events.last() {
            Some(Event::Preview(PreviewEvent::Ready(image))) => image.clone(),
            other => panic!("{other:?}"),
        }
    };
    let base = settings();
    let shown = preview(&base);
    let mut edits = Vec::new();
    let mut balanced = base.clone();
    balanced.white_balance.mode = WhiteBalanceMode::Gains;
    balanced.white_balance.gains = [1.3, 1., 2.1];
    edits.push(balanced.clone());
    let mut gamut = base.clone();
    gamut.gamut.mode = GamutMode::Builtin;
    gamut.gamut.builtin = "rec2020".into();
    edits.push(gamut.clone());
    gamut.white_balance = balanced.white_balance.clone();
    edits.push(gamut);
    for edit in edits {
        let effective = edit.resolve(&Registries::BUILTIN).unwrap();
        let correction = shown.correction(&effective).unwrap();
        let developed = preview(&edit);
        for (level, (from, to)) in shown
            .view
            .levels
            .iter()
            .zip(&developed.view.levels)
            .enumerate()
        {
            for (from, to) in from.rgb.iter().zip(&to.rgb) {
                let live = correction.apply(*from);
                for c in 0..3 {
                    let tolerance = 2e-5 * to[c].abs().max(0.01);
                    assert!(
                        (live[c] - to[c]).abs() <= tolerance,
                        "level {level}: {live:?} != {to:?}"
                    );
                }
            }
        }
    }
    let mut filter = base.clone();
    filter.lowpass = false;
    let effective = filter.resolve(&Registries::BUILTIN).unwrap();
    assert!(shown.correction(&effective).is_none());
    let mut cfa = base.clone();
    cfa.mode = Mode::Cfa;
    let shown = preview(&cfa);
    cfa.white_balance.mode = WhiteBalanceMode::None;
    let effective = cfa.resolve(&Registries::BUILTIN).unwrap();
    assert!(shown.correction(&effective).is_none());
}

fn playback_frames(
    queue: &Queue,
    ids: &[FrameId],
) -> Vec<(FrameId, vkraw_core::source::FrameSource)> {
    ids.iter()
        .map(|id| (*id, queue.frame(*id).unwrap().source.clone()))
        .collect()
}
fn playback_ready(events: &[Event]) -> Vec<Arc<PreviewImage>> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Playback(PlaybackEvent::Ready(image)) => Some(image.clone()),
            Event::Playback(PlaybackEvent::Failed { message, .. }) => panic!("{message}"),
            _ => None,
        })
        .collect()
}

#[test]
fn playback_develops_every_listed_frame_as_the_preview_does_and_leaves_its_cache_alone() {
    let d = tempfile::tempdir().unwrap();
    let (queue, ids) = shoot(d.path(), &["a.dng", "b.dng", "c.dng", "d.dng", "e.dng"]);
    let h = Harness::new();
    let effective = settings().resolve(&Registries::BUILTIN).unwrap();
    h.coordinator.request_playback(PlaybackRequest {
        revision: 1,
        effective: effective.clone(),
        frames: playback_frames(&queue, &ids),
        workers: 3,
        finish_running: false,
    });
    let mut seen = 0;
    let events = h.until(|e| {
        seen += matches!(e, Event::Playback(PlaybackEvent::Ready(_))) as usize;
        seen == ids.len()
    });
    let images = playback_ready(&events);
    let mut frames: Vec<_> = images.iter().map(|i| i.frame).collect();
    frames.sort();
    assert_eq!(frames, ids);
    assert!(
        images
            .iter()
            .all(|i| i.revision == 1 && i.processing_key == effective.processing_key())
    );

    // The preview of a played frame reads the file and shows the same pixels.
    let second = images.iter().find(|i| i.frame == ids[1]).unwrap();
    h.coordinator.request_preview(PreviewRequest {
        frame: ids[1],
        source: queue.frame(ids[1]).unwrap().source.clone(),
        revision: 2,
        effective,
        neighbours: Vec::new(),
        presolve: None,
        gpu_timing: false,
    });
    let events = h.until(|e| matches!(e, Event::Preview(PreviewEvent::Ready(_))));
    let Some(Event::Preview(PreviewEvent::Ready(preview))) = events.last() else {
        panic!()
    };
    assert_eq!(preview.start, None);
    assert_eq!(preview.view.levels[0].rgb, second.view.levels[0].rgb);
}

#[test]
fn a_finished_frame_still_listed_is_not_developed_again() {
    let d = tempfile::tempdir().unwrap();
    let (queue, ids) = shoot(d.path(), &["a.dng", "b.dng", "c.dng", "d.dng"]);
    let h = Harness::new();
    let effective = settings().resolve(&Registries::BUILTIN).unwrap();
    let request = |frames: &[FrameId]| PlaybackRequest {
        revision: 1,
        effective: effective.clone(),
        frames: playback_frames(&queue, frames),
        workers: 1,
        finish_running: false,
    };
    h.coordinator.request_playback(request(&ids));
    let mut events = h.until(|e| matches!(e, Event::Playback(PlaybackEvent::Ready(_))));
    // The window has not taken the first frame yet and lists it again.
    h.coordinator.request_playback(request(&ids));
    let mut seen = 1;
    events.extend(h.until(|e| {
        seen += matches!(e, Event::Playback(PlaybackEvent::Ready(_))) as usize;
        seen == ids.len()
    }));
    let mut frames: Vec<_> = playback_ready(&events).iter().map(|i| i.frame).collect();
    frames.sort();
    assert_eq!(frames, ids, "each frame once");

    // A frame that left the list and comes back, as at a loop, develops again.
    h.coordinator.request_playback(request(&ids[1..2]));
    h.coordinator.request_playback(request(&ids[..1]));
    let events = h.until(|e| matches!(e, Event::Playback(PlaybackEvent::Ready(_))));
    let again: Vec<_> = playback_ready(&events).iter().map(|i| i.frame).collect();
    assert_eq!(again, [ids[0]]);
}

#[test]
fn a_new_playback_list_for_other_settings_cancels_the_old_one() {
    let d = tempfile::tempdir().unwrap();
    let (queue, ids) = shoot(d.path(), &["a.dng", "b.dng", "c.dng", "d.dng", "e.dng"]);
    let h = Harness::new();
    let old = settings().resolve(&Registries::BUILTIN).unwrap();
    let mut edited = settings();
    edited.white_balance.mode = WhiteBalanceMode::None;
    let new = edited.resolve(&Registries::BUILTIN).unwrap();
    assert_ne!(old.processing_key(), new.processing_key());
    h.coordinator.request_playback(PlaybackRequest {
        revision: 1,
        effective: old,
        frames: playback_frames(&queue, &ids),
        workers: 1,
        finish_running: false,
    });
    h.coordinator.request_playback(PlaybackRequest {
        revision: 2,
        effective: new.clone(),
        frames: playback_frames(&queue, &ids[4..]),
        workers: 1,
        finish_running: false,
    });
    let events =
        h.until(|e| matches!(e, Event::Playback(PlaybackEvent::Ready(i)) if i.revision == 2));
    let latest: Vec<_> = playback_ready(&events)
        .into_iter()
        .filter(|i| i.processing_key == new.processing_key())
        .map(|i| i.frame)
        .collect();
    assert_eq!(latest, [ids[4]]);
    // At most the frame that was developing finishes under the old list.
    assert!(playback_ready(&events).len() <= 2, "{events:?}");

    h.coordinator.cancel_playback();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !h.coordinator.idle() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn a_drag_lets_the_frame_developing_finish_when_the_list_moves_on() {
    let d = tempfile::tempdir().unwrap();
    let (queue, ids) = shoot(d.path(), &["a.dng", "b.dng", "c.dng"]);
    let h = Harness::new();
    let effective = settings().resolve(&Registries::BUILTIN).unwrap();
    let request = |frames: &[FrameId]| PlaybackRequest {
        revision: 1,
        effective: effective.clone(),
        frames: playback_frames(&queue, frames),
        workers: 1,
        finish_running: true,
    };
    // The pointer passes a and b before a has developed; c is where it stops.
    h.coordinator.request_playback(request(&ids[..1]));
    let deadline = Instant::now() + Duration::from_secs(10);
    while !h.coordinator.idle() && h.coordinator.playback_running() == 0 {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
    h.coordinator.request_playback(request(&ids[1..2]));
    h.coordinator.request_playback(request(&ids[2..]));
    let mut seen = 0;
    let events = h.until(|e| {
        seen += matches!(e, Event::Playback(PlaybackEvent::Ready(_))) as usize;
        seen == 2
    });
    let frames: Vec<_> = playback_ready(&events).iter().map(|i| i.frame).collect();
    // a finishes, b was only queued and is replaced, c follows.
    assert_eq!(frames, [ids[0], ids[2]]);
}
