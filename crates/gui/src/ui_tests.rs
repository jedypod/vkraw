//! The real application driven headlessly through egui's test harness:
//! widgets are found by their accessible labels, frames are painted with
//! wgpu, and work runs on the ordinary worker threads.
#[path = "../../../tests/support/dng.rs"]
#[allow(dead_code)]
mod dng;
#[path = "../../../tests/support/mlv.rs"]
mod mlv;
use crate::{
    app::{ImportSource, Startup, VKrawApp},
    render::ImageRenderer,
    viewer_ui::Framing,
};
use eframe::egui;
use egui_kittest::{
    Harness,
    kittest::{NodeT, Queryable},
};
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use vkraw_app::{
    queue::{Status, StatusKind},
    settings::{BackendChoice, WhiteBalanceMode},
    viewer::Presentation,
};
use vkraw_core::raw::Layout;

/// The app on a wgpu renderer, or None without any adapter (then
/// VKRAW_REQUIRE_VULKAN=1 fails instead of skipping).
fn harness(output: &Path) -> Option<Harness<'static, VKrawApp>> {
    harness_scaled(output, 1.)
}
fn harness_scaled(output: &Path, scale: f32) -> Option<Harness<'static, VKrawApp>> {
    let instance = wgpu::Instance::default();
    if pollster::block_on(instance.request_adapter(&Default::default())).is_err() {
        assert!(
            std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
            "no GPU adapter for the UI tests"
        );
        eprintln!("skipping UI test: no GPU adapter");
        return None;
    }
    let output = output.to_owned();
    let harness = Harness::builder()
        .with_size([1500., 950.])
        .with_pixels_per_point(scale)
        .wgpu()
        .build_eframe(move |cc| {
            let mut app = VKrawApp::new(
                cc,
                Vec::new(),
                Startup {
                    output: Some(output),
                    ephemeral: true,
                    // Legacy flat-queue tests; sequence behavior has its own test.
                    detect_sequences: Some(false),
                    ..Default::default()
                },
            );
            // Deterministic, device-independent processing for the test.
            app.settings.backend = BackendChoice::Cpu;
            app.settings.parallel = 2;
            app.settings.threads = Some(2);
            app.settings_changed();
            app
        });
    Some(harness)
}
/// Import `paths` as the Add buttons do.
fn add(h: &mut Harness<'static, VKrawApp>, paths: Vec<PathBuf>) {
    let ctx = h.ctx.clone();
    h.state_mut().import(&ctx, paths, ImportSource::Paths);
}
fn viewer(app: &VKrawApp) -> std::sync::MutexGuard<'_, crate::viewer_ui::ViewerShared> {
    app.viewer.lock().unwrap()
}
/// The live preview's revision.
fn revision(app: &VKrawApp) -> u64 {
    viewer(app).state.image().unwrap().revision
}
fn until(h: &mut Harness<'static, VKrawApp>, what: &str, done: impl Fn(&VKrawApp) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(90);
    while !done(h.state()) {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        h.step();
        std::thread::sleep(Duration::from_millis(15));
    }
    h.step();
}
/// Render the selection from the context menu of the selected row `row`.
fn render_selected(h: &mut Harness<'static, VKrawApp>, row: &str) {
    h.get_by_label(row).click_secondary();
    h.step();
    h.get_by_label_contains("selected frames").click_accesskit();
    h.step();
}
fn shoot(dir: &Path, n: usize) -> PathBuf {
    let root = dir.join("shoot");
    std::fs::create_dir_all(root.join("b")).unwrap();
    for i in 0..n {
        let sub = if i % 2 == 0 { "" } else { "b/" };
        std::fs::write(
            root.join(format!("{sub}f{i}.dng")),
            dng::fixture_with_size(32, 24),
        )
        .unwrap();
    }
    root
}
fn files(dir: &Path) -> usize {
    let mut n = 0;
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if entry.path().is_dir() {
            n += files(&entry.path());
        } else {
            n += 1;
        }
    }
    n
}

#[test]
fn queue_curation_processing_and_the_single_viewer() {
    let d = tempfile::tempdir().unwrap();
    let root = shoot(d.path(), 4);
    let out = d.path().join("out");
    let Some(mut h) = harness(&out) else {
        return;
    };
    add(&mut h, vec![root.clone()]);
    until(&mut h, "import", |a| !a.scanning() && a.queue.len() == 4);
    // The imported root is expanded; nested folders and frames are rows.
    h.get_by_label("b");
    h.get_by_label("f0.dng");

    // Opening the viewer develops in memory and writes nothing.
    h.get_by_label("f0.dng").click_accesskit();
    h.step();
    h.key_press(egui::Key::Enter);
    until(&mut h, "first preview", |a| {
        let v = viewer(a);
        matches!(
            v.state.presentation(v.processing_key),
            Presentation::Image { current: true, .. }
        )
    });
    assert!(!out.exists(), "a preview never writes an EXR");
    h.render().expect("render frame with the viewer");
    {
        let render = h.state().render_state.clone().unwrap();
        let renderer = render.renderer.read();
        let image = renderer.callback_resources.get::<ImageRenderer>().unwrap();
        assert!(image.draw_count() > 0 && image.resident_bytes() > 0);
    }

    // Display controls redraw only: no new processing request.
    let first = revision(h.state());
    assert!(viewer(h.state()).state.display.tonescale);
    h.get_by_label("tonescale").click_accesskit();
    h.step();
    assert!(!viewer(h.state()).state.display.tonescale);
    viewer(h.state()).state.display.exposure = -2.;
    viewer(h.state()).state.display.gamma = 1.;
    for _ in 0..5 {
        h.step();
    }
    assert!(!h.state().coordinator.preview_busy());
    assert!(
        !viewer(h.state())
            .state
            .needs_request(h.state().valid_effective().unwrap().processing_key())
    );
    // Selecting another frame retargets the open viewer; a processing edit
    // requests a new revision.
    // Accessibility actions, since the embedded viewer window may cover
    // the row (natively it is a separate window).
    h.get_by_label("f2.dng").click_accesskit();
    until(&mut h, "second frame", |a| {
        let v = viewer(a);
        v.state.image().is_some_and(|i| i.revision > first)
            && v.state.target().is_some_and(|t| t.name == "f2.dng")
    });
    let shown = revision(h.state());
    h.state_mut().settings.white_balance.mode = WhiteBalanceMode::None;
    h.state_mut().settings_changed();
    until(&mut h, "updated preview", |a| {
        viewer(a).state.image().is_some_and(|i| i.revision > shown)
    });
    // Display preferences were kept across frames and updates.
    assert!(!viewer(h.state()).state.display.tonescale);
    assert_eq!(viewer(h.state()).state.display.exposure, -2.);

    // Process queue exports every frame, including collapsed rows.
    h.get_by_label("⊟ Collapse all").click_accesskit();
    h.step();
    h.get_by_label("▶ Render queue").click_accesskit();
    until(&mut h, "batch", |a| {
        a.coordinator.export_active().is_none()
            && a.run.as_ref().is_some_and(|r| r.finished.is_some())
    });
    let run = h.state().run.as_ref().unwrap();
    assert_eq!((run.submitted, run.succeeded, run.failed), (4, 4, 0));
    assert_eq!(files(&out), 4);
    assert!(
        h.state()
            .queue
            .frames()
            .all(|f| f.status_kind() == StatusKind::Succeeded)
    );

    // A second run skips existing outputs.
    h.get_by_label("▶ Render queue").click_accesskit();
    until(&mut h, "second batch", |a| {
        a.run
            .as_ref()
            .is_some_and(|r| r.id == 2 && r.finished.is_some())
    });
    assert_eq!(h.state().run.as_ref().unwrap().skipped, 4);

    // Removing a folder removes its frames from the queue, never from disk.
    h.get_by_label("⊞ Expand all").click_accesskit();
    h.step();
    h.get_by_label("b").click_accesskit();
    h.step();
    h.key_press(egui::Key::Delete);
    h.step();
    assert_eq!(h.state().queue.len(), 2);
    assert_eq!(files(&root), 4, "sources are untouched");
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Z);
    h.step();
    assert_eq!(h.state().queue.len(), 4);
    assert!(
        h.state()
            .queue
            .frames()
            .all(|f| matches!(f.status, Status::Skipped))
    );
}

#[test]
fn sequences_scrub_existing_frames_preserve_group_selection_and_export_every_member() {
    use vkraw_app::queue::NodeKey;
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("sequence");
    let out = d.path().join("out");
    std::fs::create_dir(&root).unwrap();
    for name in [
        "take_000001.DNG",
        "take_3.DNG",
        "take_000004.DNG",
        "take_5.DNG",
    ] {
        std::fs::write(root.join(name), dng::fixture_with_size(40, 30)).unwrap();
    }
    let Some(mut h) = harness(&out) else {
        return;
    };
    h.state_mut().set_detect_sequences(true);
    add(&mut h, vec![root]);
    until(&mut h, "sequence import", |a| {
        !a.scanning() && a.queue.len() == 4
    });
    let group = h.state().queue.sequences()[0].clone();
    let key = NodeKey::Sequence(group.key.clone());
    h.get_by_label(&group.label()).click_accesskit();
    h.step();
    h.key_press(egui::Key::Enter);
    until(&mut h, "first sequence preview", |a| {
        viewer(a)
            .state
            .image()
            .is_some_and(|i| i.frame == group.members[0].id)
    });
    assert!(h.state().queue_view.selected.contains(&key));
    assert_eq!(
        h.state().queue_view.selected_frames(&h.state().queue).len(),
        4
    );
    let slider = h.get_by_label("Sequence frame").rect();
    let [left, _, right, bottom] = viewer(h.state()).last_layout.unwrap().0;
    assert!(
        slider.top() >= bottom - 1.,
        "sequence slider is below the image"
    );
    assert!(
        slider.width() > (right - left) * 0.5,
        "timeline uses the viewer width: {slider:?}"
    );
    {
        let mut viewer = viewer(h.state());
        viewer.framing = Framing::Manual;
        viewer.zoom = 4.;
        viewer.center = [13., 11.];
    }
    // Arrow on the slider advances one existing frame, crossing the gap 1 -> 3.
    h.get_by_label("Sequence frame").focus();
    h.step();
    h.key_press(egui::Key::ArrowRight);
    until(&mut h, "gap-crossing sequence preview", |a| {
        viewer(a)
            .state
            .image()
            .is_some_and(|i| i.frame == group.members[1].id)
    });
    assert!(h.state().queue_view.selected.contains(&key));
    assert_eq!(
        h.state().queue_view.selected_frames(&h.state().queue).len(),
        4
    );
    {
        let viewer = viewer(h.state());
        assert_eq!(
            viewer.framing,
            Framing::Manual,
            "sequence navigation preserves manual zoom/pan"
        );
        assert_eq!(viewer.zoom, 4.);
        assert_eq!(viewer.center, [13., 11.]);
    }
    assert!(!out.exists(), "scrubbing is preview only");
    h.state_mut().queue_view.filter.text = "no-matching-frame".into();
    h.step();
    assert_eq!(
        h.state().queue_view.selected_frames(&h.state().queue).len(),
        4,
        "fully filtered sequence selections retain every member"
    );
    h.state_mut().queue_view.filter.text.clear();
    h.step();
    let first = revision(h.state());
    // Toggling grouping preserves selection, image and all export paths.
    h.get_by_label("Image sequences").click_accesskit();
    h.step();
    h.step();
    assert!(!h.state().queue.detect_sequences());
    assert!(viewer(h.state()).sequence.is_none());
    assert_eq!(
        h.state().queue_view.selected_frames(&h.state().queue).len(),
        4
    );
    assert_eq!(revision(h.state()), first);
    h.get_by_label("Image sequences").click_accesskit();
    h.step();
    assert!(viewer(h.state()).sequence.is_some());
    render_selected(&mut h, &group.label());
    until(&mut h, "sequence export", |a| {
        a.run.as_ref().is_some_and(|r| r.finished.is_some())
    });
    let run = h.state().run.as_ref().unwrap();
    assert_eq!((run.submitted, run.succeeded, run.failed), (4, 4, 0));
    for stem in ["take.01001", "take.01003", "take.01004", "take.01005"] {
        assert!(out.join("take").join(format!("{stem}.exr")).is_file());
    }
}

#[test]
fn a_sequence_name_outside_the_folder_lifts_sequences_in_the_queue() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("shoot");
    let take = root.join("A001");
    std::fs::create_dir_all(&take).unwrap();
    for name in ["A001_0001.DNG", "A001_0002.DNG"] {
        std::fs::write(take.join(name), dng::fixture_with_size(32, 24)).unwrap();
    }
    std::fs::write(root.join("still.DNG"), dng::fixture_with_size(32, 24)).unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut().set_detect_sequences(true);
    add(&mut h, vec![root]);
    until(&mut h, "sequence import", |a| {
        !a.scanning() && a.queue.len() == 3
    });
    let sequence = h.state().queue.sequences()[0].label();
    assert!(h.query_by_label("Flatten sequence folders").is_none());
    assert!(h.query_by_label("A001").is_some(), "sequence folder row");
    assert!(
        h.query_by_label(&sequence).is_none(),
        "inside the collapsed folder"
    );

    crate::settings_ui::set(
        h.state_mut(),
        "sequence-name",
        vkraw_app::schema::Value::Text("{name}.%05d.exr".into()),
    );
    h.step();
    h.step();
    assert_eq!(h.state().settings.sequence_name, "{name}.%05d.exr");
    assert!(h.query_by_label("A001").is_none(), "folder removed");
    h.get_by_label(&sequence);

    h.state_mut().set_detect_sequences(false);
    h.step();
    h.step();
    assert!(h.query_by_label("A001").is_some(), "no sequences to lift");
}

#[test]
fn sequence_shortcuts_step_one_or_ten_frames_and_preserve_the_view() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("sequence");
    std::fs::create_dir(&root).unwrap();
    for i in 0..13 {
        std::fs::write(
            root.join(format!("take_{i:06}.DNG")),
            dng::fixture_with_size(40, 30),
        )
        .unwrap();
    }
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut().set_detect_sequences(true);
    h.state_mut().pending_view = Some(root.join("take_000000.DNG").canonicalize().unwrap());
    add(&mut h, vec![root]);
    until(&mut h, "sequence preview", |a| {
        viewer(a).state.image().is_some()
    });
    let sequence = h.state().queue.sequences()[0].clone();
    let full_width = viewer(h.state()).state.image().unwrap().view.width;
    {
        let mut viewer = viewer(h.state());
        viewer.framing = Framing::Manual;
        viewer.zoom = 3.;
        viewer.center = [12., 11.];
    }
    let ([l, t, r, b], _) = viewer(h.state()).last_layout.unwrap();
    h.input_mut()
        .events
        .push(egui::Event::PointerMoved(egui::pos2(
            (l + r) / 2.,
            (t + b) / 2.,
        )));
    h.step();
    for (key, modifiers, index, slider_focus) in [
        (egui::Key::ArrowRight, egui::Modifiers::SHIFT, 10, false),
        (egui::Key::ArrowLeft, egui::Modifiers::SHIFT, 0, false),
        (egui::Key::ArrowRight, egui::Modifiers::NONE, 1, false),
        (egui::Key::ArrowRight, egui::Modifiers::SHIFT, 11, true),
        (egui::Key::ArrowRight, egui::Modifiers::SHIFT, 12, true),
        (egui::Key::ArrowLeft, egui::Modifiers::SHIFT, 2, true),
        (egui::Key::ArrowLeft, egui::Modifiers::SHIFT, 0, true),
        (egui::Key::ArrowLeft, egui::Modifiers::NONE, 0, true),
    ] {
        if slider_focus {
            h.get_by_label("Sequence frame").focus();
            h.step();
        }
        h.key_press_modifiers(modifiers, key);
        until(&mut h, "sequence keyboard navigation", |a| {
            let viewer = viewer(a);
            viewer
                .state
                .target()
                .is_some_and(|t| t.frame == sequence.members[index].id)
                // Quick steps show cheaper previews first; the view is
                // compared once the full-size image has replaced them.
                && viewer.state.image().is_some_and(|i| {
                    i.frame == sequence.members[index].id && i.view.width == full_width
                })
        });
        let viewer = viewer(h.state());
        assert_eq!(viewer.framing, Framing::Manual);
        assert_eq!(viewer.zoom, 3.);
        assert_eq!(viewer.center, [12., 11.]);
    }
}

#[test]
fn snapshots_toggle_float_pixels_with_current_display_controls_and_clear() {
    use std::sync::Arc;
    let d = tempfile::tempdir().unwrap();
    let root = shoot(d.path(), 1);
    std::fs::write(root.join("f1.dng"), dng::fixture_with_size(32, 24)).unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut().set_detect_sequences(true);
    h.state_mut().pending_view = Some(root.join("f0.dng").canonicalize().unwrap());
    add(&mut h, vec![root]);
    until(&mut h, "preview", |a| viewer(a).state.image().is_some());
    let original = viewer(h.state()).state.image().unwrap().clone();
    h.get_by_label("Snapshot").click_accesskit();
    h.step();
    h.step();
    h.get_by_label("Toggle Snapshot");
    // Develop a visibly different live result while the captured float image stays fixed.
    h.state_mut().settings.white_balance.mode = WhiteBalanceMode::Gains;
    h.state_mut().settings.white_balance.gains = [0.1, 1., 0.1];
    h.state_mut().settings_changed();
    until(&mut h, "new live result", |a| {
        viewer(a)
            .state
            .image()
            .is_some_and(|i| i.revision > original.revision)
    });
    {
        let mut viewer = viewer(h.state());
        viewer.framing = Framing::Manual;
        viewer.zoom = 4.;
        viewer.center = [20., 15.];
        viewer.state.display.exposure = -1.;
        viewer.state.display.gamma = 1.8;
        viewer.sync_display_text();
    }
    h.get_by_label("Toggle Snapshot").click_accesskit();
    h.step();
    h.step();
    let v = viewer(h.state());
    assert!(Arc::ptr_eq(v.displayed_image().unwrap(), &original));
    assert_eq!(v.state.display.exposure, -1.);
    assert_eq!(v.state.display.gamma, 1.8);
    assert_eq!(v.framing, Framing::Manual);
    assert_eq!(v.zoom, 4.);
    assert_eq!(v.center, [20., 15.]);
    drop(v);
    // The captured and live images must produce different pixels through the same renderer.
    let sample_at = |h: &Harness<'static, VKrawApp>| {
        let (_, placement) = viewer(h.state()).last_layout.unwrap();
        (
            (placement.origin[0] + 20.5 * placement.zoom).round() as u32,
            (placement.origin[1] + 15.5 * placement.zoom).round() as u32,
        )
    };
    let snapshot = h.render().unwrap();
    let snapshot_at = sample_at(&h);
    h.get_by_label("Toggle Snapshot").click_accesskit();
    h.step();
    h.step();
    let live = h.render().unwrap();
    let live_at = sample_at(&h);
    let ([l, t, r, b], _) = viewer(h.state()).last_layout.unwrap();
    let x = ((l + r) / 2.).round() as u32;
    let y = ((t + b) / 2.).round() as u32;
    assert_ne!(
        snapshot.get_pixel(snapshot_at.0, snapshot_at.1),
        live.get_pixel(live_at.0, live_at.1)
    );
    // Pressing T toggles even if the button still has keyboard focus.
    h.input_mut()
        .events
        .push(egui::Event::PointerMoved(egui::pos2(x as f32, y as f32)));
    h.get_by_label("Toggle Snapshot").focus();
    h.step();
    h.step();
    let shows_original = |h: &Harness<'static, VKrawApp>| {
        Arc::ptr_eq(viewer(h.state()).displayed_image().unwrap(), &original)
    };
    h.key_down(egui::Key::T);
    h.step();
    h.step();
    let recalled = h.render().unwrap();
    {
        let v = viewer(h.state());
        assert!(
            Arc::ptr_eq(v.displayed_image().unwrap(), &original),
            "pressing T shows the stored float image; shown r{} live r{}",
            v.displayed_image().unwrap().revision,
            v.state.image().unwrap().revision
        );
        assert_eq!((v.zoom, v.center), (4., [20., 15.]));
        assert_eq!(
            (v.state.display.exposure, v.state.display.gamma),
            (-1., 1.8)
        );
    }
    let recalled_at = sample_at(&h);
    assert_eq!(
        snapshot.get_pixel(snapshot_at.0, snapshot_at.1),
        recalled.get_pixel(recalled_at.0, recalled_at.1)
    );
    // Repeats, release and focus loss retain the selected settings state.
    for _ in 0..3 {
        h.event(egui::Event::Key {
            key: egui::Key::T,
            physical_key: None,
            pressed: true,
            repeat: true,
            modifiers: egui::Modifiers::NONE,
        });
        h.step();
        h.step();
        assert!(shows_original(&h));
    }
    h.key_up(egui::Key::T);
    h.step();
    h.step();
    assert!(shows_original(&h));
    h.event(egui::Event::WindowFocused(false));
    h.step();
    h.step();
    assert!(shows_original(&h));
    h.event(egui::Event::WindowFocused(true));
    h.key_press(egui::Key::T);
    h.step();
    h.step();
    assert!(!shows_original(&h));
    assert_eq!(h.state().settings.white_balance.gains, [0.1, 1., 0.1]);
    // Text input owns T.
    h.query_all_by_value("1.80")
        .find(|n| n.accesskit_node().role() == egui::accesskit::Role::TextInput)
        .unwrap()
        .focus();
    h.step();
    h.step();
    h.key_press(egui::Key::T);
    h.step();
    h.step();
    assert!(!shows_original(&h));
    h.key_press(egui::Key::Escape);
    h.step();
    h.step();
    let heading = h.get_by_label("Process Settings").rect();
    let button = h.get_by_label("Toggle Snapshot").rect();
    assert!(button.top() >= heading.bottom() && button.left() < heading.right());
    // The saved settings follow navigation to a differently sized image.
    let next = h
        .state()
        .queue
        .frames()
        .find(|f| f.id != original.frame)
        .unwrap()
        .id;
    // The live settings' image, not the cheap preview shown first while
    // navigation settles (BROWSE_SETTLE after the previous frame).
    let live_key = viewer(h.state()).state.image().unwrap().processing_key;
    let app = h.state_mut();
    app.queue_view.select_frame(&app.queue, next);
    until(&mut h, "next live image", |a| {
        viewer(a)
            .state
            .image()
            .is_some_and(|i| i.frame == next && i.processing_key == live_key)
    });
    h.step();
    h.step();
    let live_next = viewer(h.state()).state.image().unwrap().clone();
    h.get_by_label("Toggle Snapshot").click_accesskit();
    h.step();
    h.step();
    until(&mut h, "next snapshot image", |a| {
        viewer(a)
            .state
            .image()
            .is_some_and(|i| i.frame == next && i.processing_key == original.processing_key)
    });
    assert_ne!(h.state().settings.white_balance.gains, [0.1, 1., 0.1]);
    let saved_next = viewer(h.state()).state.image().unwrap().clone();
    h.get_by_label("Toggle Snapshot").click_accesskit();
    h.step();
    h.step();
    assert!(Arc::ptr_eq(
        viewer(h.state()).state.image().unwrap(),
        &live_next
    ));
    h.get_by_label("Toggle Snapshot").click_accesskit();
    h.step();
    h.step();
    assert!(Arc::ptr_eq(
        viewer(h.state()).state.image().unwrap(),
        &saved_next
    ));
    // Replacing and clearing use the existing modifier shortcuts.
    h.get_by_label("Toggle Snapshot")
        .click_modifiers(egui::Modifiers::CTRL);
    h.step();
    h.step();
    h.get_by_label("Toggle Snapshot")
        .click_modifiers(egui::Modifiers::SHIFT);
    h.step();
    h.step();
    h.get_by_label("Snapshot");
    let ([l, t, r, b], _) = viewer(h.state()).last_layout.unwrap();
    h.event(egui::Event::PointerMoved(egui::pos2(
        (l + r) / 2.,
        (t + b) / 2.,
    )));
    h.step();
    h.step();
    h.key_press_modifiers(egui::Modifiers::CTRL, egui::Key::T);
    h.step();
    h.step();
    h.get_by_label("Toggle Snapshot");
    h.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::T);
    h.step();
    h.step();
    h.get_by_label("Snapshot");
    h.key_press(egui::Key::T);
    h.step();
    h.step();
    assert!(h.query_by_label("Toggle Snapshot").is_none());
    assert!(!d.path().join("out").exists());
}

#[test]
fn invalid_typed_values_block_submission_and_keep_the_last_valid_value() {
    let d = tempfile::tempdir().unwrap();
    let root = shoot(d.path(), 1);
    let out = d.path().join("out");
    let Some(mut h) = harness(&out) else {
        return;
    };
    add(&mut h, vec![root]);
    until(&mut h, "import", |a| !a.scanning() && a.queue.len() == 1);
    fn field<'h>(h: &'h Harness<'static, VKrawApp>) -> egui_kittest::Node<'h> {
        h.get_by_role_and_label(egui::accesskit::Role::TextInput, "RHI extrapolate")
    }
    // Incomplete text: an inline error, the previous value stays in force.
    field(&h).focus();
    h.step();
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    field(&h).type_text("2.");
    field(&h).type_text("x");
    h.step();
    h.step();
    assert_eq!(
        h.state().field_errors.len(),
        1,
        "{:?}",
        h.state().field_errors
    );
    assert!(h.state().submit_blocker().is_some());
    // Inline, and in the docked viewer that stops updating.
    assert_eq!(h.query_all_by_label_contains("enter a number").count(), 2);
    // An out-of-range number parses but fails shared validation.
    for _ in 0.."2.x".len() {
        h.key_press(egui::Key::Backspace);
    }
    field(&h).type_text("9");
    h.step();
    h.step();
    assert!(h.state().field_errors.is_empty());
    assert!(h.state().submit_blocker().is_some());
    assert_eq!(
        h.query_all_by_label_contains("Extrapolate must be at least 0 and at most 8")
            .count(),
        2
    );
    // A valid value clears every error.
    h.key_press(egui::Key::Backspace);
    field(&h).type_text("2.5");
    h.step();
    h.step();
    assert!(
        h.state().submit_blocker().is_none(),
        "{:?} text {:?}",
        h.state().submit_blocker(),
        field(&h).value()
    );
    let rhi = &h.state().settings.highlight_settings["rhi"];
    assert_eq!(rhi["extrapolate"], 2.5);
}

#[test]
fn typing_an_output_folder_sets_it_and_clearing_unsets_it() {
    let d = tempfile::tempdir().unwrap();
    let out = d.path().join("out");
    let Some(mut h) = harness(&out) else {
        return;
    };
    h.step();
    let shown = out.display().to_string();
    fn field<'h>(h: &'h Harness<'static, VKrawApp>, shown: &'h str) -> egui_kittest::Node<'h> {
        h.query_all_by_value(shown)
            .find(|n| n.accesskit_node().role() == egui::accesskit::Role::TextInput)
            .unwrap()
    }
    field(&h, &shown).focus();
    h.step();
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    let typed = d.path().join("typed");
    field(&h, &shown).type_text(&format!("\"{}\"", typed.display()));
    h.step();
    h.step();
    assert_eq!(h.state().output_directory.as_deref(), Some(typed.as_path()));
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.key_press(egui::Key::Backspace);
    h.step();
    h.step();
    assert_eq!(h.state().output_directory, None);
    assert!(
        h.query_by_label_contains("Choose an output folder before exporting")
            .is_some()
    );
}

/// The demosaic settings follow the viewed frame: a mosaic DNG keeps them,
/// a LinearRaw DNG (stored demosaiced) greys them with its own reason, and
/// stepping back restores them. Settings that still apply stay enabled.
#[test]
fn demosaic_settings_grey_out_for_a_viewed_rgb_source() {
    use egui::accesskit::Role;
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("shoot");
    std::fs::create_dir(&root).unwrap();
    std::fs::write(root.join("a_mosaic.dng"), dng::fixture_with_size(32, 24)).unwrap();
    std::fs::write(root.join("b_linear.dng"), dng::fixture_linear(32, 24)).unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.set_size(egui::vec2(1500., 2400.));
    h.state_mut().settings.algorithm = "half".into();
    h.state_mut().settings_changed();
    add(&mut h, vec![root]);
    until(&mut h, "import", |a| !a.scanning() && a.queue.len() == 2);
    let view = |h: &mut Harness<'static, VKrawApp>, name: &str, layout: Layout| {
        h.get_by_label(name).click_accesskit();
        h.step();
        h.key_press(egui::Key::Enter);
        until(h, name, |a| a.viewed_layout() == Some(layout));
        h.step();
    };
    view(&mut h, "a_mosaic.dng", Layout::Mosaic);
    assert!(
        !h.get_by_role_and_label(Role::CheckBox, "Lowpass")
            .accesskit_node()
            .is_disabled()
    );
    view(&mut h, "b_linear.dng", Layout::Rgb);
    assert!(
        h.get_by_role_and_label(Role::CheckBox, "Repair hot and cold pixels")
            .accesskit_node()
            .is_disabled()
    );
    // The post-filter runs on RGB sources too.
    assert!(
        !h.get_by_role_and_label(Role::CheckBox, "Lowpass")
            .accesskit_node()
            .is_disabled()
    );
    assert!(
        !h.get_by_role_and_label(Role::CheckBox, "Axial CA")
            .accesskit_node()
            .is_disabled()
    );
    view(&mut h, "a_mosaic.dng", Layout::Mosaic);
    assert!(
        !h.get_by_role_and_label(Role::CheckBox, "Repair hot and cold pixels")
            .accesskit_node()
            .is_disabled()
    );
}

/// Half-size output takes the post-filter: the Lowpass checkbox stays
/// enabled with Half selected and the resolved settings carry it.
#[test]
fn lowpass_stays_enabled_for_half_size() {
    use egui::accesskit::Role;
    let d = tempfile::tempdir().unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.set_size(egui::vec2(1500., 2400.));
    h.state_mut().settings.algorithm = "half".into();
    h.state_mut().settings_changed();
    h.step();
    h.step();
    let lowpass = h.get_by_role_and_label(Role::CheckBox, "Lowpass");
    assert!(!lowpass.accesskit_node().is_disabled());
    assert!(h.state().settings.inactive("sharpen").is_none());
    let filter = |h: &Harness<'static, VKrawApp>| {
        let effective = h.state().valid_effective().unwrap();
        assert_eq!(effective.develop.algorithm.name(), "half");
        effective.develop.algorithm.post_filter()
    };
    assert_eq!(filter(&h).map(|f| f.sharpen), Some(0.1));
    // Clicking it turns the filter off, as on any other algorithm.
    lowpass.click();
    h.step();
    h.step();
    assert!(!h.state().settings.lowpass);
    assert_eq!(filter(&h), None);
}

/// Main-window frame time with a 10,000-frame queue (synthetic paths, no
/// files). Run with `cargo test --release -p vkraw-gui -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark"]
fn ten_thousand_frame_queue_frame_time() {
    let d = tempfile::tempdir().unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    {
        let app = h.state_mut();
        app.queue.add_root("/bench/shoot".into(), "shoot".into());
        for i in 0..10_000 {
            let path = PathBuf::from(format!("/bench/shoot/day{}/f{i:05}.dng", i / 500));
            app.queue.add(vkraw_app::queue::Candidate {
                source: path.clone().into(),
                located: path,
            });
        }
        app.queue_view
            .expanded
            .insert(vkraw_app::queue::NodeKey::Root(0));
    }
    h.step();
    h.get_by_label("⊞ Expand all").click_accesskit();
    let mut times = Vec::new();
    for _ in 0..30 {
        let start = Instant::now();
        h.step();
        times.push(start.elapsed());
    }
    times.sort();
    let median = times[times.len() / 2];
    let worst = times[times.len() - 1];
    eprintln!("10,000-frame queue: median frame {median:?}, worst {worst:?}");
    assert_eq!(h.state().queue.len(), 10_000);
}

#[test]
fn an_unchanged_viewer_requests_exactly_one_preview() {
    let d = tempfile::tempdir().unwrap();
    let root = shoot(d.path(), 3);
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    let file = root.join("f2.dng");
    h.state_mut().pending_view = Some(file.canonicalize().unwrap());
    add(&mut h, vec![file, root]);
    until(&mut h, "first preview", |a| {
        viewer(a).state.image().is_some()
    });
    for _ in 0..40 {
        h.step();
        std::thread::sleep(Duration::from_millis(10));
    }
    let v = viewer(h.state());
    assert_eq!(v.state.image().unwrap().revision, 1);
    assert!(!h.state().coordinator.preview_busy());
}

/// The processing details panel shows the displayed preview's steps. Its
/// detailed GPU timing starts off, asks for the frame again when turned on,
/// and turns off when the panel closes.
#[test]
fn processing_details_time_previews_only_while_open() {
    let d = tempfile::tempdir().unwrap();
    let root = shoot(d.path(), 1);
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    let file = root.join("f0.dng");
    h.state_mut().pending_view = Some(file.canonicalize().unwrap());
    add(&mut h, vec![file]);
    until(&mut h, "first preview", |a| {
        viewer(a).state.image().is_some()
    });
    h.get_by_label("About").click_accesskit();
    h.step();
    h.get_by_label("About and diagnostics");
    h.get_by_label(crate::details_ui::TITLE).click_accesskit();
    h.step();
    h.get_by_label("This frame");
    h.get_by_label("demosaic");
    // The CPU backend of the tests has no GPU sections.
    assert!(h.query_by_label("GPU memory").is_none());
    h.get_by_label_contains("No GPU: CPU");
    assert!(!viewer(h.state()).state.gpu_timing());
    let first = revision(h.state());
    h.get_by_label(crate::details_ui::TIMING).click_accesskit();
    until(&mut h, "a timed preview", |a| revision(a) > first);
    assert!(viewer(h.state()).state.gpu_timing());
    h.get_by_label("Close window").click_accesskit();
    h.step();
    let v = viewer(h.state());
    assert!(!v.details_open && !v.state.gpu_timing());
}

/// X-Trans frames look like any other in the settings; the viewer's status
/// bar warns while the selected algorithm is not the one that ran.
#[test]
fn xtrans_previews_warn_about_the_algorithm_fallback() {
    let d = tempfile::tempdir().unwrap();
    let tile: Vec<u8> = "GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG"
        .bytes()
        .map(|b| match b {
            b'R' => 0,
            b'G' => 1,
            _ => 2,
        })
        .collect();
    let file = d.path().join("xtrans.DNG");
    std::fs::write(
        &file,
        dng::fixture_with_cfa(13, 11, [0, 0], [12, 10], 1, &tile),
    )
    .unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut().settings.algorithm = "dwi".into();
    h.state_mut().settings_changed();
    h.state_mut().pending_view = Some(file.canonicalize().unwrap());
    add(&mut h, vec![file]);
    until(&mut h, "fallback preview", |a| {
        viewer(a).state.image().is_some()
    });
    h.step();
    let warning = "⚠ X-Trans sensor: DWI has no X-Trans form; developed with DMOD";
    h.get_by_label(warning);
    let first = revision(h.state());
    h.state_mut().settings.algorithm = "dmod".into();
    h.state_mut().settings_changed();
    until(&mut h, "DMOD preview", |a| {
        viewer(a).state.image().is_some_and(|i| i.revision > first)
    });
    h.step();
    assert!(h.query_by_label(warning).is_none());
}

/// At 125% display scaling, Fit centres the frame in the image area and
/// 100% maps one image pixel to one physical framebuffer pixel.
#[test]
fn fit_and_one_to_one_placement_at_fractional_scaling() {
    let d = tempfile::tempdir().unwrap();
    let root = shoot(d.path(), 1);
    let Some(mut h) = harness_scaled(&d.path().join("out"), 1.25) else {
        return;
    };
    let file = root.join("f0.dng").canonicalize().unwrap();
    h.state_mut().pending_view = Some(file);
    add(&mut h, vec![root]);
    until(&mut h, "preview", |a| viewer(a).state.image().is_some());
    {
        // Clip every positive sample to white so the image is easy to find.
        let mut v = viewer(h.state());
        v.state.display.exposure = 6.;
        v.state.display.tonescale = false;
        v.state.display.gamma = 1.;
    }
    let size = |h: &Harness<'static, VKrawApp>| {
        let v = viewer(h.state());
        let view = &v.state.image().unwrap().view;
        (view.width as f32, view.height as f32)
    };
    let (w, h_px) = size(&h);
    let check = |h: &mut Harness<'static, VKrawApp>, fit: bool| {
        for _ in 0..3 {
            h.step();
        }
        let ([left, top, right, bottom], placement) = viewer(h.state()).last_layout.unwrap();
        let x0 = placement.origin[0];
        let y0 = placement.origin[1];
        let x1 = x0 + w * placement.zoom;
        let y1 = y0 + h_px * placement.zoom;
        if fit {
            assert!(
                (x0 - left - (right - x1)).abs() <= 1.0,
                "centred horizontally"
            );
            assert!(
                (y0 - top - (bottom - y1)).abs() <= 1.0,
                "centred vertically"
            );
            assert!(
                (x0 - left).abs() <= 1.0 || (y0 - top).abs() <= 1.0 || placement.zoom == 8.,
                "fits one dimension (Fit enlarges at most 8x)"
            );
        } else {
            assert_eq!(placement.zoom, 1.);
            assert_eq!(x0.fract(), 0., "whole physical pixels at 100%");
        }
        let image = h.render().expect("render");
        // The image area's background is black; the clipped
        // image (exposure +6, gamma 1) is 0 or 255 per channel.
        let background = |x: f32, y: f32| image.get_pixel(x as u32, y as u32).0[..3] == [0; 3];
        let (cx, cy) = ((x0 + x1) / 2., (y0 + y1) / 2.);
        assert!(!background(cx, cy), "image at its placed centre");
        assert!(!background(x0 + 0.5, y0 + 0.5) && !background(x1 - 0.5, y1 - 0.5));
        if x0 - 2. > left {
            assert!(background(x0 - 2., cy), "left of the image");
        }
        if x1 + 2. < right {
            assert!(background(x1 + 2., cy), "right of the image");
        }
        if y0 - 2. > top {
            assert!(background(cx, y0 - 2.), "above the image");
        }
        if y1 + 2. < bottom {
            assert!(background(cx, y1 + 2.), "below the image");
        }
        if !fit {
            // Exactly one physical pixel per image pixel across a row.
            let count = (left.ceil() as u32..right as u32)
                .filter(|&x| !background(x as f32, cy))
                .count();
            assert_eq!(count as f32, w);
        }
    };
    check(&mut h, true);
    {
        let mut v = viewer(h.state());
        v.framing = Framing::Manual;
        v.zoom = 1.;
    }
    check(&mut h, false);
}

/// Viewer keyboard and pointer gestures: channel toggles, stepping through
/// the queue across folders, zoom keys, E/Y drags, Shift+R, Alt-drag panning
/// and modifier zoom.
#[test]
fn viewer_keys_and_gestures() {
    use vkraw_app::display::Channels;
    let d = tempfile::tempdir().unwrap();
    let root = shoot(d.path(), 4);
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    let first = root.join("b/f1.dng").canonicalize().unwrap();
    h.state_mut().pending_view = Some(first);
    add(&mut h, vec![root]);
    until(&mut h, "preview", |a| viewer(a).state.image().is_some());
    h.step();
    // Hover the image so the embedded viewer receives keys.
    let ([l, t, r, b], _) = viewer(h.state()).last_layout.unwrap();
    let centre = egui::pos2((l + r) / 2., (t + b) / 2.);
    let hover = |h: &mut Harness<'static, VKrawApp>, p: egui::Pos2| {
        h.input_mut().events.push(egui::Event::PointerMoved(p));
        h.step();
    };
    hover(&mut h, centre);
    let channels = |h: &Harness<'static, VKrawApp>| viewer(h.state()).state.display.channels;
    let tap = |h: &mut Harness<'static, VKrawApp>, key: egui::Key| {
        h.key_press(key);
        h.step();
        h.step();
    };
    tap(&mut h, egui::Key::R);
    assert_eq!(channels(&h), Channels::Red);
    tap(&mut h, egui::Key::R);
    assert_eq!(channels(&h), Channels::Rgb);
    tap(&mut h, egui::Key::B);
    assert_eq!(channels(&h), Channels::Blue);
    tap(&mut h, egui::Key::G);
    assert_eq!(channels(&h), Channels::Green);
    tap(&mut h, egui::Key::G);
    assert_eq!(channels(&h), Channels::Rgb);

    let drag = |h: &mut Harness<'static, VKrawApp>,
                button: egui::PointerButton,
                modifiers: egui::Modifiers,
                to: egui::Vec2| {
        let at = centre;
        h.input_mut().modifiers = modifiers;
        h.input_mut().events.extend([
            egui::Event::PointerMoved(at),
            egui::Event::PointerButton {
                pos: at,
                button,
                pressed: true,
                modifiers,
            },
        ]);
        h.step();
        for t in [0.25, 0.5, 0.75, 1.] {
            h.input_mut()
                .events
                .push(egui::Event::PointerMoved(at + to * t));
            h.step();
        }
        h.input_mut().events.push(egui::Event::PointerButton {
            pos: at + to,
            button,
            pressed: false,
            modifiers,
        });
        h.step();
        h.input_mut().modifiers = egui::Modifiers::NONE;
        h.step();
    };
    let display = |h: &Harness<'static, VKrawApp>| viewer(h.state()).state.display;
    // Holding Y while dragging right raises gamma and leaves the channel.
    let gamma = display(&h).gamma;
    let center = viewer(h.state()).center;
    let held = |h: &mut Harness<'static, VKrawApp>, key: egui::Key, to: egui::Vec2| {
        h.key_down(key);
        h.step();
        drag(h, egui::PointerButton::Primary, egui::Modifiers::NONE, to);
        h.key_up(key);
        h.step();
    };
    held(&mut h, egui::Key::Y, egui::vec2(30., 0.));
    let v = display(&h);
    assert!((v.gamma - (gamma + 0.3)).abs() < 1e-4, "{}", v.gamma);
    assert_eq!(v.channels, Channels::Rgb);
    // Holding E while dragging left lowers exposure.
    held(&mut h, egui::Key::E, egui::vec2(-50., 0.));
    assert!(
        (display(&h).exposure + 1.).abs() < 1e-4,
        "{}",
        display(&h).exposure
    );
    // Neither drag pans.
    assert_eq!(viewer(h.state()).center, center);
    // E or Y held without a drag changes nothing.
    h.key_down(egui::Key::E);
    h.step();
    hover(&mut h, centre + egui::vec2(40., 0.));
    h.key_up(egui::Key::E);
    h.step();
    hover(&mut h, centre);
    assert!((display(&h).exposure + 1.).abs() < 1e-4);
    // Shift+R resets exposure, gamma and channels.
    tap(&mut h, egui::Key::B);
    h.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::R);
    h.step();
    h.step();
    assert_eq!(display(&h), vkraw_app::display::Display::default());
    // Alt+left-drag pans like a plain left drag.
    let zoom = |h: &Harness<'static, VKrawApp>| viewer(h.state()).zoom;
    let before = (zoom(&h), viewer(h.state()).center);
    drag(
        &mut h,
        egui::PointerButton::Primary,
        egui::Modifiers::ALT,
        egui::vec2(40., 0.),
    );
    let after = viewer(h.state()).center;
    assert_eq!(zoom(&h), before.0);
    assert!(after[0] < before.1[0] - 1., "{after:?} {:?}", before.1);
    hover(&mut h, centre);

    // Number keys zoom to 100–400%.
    tap(&mut h, egui::Key::Num3);
    assert_eq!(viewer(h.state()).zoom, 3.);
    // Ctrl alone does nothing; Ctrl+left-drag up/right zooms in, down/left out.
    h.input_mut().modifiers = egui::Modifiers::CTRL;
    hover(&mut h, centre + egui::vec2(20., -20.));
    assert_eq!(zoom(&h), 3.);
    let before = viewer(h.state()).center;
    drag(
        &mut h,
        egui::PointerButton::Primary,
        egui::Modifiers::CTRL,
        egui::vec2(30., -30.),
    );
    let zoomed = zoom(&h);
    assert!(zoomed > 3., "{zoomed}");
    // Zooming keeps the drag's start point fixed rather than panning.
    let after = viewer(h.state()).center;
    assert!((after[0] - before[0]).abs() < 1. && (after[1] - before[1]).abs() < 1.);
    drag(
        &mut h,
        egui::PointerButton::Middle,
        egui::Modifiers::ALT,
        egui::vec2(-30., 30.),
    );
    assert!(zoom(&h) < zoomed);
    hover(&mut h, centre);

    // Up/Down follow the tree order: subfolder b (f1, f3), then f0, f2;
    // Left/Right also step between individual stills.
    let name =
        |h: &Harness<'static, VKrawApp>| viewer(h.state()).state.target().unwrap().name.clone();
    tap(&mut h, egui::Key::ArrowRight);
    assert_eq!(name(&h), "f3.dng");
    tap(&mut h, egui::Key::ArrowLeft);
    assert_eq!(name(&h), "f1.dng");
    let mut seen = vec![name(&h)];
    for _ in 0..4 {
        tap(&mut h, egui::Key::ArrowDown);
        seen.push(name(&h));
    }
    assert_eq!(seen, ["f1.dng", "f3.dng", "f0.dng", "f2.dng", "f2.dng"]);
    tap(&mut h, egui::Key::ArrowUp);
    assert_eq!(name(&h), "f0.dng");
    assert_eq!(
        h.state().queue_view.active,
        viewer(h.state()).state.target().map(|t| t.frame)
    );
}

/// Ctrl-click resets a slider; CFA export is a checkbox that disables
/// developed-only settings; Replace existing files is in the output pane.
#[test]
fn settings_resets_cfa_checkbox_and_output_pane() {
    use egui::accesskit::Role;
    let d = tempfile::tempdir().unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut()
        .settings
        .set_highlight_value("rhi", "extrapolate", 3.);
    h.state_mut().settings_changed();
    h.step();
    h.get_by_role_and_label(Role::Slider, "RHI extrapolate")
        .click_modifiers(egui::Modifiers::CTRL);
    h.step();
    h.step();
    assert_eq!(
        h.state().settings.highlight_settings["rhi"]["extrapolate"],
        0.
    );

    assert!(h.query_by_label("Processing mode").is_none());
    h.set_size(egui::vec2(1500., 2400.));
    h.step();
    h.step();
    h.get_by_role_and_label(Role::CheckBox, "Export CFA")
        .click();
    h.step();
    h.step();
    assert_eq!(h.state().settings.mode, vkraw_app::settings::Mode::Cfa);
    assert!(
        h.query_all_by_label_contains("CFA export bypasses").count() >= 3,
        "disabled with reasons"
    );
    assert!(h.state().valid_effective().unwrap().develop.cfa.is_some());

    // The output settings hold the destination and the replace checkbox,
    // the format (EXR) and performance.
    h.get_by_label("Output Settings");
    h.get_by_label("Format");
    h.get_by_label("Performance");
    assert!(h.query_by_label("☰ Menu").is_none());
    assert!(h.query_by_label("Existing files").is_none());
    h.get_by_role_and_label(Role::CheckBox, "Replace existing files")
        .click();
    h.step();
    assert_eq!(
        h.state().settings.existing,
        vkraw_app::settings::Existing::Replace
    );
}

/// Numeric fields step with Up/Down or the wheel at the cursor and with Alt+drag, and
/// reset with Ctrl+click; Ctrl+F over the settings focuses the search.
#[test]
fn numeric_fields_step_drag_and_reset_and_search_shortcut() {
    use egui::accesskit::Role;
    let d = tempfile::tempdir().unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.set_size(egui::vec2(1500., 2400.));
    let dome = |h: &Harness<'static, VKrawApp>| {
        h.state()
            .settings
            .highlight_settings
            .get("rhi")
            .and_then(|m| m.get("extrapolate").copied())
            .unwrap_or(0.)
    };
    fn field<'h>(h: &'h Harness<'static, VKrawApp>) -> egui_kittest::Node<'h> {
        h.get_by_role_and_label(Role::TextInput, "RHI extrapolate")
    }
    // The number comes before its slider.
    let slider = h
        .get_by_role_and_label(Role::Slider, "RHI extrapolate")
        .rect();
    assert!(field(&h).rect().right() < slider.left());
    field(&h).focus();
    // A person presses keys at least a frame after focusing.
    h.step();
    h.step();
    // "0" (the default) with the cursor at the end: Up steps the tenths digit.
    h.key_press(egui::Key::ArrowUp);
    h.step();
    h.key_press(egui::Key::ArrowUp);
    h.step();
    assert!((dome(&h) - 0.2).abs() < 1e-9, "{}", dome(&h));
    h.key_press(egui::Key::ArrowDown);
    h.step();
    assert!((dome(&h) - 0.1).abs() < 1e-9, "{}", dome(&h));
    // Moving the cursor before the units digit steps by 1 instead.
    h.key_press(egui::Key::Home);
    h.step();
    h.key_press(egui::Key::ArrowUp);
    h.step();
    assert!((dome(&h) - 1.1).abs() < 1e-9, "{}", dome(&h));
    h.key_press(egui::Key::Escape);
    h.step();
    // Alt+drag right by 13 px: two steps of the digit under the pointer.
    let at = field(&h).rect().left_center() + egui::vec2(4., 0.);
    let alt = egui::Modifiers::ALT;
    h.input_mut().modifiers = alt;
    h.input_mut().events.extend([
        egui::Event::PointerMoved(at),
        egui::Event::PointerButton {
            pos: at,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: alt,
        },
    ]);
    h.step();
    for dx in [5., 10., 13.] {
        h.input_mut()
            .events
            .push(egui::Event::PointerMoved(at + egui::vec2(dx, 0.)));
        h.step();
    }
    h.input_mut().events.push(egui::Event::PointerButton {
        pos: at + egui::vec2(13., 0.),
        button: egui::PointerButton::Primary,
        pressed: false,
        modifiers: alt,
    });
    h.input_mut().modifiers = egui::Modifiers::NONE;
    h.step();
    assert!((dome(&h) - 3.1).abs() < 1e-9, "{}", dome(&h));
    // Ctrl+click restores the default.
    field(&h).click_modifiers(egui::Modifiers::CTRL);
    h.step();
    h.step();
    assert_eq!(dome(&h), 0.);
    // The wheel over the focused field steps it: a notch per step, and
    // touchpad travel accumulates. The panel does not scroll.
    field(&h).focus();
    h.step();
    let over = field(&h).rect().center();
    h.input_mut().events.push(egui::Event::PointerMoved(over));
    h.step();
    let wheel = |h: &mut Harness<'static, VKrawApp>, unit, y: f32| {
        h.input_mut().events.push(egui::Event::MouseWheel {
            unit,
            delta: egui::vec2(0., y),
            modifiers: egui::Modifiers::NONE,
        });
        h.step();
    };
    wheel(&mut h, egui::MouseWheelUnit::Line, 2.);
    assert!((dome(&h) - 0.2).abs() < 1e-9, "{}", dome(&h));
    wheel(&mut h, egui::MouseWheelUnit::Point, -25.);
    assert!((dome(&h) - 0.2).abs() < 1e-9, "{}", dome(&h));
    wheel(&mut h, egui::MouseWheelUnit::Point, -25.);
    assert!((dome(&h) - 0.1).abs() < 1e-9, "{}", dome(&h));
    for _ in 0..10 {
        h.step();
    }
    assert_eq!(field(&h).rect().center(), over, "the panel did not scroll");
    h.key_press(egui::Key::Escape);
    h.step();

    // Ctrl+F over the settings panel focuses its search field.
    let over = h.get_by_label("Process Settings").rect().center();
    h.input_mut().events.push(egui::Event::PointerMoved(over));
    h.step();
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::F);
    h.step();
    h.step();
    assert_eq!(
        h.ctx.memory(|m| m.focused()),
        Some(egui::Id::new("vkraw-settings-search"))
    );
}

/// The queue follows the viewer's frame, but a folder chosen afterwards
/// stays selected.
#[test]
fn queue_selection_follows_the_viewer_without_overriding_folders() {
    let d = tempfile::tempdir().unwrap();
    let root = shoot(d.path(), 4);
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut().pending_view = Some(root.join("f2.dng").canonicalize().unwrap());
    add(&mut h, vec![root]);
    until(&mut h, "viewer", |a| viewer(a).state.target().is_some());
    h.step();
    let target = viewer(h.state()).state.target().unwrap().frame;
    assert!(
        h.state()
            .queue_view
            .selected
            .contains(&vkraw_app::queue::NodeKey::Frame(target))
    );
    h.get_by_label("b").click_accesskit();
    h.step();
    h.step();
    assert_eq!(h.state().queue_view.selected.len(), 1);
    assert!(
        !h.state()
            .queue_view
            .selected
            .contains(&vkraw_app::queue::NodeKey::Frame(target))
    );
    assert_eq!(viewer(h.state()).state.target().unwrap().frame, target);
}

/// Render selection exports the selected frames, with every frame inside a
/// selected folder, and nothing else.
#[test]
fn render_selection_includes_frames_inside_selected_folders() {
    let d = tempfile::tempdir().unwrap();
    let root = shoot(d.path(), 6);
    let out = d.path().join("out");
    let Some(mut h) = harness(&out) else {
        return;
    };
    add(&mut h, vec![root]);
    until(&mut h, "import", |a| a.queue.len() == 6);
    h.get_by_label("⊞ Expand all").click_accesskit();
    h.step();
    // A single frame's menu offers no selection render.
    h.state_mut().queue_view.selected.clear();
    h.step();
    h.get_by_label("f0.dng").click_secondary();
    h.step();
    assert!(h.query_by_label_contains("selected frames").is_none());
    h.key_press(egui::Key::Escape);
    h.state_mut().queue_view.selected.clear();
    h.step();
    assert!(h.state().run.is_none());
    // Folder b (f1, f3, f5) and the loose frame f0.
    h.get_by_label("b").click();
    h.step();
    h.get_by_role_and_label(egui::accesskit::Role::Button, "f0.dng")
        .click_modifiers(egui::Modifiers::COMMAND);
    h.step();
    h.step();
    render_selected(&mut h, "b");
    until(&mut h, "selection", |a| {
        a.coordinator.export_active().is_none()
            && a.run.as_ref().is_some_and(|r| r.finished.is_some())
    });
    let run = h.state().run.as_ref().unwrap();
    assert_eq!(run.kind, vkraw_app::coordinator::RunKind::Selection);
    assert_eq!((run.submitted, run.succeeded, run.failed), (4, 4, 0));
    let mut written: Vec<String> = Vec::new();
    fn walk(dir: &Path, out: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            if entry.path().is_dir() {
                walk(&entry.path(), out);
            } else {
                out.push(entry.file_name().to_string_lossy().into_owned());
            }
        }
    }
    walk(&out, &mut written);
    written.sort();
    assert_eq!(written, ["f0.exr", "f1.exr", "f3.exr", "f5.exr"]);
}

/// Holding Shift turns Render queue into Render selection.
#[test]
fn shift_turns_render_queue_into_render_selection() {
    let d = tempfile::tempdir().unwrap();
    let root = shoot(d.path(), 3);
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    add(&mut h, vec![root]);
    until(&mut h, "import", |a| a.queue.len() == 3);
    h.get_by_label("⊞ Expand all").click_accesskit();
    h.step();
    h.state_mut().queue_view.selected.clear();
    h.get_by_role_and_label(egui::accesskit::Role::Button, "f0.dng")
        .click();
    h.step();
    h.input_mut().modifiers = egui::Modifiers::SHIFT;
    h.step();
    assert!(h.query_by_label("▶ Render queue").is_none());
    h.get_by_label("▶ Render selection (1)").click_accesskit();
    until(&mut h, "selection", |a| {
        a.coordinator.export_active().is_none()
            && a.run.as_ref().is_some_and(|r| r.finished.is_some())
    });
    let run = h.state().run.as_ref().unwrap();
    assert_eq!(run.kind, vkraw_app::coordinator::RunKind::Selection);
    assert_eq!((run.submitted, run.succeeded), (1, 1));
    h.input_mut().modifiers = egui::Modifiers::NONE;
    h.step();
    assert!(h.query_by_label("▶ Render queue").is_some());
}

/// Custom gamut lists accept command-line syntax and explain mistakes;
/// hidden options are not shown; EXR settings are in the settings panel; only
/// Alt+left-drag scrolls the settings panel.
#[test]
fn gamut_lists_hidden_options_output_pane_and_panel_scrolling() {
    use egui::accesskit::Role;
    let d = tempfile::tempdir().unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    assert!(h.query_by_label("Interpolation transfer").is_none());
    assert!(h.query_by_label("Repair hot and cold pixels").is_some());
    // EXR settings are in the settings panel beside the viewer; Replace
    // existing files is in the output pane below them, which no longer
    // lists outputs.
    let replace = h.get_by_label("Replace existing files").rect();
    let exr = h.get_by_label("Format").rect();
    let queue = h
        .get_by_label_contains("Folders are searched recursively")
        .rect();
    let process = h.get_by_label("Process Settings").rect();
    assert!(queue.right() < exr.left(), "queue left of the settings");
    assert!(
        replace.left() >= process.left() && replace.top() > process.bottom(),
        "output settings in the same column, below the process heading"
    );
    assert!(h.query_by_label("Prospective outputs").is_none());
    assert!(h.query_by_label_contains("Render frame").is_none());

    h.state_mut().settings.gamut.mode = vkraw_app::settings::GamutMode::Primaries;
    h.state_mut().settings_changed();
    // The gamut is an EXR output setting, in the output pane under the queue;
    // a floating viewer gives that pane the window's height.
    viewer(h.state()).floating = true;
    h.set_size(egui::vec2(1500., 2400.));
    h.step();
    h.step();
    fn field<'h>(h: &'h Harness<'static, VKrawApp>) -> egui_kittest::Node<'h> {
        h.get_by_role_and_label(Role::TextInput, "Primaries")
    }
    let select_all = |h: &mut Harness<'static, VKrawApp>| {
        field(h).focus();
        h.step();
        h.step();
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
        h.step();
    };
    select_all(&mut h);
    field(&h).type_text("0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290");
    h.step();
    h.step();
    assert!(
        h.state().field_errors.is_empty(),
        "{:?}",
        h.state().field_errors
    );
    assert_eq!(h.state().settings.gamut.primaries[0], 0.708);
    assert!(h.state().valid_effective().is_some());
    select_all(&mut h);
    field(&h).type_text("0.708 0.292 0.170");
    h.step();
    h.step();
    assert_eq!(
        h.query_all_by_label_contains("expected 8 values separated by spaces or commas, got 3")
            .count(),
        2
    );
    assert!(h.state().submit_blocker().is_some());
    assert_eq!(
        h.state().settings.gamut.primaries[0],
        0.708,
        "last valid values kept"
    );
    // A well-formed list that is not a valid gamut reports the core error.
    select_all(&mut h);
    field(&h).type_text("0 0 0 0 0 0 0.3127 0.329");
    h.step();
    h.step();
    assert!(h.state().field_errors.is_empty());
    assert!(h.state().valid_effective().is_none());
    h.key_press(egui::Key::Escape);
    h.step();

    // Panel scrolling: a plain drag does nothing, Alt+drag scrolls.
    viewer(h.state()).floating = false;
    // Tall enough that the process pane, below its clip exposure card,
    // still shows Algorithm and yet has more settings to scroll to.
    h.set_size(egui::vec2(1500., 900.));
    h.step();
    h.step();
    let label = h.get_by_label("Algorithm").rect().center();
    let drag = |h: &mut Harness<'static, VKrawApp>, modifiers: egui::Modifiers| {
        h.input_mut().modifiers = modifiers;
        h.input_mut().events.extend([
            egui::Event::PointerMoved(label),
            egui::Event::PointerButton {
                pos: label,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers,
            },
        ]);
        h.step();
        for dy in [20., 40., 60.] {
            h.input_mut()
                .events
                .push(egui::Event::PointerMoved(label - egui::vec2(0., dy)));
            h.step();
        }
        h.input_mut().events.push(egui::Event::PointerButton {
            pos: label - egui::vec2(0., 60.),
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers,
        });
        h.step();
        h.input_mut().modifiers = egui::Modifiers::NONE;
        h.step();
        h.get_by_label("Algorithm").rect().center().y
    };
    assert_eq!(drag(&mut h, egui::Modifiers::NONE), label.y, "plain drag");
    assert!(
        drag(&mut h, egui::Modifiers::ALT) < label.y - 30.,
        "Alt+drag scrolls"
    );
    // Dragging past the end stops there: the last line never overshoots
    // and springs back.
    let last = || {
        let note = "Live preview shows float data before half rounding and EXR compression.";
        move |h: &Harness<'static, VKrawApp>| h.query_by_label(note).map(|n| n.rect().center().y)
    };
    let last = last();
    let at = label - egui::vec2(0., 60.);
    let alt = egui::Modifiers::ALT;
    h.input_mut().modifiers = alt;
    h.input_mut().events.extend([
        egui::Event::PointerMoved(at),
        egui::Event::PointerButton {
            pos: at,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: alt,
        },
    ]);
    h.step();
    let mut seen = Vec::new();
    for i in 1..=40 {
        h.input_mut().events.push(egui::Event::PointerMoved(
            at - egui::vec2(0., 100. * i as f32),
        ));
        h.step();
        seen.extend(last(&h));
    }
    h.input_mut().events.push(egui::Event::PointerButton {
        pos: at - egui::vec2(0., 4000.),
        button: egui::PointerButton::Primary,
        pressed: false,
        modifiers: alt,
    });
    h.input_mut().modifiers = egui::Modifiers::NONE;
    for _ in 0..10 {
        h.step();
    }
    let rest = last(&h).expect("scrolled to the end");
    assert!(
        seen.iter().all(|&y| y >= rest - 0.5),
        "{seen:?} rest {rest}"
    );
}

/// The viewer starts docked above the queue, floats in its own window and
/// docks again; only a native floating viewer can fit its window.
#[test]
fn the_viewer_docks_and_floats() {
    let d = tempfile::tempdir().unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.step();
    let docked = h.state().docked_viewer.expect("docked by default");
    let queue = h
        .get_by_label_contains("Folders are searched recursively")
        .rect();
    assert!(queue.right() <= docked.left(), "queue left of the viewer");
    assert!(h.query_by_label("⛶ Fit window").is_none());
    h.get_by_label("Float Viewer").click();
    h.step();
    h.step();
    assert!(viewer(h.state()).floating);
    assert!(h.state().docked_viewer.is_none());
    // The test harness has no native child windows, so the viewer is an
    // inner window that cannot fit itself.
    assert!(h.query_by_label("⛶ Fit window").is_none());
    h.get_by_label("Dock Viewer").click();
    h.step();
    h.step();
    assert!(!viewer(h.state()).floating);
    assert!(h.state().docked_viewer.is_some());
    assert!(h.query_by_label("Float Viewer").is_some());
}

/// Up/Down step clips in the tree order and return to the frame last viewed
/// in a sequence; Left/Right stay within the sequence, and Shift+F/D and
/// Alt+Shift+F/D step one or ten frames, also over the focused slider.
#[test]
fn up_and_down_step_clips_left_and_right_step_sequence_frames() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("shoot");
    for dir in ["a", "b", "c"] {
        std::fs::create_dir_all(root.join(dir)).unwrap();
    }
    std::fs::write(root.join("a/solo.DNG"), dng::fixture_with_size(40, 30)).unwrap();
    for i in 0..5 {
        std::fs::write(
            root.join(format!("b/take_{i:06}.DNG")),
            dng::fixture_with_size(40, 30),
        )
        .unwrap();
    }
    std::fs::write(root.join("c/last.DNG"), dng::fixture_with_size(40, 30)).unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut().set_detect_sequences(true);
    h.state_mut().pending_view = Some(root.join("b/take_000000.DNG").canonicalize().unwrap());
    add(&mut h, vec![root]);
    until(&mut h, "preview", |a| viewer(a).state.image().is_some());
    let ([l, t, r, b], _) = viewer(h.state()).last_layout.unwrap();
    h.input_mut()
        .events
        .push(egui::Event::PointerMoved(egui::pos2(
            (l + r) / 2.,
            (t + b) / 2.,
        )));
    h.step();
    let name =
        |h: &Harness<'static, VKrawApp>| viewer(h.state()).state.target().unwrap().name.clone();
    let press = |h: &mut Harness<'static, VKrawApp>, modifiers, key| {
        h.key_press_modifiers(modifiers, key);
        h.step();
        h.step();
        name(h)
    };
    let none = egui::Modifiers::NONE;
    assert_eq!(
        press(&mut h, none, egui::Key::ArrowRight),
        "take_000001.DNG"
    );
    assert_eq!(
        press(&mut h, none, egui::Key::ArrowRight),
        "take_000002.DNG"
    );
    assert_eq!(press(&mut h, none, egui::Key::ArrowDown), "last.DNG");
    assert_eq!(press(&mut h, none, egui::Key::ArrowRight), "last.DNG");
    assert_eq!(press(&mut h, none, egui::Key::ArrowUp), "take_000002.DNG");
    assert_eq!(press(&mut h, none, egui::Key::ArrowUp), "solo.DNG");
    assert_eq!(press(&mut h, none, egui::Key::ArrowUp), "solo.DNG");
    assert_eq!(press(&mut h, none, egui::Key::ArrowDown), "take_000002.DNG");
    let shift = egui::Modifiers::SHIFT;
    assert_eq!(
        press(&mut h, shift, egui::Key::ArrowRight),
        "take_000004.DNG"
    );
    assert_eq!(
        press(&mut h, shift, egui::Key::ArrowLeft),
        "take_000000.DNG"
    );
    assert_eq!(press(&mut h, shift, egui::Key::F), "take_000001.DNG");
    assert_eq!(press(&mut h, shift, egui::Key::D), "take_000000.DNG");
    let jump = shift | egui::Modifiers::ALT;
    assert_eq!(press(&mut h, jump, egui::Key::F), "take_000004.DNG");
    assert_eq!(press(&mut h, jump, egui::Key::D), "take_000000.DNG");
    assert_eq!(press(&mut h, none, egui::Key::ArrowUp), "solo.DNG");
    assert_eq!(
        press(&mut h, none, egui::Key::ArrowRight),
        "take_000000.DNG"
    );
    assert_eq!(press(&mut h, none, egui::Key::ArrowUp), "solo.DNG");
    assert_eq!(press(&mut h, shift, egui::Key::F), "take_000000.DNG");
    assert_eq!(press(&mut h, none, egui::Key::ArrowDown), "last.DNG");
    assert_eq!(press(&mut h, shift, egui::Key::D), "take_000000.DNG");
    h.get_by_label("Sequence frame").focus();
    h.step();
    assert_eq!(press(&mut h, shift, egui::Key::F), "take_000001.DNG");
    assert_eq!(press(&mut h, jump, egui::Key::D), "take_000000.DNG");
}

/// A clip is one queue row: its frames are not listed, viewing any of them
/// selects the clip, and the viewer steps through them.
#[test]
fn a_clip_is_one_queue_row() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("shoot");
    std::fs::create_dir_all(&root).unwrap();
    mlv::write_clip(&root.join("A001.MLV"), 4);
    std::fs::write(root.join("solo.DNG"), dng::fixture_with_size(40, 30)).unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut().pending_view = Some(root.join("A001.MLV").canonicalize().unwrap());
    add(&mut h, vec![root]);
    until(&mut h, "preview", |a| viewer(a).state.image().is_some());
    h.get_by_label("⊞ Expand all").click_accesskit();
    h.step();
    let app = h.state();
    let tree = app.queue.tree(&Default::default(), app.lift_sequences());
    let mut rows = Vec::new();
    vkraw_app::queue::Node::visible(&tree, &app.queue_view.expanded, &mut rows);
    let rows: Vec<_> = rows.iter().map(|(_, n)| n.name.as_str()).collect();
    assert_eq!(rows, ["shoot", "A001.mlv [0-3]", "solo.DNG"]);
    assert!(h.query_by_label("A001.mlv [0-3]").is_some());
    let clip = |h: &Harness<'static, VKrawApp>| {
        let app = h.state();
        let key = vkraw_app::queue::NodeKey::Sequence(app.queue.sequences()[0].key.clone());
        app.queue_view.selected.len() == 1 && app.queue_view.selected.contains(&key)
    };
    assert!(clip(&h), "viewing the clip selects its row");
    let ([l, t, r, b], _) = viewer(h.state()).last_layout.unwrap();
    h.input_mut()
        .events
        .push(egui::Event::PointerMoved(egui::pos2(
            (l + r) / 2.,
            (t + b) / 2.,
        )));
    h.step();
    let index = |h: &Harness<'static, VKrawApp>| {
        let frame = viewer(h.state()).state.target().unwrap().frame;
        h.state().queue.frame(frame).unwrap().source.index
    };
    assert_eq!(index(&h), Some(0));
    h.key_press(egui::Key::ArrowRight);
    h.step();
    h.step();
    assert_eq!(index(&h), Some(1));
    assert!(clip(&h), "stepping keeps the clip selected");
    // Rendering the selected clip exports all of its frames.
    assert_eq!(h.state().queue_view.selected_count(&h.state().queue), 4);
}

/// Space over the viewer shows it alone, docked or floating.
#[test]
fn space_toggles_full_frame() {
    let d = tempfile::tempdir().unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.step();
    let viewer_rect = h.state().docked_viewer.unwrap();
    let file = h.get_by_label("File").rect();
    let about = h.get_by_label("About").rect();
    let add = h.get_by_label("✱ Add glob…").rect();
    assert!(file.right() <= about.left());
    assert!(file.y_range().intersects(about.y_range()));
    assert!(file.bottom().max(about.bottom()) <= add.top());
    assert!(about.right() < viewer_rect.left());
    let docked = viewer_rect.size();
    h.input_mut()
        .events
        .push(egui::Event::PointerMoved(viewer_rect.center()));
    h.step();
    h.key_press(egui::Key::Space);
    h.step();
    h.step();
    assert!(viewer(h.state()).full_frame);
    assert!(h.query_by_label("Process Settings").is_none());
    assert!(h.query_all_by_label("➕ Add files…").next().is_none());
    assert!(h.query_by_label("File").is_none());
    assert!(h.query_by_label("About").is_none());
    let full = h.state().docked_viewer.unwrap().size();
    assert!(full.x > docked.x, "{full:?} > {docked:?}");
    h.key_press(egui::Key::Space);
    h.step();
    h.step();
    assert!(!viewer(h.state()).full_frame);
    assert!(h.query_by_label("Process Settings").is_some());
    // Floating, the settings column moves with the viewer and full frame
    // closes it; the main window keeps the queue.
    h.get_by_label("Float Viewer").click();
    h.step();
    h.step();
    assert!(h.query_by_label("Process Settings").is_some());
    viewer(h.state()).full_frame = true;
    h.step();
    h.step();
    assert!(h.query_by_label("Process Settings").is_none());
    assert!(h.query_all_by_label("➕ Add files…").next().is_some());
    h.get_by_label("File");
    h.get_by_label("About");
}

/// F fits and H fills; 1–5 zoom in and Alt+1–5 out; the zoom menu shows the
/// zoom, offers framings and presets, and a double-click types a zoom.
#[test]
fn zoom_keys_and_menu() {
    let d = tempfile::tempdir().unwrap();
    // Large enough that neither framing reaches the magnification limit.
    let root = d.path().join("frame.dng");
    std::fs::write(&root, dng::fixture_with_size(400, 300)).unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    add(&mut h, vec![root]);
    until(&mut h, "import", |a| !a.scanning() && a.queue.len() == 1);
    let frame = h.state().queue.ordered()[0];
    let ctx = h.ctx.clone();
    h.state_mut().open_viewer(frame, &ctx);
    until(&mut h, "preview", |a| viewer(a).state.image().is_some());
    let ([l, t, r, b], _) = viewer(h.state()).last_layout.unwrap();
    h.input_mut()
        .events
        .push(egui::Event::PointerMoved(egui::pos2(
            (l + r) / 2.,
            (t + b) / 2.,
        )));
    h.step();
    let press = |h: &mut Harness<'static, VKrawApp>, modifiers, key| {
        h.key_press_modifiers(modifiers, key);
        h.step();
        h.step();
        let v = viewer(h.state());
        (v.framing, v.zoom)
    };
    let none = egui::Modifiers::NONE;
    let (framing, fit) = press(&mut h, none, egui::Key::F);
    assert_eq!(framing, Framing::Fit);
    // The view is wider than the frame, so filling magnifies it.
    let (framing, fill) = press(&mut h, none, egui::Key::H);
    assert_eq!(framing, Framing::Fill);
    assert!(fill > fit, "fill {fill} > fit {fit}");
    assert!(h.query_by_label_contains("Fill · ").is_some());
    assert_eq!(press(&mut h, none, egui::Key::Num5), (Framing::Manual, 5.));
    assert_eq!(
        press(&mut h, egui::Modifiers::ALT, egui::Key::Num2),
        (Framing::Manual, 0.5)
    );
    assert!(h.query_by_label("50% ⏷").is_some());
    h.get_by_label("50% ⏷").click();
    h.step();
    h.get_by_label("200%").click();
    h.step();
    h.step();
    assert_eq!(viewer(h.state()).zoom, 2.);
    h.get_by_label("200% ⏷").click();
    h.step();
    h.get_by_label("Fit (F)").click();
    h.step();
    h.step();
    assert_eq!(viewer(h.state()).framing, Framing::Fit);
    // Typing a zoom; an invalid one stays for correction.
    let button = h.get_by_label_contains("Fit · ").rect().center();
    for _ in 0..2 {
        h.input_mut().events.extend([
            egui::Event::PointerMoved(button),
            egui::Event::PointerButton {
                pos: button,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: none,
            },
            egui::Event::PointerButton {
                pos: button,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: none,
            },
        ]);
        h.step();
    }
    h.step();
    let typing = |h: &Harness<'static, VKrawApp>| {
        h.query_all_by_role(egui::accesskit::Role::TextInput)
            .any(|n| n.accesskit_node().is_focused())
    };
    let enter = |h: &mut Harness<'static, VKrawApp>, text: &str| {
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
        h.input_mut().events.push(egui::Event::Text(text.into()));
        h.step();
        h.key_press(egui::Key::Enter);
        h.step();
        h.step();
    };
    assert!(typing(&h), "a double-click types a zoom");
    enter(&mut h, "abc");
    assert!(
        viewer(h.state()).zoom_text.is_some(),
        "an invalid zoom stays for correction"
    );
    enter(&mut h, "150%");
    let v = viewer(h.state());
    assert_eq!((v.framing, v.zoom), (Framing::Manual, 1.5));
}

/// The log starts hidden and opens when a render is submitted.
#[test]
fn the_log_opens_on_submission() {
    let d = tempfile::tempdir().unwrap();
    let root = shoot(d.path(), 1);
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    add(&mut h, vec![root]);
    until(&mut h, "import", |a| !a.scanning() && a.queue.len() == 1);
    assert!(h.query_by_label("Log").is_none());
    h.get_by_label("▶ Render queue").click();
    h.step();
    h.step();
    assert!(h.query_by_label("Log").is_some());
}

/// Plain drags never scroll the queue; Alt+drag does.
#[test]
fn the_queue_scrolls_with_alt_drag_only() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("many");
    std::fs::create_dir(&root).unwrap();
    for i in 0..40 {
        std::fs::write(
            root.join(format!("f{i:02}.dng")),
            dng::fixture_with_size(32, 24),
        )
        .unwrap();
    }
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    add(&mut h, vec![root]);
    until(&mut h, "import", |a| !a.scanning() && a.queue.len() == 40);
    h.get_by_label("⊞ Expand all").click();
    h.step();
    h.step();
    let row = |h: &Harness<'static, VKrawApp>| h.get_by_label("f05.dng").rect().center();
    let start = row(&h);
    let drag = |h: &mut Harness<'static, VKrawApp>, modifiers: egui::Modifiers| {
        let at = row(h);
        h.input_mut().modifiers = modifiers;
        h.input_mut().events.extend([
            egui::Event::PointerMoved(at),
            egui::Event::PointerButton {
                pos: at,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers,
            },
        ]);
        h.step();
        for dy in [20., 40., 60.] {
            h.input_mut()
                .events
                .push(egui::Event::PointerMoved(at - egui::vec2(0., dy)));
            h.step();
        }
        h.input_mut().events.push(egui::Event::PointerButton {
            pos: at - egui::vec2(0., 60.),
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers,
        });
        h.step();
        h.input_mut().modifiers = egui::Modifiers::NONE;
        h.step();
    };
    drag(&mut h, egui::Modifiers::NONE);
    assert_eq!(row(&h), start, "plain drag");
    drag(&mut h, egui::Modifiers::ALT);
    assert!(row(&h).y < start.y - 30., "Alt+drag scrolls");
}

/// Ctrl+A selects every queued item and Delete removes the selection.
#[test]
fn select_all_and_delete_in_the_queue() {
    let d = tempfile::tempdir().unwrap();
    let root = shoot(d.path(), 4);
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    add(&mut h, vec![root]);
    until(&mut h, "import", |a| !a.scanning() && a.queue.len() == 4);
    // Keys reach the queue while the pointer is over it.
    let over = h.get_by_label("⊞ Expand all").rect().center();
    h.input_mut().events.push(egui::Event::PointerMoved(over));
    h.step();
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.step();
    let all = h.state().queue_view.selected_frames(&h.state().queue);
    assert_eq!(all.len(), 4);
    h.key_press(egui::Key::Delete);
    h.step();
    h.step();
    assert!(h.state().queue.is_empty());
}

/// The details of a queued frame describe the shot from its headers.
#[test]
fn frame_details_describe_the_shot() {
    let d = tempfile::tempdir().unwrap();
    let root = shoot(d.path(), 1);
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    add(&mut h, vec![root]);
    until(&mut h, "import", |a| !a.scanning() && a.queue.len() == 1);
    h.get_by_label("f0.dng").click_secondary();
    h.step();
    h.get_by_label("Details").click_accesskit();
    h.step();
    h.step();
    until(&mut h, "headers", |a| !a.reading_shot());
    h.step();
    h.get_by_label("Synthetic Bayer");
    h.get_by_label("1/200 s · f/2.8 · ISO 400");
    h.get_by_label("32×24");
}

/// Lateral CA is a checkbox. A sequence is solved on its first frame
/// whichever frame is viewed, the solve is held for the clip, *Solve current
/// frame* replaces it with the viewed frame's, and *Copy solve* puts the
/// viewed image's solve on the clipboard as command-line options.
#[test]
fn lateral_ca_is_a_checkbox_solving_each_sequence_on_its_first_frame() {
    use egui::accesskit::Role;
    use vkraw_app::settings::LateralCaMode;
    use vkraw_core::lateral_ca;
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("shoot");
    std::fs::create_dir_all(&root).unwrap();
    let first = root.join("shot_0001.dng");
    let second = root.join("shot_0002.dng");
    std::fs::write(
        &first,
        dng::fixture_with_magnification(800, 600, 1.002, 0.9985),
    )
    .unwrap();
    std::fs::write(
        &second,
        dng::fixture_with_magnification(800, 600, 1.004, 0.997),
    )
    .unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.set_size(egui::vec2(1500., 2400.));
    h.state_mut().set_detect_sequences(true);
    let checkbox = |h: &mut Harness<'static, VKrawApp>| {
        h.get_by_role_and_label(Role::CheckBox, "Lateral CA")
            .click();
        h.step();
        h.step();
        h.state().settings.lateral_ca
    };
    assert_eq!(checkbox(&mut h), LateralCaMode::Sequence);
    assert_eq!(checkbox(&mut h), LateralCaMode::Off);
    assert_eq!(checkbox(&mut h), LateralCaMode::Sequence);
    assert!(
        h.query_by_label("Model").is_none(),
        "the solve is never typed in the GUI"
    );
    for button in ["Solve current frame", "Copy solve"] {
        assert!(
            h.get_by_role_and_label(Role::Button, button)
                .accesskit_node()
                .is_disabled(),
            "{button} needs a viewed frame"
        );
    }
    // View the second frame first: the clip is still solved on its first.
    h.state_mut().pending_view = Some(second.canonicalize().unwrap());
    add(&mut h, vec![root]);
    let measured = |a: &VKrawApp| {
        viewer(a)
            .state
            .image()
            .is_some_and(|i| i.view.lateral_ca.is_some())
    };
    until(&mut h, "sequence preview", measured);
    let key = h.state().queue.sequences()[0].key.clone();
    let viewed = |a: &VKrawApp| {
        viewer(a)
            .state
            .image()
            .unwrap()
            .view
            .lateral_ca
            .clone()
            .unwrap()
    };
    // What the first frame's own develop measures in its sensor stage.
    let expected = {
        let frame = vkraw_core::raw::load(&first).unwrap();
        let develop = h.state().valid_effective().unwrap().develop.clone();
        vkraw_core::develop::solve_lateral_ca(frame, &develop)
            .unwrap()
            .unwrap()
    };
    let shared = viewed(h.state());
    // Summation order differs between runs, in the last bits.
    let close = |a: &lateral_ca::Solve, b: &lateral_ca::Solve| {
        a.numbers()
            .iter()
            .zip(b.numbers())
            .all(|(a, b)| (a - b).abs() < 1e-9)
    };
    assert!(
        close(&shared, &expected),
        "{shared} is the first frame's solve {expected}"
    );
    assert_eq!(h.state().clip_solves.solve(&key), Some(shared.clone()));
    let project = d.path().join("shot.vkraw");
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::S);
    h.step();
    h.state()
        .dialogs
        .answer(crate::dialogs::Request::SaveSession, vec![project.clone()]);
    until(&mut h, "save automatic solve", |a| !a.modified());
    // The viewed frame's own solve replaces the clip's.
    let revision = revision(h.state());
    h.get_by_role_and_label(Role::Button, "Solve current frame")
        .click();
    until(&mut h, "re-solved preview", |a| {
        revision < self::revision(a) && measured(a)
    });
    let own = viewed(h.state());
    assert_ne!(own, shared, "the second frame has its own aberration");
    assert_eq!(h.state().clip_solves.solve(&key), Some(own.clone()));
    // The copied text applies the viewed image's solve on the command line.
    h.get_by_role_and_label(Role::Button, "Copy solve").click();
    h.step();
    let copied = h
        .output()
        .platform_output
        .commands
        .iter()
        .find_map(|c| match c {
            egui::OutputCommand::CopyText(text) => Some(text.clone()),
            _ => None,
        })
        .expect("a copy command");
    assert_eq!(
        copied,
        crate::app::solve_clipboard_text("shot_0002.dng", &own)
    );
    assert!(copied.contains(&format!("--lateral-ca fixed --lateral-ca-model \"{own}\"")));
    let model: lateral_ca::Solve = copied
        .lines()
        .last()
        .unwrap()
        .split('"')
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(model, own);
    assert!(h.state().modified());
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::S);
    until(&mut h, "save selected solve", |a| !a.modified());
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::N);
    h.step();
    assert!(h.state().clip_solves.solve(&key).is_none());
    let ctx = h.ctx.clone();
    h.state_mut()
        .drop_paths(&ctx, vec![project], ImportSource::Paths);
    assert_eq!(h.state().clip_solves.solve(&key), Some(own.clone()));
    h.state_mut().pending_view = Some(first.canonicalize().unwrap());
    until(&mut h, "reopened sequence", measured);
    assert_eq!(viewed(h.state()), own);
    assert!(!h.state().modified());
}

/// Highlight reconstruction is a checkbox; Off is not a method to choose,
/// and turning it back on restores the method.
#[test]
fn highlight_reconstruction_is_a_checkbox() {
    use egui::accesskit::Role;
    let d = tempfile::tempdir().unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    // Tall enough to show the checkbox in the process pane.
    h.set_size(egui::vec2(1500., 1300.));
    h.state_mut().settings.highlight = "gainmatch".into();
    h.state_mut().settings_changed();
    h.step();
    let toggle = |h: &mut Harness<'static, VKrawApp>| {
        h.get_by_role_and_label(Role::CheckBox, "Highlight reconstruction")
            .click();
        h.step();
        h.step();
        h.state().settings.highlight.clone()
    };
    assert_eq!(toggle(&mut h), "off");
    assert_eq!(toggle(&mut h), "gainmatch");
    h.query_all_by_role(Role::ComboBox)
        .find(|n| n.value().as_deref() == Some("GainMatch"))
        .unwrap()
        .click();
    h.step();
    assert!(h.query_by_label("RHI").is_some());
    assert!(h.query_by_label("Off").is_none(), "Off is not a method");
}

/// Number fields show at most four decimals and no units; editing shows the
/// whole value. RHI's advanced settings start with color spread.
#[test]
fn number_fields_round_for_display_and_omit_units() {
    use egui::accesskit::Role;
    let d = tempfile::tempdir().unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.set_size(egui::vec2(1500., 2400.));
    let threshold = "highlight.rhi.threshold";
    let value = vkraw_app::schema::Value::Float(0.123456);
    let registries = h.state().registries;
    h.state_mut()
        .settings
        .set(&registries, threshold, value)
        .unwrap();
    h.state_mut().settings_changed();
    h.step();
    h.step();
    let field = |h: &Harness<'static, VKrawApp>| {
        h.get_by_role_and_label(Role::TextInput, "RHI threshold")
            .value()
            .unwrap()
    };
    assert_eq!(field(&h), "0.1235");
    h.get_by_role_and_label(Role::TextInput, "RHI threshold")
        .focus();
    h.step();
    h.step();
    assert_eq!(field(&h), "0.123456");
    assert!(h.query_by_label("stops").is_none(), "no unit labels");
    // Output settings line up with the process settings above them.
    let process = h.get_by_label("Process Settings").rect();
    let output = h.get_by_label("Output Settings").rect();
    assert!(
        (process.left() - output.left()).abs() < 1.,
        "{process:?} {output:?}"
    );
    // Every settings group has its own Advanced button; open the one that
    // ends the highlight group, the first below the RHI threshold.
    let threshold = h
        .get_by_role_and_label(Role::TextInput, "RHI threshold")
        .rect()
        .top();
    h.query_all_by_label("⏵ Advanced…")
        .filter(|n| n.rect().top() > threshold)
        .min_by(|a, b| a.rect().top().total_cmp(&b.rect().top()))
        .expect("an Advanced button below the RHI threshold")
        .click();
    h.step();
    h.step();
    let y = |h: &Harness<'static, VKrawApp>, label: &str| {
        h.get_by_role_and_label(Role::TextInput, label).rect().top()
    };
    let order = [
        "RHI color spread",
        "RHI neutralize",
        "RHI iterations",
        "RHI residual tolerance",
    ]
    .map(|label| y(&h, label));
    assert!(order.windows(2).all(|w| w[0] < w[1]), "{order:?}");
    // Prevent descent, a checkbox, comes first.
    let descent = h
        .get_by_role_and_label(Role::CheckBox, "RHI prevent descent")
        .rect()
        .top();
    assert!(descent < order[0], "{descent} {order:?}");
}

#[test]
fn a_dropped_cube_loads_the_preview_lut_without_changing_format_and_imports_the_rest() {
    let d = tempfile::tempdir().unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    // Name the file: directory order is unspecified, and shoot/ also holds
    // the empty folder b/.
    let raw = shoot(d.path(), 1).join("f0.dng");
    let lut = d.path().join("Show Look.CUBE");
    let mut text = "LUT_3D_SIZE 2\n".to_string();
    for i in 0..8 {
        text += &format!("{} {} {}\n", i & 1, i >> 1 & 1, i >> 2 & 1);
    }
    std::fs::write(&lut, text).unwrap();
    viewer(h.state()).state.display.gamma = 2.4;
    h.input_mut()
        .dropped_files
        .extend([lut.clone(), raw].map(|path| egui::DroppedFile {
            path: Some(path),
            ..Default::default()
        }));
    until(&mut h, "LUT and import", |app| {
        app.queue.ordered().len() == 1 && viewer(app).lut.is_some()
    });
    let app = h.state();
    // Dropping a LUT keeps EXR format and defaults Apply LUT to off (preview only).
    assert_eq!(app.settings.format, vkraw_app::settings::Format::Exr);
    assert!(!app.settings.display.apply_lut);
    assert_eq!(app.settings.display.lut.as_deref(), Some(lut.as_path()));
    // The LUT uses its own post-LUT gamma (default 1.0) while preserving the
    // non-LUT gamma (2.4) for when the LUT is off.
    assert!(viewer(app).applied_lut().is_some());
    assert_eq!(viewer(app).active_gamma(), 1.0);
    assert_eq!(viewer(app).state.display.gamma, 2.4);
    viewer(h.state()).state.display.lut_gamma = 1.4;
    h.step();
    assert_eq!(viewer(h.state()).active_gamma(), 1.4);
    viewer(h.state()).state.display.lut = false;
    h.step();
    assert!(viewer(h.state()).applied_lut().is_none());
    assert_eq!(viewer(h.state()).active_gamma(), 2.4);
    viewer(h.state()).state.display.lut = true;
    h.step();
    assert_eq!(viewer(h.state()).active_gamma(), 1.4);
    h.state_mut().set_lut(None);
    until(&mut h, "LUT cleared", |app| viewer(app).lut.is_none());
    assert_eq!(viewer(h.state()).state.display.gamma, 2.4);
    assert_eq!(viewer(h.state()).active_gamma(), 2.4);
    // Two LUTs in one drop load neither.
    h.input_mut()
        .dropped_files
        .extend([lut.clone(), lut].map(|path| egui::DroppedFile {
            path: Some(path),
            ..Default::default()
        }));
    h.step();
    h.step();
    assert!(h.state().settings.display.lut.is_none());
}

#[test]
fn viewer_lut_previews_in_exr_with_independent_shaper_and_optional_prores_baking() {
    use vkraw_app::{live_color::LutGamut, settings::Format};
    let d = tempfile::tempdir().unwrap();
    let raw = shoot(d.path(), 1).join("f0.dng");
    let lut = d.path().join("Look.cube");
    let mut text = "LUT_3D_SIZE 2\n".to_string();
    for i in 0..8 {
        text += &format!("{} {} {}\n", i & 1, i >> 1 & 1, i >> 2 & 1);
    }
    std::fs::write(&lut, text).unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut().settings.gamut.mode = vkraw_app::settings::GamutMode::Builtin;
    h.state_mut().settings.gamut.builtin = "egamut2".into();
    h.state_mut().settings_changed();
    h.state_mut().pending_view = Some(raw.canonicalize().unwrap());
    add(&mut h, vec![raw]);
    until(&mut h, "EXR preview ready", |app| {
        viewer(app).state.image().is_some()
    });
    let initial_key = viewer(h.state()).state.image().unwrap().processing_key;

    // Load the LUT in EXR mode: preview activates without changing format or baking.
    h.state_mut().set_lut(Some(lut.clone()));
    until(&mut h, "LUT loaded in EXR", |app| viewer(app).lut.is_some());
    assert_eq!(h.state().settings.format, Format::Exr);
    assert!(!h.state().settings.display.apply_lut);
    assert_eq!(viewer(h.state()).lut_gamut, LutGamut::Identity);

    // Choose AWG4 / LogC4 from the inline shaper ComboBox: converts the
    // E-Gamut 2 preview via a gamut matrix without re-developing or altering
    // the output colorspace.
    fn shaper_box<'a>(h: &'a Harness<'static, VKrawApp>, expected: &str) -> egui_kittest::Node<'a> {
        h.query_all_by_role(egui::accesskit::Role::ComboBox)
            .find(|n| n.value().as_deref() == Some(expected))
            .unwrap()
    }
    assert!(
        !shaper_box(&h, "FilmLight E-Gamut 2 / T-Log")
            .accesskit_node()
            .is_disabled()
    );
    shaper_box(&h, "FilmLight E-Gamut 2 / T-Log").click();
    h.step();
    h.get_by_label("ARRI Wide Gamut 4 / LogC4").click();
    until(&mut h, "LUT shaper changed", |app| {
        viewer(app)
            .lut
            .as_ref()
            .is_some_and(|l| l.colorspace.id == "awg4-logc4")
    });
    assert_eq!(h.state().settings.display.colorspace, "egamut2-tlog");
    assert!(matches!(viewer(h.state()).lut_gamut, LutGamut::Matrix(_)));
    assert_eq!(
        viewer(h.state()).state.image().unwrap().processing_key,
        initial_key
    );

    // An invalid LUT path deactivates the LUT cleanly and disables the shaper dropdown.
    viewer(h.state()).lut_command = Some(crate::viewer_ui::LutCommand::SetPath(Some(
        d.path().join("missing.cube"),
    )));
    until(&mut h, "invalid LUT deactivated", |app| {
        viewer(app).lut.is_none() && viewer(app).lut_error.is_some()
    });
    assert!(viewer(h.state()).applied_lut().is_none());
    assert!(
        shaper_box(&h, "ARRI Wide Gamut 4 / LogC4")
            .accesskit_node()
            .is_disabled()
    );

    // Restoring a valid path re-enables the LUT.
    viewer(h.state()).lut_command = Some(crate::viewer_ui::LutCommand::SetPath(Some(lut.clone())));
    until(&mut h, "LUT re-enabled", |app| viewer(app).lut.is_some());

    // Switching to ProRes keeps Apply LUT off (output stays E-Gamut 2 / T-Log)
    // until Apply LUT is explicitly enabled, which bakes using the LUT shaper.
    h.state_mut().settings.format = Format::ProRes;
    h.state_mut().settings_changed();
    h.step();
    let eff = h.state().effective.as_ref().unwrap();
    assert_eq!(
        eff.movie.as_ref().unwrap().display.colorspace.id,
        "egamut2-tlog"
    );
    assert!(eff.movie.as_ref().unwrap().display.lut.is_none());

    crate::settings_ui::set(
        h.state_mut(),
        "apply-lut",
        vkraw_app::schema::Value::Bool(true),
    );
    h.step();
    let eff = h.state().effective.as_ref().unwrap();
    assert_eq!(
        eff.movie.as_ref().unwrap().display.colorspace.id,
        "awg4-logc4"
    );
    assert_eq!(
        eff.movie.as_ref().unwrap().display.lut.as_deref(),
        Some(lut.as_path())
    );
    assert!(h.state().settings.inactive("colorspace").is_some());

    // Clearing the LUT path via the viewer command also turns Apply LUT back off.
    viewer(h.state()).lut_command = Some(crate::viewer_ui::LutCommand::SetPath(None));
    until(&mut h, "LUT cleared", |app| viewer(app).lut.is_none());
    assert!(!h.state().settings.display.apply_lut);
}

#[test]
fn a_dropped_cube_keeps_jpeg_output_as_it_is() {
    let d = tempfile::tempdir().unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    let lut = d.path().join("Look.cube");
    let mut text = "LUT_3D_SIZE 2\n".to_string();
    for i in 0..8 {
        text += &format!("{} {} {}\n", i & 1, i >> 1 & 1, i >> 2 & 1);
    }
    std::fs::write(&lut, text).unwrap();
    h.state_mut().settings.format = vkraw_app::settings::Format::Jpeg;
    h.input_mut().dropped_files.push(egui::DroppedFile {
        path: Some(lut.clone()),
        ..Default::default()
    });
    until(&mut h, "LUT loaded", |app| viewer(app).lut.is_some());
    let app = h.state();
    assert_eq!(app.settings.format, vkraw_app::settings::Format::Jpeg);
    assert_eq!(app.settings.display.lut.as_deref(), Some(lut.as_path()));
}

#[test]
fn full_half_and_different_stills_keep_the_inspected_area() {
    let d = tempfile::tempdir().unwrap();
    let root = shoot(d.path(), 1);
    std::fs::write(root.join("f1.dng"), dng::fixture_with_size(80, 60)).unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut().pending_view = Some(root.join("f0.dng").canonicalize().unwrap());
    add(&mut h, vec![root]);
    until(&mut h, "preview", |a| viewer(a).state.image().is_some());
    h.step();
    let first = viewer(h.state()).state.image().unwrap().clone();
    let (w, height) = (first.view.width as f32, first.view.height as f32);
    {
        let mut v = viewer(h.state());
        v.framing = Framing::Manual;
        v.zoom = 3.;
        v.center = [w * 0.7, height * 0.3];
    }
    h.state_mut().settings.algorithm = "half".into();
    h.state_mut().settings_changed();
    until(&mut h, "half preview", |a| {
        viewer(a)
            .state
            .image()
            .is_some_and(|i| i.view.width < first.view.width)
    });
    h.step();
    {
        let v = viewer(h.state());
        let i = v.state.image().unwrap();
        assert!((v.zoom * i.view.width as f32 - 3. * w).abs() < 0.001);
        assert!((v.center[0] / i.view.width as f32 - 0.7).abs() < 0.00001);
        assert!((v.center[1] / i.view.height as f32 - 0.3).abs() < 0.00001);
    }
    h.state_mut().settings.algorithm = "dmod".into();
    h.state_mut().settings_changed();
    until(&mut h, "full preview", |a| {
        viewer(a)
            .state
            .image()
            .is_some_and(|i| i.view.width == first.view.width)
    });
    h.step();
    assert_eq!(viewer(h.state()).zoom, 3.);
    let next = h
        .state()
        .queue
        .frames()
        .find(|f| f.id != first.frame)
        .unwrap()
        .id;
    let app = h.state_mut();
    app.queue_view.select_frame(&app.queue, next);
    until(&mut h, "next preview", |a| {
        viewer(a).state.image().is_some_and(|i| i.frame == next)
    });
    h.step();
    let v = viewer(h.state());
    let i = v.state.image().unwrap();
    assert_eq!(v.framing, Framing::Manual);
    assert!((v.zoom * i.view.width as f32 - 3. * w).abs() < 0.001);
    assert!((v.center[0] / i.view.width as f32 - 0.7).abs() < 0.00001);
    assert!((v.center[1] / i.view.height as f32 - 0.3).abs() < 0.00001);
}

/// An anamorphic source is shown stretched across by its pixel aspect
/// ratio, which the info bar reports; a custom ratio replaces it live
/// without developing again, and a ProRes export warns that the movie
/// will not carry it.
#[test]
fn the_viewer_stretches_by_the_pixel_aspect_ratio_and_reports_it() {
    use vkraw_app::settings::{Format, PixelAspectMode};
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("shoot");
    std::fs::create_dir_all(&root).unwrap();
    // Upright with DefaultScale 2/1: a 2x anamorphic frame.
    let file = root.join("squeezed.dng");
    std::fs::write(
        &file,
        dng::fixture_with_default_scale(200, 150, 1, [(2, 1), (1, 1)]),
    )
    .unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut().pending_view = Some(file.canonicalize().unwrap());
    add(&mut h, vec![root]);
    until(&mut h, "preview", |a| viewer(a).state.image().is_some());
    for _ in 0..3 {
        h.step();
    }
    let revision = viewer(h.state()).state.image().unwrap().revision;
    let (w, ht) = {
        let v = viewer(h.state());
        let view = &v.state.image().unwrap().view;
        (view.width as f32, view.height as f32)
    };
    let layout = |h: &Harness<'static, VKrawApp>| viewer(h.state()).last_layout.unwrap();
    let (area, placement) = layout(&h);
    assert_eq!(placement.aspect, 2.);
    // Fit frames the stretched image: twice as wide as it is stored.
    let shown = [w * placement.zoom * 2., ht * placement.zoom];
    let room = [area[2] - area[0], area[3] - area[1]];
    assert!(
        (shown[0] - room[0]).abs() <= 1. || (shown[1] - room[1]).abs() <= 1.,
        "{shown:?} fits {room:?}"
    );
    h.get_by_label(&format!("{w}×{ht} · PAR 2.00 · r{revision}"));
    // A custom ratio applies at once, with no new develop.
    h.state_mut().settings.pixel_aspect = PixelAspectMode::Custom;
    h.state_mut().settings.pixel_aspect_ratio = 1.5;
    h.state_mut().settings_changed();
    for _ in 0..3 {
        h.step();
    }
    assert_eq!(layout(&h).1.aspect, 1.5);
    h.get_by_label(&format!("{w}×{ht} · PAR 1.50 · r{revision}"));
    // An invalid ratio keeps the last valid one.
    h.state_mut().settings.pixel_aspect_ratio = 0.;
    h.state_mut().settings_changed();
    for _ in 0..3 {
        h.step();
    }
    assert_eq!(layout(&h).1.aspect, 1.5);

    // ProRes previews and reports the ratio like EXR: the movie carries it.
    h.state_mut().settings.pixel_aspect_ratio = 2.;
    h.state_mut().settings.format = Format::ProRes;
    h.state_mut().settings_changed();
    for _ in 0..3 {
        h.step();
    }
    assert_eq!(layout(&h).1.aspect, 2.);
    h.get_by_label(&format!("{w}×{ht} · PAR 2.00 · r{revision}"));
    // Square pixels say nothing.
    h.state_mut().settings.pixel_aspect_ratio = 1.;
    h.state_mut().settings_changed();
    for _ in 0..3 {
        h.step();
    }
    assert!(h.query_all_by_label_contains("PAR").count() == 0);
}

/// The output crop and size apply without developing again: the info bar
/// gives the output size after the developed one.
#[test]
fn the_viewer_reports_the_output_size_after_crop_and_resize() {
    use vkraw_app::settings::{CropAspectMode, ResizeMode};
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("shoot");
    std::fs::create_dir_all(&root).unwrap();
    // A 2x anamorphic frame.
    let file = root.join("squeezed.dng");
    std::fs::write(
        &file,
        dng::fixture_with_default_scale(200, 150, 1, [(2, 1), (1, 1)]),
    )
    .unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut().pending_view = Some(file.canonicalize().unwrap());
    add(&mut h, vec![root]);
    until(&mut h, "preview", |a| viewer(a).state.image().is_some());
    for _ in 0..3 {
        h.step();
    }
    let revision = viewer(h.state()).state.image().unwrap().revision;
    let (w, ht) = {
        let v = viewer(h.state());
        let view = &v.state.image().unwrap().view;
        (view.width, view.height)
    };
    // 2:1 displayed is as many stored columns as rows at a 2x squeeze; the
    // long edge then sets both.
    let framing = &mut h.state_mut().settings.framing;
    framing.crop_aspect = CropAspectMode::Custom;
    framing.crop_aspect_ratio = 2.;
    framing.resize = ResizeMode::LongEdge;
    framing.resize_long_edge = 100;
    h.state_mut().settings_changed();
    for _ in 0..3 {
        h.step();
    }
    h.get_by_label(&format!(
        "{w}×{ht} · PAR 2.00 · output 100×100 · r{revision}"
    ));
    // Square pixels stretch the crop to its displayed 2:1.
    h.state_mut().settings.framing.square_pixels = true;
    h.state_mut().settings_changed();
    for _ in 0..3 {
        h.step();
    }
    h.get_by_label(&format!(
        "{w}×{ht} · PAR 2.00 · output 100×50 · r{revision}"
    ));
}

#[test]
fn the_clip_exposure_row_follows_the_viewed_clip_and_its_drag_and_reset() {
    use vkraw_app::clip_exposure::ClipKey;
    use vkraw_app::settings::Mode;
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("shoot");
    std::fs::create_dir_all(&root).unwrap();
    let file = root.join("one.dng");
    std::fs::write(&file, dng::fixture_with_size(64, 48)).unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    let file = file.canonicalize().unwrap();
    h.state_mut().pending_view = Some(file.clone());
    add(&mut h, vec![root]);
    until(&mut h, "preview", |a| viewer(a).state.image().is_some());
    h.get_by_label("Clip exposure");
    h.get_by_label("for one.dng");
    let first = revision(h.state());
    let row = h.state().clip_exposure_row().unwrap();
    assert_eq!(row.view.stops, 0.);
    assert!(row.disabled.is_none());
    // A Shift+E drag of the viewer changes the clip's own exposure and
    // develops the image again.
    viewer(h.state()).clip_exposure_delta = 1.5;
    h.step();
    assert_eq!(
        h.state().clip_exposures.get(&ClipKey::File(file.clone())),
        Some(1.5)
    );
    until(&mut h, "redeveloped preview", |a| revision(a) > first);
    let row = h.state().clip_exposure_row().unwrap();
    assert_eq!(row.view.stops, 1.5);
    h.get_by_label_contains("[custom]");
    // Drags stop at the slider's range.
    viewer(h.state()).clip_exposure_delta = 20.;
    h.step();
    assert_eq!(
        h.state().clip_exposures.get(&ClipKey::File(file.clone())),
        Some(6.)
    );
    // Reset returns to the default and leaves nothing stored.
    h.get_by_label("Reset").click();
    h.step();
    assert!(h.state().clip_exposures.is_empty());
    // A CFA export stays sensor-referred: the control is disabled and a drag
    // changes nothing.
    h.state_mut().settings.mode = Mode::Cfa;
    h.state_mut().settings_changed();
    h.step();
    assert!(h.state().clip_exposure_row().unwrap().disabled.is_some());
    viewer(h.state()).clip_exposure_delta = 1.;
    h.step();
    assert!(h.state().clip_exposures.is_empty());
}

#[test]
fn playing_a_sequence_shows_its_frames_and_gaps_in_order_then_pauses() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("sequence");
    std::fs::create_dir(&root).unwrap();
    for name in ["take_1.DNG", "take_3.DNG", "take_4.DNG", "take_5.DNG"] {
        std::fs::write(root.join(name), dng::fixture_with_size(40, 30)).unwrap();
    }
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut().set_detect_sequences(true);
    h.state_mut().settings.fps = 30.;
    h.state_mut().settings_changed();
    add(&mut h, vec![root]);
    until(&mut h, "sequence import", |a| {
        !a.scanning() && a.queue.len() == 4
    });
    let group = h.state().queue.sequences()[0].clone();
    h.get_by_label(&group.label()).click_accesskit();
    h.step();
    h.key_press(egui::Key::Enter);
    until(&mut h, "first sequence preview", |a| {
        viewer(a)
            .state
            .image()
            .is_some_and(|i| i.frame == group.members[0].id)
    });

    // The image the window's renderer last prepared.
    let drawn = |h: &mut Harness<'static, VKrawApp>| {
        h.render().expect("render");
        let render = h.state().render_state.clone().unwrap();
        let renderer = render.renderer.read();
        renderer
            .callback_resources
            .get::<ImageRenderer>()
            .unwrap()
            .shown()
    };
    let first = drawn(&mut h);
    h.get_by_label("▶").click_accesskit();
    // Frame 2 is missing: it shows black, then frame 3 follows.
    until(&mut h, "the gap", |a| viewer(a).blank);
    until(&mut h, "the frame after the gap", |a| {
        let v = viewer(a);
        !v.blank
            && v.state
                .image()
                .is_some_and(|i| i.frame == group.members[1].id)
    });
    {
        let v = viewer(h.state());
        assert_eq!(v.playing, Some(vkraw_app::playback::Direction::Forward));
        assert_eq!(v.meter.map(|m| m.target), Some(30.));
    }
    // The meter sits after the range on the time bar's row rather than on
    // a line of its own, which would move the image while playing.
    h.step();
    let meter = h.get_by_label_contains("Playing ·").rect();
    let range = h.get_by_label_contains("Range ").rect();
    assert!(meter.left() > range.right(), "{meter:?} {range:?}");
    assert!(
        (meter.center().y - range.center().y).abs() < 1.,
        "{meter:?} {range:?}"
    );
    // Played frames share a revision; each is still drawn as its own image.
    let later = drawn(&mut h);
    assert!(first.is_some() && later.is_some());
    assert_ne!(first, later, "the renderer drew the new frame");

    h.get_by_label("⏸").click_accesskit();
    h.step();
    assert!(!h.state().is_playing());
    let v = viewer(h.state());
    assert!(v.playing.is_none() && v.meter.is_none() && !v.blank);
}

#[test]
fn dragging_the_time_bar_develops_in_the_playback_lane_then_in_full() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("sequence");
    std::fs::create_dir(&root).unwrap();
    for i in 1..=6 {
        std::fs::write(
            root.join(format!("take_{i}.DNG")),
            dng::fixture_with_size(40, 30),
        )
        .unwrap();
    }
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut().set_detect_sequences(true);
    add(&mut h, vec![root]);
    until(&mut h, "sequence import", |a| {
        !a.scanning() && a.queue.len() == 6
    });
    let group = h.state().queue.sequences()[0].clone();
    h.get_by_label(&group.label()).click_accesskit();
    h.step();
    h.key_press(egui::Key::Enter);
    until(&mut h, "first sequence preview", |a| {
        viewer(a)
            .state
            .image()
            .is_some_and(|i| i.frame == group.members[0].id)
    });
    let full = viewer(h.state()).state.image().unwrap().processing_key;

    // Press at the time bar's start and drag to its end, holding there.
    let slider = h.get_by_label("Sequence frame").rect();
    let (from, to) = (
        egui::pos2(slider.left() + 2., slider.center().y),
        egui::pos2(slider.right() - 2., slider.center().y),
    );
    h.input_mut().events.extend([
        egui::Event::PointerMoved(from),
        egui::Event::PointerButton {
            pos: from,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        },
    ]);
    h.step();
    for t in [0.2, 0.4, 0.6, 0.8, 1.] {
        h.input_mut()
            .events
            .push(egui::Event::PointerMoved(from + (to - from) * t));
        h.step();
    }
    let last = group.members[5].id;
    until(&mut h, "the drag's last frame", |a| {
        viewer(a).state.image().is_some_and(|i| i.frame == last)
    });
    assert!(h.state().is_dragging(), "the pointer is still down");
    let dragged = viewer(h.state()).state.image().unwrap().processing_key;
    assert_ne!(dragged, full, "a drag develops the cheap scrub preview");

    // Releasing develops the frame it ended on in full.
    h.input_mut().events.push(egui::Event::PointerButton {
        pos: to,
        button: egui::PointerButton::Primary,
        pressed: false,
        modifiers: egui::Modifiers::NONE,
    });
    h.step();
    until(&mut h, "the full preview after the drag", |a| {
        viewer(a)
            .state
            .image()
            .is_some_and(|i| i.frame == last && i.processing_key == full)
    });
    assert!(!h.state().is_dragging());
}

/// A viewed six-frame DNG sequence, take_1 to take_6, with the pointer over
/// the image so the docked viewer takes keys.
fn viewed_take(
    d: &Path,
) -> Option<(
    Harness<'static, VKrawApp>,
    std::sync::Arc<vkraw_app::sequence::Sequence<vkraw_app::queue::FrameId>>,
)> {
    let root = d.join("sequence");
    std::fs::create_dir(&root).unwrap();
    for i in 1..=6 {
        std::fs::write(
            root.join(format!("take_{i}.DNG")),
            dng::fixture_with_size(40, 30),
        )
        .unwrap();
    }
    let mut h = harness(&d.join("out"))?;
    h.state_mut().set_detect_sequences(true);
    h.state_mut().settings.fps = 60.;
    h.state_mut().settings_changed();
    add(&mut h, vec![root]);
    until(&mut h, "sequence import", |a| {
        !a.scanning() && a.queue.len() == 6
    });
    let group = h.state().queue.sequences()[0].clone();
    h.get_by_label(&group.label()).click_accesskit();
    h.step();
    h.key_press(egui::Key::Enter);
    until(&mut h, "first sequence preview", |a| {
        viewer(a)
            .state
            .image()
            .is_some_and(|i| i.frame == group.members[0].id)
    });
    let ([l, t, r, b], _) = viewer(h.state()).last_layout.unwrap();
    h.input_mut()
        .events
        .push(egui::Event::PointerMoved(egui::pos2(
            (l + r) / 2.,
            (t + b) / 2.,
        )));
    h.step();
    Some((h, group))
}

#[test]
fn i_o_and_ctrl_clicks_on_the_time_bar_mark_the_clips_in_and_out_points() {
    use vkraw_app::clip_range::InOut;
    let d = tempfile::tempdir().unwrap();
    let Some((mut h, group)) = viewed_take(d.path()) else {
        return;
    };
    let key = vkraw_app::clip_exposure::ClipKey::of(&h.state().queue, group.members[0].id).unwrap();
    let range = |h: &Harness<'static, VKrawApp>| h.state().clip_ranges.get(&key);
    let step_to = |h: &mut Harness<'static, VKrawApp>, index: usize| {
        h.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::F);
        until(h, "the next frame", |a| {
            viewer(a).state.target().map(|t| t.frame) == Some(group.members[index].id)
        });
    };
    step_to(&mut h, 1);
    h.key_press(egui::Key::I);
    h.step();
    step_to(&mut h, 2);
    step_to(&mut h, 3);
    h.key_press(egui::Key::O);
    h.step();
    h.step();
    assert_eq!(
        range(&h),
        InOut {
            start: Some(2),
            end: Some(4)
        }
    );
    assert_eq!(viewer(h.state()).in_out, [Some(1), Some(3)]);
    assert!(h.get_by_label_contains("In 2 · Out 4").rect().width() > 0.);

    // Ctrl+click left of the playhead marks the in point there, right of it
    // the out point; the playhead stays.
    let bar = h.get_by_label("Sequence frame").rect();
    let click = |h: &mut Harness<'static, VKrawApp>, x: f32| {
        let at = egui::pos2(x, bar.center().y);
        let ctrl = egui::Modifiers::COMMAND;
        h.input_mut().modifiers = ctrl;
        for pressed in [true, false] {
            h.input_mut().events.extend([
                egui::Event::PointerMoved(at),
                egui::Event::PointerButton {
                    pos: at,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: ctrl,
                },
            ]);
            h.step();
        }
        h.input_mut().modifiers = egui::Modifiers::NONE;
        h.step();
        h.step();
    };
    click(&mut h, bar.left() + 1.);
    assert_eq!(
        range(&h),
        InOut {
            start: Some(1),
            end: Some(4)
        }
    );
    click(&mut h, bar.right() - 1.);
    assert_eq!(
        range(&h),
        InOut {
            start: Some(1),
            end: Some(6)
        }
    );
    assert_eq!(
        viewer(h.state()).state.target().map(|t| t.frame),
        Some(group.members[3].id)
    );

    // Alt+I and Alt+O clear them, with the pointer back over the image.
    let ([l, t, r, b], _) = viewer(h.state()).last_layout.unwrap();
    h.input_mut()
        .events
        .push(egui::Event::PointerMoved(egui::pos2(
            (l + r) / 2.,
            (t + b) / 2.,
        )));
    h.step();
    h.key_press_modifiers(egui::Modifiers::ALT, egui::Key::I);
    h.step();
    h.key_press_modifiers(egui::Modifiers::ALT, egui::Key::O);
    h.step();
    h.step();
    assert_eq!(range(&h), InOut::default());
    assert_eq!(viewer(h.state()).in_out, [None; 2]);
}

#[test]
fn in_out_markers_drag_home_and_end_go_to_them_and_backslash_or_the_menu_clears() {
    use vkraw_app::clip_range::InOut;
    let d = tempfile::tempdir().unwrap();
    let Some((mut h, group)) = viewed_take(d.path()) else {
        return;
    };
    let key = vkraw_app::clip_exposure::ClipKey::of(&h.state().queue, group.members[0].id).unwrap();
    let range = |h: &Harness<'static, VKrawApp>| h.state().clip_ranges.get(&key);
    let target = |h: &Harness<'static, VKrawApp>| viewer(h.state()).state.target().map(|t| t.frame);
    let over_image = |h: &mut Harness<'static, VKrawApp>| {
        let ([l, t, r, b], _) = viewer(h.state()).last_layout.unwrap();
        h.input_mut()
            .events
            .push(egui::Event::PointerMoved(egui::pos2(
                (l + r) / 2.,
                (t + b) / 2.,
            )));
        h.step();
    };
    h.state_mut().clip_ranges.set_out(&key, Some(5));
    h.step();
    assert_eq!(viewer(h.state()).in_out, [None, Some(4)]);

    // With only an out point, the clip's first frame carries the in
    // marker; dragging it moves the in point, which stops at the out
    // point, and leaves the playhead where it was.
    let bar = h.get_by_label("Sequence frame").rect();
    let first_x = crate::numeric::handle_span(bar).min;
    let y = bar.center().y;
    let button = |pos, pressed| egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    let start = egui::pos2(first_x, y);
    h.input_mut()
        .events
        .extend([egui::Event::PointerMoved(start), button(start, true)]);
    h.step();
    for x in [first_x + 20., bar.center().x, bar.right() - 1.] {
        h.input_mut()
            .events
            .push(egui::Event::PointerMoved(egui::pos2(x, y)));
        h.step();
    }
    let end = egui::pos2(bar.right() - 1., y);
    h.input_mut().events.push(button(end, false));
    h.step();
    h.step();
    assert_eq!(
        range(&h),
        InOut {
            start: Some(5),
            end: Some(5)
        }
    );
    assert_eq!(target(&h), Some(group.members[0].id));

    // Home and End go to the in and out points, else the clip's ends.
    h.state_mut().clip_ranges.set_in(&key, Some(2));
    over_image(&mut h);
    for (key, index) in [(egui::Key::End, 4), (egui::Key::Home, 1)] {
        h.key_press(key);
        until(&mut h, "Home or End", |a| {
            viewer(a).state.target().map(|t| t.frame) == Some(group.members[index].id)
        });
    }

    // \ clears both points; Home then goes to the first frame.
    h.key_press(egui::Key::Backslash);
    h.step();
    h.step();
    assert_eq!(range(&h), InOut::default());
    h.key_press(egui::Key::Home);
    until(&mut h, "Home to the first frame", |a| {
        viewer(a).state.target().map(|t| t.frame) == Some(group.members[0].id)
    });

    // The time bar's context menu marks at the frame shown and clears.
    let right_click = |h: &mut Harness<'static, VKrawApp>| {
        let at = egui::pos2(bar.center().x, y);
        for pressed in [true, false] {
            h.input_mut().events.extend([
                egui::Event::PointerMoved(at),
                egui::Event::PointerButton {
                    pos: at,
                    button: egui::PointerButton::Secondary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ]);
            h.step();
        }
        h.step();
    };
    right_click(&mut h);
    h.get_by_label("Mark out at 1 (O)").click();
    h.step();
    h.step();
    assert_eq!(range(&h).end, Some(1));
    assert_eq!(target(&h), Some(group.members[0].id));
    right_click(&mut h);
    h.get_by_label("Clear in and out points (\\)").click();
    h.step();
    h.step();
    assert_eq!(range(&h), InOut::default());
}

#[test]
fn switching_from_a_marked_clip_to_a_shorter_clip_updates_in_out() {
    let d = tempfile::tempdir().unwrap();
    let long_dir = d.path().join("long");
    let short_dir = d.path().join("short");
    std::fs::create_dir(&long_dir).unwrap();
    std::fs::create_dir(&short_dir).unwrap();
    for i in 1..=6 {
        std::fs::write(
            long_dir.join(format!("long_{i}.DNG")),
            dng::fixture_with_size(40, 30),
        )
        .unwrap();
    }
    for i in 1..=2 {
        std::fs::write(
            short_dir.join(format!("short_{i}.DNG")),
            dng::fixture_with_size(40, 30),
        )
        .unwrap();
    }
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut().set_detect_sequences(true);
    add(&mut h, vec![long_dir, short_dir]);
    until(&mut h, "both sequences imported", |a| {
        !a.scanning() && a.queue.len() == 8 && a.queue.sequences().len() == 2
    });
    let long = h
        .state()
        .queue
        .sequences()
        .iter()
        .find(|s| s.members.len() == 6)
        .unwrap()
        .clone();
    let short = h
        .state()
        .queue
        .sequences()
        .iter()
        .find(|s| s.members.len() == 2)
        .unwrap()
        .clone();
    let long_key =
        vkraw_app::clip_exposure::ClipKey::of(&h.state().queue, long.members[0].id).unwrap();
    h.state_mut().clip_ranges.set_in(&long_key, Some(2));
    h.state_mut().clip_ranges.set_out(&long_key, Some(6));

    // Open the longer clip and verify its in/out range reaches index 5.
    h.get_by_label(&long.label()).click_accesskit();
    h.step();
    h.key_press(egui::Key::Enter);
    until(&mut h, "long clip preview", |a| {
        viewer(a)
            .state
            .image()
            .is_some_and(|i| i.frame == long.members[0].id)
    });
    assert_eq!(viewer(h.state()).in_out, [Some(1), Some(5)]);

    // Selecting the shorter clip (2 frames) via the queue must not index it
    // with the longer clip's out point (5).
    h.get_by_label(&short.label()).click_accesskit();
    h.step();
    h.step();
    assert_eq!(viewer(h.state()).in_out, [None; 2]);
    assert_eq!(
        viewer(h.state()).state.target().map(|t| t.frame),
        Some(short.members[0].id)
    );

    // Switching back restores the longer clip's range immediately, and
    // opening the shorter clip directly via open_viewer must also refresh it.
    h.get_by_label(&long.label()).click_accesskit();
    h.step();
    assert_eq!(viewer(h.state()).in_out, [Some(1), Some(5)]);
    let ctx = h.ctx.clone();
    let app = h.state_mut();
    app.queue_view.select_frame(&app.queue, short.members[0].id);
    app.open_viewer(short.members[0].id, &ctx);
    assert_eq!(viewer(h.state()).in_out, [None; 2]);
    h.step();
    assert_eq!(viewer(h.state()).in_out, [None; 2]);
}

#[test]
fn playback_loops_between_the_in_and_out_points_and_only_they_export() {
    let d = tempfile::tempdir().unwrap();
    let Some((mut h, group)) = viewed_take(d.path()) else {
        return;
    };
    let key = vkraw_app::clip_exposure::ClipKey::of(&h.state().queue, group.members[0].id).unwrap();
    h.state_mut().clip_ranges.set_in(&key, Some(3));
    h.state_mut().clip_ranges.set_out(&key, Some(4));
    // From the first frame, outside the points, playback starts at the in
    // point and wraps from the out point back to it.
    h.get_by_label("▶").click_accesskit();
    let mut shown = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(90);
    while shown.len() < 5 {
        assert!(Instant::now() < deadline, "timed out playing: {shown:?}");
        h.step();
        let frame = viewer(h.state()).state.image().map(|i| i.frame);
        if h.state().is_playing()
            && frame != shown.last().copied().flatten()
            && frame != Some(group.members[0].id)
        {
            shown.push(frame);
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let (a, b) = (Some(group.members[2].id), Some(group.members[3].id));
    assert_eq!(shown, [a, b, a, b, a]);
    h.get_by_label("⏸").click_accesskit();
    h.step();

    h.state_mut().process_queue();
    until(&mut h, "export", |a| {
        a.run.as_ref().is_some_and(|r| r.finished.is_some())
    });
    let run = h.state().run.as_ref().unwrap();
    assert_eq!((run.submitted, run.succeeded, run.failed), (2, 2, 0));
    let out = d.path().join("out").join("take");
    for stem in ["take.01003", "take.01004"] {
        assert!(out.join(format!("{stem}.exr")).is_file(), "{stem}");
    }
    assert_eq!(files(&out), 2);
}

#[test]
fn queue_copy_filepath_from_context_menu_and_shortcut() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("shoot");
    let sub = root.join("sub");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::write(sub.join("a.dng"), dng::fixture_with_size(32, 24)).unwrap();
    std::fs::write(root.join("c.dng"), dng::fixture_with_size(32, 24)).unwrap();
    let root = std::fs::canonicalize(&root).unwrap();
    let sub = std::fs::canonicalize(&sub).unwrap();
    let c = std::fs::canonicalize(root.join("c.dng")).unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    add(&mut h, vec![root.clone()]);
    until(&mut h, "import", |a| a.queue.len() == 2);
    let root_key = vkraw_app::queue::NodeKey::Root(h.state().queue.roots()[0].id);
    let sub_key = vkraw_app::queue::NodeKey::Folder(
        h.state().queue.roots()[0].id,
        std::path::PathBuf::from("sub"),
    );
    h.state_mut().queue_view.expanded.insert(root_key);
    h.state_mut().queue_view.expanded.insert(sub_key.clone());
    h.step();

    let copied = |h: &Harness<'static, VKrawApp>| {
        h.output()
            .platform_output
            .commands
            .iter()
            .find_map(|cmd| match cmd {
                egui::OutputCommand::CopyText(text) => Some(text.clone()),
                _ => None,
            })
    };

    // Right-click a single frame row and choose "Copy filepath".
    h.get_by_label("c.dng").click_secondary();
    h.step();
    h.step();
    h.get_by_label_contains("Copy filepath").click();
    h.step();
    assert_eq!(copied(&h), Some(c.display().to_string()));

    // Select both the subfolder and c.dng, then press Ctrl+Shift+C.
    h.get_by_role_and_label(egui::accesskit::Role::Button, "c.dng")
        .click();
    h.step();
    h.state_mut().queue_view.selected.insert(sub_key);
    h.step();
    // Send just the key-down event so h.output() is the frame that handles it
    // (key_press_modifiers steps again for key-up and clears platform_output).
    h.event(egui::Event::Key {
        key: egui::Key::C,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::COMMAND | egui::Modifiers::SHIFT,
    });
    h.step();
    let expected_multi = format!("{}\n{}", sub.display(), c.display());
    assert_eq!(copied(&h), Some(expected_multi.clone()));

    // Right-click with multiple items selected shows "Copy filepaths".
    h.get_by_role_and_label(egui::accesskit::Role::Button, "c.dng")
        .click_secondary();
    h.step();
    h.step();
    h.get_by_label_contains("Copy filepaths").click();
    h.step();
    assert_eq!(copied(&h), Some(expected_multi));

    // An image sequence copies with '#' hashes for its frame number.
    let seq_dir = d.path().join("seq");
    std::fs::create_dir_all(&seq_dir).unwrap();
    for n in 1..=3 {
        std::fs::write(
            seq_dir.join(format!("shot_{n:04}.DNG")),
            dng::fixture_with_size(32, 24),
        )
        .unwrap();
    }
    let seq_dir = std::fs::canonicalize(&seq_dir).unwrap();
    h.state_mut().queue.set_detect_sequences(true);
    add(&mut h, vec![seq_dir.clone()]);
    until(&mut h, "sequence import", |a| a.queue.len() == 5);
    let seq_key = h.state().queue.sequences()[0].key.clone();
    let seq_node = vkraw_app::queue::NodeKey::Sequence(seq_key);
    h.state_mut().queue_view.selected.clear();
    h.state_mut().queue_view.selected.insert(seq_node);
    h.step();
    assert_eq!(
        h.state().queue_view.selected_paths(&h.state().queue),
        vec![seq_dir.join("shot_####.DNG")]
    );

    // Removing a clip drops its per-clip exposure and in/out range.
    let c_key = vkraw_app::clip_exposure::ClipKey::File(c.clone());
    let seq_clip_key = vkraw_app::clip_exposure::ClipKey::of(
        &h.state().queue,
        h.state().queue.sequences()[0].members[0].id,
    )
    .unwrap();
    h.state_mut().clip_exposures.set(c_key.clone(), 1.5);
    h.state_mut().clip_exposures.set(seq_clip_key.clone(), -1.0);
    h.state_mut().clip_ranges.set_in(&seq_clip_key, Some(2));
    h.step();
    h.key_press(egui::Key::Delete);
    h.step();
    assert_eq!(h.state().clip_exposures.get(&seq_clip_key), None);
    assert_eq!(h.state().clip_exposures.get(&c_key), Some(1.5));
    assert_eq!(
        h.state().clip_ranges.get(&seq_clip_key),
        vkraw_app::clip_range::InOut::default()
    );
}

#[test]
fn queue_arrow_keys_expand_and_collapse_first_level_and_recursively() {
    let d = tempfile::tempdir().unwrap();
    let root1 = d.path().join("shoot1");
    let deep1 = root1.join("mid1").join("deep1");
    let root2 = d.path().join("shoot2");
    let deep2 = root2.join("mid2").join("deep2");
    std::fs::create_dir_all(&deep1).unwrap();
    std::fs::create_dir_all(&deep2).unwrap();
    std::fs::write(deep1.join("a.dng"), dng::fixture_with_size(32, 24)).unwrap();
    std::fs::write(deep2.join("b.dng"), dng::fixture_with_size(32, 24)).unwrap();
    let root1 = std::fs::canonicalize(&root1).unwrap();
    let root2 = std::fs::canonicalize(&root2).unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    add(&mut h, vec![root1.clone(), root2.clone()]);
    until(&mut h, "import", |a| a.queue.len() == 2);
    let id1 = h
        .state()
        .queue
        .roots()
        .iter()
        .find(|r| r.path == root1)
        .unwrap()
        .id;
    let id2 = h
        .state()
        .queue
        .roots()
        .iter()
        .find(|r| r.path == root2)
        .unwrap()
        .id;
    let r1 = vkraw_app::queue::NodeKey::Root(id1);
    let m1 = vkraw_app::queue::NodeKey::Folder(id1, std::path::PathBuf::from("mid1"));
    let d1 = vkraw_app::queue::NodeKey::Folder(id1, std::path::PathBuf::from("mid1/deep1"));
    let r2 = vkraw_app::queue::NodeKey::Root(id2);
    let m2 = vkraw_app::queue::NodeKey::Folder(id2, std::path::PathBuf::from("mid2"));
    let d2 = vkraw_app::queue::NodeKey::Folder(id2, std::path::PathBuf::from("mid2/deep2"));

    h.state_mut().queue_view.expanded.clear();
    h.state_mut().queue_view.selected.clear();
    h.state_mut().queue_view.selected.insert(r1.clone());
    h.step();

    // Right expands only the first level.
    h.key_press(egui::Key::ArrowRight);
    h.step();
    assert!(h.state().queue_view.expanded.contains(&r1));
    assert!(!h.state().queue_view.expanded.contains(&m1));
    assert!(!h.state().queue_view.expanded.contains(&d1));

    // Left collapses the first level.
    h.key_press(egui::Key::ArrowLeft);
    h.step();
    assert!(!h.state().queue_view.expanded.contains(&r1));

    // Shift+Right expands all nested folders recursively.
    h.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::ArrowRight);
    h.step();
    for key in [&r1, &m1, &d1] {
        assert!(h.state().queue_view.expanded.contains(key), "{key:?}");
    }
    assert!(!h.state().queue_view.expanded.contains(&r2));

    // Left collapses only the first level; nested folders keep their state.
    h.key_press(egui::Key::ArrowLeft);
    h.step();
    assert!(!h.state().queue_view.expanded.contains(&r1));
    assert!(h.state().queue_view.expanded.contains(&m1));

    // Shift+Left collapses recursively; a subsequent Right opens only the first level.
    h.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::ArrowLeft);
    h.step();
    for key in [&r1, &m1, &d1] {
        assert!(!h.state().queue_view.expanded.contains(key), "{key:?}");
    }
    h.key_press(egui::Key::ArrowRight);
    h.step();
    assert!(h.state().queue_view.expanded.contains(&r1));
    assert!(!h.state().queue_view.expanded.contains(&m1));
    assert!(!h.state().queue_view.expanded.contains(&d1));

    // Multi-select: Shift+Right and Shift+Left act on every selected item.
    h.state_mut().queue_view.expanded.clear();
    h.state_mut().queue_view.selected.insert(r2.clone());
    h.step();
    h.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::ArrowRight);
    h.step();
    for key in [&r1, &m1, &d1, &r2, &m2, &d2] {
        assert!(h.state().queue_view.expanded.contains(key), "{key:?}");
    }
    h.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::ArrowLeft);
    h.step();
    for key in [&r1, &m1, &d1, &r2, &m2, &d2] {
        assert!(!h.state().queue_view.expanded.contains(key), "{key:?}");
    }

    // Select all in an expanded tree, Shift+Left to collapse all, then Right:
    // only the first level opens, not the nested subfolders.
    h.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::ArrowRight);
    h.step();
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
    h.step();
    h.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::ArrowLeft);
    h.step();
    for key in [&r1, &m1, &d1, &r2, &m2, &d2] {
        assert!(!h.state().queue_view.expanded.contains(key), "{key:?}");
    }
    h.key_press(egui::Key::ArrowRight);
    h.step();
    assert!(h.state().queue_view.expanded.contains(&r1));
    assert!(h.state().queue_view.expanded.contains(&r2));
    for key in [&m1, &d1, &m2, &d2] {
        assert!(!h.state().queue_view.expanded.contains(key), "{key:?}");
    }
}

/// Dependent sub-parameters hide when inactive, Crop to aspect is a checkbox,
/// and ProRes Profile sits directly underneath File format.
#[test]
fn hidden_sub_parameters_crop_checkbox_and_prores_profile_order() {
    use vkraw_app::settings::{CropAspectMode, Format, GamutMode, ResizeMode, WhiteBalanceMode};
    let d = tempfile::tempdir().unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.step();

    let visible =
        |h: &Harness<'static, VKrawApp>, label: &str| h.query_all_by_label(label).count() > 0;

    // Dependent sub-parameters under White Balance are hidden under As shot
    // and appear when their mode is active.
    assert!(!visible(&h, "Temperature"));
    assert!(!visible(&h, "Tint"));
    assert!(!visible(&h, "Gains (R G B)"));
    h.state_mut().settings.white_balance.mode = WhiteBalanceMode::Kelvin;
    h.step();
    assert!(visible(&h, "Temperature"));
    assert!(visible(&h, "Tint"));
    assert!(!visible(&h, "Gains (R G B)"));
    h.state_mut().settings.white_balance.mode = WhiteBalanceMode::Gains;
    h.step();
    assert!(visible(&h, "Gains (R G B)"));
    assert!(!visible(&h, "Temperature"));

    // Open Crop and size in Output Settings.
    h.get_by_label("Crop and size").click_accesskit();
    h.step();

    // Crop to aspect and Resize are checkboxes; their sub-parameters stay
    // hidden until checked.
    let crop_cb = h.get_by_role_and_label(egui::accesskit::Role::CheckBox, "Crop to aspect");
    assert!(!visible(&h, "Aspect ratio"));
    assert!(!visible(&h, "Resize method"));
    assert!(!visible(&h, "Scale"));
    assert!(!visible(&h, "Long edge"));
    assert!(!visible(&h, "Filter"));
    crop_cb.click_accesskit();
    h.step();
    h.step();
    assert_eq!(
        h.state().settings.framing.crop_aspect,
        CropAspectMode::Custom
    );
    assert!(visible(&h, "Aspect ratio"));

    // Enabling Resize via its checkbox reveals Resize method, Scale, and Filter.
    let resize_cb = h.get_by_role_and_label(egui::accesskit::Role::CheckBox, "Resize");
    resize_cb.click_accesskit();
    h.step();
    h.step();
    assert_eq!(h.state().settings.framing.resize, ResizeMode::Scale);
    assert!(visible(&h, "Resize method"));
    assert!(visible(&h, "Scale"));
    assert!(visible(&h, "Filter"));
    assert!(!visible(&h, "Long edge"));
    h.state_mut().settings.framing.resize = ResizeMode::LongEdge;
    h.step();
    assert!(visible(&h, "Resize method"));
    assert!(visible(&h, "Long edge"));
    assert!(visible(&h, "Filter"));
    assert!(!visible(&h, "Scale"));

    // Gamut custom primaries/matrix stay hidden under built-in EXR gamut.
    assert!(!visible(&h, "Primaries"));
    assert!(!visible(&h, "RGB-to-XYZ matrix"));
    h.state_mut().settings.gamut.mode = GamutMode::Primaries;
    h.step();
    assert!(visible(&h, "Primaries"));
    assert!(!visible(&h, "RGB-to-XYZ matrix"));

    // ProRes places Profile directly under File format (above Colorspace),
    // and hides LUT output until Apply LUT is enabled with a LUT.
    h.state_mut().settings.format = Format::ProRes;
    h.step();
    let format_rect = h.get_by_label("File format").rect();
    let profile_rect = h.get_by_label("Profile").rect();
    let colorspace_rect = h.get_by_label("Colorspace").rect();
    assert!(
        profile_rect.top() > format_rect.top() && profile_rect.top() < colorspace_rect.top(),
        "Profile ({profile_rect:?}) should sit between File format ({format_rect:?}) and Colorspace ({colorspace_rect:?})"
    );
    assert!(!visible(&h, "LUT output"));
    let lut_path = d.path().join("id.cube");
    std::fs::write(
        &lut_path,
        "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n",
    )
    .unwrap();
    h.state_mut().settings.display.lut = Some(lut_path);
    h.state_mut().settings.display.apply_lut = true;
    h.step();
    assert!(visible(&h, "LUT output"));
}

/// Enabling crop and resize in Crop and size immediately frames the viewer
/// around the output dimensions and pixel aspect without re-developing.
#[test]
fn the_viewer_frames_crop_and_resize_live() {
    use vkraw_app::settings::{CropAspectMode, ResizeMode};
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("shoot");
    std::fs::create_dir_all(&root).unwrap();
    let file = root.join("squeezed.dng");
    std::fs::write(
        &file,
        dng::fixture_with_default_scale(200, 150, 1, [(2, 1), (1, 1)]),
    )
    .unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut().pending_view = Some(file.canonicalize().unwrap());
    add(&mut h, vec![root]);
    until(&mut h, "preview", |a| viewer(a).state.image().is_some());
    for _ in 0..3 {
        h.step();
    }
    let revision = viewer(h.state()).state.image().unwrap().revision;
    let layout = |h: &Harness<'static, VKrawApp>| viewer(h.state()).last_layout.unwrap();

    // Unframed Fit frames 200x150 @ PAR 2.0 (displayed 400x150).
    let (area, unframed) = layout(&h);
    let room = [area[2] - area[0], area[3] - area[1]];
    assert_eq!(unframed.aspect, 2.);

    // Crop to 2:1 and resize long edge to 100 -> 100x100 @ PAR 2.0 (displayed 200x100).
    {
        let framing = &mut h.state_mut().settings.framing;
        framing.crop_aspect = CropAspectMode::Custom;
        framing.crop_aspect_ratio = 2.;
        framing.resize = ResizeMode::LongEdge;
        framing.resize_long_edge = 100;
    }
    h.state_mut().settings_changed();
    for _ in 0..3 {
        h.step();
    }
    assert_eq!(
        viewer(h.state()).state.image().unwrap().revision,
        revision,
        "framing updates live without re-developing"
    );
    let (_, cropped) = layout(&h);
    assert_eq!(cropped.aspect, 2.);
    let shown = [100. * cropped.zoom * 2., 100. * cropped.zoom];
    assert!(
        (shown[0] - room[0]).abs() <= 1. || (shown[1] - room[1]).abs() <= 1.,
        "Fit should frame the 100x100 @ PAR 2.0 output: {shown:?} in {room:?}"
    );

    // Enable square pixels -> 100x50 @ PAR 1.0 (viewer aspect drops to 1.0).
    h.state_mut().settings.framing.square_pixels = true;
    h.state_mut().settings_changed();
    for _ in 0..3 {
        h.step();
    }
    let (_, squared) = layout(&h);
    assert_eq!(squared.aspect, 1.);
    let shown = [100. * squared.zoom, 50. * squared.zoom];
    assert!(
        (shown[0] - room[0]).abs() <= 1. || (shown[1] - room[1]).abs() <= 1.,
        "Fit should frame the 100x50 @ PAR 1.0 output: {shown:?} in {room:?}"
    );
}

#[test]
fn dng_format_keeps_developed_preview_and_clip_exposure_live_while_disabling_process_controls() {
    use vkraw_app::settings::{DngBitDepth, Format};

    let d = tempfile::tempdir().unwrap();
    let root = shoot(d.path(), 2);
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.state_mut().pending_view = Some(root.join("f0.dng").canonicalize().unwrap());
    add(&mut h, vec![root]);
    until(&mut h, "preview", |a| viewer(a).state.image().is_some());
    let rev_before = viewer(h.state()).state.image().unwrap().revision;

    h.state_mut().settings.format = Format::Dng;
    h.state_mut().settings.dng.bit_depth = DngBitDepth::Bits10;
    h.state_mut().settings_changed();
    for _ in 0..3 {
        h.step();
    }

    let app = h.state();
    assert!(app.settings.dng());
    assert!(app.effective.as_ref().unwrap().dng.is_some());
    // Switching to DNG does not invalidate the developed preview cache.
    assert_eq!(viewer(app).state.image().unwrap().revision, rev_before);
    // Process settings are inactive, while clip exposure and viewer LUT stay active.
    assert!(app.settings.inactive("algorithm").is_some());
    assert!(app.settings.inactive("white-balance").is_some());
    assert!(app.settings.inactive("mode").is_some());
    assert_eq!(app.settings.inactive("clip-exposure"), None);
    assert_eq!(app.settings.inactive("lut"), None);
    assert_eq!(app.settings.inactive("dng-compression"), None);
    assert_eq!(app.settings.inactive("dng-bit-depth"), None);
    assert_eq!(app.settings.inactive("dng-linearization"), None);
    assert!(!app.settings.dng.preserve_names);
    assert_eq!(app.settings.inactive("sequence-name"), None);
    assert_eq!(app.settings.inactive("start-frame"), None);

    h.state_mut().settings.dng.preserve_names = true;
    h.state_mut().settings_changed();
    for _ in 0..3 {
        h.step();
    }
    let app = h.state();
    assert!(app.settings.inactive("sequence-name").is_some());
    assert!(app.settings.inactive("start-frame").is_some());
    assert!(h.query_by_label("Sequence name").is_none());
    assert!(h.query_by_label("Start frame").is_none());
}

#[test]
fn project_save_as_open_and_quit_follow_the_active_document() {
    use crate::dialogs::Request;
    use egui::{Key, Modifiers};
    let d = tempfile::tempdir().unwrap();
    let a = d.path().join("A.vkraw");
    let b = d.path().join("B.vkraw");
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    add(&mut h, vec![shoot(d.path(), 2)]);
    until(&mut h, "import", |app| !app.scanning());
    assert!(h.state().modified());
    h.key_press_modifiers(Modifiers::COMMAND, Key::S);
    h.step();
    h.state()
        .dialogs
        .answer(Request::SaveSession, vec![a.clone()]);
    until(&mut h, "first save", |app| {
        app.project_path.as_ref() == Some(&a)
    });
    let original = std::fs::read(&a).unwrap();
    assert!(!h.state().modified());
    let id = h.state().queue.ordered()[0];
    let skipped = h.state().queue.frame(id).unwrap().source.clone();
    h.state_mut().queue.frame_mut(id).unwrap().status = Status::Skipped;
    viewer(h.state()).state.display.exposure = 1.5;
    h.step();
    assert!(!h.state().modified());
    h.state_mut().output_directory = Some(d.path().join("other"));
    h.key_press_modifiers(Modifiers::COMMAND | Modifiers::SHIFT, Key::S);
    h.step();
    h.state()
        .dialogs
        .answer(Request::SaveSession, vec![b.clone()]);
    until(&mut h, "save as", |app| {
        app.project_path.as_ref() == Some(&b)
    });
    assert_eq!(std::fs::read(&a).unwrap(), original);
    assert!(!h.state().modified());
    h.state_mut().output_directory = None;
    h.key_press_modifiers(Modifiers::COMMAND, Key::Q);
    h.step();
    h.get_by_label("Cancel").click_accesskit();
    h.step();
    assert!(h.state().modified());
    h.key_press_modifiers(Modifiers::COMMAND, Key::O);
    h.step();
    h.state()
        .dialogs
        .answer(Request::OpenSession, vec![a.clone()]);
    h.step();
    h.get_by_label("Save").click_accesskit();
    h.step();
    until(&mut h, "save before open", |app| {
        app.project_path.as_ref() == Some(&a)
    });
    assert_eq!(h.state().output_directory, Some(d.path().join("out")));
    assert_eq!(viewer(h.state()).state.display.exposure, 1.5);
    assert!(!h.state().modified());
    let ctx = h.ctx.clone();
    h.state_mut()
        .drop_paths(&ctx, vec![b.clone()], ImportSource::ViewerDrop);
    assert_eq!(h.state().output_directory, None);
    assert_eq!(
        h.state()
            .queue
            .frames()
            .find(|f| f.source == skipped)
            .unwrap()
            .status_kind(),
        StatusKind::Skipped
    );
    h.state_mut().output_directory = Some(d.path().join("discard"));
    h.key_press_modifiers(Modifiers::COMMAND, Key::N);
    h.step();
    h.get_by_label("Don't Save").click_accesskit();
    h.step();
    assert!(h.state().project_path.is_none() && h.state().queue.is_empty());
    assert!(!h.state().modified());
}

#[test]
fn project_cancel_or_failure_keeps_the_current_edits_and_path() {
    use crate::dialogs::Request;
    use egui::{Key, Modifiers};
    let d = tempfile::tempdir().unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    h.key_press_modifiers(Modifiers::COMMAND, Key::N);
    h.step();
    h.get_by_label("Save").click_accesskit();
    h.step();
    h.state().dialogs.answer(Request::SaveSession, vec![]);
    h.step();
    assert_eq!(h.state().output_directory, Some(d.path().join("out")));
    let good = d.path().join("first.vkraw");
    h.key_press_modifiers(Modifiers::COMMAND, Key::S);
    h.step();
    h.state()
        .dialogs
        .answer(Request::SaveSession, vec![good.clone()]);
    until(&mut h, "first save", |app| app.project_path.is_some());
    let before = std::fs::read(&good).unwrap();
    h.state_mut().output_directory = None;
    h.key_press_modifiers(Modifiers::COMMAND | Modifiers::SHIFT, Key::S);
    h.step();
    h.state()
        .dialogs
        .answer(Request::SaveSession, vec![good.join("impossible.vkraw")]);
    for _ in 0..60 {
        h.step();
        if h.query_by_label("OK").is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    h.get_by_label("OK").click_accesskit();
    h.step();
    assert_eq!(h.state().project_path.as_ref(), Some(&good));
    assert!(h.state().modified());
    let bad = d.path().join("bad.vkraw");
    std::fs::write(&bad, "malformed").unwrap();
    let ctx = h.ctx.clone();
    h.state_mut()
        .drop_paths(&ctx, vec![bad], ImportSource::Paths);
    h.step();
    h.get_by_label("Don't Save").click_accesskit();
    h.step();
    h.step();
    h.get_by_label("OK").click_accesskit();
    h.step();
    assert!(h.state().modified());
    assert_eq!(h.state().project_path.as_ref(), Some(&good));
    assert_eq!(std::fs::read(&good).unwrap(), before);
    h.get_by_label("File").click_accesskit();
    h.step();
    h.get_by_label("Revert Project…").click_accesskit();
    h.step();
    h.get_by_label("Revert").click_accesskit();
    h.step();
    assert_eq!(h.state().output_directory, Some(d.path().join("out")));
    assert!(!h.state().modified());
}

#[test]
fn project_quit_during_export_can_be_cancelled_at_either_prompt() {
    let d = tempfile::tempdir().unwrap();
    let Some(mut h) = harness(&d.path().join("out")) else {
        return;
    };
    let root = d.path().join("batch");
    std::fs::create_dir(&root).unwrap();
    let fixture = dng::fixture_with_size(800, 600);
    for i in 0..8 {
        std::fs::write(root.join(format!("{i}.dng")), &fixture).unwrap();
    }
    add(&mut h, vec![root]);
    until(&mut h, "batch import", |a| !a.scanning());
    h.state_mut().process_queue();
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Q);
    h.step();
    h.get_by_label("Cancel").click_accesskit();
    h.step();
    assert!(!h.state().run.as_ref().unwrap().cancelling);
    h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::Q);
    h.step();
    h.get_by_label("Don't Save").click_accesskit();
    h.step();
    h.step();
    h.get_by_label("Keep running").click_accesskit();
    h.step();
    assert!(h.state().modified());
    assert!(!h.state().run.as_ref().unwrap().cancelling);
    h.state_mut().cancel_batch();
    until(&mut h, "drain", |a| a.coordinator.idle());
}
