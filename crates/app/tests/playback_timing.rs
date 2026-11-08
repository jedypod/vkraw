//! Serial latency of previews, full and with the scrubbing development, on
//! real files: a measurement for the playback design, not a regression test.
//!
//! `VKRAW_BENCH=<clip file or folder of stills> cargo test --release -p vkraw-app
//! --test playback_timing -- --ignored --nocapture`. `VKRAW_BENCH_BACKEND` is
//! `cpu` or `auto` (the default), `VKRAW_BENCH_FRAMES` limits the frames.
use std::{
    path::PathBuf,
    sync::{Mutex, mpsc},
    time::{Duration, Instant},
};
use vkraw_app::{
    coordinator::{Coordinator, Event, PreviewEvent, PreviewRequest},
    queue::{Added, Candidate, Queue},
    registry::Registries,
    scrub::Plan,
    settings::{BackendChoice, Settings},
};
use vkraw_core::source::{self, FrameSource};

fn sources(path: &PathBuf, limit: usize) -> Vec<FrameSource> {
    if path.is_dir() {
        let mut files: Vec<_> = std::fs::read_dir(path)
            .unwrap()
            .filter_map(|e| Some(e.ok()?.path()))
            .filter(|p| {
                p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                    ["dng", "cr2", "nef", "arw"].contains(&e.to_lowercase().as_str())
                })
            })
            .collect();
        files.sort();
        files
            .into_iter()
            .take(limit)
            .map(FrameSource::still)
            .collect()
    } else {
        let frames = source::open_clip(path).unwrap().summary().frames as usize;
        (0..frames.min(limit) as u32)
            .map(|i| FrameSource::clip_frame(path, i))
            .collect()
    }
}
fn mean(v: &[Duration]) -> f64 {
    v.iter().map(Duration::as_secs_f64).sum::<f64>() / v.len().max(1) as f64 * 1000.
}

#[test]
#[ignore]
fn serial_preview_latency() {
    let Ok(path) = std::env::var("VKRAW_BENCH") else {
        return;
    };
    let limit = std::env::var("VKRAW_BENCH_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(24);
    let sources = sources(&PathBuf::from(path), limit);
    assert!(sources.len() >= 2);
    let mut queue = Queue::new();
    let ids: Vec<_> = sources
        .iter()
        .map(|s| {
            let Added::New(id) = queue.add(Candidate {
                located: s.path.clone(),
                source: s.clone(),
            }) else {
                panic!("duplicate")
            };
            id
        })
        .collect();
    let (tx, rx) = mpsc::channel();
    let tx = Mutex::new(tx);
    let coordinator = Coordinator::new(move || {
        let _ = tx.lock().unwrap().send(());
    });
    let cpu = std::env::var("VKRAW_BENCH_BACKEND").is_ok_and(|b| b == "cpu");
    let base = Settings {
        backend: if cpu {
            BackendChoice::Cpu
        } else {
            BackendChoice::Auto
        },
        ..Default::default()
    };
    let plan = Plan::of(&sources[0]).expect("plan");
    println!(
        "{} frames, plan {plan:?}, backend {}",
        sources.len(),
        if cpu { "cpu" } else { "auto" }
    );
    let mut revision = 0;
    for (name, settings) in [
        ("full", base.clone()),
        ("scrub", base.scrubbing(plan).unwrap()),
    ] {
        let effective = settings.resolve(&Registries::BUILTIN).unwrap();
        let mut walls = Vec::new();
        let mut decode = Vec::new();
        let mut demosaic = Vec::new();
        let mut size = (0, 0);
        for (i, id) in ids.iter().enumerate() {
            revision += 1;
            let start = Instant::now();
            coordinator.request_preview(PreviewRequest {
                frame: *id,
                source: sources[i].clone(),
                revision,
                effective: effective.clone(),
                // No prefetch: a serial worst case, as in playback today.
                neighbours: Vec::new(),
                presolve: None,
                gpu_timing: false,
            });
            let image = loop {
                match coordinator.try_event() {
                    Some(Event::Preview(PreviewEvent::Ready(image))) => break image,
                    Some(Event::Preview(PreviewEvent::Failed { message, .. })) => {
                        panic!("{message}")
                    }
                    Some(_) => {}
                    None => {
                        let _ = rx.recv_timeout(Duration::from_millis(20));
                    }
                }
            };
            let wall = start.elapsed();
            if i > 0 {
                // The first frame warms the device and the file cache.
                walls.push(wall);
                decode.push(image.timings.decode);
                demosaic.push(image.timings.demosaic);
            }
            size = (image.view.width, image.view.height);
            if i == ids.len() - 1 {
                println!(
                    "  last frame: color {:?} encode {:?} start {:?}\n{:?}",
                    image.timings.color, image.timings.encode, image.start, image.timings.trace
                );
            }
        }
        let worst = walls.iter().max().unwrap();
        println!(
            "{name:>5}: {}x{}  wall {:.1} ms (worst {:.1})  decode {:.1}  demosaic {:.1}  => {:.1} fps serial",
            size.0,
            size.1,
            mean(&walls),
            worst.as_secs_f64() * 1000.,
            mean(&decode),
            mean(&demosaic),
            1000. / mean(&walls)
        );
    }
}

/// What the worker spends turning a developed frame into the viewer's
/// image (interleave and mip pyramid), by size.
#[test]
#[ignore]
fn view_image_build_time() {
    use vkraw_app::view::ViewImage;
    use vkraw_core::{
        develop::{DevelopedFrame, DevelopedPixels},
        image::{Orientation, Plane, Rect, RgbImage, Size},
        trace::Trace,
    };
    for (w, h) in [(1920, 1080), (2601, 1733), (5202, 3465)] {
        let size = Size::new(w, h).unwrap();
        let plane = || Plane::new(size, vec![0.25f32; w * h]).unwrap();
        let mut times = Vec::new();
        for _ in 0..5 {
            let image = RgbImage::from_planes([plane(), plane(), plane()]).unwrap();
            let frame = DevelopedFrame {
                pixels: DevelopedPixels::Rgb(image),
                crop: Rect::full(size),
                applied_orientation: Orientation(1),
                pixel_aspect: None,
                metadata: Default::default(),
                output_gamut: None,
                demosaic_time: Duration::ZERO,
                color_time: Duration::ZERO,
                highlight_time: None,
                warnings: Vec::new(),
                trace: Trace::default(),
            };
            let start = Instant::now();
            let view = ViewImage::from_developed(frame).unwrap();
            times.push(start.elapsed());
            drop(view);
        }
        println!("ViewImage {w}x{h}: {:.1} ms", mean(&times[1..]));
    }
}
