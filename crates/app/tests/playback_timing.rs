//! Serial latency of previews, full and with the scrubbing development, on
//! real files: a measurement for the playback design, not a regression test.
//!
//! `VKRAW_BENCH=<clip file or folder of stills> cargo test --release -p vkraw-app
//! --test playback_timing -- --ignored --nocapture`. `VKRAW_BENCH_BACKEND` is
//! `cpu` or `auto` (the default), `VKRAW_BENCH_FRAMES` limits the frames.
//! `playback_throughput` plays the frames in order through the playback lane
//! at each worker count in `VKRAW_BENCH_WORKERS` (default `1,2,3,4,6,8`) with
//! `VKRAW_BENCH_RING` frames wanted ahead (default 8).
//! `window_latency_during_develops` shares one device between the previews
//! and a stand-in for the window, and reports how long the stand-in's frames
//! take to pass the device while frames develop. `superseded_edit_wait` edits
//! a frame's settings while its preview develops, and reports how long the
//! new preview waits for the superseded one.
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Mutex, mpsc},
    time::{Duration, Instant},
};
use vkraw_app::{
    coordinator::{
        Coordinator, Event, PlaybackEvent, PlaybackRequest, PreviewEvent, PreviewRequest,
    },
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

/// Frames per second through the playback lane, shown in order as soon as
/// each is ready (no display clock), per worker count.
#[test]
#[ignore]
fn playback_throughput() {
    let Ok(path) = std::env::var("VKRAW_BENCH") else {
        return;
    };
    let env = |name: &str| std::env::var(name).ok();
    let limit = env("VKRAW_BENCH_FRAMES")
        .and_then(|v| v.parse().ok())
        .unwrap_or(48);
    let ring: usize = env("VKRAW_BENCH_RING")
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let workers: Vec<usize> = env("VKRAW_BENCH_WORKERS")
        .unwrap_or("1,2,3,4,6,8".into())
        .split(',')
        .map(|w| w.trim().parse().unwrap())
        .collect();
    let sources = sources(&PathBuf::from(path), limit);
    assert!(sources.len() > ring);
    let mut queue = Queue::new();
    let frames: Vec<_> = sources
        .iter()
        .map(|s| {
            let Added::New(id) = queue.add(Candidate {
                located: s.path.clone(),
                source: s.clone(),
            }) else {
                panic!("duplicate")
            };
            (id, s.clone())
        })
        .collect();
    let cpu = env("VKRAW_BENCH_BACKEND").is_some_and(|b| b == "cpu");
    let base = Settings {
        backend: if cpu {
            BackendChoice::Cpu
        } else {
            BackendChoice::Auto
        },
        ..Default::default()
    };
    let plan = Plan::of(&sources[0]).expect("plan");
    let effective = base
        .scrubbing(plan)
        .unwrap()
        .resolve(&Registries::BUILTIN)
        .unwrap();
    println!(
        "{} frames, plan {plan:?}, backend {}, ring {ring}",
        frames.len(),
        if cpu { "cpu" } else { "auto" }
    );
    for (revision, &count) in workers.iter().enumerate() {
        // A coordinator per run: no warm lane threads or cached backends
        // carried from the previous count except through the OS file cache.
        let (tx, rx) = mpsc::channel();
        let tx = Mutex::new(tx);
        let coordinator = Coordinator::new(move || {
            let _ = tx.lock().unwrap().send(());
        });
        let revision = revision as u64 + 1;
        let mut ready = HashMap::new();
        let mut playhead = 0;
        let mut shown = Vec::new();
        let mut decode = Vec::new();
        let request = |playhead: usize, ready: &HashMap<_, _>| {
            coordinator.request_playback(PlaybackRequest {
                revision,
                effective: effective.clone(),
                frames: frames[playhead..(playhead + ring).min(frames.len())]
                    .iter()
                    .filter(|(id, _)| !ready.contains_key(id))
                    .cloned()
                    .collect(),
                workers: count,
                finish_running: false,
            })
        };
        request(playhead, &ready);
        while playhead < frames.len() {
            let mut advanced = false;
            while let Some(event) = coordinator.try_event() {
                match event {
                    Event::Playback(PlaybackEvent::Ready(image)) => {
                        decode.push(image.timings.decode);
                        if decode.len() == frames.len() / 2 {
                            for step in &image.timings.trace.steps {
                                println!(
                                    "  {:<18} {:?} {:.1} ms {:?}",
                                    step.name,
                                    step.ran,
                                    step.time.as_secs_f64() * 1000.,
                                    step.gpu
                                );
                            }
                        }
                        ready.insert(image.frame, image);
                    }
                    Event::Playback(PlaybackEvent::Failed { message, .. }) => panic!("{message}"),
                    _ => {}
                }
            }
            while playhead < frames.len()
                && let Some(_image) = ready.remove(&frames[playhead].0)
            {
                shown.push(Instant::now());
                playhead += 1;
                advanced = true;
            }
            if advanced {
                request(playhead, &ready);
            } else {
                let _ = rx.recv_timeout(Duration::from_millis(20));
            }
        }
        coordinator.cancel_playback();
        // The first ring fills from a cold start; time the steady state.
        let steady = &shown[ring.min(shown.len() - 2)..];
        let span = steady.last().unwrap().duration_since(steady[0]);
        let fps = (steady.len() - 1) as f64 / span.as_secs_f64();
        let gaps: Vec<_> = steady.windows(2).map(|w| w[1] - w[0]).collect();
        println!(
            "workers {count}: {fps:5.1} fps  mean gap {:.1} ms  worst gap {:.1} ms  decode {:.1} ms",
            mean(&gaps),
            gaps.iter().max().unwrap().as_secs_f64() * 1000.,
            mean(&decode)
        );
    }
}

/// How long the device takes to finish a small submission: what a window
/// frame drawn now waits for before it can be presented. The GPU runs one
/// queue in order, so the frame waits for the compute work submitted before
/// it. The wait polls in short slices, as the backend's own waits do.
fn frame_latency(gpu: &vkraw_app::backend::SharedGpu, buffers: &[wgpu::Buffer; 2]) -> Duration {
    let start = Instant::now();
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&buffers[0], 0, &buffers[1], 0, 4);
    let submission = gpu.queue.submit([encoder.finish()]);
    while gpu
        .device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission.clone()),
            timeout: Some(Duration::from_millis(1)),
        })
        .is_err()
    {}
    start.elapsed()
}
fn percentile(sorted: &[Duration], p: f64) -> f64 {
    let at = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[at].as_secs_f64() * 1000.
}
fn report(name: &str, mut latencies: Vec<Duration>) {
    latencies.sort();
    let over = |ms| {
        latencies
            .iter()
            .filter(|l| **l > Duration::from_millis(ms))
            .count()
    };
    println!(
        "{name:>12}: {} frames  median {:.1} ms  p90 {:.1}  p99 {:.1}  worst {:.1}  over 33 ms: {}  over 100 ms: {}",
        latencies.len(),
        percentile(&latencies, 0.5),
        percentile(&latencies, 0.9),
        percentile(&latencies, 0.99),
        percentile(&latencies, 1.),
        over(33),
        over(100),
    );
}

/// The window draws with the device that develops. While full previews of
/// `VKRAW_BENCH`'s frames develop one after another, a second thread submits
/// a tiny frame every few milliseconds, as a repainting window would, and
/// times each through the device.
#[test]
#[ignore]
fn window_latency_during_develops() {
    use vkraw_app::backend::{self, SharedGpu};
    let Ok(path) = std::env::var("VKRAW_BENCH") else {
        return;
    };
    let limit = std::env::var("VKRAW_BENCH_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let sources = sources(&PathBuf::from(path), limit);
    let gpu = pollster::block_on(async {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: vkraw_vulkan::api().unwrap().into(),
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .expect("a Vulkan adapter");
        let descriptor = SharedGpu::window_descriptor(&adapter).expect("a shareable adapter");
        let (device, queue) = adapter.request_device(&descriptor).await.expect("device");
        SharedGpu::from_window(adapter, device, queue)
    });
    backend::share_gpu(gpu.clone());
    assert!(backend::gpu_shared());
    let buffers = [wgpu::BufferUsages::COPY_SRC, wgpu::BufferUsages::COPY_DST].map(|usage| {
        gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("window stand-in"),
            size: 4,
            usage,
            mapped_at_creation: false,
        })
    });
    let idle: Vec<_> = (0..200)
        .map(|_| {
            std::thread::sleep(Duration::from_millis(4));
            frame_latency(&gpu, &buffers)
        })
        .collect();
    report("idle", idle);

    let mut queue = Queue::new();
    let (tx, rx) = mpsc::channel();
    let tx = Mutex::new(tx);
    let coordinator = Coordinator::new(move || {
        let _ = tx.lock().unwrap().send(());
    });
    let effective = Settings {
        backend: BackendChoice::Gpu,
        ..Default::default()
    }
    .resolve(&Registries::BUILTIN)
    .unwrap();
    let developing = std::sync::atomic::AtomicBool::new(true);
    let (latencies, walls) = std::thread::scope(|scope| {
        let window = scope.spawn(|| {
            let mut latencies = Vec::new();
            while developing.load(std::sync::atomic::Ordering::Relaxed) {
                latencies.push(frame_latency(&gpu, &buffers));
                std::thread::sleep(Duration::from_millis(4));
            }
            latencies
        });
        let mut walls = Vec::new();
        for (i, source) in sources.iter().enumerate() {
            let Added::New(id) = queue.add(Candidate {
                located: source.path.clone(),
                source: source.clone(),
            }) else {
                panic!("duplicate")
            };
            let start = Instant::now();
            coordinator.request_preview(PreviewRequest {
                frame: id,
                source: source.clone(),
                revision: i as u64 + 1,
                effective: effective.clone(),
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
            walls.push(start.elapsed());
            if i == sources.len() - 1 {
                println!(
                    "last frame {}x{} on {}:\n{:?}",
                    image.view.width, image.view.height, image.backend, image.timings.trace
                );
            }
        }
        developing.store(false, std::sync::atomic::Ordering::Relaxed);
        (window.join().unwrap(), walls)
    });
    println!("{} full previews, {:.0} ms each", walls.len(), mean(&walls));
    report("developing", latencies);
}

/// A settings edit made while a frame's preview develops supersedes that
/// preview. For edits made at several moments of the develop, how long the
/// new preview waits before its own work starts, and until it is shown.
#[test]
#[ignore]
fn superseded_edit_wait() {
    let Ok(path) = std::env::var("VKRAW_BENCH") else {
        return;
    };
    let source = sources(&PathBuf::from(path), 1).remove(0);
    let mut queue = Queue::new();
    let Added::New(id) = queue.add(Candidate {
        located: source.path.clone(),
        source: source.clone(),
    }) else {
        panic!("duplicate")
    };
    let (tx, rx) = mpsc::channel();
    let tx = Mutex::new(tx);
    let coordinator = Coordinator::new(move || {
        let _ = tx.lock().unwrap().send(());
    });
    let mut revision = 0;
    let mut sharpen = 0.1;
    // Each request sharpens a little differently, so none is served from
    // the cache of finished previews.
    let mut request = |coordinator: &Coordinator| {
        revision += 1;
        sharpen += 0.001;
        let effective = Settings {
            sharpen,
            ..Default::default()
        }
        .resolve(&Registries::BUILTIN)
        .unwrap();
        coordinator.request_preview(PreviewRequest {
            frame: id,
            source: source.clone(),
            revision,
            effective,
            neighbours: Vec::new(),
            presolve: None,
            gpu_timing: false,
        });
        revision
    };
    // When `revision`'s own work starts (its first stage) and when it is
    // shown, from `since`.
    let follow = |revision: u64, since: Instant| {
        let mut started = None;
        loop {
            match coordinator.try_event() {
                Some(Event::Preview(PreviewEvent::Stage { revision: r, .. })) if r == revision => {
                    started.get_or_insert(since.elapsed());
                }
                Some(Event::Preview(PreviewEvent::Ready(image))) if image.revision == revision => {
                    if std::env::var_os("VKRAW_BENCH_TRACE").is_some() {
                        println!("{:?} start {:?}", image.timings.trace, image.start);
                    }
                    return (started.unwrap_or_default(), since.elapsed());
                }
                Some(Event::Preview(PreviewEvent::Failed { message, .. })) => panic!("{message}"),
                Some(_) => {}
                None => {
                    let _ = rx.recv_timeout(Duration::from_millis(1));
                }
            }
        }
    };
    // The first preview decodes and warms the device; the second is an
    // edit of a cached frame, as the ones measured below.
    let first = request(&coordinator);
    follow(first, Instant::now());
    let second = request(&coordinator);
    let (_, alone) = follow(second, Instant::now());
    println!(
        "an edit's preview alone: {:.0} ms",
        alone.as_secs_f64() * 1000.
    );
    for tenth in 1..10 {
        let after = alone * tenth / 10;
        request(&coordinator);
        std::thread::sleep(after);
        let since = Instant::now();
        let edit = request(&coordinator);
        let (started, shown) = follow(edit, since);
        println!(
            "edit {:>4.0} ms into a develop: waits {:>4.0} ms, shown after {:>4.0} ms",
            after.as_secs_f64() * 1000.,
            started.as_secs_f64() * 1000.,
            shown.as_secs_f64() * 1000.
        );
    }
}
