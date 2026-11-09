//! Previews that start from cached frames develop exactly what a preview from
//! the file develops, and the cache gives way to other work's memory.
#[path = "../../../tests/support/dng.rs"]
#[allow(dead_code)]
mod dng;
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    path::Path,
    sync::{Arc, atomic::AtomicBool},
};
use vkraw_core::{
    algorithms,
    backend::CpuBackend,
    color::{camera::WhiteBalance, gamut::Gamut},
    develop::{DevelopOptions, DevelopedFrame, DevelopedPixels},
    encoding::{ExrSampleType, ExrSettings},
    highlight, hot_pixels,
    image::{OrientOptions, Size},
    memory::MemoryPolicy,
    postfilter::{Filtered, PostFilter},
    scheduling::{self, Boundary, CacheUse, Job, ScheduleOptions, SharedResources, StageKeys},
    source::FrameSource,
};

fn schedule(limit: usize) -> ScheduleOptions {
    ScheduleOptions {
        memory_limit: limit,
        memory_policy: MemoryPolicy::Fixed(limit),
        max_inflight: 2,
        threads: 2,
        ..Default::default()
    }
}

/// The settings a test varies, grouped by the stage each feeds.
#[derive(Clone)]
struct Edit {
    ignore_orientation: bool,
    hot_pixel_threshold: f32,
    highlight: &'static str,
    neutralize: f64,
    gains: [f64; 3],
    algorithm: &'static str,
    sharpen: Option<f32>,
    gamut: Option<&'static str>,
}
impl Edit {
    fn method(&self) -> highlight::Method {
        let method = highlight::lookup(self.highlight).unwrap();
        let mut values = method.setting_values();
        if let Some(i) = method.settings().iter().position(|s| s.id == "neutralize") {
            values[i] = self.neutralize;
        }
        method.configure(&values).unwrap()
    }
    fn options(&self) -> DevelopOptions {
        let algorithm = algorithms::lookup(self.algorithm).unwrap();
        let configured = algorithms::configure(algorithm, &algorithm.setting_values()).unwrap();
        DevelopOptions {
            orient: OrientOptions {
                ignore_metadata: self.ignore_orientation,
            },
            hot_pixels: Some(hot_pixels::Settings {
                threshold: self.hot_pixel_threshold,
                color_difference: true,
            }),
            highlight: self.method(),
            white_balance: WhiteBalance::Gains(self.gains),
            algorithm: match self.sharpen {
                Some(sharpen) => Filtered::wrap(configured, PostFilter { sharpen }),
                None => configured,
            },
            gamut: self.gamut.map(|g| Gamut::builtin(g).unwrap()),
            ..Default::default()
        }
    }
    /// Cumulative keys, as the application derives them from its settings.
    fn keys(&self) -> StageKeys {
        let hash = |v: &dyn Fn(&mut DefaultHasher)| {
            let mut h = DefaultHasher::new();
            v(&mut h);
            h.finish()
        };
        let decode = |h: &mut DefaultHasher| self.ignore_orientation.hash(h);
        let sensor = |h: &mut DefaultHasher| {
            decode(h);
            self.hot_pixel_threshold.to_bits().hash(h);
        };
        let reads_gains = self.method().uses_white_balance();
        let solved = |h: &mut DefaultHasher| {
            sensor(h);
            self.highlight.hash(h);
        };
        let highlighted = |h: &mut DefaultHasher| {
            solved(h);
            self.neutralize.to_bits().hash(h);
            if reads_gains {
                self.gains.map(f64::to_bits).hash(h);
            }
        };
        let demosaiced = |h: &mut DefaultHasher| {
            highlighted(h);
            self.algorithm.hash(h);
        };
        StageKeys {
            decoded: hash(&decode),
            sensor: hash(&sensor),
            solved: hash(&solved),
            highlighted: hash(&highlighted),
            demosaiced: hash(&demosaiced),
            developed: hash(&|h| {
                demosaiced(h);
                self.sharpen.map(f32::to_bits).hash(h);
                self.gains.map(f64::to_bits).hash(h);
                self.gamut.hash(h);
            }),
        }
    }
}
impl Default for Edit {
    fn default() -> Self {
        Self {
            ignore_orientation: false,
            hot_pixel_threshold: 0.02,
            highlight: "rhi",
            neutralize: 0.,
            gains: [2., 1., 1.5],
            algorithm: "dmod",
            sharpen: Some(0.15),
            gamut: None,
        }
    }
}

/// Output samples' bits and metadata.
type Output = (Vec<u32>, Vec<(String, String)>);

fn output(frame: &DevelopedFrame) -> Output {
    let DevelopedPixels::Rgb(rgb) = &frame.pixels else {
        panic!("expected float RGB");
    };
    let bits = rgb
        .planes()
        .iter()
        .flat_map(|p| p.data().iter().map(|v| v.to_bits()))
        .collect();
    let mut metadata: Vec<_> = frame.metadata.clone().into_iter().collect();
    metadata.sort();
    (bits, metadata)
}

fn preview(
    input: &Path,
    edit: &Edit,
    shared: &SharedResources,
    cache: Option<CacheUse>,
) -> (Output, Option<Boundary>) {
    let schedule = schedule(1 << 30);
    let preview = scheduling::develop_preview(
        &input.into(),
        &edit.options(),
        &ExrSettings::default(),
        &schedule,
        &CpuBackend,
        shared,
        &Arc::new(AtomicBool::new(false)),
        cache.as_ref(),
        |frame| Ok((output(&frame), 0)),
        |_| {},
    )
    .unwrap();
    (preview.value, preview.start)
}

fn fixture(dir: &Path, name: &str, size: u32) -> std::path::PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, dng::fixture_with_size(size, size * 3 / 4)).unwrap();
    path
}

/// A sequence of edits, each at one stage, develops identically from the
/// cache and from the file, and starts at the deepest valid boundary.
#[test]
fn cached_previews_equal_uncached_ones_for_edits_at_every_stage() {
    let d = tempfile::tempdir().unwrap();
    let input = fixture(d.path(), "frame.dng", 64);
    let shared = SharedResources::new(&schedule(1 << 30)).unwrap();
    let base = Edit::default();
    let dwi = Edit {
        algorithm: "dwi",
        ..base.clone()
    };
    let unfiltered = Edit {
        sharpen: None,
        ..dwi.clone()
    };
    let sharper = Edit {
        sharpen: Some(0.3),
        ..dwi.clone()
    };
    let gamut = Edit {
        gamut: Some("rec2020"),
        ..sharper.clone()
    };
    let balanced = Edit {
        gains: [1.5, 1., 2.],
        ..gamut.clone()
    };
    let neutralized = Edit {
        neutralize: 0.7,
        ..balanced.clone()
    };
    let neutral_balance = Edit {
        gains: [1.8, 1., 1.9],
        ..neutralized.clone()
    };
    let gainmatch = Edit {
        highlight: "gainmatch",
        neutralize: 0.,
        ..neutral_balance.clone()
    };
    let gainmatch_balance = Edit {
        gains: [1.2, 1., 2.2],
        ..gainmatch.clone()
    };
    let steps: Vec<(&str, Edit, Option<Boundary>)> = vec![
        ("first view", base.clone(), None),
        ("demosaic edit", dwi, Some(Boundary::Highlighted)),
        ("lowpass off", unfiltered, Some(Boundary::Demosaiced)),
        ("sharpen", sharper, Some(Boundary::Demosaiced)),
        ("gamut edit", gamut, Some(Boundary::Demosaiced)),
        ("white balance edit", balanced, Some(Boundary::Demosaiced)),
        ("neutralize on", neutralized, Some(Boundary::Solved)),
        (
            "white balance under neutralize",
            neutral_balance,
            Some(Boundary::Solved),
        ),
        (
            "highlight method",
            gainmatch.clone(),
            Some(Boundary::Sensor),
        ),
        (
            "white balance under gainmatch",
            gainmatch_balance.clone(),
            Some(Boundary::Sensor),
        ),
        (
            "demosaic under gainmatch",
            Edit {
                algorithm: "ri",
                ..gainmatch_balance.clone()
            },
            Some(Boundary::Highlighted),
        ),
        (
            "hot pixel edit",
            Edit {
                hot_pixel_threshold: 0.001,
                ..base.clone()
            },
            Some(Boundary::Decoded),
        ),
        (
            "orientation edit decodes again",
            Edit {
                ignore_orientation: true,
                ..base.clone()
            },
            None,
        ),
        (
            "and its demosaic input",
            Edit {
                ignore_orientation: true,
                algorithm: "dwi",
                ..base.clone()
            },
            Some(Boundary::Highlighted),
        ),
    ];
    let mut previous: Option<Output> = None;
    for (name, edit, start) in steps {
        let cache = CacheUse {
            keys: edit.keys(),
            retain: true,
        };
        let (cached, started) = preview(&input, &edit, &shared, Some(cache));
        let fresh = SharedResources::new(&schedule(1 << 30)).unwrap();
        let (uncached, from_file) = preview(&input, &edit, &fresh, None);
        assert_eq!(from_file, None);
        assert_eq!(started, start, "{name}: start");
        assert!(cached.0 == uncached.0, "{name}: pixels differ");
        assert_eq!(cached.1, uncached.1, "{name}: metadata");
        // Every edit changes the pixels, so a stale frame would show.
        if let Some(previous) = &previous {
            assert!(previous.0 != uncached.0, "{name}: the edit changes nothing");
        }
        previous = Some(uncached);
    }
    assert!(shared.preview_cache_bytes() > 0);
    // Nothing but the cache stays charged.
    assert_eq!(shared.reserved_bytes(), shared.preview_cache_bytes());
}

/// A file that changes on disk is decoded again, whatever the keys say.
#[test]
fn a_changed_file_is_decoded_again() {
    let d = tempfile::tempdir().unwrap();
    let input = fixture(d.path(), "frame.dng", 64);
    let shared = SharedResources::new(&schedule(1 << 30)).unwrap();
    let edit = Edit::default();
    let cache = || {
        Some(CacheUse {
            keys: edit.keys(),
            retain: true,
        })
    };
    assert_eq!(preview(&input, &edit, &shared, cache()).1, None);
    assert_eq!(
        preview(&input, &edit, &shared, cache()).1,
        Some(Boundary::Demosaiced)
    );
    std::fs::write(&input, dng::fixture_with_size(80, 60)).unwrap();
    let (cached, start) = preview(&input, &edit, &shared, cache());
    assert_eq!(start, None);
    let fresh = SharedResources::new(&schedule(1 << 30)).unwrap();
    assert!(cached.0 == preview(&input, &edit, &fresh, None).0.0);
}

/// A prefetched neighbour's first preview starts from its decoded frame;
/// images outside the focus are dropped.
#[test]
fn prefetched_neighbours_start_decoded_and_leave_with_the_focus() {
    let d = tempfile::tempdir().unwrap();
    let a = fixture(d.path(), "a.dng", 64);
    let b = fixture(d.path(), "b.dng", 64);
    let shared = SharedResources::new(&schedule(1 << 30)).unwrap();
    let edit = Edit::default();
    let keys = edit.keys();
    let cache = Some(CacheUse { keys, retain: true });
    let cancel = Arc::new(AtomicBool::new(false));
    preview(&a, &edit, &shared, cache);
    let (a_source, b_source) = (FrameSource::still(&a), FrameSource::still(&b));
    shared.preview_cache_focus(&a_source, std::slice::from_ref(&b_source), keys.developed);
    let options = edit.options();
    assert!(
        scheduling::prefetch_preview(&b_source, &options, &shared, &cancel, keys.decoded).unwrap()
    );
    // Already cached.
    assert!(
        !scheduling::prefetch_preview(&b_source, &options, &shared, &cancel, keys.decoded).unwrap()
    );
    let with_b = shared.preview_cache_bytes();
    shared.preview_cache_focus(&b_source, std::slice::from_ref(&a_source), keys.developed);
    let (cached, start) = preview(&b, &edit, &shared, cache);
    assert_eq!(start, Some(Boundary::Decoded));
    let fresh = SharedResources::new(&schedule(1 << 30)).unwrap();
    assert!(cached.0 == preview(&b, &edit, &fresh, None).0.0);
    // `a`, now a neighbour, keeps only its decoded frame; a distant focus
    // drops everything.
    assert!(shared.preview_cache_bytes() <= with_b + with_b / 2);
    let c = FrameSource::still(d.path().join("c.dng"));
    shared.preview_cache_focus(&c, &[], keys.developed);
    assert_eq!(shared.preview_cache_bytes(), 0);
    assert_eq!(shared.reserved_bytes(), 0);
}

/// A prefetched neighbour develops exactly what a preview develops, and its
/// charge follows it from the cache to the viewer.
#[test]
fn a_developed_neighbour_equals_a_preview_and_moves_its_charge() {
    let d = tempfile::tempdir().unwrap();
    let a = fixture(d.path(), "a.dng", 64);
    let source = FrameSource::still(&a);
    let shared = SharedResources::new(&schedule(1 << 30)).unwrap();
    let edit = Edit::default();
    let keys = edit.keys();
    let key = scheduling::backend_keys(keys, &CpuBackend).developed;
    let identity = vkraw_core::source::identity(&source).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let options = edit.options();
    assert!(
        scheduling::prefetch_preview(&source, &options, &shared, &cancel, keys.decoded).unwrap()
    );
    let developed = scheduling::prefetch_develop(
        vkraw_core::backend::Output::Float,
        &source,
        &options,
        &ExrSettings::default(),
        &schedule(1 << 30),
        &CpuBackend,
        &shared,
        &cancel,
        keys,
        |frame| Ok((output(&frame), 4096)),
    )
    .unwrap();
    assert_eq!(developed.start, Some(Boundary::Decoded));
    let fresh = SharedResources::new(&schedule(1 << 30)).unwrap();
    assert!(developed.value == preview(&a, &edit, &fresh, None).0);
    drop(developed.retention);
    let anchor = shared.preview_cache_bytes();
    assert!(shared.keep_developed(&source, identity, key, Arc::new(7_u32), 4096));
    assert_eq!(shared.preview_cache_bytes(), anchor + 4096);
    assert!(shared.has_developed(&source, identity, key));
    assert!(
        shared
            .take_developed::<u32>(&source, identity, key ^ 1)
            .is_none()
    );
    let reserved = shared.reserved_bytes();
    let (value, retention) = shared
        .take_developed::<u32>(&source, identity, key)
        .unwrap();
    assert_eq!(*value, 7);
    assert_eq!(shared.preview_cache_bytes(), anchor);
    assert_eq!(shared.reserved_bytes(), reserved);
    drop(retention);
    assert_eq!(shared.reserved_bytes(), reserved - 4096);
}

/// A change of settings or of the file leaves a finished preview unserved.
#[test]
fn a_developed_neighbour_leaves_with_its_settings_or_file() {
    let d = tempfile::tempdir().unwrap();
    let a = fixture(d.path(), "a.dng", 64);
    let source = FrameSource::still(&a);
    let shared = SharedResources::new(&schedule(1 << 30)).unwrap();
    let identity = vkraw_core::source::identity(&source).unwrap();
    let viewed = FrameSource::still(d.path().join("b.dng"));
    let keep = || shared.keep_developed(&source, identity, 1, Arc::new(7_u32), 4096);
    assert!(keep());
    // The focus keeps it for the same key and drops it for another.
    shared.preview_cache_focus(&viewed, std::slice::from_ref(&source), 1);
    assert_eq!(shared.preview_cache_bytes(), 4096);
    shared.preview_cache_focus(&viewed, std::slice::from_ref(&source), 2);
    assert_eq!(shared.preview_cache_bytes(), 0);
    assert!(keep());
    let moved = (identity.0 + 1, identity.1);
    assert!(shared.take_developed::<u32>(&source, moved, 1).is_none());
    assert_eq!(shared.preview_cache_bytes(), 0);
    assert_eq!(shared.reserved_bytes(), 0);
}

/// A prefetch takes free room or nothing: it evicts no cached frame.
#[test]
fn a_prefetch_that_does_not_fit_is_refused_and_evicts_nothing() {
    let d = tempfile::tempdir().unwrap();
    let a = fixture(d.path(), "a.dng", 64);
    let b = fixture(d.path(), "b.dng", 64);
    let edit = Edit::default();
    let keys = edit.keys();
    let options = edit.options();
    let (a_source, b_source) = (FrameSource::still(&a), FrameSource::still(&b));
    let cancel = Arc::new(AtomicBool::new(false));
    let limit = 1 << 30;
    let shared = SharedResources::new(&schedule(limit)).unwrap();
    scheduling::prefetch_preview(&a_source, &options, &shared, &cancel, keys.decoded).unwrap();
    scheduling::prefetch_preview(&b_source, &options, &shared, &cancel, keys.decoded).unwrap();
    let cached = shared.preview_cache_bytes();
    assert!(cached > 0);
    // Room for the cached frames alone.
    let schedule = schedule(cached + 1024);
    shared.reconfigure(&schedule).unwrap();
    let refused = scheduling::prefetch_develop(
        vkraw_core::backend::Output::Float,
        &b_source,
        &options,
        &ExrSettings::default(),
        &schedule,
        &CpuBackend,
        &shared,
        &cancel,
        keys,
        |frame| Ok((output(&frame), 0)),
    );
    assert!(refused.is_err());
    assert_eq!(shared.preview_cache_bytes(), cached);
}

/// Cached frames give way to an export's admission instead of blocking it.
#[test]
fn cached_frames_are_evicted_for_an_export() {
    let d = tempfile::tempdir().unwrap();
    let size = Size::new(1024, 768).unwrap();
    let files: Vec<_> = (0..4)
        .map(|i| fixture(d.path(), &format!("f{i}.dng"), 1024))
        .collect();
    let options = DevelopOptions {
        hot_pixels: None,
        highlight: Arc::new(highlight::OFF),
        ..Default::default()
    };
    let file_bytes = std::fs::metadata(&files[0]).unwrap().len() as usize;
    let settings = ExrSettings {
        sample_type: ExrSampleType::Half,
        parallel_blocks: Some(1),
        ..Default::default()
    };
    let export = scheduling::estimate(size, file_bytes, &options, &settings, &CpuBackend).unwrap();
    let entry = size.pixels() * 4;
    let limit = export + 2 * entry;
    let shared = SharedResources::new(&schedule(limit)).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let sources: Vec<_> = files.iter().map(FrameSource::still).collect();
    shared.preview_cache_focus(&sources[0], &sources, 0);
    let mut cached = 0;
    for source in &sources {
        cached += usize::from(
            scheduling::prefetch_preview(source, &options, &shared, &cancel, 1).unwrap(),
        );
    }
    assert!(cached >= 3, "{cached} frames cached under {limit}");
    assert!(limit - shared.reserved_bytes() < export);
    let jobs = vec![Job {
        input: sources[0].clone(),
        output: d.path().join("out.exr"),
    }];
    let report = scheduling::run_with_events(
        &jobs,
        &options,
        &settings,
        &schedule(limit),
        &CpuBackend,
        Some(&shared),
        |_| {},
    )
    .unwrap();
    assert!(
        report.frames[0].result.is_ok(),
        "{:?}",
        report.frames[0].result
    );
    assert!(shared.preview_cache_bytes() <= limit - export);
}

/// A preview's steps: from the file every step runs; from a cached boundary
/// the steps up to it are marked cached, with the time they took, and leave
/// the sum, which stays within the frame's total.
#[test]
fn a_preview_from_a_cached_boundary_marks_the_steps_before_it_cached() {
    use vkraw_core::trace::{Ran, Trace};
    let d = tempfile::tempdir().unwrap();
    let input = fixture(d.path(), "frame.dng", 64);
    let shared = SharedResources::new(&schedule(1 << 30)).unwrap();
    let trace = |edit: &Edit| -> (Trace, Option<Boundary>) {
        let preview = scheduling::develop_preview(
            &input.as_path().into(),
            &edit.options(),
            &ExrSettings::default(),
            &schedule(1 << 30),
            &CpuBackend,
            &shared,
            &Arc::new(AtomicBool::new(false)),
            Some(&CacheUse {
                keys: edit.keys(),
                retain: true,
            }),
            |_| Ok(((), 0)),
            |_| {},
        )
        .unwrap();
        let t = &preview.timings;
        let total = t.decode + t.demosaic + t.color + t.highlight.unwrap_or_default();
        assert!(t.trace.time() <= total, "{:#?} {total:?}", t.trace);
        (preview.timings.trace, preview.start)
    };
    let steps = |trace: &Trace| -> Vec<(&str, Ran)> {
        trace.steps.iter().map(|s| (s.name, s.ran)).collect()
    };
    let base = Edit::default();
    let (first, start) = trace(&base);
    assert_eq!(start, None);
    assert_eq!(
        steps(&first),
        [
            ("decode", Ran::Cpu),
            ("hot pixels", Ran::Cpu),
            ("clip estimate", Ran::Cpu),
            ("highlight solve", Ran::Cpu),
            ("highlight finish", Ran::Cpu),
            ("demosaic", Ran::Cpu),
            ("colour", Ran::Cpu),
        ]
    );
    let dwi = Edit {
        algorithm: "dwi",
        ..base
    };
    let (resumed, start) = trace(&dwi);
    assert_eq!(start, Some(Boundary::Highlighted));
    assert_eq!(
        steps(&resumed),
        [
            ("decode", Ran::Cached),
            ("hot pixels", Ran::Cached),
            ("clip estimate", Ran::Cached),
            ("highlight solve", Ran::Cached),
            ("highlight finish", Ran::Cached),
            ("demosaic", Ran::Cpu),
            ("colour", Ran::Cpu),
        ]
    );
    // Cached steps keep the time they took.
    assert_eq!(resumed.steps[0].time, first.steps[0].time);
    let (sharper, start) = trace(&Edit {
        sharpen: Some(0.3),
        ..dwi
    });
    assert_eq!(start, Some(Boundary::Demosaiced));
    assert_eq!(
        steps(&sharper)[5..],
        [
            ("demosaic", Ran::Cached),
            ("post-filter", Ran::Cpu),
            ("colour", Ran::Cpu)
        ]
    );
}
