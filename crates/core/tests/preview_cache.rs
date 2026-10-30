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
    develop::{DevelopOptions, DevelopedPixels},
    encoding::{ExrSampleType, ExrSettings},
    highlight, hot_pixels,
    image::{OrientOptions, Size},
    memory::MemoryPolicy,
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
    gains: [f64; 3],
    algorithm: &'static str,
    gamut: Option<&'static str>,
}
impl Edit {
    fn options(&self) -> DevelopOptions {
        let algorithm = algorithms::lookup(self.algorithm).unwrap();
        DevelopOptions {
            orient: OrientOptions {
                ignore_metadata: self.ignore_orientation,
            },
            hot_pixels: Some(hot_pixels::Settings {
                threshold: self.hot_pixel_threshold,
            }),
            highlight: highlight::lookup(self.highlight).unwrap(),
            white_balance: WhiteBalance::Gains(self.gains),
            algorithm: algorithms::configure(algorithm, &algorithm.setting_values()).unwrap(),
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
        StageKeys {
            decoded: hash(&decode),
            sensor: hash(&sensor),
            highlighted: hash(&|h| {
                sensor(h);
                self.highlight.hash(h);
                self.gains.map(f64::to_bits).hash(h);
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
            gains: [2., 1., 1.5],
            algorithm: "dmod",
            gamut: None,
        }
    }
}

/// Output samples' bits and metadata.
type Output = (Vec<u32>, Vec<(String, String)>);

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
        |frame| {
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
            Ok(((bits, metadata), 0))
        },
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
    let steps: Vec<(&str, Edit, Boundary, Option<Boundary>)> = vec![
        ("first view", base.clone(), Boundary::Highlighted, None),
        (
            "demosaic edit",
            Edit {
                algorithm: "dwi",
                ..base.clone()
            },
            Boundary::Highlighted,
            Some(Boundary::Highlighted),
        ),
        (
            "gamut edit",
            Edit {
                algorithm: "dwi",
                gamut: Some("rec2020"),
                ..base.clone()
            },
            Boundary::Highlighted,
            Some(Boundary::Highlighted),
        ),
        (
            "white balance edit falls back to the anchor",
            Edit {
                gains: [1.5, 1., 2.],
                ..base.clone()
            },
            Boundary::Sensor,
            Some(Boundary::Decoded),
        ),
        (
            "repeated white balance edit",
            Edit {
                gains: [1.8, 1., 1.9],
                ..base.clone()
            },
            Boundary::Sensor,
            Some(Boundary::Sensor),
        ),
        (
            "highlight method edit",
            Edit {
                gains: [1.8, 1., 1.9],
                highlight: "gainmatch",
                ..base.clone()
            },
            Boundary::Sensor,
            Some(Boundary::Sensor),
        ),
        (
            "demosaic edit moves the slot",
            Edit {
                gains: [1.8, 1., 1.9],
                highlight: "gainmatch",
                algorithm: "ri",
                ..base.clone()
            },
            Boundary::Highlighted,
            Some(Boundary::Sensor),
        ),
        (
            "hot pixel edit",
            Edit {
                hot_pixel_threshold: 0.001,
                ..base.clone()
            },
            Boundary::Decoded,
            Some(Boundary::Decoded),
        ),
        (
            "orientation edit decodes again",
            Edit {
                ignore_orientation: true,
                ..base.clone()
            },
            Boundary::Decoded,
            None,
        ),
        (
            "back to the first settings",
            Edit {
                ignore_orientation: true,
                ..base.clone()
            },
            Boundary::Highlighted,
            Some(Boundary::Decoded),
        ),
        (
            "and its demosaic input",
            Edit {
                ignore_orientation: true,
                algorithm: "dwi",
                ..base.clone()
            },
            Boundary::Highlighted,
            Some(Boundary::Highlighted),
        ),
    ];
    let mut previous: Option<Output> = None;
    for (name, edit, keep, start) in steps {
        let cache = CacheUse {
            keys: edit.keys(),
            keep,
        };
        let (cached, started) = preview(&input, &edit, &shared, Some(cache));
        let fresh = SharedResources::new(&schedule(1 << 30)).unwrap();
        let (uncached, from_file) = preview(&input, &edit, &fresh, None);
        assert_eq!(from_file, None);
        assert_eq!(started, start, "{name}: start");
        assert!(cached.0 == uncached.0, "{name}: pixels differ");
        assert_eq!(cached.1, uncached.1, "{name}: metadata");
        // Every edit changes the pixels, so a stale frame would show.
        if let Some(previous) = &previous
            && !name.starts_with("back to")
        {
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
            keep: Boundary::Highlighted,
        })
    };
    assert_eq!(preview(&input, &edit, &shared, cache()).1, None);
    assert_eq!(
        preview(&input, &edit, &shared, cache()).1,
        Some(Boundary::Highlighted)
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
    let cache = Some(CacheUse {
        keys,
        keep: Boundary::Highlighted,
    });
    let cancel = Arc::new(AtomicBool::new(false));
    preview(&a, &edit, &shared, cache);
    let (a_source, b_source) = (FrameSource::still(&a), FrameSource::still(&b));
    shared.preview_cache_focus(&a_source, std::slice::from_ref(&b_source));
    let options = edit.options();
    assert!(
        scheduling::prefetch_preview(&b_source, &options, &shared, &cancel, keys.decoded).unwrap()
    );
    // Already cached.
    assert!(
        !scheduling::prefetch_preview(&b_source, &options, &shared, &cancel, keys.decoded).unwrap()
    );
    let with_b = shared.preview_cache_bytes();
    shared.preview_cache_focus(&b_source, std::slice::from_ref(&a_source));
    let (cached, start) = preview(&b, &edit, &shared, cache);
    assert_eq!(start, Some(Boundary::Decoded));
    let fresh = SharedResources::new(&schedule(1 << 30)).unwrap();
    assert!(cached.0 == preview(&b, &edit, &fresh, None).0.0);
    // `a`, now a neighbour, keeps only its decoded frame; a distant focus
    // drops everything.
    assert!(shared.preview_cache_bytes() <= with_b + with_b / 2);
    let c = FrameSource::still(d.path().join("c.dng"));
    shared.preview_cache_focus(&c, &[]);
    assert_eq!(shared.preview_cache_bytes(), 0);
    assert_eq!(shared.reserved_bytes(), 0);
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
    shared.preview_cache_focus(&sources[0], &sources);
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
