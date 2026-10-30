//! Per-frame method selection by CFA kind: X-Trans frames run an X-Trans
//! algorithm and skip Bayer-only stages; Bayer frames keep their behaviour.
//! Every registered highlight method runs on X-Trans; a test method stands in
//! for a Bayer-only one.
#[path = "../../../tests/support/dng.rs"]
#[allow(dead_code)]
mod dng;
use std::sync::Arc;
use vkraw_core::{
    algorithms,
    backend::{CpuBackend, DemosaicAlgorithm, Descriptor},
    develop::{self, CfaMode, DevelopOptions, DevelopedPixels},
    encoding::ExrSettings,
    highlight,
    image::{BayerPattern, CfaImage, CfaKind, CfaPattern, Interpolation, Plane, RgbImage},
    postfilter::{Filtered, PostFilter},
    raw,
    scheduling::{self, Job, ScheduleOptions},
};

const FUJI: &str = "GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG";

/// A stand-in X-Trans algorithm: the mosaic in all three channels.
struct Mono;
impl DemosaicAlgorithm for Mono {
    fn name(&self) -> &'static str {
        "xtrans-test"
    }
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            halo: None,
            scratch_bytes_per_pixel: 0,
            cfa: CfaKind::XTrans,
            device: None,
            downsample: 1,
            linear: false,
        }
    }
    fn run_cpu(&self, input: &CfaImage<Interpolation>) -> anyhow::Result<RgbImage<Interpolation>> {
        let plane = Plane::new(input.size(), input.samples().to_vec())?;
        RgbImage::from_planes([plane.clone(), plane.clone(), plane])
    }
}

/// A highlight method with the default support: Bayer sensors only.
struct BayerOnly;
impl highlight::HighlightReconstruction for BayerOnly {
    fn name(&self) -> &'static str {
        "bayer-only"
    }
}

fn xtrans_dng(dir: &std::path::Path) -> std::path::PathBuf {
    let tile: Vec<u8> = FUJI
        .bytes()
        .map(|b| match b {
            b'R' => 0,
            b'G' => 1,
            _ => 2,
        })
        .collect();
    let path = dir.join("xtrans.DNG");
    std::fs::write(
        &path,
        dng::fixture_with_cfa(13, 11, [0, 0], [12, 10], 6, &tile),
    )
    .unwrap();
    path
}
fn bayer_dng(dir: &std::path::Path) -> std::path::PathBuf {
    let path = dir.join("bayer.DNG");
    std::fs::write(&path, dng::fixture_with_size(13, 11)).unwrap();
    path
}
fn mono() -> DevelopOptions {
    DevelopOptions {
        algorithm: Arc::new(Mono),
        ..Default::default()
    }
}

#[test]
fn xtrans_frames_run_dmod_with_the_configured_post_filter_and_without_diag() {
    let dir = tempfile::tempdir().unwrap();
    let path = xtrans_dng(dir.path());
    let frame = raw::load(&path).unwrap();
    assert!(matches!(frame.mosaic.pattern, CfaPattern::XTrans(_)));
    // The default: DMOD with diag and the default lowpass on Bayer frames; X-Trans
    // frames run DMOD's X-Trans form, which has no settings, with that lowpass.
    let options = DevelopOptions::default();
    assert_eq!(options.algorithm.name(), "dmod");
    assert_eq!(options.algorithm.setting_values(), [1.]);
    let xtrans = options.for_cfa(CfaKind::XTrans).unwrap();
    assert_eq!(xtrans.algorithm.descriptor().cfa, CfaKind::XTrans);
    assert!(xtrans.algorithm.settings().is_empty());
    assert_eq!(xtrans.algorithm.post_filter(), Some(PostFilter::DEFAULT));
    let developed = develop::develop_cpu(frame, &options).unwrap();
    assert_eq!(developed.metadata["algorithm"], "dmod");
    assert_eq!(developed.metadata["algorithm-settings"], "");
    assert_eq!(
        developed.metadata["post-filter"],
        PostFilter::DEFAULT.describe()
    );
    // Any configured algorithm hands its post-filter, or none, to X-Trans DMOD.
    let sharper = PostFilter::new(0.3).unwrap();
    let dwi = Filtered::wrap(
        algorithms::configure(&algorithms::DWI, &[]).unwrap(),
        sharper,
    );
    for (algorithm, expected) in [
        (dwi, Some(sharper)),
        (Arc::new(algorithms::DMOD) as _, None),
    ] {
        let options = DevelopOptions {
            algorithm,
            ..Default::default()
        };
        let xtrans = options.for_cfa(CfaKind::XTrans).unwrap();
        assert_eq!(xtrans.algorithm.name(), "dmod");
        assert_eq!(xtrans.algorithm.post_filter(), expected);
    }
}

#[test]
fn colour_difference_half_size_keeps_half_size_on_xtrans_and_runs_in_the_transfer() {
    // halfcd is Bayer only; its X-Trans frames run half's X-Trans form rather
    // than full-size DMOD, so a batch keeps one output scale. Its colour
    // differences are taken in the interpolation transfer (log by default),
    // whereas half always sees scene-linear samples.
    let with = |algorithm: &'static dyn DemosaicAlgorithm| DevelopOptions {
        algorithm: algorithms::configure(algorithm, &[]).unwrap(),
        ..Default::default()
    };
    let options = with(&algorithms::HALFCD);
    assert_eq!(options.transfer().name(), "log");
    assert_eq!(with(&algorithms::HALF).transfer().name(), "linear");
    let xtrans = options.for_cfa(CfaKind::XTrans).unwrap();
    let d = xtrans.algorithm.descriptor();
    assert_eq!((d.cfa, d.downsample), (CfaKind::XTrans, 2));
    assert_eq!(xtrans.algorithm.name(), "half");
}

#[test]
fn xtrans_frames_run_half_size_when_half_is_configured() {
    let dir = tempfile::tempdir().unwrap();
    let path = xtrans_dng(dir.path());
    let options = DevelopOptions {
        algorithm: algorithms::configure(&algorithms::HALF, &[]).unwrap(),
        ..Default::default()
    };
    let xtrans = options.for_cfa(CfaKind::XTrans).unwrap();
    let d = xtrans.algorithm.descriptor();
    assert_eq!((d.cfa, d.downsample), (CfaKind::XTrans, 2));
    assert_eq!(xtrans.algorithm.name(), "half");
    let frame = raw::load(&path).unwrap();
    let size = frame.mosaic.size();
    let developed = develop::develop_cpu(frame, &options).unwrap();
    assert_eq!(developed.metadata["algorithm"], "half");
    assert_eq!(developed.metadata["output-scale"], "1/2");
    let DevelopedPixels::Rgb(rgb) = developed.pixels else {
        panic!("RGB output")
    };
    assert_eq!(
        (rgb.size().width, rgb.size().height),
        (size.width.div_ceil(2), size.height.div_ceil(2))
    );
    // A configured post-filter follows it on X-Trans frames too.
    let filtered = DevelopOptions {
        algorithm: Filtered::wrap(options.algorithm.clone(), PostFilter::DEFAULT),
        ..options
    };
    let xtrans = filtered.for_cfa(CfaKind::XTrans).unwrap();
    assert_eq!(xtrans.algorithm.name(), "half");
    assert_eq!(xtrans.algorithm.descriptor().cfa, CfaKind::XTrans);
    assert_eq!(xtrans.algorithm.post_filter(), Some(PostFilter::DEFAULT));
    let developed = develop::develop_cpu(raw::load(&path).unwrap(), &filtered).unwrap();
    assert_eq!(
        developed.metadata["post-filter"],
        PostFilter::DEFAULT.describe()
    );
}

#[test]
fn an_xtrans_algorithm_takes_the_post_filter_and_bayer_only_highlights_are_off() {
    let dir = tempfile::tempdir().unwrap();
    let path = xtrans_dng(dir.path());
    let wrapped = Filtered::wrap(Arc::new(Mono), PostFilter::DEFAULT);
    assert_eq!(wrapped.post_filter(), Some(PostFilter::DEFAULT));
    // The default, RHI, runs on X-Trans frames.
    let options = DevelopOptions {
        algorithm: wrapped,
        ..Default::default()
    };
    assert_eq!(options.highlight.name(), "rhi");
    assert!(!options.highlight_unsupported(CfaKind::XTrans));
    let frame = develop::develop_cpu(raw::load(&path).unwrap(), &options).unwrap();
    assert_eq!(frame.metadata["algorithm"], "xtrans-test");
    assert_eq!(frame.metadata["algorithm-settings"], "");
    assert_eq!(
        frame.metadata["post-filter"],
        PostFilter::DEFAULT.describe()
    );
    assert_eq!(frame.metadata["highlight"], "rhi");
    assert_eq!(frame.metadata["highlight-stage"], "linear-xtrans");
    assert!(frame.metadata.contains_key("rhi-threshold"));
    assert!(frame.highlight_time.is_some());
    assert!(frame.warnings.is_empty());
    // A Bayer-only method is turned off and reported.
    let options = DevelopOptions {
        highlight: Arc::new(BayerOnly),
        ..options
    };
    assert!(options.highlight_unsupported(CfaKind::XTrans));
    let frame = develop::develop_cpu(raw::load(&path).unwrap(), &options).unwrap();
    assert_eq!(
        frame.metadata["highlight"],
        "off (bayer-only does not support X-Trans sensors)"
    );
    assert_eq!(frame.highlight_time, None);
    assert_eq!(
        frame.warnings,
        [
            "highlight reconstruction is off for X-Trans frames: bayer-only does not support X-Trans sensors"
        ]
    );
    assert!(matches!(frame.pixels, DevelopedPixels::Rgb(_)));
    // Highlights already off: nothing is substituted or reported.
    let off = DevelopOptions {
        highlight: Arc::new(highlight::OFF),
        ..mono()
    };
    let frame = develop::develop_cpu(raw::load(&path).unwrap(), &off).unwrap();
    assert_eq!(frame.metadata["highlight"], "off");
    assert!(frame.warnings.is_empty());
}

#[test]
fn bayer_frames_keep_their_algorithm_and_refuse_an_xtrans_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = bayer_dng(dir.path());
    let options = DevelopOptions::default();
    assert!(matches!(
        options.for_cfa(CfaKind::Bayer).unwrap(),
        std::borrow::Cow::Borrowed(_)
    ));
    let frame = develop::develop_cpu(raw::load(&path).unwrap(), &options).unwrap();
    assert_eq!(frame.metadata["algorithm"], "dmod");
    assert_eq!(frame.metadata["highlight"], "rhi");
    assert!(frame.warnings.is_empty());
    let error = develop::develop_cpu(raw::load(&path).unwrap(), &mono())
        .err()
        .unwrap();
    assert_eq!(
        format!("{error:#}"),
        "xtrans-test demosaics X-Trans sensors and cannot develop a Bayer frame"
    );
    // A Bayer algorithm cannot be handed an X-Trans mosaic directly.
    let xtrans = raw::load(&xtrans_dng(dir.path())).unwrap();
    let mosaic = vkraw_core::transfer::encode_bayer(xtrans.mosaic, &vkraw_core::transfer::LINEAR);
    use vkraw_core::backend::ComputeBackend;
    assert!(
        CpuBackend
            .demosaic(algorithms::default_bayer().as_ref(), &mosaic)
            .is_err()
    );
}

#[test]
fn xtrans_frames_repair_hot_pixels_with_the_xtrans_form() {
    let dir = tempfile::tempdir().unwrap();
    let path = xtrans_dng(dir.path());
    for cfa in [None, Some(CfaMode::Normalized)] {
        let options = DevelopOptions {
            hot_pixels: Some(Default::default()),
            cfa,
            ..mono()
        };
        let developed = develop::develop_cpu(raw::load(&path).unwrap(), &options).unwrap();
        assert_eq!(
            developed.metadata["hot-pixels"],
            "guided-xtrans; threshold=0.02"
        );
    }
}

#[test]
fn bayer_layout_conformance_is_an_error_on_xtrans_frames() {
    let dir = tempfile::tempdir().unwrap();
    let path = xtrans_dng(dir.path());
    let layout = DevelopOptions {
        cfa: Some(CfaMode::Normalized),
        cfa_layout: Some(BayerPattern::Rggb),
        ..Default::default()
    };
    let error = develop::develop_cpu(raw::load(&path).unwrap(), &layout)
        .err()
        .unwrap();
    assert_eq!(
        format!("{error:#}"),
        "CFA layout conformance needs a Bayer sensor"
    );
}

#[test]
fn xtrans_cfa_exports_record_the_36_letter_pattern() {
    let dir = tempfile::tempdir().unwrap();
    let path = xtrans_dng(dir.path());
    // Hot-pixel repair does not touch a raw export.
    let options = DevelopOptions {
        cfa: Some(CfaMode::Raw),
        hot_pixels: Some(Default::default()),
        ..Default::default()
    };
    let raw = raw::load_with(&path, raw::Normalize::RawCodes).unwrap();
    let pattern = raw.mosaic.pattern;
    let frame = develop::develop_cpu(raw, &options).unwrap();
    let DevelopedPixels::Cfa {
        pattern: exported, ..
    } = frame.pixels
    else {
        panic!("expected a CFA export")
    };
    assert_eq!(exported, pattern);
    let name = &frame.metadata["cfa-pattern"];
    assert_eq!(name.len(), 36);
    assert_eq!(*name, pattern.shifted(frame.crop.x, frame.crop.y).name());
}

#[test]
fn the_scheduler_plans_and_develops_xtrans_frames_with_their_algorithm() {
    let dir = tempfile::tempdir().unwrap();
    let jobs = [
        Job {
            input: xtrans_dng(dir.path()).into(),
            output: dir.path().join("xtrans.exr"),
        },
        Job {
            input: bayer_dng(dir.path()).into(),
            output: dir.path().join("bayer.exr"),
        },
    ];
    // DMOD on the Bayer frame and its X-Trans form on the X-Trans frame.
    let report = scheduling::run(
        &jobs,
        &DevelopOptions::default(),
        &ExrSettings::default(),
        &ScheduleOptions::default(),
        &CpuBackend,
    )
    .unwrap();
    for frame in &report.frames {
        assert!(
            frame.result.is_ok(),
            "{:#}",
            frame.result.as_ref().err().unwrap()
        );
    }
    // An explicitly chosen X-Trans algorithm develops the X-Trans frame.
    std::fs::remove_file(&jobs[0].output).unwrap();
    let report = scheduling::run(
        &jobs[..1],
        &mono(),
        &ExrSettings::default(),
        &ScheduleOptions::default(),
        &CpuBackend,
    )
    .unwrap();
    let timings = report.frames[0].result.as_ref().unwrap();
    assert!(timings.warnings.is_empty());
    let decoded = exr::prelude::read_first_flat_layer_from_file(&jobs[0].output).unwrap();
    let attribute =
        |key: &str| decoded.layer_data.attributes.other[&exr::prelude::Text::from(key)].clone();
    let text =
        |value: &str| exr::meta::attribute::AttributeValue::Text(exr::prelude::Text::from(value));
    assert_eq!(attribute("vkraw/algorithm"), text("xtrans-test"));
    assert_eq!(attribute("vkraw/highlight"), text("rhi"));
    assert_eq!(attribute("vkraw/highlight-stage"), text("linear-xtrans"));
}

/// Previews warn when an X-Trans frame develops with another algorithm than
/// the configured one; exports fall back silently.
#[test]
fn only_previews_warn_when_xtrans_frames_fall_back() {
    use std::sync::atomic::AtomicBool;
    let dir = tempfile::tempdir().unwrap();
    let xtrans = xtrans_dng(dir.path());
    let bayer = bayer_dng(dir.path());
    let dwi = DevelopOptions {
        algorithm: algorithms::configure(&algorithms::DWI, &[]).unwrap(),
        ..Default::default()
    };
    let half = DevelopOptions {
        algorithm: algorithms::configure(&algorithms::HALF, &[]).unwrap(),
        ..Default::default()
    };
    let schedule = ScheduleOptions::default();
    let shared = scheduling::SharedResources::new(&schedule).unwrap();
    let preview = |input: &std::path::Path, options: &DevelopOptions| {
        scheduling::develop_preview(
            &input.into(),
            options,
            &ExrSettings::default(),
            &schedule,
            &CpuBackend,
            &shared,
            &Arc::new(AtomicBool::new(false)),
            None,
            |_| Ok(((), 0)),
            |_| {},
        )
        .unwrap()
        .warnings
    };
    assert_eq!(
        preview(&xtrans, &dwi),
        ["X-Trans sensor: DWI has no X-Trans form; developed with DMOD"]
    );
    // DMOD and half size have X-Trans forms; Bayer frames run DWI itself.
    assert!(preview(&xtrans, &DevelopOptions::default()).is_empty());
    assert!(preview(&xtrans, &half).is_empty());
    assert!(preview(&xtrans, &mono()).is_empty());
    assert!(preview(&bayer, &dwi).is_empty());
    let job = Job {
        input: xtrans.into(),
        output: dir.path().join("xtrans.exr"),
    };
    let report = scheduling::run(
        &[job],
        &dwi,
        &ExrSettings::default(),
        &schedule,
        &CpuBackend,
    )
    .unwrap();
    assert!(
        report.frames[0]
            .result
            .as_ref()
            .unwrap()
            .warnings
            .is_empty()
    );
}
