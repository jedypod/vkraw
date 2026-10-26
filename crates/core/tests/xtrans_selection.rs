//! Per-frame method selection by CFA kind: X-Trans frames run an X-Trans
//! algorithm and skip Bayer-only stages; Bayer frames keep their behaviour.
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
fn xtrans_frames_need_a_registered_xtrans_algorithm_by_default() {
    let message = format!(
        "{:#}",
        algorithms::default_for(CfaKind::XTrans).err().unwrap()
    );
    assert_eq!(message, "no X-Trans demosaic algorithm is registered");
    assert_eq!(
        algorithms::default_for(CfaKind::Bayer).unwrap().name(),
        "dmod"
    );
    let dir = tempfile::tempdir().unwrap();
    let frame = raw::load(&xtrans_dng(dir.path())).unwrap();
    assert!(matches!(frame.mosaic.pattern, CfaPattern::XTrans(_)));
    let error = develop::develop_cpu(frame, &DevelopOptions::default())
        .err()
        .unwrap();
    assert!(
        format!("{error:#}").contains("no X-Trans demosaic algorithm is registered"),
        "{error:#}"
    );
}

#[test]
fn an_xtrans_algorithm_runs_unfiltered_with_bayer_highlights_off() {
    let dir = tempfile::tempdir().unwrap();
    let path = xtrans_dng(dir.path());
    // The post-filter never wraps an X-Trans algorithm.
    let wrapped = Filtered::wrap(Arc::new(Mono), PostFilter::DEFAULT);
    assert!(wrapped.post_filter().is_none());
    let options = DevelopOptions {
        algorithm: wrapped,
        ..Default::default()
    };
    assert_eq!(options.highlight.name(), "rhi");
    let frame = develop::develop_cpu(raw::load(&path).unwrap(), &options).unwrap();
    assert_eq!(frame.metadata["algorithm"], "xtrans-test");
    assert_eq!(frame.metadata["algorithm-settings"], "");
    assert_eq!(frame.metadata["post-filter"], "off");
    assert_eq!(
        frame.metadata["highlight"],
        "off (rhi needs a Bayer sensor)"
    );
    assert!(!frame.metadata.contains_key("highlight-edge-floor"));
    assert_eq!(frame.highlight_time, None);
    assert_eq!(
        frame.warnings,
        ["highlight reconstruction is off for X-Trans frames: rhi needs a Bayer sensor"]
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
fn bayer_only_stages_are_errors_on_xtrans_frames() {
    let dir = tempfile::tempdir().unwrap();
    let path = xtrans_dng(dir.path());
    let hot = DevelopOptions {
        hot_pixels: Some(Default::default()),
        ..mono()
    };
    let error = develop::develop_cpu(raw::load(&path).unwrap(), &hot)
        .err()
        .unwrap();
    assert!(
        format!("{error:#}").contains("hot pixel repair needs a Bayer sensor"),
        "{error:#}"
    );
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
    // Hot-pixel repair does not touch a raw export, so it is no error there.
    let options = DevelopOptions {
        cfa: Some(CfaMode::Raw),
        hot_pixels: Some(Default::default()),
        ..Default::default()
    };
    let raw = raw::load_with(&path, false).unwrap();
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
            input: xtrans_dng(dir.path()),
            output: dir.path().join("xtrans.exr"),
        },
        Job {
            input: bayer_dng(dir.path()),
            output: dir.path().join("bayer.exr"),
        },
    ];
    // DMOD on the Bayer frame; the X-Trans frame substitutes its default,
    // which is not registered yet.
    let report = scheduling::run(
        &jobs,
        &DevelopOptions::default(),
        &ExrSettings::default(),
        &ScheduleOptions::default(),
        &CpuBackend,
    )
    .unwrap();
    let error = report.frames[0].result.as_ref().err().unwrap();
    assert!(
        format!("{error:#}").contains("no X-Trans demosaic algorithm is registered"),
        "{error:#}"
    );
    assert!(report.frames[1].result.is_ok());
    // An explicitly chosen X-Trans algorithm develops the X-Trans frame.
    let report = scheduling::run(
        &jobs[..1],
        &mono(),
        &ExrSettings::default(),
        &ScheduleOptions::default(),
        &CpuBackend,
    )
    .unwrap();
    let timings = report.frames[0].result.as_ref().unwrap();
    assert_eq!(timings.warnings.len(), 1);
    let decoded = exr::prelude::read_first_flat_layer_from_file(&jobs[0].output).unwrap();
    let attribute =
        |key: &str| decoded.layer_data.attributes.other[&exr::prelude::Text::from(key)].clone();
    let text =
        |value: &str| exr::meta::attribute::AttributeValue::Text(exr::prelude::Text::from(value));
    assert_eq!(attribute("vkraw/algorithm"), text("xtrans-test"));
    assert_eq!(
        attribute("vkraw/highlight"),
        text("off (rhi needs a Bayer sensor)")
    );
}
