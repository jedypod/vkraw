//! Clip frames decoded and developed on the GPU in one go: a batch develop
//! of a Blackmagic RAW clip with no host stage on its RGB defers the decode
//! to the Vulkan and auto backends, which equal the CPU develop within the
//! GPU's division rounding (and, with the default post-filter, the rounding
//! of its log2/exp2 transfer), with the CPU's metadata but for the backend
//! and "(GPU)". Every test skips without `BRAW_FIXTURES`.
#[path = "../../../tests/support/braw.rs"]
mod braw;
use braw::{fixture, fixtures, write_clip};
use std::path::Path;
use vkraw_core::{
    backend::{ComputeBackend, CpuBackend},
    develop::{self, DevelopOptions, DevelopedFrame, DevelopedPixels},
    encoding::ExrSampleType,
    raw::{DecodeRequest, Decoded, Level, Samples},
    source::{self, FrameSource},
    trace::Route,
};
use vkraw_vulkan::{AutoBackend, VulkanBackend};

fn gpu() -> Option<VulkanBackend> {
    match VulkanBackend::new() {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            None
        }
    }
}

/// The default options with highlights off, so the RGB defers; with the
/// default post-filter or, `filtered` false, without it.
fn options(samples: Samples, filtered: bool) -> DevelopOptions {
    let defaults = DevelopOptions::default();
    let algorithm = match filtered {
        true => defaults.algorithm.clone(),
        false => defaults.algorithm.unfiltered().unwrap().clone(),
    };
    DevelopOptions {
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        samples,
        algorithm,
        ..defaults
    }
}

/// Frame 0 of `path` developed as a batch develops it on `backend`.
fn develop_on(
    path: &Path,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    sample_type: ExrSampleType,
) -> DevelopedFrame {
    let source = FrameSource::clip_frame(path, 0);
    let request = DecodeRequest::for_options(options);
    let mut route = Route::default();
    match source::decode_deferred(&source, request, backend, &mut route).unwrap() {
        Decoded::Deferred(frame) => {
            develop::develop_deferred(frame, options, backend, sample_type.into()).unwrap()
        }
        Decoded::Rgb(rgb) => develop::develop_rgb(rgb, options, backend).unwrap(),
        Decoded::Cfa(_) => panic!("a Blackmagic RAW frame is RGB"),
    }
}

fn values(frame: &DevelopedFrame) -> Vec<f32> {
    match &frame.pixels {
        DevelopedPixels::Rgb(rgb) => rgb
            .planes()
            .iter()
            .flat_map(|p| p.data().to_vec())
            .collect(),
        DevelopedPixels::RgbHalf(half) => half
            .planes()
            .iter()
            .flat_map(|p| p.iter().map(|&h| f16_value(h)))
            .collect(),
        _ => panic!("RGB output"),
    }
}
fn f16_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1. } else { 1. };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    sign * match exponent {
        0 => mantissa * 2f32.powi(-24),
        31 => f32::INFINITY,
        e => (1. + mantissa / 1024.) * 2f32.powi(e - 15),
    }
}

#[test]
fn deferred_frames_develop_on_the_gpu_as_on_the_cpu() {
    let (Some(gpu), Some(dir)) = (
        gpu(),
        fixtures("deferred_frames_develop_on_the_gpu_as_on_the_cpu"),
    ) else {
        return;
    };
    let auto = AutoBackend::new();
    let temp = tempfile::tempdir().unwrap();
    // classic and banded layouts
    for name in ["pocket4k", "cc6k_c116"] {
        let path = temp.path().join(format!("{name}.braw"));
        write_clip(&dir, &path, fixture(name), 1);
        let cases = std::iter::once(Samples::Mosaic)
            .chain(Level::ALL.map(Samples::Downscaled))
            .flat_map(|s| [(s, ExrSampleType::Float), (s, ExrSampleType::Half)])
            .flat_map(|(s, t)| [(s, t, false), (s, t, true)]);
        for (samples, sample_type, filtered) in cases {
            let options = options(samples, filtered);
            let cpu = develop_on(&path, &options, &CpuBackend, sample_type);
            for backend in [&gpu as &dyn ComputeBackend, &auto] {
                let developed = develop_on(&path, &options, backend, sample_type);
                let (a, b) = (values(&developed), values(&cpu));
                assert_eq!(a.len(), b.len(), "{name}");
                // The filter runs in the log transfer, whose device log2
                // and exp2 are a few ulps off the host's: within 1e-5 of
                // the larger of the value and 1, as the transfer parity
                // tests. Half output stays within one binary16 step.
                let close = |a: f32, b: f32| match (sample_type, filtered) {
                    (ExrSampleType::Float, false) => {
                        (a - b).abs() <= b.abs().max(1. / 16384.) * 1e-6 + 1e-7
                    }
                    (ExrSampleType::Float, true) => (a - b).abs() <= b.abs().max(1.) * 1e-5,
                    (ExrSampleType::Half, _) => {
                        (a - b).abs() <= b.abs().max(1. / 16384.) / 1024. + 1e-7
                    }
                };
                let off = a.iter().zip(&b).filter(|&(&a, &b)| !close(a, b)).count();
                assert_eq!(
                    off,
                    0,
                    "{name} {samples:?} {sample_type:?} filtered {filtered} on {}",
                    backend.name()
                );
                assert_eq!(developed.crop, cpu.crop);
                assert_eq!(developed.warnings, cpu.warnings);
                assert_eq!(
                    developed.metadata["demosaic"],
                    format!("{} (GPU)", cpu.metadata["demosaic"])
                );
                let mut gpu_meta = developed.metadata.clone();
                let mut cpu_meta = cpu.metadata.clone();
                for m in [&mut gpu_meta, &mut cpu_meta] {
                    m.remove("backend");
                    m.remove("demosaic");
                }
                assert_eq!(gpu_meta, cpu_meta, "{name}");
                let decode = developed.trace.step("decode and develop").unwrap();
                assert_eq!(decode.ran, vkraw_core::trace::Ran::Gpu, "{name}");
            }
        }
    }
}
