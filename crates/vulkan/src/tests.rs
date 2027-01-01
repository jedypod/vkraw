use super::*;
use crate::auto::fallback_working_bytes;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use vkraw_core::{
    algorithms::{DWI, GDWI, HALF, HALFCD, HALFX, MHC, MLRI, RI},
    develop::DevelopOptions,
    encoding::ExrSettings,
    image::{BayerPattern, CfaKind},
    memory::MemoryPolicy,
    scheduling,
    transfer::{self, DemosaicTransfer, LINEAR, LOG},
};
use vkraw_core::{
    backend::{CpuBackend, Output},
    tiling::MemoryLimitedBackend,
};

/// Every per-algorithm estimate, pinned before the descriptor refactor and
/// moved since by the staged input plane (4 B/px of GPU bytes): halo, then
/// (CPU working, GPU device, GPU frame) bytes for 1x1, 241x233 and
/// 6064x4042 frames.
#[test]
fn per_algorithm_estimates_are_pinned() {
    let sizes = [(1, 1), (241, 233), (6064, 4042)];
    type Bytes = [(usize, usize, usize); 3];
    #[rustfmt::skip]
    let expected: [(&str, usize, Bytes); 6] = [
        ("dmod", 9, [(28, 328, 344), (1572284, 2246408, 3144856), (686299264, 980427808, 1372598816)]),
        ("dwi", 6, [(24, 328, 344), (1347672, 2246408, 3144856), (588256512, 980427808, 1372598816)]),
        ("gdwi", 7, [(24, 328, 344), (1347672, 2246408, 3144856), (588256512, 980427808, 1372598816)]),
        ("mhc", 2, [(16, 328, 344), (898448, 2246408, 3144856), (392171008, 980427808, 1372598816)]),
        ("mlri", 27, [(240, 2464, 2480), (13476720, 8088352, 8986800), (5882565120, 3529541392, 3921712400)]),
        ("ri", 28, [(240, 8600, 8616), (13476720, 7645272, 8543720), (5882565120, 3333462032, 3725633040)]),
    ];
    for (name, halo, bytes) in expected {
        let algorithm = vkraw_core::algorithms::lookup(name).unwrap();
        assert_eq!(algorithm.descriptor().halo, Some(halo), "{name}");
        for ((w, h), (cpu, device, frame)) in sizes.into_iter().zip(bytes) {
            let size = Size::new(w, h).unwrap();
            assert_eq!(
                CpuBackend.working_bytes(size, algorithm).unwrap(),
                cpu,
                "{name}"
            );
            assert_eq!(
                device_working_bytes(size, algorithm).unwrap(),
                device,
                "{name}"
            );
            assert_eq!(
                frame_working_bytes(size, algorithm).unwrap(),
                frame,
                "{name}"
            );
        }
    }
}
/// The device allocates what each algorithm's descriptor declares, and
/// supports exactly the algorithms that declare a device layout.
#[test]
fn device_allocations_match_algorithm_descriptors() {
    let Some(gpu) = test_gpu() else { return };
    let color = PixelColor::new([2., 1., 1.5], vkraw_core::color::matrix::IDENTITY);
    let xtrans = vkraw_core::algorithms::DMODX;
    let algorithms = vkraw_core::algorithms::REGISTRY.iter().copied();
    for algorithm in algorithms.chain([&xtrans as &dyn DemosaicAlgorithm]) {
        assert_eq!(
            gpu.supports(algorithm),
            algorithm.descriptor().device.is_some(),
            "{}",
            algorithm.name()
        );
        if !gpu.supports(algorithm) {
            continue;
        }
        let size = Size::new(241, 233).unwrap();
        let plane = Plane::from_fn(size, |x, y| ((x * 17 + y * 29) % 41) as f32 / 23.);
        let input = match algorithm.descriptor().cfa {
            CfaKind::Bayer => CfaImage::<Linear>::new(plane, BayerPattern::Rggb),
            CfaKind::XTrans => CfaImage::<Linear>::new(
                plane,
                vkraw_core::image::XTransPattern::from_name("GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG")
                    .unwrap(),
            ),
        }
        .unwrap();
        let estimate = device_working_bytes(size, algorithm).unwrap();
        // Half size must see scene-linear samples, as a develop supplies.
        let curve: &dyn DemosaicTransfer = if algorithm.descriptor().linear {
            &LINEAR
        } else {
            &LOG
        };
        for output in [Output::Float, Output::Half] {
            gpu.release_workspace();
            gpu.try_develop(algorithm, &input, curve, &color, output.clone())
                .unwrap()
                .unwrap();
            let held = gpu.lock_state("test");
            let held = held.borrow();
            let allocated = held.arena.free_bytes();
            // Parameter uniforms may exceed the fixed allowance by a few
            // bytes; the half readback is smaller than the float one.
            assert!(
                allocated <= estimate + 128 && allocated * 5 >= estimate * 4,
                "{} {output:?}: allocated {allocated}, descriptor {estimate}",
                algorithm.name()
            );
        }
    }
}
/// An algorithm without a device route runs on the CPU and leaves the
/// GPU enabled for later frames.
#[test]
fn cpu_only_algorithms_do_not_disable_the_gpu() {
    let Some(gpu) = test_gpu() else { return };
    let auto = AutoBackend::with_gpu(Some(gpu));
    let pattern =
        vkraw_core::image::XTransPattern::from_name("GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG")
            .unwrap();
    let input = CfaImage::<Interpolation>::new(
        Plane::from_fn(Size::new(9, 7).unwrap(), |x, y| (x + y) as f32 / 16.),
        pattern,
    )
    .unwrap();
    assert!(!auto.supports_transfer(&HALFX, &LINEAR));
    let rgb = auto.demosaic(&HALFX, &input).unwrap();
    assert_eq!(rgb.size(), Size::new(5, 4).unwrap());
    assert_eq!(auto.name(), "gpu");
}
/// Both half-size kernels match the host for every Bayer phase, including
/// reflected borders and the phase shifts at odd rows and columns.
#[test]
fn half_size_demosaic_matches_the_host() {
    let Some(gpu) = test_gpu() else { return };
    assert!(!gpu.supports(&HALFX));
    for algorithm in [&HALF as &dyn DemosaicAlgorithm, &HALFCD] {
        assert!(gpu.supports(algorithm));
        for pattern in BayerPattern::ALL {
            for (w, h) in [(2, 2), (3, 5), (9, 7), (16, 10), (33, 20), (40, 47)] {
                let size = Size::new(w, h).unwrap();
                let input = CfaImage::<Interpolation>::new(
                    Plane::from_fn(size, |x, y| ((x * 17 + y * 29) % 41) as f32 / 23. - 0.05),
                    pattern,
                )
                .unwrap();
                let expected = algorithm.run_cpu(&input).unwrap();
                let actual = gpu.demosaic(algorithm, &input).unwrap();
                assert_eq!(
                    actual.size(),
                    Size::new(w.div_ceil(2), h.div_ceil(2)).unwrap()
                );
                for (a, b) in actual.planes().iter().zip(expected.planes()) {
                    for (&a, &b) in a.data().iter().zip(b.data()) {
                        assert!(
                            (a - b).abs() <= 1e-6 * b.abs().max(1.),
                            "{} {pattern:?} {w}x{h}: {a} {b}",
                            algorithm.name()
                        );
                    }
                }
            }
        }
    }
}
/// MHC on the device is the host's fixed 5x5 stencil for every Bayer phase,
/// including sizes narrower than the stencil, where every tap reflects.
#[test]
fn mhc_demosaic_matches_the_host_for_every_pattern() {
    let Some(gpu) = test_gpu() else { return };
    assert!(gpu.supports(&MHC));
    for pattern in BayerPattern::ALL {
        for (w, h) in [(2, 2), (3, 5), (9, 7), (16, 10), (33, 20), (40, 47)] {
            let size = Size::new(w, h).unwrap();
            let input = CfaImage::<Interpolation>::new(
                Plane::from_fn(size, |x, y| ((x * 17 + y * 29) % 41) as f32 / 23. - 0.05),
                pattern,
            )
            .unwrap();
            let expected = MHC.run_cpu(&input).unwrap();
            let actual = gpu.demosaic(&MHC, &input).unwrap();
            assert_eq!(actual.size(), size);
            for (a, b) in actual.planes().iter().zip(expected.planes()) {
                for (&a, &b) in a.data().iter().zip(b.data()) {
                    assert!(
                        (a - b).abs() <= 1e-5 * b.abs().max(1.),
                        "{pattern:?} {w}x{h}: {a} {b}"
                    );
                }
            }
        }
    }
}
/// A developed half-size frame, with and without the post-filter, has the
/// host's size and pixels.
#[test]
fn half_size_develop_matches_the_host() {
    let Some(gpu) = test_gpu() else { return };
    let gpu = auto(gpu);
    let size = Size::new(241, 233).unwrap();
    let frame = || vkraw_core::raw::RawFrame {
        mosaic: CfaImage::new(
            Plane::from_fn(size, |x, y| ((x * 17 + y * 29) % 41) as f32 / 46. - 0.02),
            BayerPattern::Grbg,
        )
        .unwrap(),
        crop: vkraw_core::image::Rect::full(size),
        active_area: vkraw_core::image::Rect::full(size),
        source_orientation: vkraw_core::image::Orientation(1),
        applied_orientation: vkraw_core::image::Orientation(1),
        clipping: [1.; 3],
        white_level: 1.,
        lateral_ca: None,
        metadata: Default::default(),
        gpu_resident: None,
        trace: Default::default(),
    };
    let algorithms = [&HALF as &dyn DemosaicAlgorithm, &HALFCD]
        .into_iter()
        .flat_map(|algorithm| {
            let plain = vkraw_core::algorithms::configure(algorithm, &[]).unwrap();
            let filtered = vkraw_core::postfilter::Filtered::wrap(
                plain.clone(),
                vkraw_core::postfilter::PostFilter::DEFAULT,
            );
            [plain, filtered]
        });
    for algorithm in algorithms {
        let options = DevelopOptions {
            algorithm,
            demosaic_transfer: &LOG,
            white_balance: vkraw_core::color::camera::WhiteBalance::None,
            highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
            ..Default::default()
        };
        let run = |backend: &dyn ComputeBackend| {
            let developed =
                vkraw_core::develop::develop_for_output(frame(), &options, backend, Output::Float)
                    .unwrap();
            let vkraw_core::develop::DevelopedPixels::Rgb(rgb) = developed.pixels else {
                panic!("float output is RGB")
            };
            (developed.crop, rgb, developed.trace)
        };
        let (device_crop, device, trace) = run(&gpu);
        let (host_crop, host, _) = run(&CpuBackend);
        assert_eq!(ran(&trace, "demosaic + colour").0, Ran::Gpu, "{trace:#?}");
        assert_eq!(device_crop, host_crop);
        assert_eq!(device.size(), Size::new(121, 117).unwrap());
        for (a, b) in device.planes().iter().zip(host.planes()) {
            for (&a, &b) in a.data().iter().zip(b.data()) {
                assert!(
                    (a - b).abs() <= 1e-5 * b.abs().max(1.),
                    "{}: {a} {b}",
                    options.algorithm.name()
                );
            }
        }
    }
}
fn plan_input() -> CfaImage<Linear> {
    CfaImage::new(
        Plane::from_fn(Size::new(241, 233).unwrap(), |x, y| {
            ((x * 17 + y * 29) % 41) as f32 / 23. - 0.05
        }),
        BayerPattern::Grbg,
    )
    .unwrap()
}
fn auto(gpu: VulkanBackend) -> AutoBackend {
    AutoBackend::with_gpu(Some(gpu))
}
fn rgb(developed: Developed) -> RgbImage<Linear> {
    match developed {
        Developed::Rgb(rgb) => rgb,
        Developed::Half(_) | Developed::Gpu(_) | Developed::Video(_) => panic!("float output"),
    }
}
/// A whole frame that runs out of device memory is replanned as device
/// tiles from a fresh memory sample; the GPU stays enabled.
#[test]
fn out_of_memory_replans_device_tiles_and_stays_on_the_gpu() {
    let Some(roomy) = test_gpu() else { return };
    let input = plan_input();
    let color = PixelColor::new([2., 1., 1.5], vkraw_core::color::matrix::IDENTITY);
    let expected = rgb(roomy
        .try_develop(&DWI, &input, &LOG, &color, Output::Float)
        .unwrap()
        .unwrap());
    let whole = device_working_bytes(input.size(), &DWI).unwrap();
    let tight = auto(
        VulkanBackend::new()
            .unwrap()
            .with_memory_limit(whole / 3)
            .unwrap(),
    );
    let actual = rgb(tight
        .try_develop(&DWI, &input, &LOG, &color, Output::Float)
        .unwrap()
        .expect("device tiles"));
    assert_eq!(tight.name(), "gpu");
    for (a, b) in actual.planes().iter().zip(expected.planes()) {
        for (a, b) in a.data().iter().zip(b.data()) {
            assert!((a - b).abs() <= 1e-5 * b.abs().max(1.), "{a} {b}");
        }
    }
    let transfer = tight
        .try_demosaic_with_transfer(&DWI, &input, &LOG, &mut Default::default())
        .unwrap()
        .expect("device tiles");
    assert_eq!(transfer.size(), input.size());
    assert_eq!(tight.name(), "gpu");
}
/// When even tiles do not fit, only this frame goes to the host, which
/// matches a CPU-only run exactly; the GPU stays enabled for later frames.
#[test]
fn repeated_out_of_memory_leaves_one_frame_to_the_host() {
    if test_gpu().is_none() {
        return;
    }
    let input = plan_input();
    let color = PixelColor::new([2., 1., 1.5], vkraw_core::color::matrix::IDENTITY);
    let starved = auto(VulkanBackend::new().unwrap().with_memory_limit(1).unwrap());
    assert!(
        starved
            .try_develop(&DWI, &input, &LOG, &color, Output::Float)
            .unwrap()
            .is_none()
    );
    assert!(
        starved
            .try_demosaic_with_transfer(&DWI, &input, &LOG, &mut Default::default())
            .unwrap()
            .is_none()
    );
    let encoded = transfer::encode_bayer(
        CfaImage::new(
            Plane::new(input.size(), input.samples().to_vec()).unwrap(),
            input.pattern,
        )
        .unwrap(),
        &LOG,
    );
    let actual = starved.demosaic(&DWI, &encoded).unwrap();
    let expected = CpuBackend.demosaic(&DWI, &encoded).unwrap();
    for (a, b) in actual.planes().iter().zip(expected.planes()) {
        assert_eq!(a.data(), b.data());
    }
    assert_eq!(starved.name(), "gpu");
}
/// A device error other than memory disables the GPU for the run, on
/// every route.
#[test]
fn device_errors_disable_the_gpu_for_the_run() {
    let gpu = match pollster::block_on(VulkanBackend::initialize(Some(64))) {
        Ok(g) => g,
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            return;
        }
    };
    let broken = auto(gpu);
    let input = plan_input();
    let color = PixelColor::new([2., 1., 1.5], vkraw_core::color::matrix::IDENTITY);
    assert_eq!(broken.name(), "gpu");
    let status = broken.gpu_status().unwrap();
    assert_eq!((status.disabled, status.fallbacks), (None, 0));
    assert!(
        broken
            .try_develop(&GDWI, &input, &LOG, &color, Output::Half)
            .unwrap()
            .is_none()
    );
    assert_eq!(broken.name(), "cpu");
    assert!(!broken.supports_transfer(&GDWI, &LOG));
    let status = broken.gpu_status().unwrap();
    assert_eq!(status.fallbacks, 1);
    assert!(status.disabled.unwrap().contains("failed"));
}
/// The status names the GPU and shows the memory of its last operation,
/// with the limit, without the GPU lock.
#[test]
fn gpu_status_shows_the_last_operations_memory() {
    let Some(gpu) = test_gpu() else { return };
    assert!(CpuBackend.gpu_status().is_none());
    let empty = gpu.gpu_status().unwrap();
    assert!(!empty.name.is_empty());
    assert_eq!(empty.memory.limit, 1 << 30);
    assert!(empty.memory.free.is_empty());
    let input = CfaImage::<Interpolation>::new(
        Plane::from_fn(Size::new(64, 48).unwrap(), |x, y| (x + y) as f32 / 128.),
        BayerPattern::Rggb,
    )
    .unwrap();
    gpu.demosaic(&DWI, &input).unwrap();
    let _held = gpu.lock_state("test");
    let memory = gpu.gpu_status().unwrap().memory;
    assert_eq!(memory.in_use, 0);
    assert!(memory.free.iter().any(|block| block.owner == "demosaic"));
    assert!(memory.free_bytes() > 0);
    assert!(memory.owners.iter().any(|owner| owner.owner == "demosaic"));
}
/// CPU fallback develops the retained linear mosaic exactly as a CPU-only
/// run does, through the whole develop pipeline.
#[test]
fn cpu_fallback_reuses_the_linear_mosaic_and_matches_a_cpu_run() {
    if test_gpu().is_none() {
        return;
    }
    let frame = || vkraw_core::raw::RawFrame {
        mosaic: plan_input(),
        crop: vkraw_core::image::Rect::full(Size::new(241, 233).unwrap()),
        active_area: vkraw_core::image::Rect::full(Size::new(241, 233).unwrap()),
        source_orientation: vkraw_core::image::Orientation(1),
        applied_orientation: vkraw_core::image::Orientation(1),
        clipping: [1.; 3],
        white_level: 1.,
        lateral_ca: None,
        metadata: Default::default(),
        gpu_resident: None,
        trace: Default::default(),
    };
    let options = DevelopOptions {
        white_balance: vkraw_core::color::camera::WhiteBalance::None,
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    };
    let starved = auto(VulkanBackend::new().unwrap().with_memory_limit(1).unwrap());
    for output in [Output::Float, Output::Half] {
        let actual =
            vkraw_core::develop::develop_for_output(frame(), &options, &starved, output.clone())
                .unwrap();
        let expected =
            vkraw_core::develop::develop_for_output(frame(), &options, &CpuBackend, output)
                .unwrap();
        let (
            vkraw_core::develop::DevelopedPixels::Rgb(a),
            vkraw_core::develop::DevelopedPixels::Rgb(b),
        ) = (&actual.pixels, &expected.pixels)
        else {
            panic!("host RGB")
        };
        for (a, b) in a.planes().iter().zip(b.planes()) {
            assert_eq!(a.data(), b.data());
        }
    }
    assert_eq!(starved.name(), "gpu");
}
#[test]
fn transfer_admission_failure_keeps_original_input() {
    let gpu = match VulkanBackend::new() {
        Ok(g) => g.with_memory_limit(1).unwrap(),
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            return;
        }
    };
    let auto = AutoBackend::with_gpu(Some(gpu));
    let size = Size::new(35, 31).unwrap();
    let input = CfaImage::new(
        Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 10. - 0.2),
        BayerPattern::Bggr,
    )
    .unwrap();
    let original: Vec<_> = input.samples().iter().map(|v| v.to_bits()).collect();
    assert!(
        auto.try_demosaic_with_transfer(&DWI, &input, &LOG, &mut Default::default())
            .unwrap()
            .is_none()
    );
    // Out of memory costs only this frame the GPU.
    assert_eq!(auto.name(), "gpu");
    assert_eq!(
        input
            .samples()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        original
    );
    let encoded = transfer::encode_bayer(input, &LOG);
    let expected = CpuBackend.demosaic(&DWI, &encoded).unwrap();
    let actual = auto.demosaic(&DWI, &encoded).unwrap();
    for (a, b) in actual
        .planes()
        .iter()
        .flat_map(|p| p.data())
        .zip(expected.planes().iter().flat_map(|p| p.data()))
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
struct ResidualAdmission {
    fallback: bool,
}
#[test]
fn allocation_failures_and_admission_declines_are_memory() {
    let memory = anyhow::Error::new(wgpu::Error::OutOfMemory {
        source: Box::new(std::io::Error::other("device allocation failed")),
    })
    .context("Vulkan execution failed")
    .context("tile interior (10, 20)");
    assert_eq!(classify(&memory), Failure::Memory);
    let declined = anyhow::Error::new(memory::AdmissionError(10, 5)).context("axial CA");
    assert_eq!(classify(&declined), Failure::Memory);
}
#[test]
fn nonfinite_results_are_the_frames() {
    let error = anyhow::Error::new(FrameError("nonfinite Vulkan Laplacian result".into()))
        .context("highlight solve");
    assert_eq!(classify(&error), Failure::Frame);
}
/// Classification reads types, never messages.
#[test]
fn everything_else_is_the_gpus() {
    let validation = anyhow::Error::new(wgpu::Error::Validation {
        source: Box::new(std::io::Error::other("invalid binding")),
        description: "out of memory mentioned in a validation message".into(),
    });
    assert_eq!(classify(&validation), Failure::Gpu);
    assert_eq!(classify(&anyhow::anyhow!("out of memory")), Failure::Gpu);
    assert_eq!(
        classify(&anyhow::anyhow!("nonfinite").context("download timeout")),
        Failure::Gpu
    );
}
#[test]
fn all_algorithms_admit_large_frames_with_tiling_and_cpu_fallback_under_4gib() {
    let size = Size::new(8352, 5586).unwrap();
    let settings = ExrSettings {
        parallel_blocks: Some(1),
        ..Default::default()
    };
    let limit = vkraw_core::memory::FALLBACK_BYTES;
    for algorithm in [&DWI as &dyn DemosaicAlgorithm, &GDWI, &MHC, &MLRI, &RI] {
        for fallback in [false, true] {
            let backend = ResidualAdmission { fallback };
            // Demosaic/tiling admission only: RHI's size-only graph
            // allowance is not tileable, so disable highlight reconstruction.
            let options = DevelopOptions {
                algorithm: crate_algorithm(algorithm),
                highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
                ..Default::default()
            };
            let full =
                scheduling::estimate(size, 59_213_910, &options, &settings, &backend).unwrap();
            let overhead = full - backend.working_bytes(size, algorithm).unwrap();
            let tiled = MemoryLimitedBackend::new(&backend, limit - overhead);
            let reserved =
                scheduling::estimate(size, 59_213_910, &options, &settings, &tiled).unwrap();
            assert!(
                reserved <= limit,
                "{} fallback={fallback}: {reserved}",
                algorithm.name()
            );
            assert!(reserved <= full);
        }
    }
}
fn crate_algorithm(algorithm: &dyn DemosaicAlgorithm) -> vkraw_core::backend::Algorithm {
    vkraw_core::algorithms::configure(
        vkraw_core::algorithms::lookup(algorithm.name()).unwrap(),
        &[],
    )
    .unwrap()
}
#[test]
fn vulkan_tiling_matches_full_frames_and_keeps_auto_on_gpu() {
    let gpu = match VulkanBackend::new() {
        Ok(gpu) => gpu,
        Err(error) => {
            assert!(
                std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
                "{error:#}"
            );
            eprintln!("Vulkan tiling test skipped: {error:#}");
            return;
        }
    };
    let mut auto = AutoBackend::with_gpu(Some(gpu));
    for algorithm in [&DWI as &dyn DemosaicAlgorithm, &GDWI, &MHC, &MLRI, &RI] {
        if !auto.gpu.as_ref().unwrap().supports(algorithm) {
            assert!(
                std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
                "required GPU algorithm {} unavailable",
                algorithm.name()
            );
            continue;
        }
        let size = Size::new(241, 233).unwrap();
        // Each cap forces device tiles while leaving the wide-halo
        // algorithms tiles large enough to be efficient.
        let cap = match algorithm.name() {
            "mlri" | "ri" => 4 * 1024 * 1024,
            _ => 1024 * 1024,
        };
        for pattern in BayerPattern::ALL {
            for curve in [&LINEAR as &dyn DemosaicTransfer, &LOG] {
                let input = transfer::encode_bayer(
                    CfaImage::new(
                        Plane::from_fn(size, |x, y| {
                            if curve.name() == "log" {
                                0.5 + ((x * 17 + y * 31) % 7) as f32 * 1e-7
                            } else {
                                ((x * 17 + y * 31) % 97) as f32 / 37. - 0.2
                            }
                        }),
                        pattern,
                    )
                    .unwrap(),
                    curve,
                );
                auto.gpu.as_mut().unwrap().memory_policy = MemoryPolicy::Auto;
                let expected = auto
                    .gpu
                    .as_ref()
                    .unwrap()
                    .demosaic(algorithm, &input)
                    .unwrap();
                auto.gpu.as_mut().unwrap().memory_policy = MemoryPolicy::Fixed(cap);
                assert!(
                    auto.gpu
                        .as_ref()
                        .unwrap()
                        .validate_frame(size, algorithm)
                        .is_err()
                );
                let tiled = MemoryLimitedBackend::new(&auto, 16 * 1024 * 1024);
                let actual = tiled.demosaic(algorithm, &input).unwrap();
                assert_eq!(auto.name(), "gpu");
                let (actual, expected) = (
                    transfer::decode_rgb(actual, curve),
                    transfer::decode_rgb(expected, curve),
                );
                let tolerance = if algorithm.name() == "mlri" {
                    3e-4
                } else {
                    1e-5
                };
                for (a, b) in actual.planes().iter().zip(expected.planes()) {
                    for (a, b) in a.data().iter().zip(b.data()) {
                        assert!(
                            (a - b).abs() <= tolerance * b.abs().max(1.),
                            "{} {pattern:?} {}: {a} vs {b}",
                            algorithm.name(),
                            curve.name()
                        );
                    }
                }
            }
        }
    }
    // A cap below even an efficient tile (or 0 free VRAM under NVML pressure)
    // falls back cleanly to the host for real frames, not only 5x5 tiles,
    // including haloed (MHC, DMOD, RI) and untiled (HALF) algorithms.
    for cap in [0, 1] {
        auto.gpu.as_mut().unwrap().memory_policy = MemoryPolicy::Fixed(cap);
        for size in [Size::new(5, 5).unwrap(), Size::new(241, 233).unwrap()] {
            let linear = CfaImage::<Linear>::new(
                Plane::from_fn(size, |x, y| ((x + y) % 17) as f32 / 17.),
                BayerPattern::Rggb,
            )
            .unwrap();
            let input = transfer::encode_bayer(linear.clone(), &LOG);
            let color = PixelColor::new([2., 1., 1.5], vkraw_core::color::matrix::IDENTITY);
            let limited = MemoryLimitedBackend::new(&auto, 64 * 1024 * 1024);
            for alg in [
                &MHC as &dyn DemosaicAlgorithm,
                &vkraw_core::algorithms::DMOD,
                &RI,
                &vkraw_core::algorithms::HALF,
            ] {
                assert!(
                    limited
                        .try_develop(alg, &linear, &LOG, &color, Output::Half)
                        .unwrap()
                        .is_none(),
                    "cap={cap} size={size:?} alg={}",
                    alg.name()
                );
                let actual = limited.demosaic(alg, &input).unwrap();
                let expected = CpuBackend.demosaic(alg, &input).unwrap();
                assert_eq!(actual.planes()[1].data(), expected.planes()[1].data());
                // Out of memory costs only this frame the GPU.
                assert_eq!(auto.name(), "gpu");
            }
        }
    }
}
impl ComputeBackend for ResidualAdmission {
    fn name(&self) -> &'static str {
        "admission-test"
    }
    fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
        true
    }
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
        let gpu = frame_working_bytes(size, algorithm)?;
        if self.fallback {
            fallback_working_bytes(size, algorithm, gpu)
        } else {
            Ok(gpu)
        }
    }
    fn demosaic(
        &self,
        _: &dyn DemosaicAlgorithm,
        _: &CfaImage<Interpolation>,
    ) -> Result<RgbImage<Interpolation>> {
        unreachable!("admission tests must not allocate full-size frames")
    }
}
#[test]
fn ri_24mp_admission_fits_explicit_vulkan_but_preserves_auto_fallback_budget() {
    // The reported alley-east-van.dng failure, including its exact source
    // size and the minimum one-block encoder reservation.
    let size = Size::new(6064, 4042).unwrap();
    // Demosaic admission only: RHI's size-only estimate would add its
    // 192-byte-per-pixel graph allowance, so disable highlight reconstruction.
    let options = DevelopOptions {
        algorithm: vkraw_core::algorithms::configure(&RI, &[]).unwrap(),
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    };
    let settings = ExrSettings {
        parallel_blocks: Some(1),
        ..Default::default()
    };
    let estimate = |size, file_bytes, fallback| {
        scheduling::estimate(
            size,
            file_bytes,
            &options,
            &settings,
            &ResidualAdmission { fallback },
        )
        .unwrap()
    };
    let limit = vkraw_core::memory::FALLBACK_BYTES;
    let explicit = estimate(size, 38_723_482, false);
    assert_eq!(explicit, 3_734_021_648);
    assert!(explicit <= limit);
    let auto = estimate(size, 38_723_482, true);
    assert_eq!(auto, 5_890_953_728);
    assert!(auto > limit);
    // Larger frames still require a larger budget, even without fallback.
    assert!(estimate(Size::new(7128, 4732).unwrap(), 37_874_522, false) > limit);
}
#[test]
fn residual_admission_covers_fixed_buffers_and_each_sequential_fallback() {
    let algorithm = &RI;
    for size in [Size::new(1, 1).unwrap(), Size::new(6064, 4042).unwrap()] {
        let gpu = frame_working_bytes(size, algorithm).unwrap();
        let cpu = CpuBackend.working_bytes(size, algorithm).unwrap();
        let auto = fallback_working_bytes(size, algorithm, gpu).unwrap();
        assert!(auto >= gpu && auto >= cpu);
        assert!(gpu >= 16 * size.pixels() + 8192);
        if size.pixels() == 1 {
            assert_eq!(auto, gpu); // Fixed allocations dominate tiny frames.
        } else {
            assert!(gpu < cpu);
            assert_eq!(auto, cpu);
        }
    }
}
#[test]
fn residual_backend_admission_selects_explicit_and_automatic_workspaces() {
    let gpu = match VulkanBackend::new() {
        Ok(g) => g,
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            return;
        }
    };
    let auto = AutoBackend::with_gpu(Some(gpu));
    let size = Size::new(6064, 4042).unwrap();
    let algorithm = &RI;
    let gpu = auto.gpu.as_ref().unwrap();
    let explicit = gpu.working_bytes(size, algorithm).unwrap();
    assert_eq!(explicit, frame_working_bytes(size, algorithm).unwrap());
    assert!(explicit < CpuBackend.working_bytes(size, algorithm).unwrap());
    assert_eq!(
        auto.working_bytes(size, algorithm).unwrap(),
        CpuBackend.working_bytes(size, algorithm).unwrap()
    );
}
/// [`ComputeBackend::demosaic`], asking for GPU timing, which publishes
/// the frame's profile ([`VulkanBackend::last_benchmark_profile`]).
fn timed_demosaic(
    gpu: &VulkanBackend,
    algorithm: &dyn DemosaicAlgorithm,
    input: &CfaImage<Interpolation>,
) -> RgbImage<Interpolation> {
    gpu.demosaic_routed(algorithm, input, &mut Route::timed(true))
        .unwrap()
}
#[test]
fn benchmark_profile_reports_each_execution() {
    let gpu = match VulkanBackend::new() {
        Ok(g) => g,
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            return;
        }
    };
    let size = Size::new(27, 25).unwrap();
    for pattern in BayerPattern::ALL {
        let input = CfaImage::new(
            Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 37. - 0.2),
            pattern,
        )
        .unwrap();
        let expected = CpuBackend.demosaic(&DWI, &input).unwrap();
        let actual = timed_demosaic(&gpu, &DWI, &input);
        for (a, b) in actual
            .planes()
            .iter()
            .flat_map(|p| p.data())
            .zip(expected.planes().iter().flat_map(|p| p.data()))
        {
            assert!((a - b).abs() <= 1e-5 * b.abs().max(1.));
        }
        let p = gpu.last_benchmark_profile().unwrap();
        assert!(p.total_ms > 0. && p.host_encode_submit_ms >= 0. && p.mapping_wait_ms >= 0.);
        assert_eq!(
            p.gpu_execution_ms.is_some(),
            gpu.device
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY)
        );
        assert_eq!(
            p.gpu_copies_ms.is_some(),
            gpu.device
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
        );
    }
}
/// Each device kernel takes its own CFA kind only: DMOD's X-Trans form runs X-Trans
/// mosaics on the device and declines Bayer ones, the Bayer kernels decline
/// X-Trans, and an X-Trans algorithm without a kernel takes the host route
/// through the automatic backend, which stays enabled.
#[test]
fn xtrans_mosaics_run_on_the_xtrans_kernel_or_the_host() {
    struct Mono;
    impl DemosaicAlgorithm for Mono {
        fn name(&self) -> &'static str {
            "xtrans-test"
        }
        fn descriptor(&self) -> vkraw_core::backend::Descriptor {
            vkraw_core::backend::Descriptor {
                halo: None,
                scratch_bytes_per_pixel: 0,
                cfa: CfaKind::XTrans,
                device: None,
                downsample: 1,
                linear: false,
            }
        }
        fn run_cpu(&self, input: &CfaImage<Interpolation>) -> Result<RgbImage<Interpolation>> {
            let plane = Plane::new(input.size(), input.samples().to_vec())?;
            RgbImage::from_planes([plane.clone(), plane.clone(), plane])
        }
    }
    let pattern =
        vkraw_core::image::XTransPattern::from_name("GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG")
            .unwrap();
    let size = Size::new(30, 24).unwrap();
    let mosaic = CfaImage::<Linear>::new(
        Plane::from_fn(size, |x, y| ((x * 7 + y * 3) % 11) as f32 / 11.),
        pattern,
    )
    .unwrap();
    let color = PixelColor::new([2., 1., 1.5], vkraw_core::color::matrix::IDENTITY);
    let auto = AutoBackend::with_gpu(test_gpu());
    if let Some(gpu) = &auto.gpu {
        assert!(!gpu.supports(&Mono));
        let dwi = vkraw_core::algorithms::configure(&DWI, &[]).unwrap();
        assert!(
            gpu.try_develop(dwi.as_ref(), &mosaic, &LOG, &color, Output::Half)
                .unwrap()
                .is_none()
        );
        let dmodx: &dyn DemosaicAlgorithm = &vkraw_core::algorithms::DMODX;
        assert!(gpu.supports(dmodx));
        assert!(
            gpu.try_develop(dmodx, &mosaic, &LOG, &color, Output::Half)
                .unwrap()
                .is_some()
        );
        let bayer = CfaImage::<Linear>::new(
            Plane::from_fn(size, |x, y| ((x * 7 + y * 3) % 11) as f32 / 11.),
            BayerPattern::Rggb,
        )
        .unwrap();
        assert!(
            gpu.try_develop(dmodx, &bayer, &LOG, &color, Output::Half)
                .unwrap()
                .is_none()
        );
        assert!(
            gpu.demosaic(dmodx, &transfer::encode_bayer(bayer, &LINEAR))
                .is_err()
        );
    }
    assert!(auto.supports(&Mono));
    auto.validate_frame(size, &Mono).unwrap();
    assert_eq!(
        auto.working_bytes(size, &Mono).unwrap(),
        CpuBackend.working_bytes(size, &Mono).unwrap()
    );
    assert!(
        auto.try_develop(&Mono, &mosaic, &LOG, &color, Output::Half)
            .unwrap()
            .is_none()
    );
    let encoded = transfer::encode_bayer(mosaic, &LINEAR);
    let rgb = auto.demosaic(&Mono, &encoded).unwrap();
    assert_eq!(rgb.planes()[1].data(), encoded.samples());
    assert_eq!(auto.name(), if auto.gpu.is_some() { "gpu" } else { "cpu" });
}
fn test_gpu() -> Option<VulkanBackend> {
    match VulkanBackend::new() {
        Ok(g) => Some(g.with_memory_limit(1 << 30).unwrap()),
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            None
        }
    }
}
/// Run only the fused output stage over `red`, with zero green and blue.
fn pack_on_device(gpu: &VulkanBackend, red: &[f32], color: &PixelColor) -> (u32, Vec<u16>) {
    let size = Size::new(red.len(), 1).unwrap();
    let zeros = vec![0f32; red.len()];
    let planes = [red, &zeros, &zeros];
    let (flags, [red, _, _]) =
        pack_oriented(gpu, planes, size, Orientation::IDENTITY, color, false);
    (flags, red)
}
/// Run only the fused output stage over `planes` of `size`, packed in
/// `orientation`: the flags and the three binary16 planes.
fn pack_oriented(
    gpu: &VulkanBackend,
    planes: [&[f32]; 3],
    size: Size,
    orientation: Orientation,
    color: &PixelColor,
    unfused: bool,
) -> (u32, [Vec<u16>; 3]) {
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    let plane = |data: &[f32]| {
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (data.len() * 4) as u64,
            usage,
            mapped_at_creation: false,
        });
        gpu.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(data));
        buffer
    };
    let planes = planes.map(plane);
    let guard = gpu.lock_state("test");
    let state: &State = &guard;
    state.borrow_mut().open_test_frame();
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let packed = gpu
        .dispatch_half(
            state,
            &mut encoder,
            [&planes[0], &planes[1], &planes[2]],
            size,
            color,
            orientation,
            unfused,
        )
        .unwrap();
    let bytes = output::packed_bytes(size);
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(&packed, 0, &readback, 0, bytes);
    let submission = gpu.queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    gpu.device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .unwrap();
    let mapped = readback.slice(..).get_mapped_range();
    let flags = u32::from_le_bytes(mapped[..4].try_into().unwrap());
    let words = output::words(size) as usize;
    let half = std::array::from_fn(|c| {
        let start = 4 + c * words * 4;
        readback::copy_half_plane(&mapped[start..start + size.pixels() * 2])
    });
    (flags, half)
}
/// The pack writes each orientation's output exactly as the host turns the
/// planes ([`Plane::from_fn_oriented`]) and rounds them; identity keeps
/// the plain index.
#[test]
fn half_output_packs_every_orientation_as_the_host_turns_the_planes() {
    let Some(gpu) = test_gpu() else { return };
    let size = Size::new(7, 5).unwrap();
    // Distinct, exactly representable values: index plus a channel offset.
    let planes: [Vec<f32>; 3] = std::array::from_fn(|c| {
        (0..size.pixels())
            .map(|i| (i + 100 * c) as f32 / 4.)
            .collect()
    });
    for exif in 1..=8 {
        let orientation = Orientation(exif);
        let (flags, device) = pack_oriented(
            &gpu,
            planes.each_ref().map(Vec::as_slice),
            size,
            orientation,
            &IDENTITY_COLOR,
            false,
        );
        assert_eq!(flags, 0);
        let turned = planes.each_ref().map(|plane| {
            Plane::from_fn_oriented(size, orientation, |x, y| plane[y * size.width + x])
        });
        let host = HalfRgbImage::from_rgb(&RgbImage::<Linear>::from_planes(turned).unwrap());
        assert_eq!(host.size(), orientation.output_size(size));
        assert_eq!(&device, host.planes(), "orientation {exif}");
    }
}
/// Run only the turn of f32 planes of `size` to `orientation`.
fn orient_on_device(
    gpu: &VulkanBackend,
    planes: [&[f32]; 3],
    size: Size,
    orientation: Orientation,
) -> [Vec<f32>; 3] {
    let buffers = planes.map(|data| {
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (data.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(data));
        buffer
    });
    let guard = gpu.lock_state("test");
    let state: &State = &guard;
    state.borrow_mut().open_test_frame();
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let turned = gpu
        .dispatch_orient(
            state,
            &mut encoder,
            [&buffers[0], &buffers[1], &buffers[2]],
            size,
            orientation,
        )
        .unwrap();
    let bytes = output::oriented_bytes(size) - 4;
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(&turned, 4, &readback, 0, bytes);
    let submission = gpu.queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    gpu.device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .unwrap();
    let mapped = readback.slice(..).get_mapped_range();
    let samples: &[f32] = bytemuck::cast_slice(&mapped);
    std::array::from_fn(|c| {
        let n = size.pixels();
        samples[c * n..(c + 1) * n].to_vec()
    })
}
/// The turn writes each orientation's f32 planes exactly as the host turns
/// them ([`Plane::from_fn_oriented`]), in a non-square size.
#[test]
fn float_output_turns_every_orientation_as_the_host_turns_the_planes() {
    let Some(gpu) = test_gpu() else { return };
    let size = Size::new(7, 5).unwrap();
    let planes: [Vec<f32>; 3] = std::array::from_fn(|c| {
        (0..size.pixels())
            .map(|i| (i + 100 * c) as f32 / 4. - 3.)
            .collect()
    });
    for exif in 1..=8 {
        let orientation = Orientation(exif);
        let device = orient_on_device(
            &gpu,
            planes.each_ref().map(Vec::as_slice),
            size,
            orientation,
        );
        let host = planes.each_ref().map(|plane| {
            Plane::from_fn_oriented(size, orientation, |x, y| plane[y * size.width + x])
        });
        for (device, host) in device.iter().zip(&host) {
            assert_eq!(device.as_slice(), host.data(), "orientation {exif}");
        }
    }
}
/// Run only the float colour stage over `planes`, `unfused` or not.
fn color_on_device(
    gpu: &VulkanBackend,
    planes: [&[f32]; 3],
    color: &PixelColor,
    unfused: bool,
) -> [Vec<f32>; 3] {
    let size = Size::new(planes[0].len(), 1).unwrap();
    let bytes = (size.pixels() * 4) as u64;
    let buffers = planes.map(|data| {
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        gpu.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(data));
        buffer
    });
    let guard = gpu.lock_state("test");
    let state: &State = &guard;
    state.borrow_mut().open_test_frame();
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let [r, g, b] = &buffers;
    gpu.dispatch_color(state, &mut encoder, [r, g, b], size, color, unfused)
        .unwrap();
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 3 * bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    for (i, buffer) in buffers.iter().enumerate() {
        encoder.copy_buffer_to_buffer(buffer, 0, &readback, bytes * i as u64, bytes);
    }
    let submission = gpu.queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    gpu.device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })
        .unwrap();
    let mapped = readback.slice(..).get_mapped_range();
    std::array::from_fn(|c| {
        readback::copy_plane(&mapped[c * bytes as usize..(c + 1) * bytes as usize]).0
    })
}
/// Unfused, both colour stages give the host's samples exactly, over
/// values whose products and sums the device might otherwise contract.
#[test]
fn unfused_colour_matches_the_host_exactly() {
    let Some(gpu) = test_gpu() else { return };
    let color = PixelColor {
        gains: [2.1, 1., 1.6],
        matrix: [
            [1.62, -0.48, -0.14],
            [-0.21, 1.37, -0.16],
            [0.04, -0.33, 1.29],
        ],
    };
    let n = 1 << 18;
    // Pseudo-random samples in [0, 1.3), with some exact zeros.
    let mut state = 0x2545f491u32;
    let mut sample = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / (1 << 24) as f32 * 1.3 * f32::from(!state.is_multiple_of(61))
    };
    let planes: [Vec<f32>; 3] = std::array::from_fn(|_| (0..n).map(|_| sample()).collect());
    let size = Size::new(n, 1).unwrap();
    let mut rgb = RgbImage::<Linear>::from_planes(
        planes
            .each_ref()
            .map(|p| Plane::new(size, p.clone()).unwrap()),
    )
    .unwrap();
    color.apply(&mut rgb).unwrap();
    let slices = planes.each_ref().map(Vec::as_slice);
    let device = color_on_device(&gpu, slices, &color, true);
    for (c, (a, b)) in device.iter().zip(rgb.planes()).enumerate() {
        let differ = a
            .iter()
            .zip(b.data())
            .position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(differ, None, "plane {c}");
    }
    let (flags, half) = pack_oriented(&gpu, slices, size, Orientation::IDENTITY, &color, true);
    assert_eq!(flags, 0);
    assert_eq!(&half, HalfRgbImage::from_rgb(&rgb).planes());
}
const IDENTITY_COLOR: PixelColor = PixelColor {
    gains: [1.; 3],
    matrix: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
};
fn host_half(values: &[f32]) -> Vec<u16> {
    let size = Size::new(values.len(), 1).unwrap();
    let rgb = RgbImage::<Linear>::from_planes(std::array::from_fn(|_| {
        Plane::new(size, values.to_vec()).unwrap()
    }))
    .unwrap();
    HalfRgbImage::from_rgb(&rgb).planes()[0].clone()
}
#[test]
fn device_binary16_rounding_matches_the_exr_writer_for_every_representable_input() {
    let Some(gpu) = test_gpu() else { return };
    // Every nonnegative finite f32 at or below binary16's 65504.
    let last = 65504f32.to_bits();
    let chunk = 1u32 << 24;
    let mut start = 0u32;
    while start <= last {
        let end = start.saturating_add(chunk - 1).min(last);
        let values: Vec<f32> = (start..=end).map(f32::from_bits).collect();
        let (flags, device) = pack_on_device(&gpu, &values, &IDENTITY_COLOR);
        assert_eq!(flags, 0, "chunk at {start:#x}");
        let host = host_half(&values);
        if let Some(i) = (0..values.len()).find(|&i| device[i] != host[i]) {
            panic!(
                "{:e} ({:#x}): device {:#06x} != host {:#06x}",
                values[i],
                values[i].to_bits(),
                device[i],
                host[i]
            );
        }
        start = end + 1;
    }
    // Negative values differ only in the sign bit. (Zero's sign follows
    // the matrix sums, as on the host: 1 * -0 + 0 + 0 is +0.)
    let values = [-1e-30, -6e-8, -6.1e-5, -1., -1.0004883, -65504.];
    let (flags, device) = pack_on_device(&gpu, &values, &IDENTITY_COLOR);
    assert_eq!(flags, 0);
    assert_eq!(device, host_half(&values));
    // Range and finiteness are reported, never written.
    for (value, flag) in [
        (65504.5, output::OUT_OF_RANGE),
        (-1e6, output::OUT_OF_RANGE),
        (f32::INFINITY, output::NONFINITE),
        (f32::NAN, output::NONFINITE),
    ] {
        let (flags, _) = pack_on_device(&gpu, &[0.5, value, 0.25], &IDENTITY_COLOR);
        assert_eq!(flags, flag, "{value}");
    }
}
#[test]
fn half_tiles_match_the_whole_frame_device_readback() {
    let Some(gpu) = test_gpu() else { return };
    let auto = AutoBackend::with_gpu(Some(gpu));
    let gpu = auto.gpu.as_ref().unwrap();
    let color = PixelColor::new(
        [2.1, 1., 1.6],
        [
            [1.62, -0.48, -0.14],
            [-0.21, 1.37, -0.16],
            [0.04, -0.33, 1.29],
        ],
    );
    let size = Size::new(301, 233).unwrap();
    let input = CfaImage::<Linear>::new(
        Plane::from_fn(size, |x, y| ((x * 17 + y * 29) % 41) as f32 / 23. - 0.05),
        BayerPattern::Grbg,
    )
    .unwrap();
    for algorithm in [&DWI as &dyn DemosaicAlgorithm, &GDWI, &MHC, &MLRI, &RI] {
        let whole = gpu
            .try_develop(algorithm, &input, &LOG, &color, Output::Half)
            .unwrap()
            .unwrap()
            .into_half()
            .unwrap();
        let tile = auto
            .working_bytes(Size::new(160, 120).unwrap(), algorithm)
            .unwrap();
        let limited = MemoryLimitedBackend {
            inner: &auto,
            workspace_limit: 0,
            half_tiles: Some(size.pixels() * 10 + tile),
            transfer: Some(&LOG),
            cancel: None,
        };
        assert!(limited.writes_half_tiles(size, algorithm).unwrap());
        let tiled = limited
            .try_develop(algorithm, &input, &LOG, &color, Output::Half)
            .unwrap()
            .unwrap()
            .into_half()
            .unwrap();
        assert_eq!(auto.name(), "gpu");
        // Seams may move f32 samples within tile tolerance (3e-4 for MLRI,
        // below two binary16 steps), so compare in sign-aware steps.
        let ordered = |v: u16| {
            if v & 0x8000 != 0 {
                -i32::from(v & 0x7fff)
            } else {
                i32::from(v)
            }
        };
        let steps = if algorithm.name() == "mlri" { 2 } else { 1 };
        for (a, b) in tiled.planes().iter().zip(whole.planes()) {
            for (&a, &b) in a.iter().zip(b) {
                assert!(
                    (ordered(a) - ordered(b)).abs() <= steps,
                    "{}: {a:#06x} vs {b:#06x}",
                    algorithm.name()
                );
            }
        }
    }
}
#[test]
fn float_output_matches_the_host_colour_path_for_every_algorithm() {
    let Some(gpu) = test_gpu() else { return };
    let color = PixelColor {
        gains: [2.1, 1., 1.6],
        matrix: [
            [1.62, -0.48, -0.14],
            [-0.21, 1.37, -0.16],
            [0.04, -0.33, 1.29],
        ],
    };
    for algorithm in [&DWI as &dyn DemosaicAlgorithm, &GDWI, &MHC, &MLRI, &RI] {
        if !gpu.supports(algorithm) {
            continue;
        }
        for curve in [&LOG as &dyn DemosaicTransfer, &LINEAR] {
            let size = Size::new(67, 45).unwrap();
            let input = CfaImage::<Linear>::new(
                Plane::from_fn(size, |x, y| ((x * 17 + y * 29) % 41) as f32 / 23. - 0.05),
                BayerPattern::Grbg,
            )
            .unwrap();
            let Developed::Rgb(device) = gpu
                .try_develop(algorithm, &input, curve, &color, Output::Float)
                .unwrap()
                .unwrap()
            else {
                panic!("float output is f32 RGB")
            };
            let mut host = gpu
                .try_demosaic_with_transfer(algorithm, &input, curve, &mut Default::default())
                .unwrap()
                .unwrap();
            color.apply(&mut host).unwrap();
            // The same products and sums; only FMA contraction may move
            // a sample, by a few rounding steps of its largest term.
            for (a, b) in device.planes().iter().zip(host.planes()) {
                for (&a, &b) in a.data().iter().zip(b.data()) {
                    assert!(
                        (a - b).abs() <= 1e-5 * b.abs().max(1.),
                        "{}: {a} {b}",
                        algorithm.name()
                    );
                }
            }
        }
    }
}
#[test]
fn half_output_matches_the_host_colour_path_for_every_algorithm() {
    let Some(gpu) = test_gpu() else { return };
    let color = PixelColor {
        gains: [2.1, 1., 1.6],
        matrix: [
            [1.62, -0.48, -0.14],
            [-0.21, 1.37, -0.16],
            [0.04, -0.33, 1.29],
        ],
    };
    for algorithm in [
        &DWI as &dyn DemosaicAlgorithm,
        &GDWI,
        &MHC,
        &MLRI,
        &RI,
        &HALFCD,
    ] {
        if !gpu.supports(algorithm) {
            continue;
        }
        for curve in [&LOG as &dyn DemosaicTransfer, &LINEAR] {
            for (w, h) in [(67, 45), (128, 97)] {
                let size = Size::new(w, h).unwrap();
                let input = CfaImage::<Linear>::new(
                    Plane::from_fn(size, |x, y| ((x * 17 + y * 29) % 41) as f32 / 23. - 0.05),
                    BayerPattern::Grbg,
                )
                .unwrap();
                let half = gpu
                    .try_develop(algorithm, &input, curve, &color, Output::Half)
                    .unwrap()
                    .unwrap()
                    .into_half()
                    .unwrap();
                let mut rgb = gpu
                    .try_demosaic_with_transfer(algorithm, &input, curve, &mut Default::default())
                    .unwrap()
                    .unwrap();
                color.apply(&mut rgb).unwrap();
                let host = HalfRgbImage::from_rgb(&rgb);
                assert_eq!(half.size(), host.size());
                // Device multiply-adds may contract to FMA: allow one
                // binary16 step, and require nearly every sample exact.
                let mut differing = 0;
                for (a, b) in half.planes().iter().zip(host.planes()) {
                    for (&a, &b) in a.iter().zip(b) {
                        let ordered = |v: u16| {
                            if v & 0x8000 != 0 {
                                -i32::from(v & 0x7fff)
                            } else {
                                i32::from(v)
                            }
                        };
                        let step = (ordered(a) - ordered(b)).abs();
                        assert!(step <= 1, "{} {w}x{h}: {a:#06x} {b:#06x}", algorithm.name());
                        differing += usize::from(step != 0);
                    }
                }
                assert!(
                    differing * 1000 <= 3 * host.size().pixels(),
                    "{} {w}x{h}: {differing} samples differ",
                    algorithm.name()
                );
            }
        }
    }
    // A finite sample beyond binary16 is a frame error, also in auto mode.
    let size = Size::new(33, 21).unwrap();
    let bright = CfaImage::<Linear>::new(
        Plane::new(size, vec![4e4; size.pixels()]).unwrap(),
        BayerPattern::Rggb,
    )
    .unwrap();
    let error = gpu
        .try_develop(&DWI, &bright, &LINEAR, &color, Output::Half)
        .err()
        .expect("out of range");
    assert!(error.downcast_ref::<SampleRangeError>().is_some());
    let auto = AutoBackend::with_gpu(Some(gpu));
    let error = auto
        .try_develop(&DWI, &bright, &LINEAR, &color, Output::Half)
        .err()
        .expect("out of range");
    assert!(error.downcast_ref::<SampleRangeError>().is_some());
    assert_eq!(auto.name(), "gpu");
}
#[test]
fn cache_accounting_never_waits_for_the_device() {
    use std::{sync::mpsc, time::Duration};
    let gpu = match VulkanBackend::new() {
        Ok(g) => g,
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            return;
        }
    };
    // A highlight solve or demosaic holds the one device lock. The
    // scheduler's cache accounting must still answer at once, so it can
    // never take part in a lock cycle with the device's holder.
    let held = gpu.lock_state("test");
    std::thread::scope(|scope| {
        let (done_tx, done_rx) = mpsc::channel();
        let gpu = &gpu;
        scope.spawn(move || {
            done_tx.send(gpu.cached_workspace_bytes()).unwrap();
        });
        let answered = done_rx.recv_timeout(Duration::from_secs(1));
        // Release before asserting so a regression fails without hanging.
        drop(held);
        assert_eq!(answered.expect("cache accounting waited for the device"), 0);
    });
}
#[test]
fn highlight_solves_keep_the_demosaic_workspace_and_reuse_pooled_buffers() {
    use vkraw_core::highlight::{HighlightReconstruction, RHI};
    let gpu = match VulkanBackend::new() {
        Ok(g) => g.with_memory_limit(256 * 1024 * 1024).unwrap(),
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            return;
        }
    };
    let size = Size::new(173, 121).unwrap();
    let pattern = BayerPattern::Grbg;
    let raw = Plane::from_fn(size, |x, y| {
        let l = if (40..130).contains(&x) && (30..90).contains(&y) {
            2.5
        } else {
            0.2 + 0.4 * x as f32 / 173.
        };
        (l * [1., 0.8, 0.55][pattern.channel(x, y)]).min(1.)
    });
    let restore = || {
        let mut image =
            CfaImage::<Linear>::new(Plane::new(size, raw.data().to_vec()).unwrap(), pattern)
                .unwrap();
        let area = vkraw_core::image::Rect::full(image.size());
        assert!(
            RHI.apply_cfa(
                &mut image,
                area,
                [1.; 3],
                [1.; 3],
                &vkraw_core::highlight::Solver::new(&gpu)
            )
            .unwrap()
            .is_some()
        );
        image.samples().to_vec()
    };
    gpu.demosaic(&DWI, &CfaImage::new(raw.clone(), pattern).unwrap())
        .unwrap();
    // Free bytes in the arena by owner.
    let owned = |owner| {
        let report = gpu.lock_state("test").borrow().arena.report();
        report
            .free
            .iter()
            .filter(|entry| entry.owner == owner)
            .map(|entry| entry.bytes as usize)
            .sum::<usize>()
    };
    let workspace = owned("demosaic");
    assert!(workspace > 0);
    let first = restore();
    // The solves may take free demosaic blocks in turn; nothing is evicted.
    let pooled = owned("laplacian");
    assert!(pooled > 0);
    assert!(gpu.cached_workspace_bytes() >= workspace);
    assert_eq!(gpu.cached_workspace_bytes(), owned("demosaic") + pooled);
    // The next demosaic finds its workspace again.
    timed_demosaic(&gpu, &DWI, &CfaImage::new(raw.clone(), pattern).unwrap());
    assert_eq!(gpu.last_benchmark_profile().unwrap().allocations, 0);
    // Pooled buffers produce the same bits as freshly allocated ones.
    assert_eq!(restore(), first);
    gpu.release_workspace();
    assert_eq!(gpu.cached_workspace_bytes(), 0);
    assert_eq!(restore(), first);
}
type Hook = Arc<dyn Fn() + Send + Sync>;
/// Test control over an execution between its submission and its download.
#[derive(Default)]
pub(crate) struct Hooks {
    submitted: Mutex<Option<Hook>>,
    /// The thread whose next download fails as a device fault would.
    fault: Mutex<Option<std::thread::ThreadId>>,
    /// The thread whose downloads fail as a frame's data would, until reset.
    decline: Mutex<Option<std::thread::ThreadId>>,
    /// Called once, by the next caller about to wait for the GPU lock.
    asking: Mutex<Option<Hook>>,
    /// Timestamp query sets created.
    pub(crate) query_sets: AtomicUsize,
    /// Every timestamp read fails, as a failed or timed-out map would.
    pub(crate) timestamps_fail: AtomicBool,
}
impl Hooks {
    /// Called by [`VulkanBackend::lock_state`] before it waits for the lock.
    pub(crate) fn asking(&self) {
        let hook = lock(&self.asking).take();
        if let Some(hook) = hook {
            hook();
        }
    }
    /// Called after an execution submits and releases the device lock.
    pub(crate) fn submitted(&self) {
        let hook = lock(&self.submitted).clone();
        if let Some(hook) = hook {
            hook();
        }
    }
    /// Fail the calling thread's download once, if a fault is injected.
    pub(crate) fn fault(&self) -> Result<()> {
        let mut fault = lock(&self.fault);
        if *fault == Some(std::thread::current().id()) {
            *fault = None;
            anyhow::bail!("injected device fault");
        }
        if *lock(&self.decline) == Some(std::thread::current().id()) {
            return Err(FrameError("injected nonfinite result".into()).into());
        }
        Ok(())
    }
}
/// Hold the next execution after its submission until the returned sender
/// fires; the receiver reports that it was reached.
fn hold_next_download(
    gpu: &VulkanBackend,
) -> (std::sync::mpsc::Receiver<()>, std::sync::mpsc::Sender<()>) {
    use std::sync::mpsc;
    let (reached_tx, reached_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel::<()>();
    let resume = Mutex::new(resume_rx);
    let held = AtomicBool::new(false);
    *lock(&gpu.hooks.submitted) = Some(Arc::new(move || {
        if !held.swap(true, Ordering::SeqCst) {
            reached_tx.send(()).unwrap();
            lock(&resume)
                .recv_timeout(std::time::Duration::from_secs(30))
                .unwrap();
        }
    }));
    (reached_rx, resume_tx)
}
/// While one frame copies out its download, the next records into a second
/// workspace. Both are charged as retained storage and kept afterwards;
/// a limit that cannot hold two keeps develops serial.
#[test]
fn overlapping_frames_record_into_two_charged_workspaces() {
    let Some(gpu) = test_gpu() else { return };
    let input = plan_input();
    let color = PixelColor::new([2., 1., 1.5], vkraw_core::color::matrix::IDENTITY);
    let develop = || {
        rgb(gpu
            .try_develop(&DWI, &input, &LOG, &color, Output::Float)
            .unwrap()
            .unwrap())
    };
    let reference = develop();
    let one = gpu.cached_workspace_bytes();
    assert!(one > 0);
    // A leased frame is charged its declaration, or its buffers if larger.
    let declared = device_working_bytes(input.size(), &DWI).unwrap();
    let charged = one.max(declared);
    assert_eq!(gpu.develop_lanes(input.size(), &DWI), 2);
    let (reached, resume) = hold_next_download(&gpu);
    let (first, second) = std::thread::scope(|scope| {
        let first = scope.spawn(develop);
        reached
            .recv_timeout(std::time::Duration::from_secs(30))
            .unwrap();
        {
            // The first frame's workspace is leased: retained, not evictable.
            let held = gpu.lock_state("test");
            let held = held.borrow();
            assert_eq!(
                (held.arena.leased_bytes(), held.arena.free_bytes()),
                (charged, 0)
            );
        }
        assert_eq!(gpu.cached_workspace_bytes(), charged);
        let second = develop();
        assert_eq!(gpu.cached_workspace_bytes(), charged + one);
        resume.send(()).unwrap();
        (first.join().unwrap(), second)
    });
    for image in [first, second] {
        for (a, b) in image.planes().iter().zip(reference.planes()) {
            assert_eq!(a.data(), b.data());
        }
    }
    {
        let held = gpu.lock_state("test");
        let held = held.borrow();
        assert_eq!(
            (held.arena.leased_bytes(), held.arena.free_bytes()),
            (0, 2 * one)
        );
    }
    assert_eq!(gpu.cached_workspace_bytes(), 2 * one);
    // A frame alone reuses one workspace; the other stays charged.
    develop();
    assert_eq!(gpu.cached_workspace_bytes(), 2 * one);
    gpu.release_workspace();
    assert_eq!(gpu.cached_workspace_bytes(), 0);
    let tight = gpu.with_memory_limit(one * 3 / 2).unwrap();
    assert_eq!(tight.develop_lanes(input.size(), &DWI), 1);
}
/// A device fault in one of two overlapping frames is that frame's alone:
/// it falls back to the host with its own mosaic, while the frame being
/// read back keeps its device result.
#[test]
fn a_fault_while_another_frame_is_read_back_falls_back_alone() {
    let Some(gpu) = test_gpu() else { return };
    let frame = |offset: f32| vkraw_core::raw::RawFrame {
        mosaic: CfaImage::new(
            Plane::from_fn(Size::new(241, 233).unwrap(), |x, y| {
                ((x * 17 + y * 29) % 41) as f32 / 23. + offset
            }),
            BayerPattern::Grbg,
        )
        .unwrap(),
        crop: vkraw_core::image::Rect::full(Size::new(241, 233).unwrap()),
        active_area: vkraw_core::image::Rect::full(Size::new(241, 233).unwrap()),
        source_orientation: vkraw_core::image::Orientation(1),
        applied_orientation: vkraw_core::image::Orientation(1),
        clipping: [1.; 3],
        white_level: 1.,
        lateral_ca: None,
        metadata: Default::default(),
        gpu_resident: None,
        trace: Default::default(),
    };
    let options = DevelopOptions {
        white_balance: vkraw_core::color::camera::WhiteBalance::None,
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    };
    let develop =
        |backend: &dyn ComputeBackend, offset| match vkraw_core::develop::develop_for_output(
            frame(offset),
            &options,
            backend,
            Output::Float,
        )
        .unwrap()
        .pixels
        {
            vkraw_core::develop::DevelopedPixels::Rgb(rgb) => rgb,
            _ => panic!("host RGB"),
        };
    let same = |a: &RgbImage<Linear>, b: &RgbImage<Linear>| {
        a.planes()
            .iter()
            .zip(b.planes())
            .all(|(a, b)| a.data() == b.data())
    };
    let on_device = develop(&gpu, 0.);
    let on_host = develop(&CpuBackend, 0.25);
    let auto = auto(gpu);
    let Some(gpu) = auto.gpu.as_ref() else {
        unreachable!()
    };
    let (reached, resume) = hold_next_download(gpu);
    let (first, second) = std::thread::scope(|scope| {
        let first = scope.spawn(|| develop(&auto, 0.));
        reached
            .recv_timeout(std::time::Duration::from_secs(30))
            .unwrap();
        *lock(&gpu.hooks.fault) = Some(std::thread::current().id());
        let second = develop(&auto, 0.25);
        // The fault disabled the device for the run, not the frame in flight.
        assert_eq!(auto.name(), "cpu");
        resume.send(()).unwrap();
        (first.join().unwrap(), second)
    });
    assert!(same(&first, &on_device));
    assert!(same(&second, &on_host));
    // Storage was discarded meanwhile: the leased workspace is not kept.
    assert_eq!(gpu.cached_workspace_bytes(), 0);
}
#[test]
fn retained_workspace_handles_shapes_patterns_algorithms_and_pressure() {
    {
        let gpu = match VulkanBackend::new() {
            Ok(g) => g,
            Err(e) => {
                assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
                return;
            }
        };
        for algorithm in [&RI as &dyn DemosaicAlgorithm, &MLRI, &GDWI, &DWI] {
            if !gpu.supports(algorithm) {
                continue;
            }
            for (w, h) in [
                (37, 29),
                (37, 29),
                (21, 19),
                (3, 5),
                (39, 31),
                (128, 128),
                (512, 30),
            ] {
                for pattern in [BayerPattern::Rggb, BayerPattern::Bggr] {
                    let size = Size::new(w, h).unwrap();
                    let input = CfaImage::new(
                        Plane::from_fn(size, |x, y| ((x * 13 + y * 7) % 29) as f32 / 31. - 0.1),
                        pattern,
                    )
                    .unwrap();
                    let actual = timed_demosaic(&gpu, algorithm, &input);
                    // Compare reused buffers with a fresh allocation in the
                    // fixed float32 arithmetic.
                    let profile = gpu.last_benchmark_profile().unwrap();
                    gpu.release_workspace();
                    let expected = gpu.demosaic(algorithm, &input).unwrap();
                    for (a, b) in actual.planes().iter().zip(expected.planes()) {
                        assert_eq!(a.data(), b.data(), "{} {w}x{h}", algorithm.name());
                    }
                    if profile.workspace_reused {
                        assert_eq!(profile.allocations, 0);
                        assert!(profile.reuses > 0);
                    }
                }
            }
            assert!(gpu.cached_workspace_bytes() > 0);
            gpu.trim_workspace(0, Size::new(2, 2).unwrap());
            assert_eq!(gpu.cached_workspace_bytes(), 0);
        }
    }
}
#[test]
fn float32_wide_hdr_keeps_requested_arithmetic_and_workspace() {
    let gpu = match VulkanBackend::new() {
        Ok(g) => g,
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            return;
        }
    };
    if !gpu.supports(&RI) {
        return;
    }
    let size = Size::new(7, 9).unwrap();
    for magnitude in [0.4, 2e4, 0.3] {
        let input = CfaImage::new(
            Plane::from_fn(size, |x, y| magnitude * (0.5 + ((x + y) % 3) as f32 * 0.01)),
            BayerPattern::Gbrg,
        )
        .unwrap();
        let actual = timed_demosaic(&gpu, &RI, &input);
        let expected = CpuBackend.demosaic(&RI, &input).unwrap();
        for (a, b) in actual
            .planes()
            .iter()
            .flat_map(|p| p.data())
            .zip(expected.planes().iter().flat_map(|p| p.data()))
        {
            assert!((a - b).abs() < 3e-3 * b.abs().max(1.));
        }
        let profile = gpu.last_benchmark_profile().unwrap();
        assert_eq!(profile.workspace_reused, magnitude != 0.4);
    }
}

#[test]
fn compensated_products_keep_the_rounding_residual_on_device() {
    let gpu = match VulkanBackend::new() {
        Ok(g) => g,
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            return;
        }
    };
    let input = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("compensation inputs"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let values = [0.12345679f32, 0.9876543f32, 1.0, 0.0];
    gpu.queue
        .write_buffer(&input, 0, bytemuck::cast_slice(&values));
    let output = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("compensation output"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let source = format!(
        "{}\n@group(0) @binding(0) var<storage,read> inputs:array<vec2<f32>>;\n@group(0) @binding(1) var<storage,read_write> output:array<vec4<f32>>;\nfn compensating_one()->f32 {{return inputs[1].x;}}\n@compute @workgroup_size(1) fn main() {{let v=inputs[0];let p=pair_product(v.x,v.y);var s=vec2(0.0);for(var i=0u;i<600;i+=1) {{s=pair_add(s,p);}}output[0]=vec4(p,s);}}",
        // Supply the identity mask through the otherwise unused input slot.
        include_str!("paired.wgsl").replace("params.width>>31", "bitcast<u32>(inputs[1].y)")
    );
    let module = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("compensation"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let pipeline = gpu
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("compensation"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("compensation"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mapped = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("compensation readback"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &mapped, 0, 16);
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    mapped.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        tx.send(r).unwrap();
    });
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    rx.recv().unwrap().unwrap();
    let data = mapped.slice(..).get_mapped_range();
    let out = bytemuck::cast_slice::<u8, f32>(&data);
    let expected = f64::from(values[0]) * f64::from(values[1]);
    assert!(
        (f64::from(out[0]) + f64::from(out[1]) - expected).abs() < 1e-14,
        "product residual: {out:?}"
    );
    assert!(
        (f64::from(out[2]) + f64::from(out[3]) - expected * 600.0).abs() < 1e-11,
        "compensated sum: {out:?}"
    );
}
#[test]
fn ri_profiling_covers_all_stages_without_changing_output() {
    let gpu = match VulkanBackend::new() {
        Ok(gpu) => gpu,
        Err(error) => {
            assert!(
                std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
                "{error:#}"
            );
            return;
        }
    };
    if !gpu.supports(&RI) {
        assert!(
            std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
            "required RI GPU unavailable"
        );
        return;
    }
    let size = Size::new(17, 19).unwrap();
    let input = CfaImage::new(
        Plane::from_fn(size, |x, y| 0.1 + ((x * 7 + y * 3) % 23) as f32 * 0.02),
        BayerPattern::Grbg,
    )
    .unwrap();
    let expected = CpuBackend.demosaic(&RI, &input).unwrap();
    let actual = timed_demosaic(&gpu, &RI, &input);
    for (a, b) in actual
        .planes()
        .iter()
        .flat_map(|p| p.data())
        .zip(expected.planes().iter().flat_map(|p| p.data()))
    {
        assert!((a - b).abs() < 1e-4 * b.abs().max(1.));
    }
    let profile = gpu.last_benchmark_profile().unwrap();
    // Two green directions of four filters and a difference pass, three
    // green finishes, then two chroma filters and finishes.
    let timed = gpu
        .device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY);
    assert_eq!(profile.stages.len(), if timed { 47 } else { 0 });
    assert_eq!(profile.processed_pixels, size.pixels());
    for phase in ["green/ri", "chroma/ri"] {
        assert!(!timed || profile.stages.iter().any(|s| s.name.starts_with(phase)));
    }
    if let Some(total) = profile.gpu_execution_ms {
        let sum: f64 = profile.stages.iter().map(|s| s.gpu_ms.unwrap()).sum();
        assert!(sum >= 0. && sum <= total * 1.01);
    }
}

#[test]
fn gpu_limit_failure_retries_and_disables_vulkan() {
    // MLRI's packed binding can fail even when a single f32 plane fits.
    for (algorithm, limit) in [
        (&GDWI as &dyn DemosaicAlgorithm, 64),
        (&MLRI, 128),
        (&RI, 128),
    ] {
        let gpu = match pollster::block_on(VulkanBackend::initialize(Some(limit))) {
            Ok(g) => g,
            Err(e) => {
                if std::env::var_os("VKRAW_REQUIRE_VULKAN").is_some() {
                    panic!("{e:#}");
                }
                return;
            }
        };
        let auto = AutoBackend::with_gpu(Some(gpu));
        let size = Size::new(5, 5).unwrap();
        let input = CfaImage::new(
            Plane::from_fn(size, |x, y| (x + y) as f32 / 13.),
            BayerPattern::Rggb,
        )
        .unwrap();
        assert_eq!(auto.name(), "gpu");
        assert_eq!(
            auto.working_bytes(size, algorithm).unwrap(),
            CpuBackend.working_bytes(size, algorithm).unwrap()
        );
        let actual = auto.demosaic(algorithm, &input).unwrap();
        let expected = CpuBackend.demosaic(algorithm, &input).unwrap();
        assert_eq!(auto.name(), "cpu");
        for (a, b) in actual.planes().iter().zip(expected.planes()) {
            assert_eq!(a.data(), b.data());
        }
    }
}
/// A nonfinite result is the frame's: the GPU's buffers survive it.
#[test]
fn a_nonfinite_frame_keeps_the_gpu_buffers() {
    let Some(gpu) = test_gpu() else { return };
    let size = Size::new(64, 48).unwrap();
    let frame = |value: f32| {
        let plane = Plane::from_fn(size, |x, _| if x % 2 == 0 { value } else { 0.3 });
        CfaImage::new(plane, BayerPattern::Rggb).unwrap()
    };
    gpu.demosaic(&DWI, &frame(0.3)).unwrap();
    let kept = gpu.cached_workspace_bytes();
    assert!(kept > 0);
    // Finite samples whose interpolation overflows.
    let error = gpu.demosaic(&DWI, &frame(f32::MAX)).unwrap_err();
    assert_eq!(classify(&error), Failure::Frame, "{error:#}");
    assert_eq!(gpu.cached_workspace_bytes(), kept);
}
/// `n` unconnected rows of a Laplacian system.
fn isolated_rows(n: usize) -> vkraw_core::laplacian::Hierarchy {
    let row = vkraw_core::laplacian::Row::<4> {
        diagonal: 1.,
        ..Default::default()
    };
    let xy = (0..n as i32).map(|x| [x, 0]).collect();
    vkraw_core::laplacian::Hierarchy::from_rows(vec![row; n], xy, vec![1.; n], 0., 1.).unwrap()
}
const SOLVE: vkraw_core::laplacian::Budget = vkraw_core::laplacian::Budget {
    max_iterations: 4,
    tolerance: 1e-3,
    guard: false,
};
/// The solve's declines as it raises them: a system beyond one binding is
/// the frame's, one beyond the memory limit is memory.
#[test]
fn laplacian_declines_classify_as_frame_and_memory() {
    let narrow = match pollster::block_on(VulkanBackend::initialize(Some(1024))) {
        Ok(g) => g,
        Err(e) => {
            assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{e:#}");
            return;
        }
    };
    let error = narrow
        .laplacian_solve(&isolated_rows(128), SOLVE, &mut Route::default())
        .unwrap_err();
    assert_eq!(classify(&error), Failure::Frame, "{error:#}");
    let Some(gpu) = test_gpu() else { return };
    let small = gpu.with_memory_limit(1024).unwrap();
    let error = small
        .laplacian_solve(&isolated_rows(128), SOLVE, &mut Route::default())
        .unwrap_err();
    assert_eq!(classify(&error), Failure::Memory, "{error:#}");
}

/// The lock counter charges a holder's hold to it and the time another
/// spent waiting behind it to the waiter.
#[test]
fn lock_stats_charge_holds_to_holders_and_waits_to_waiters() {
    let Some(gpu) = test_gpu() else { return };
    let before = gpu.lock_stats();
    let held = gpu.lock_state("holder");
    std::thread::scope(|scope| {
        let waiter = scope.spawn(|| drop(gpu.lock_state("waiter")));
        std::thread::sleep(Duration::from_millis(50));
        drop(held);
        waiter.join().unwrap();
    });
    let stats = gpu.lock_stats();
    let of = |holder| *stats.iter().find(|stat| stat.holder == holder).unwrap();
    let (holder, waiter) = (of("holder"), of("waiter"));
    assert!(before.iter().all(|stat| stat.holder != "holder"));
    assert_eq!((holder.acquisitions, waiter.acquisitions), (1, 1));
    assert!(holder.held >= Duration::from_millis(50) && holder.wait < Duration::from_millis(50));
    assert!(waiter.wait >= Duration::from_millis(40) && waiter.held < Duration::from_millis(40));
    assert_eq!(waiter.longest_wait, waiter.wait);
}

/// Taking the GPU lock again on the thread that holds it would hang: it
/// panics instead, naming the holder, and leaves the lock usable.
#[test]
fn relocking_on_the_holding_thread_panics_instead_of_hanging() {
    let Some(gpu) = test_gpu() else { return };
    let held = gpu.lock_state("outer");
    let relock = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        drop(gpu.lock_state("inner"));
    }));
    let message = relock.expect_err("relocking must panic");
    let message = message.downcast_ref::<String>().unwrap();
    assert!(
        message.contains("taken again") && message.contains("inner"),
        "{message}"
    );
    drop(held);
    drop(gpu.lock_state("after"));
}

/// The deadlock across threads that hung BRAW playback: the lock holder
/// gives work to a pool whose worker is already running a job that waits
/// for the lock. The stalled job reports the holder instead of waiting
/// forever, and the holder's work then runs.
#[test]
fn a_stalled_wait_for_the_lock_names_the_holder_instead_of_hanging() {
    let Some(mut gpu) = test_gpu() else { return };
    gpu.stall = Duration::from_millis(200);
    let gpu = &gpu;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let (report, reported) = std::sync::mpsc::channel();
    let held = gpu.lock_state("holder");
    // Queued first, so the pool's one worker takes it before the holder's
    // work and waits for the lock.
    pool.in_place_scope(|scope| {
        scope.spawn(|_| {
            let wait = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                drop(gpu.lock_state("stolen develop"))
            }));
            let message = wait.expect_err("a stalled wait must panic in tests");
            report.send(*message.downcast::<String>().unwrap()).unwrap();
        });
        let sum: u64 = pool.install(|| {
            use rayon::prelude::*;
            (0..1000u64).into_par_iter().sum()
        });
        assert_eq!(sum, 499_500);
        drop(held);
    });
    let message = reported.recv().unwrap();
    assert!(
        message.contains("stolen develop") && message.contains("holder: holder"),
        "{message}"
    );
    drop(gpu.lock_state("after"));
}

/// Host work under the GPU lock runs outside the caller's pool, and the
/// caller runs none of its pool's other jobs meanwhile: on a one-thread
/// pool, a job queued before the work cannot run until the work returns.
#[test]
fn host_work_keeps_the_callers_pool_jobs_waiting() {
    let Some(gpu) = test_gpu() else { return };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let queued = Arc::new(AtomicBool::new(false));
    let ran_during = pool.install(|| {
        let flag = queued.clone();
        pool.spawn(move || flag.store(true, Ordering::SeqCst));
        gpu.host(|| {
            use rayon::prelude::*;
            let total: u64 = (0..1_000_000u64).into_par_iter().sum();
            assert_eq!(total, 499_999_500_000);
            std::thread::sleep(Duration::from_millis(20));
            queued.load(Ordering::SeqCst)
        })
    });
    assert!(
        !ran_during,
        "a job of the caller's pool ran during host work"
    );
}

/// A 241x233 Bayer frame that develops on every route.
fn trace_frame() -> vkraw_core::raw::RawFrame {
    let size = Size::new(241, 233).unwrap();
    vkraw_core::raw::RawFrame {
        mosaic: plan_input(),
        crop: vkraw_core::image::Rect::full(size),
        active_area: vkraw_core::image::Rect::full(size),
        source_orientation: vkraw_core::image::Orientation(1),
        applied_orientation: vkraw_core::image::Orientation(1),
        clipping: [1.; 3],
        white_level: 1.,
        lateral_ca: None,
        metadata: Default::default(),
        gpu_resident: None,
        trace: Default::default(),
    }
}
/// The developed frame's trace under `options` on `backend`.
fn trace_of(
    frame: vkraw_core::raw::RawFrame,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
) -> vkraw_core::trace::Trace {
    vkraw_core::develop::develop_for_output(frame, options, backend, Output::Half)
        .unwrap()
        .trace
}
fn ran(trace: &vkraw_core::trace::Trace, step: &str) -> (Ran, String) {
    let step = trace
        .step(step)
        .unwrap_or_else(|| panic!("no {step} in {trace:#?}"));
    (step.ran, step.note.clone().unwrap_or_default())
}
use vkraw_core::trace::Ran;
/// Each route records where the demosaic ran: the whole frame on the GPU,
/// GPU tiles after the whole frame ran out of memory, and the CPU after
/// the GPU declined the frame or ran out of memory, with the reason.
#[test]
fn a_frame_records_where_its_demosaic_ran() {
    let Some(gpu) = test_gpu() else { return };
    let options = DevelopOptions {
        white_balance: vkraw_core::color::camera::WhiteBalance::None,
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    };
    let algorithm = options.algorithm.clone();
    let whole = device_working_bytes(plan_input().size(), algorithm.as_ref()).unwrap();
    let roomy = auto(gpu);
    let trace = trace_of(trace_frame(), &options, &roomy);
    assert_eq!(ran(&trace, "demosaic + colour"), (Ran::Gpu, String::new()));
    assert!(trace.step("demosaic").is_none() && trace.step("colour").is_none());

    let tight = auto(
        VulkanBackend::new()
            .unwrap()
            .with_memory_limit(whole / 3)
            .unwrap(),
    );
    let (where_, note) = ran(
        &trace_of(trace_frame(), &options, &tight),
        "demosaic + colour",
    );
    assert_eq!(where_, Ran::GpuTiles);
    assert!(note.contains("whole frame out of GPU memory"), "{note}");

    let starved = auto(VulkanBackend::new().unwrap().with_memory_limit(1).unwrap());
    let trace = trace_of(trace_frame(), &options, &starved);
    let (where_, note) = ran(&trace, "demosaic");
    assert_eq!(where_, Ran::Cpu);
    assert!(note.contains("out of memory"), "{note}");
    assert_eq!(ran(&trace, "colour").0, Ran::Cpu);

    // A fresh backend: the fused route and the host demosaic each decline,
    // two consecutive frame failures, one short of disabling the GPU.
    let declining = auto(VulkanBackend::new().unwrap());
    let Some(gpu) = declining.gpu.as_ref() else {
        unreachable!()
    };
    *lock(&gpu.hooks.decline) = Some(std::thread::current().id());
    let trace = trace_of(trace_frame(), &options, &declining);
    *lock(&gpu.hooks.decline) = None;
    let (where_, note) = ran(&trace, "demosaic");
    assert_eq!(where_, Ran::Cpu);
    assert!(note.contains("declined this frame"), "{note}");
    assert_eq!(declining.frame_failures.load(Ordering::Relaxed), 2);
    assert_eq!(declining.name(), "gpu");

    let trace = trace_of(trace_frame(), &options, &AutoBackend::cpu_only());
    assert_eq!(ran(&trace, "demosaic"), (Ran::Cpu, String::new()));
}
/// With the axial pass and RHI, the pass and the highlight solve run on
/// the GPU, the finish on the host; the steps fit in the frame's times.
#[test]
fn a_frame_records_the_gpu_axial_pass_and_highlight_solve() {
    let Some(gpu) = test_gpu() else { return };
    // A clipped disc for RHI to repair.
    let frame = vkraw_core::raw::RawFrame {
        mosaic: CfaImage::new(
            Plane::from_fn(Size::new(241, 233).unwrap(), |x, y| {
                let (dx, dy) = (x as f32 - 120., y as f32 - 116.);
                let level = 1.4 - (dx * dx + dy * dy).sqrt() / 60.;
                level.clamp(0.05, 1.) * (0.6 + 0.4 * ((x + y) % 2) as f32)
            }),
            BayerPattern::Grbg,
        )
        .unwrap(),
        ..trace_frame()
    };
    let options = DevelopOptions {
        white_balance: vkraw_core::color::camera::WhiteBalance::None,
        axial_ca: Some(vkraw_core::axial_ca::Settings::default()),
        ..Default::default()
    };
    let developed =
        vkraw_core::develop::develop_for_output(frame, &options, &auto(gpu), Output::Half).unwrap();
    let trace = &developed.trace;
    assert_eq!(ran(trace, "axial CA").0, Ran::Gpu, "{trace:#?}");
    assert_eq!(ran(trace, "highlight solve").0, Ran::Gpu, "{trace:#?}");
    assert_eq!(ran(trace, "highlight finish").0, Ran::Cpu);
    assert_eq!(ran(trace, "demosaic + colour").0, Ran::Gpu);
    let total = developed.demosaic_time
        + developed.color_time
        + developed.highlight_time.unwrap_or_default();
    assert!(trace.time() <= total, "{trace:#?} {total:?}");
}
/// An X-Trans frame demosaics on the GPU's X-Trans kernel; its axial pass
/// follows the demosaic on the host, and so does colour.
#[test]
fn an_xtrans_frame_records_its_routes() {
    let Some(gpu) = test_gpu() else { return };
    let pattern =
        vkraw_core::image::XTransPattern::from_name("GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG")
            .unwrap();
    let size = Size::new(240, 234).unwrap();
    let frame = || vkraw_core::raw::RawFrame {
        mosaic: CfaImage::new(
            Plane::from_fn(size, |x, y| ((x * 7 + y * 3) % 11) as f32 / 11.),
            pattern,
        )
        .unwrap(),
        crop: vkraw_core::image::Rect::full(size),
        active_area: vkraw_core::image::Rect::full(size),
        ..trace_frame()
    };
    let options = DevelopOptions {
        white_balance: vkraw_core::color::camera::WhiteBalance::None,
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    };
    let auto = auto(gpu);
    assert_eq!(
        ran(&trace_of(frame(), &options, &auto), "demosaic + colour").0,
        Ran::Gpu
    );
    let axial = DevelopOptions {
        axial_ca: Some(vkraw_core::axial_ca::Settings::default()),
        ..options
    };
    let trace = trace_of(frame(), &axial, &auto);
    assert_eq!(ran(&trace, "demosaic").0, Ran::Gpu, "{trace:#?}");
    assert_eq!(ran(&trace, "axial CA").0, Ran::Cpu);
    assert_eq!(ran(&trace, "colour").0, Ran::Cpu);
}
/// After a device fault disables the GPU, the faulting frame's demosaic
/// records the failure, and every later frame's routes record that the GPU
/// was disabled earlier, and why.
#[test]
fn frames_after_the_gpu_is_disabled_record_why() {
    let Some(gpu) = test_gpu() else { return };
    let options = DevelopOptions {
        white_balance: vkraw_core::color::camera::WhiteBalance::None,
        axial_ca: Some(vkraw_core::axial_ca::Settings::default()),
        ..Default::default()
    };
    let auto = auto(gpu);
    let Some(gpu) = auto.gpu.as_ref() else {
        unreachable!()
    };
    *lock(&gpu.hooks.fault) = Some(std::thread::current().id());
    let trace = trace_of(trace_frame(), &options, &auto);
    assert_eq!(auto.name(), "cpu");
    let (where_, note) = ran(&trace, "demosaic");
    assert_eq!(where_, Ran::Cpu);
    assert!(
        note.starts_with("GPU failed (") && note.contains("injected device fault"),
        "{note}"
    );
    let trace = trace_of(trace_frame(), &options, &auto);
    for step in ["axial CA", "demosaic"] {
        let (where_, note) = ran(&trace, step);
        assert_eq!(where_, Ran::Cpu);
        assert!(
            note.starts_with("GPU disabled earlier: develop failed (")
                && note.contains("injected device fault"),
            "{step}: {note}"
        );
    }
}
/// The fused lateral CA route has no tiles: a whole frame out of GPU memory
/// is left to the host at once, and the route says why.
#[test]
fn an_untiled_route_out_of_memory_keeps_the_reason() {
    if test_gpu().is_none() {
        return;
    }
    let input = plan_input();
    let whole = device_working_bytes(input.size(), &DWI).unwrap();
    let tight = auto(
        VulkanBackend::new()
            .unwrap()
            .with_memory_limit(whole / 3)
            .unwrap(),
    );
    let color = PixelColor::new([2., 1., 1.5], vkraw_core::color::matrix::IDENTITY);
    let size = input.size();
    let correction = vkraw_core::lateral_ca::Correction {
        area: vkraw_core::image::Rect::full(size),
        centre: [(size.width - 1) as f32 / 2., (size.height - 1) as f32 / 2.],
        radius: (size.width as f32 / 2.).hypot(size.height as f32 / 2.),
        settings: Default::default(),
        source: Default::default(),
    };
    let mut route = Route::default();
    let developed = tight
        .try_develop_lateral_ca(
            &DWI,
            &input,
            &LOG,
            &color,
            Output::Float,
            correction,
            &mut route,
        )
        .unwrap();
    assert!(developed.is_none());
    assert_eq!(route.ran, Ran::Cpu);
    let note = route.note.unwrap_or_default();
    assert!(note.starts_with("GPU out of memory ("), "{note}");
    assert_eq!(tight.name(), "gpu");
}

/// The steps of `trace` that ran on the GPU, each with its detail.
fn gpu_steps(
    trace: &vkraw_core::trace::Trace,
) -> Vec<(&'static str, vkraw_core::trace::GpuDetail)> {
    trace
        .steps
        .iter()
        .filter(|step| step.ran == Ran::Gpu)
        .map(|step| {
            let detail = step
                .gpu
                .unwrap_or_else(|| panic!("{} ran on the GPU without detail", step.name));
            (step.name, detail)
        })
        .collect()
}
fn query_sets(gpu: &AutoBackend) -> usize {
    gpu.gpu
        .as_ref()
        .unwrap()
        .hooks
        .query_sets
        .load(Ordering::Relaxed)
}
/// A frame that asked for GPU timing carries the GPU's execution time on
/// the axial pass, the highlight solve and the demosaic; one that did not
/// creates no query set and carries none. Both carry the always-on detail:
/// the axial pass uploads the mosaic, which the demosaic claims.
#[test]
fn only_a_frame_that_asks_for_gpu_timing_is_timed() {
    let Some(gpu) = test_gpu() else { return };
    let supported = gpu
        .device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY);
    let size = Size::new(241, 233).unwrap();
    let frame = || vkraw_core::raw::RawFrame {
        mosaic: CfaImage::new(
            Plane::from_fn(size, |x, y| {
                let (dx, dy) = (x as f32 - 120., y as f32 - 116.);
                let level = 1.4 - (dx * dx + dy * dy).sqrt() / 60.;
                level.clamp(0.05, 1.) * (0.6 + 0.4 * ((x + y) % 2) as f32)
            }),
            BayerPattern::Grbg,
        )
        .unwrap(),
        ..trace_frame()
    };
    let untimed = DevelopOptions {
        white_balance: vkraw_core::color::camera::WhiteBalance::None,
        axial_ca: Some(vkraw_core::axial_ca::Settings::default()),
        ..Default::default()
    };
    let auto = auto(gpu);
    let trace = trace_of(frame(), &untimed, &auto);
    let steps = gpu_steps(&trace);
    let names: Vec<_> = steps.iter().map(|(name, _)| *name).collect();
    assert_eq!(
        names,
        ["axial CA", "highlight solve", "demosaic + colour"],
        "{trace:#?}"
    );
    assert!(steps.iter().all(|(_, d)| d.execution.is_none()));
    assert_eq!(query_sets(&auto), 0);
    let plane = size.pixels() as u64 * 4;
    let [(_, axial), (_, solve), (_, demosaic)] = steps[..] else {
        unreachable!()
    };
    assert_eq!((axial.uploaded, axial.claimed), (plane, 0));
    assert!(solve.uploaded > 0 && solve.claimed == 0);
    // The demosaic claims the corrected mosaic and uploads the repairs.
    assert_eq!(demosaic.claimed, plane);
    assert!(demosaic.uploaded < plane);

    let timed = DevelopOptions {
        gpu_timing: true,
        ..untimed
    };
    let trace = trace_of(frame(), &timed, &auto);
    let steps = gpu_steps(&trace);
    assert_eq!(steps.len(), 3, "{trace:#?}");
    for (name, detail) in steps {
        assert_eq!(detail.execution.is_some(), supported, "{name}");
    }
    // A query set for each timed GPU call: the step's solves may be several.
    assert_eq!(query_sets(&auto) >= 3, supported);
}
#[path = "../../../tests/support/dng.rs"]
#[allow(dead_code)]
mod dng;
/// A batch asked for GPU timing is never timed: its frames create no query
/// set while a timed preview on the same backend is between its submission
/// and its download, and their details stay their own, untimed, while the
/// preview's is timed.
#[test]
fn a_batch_is_never_timed_beside_a_timed_preview() {
    let Some(gpu) = test_gpu() else { return };
    let supported = gpu
        .device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY);
    let options = DevelopOptions {
        white_balance: vkraw_core::color::camera::WhiteBalance::None,
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        gpu_timing: true,
        ..Default::default()
    };
    let directory = std::env::temp_dir().join(format!(
        "vkraw-gpu-timing-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    let jobs: Vec<_> = (0..3)
        .map(|i| {
            let input = directory.join(format!("{i}.dng"));
            std::fs::write(&input, dng::fixture_with_size(64, 48)).unwrap();
            scheduling::Job {
                input: input.as_path().into(),
                output: directory.join(format!("{i}.exr")),
            }
        })
        .collect();
    let auto = auto(gpu);
    let Some(gpu) = auto.gpu.as_ref() else {
        unreachable!()
    };
    let (reached, resume) = hold_next_download(gpu);
    let (preview, batch) = std::thread::scope(|scope| {
        let preview = scope.spawn(|| trace_of(trace_frame(), &options, &auto));
        reached
            .recv_timeout(std::time::Duration::from_secs(30))
            .unwrap();
        let batch = scheduling::run(
            &jobs,
            &options,
            &ExrSettings::default(),
            &scheduling::ScheduleOptions::default(),
            &auto,
        )
        .unwrap();
        // The preview's query set alone, while it is still held.
        assert_eq!(query_sets(&auto), usize::from(supported));
        resume.send(()).unwrap();
        (preview.join().unwrap(), batch)
    });
    std::fs::remove_dir_all(&directory).unwrap();
    assert_eq!(query_sets(&auto), usize::from(supported));
    for frame in &batch.frames {
        let timings = frame.result.as_ref().unwrap();
        let steps = gpu_steps(&timings.trace);
        assert!(!steps.is_empty(), "{:#?}", timings.trace);
        assert!(
            steps
                .iter()
                .all(|(_, d)| d.execution.is_none() && d.uploaded > 0)
        );
    }
    let steps = gpu_steps(&preview);
    assert_eq!(steps.len(), 1, "{preview:#?}");
    assert_eq!(steps[0].1.execution.is_some(), supported);
}
/// A frame's lock wait is its own: a develop that waited for a lock held
/// elsewhere reports at least that wait, and the next, uncontended one
/// reports a shorter wait.
#[test]
fn a_frame_reports_its_own_lock_wait() {
    let Some(gpu) = test_gpu() else { return };
    let options = DevelopOptions {
        white_balance: vkraw_core::color::camera::WhiteBalance::None,
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    };
    let auto = auto(gpu);
    let Some(gpu) = auto.gpu.as_ref() else {
        unreachable!()
    };
    let held = std::time::Duration::from_millis(50);
    let lock_wait = |trace: &vkraw_core::trace::Trace| {
        let steps = gpu_steps(trace);
        assert_eq!(steps.len(), 1, "{trace:#?}");
        steps[0].1.lock_wait
    };
    let waited = std::thread::scope(|scope| {
        let guard = gpu.lock_state("test");
        let (asking_tx, asking) = std::sync::mpsc::channel();
        *lock(&gpu.hooks.asking) = Some(Arc::new(move || asking_tx.send(()).unwrap()));
        let develop = scope.spawn(|| trace_of(trace_frame(), &options, &auto));
        asking
            .recv_timeout(std::time::Duration::from_secs(30))
            .unwrap();
        std::thread::sleep(held);
        drop(guard);
        develop.join().unwrap()
    });
    let alone = trace_of(trace_frame(), &options, &auto);
    assert!(lock_wait(&waited) >= held, "{waited:#?}");
    assert!(lock_wait(&alone) < held, "{alone:#?}");
}
/// A failure of the timing alone is not the frame's or the GPU's: the
/// frame's GPU steps keep their results without an execution time, and the
/// GPU stays enabled.
#[test]
fn a_failed_timestamp_read_leaves_the_frame_untimed() {
    let Some(gpu) = test_gpu() else { return };
    if !gpu
        .device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY)
    {
        return;
    }
    gpu.hooks.timestamps_fail.store(true, Ordering::Relaxed);
    let frame = vkraw_core::raw::RawFrame {
        mosaic: CfaImage::new(
            Plane::from_fn(Size::new(241, 233).unwrap(), |x, y| {
                let (dx, dy) = (x as f32 - 120., y as f32 - 116.);
                let level = 1.4 - (dx * dx + dy * dy).sqrt() / 60.;
                level.clamp(0.05, 1.) * (0.6 + 0.4 * ((x + y) % 2) as f32)
            }),
            BayerPattern::Grbg,
        )
        .unwrap(),
        ..trace_frame()
    };
    let options = DevelopOptions {
        white_balance: vkraw_core::color::camera::WhiteBalance::None,
        axial_ca: Some(vkraw_core::axial_ca::Settings::default()),
        gpu_timing: true,
        ..Default::default()
    };
    let auto = auto(gpu);
    let trace = trace_of(frame, &options, &auto);
    let steps = gpu_steps(&trace);
    let names: Vec<_> = steps.iter().map(|(name, _)| *name).collect();
    assert_eq!(
        names,
        ["axial CA", "highlight solve", "demosaic + colour"],
        "{trace:#?}"
    );
    assert!(steps.iter().all(|(_, d)| d.execution.is_none()));
    assert_eq!(auto.name(), "gpu");
}
/// A timed frame takes the route an untimed one takes: its timestamp
/// buffers are not part of its declared workspace, so at a limit the
/// untimed frame just fits, the timed one runs whole too.
#[test]
fn timing_does_not_change_a_frames_route() {
    if test_gpu().is_none() {
        return;
    }
    let untimed = DevelopOptions {
        white_balance: vkraw_core::color::camera::WhiteBalance::None,
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    };
    let whole = device_working_bytes(plan_input().size(), untimed.algorithm.as_ref()).unwrap();
    let ran = |options: &DevelopOptions| {
        let fitted = auto(
            VulkanBackend::new()
                .unwrap()
                .with_memory_limit(whole)
                .unwrap(),
        );
        ran(
            &trace_of(trace_frame(), options, &fitted),
            "demosaic + colour",
        )
        .0
    };
    assert_eq!(ran(&untimed), Ran::Gpu);
    let timed = DevelopOptions {
        gpu_timing: true,
        ..untimed.clone()
    };
    assert_eq!(ran(&timed), Ran::Gpu);
}
#[test]
fn window_sharing_allows_integrated_metal_and_refuses_integrated_vulkan_and_cpu() {
    use wgpu::{Backend, DeviceType};
    assert!(is_shareable(
        Backend::Metal,
        Backend::Metal,
        DeviceType::IntegratedGpu
    ));
    assert!(is_shareable(
        Backend::Metal,
        Backend::Metal,
        DeviceType::DiscreteGpu
    ));
    assert!(is_shareable(
        Backend::Metal,
        Backend::Metal,
        DeviceType::VirtualGpu
    ));
    assert!(!is_shareable(
        Backend::Metal,
        Backend::Metal,
        DeviceType::Cpu
    ));
    assert!(is_shareable(
        Backend::Vulkan,
        Backend::Vulkan,
        DeviceType::DiscreteGpu
    ));
    assert!(is_shareable(
        Backend::Vulkan,
        Backend::Vulkan,
        DeviceType::VirtualGpu
    ));
    assert!(!is_shareable(
        Backend::Vulkan,
        Backend::Vulkan,
        DeviceType::IntegratedGpu
    ));
    assert!(!is_shareable(
        Backend::Vulkan,
        Backend::Vulkan,
        DeviceType::Cpu
    ));
    assert!(!is_shareable(
        Backend::Vulkan,
        Backend::Metal,
        DeviceType::IntegratedGpu
    ));
    assert!(!is_shareable(
        Backend::Metal,
        Backend::Vulkan,
        DeviceType::DiscreteGpu
    ));
}
/// Backends built on one device the window created (two settings, two
/// backends) both develop on it, as a backend on its own device does.
#[test]
fn backends_share_a_window_device() {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: crate::api().unwrap().into(),
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()));
    let Some((adapter, descriptor)) = adapter
        .ok()
        .and_then(|a| SharedGpu::window_descriptor(&a).map(|d| (a, d)))
    else {
        assert!(
            std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
            "no shareable adapter"
        );
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&descriptor)).unwrap();
    let shared = SharedGpu::from_window(adapter, device, queue);
    let input = plan_input();
    let encoded = transfer::encode_bayer(
        CfaImage::new(
            Plane::new(input.size(), input.samples().to_vec()).unwrap(),
            input.pattern,
        )
        .unwrap(),
        &LOG,
    );
    let own = VulkanBackend::new().unwrap();
    let expected = own.demosaic(&DWI, &encoded).unwrap();
    for _ in 0..2 {
        let gpu = VulkanBackend::with_shared(&shared).unwrap();
        let actual = gpu.demosaic(&DWI, &encoded).unwrap();
        assert_eq!(gpu.name(), "gpu");
        for (a, b) in actual.planes().iter().zip(expected.planes()) {
            assert_eq!(a.data(), b.data());
        }
    }
}
/// Every level of `image`, read back as f32 RGBA rows.
fn read_levels(gpu: &VulkanBackend, image: &ResidentImage) -> Vec<(u32, u32, Vec<[f32; 4]>)> {
    image
        .levels
        .iter()
        .map(|texture| {
            let size = texture.size();
            let row = (size.width * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: u64::from(row * size.height),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                texture.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(row),
                        rows_per_image: None,
                    },
                },
                size,
            );
            gpu.queue.submit([encoder.finish()]);
            buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, |r| r.unwrap());
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            let bytes = buffer.slice(..).get_mapped_range();
            let texels = (0..size.height as usize)
                .flat_map(|y| {
                    let start = y * row as usize;
                    bytes[start..start + size.width as usize * 8]
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|t| {
                            std::array::from_fn(|c| {
                                half::f16::from_le_bytes([t[2 * c], t[2 * c + 1]]).to_f32()
                            })
                        })
                        .collect::<Vec<[f32; 4]>>()
                })
                .collect();
            (size.width, size.height, texels)
        })
        .collect()
}
/// A develop kept on the GPU holds the f32 develop's samples, rounded to
/// half, with the host pyramid's level sizes and means.
#[test]
fn a_develop_kept_on_the_gpu_matches_the_host_readback() {
    let Some(gpu) = test_gpu() else { return };
    let size = Size::new(241, 133).unwrap();
    let input = CfaImage::new(
        Plane::from_fn(size, |x, y| ((x * 17 + y * 29) % 41) as f32 / 46. + 0.02),
        BayerPattern::Grbg,
    )
    .unwrap();
    let color = PixelColor::new([2., 1., 1.5], vkraw_core::color::matrix::IDENTITY);
    let develop = |output| {
        gpu.try_develop(&DWI, &input, &LOG, &color, output)
            .unwrap()
            .unwrap()
    };
    let Developed::Rgb(host) = develop(Output::Float) else {
        panic!("f32 output")
    };
    let Developed::Gpu(kept) = develop(Output::Gpu) else {
        panic!("kept on the GPU")
    };
    assert_eq!(kept.size, size);
    let image = kept.image.downcast_ref::<ResidentImage>().unwrap();
    assert_eq!(kept.bytes, resident_bytes(size));
    let levels = read_levels(&gpu, image);
    let sizes: Vec<_> = levels.iter().map(|(w, h, _)| (*w, *h)).collect();
    assert_eq!(sizes[..3], [(241, 133), (121, 67), (61, 34)]);
    assert_eq!(sizes.last(), Some(&(1, 1)));
    let (_, _, level0) = &levels[0];
    for (i, texel) in level0.iter().enumerate() {
        for (c, plane) in host.planes().iter().enumerate() {
            let expected = half::f16::from_f32(plane.data()[i]).to_f32();
            assert!(
                (texel[c] - expected).abs() <= expected.abs() * 1e-3,
                "{i} {c}"
            );
        }
        assert_eq!(texel[3], 1.);
    }
    // Level 1 is the mean of each 2x2 block of level 0 (one column at the
    // odd right edge).
    let (w1, _, level1) = &levels[1];
    let at = |x: usize, y: usize| level0[y * 241 + x];
    let mean = (at(240, 0)[0] + at(240, 1)[0]) / 2.;
    assert!((level1[120][0] - mean).abs() <= mean * 2e-3);
    let mean = (at(0, 0)[1] + at(1, 0)[1] + at(0, 1)[1] + at(1, 1)[1]) / 4.;
    assert!((level1[0][1] - mean).abs() <= mean * 2e-3);
    assert_eq!(*w1, 121);
}
/// Kept frames count against a fixed device budget while they live, and a
/// frame whose levels would not fit it is read back instead.
#[test]
fn kept_frames_are_charged_until_dropped() {
    let Some(gpu) = test_gpu() else { return };
    let size = Size::new(241, 133).unwrap();
    let input = CfaImage::new(
        Plane::from_fn(size, |x, y| ((x * 17 + y * 29) % 41) as f32 / 46. + 0.02),
        BayerPattern::Grbg,
    )
    .unwrap();
    let color = PixelColor::new([2., 1., 1.5], vkraw_core::color::matrix::IDENTITY);
    let develop = || {
        gpu.try_develop(&DWI, &input, &LOG, &color, Output::Gpu)
            .unwrap()
            .unwrap()
    };
    let limit = gpu.memory_limit(gpu.retained_bytes(), false);
    let Developed::Gpu(kept) = develop() else {
        panic!("kept on the GPU")
    };
    assert_eq!(gpu.resident.load(Ordering::Relaxed), kept.bytes);
    assert_eq!(
        gpu.memory_limit(gpu.retained_bytes(), false),
        limit - kept.bytes
    );
    let Developed::Gpu(second) = develop() else {
        panic!("kept on the GPU")
    };
    assert_eq!(gpu.resident.load(Ordering::Relaxed), 2 * kept.bytes);
    drop((kept, second));
    assert_eq!(gpu.resident.load(Ordering::Relaxed), 0);
    assert!(gpu.can_keep(size));
    // The largest texture the device takes, whose levels exceed the 1 GiB
    // budget on any device that takes 16384 (11.4 bytes a pixel).
    let side = gpu.limits.max_texture_dimension_2d as usize;
    let large = Size::new(side, side).unwrap();
    if resident_bytes(large) > limit {
        assert!(!gpu.can_keep(large));
    }
}
/// Packing turns the planes to the output orientation, marks nonfinite
/// samples and every coarser sample over them, and clamps to binary16.
#[test]
fn a_kept_frame_is_turned_marked_and_clamped() {
    let Some(gpu) = test_gpu() else { return };
    let size = Size::new(3, 2).unwrap();
    // Stored rows: 0 1 2 / 3 4 5, red only; sample 4 is NaN, 5 too large.
    let red = [0., 1., 2., 3., f32::NAN, 1e6];
    let zeros = [0f32; 6];
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    let plane = |data: &[f32]| {
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (data.len() * 4) as u64,
            usage,
            mapped_at_creation: false,
        });
        gpu.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(data));
        buffer
    };
    let planes = [plane(&red), plane(&zeros), plane(&zeros)];
    let image = {
        let guard = gpu.lock_state("test");
        let state: &State = &guard;
        state.borrow_mut().open_test_frame();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let image = gpu
            .dispatch_present(state, &mut encoder, planes.each_ref(), size, Orientation(6))
            .unwrap();
        gpu.queue.submit([encoder.finish()]);
        image
    };
    let levels = read_levels(&gpu, &image);
    // Orientation 6 turns 3x2 into 2x3: output (x, y) shows stored
    // (y, h - 1 - x).
    let (w, h, level0) = &levels[0];
    assert_eq!((*w, *h), (2, 3));
    let red_at = |x: usize, y: usize| level0[y * 2 + x];
    assert_eq!(red_at(0, 0)[0], 3.);
    assert_eq!(red_at(1, 0)[0], 0.);
    assert_eq!(red_at(0, 1), [0.; 4], "NaN is marked");
    assert_eq!(red_at(1, 1)[0], 1.);
    assert_eq!(red_at(0, 2)[0], 65504., "clamped to binary16");
    assert_eq!(red_at(1, 2)[0], 2.);
    let (_, _, level1) = &levels[1];
    assert_eq!(level1[0], [0.; 4], "a block over a NaN is marked");
    assert_eq!(levels.len(), 3);
}

/// A submission of `passes` slow compute passes, for tests that need the
/// device busy for a while.
fn submit_slow_work(gpu: &VulkanBackend, passes: u32) -> wgpu::SubmissionIndex {
    const SOURCE: &str = "
        @group(0) @binding(0) var<storage, read_write> data: array<f32>;
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            var x = data[id.x];
            for (var i = 0u; i < 4096u; i++) {
                x = fract(x * 1.0001 + 0.37);
            }
            data[id.x] = x;
        }";
    const CELLS: u32 = 1 << 20;
    let layout = crate::gpu::layout(&gpu.device, "slow", &[crate::gpu::Binding::Write]);
    let [pipeline] = crate::gpu::pipelines(&gpu.device, &layout, "slow", SOURCE, ["main"]);
    let data = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("slow"),
        size: u64::from(CELLS) * 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("slow"),
        layout: &layout,
        entries: &crate::gpu::entries(&[&data]),
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    for _ in 0..passes {
        crate::gpu::dispatch(
            &mut encoder,
            "slow",
            &pipeline,
            &group,
            &[],
            [CELLS / 64, 1],
        );
    }
    gpu.queue.submit([encoder.finish()])
}

/// The window draws with the device that develops. wgpu holds a device lock
/// for as long as a thread blocks in a wait, and every submission needs
/// that lock, so a develop's wait must not keep the window's submissions
/// (its every repaint) from going through.
#[test]
fn a_wait_for_the_device_lets_other_threads_submit() {
    let Some(gpu) = test_gpu() else { return };
    let gpu = &gpu;
    // Enough passes to keep the device busy for a while on any adapter.
    let mut passes = 1;
    let busy = loop {
        let started = Instant::now();
        gpu.wait(submit_slow_work(gpu, passes)).unwrap();
        let busy = started.elapsed();
        if busy >= Duration::from_millis(400) {
            break busy;
        }
        passes *= 2;
    };
    let waiting = AtomicBool::new(true);
    let longest = std::thread::scope(|scope| {
        let submission = submit_slow_work(gpu, passes);
        scope.spawn(|| {
            gpu.wait(submission).unwrap();
            waiting.store(false, Ordering::SeqCst);
        });
        let mut longest = Duration::ZERO;
        while waiting.load(Ordering::SeqCst) {
            let started = Instant::now();
            gpu.queue.submit([]);
            longest = longest.max(started.elapsed());
            std::thread::sleep(Duration::from_millis(1));
        }
        longest
    });
    assert!(
        longest < busy / 4,
        "a submission took {longest:.1?} while another thread waited {busy:.1?} for the device"
    );
}
