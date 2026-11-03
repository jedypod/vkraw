use super::*;
use crate::auto::fallback_working_bytes;
use std::sync::atomic::AtomicBool;
use vkraw_core::{
    algorithms::{DWI, GDWI, MLRI, RI},
    develop::DevelopOptions,
    encoding::ExrSettings,
    image::{BayerPattern, CfaKind},
    memory::MemoryPolicy,
    scheduling,
    transfer::{self, DemosaicTransfer, LINEAR, LOG},
};
use vkraw_core::{backend::CpuBackend, tiling::MemoryLimitedBackend};

/// Every per-algorithm estimate, pinned before the descriptor refactor:
/// halo, then (CPU working, GPU device, GPU frame) bytes for 1x1, 241x233
/// and 6064x4042 frames.
#[test]
fn per_algorithm_estimates_are_pinned() {
    let sizes = [(1, 1), (241, 233), (6064, 4042)];
    type Bytes = [(usize, usize, usize); 3];
    #[rustfmt::skip]
    let expected: [(&str, usize, Bytes); 5] = [
        ("dmod", 9, [(28, 68, 84), (1572284, 2021540, 2919988), (686299264, 882384800, 1274555808)]),
        ("dwi", 6, [(24, 68, 84), (1347672, 2021540, 2919988), (588256512, 882384800, 1274555808)]),
        ("gdwi", 7, [(24, 68, 84), (1347672, 2021540, 2919988), (588256512, 882384800, 1274555808)]),
        ("mlri", 27, [(240, 2204, 2220), (13476720, 7863484, 8761932), (5882565120, 3431498384, 3823669392)]),
        ("ri", 28, [(240, 8340, 8356), (13476720, 7420404, 8318852), (5882565120, 3235419024, 3627590032)]),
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
                device_working_bytes(size, algorithm, false).unwrap(),
                device,
                "{name}"
            );
            assert_eq!(
                frame_working_bytes(size, algorithm, false).unwrap(),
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
        let estimate = device_working_bytes(size, algorithm, false).unwrap();
        for sample_type in [ExrSampleType::Float, ExrSampleType::Half] {
            gpu.release_workspace();
            gpu.try_develop(algorithm, &input, &LOG, &color, sample_type)
                .unwrap()
                .unwrap();
            let held = gpu.lock_state();
            let held = held.borrow();
            let allocated: u64 = held.workspace.buffers.iter().map(wgpu::Buffer::size).sum();
            let allocated = allocated as usize;
            // Parameter uniforms may exceed the fixed allowance by a few
            // bytes; the half readback is smaller than the float one.
            assert!(
                allocated <= estimate + 128 && allocated * 5 >= estimate * 4,
                "{} {sample_type:?}: allocated {allocated}, descriptor {estimate}",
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
    let auto = AutoBackend {
        gpu: Some(gpu),
        disabled: AtomicBool::new(false),
    };
    let input = CfaImage::<Interpolation>::new(
        Plane::from_fn(Size::new(9, 7).unwrap(), |x, y| (x + y) as f32 / 16.),
        BayerPattern::Rggb,
    )
    .unwrap();
    let half = &vkraw_core::algorithms::HALF;
    assert!(!auto.supports_transfer(half, &LOG));
    let rgb = auto.demosaic(half, &input).unwrap();
    assert_eq!(rgb.size(), Size::new(5, 4).unwrap());
    assert_eq!(auto.name(), "gpu");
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
    AutoBackend {
        gpu: Some(gpu),
        disabled: AtomicBool::new(false),
    }
}
fn rgb(developed: Developed) -> RgbImage<Linear> {
    match developed {
        Developed::Rgb(rgb) => rgb,
        Developed::Half(_) => panic!("float output"),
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
        .try_develop(&DWI, &input, &LOG, &color, ExrSampleType::Float)
        .unwrap()
        .unwrap());
    let whole = device_working_bytes(input.size(), &DWI, false).unwrap();
    let tight = auto(
        VulkanBackend::new()
            .unwrap()
            .with_memory_limit(whole / 3)
            .unwrap(),
    );
    let actual = rgb(tight
        .try_develop(&DWI, &input, &LOG, &color, ExrSampleType::Float)
        .unwrap()
        .expect("device tiles"));
    assert_eq!(tight.name(), "gpu");
    for (a, b) in actual.planes().iter().zip(expected.planes()) {
        for (a, b) in a.data().iter().zip(b.data()) {
            assert!((a - b).abs() <= 1e-5 * b.abs().max(1.), "{a} {b}");
        }
    }
    let transfer = tight
        .try_demosaic_with_transfer(&DWI, &input, &LOG)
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
            .try_develop(&DWI, &input, &LOG, &color, ExrSampleType::Float)
            .unwrap()
            .is_none()
    );
    assert!(
        starved
            .try_demosaic_with_transfer(&DWI, &input, &LOG)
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
    assert!(
        broken
            .try_develop(&GDWI, &input, &LOG, &color, ExrSampleType::Half)
            .unwrap()
            .is_none()
    );
    assert_eq!(broken.name(), "cpu");
    assert!(!broken.supports_transfer(&GDWI, &LOG));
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
    };
    let options = DevelopOptions {
        white_balance: vkraw_core::color::camera::WhiteBalance::None,
        highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
        ..Default::default()
    };
    let starved = auto(VulkanBackend::new().unwrap().with_memory_limit(1).unwrap());
    for sample_type in [ExrSampleType::Float, ExrSampleType::Half] {
        let actual =
            vkraw_core::develop::develop_for_output(frame(), &options, &starved, sample_type)
                .unwrap();
        let expected =
            vkraw_core::develop::develop_for_output(frame(), &options, &CpuBackend, sample_type)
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
    let auto = AutoBackend {
        gpu: Some(gpu),
        disabled: AtomicBool::new(false),
    };
    let size = Size::new(35, 31).unwrap();
    let input = CfaImage::new(
        Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 10. - 0.2),
        BayerPattern::Bggr,
    )
    .unwrap();
    let original: Vec<_> = input.samples().iter().map(|v| v.to_bits()).collect();
    assert!(
        auto.try_demosaic_with_transfer(&DWI, &input, &LOG)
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
fn allocation_error_classification_preserves_context_without_matching_messages() {
    let memory = anyhow::Error::new(wgpu::Error::OutOfMemory {
        source: Box::new(std::io::Error::other("device allocation failed")),
    })
    .context("Vulkan execution failed")
    .context("tile interior (10, 20)");
    assert!(is_gpu_memory_error(&memory));
    let validation = anyhow::Error::new(wgpu::Error::Validation {
        source: Box::new(std::io::Error::other("invalid binding")),
        description: "out of memory mentioned in a validation message".into(),
    });
    assert!(!is_gpu_memory_error(&validation));
    assert!(!is_gpu_memory_error(&anyhow::anyhow!("out of memory")));
}
#[test]
fn all_algorithms_admit_large_frames_with_tiling_and_cpu_fallback_under_4gib() {
    let size = Size::new(8352, 5586).unwrap();
    let settings = ExrSettings {
        parallel_blocks: Some(1),
        ..Default::default()
    };
    let limit = vkraw_core::memory::FALLBACK_BYTES;
    for algorithm in [&DWI as &dyn DemosaicAlgorithm, &GDWI, &MLRI, &RI] {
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
    let mut auto = AutoBackend {
        gpu: Some(gpu),
        disabled: AtomicBool::new(false),
    };
    for algorithm in [&DWI as &dyn DemosaicAlgorithm, &GDWI, &MLRI, &RI] {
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
    // A cap below even a useful halo still permits bounded CPU fallback.
    auto.gpu.as_mut().unwrap().memory_policy = MemoryPolicy::Fixed(1);
    let size = Size::new(5, 5).unwrap();
    let input = CfaImage::new(Plane::from_fn(size, |_, _| 0.5), BayerPattern::Rggb).unwrap();
    let limited = MemoryLimitedBackend::new(&auto, 1024 * 1024);
    let actual = limited.demosaic(&RI, &input).unwrap();
    // Out of memory costs only this frame the GPU.
    assert_eq!(auto.name(), "gpu");
    assert_eq!(actual.get(2, 2), [0.5; 3]);
}
impl ComputeBackend for ResidualAdmission {
    fn name(&self) -> &'static str {
        "admission-test"
    }
    fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
        true
    }
    fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
        let gpu = frame_working_bytes(size, algorithm, false)?;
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
    assert_eq!(explicit, 3_635_978_640);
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
        let gpu = frame_working_bytes(size, algorithm, false).unwrap();
        let cpu = CpuBackend.working_bytes(size, algorithm).unwrap();
        let auto = fallback_working_bytes(size, algorithm, gpu).unwrap();
        assert!(auto >= gpu && auto >= cpu);
        assert!(gpu >= 16 * size.pixels() + 8192);
        assert_eq!(
            frame_working_bytes(size, algorithm, true).unwrap(),
            gpu + profile::RESERVED_BYTES
        );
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
    let auto = AutoBackend {
        gpu: Some(gpu),
        disabled: AtomicBool::new(false),
    };
    let size = Size::new(6064, 4042).unwrap();
    let algorithm = &RI;
    let gpu = auto.gpu.as_ref().unwrap();
    let explicit = gpu.working_bytes(size, algorithm).unwrap();
    assert_eq!(
        explicit,
        frame_working_bytes(size, algorithm, false).unwrap()
    );
    assert!(explicit < CpuBackend.working_bytes(size, algorithm).unwrap());
    assert_eq!(
        auto.working_bytes(size, algorithm).unwrap(),
        CpuBackend.working_bytes(size, algorithm).unwrap()
    );
}
#[test]
fn benchmark_profile_reports_each_execution() {
    let gpu = match VulkanBackend::new_profiled() {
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
        let actual = gpu.demosaic(&DWI, &input).unwrap();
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
    let auto = AutoBackend {
        gpu: test_gpu(),
        disabled: AtomicBool::new(false),
    };
    if let Some(gpu) = &auto.gpu {
        assert!(!gpu.supports(&Mono));
        let dwi = vkraw_core::algorithms::configure(&DWI, &[]).unwrap();
        assert!(
            gpu.try_develop(dwi.as_ref(), &mosaic, &LOG, &color, ExrSampleType::Half)
                .unwrap()
                .is_none()
        );
        let dmodx: &dyn DemosaicAlgorithm = &vkraw_core::algorithms::DMODX;
        assert!(gpu.supports(dmodx));
        assert!(
            gpu.try_develop(dmodx, &mosaic, &LOG, &color, ExrSampleType::Half)
                .unwrap()
                .is_some()
        );
        let bayer = CfaImage::<Linear>::new(
            Plane::from_fn(size, |x, y| ((x * 7 + y * 3) % 11) as f32 / 11.),
            BayerPattern::Rggb,
        )
        .unwrap();
        assert!(
            gpu.try_develop(dmodx, &bayer, &LOG, &color, ExrSampleType::Half)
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
        auto.try_develop(&Mono, &mosaic, &LOG, &color, ExrSampleType::Half)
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
    let zeros = vec![0f32; red.len()];
    let planes = [plane(red), plane(&zeros), plane(&zeros)];
    // Fresh slots per call: cached bind groups refer to these buffers.
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    let guard = gpu.lock_state();
    let state: &State = &guard;
    state
        .borrow_mut()
        .workspace
        .begin(&format!("output test {call}"), red.len(), 0, 0);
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
    let red = readback::copy_half_plane(&mapped[4..4 + red.len() * 2]);
    (flags, red)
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
    let auto = AutoBackend {
        gpu: Some(gpu),
        disabled: AtomicBool::new(false),
    };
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
    for algorithm in [&DWI as &dyn DemosaicAlgorithm, &GDWI, &MLRI, &RI] {
        let whole = gpu
            .try_develop(algorithm, &input, &LOG, &color, ExrSampleType::Half)
            .unwrap()
            .unwrap()
            .into_half();
        let tile = auto
            .working_bytes(Size::new(160, 120).unwrap(), algorithm)
            .unwrap();
        let limited = MemoryLimitedBackend {
            inner: &auto,
            workspace_limit: 0,
            half_tiles: Some(size.pixels() * 10 + tile),
            transfer: Some(&LOG),
        };
        assert!(limited.writes_half_tiles(size, algorithm).unwrap());
        let tiled = limited
            .try_develop(algorithm, &input, &LOG, &color, ExrSampleType::Half)
            .unwrap()
            .unwrap()
            .into_half();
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
    for algorithm in [&DWI as &dyn DemosaicAlgorithm, &GDWI, &MLRI, &RI] {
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
                .try_develop(algorithm, &input, curve, &color, ExrSampleType::Float)
                .unwrap()
                .unwrap()
            else {
                panic!("float output is f32 RGB")
            };
            let mut host = gpu
                .try_demosaic_with_transfer(algorithm, &input, curve)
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
    for algorithm in [&DWI as &dyn DemosaicAlgorithm, &GDWI, &MLRI, &RI] {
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
                    .try_develop(algorithm, &input, curve, &color, ExrSampleType::Half)
                    .unwrap()
                    .unwrap()
                    .into_half();
                let mut rgb = gpu
                    .try_demosaic_with_transfer(algorithm, &input, curve)
                    .unwrap()
                    .unwrap();
                color.apply(&mut rgb).unwrap();
                let host = HalfRgbImage::from_rgb(&rgb);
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
                    differing * 1000 <= 3 * size.pixels(),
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
        .try_develop(&DWI, &bright, &LINEAR, &color, ExrSampleType::Half)
        .err()
        .expect("out of range");
    assert!(error.downcast_ref::<SampleRangeError>().is_some());
    let auto = AutoBackend {
        gpu: Some(gpu),
        disabled: AtomicBool::new(false),
    };
    let error = auto
        .try_develop(&DWI, &bright, &LINEAR, &color, ExrSampleType::Half)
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
    let held = gpu.lock_state();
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
            RHI.apply_cfa(&mut image, area, [1.; 3], [1.; 3], &gpu)
                .unwrap()
                .is_some()
        );
        image.samples().to_vec()
    };
    gpu.demosaic(&DWI, &CfaImage::new(raw.clone(), pattern).unwrap())
        .unwrap();
    let reserved = || gpu.lock_state().borrow().workspace.reserved;
    let workspace = reserved();
    assert!(workspace > 0);
    let first = restore();
    let pooled = gpu
        .lock_state()
        .borrow()
        .laplacian
        .as_ref()
        .map(|p| p.bytes());
    assert!(pooled.is_some_and(|b| b > 0));
    assert_eq!(reserved(), workspace);
    assert_eq!(gpu.cached_workspace_bytes(), workspace + pooled.unwrap());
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
}
impl Hooks {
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
            .try_develop(&DWI, &input, &LOG, &color, ExrSampleType::Float)
            .unwrap()
            .unwrap())
    };
    let reference = develop();
    let one = gpu.cached_workspace_bytes();
    assert!(one > 0);
    assert_eq!(gpu.develop_lanes(input.size(), &DWI), 2);
    let (reached, resume) = hold_next_download(&gpu);
    let (first, second) = std::thread::scope(|scope| {
        let first = scope.spawn(develop);
        reached
            .recv_timeout(std::time::Duration::from_secs(30))
            .unwrap();
        {
            // The first frame's workspace is lent: retained, not evictable.
            let held = gpu.lock_state();
            let held = held.borrow();
            assert_eq!((held.lent, held.workspace.reserved), (one, 0));
        }
        assert_eq!(gpu.cached_workspace_bytes(), one);
        let second = develop();
        assert_eq!(gpu.cached_workspace_bytes(), 2 * one);
        resume.send(()).unwrap();
        (first.join().unwrap(), second)
    });
    for image in [first, second] {
        for (a, b) in image.planes().iter().zip(reference.planes()) {
            assert_eq!(a.data(), b.data());
        }
    }
    {
        let held = gpu.lock_state();
        let held = held.borrow();
        assert_eq!(
            (held.lent, held.workspace.reserved, held.spare.reserved),
            (0, one, one)
        );
    }
    assert_eq!(gpu.cached_workspace_bytes(), 2 * one);
    // A frame alone reuses one workspace; the spare stays charged.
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
            ExrSampleType::Float,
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
    // Storage was discarded meanwhile: the lent workspace is not kept.
    assert_eq!(gpu.cached_workspace_bytes(), 0);
}
fn held(entry: Retained) -> usize {
    match entry {
        Retained::Spare => 0,
        Retained::Workspace => 40,
        Retained::Laplacian => 30,
        Retained::AxialCa => 0,
    }
}
#[test]
fn the_spare_workspace_is_evicted_first() {
    let with_spare = |entry| match entry {
        Retained::Spare => 40,
        entry => held(entry),
    };
    assert_eq!(
        Retained::evictions(with_spare, Retained::Workspace, 40, 70),
        [Retained::Spare]
    );
    assert_eq!(
        Retained::evictions(with_spare, Retained::Laplacian, 30, 60),
        [Retained::Spare, Retained::Workspace]
    );
    assert!(Retained::evictions(with_spare, Retained::Workspace, 40, 110).is_empty());
}
#[test]
fn eviction_keeps_everything_that_fits() {
    assert!(Retained::evictions(held, Retained::Workspace, 40, 70).is_empty());
    assert!(Retained::evictions(held, Retained::Laplacian, 30, 70).is_empty());
}
#[test]
fn solves_evict_the_idle_workspace_before_their_own_pool() {
    assert_eq!(
        Retained::evictions(held, Retained::Laplacian, 30, 60),
        [Retained::Workspace]
    );
    // A solve whose own pool cannot fit loses everything.
    assert_eq!(
        Retained::evictions(held, Retained::Laplacian, 80, 60),
        [Retained::Workspace, Retained::Laplacian]
    );
}
#[test]
fn demosaics_evict_the_solver_pool_before_their_own_workspace() {
    assert_eq!(
        Retained::evictions(held, Retained::Workspace, 50, 60),
        [Retained::Laplacian]
    );
    assert_eq!(
        Retained::evictions(held, Retained::Workspace, 70, 60),
        [Retained::Laplacian, Retained::Workspace]
    );
}
#[test]
fn retained_workspace_handles_shapes_patterns_algorithms_and_pressure() {
    {
        let gpu = match VulkanBackend::new_profiled() {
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
                    let actual = gpu.demosaic(algorithm, &input).unwrap();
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
    let gpu = match VulkanBackend::new_profiled() {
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
        let actual = gpu.demosaic(&RI, &input).unwrap();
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
    let gpu = match VulkanBackend::new_profiled() {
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
    let actual = gpu.demosaic(&RI, &input).unwrap();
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
    assert_eq!(profile.stages.len(), 47);
    assert_eq!(profile.processed_pixels, size.pixels());
    for phase in ["green/ri", "chroma/ri"] {
        assert!(profile.stages.iter().any(|s| s.name.starts_with(phase)));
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
        let auto = AutoBackend {
            gpu: Some(gpu),
            disabled: AtomicBool::new(false),
        };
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
