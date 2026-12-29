use std::sync::Mutex;
use vkraw_core::{
    algorithms::{DWI, GDWI, MLRI, RI},
    backend::{ComputeBackend, CpuBackend, DemosaicAlgorithm, Developed, Output},
    image::{BayerPattern, CfaImage, Interpolation, Plane, RgbImage, Size},
    tiling::{MemoryLimitedBackend, TileLayout},
    transfer::{self, DemosaicTransfer, LINEAR, LOG},
};

fn compare_tiles(
    algorithm: &dyn DemosaicAlgorithm,
    size: Size,
    interior: Size,
    pattern: BayerPattern,
    curve: &dyn DemosaicTransfer,
    near_flat: bool,
) {
    let input = transfer::encode_bayer(
        CfaImage::new(
            Plane::from_fn(size, |x, y| {
                if near_flat {
                    0.5 + ((x * 17 + y * 31) % 7) as f32 * 1e-7
                } else if x.abs_diff(y) < 2 {
                    1.3
                } else {
                    ((x * 17 + y * 31) % 97) as f32 / 37. - 0.2
                }
            }),
            pattern,
        )
        .unwrap(),
        curve,
    );
    let expected = transfer::decode_rgb(CpuBackend.demosaic(algorithm, &input).unwrap(), curve);
    let layout = TileLayout::new(size, interior, algorithm.descriptor().halo.unwrap()).unwrap();
    let tiled = layout
        .render(&input, |tile| CpuBackend.demosaic(algorithm, tile))
        .unwrap();
    // Tile copies must preserve encoded measured photosites exactly.
    for y in 0..size.height {
        for x in 0..size.width {
            assert_eq!(
                tiled.get(x, y)[pattern.channel(x, y)],
                input.samples()[y * size.width + x]
            );
        }
    }
    let tiled = transfer::decode_rgb(tiled, curve);
    for y in 0..size.height {
        for x in 0..size.width {
            for (actual, expected) in tiled.get(x, y).into_iter().zip(expected.get(x, y)) {
                assert!(
                    (actual - expected).abs() <= 1e-5 * expected.abs().max(1.),
                    "{} {pattern:?} {} {size:?} ({x},{y}): {actual} vs {expected}",
                    algorithm.name(),
                    curve.name()
                );
            }
        }
    }
}

#[test]
fn local_algorithms_match_full_frames_at_odd_tile_seams_in_both_domains() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    pool.install(|| {
        for algorithm in [&DWI as &dyn DemosaicAlgorithm, &GDWI, &MLRI, &RI] {
            for pattern in BayerPattern::ALL {
                for curve in [&LINEAR as &dyn DemosaicTransfer, &LOG] {
                    for near_flat in [false, true] {
                        compare_tiles(
                            algorithm,
                            Size::new(97, 91).unwrap(),
                            Size::new(31, 29).unwrap(),
                            pattern,
                            curve,
                            near_flat,
                        );
                    }
                }
                compare_tiles(
                    algorithm,
                    Size::new(3, 5).unwrap(),
                    Size::new(1, 3).unwrap(),
                    pattern,
                    &LINEAR,
                    false,
                );
            }
        }
    });
}

#[derive(Debug)]
struct AllocationFailure;
impl std::fmt::Display for AllocationFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("simulated device memory exhaustion")
    }
}
impl std::error::Error for AllocationFailure {}
struct LimitedDevice {
    maximum_pixels: usize,
    runtime_pixels: usize,
    calls: Mutex<Vec<Size>>,
}
impl ComputeBackend for LimitedDevice {
    fn name(&self) -> &'static str {
        "limited-test-device"
    }
    fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
        true
    }
    fn working_bytes(&self, size: Size, _: &dyn DemosaicAlgorithm) -> anyhow::Result<usize> {
        Ok(size.pixels() * 200)
    }
    fn validate_frame(&self, size: Size, _: &dyn DemosaicAlgorithm) -> anyhow::Result<()> {
        anyhow::ensure!(
            size.pixels() <= self.maximum_pixels,
            "simulated binding limit"
        );
        Ok(())
    }
    fn is_memory_error(&self, error: &anyhow::Error) -> bool {
        error.downcast_ref::<AllocationFailure>().is_some()
    }
    fn demosaic(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Interpolation>,
    ) -> anyhow::Result<RgbImage<Interpolation>> {
        self.calls.lock().unwrap().push(input.size());
        self.validate_frame(input.size(), algorithm)?;
        if input.size().pixels() > self.runtime_pixels {
            return Err(AllocationFailure.into());
        }
        CpuBackend.demosaic(algorithm, input)
    }
}
fn input(size: Size) -> CfaImage<Interpolation> {
    CfaImage::new(
        Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 37. - 0.2),
        BayerPattern::Gbrg,
    )
    .unwrap()
}

#[test]
fn backend_limits_and_shared_workspace_trigger_bounded_tiles() {
    let size = Size::new(101, 99).unwrap();
    let device = LimitedDevice {
        maximum_pixels: 3000,
        runtime_pixels: usize::MAX,
        calls: Mutex::new(vec![]),
    };
    let limited = MemoryLimitedBackend::new(&device, 1_500_000);
    let bytes = limited.working_bytes(size, &DWI).unwrap();
    assert!(bytes <= limited.workspace_limit && bytes < device.working_bytes(size, &DWI).unwrap());
    let input = input(size);
    let actual = limited.demosaic(&DWI, &input).unwrap();
    let expected = CpuBackend.demosaic(&DWI, &input).unwrap();
    for (a, b) in actual.planes().iter().zip(expected.planes()) {
        assert_eq!(a.data(), b.data());
    }
    assert!(
        device
            .calls
            .lock()
            .unwrap()
            .iter()
            .all(|size| size.pixels() <= 3000)
    );
    let impossible = MemoryLimitedBackend::new(&device, size.pixels() * 16 - 1);
    assert!(impossible.working_bytes(size, &DWI).unwrap() > impossible.workspace_limit);
}

#[test]
fn runtime_memory_failures_retry_smaller_tiles_and_stop_at_minimum_halo() {
    let size = Size::new(101, 99).unwrap();
    let device = LimitedDevice {
        maximum_pixels: usize::MAX,
        runtime_pixels: 3000,
        calls: Mutex::new(vec![]),
    };
    let limited = MemoryLimitedBackend::new(&device, 2_100_000);
    let input = input(size);
    let actual = limited.demosaic(&DWI, &input).unwrap();
    let expected = CpuBackend.demosaic(&DWI, &input).unwrap();
    for (a, b) in actual.planes().iter().zip(expected.planes()) {
        assert_eq!(a.data(), b.data());
    }
    assert_eq!(device.calls.lock().unwrap()[0], size);
    let exhausted = LimitedDevice {
        maximum_pixels: usize::MAX,
        runtime_pixels: 0,
        calls: Mutex::new(vec![]),
    };
    let limited = MemoryLimitedBackend::new(&exhausted, 2_100_000);
    assert!(
        limited
            .demosaic(&DWI, &input)
            .unwrap_err()
            .downcast_ref::<AllocationFailure>()
            .is_some()
    );
    assert!(exhausted.calls.lock().unwrap().len() < 16);
}

#[test]
fn half_tiles_match_whole_frame_colour_and_rounding_for_every_algorithm() {
    use vkraw_core::{
        color::processing::PixelColor,
        image::{HalfRgbImage, Linear},
    };
    let size = Size::new(203, 151).unwrap();
    let linear = || {
        CfaImage::<Linear>::new(
            Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 37.),
            BayerPattern::Grbg,
        )
        .unwrap()
    };
    let matrix = [
        [1.62, -0.48, -0.14],
        [-0.21, 1.37, -0.16],
        [0.04, -0.33, 1.29],
    ];
    for algorithm in [&DWI as &dyn DemosaicAlgorithm, &GDWI, &MLRI, &RI] {
        let color = PixelColor::new([2., 1., 1.5], matrix);
        let encoded = transfer::encode_bayer(linear(), &LOG);
        let mut expected =
            transfer::decode_rgb(CpuBackend.demosaic(algorithm, &encoded).unwrap(), &LOG);
        color.apply(&mut expected).unwrap();
        let expected = HalfRgbImage::from_rgb(&expected);
        // No whole frame fits; tiles of about 120x100 sources do.
        let tile = CpuBackend
            .working_bytes(Size::new(120, 100).unwrap(), algorithm)
            .unwrap();
        let limited = MemoryLimitedBackend {
            inner: &CpuBackend,
            workspace_limit: 0,
            half_tiles: Some(size.pixels() * 10 + tile),
            transfer: Some(&LOG),
            cancel: None,
        };
        assert!(limited.writes_half_tiles(size, algorithm).unwrap());
        let actual = limited
            .try_develop(algorithm, &linear(), &LOG, &color, Output::Half)
            .unwrap()
            .expect("half tiles");
        let Developed::Half(actual) = actual else {
            panic!("half tiles round to binary16")
        };
        // Tile seams may move an f32 sample by an ulp, so allow one
        // binary16 step in sign-aware order.
        let ordered = |v: u16| {
            if v & 0x8000 != 0 {
                -i32::from(v & 0x7fff)
            } else {
                i32::from(v)
            }
        };
        for (a, b) in actual.planes().iter().zip(expected.planes()) {
            for (&a, &b) in a.iter().zip(b) {
                assert!(
                    (ordered(a) - ordered(b)).abs() <= 1,
                    "{}: {a:#06x} vs {b:#06x}",
                    algorithm.name()
                );
            }
        }
    }
}

/// A device whose transfer route costs half the host route and fails on its
/// second tile, disabling itself as the automatic backend does.
struct FailingDevice {
    calls: std::sync::atomic::AtomicUsize,
    disabled: std::sync::atomic::AtomicBool,
    host_tiles: Mutex<Vec<Size>>,
}
impl ComputeBackend for FailingDevice {
    fn name(&self) -> &'static str {
        "failing-device"
    }
    fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
        true
    }
    fn supports_transfer(&self, _: &dyn DemosaicAlgorithm, _: &dyn DemosaicTransfer) -> bool {
        !self.disabled.load(std::sync::atomic::Ordering::Relaxed)
    }
    fn working_bytes(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
    ) -> anyhow::Result<usize> {
        CpuBackend.working_bytes(size, algorithm)
    }
    fn transfer_working_bytes(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        curve: &dyn DemosaicTransfer,
    ) -> anyhow::Result<usize> {
        if self.supports_transfer(algorithm, curve) {
            Ok(CpuBackend.working_bytes(size, algorithm)? / 2)
        } else {
            self.working_bytes(size, algorithm)
        }
    }
    fn try_demosaic_with_transfer(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<vkraw_core::image::Linear>,
        curve: &dyn DemosaicTransfer,
        _: &mut vkraw_core::trace::Route,
    ) -> anyhow::Result<Option<RgbImage<vkraw_core::image::Linear>>> {
        use std::sync::atomic::Ordering;
        if self.disabled.load(Ordering::Relaxed) || self.calls.fetch_add(1, Ordering::Relaxed) == 1
        {
            self.disabled.store(true, Ordering::Relaxed);
            return Ok(None);
        }
        let encoded = transfer::encode_bayer(
            CfaImage::new(
                Plane::new(input.size(), input.samples().to_vec())?,
                input.pattern,
            )?,
            curve,
        );
        Ok(Some(transfer::decode_rgb(
            CpuBackend.demosaic(algorithm, &encoded)?,
            curve,
        )))
    }
    fn demosaic(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Interpolation>,
    ) -> anyhow::Result<RgbImage<Interpolation>> {
        self.host_tiles.lock().unwrap().push(input.size());
        CpuBackend.demosaic(algorithm, input)
    }
}

#[test]
fn a_device_failure_mid_frame_replans_host_tiles_within_the_allowance() {
    use vkraw_core::{color::processing::PixelColor, image::HalfRgbImage};
    let size = Size::new(203, 151).unwrap();
    let linear = || {
        CfaImage::new(
            Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 37.),
            BayerPattern::Rggb,
        )
        .unwrap()
    };
    let color = PixelColor::new([2., 1., 1.5], [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
    let mut expected = transfer::decode_rgb(
        CpuBackend
            .demosaic(&MLRI, &transfer::encode_bayer(linear(), &LOG))
            .unwrap(),
        &LOG,
    );
    color.apply(&mut expected).unwrap();
    let expected = HalfRgbImage::from_rgb(&expected);
    let device = FailingDevice {
        calls: Default::default(),
        disabled: Default::default(),
        host_tiles: Mutex::new(vec![]),
    };
    // Host tiles of about 120x100 sources fit; device tiles twice that.
    let workspace = CpuBackend
        .working_bytes(Size::new(120, 100).unwrap(), &MLRI)
        .unwrap();
    let limited = MemoryLimitedBackend {
        inner: &device,
        workspace_limit: 0,
        half_tiles: Some(size.pixels() * 10 + workspace),
        transfer: Some(&LOG),
        cancel: None,
    };
    let actual = limited
        .try_develop(&MLRI, &linear(), &LOG, &color, Output::Half)
        .unwrap()
        .unwrap();
    let Developed::Half(actual) = actual else {
        panic!("half tiles round to binary16")
    };
    assert!(device.disabled.load(std::sync::atomic::Ordering::Relaxed));
    let host_tiles = device.host_tiles.lock().unwrap();
    assert!(!host_tiles.is_empty());
    for tile in host_tiles.iter() {
        assert!(CpuBackend.working_bytes(*tile, &MLRI).unwrap() <= workspace);
    }
    let ordered = |v: u16| {
        if v & 0x8000 != 0 {
            -i32::from(v & 0x7fff)
        } else {
            i32::from(v)
        }
    };
    for (a, b) in actual.planes().iter().zip(expected.planes()) {
        for (&a, &b) in a.iter().zip(b) {
            assert!((ordered(a) - ordered(b)).abs() <= 1, "{a:#06x} vs {b:#06x}");
        }
    }
}

/// A device backend with a host fallback (mirroring `AutoBackend` under
/// transient VRAM exhaustion where `validate_frame` rejects every tile, or
/// declines a tile mid-frame without disabling the device).
struct ExhaustedDeviceWithFallback {
    decline_mid_frame: bool,
    calls: std::sync::atomic::AtomicUsize,
}
impl ComputeBackend for ExhaustedDeviceWithFallback {
    fn name(&self) -> &'static str {
        "auto-exhausted"
    }
    fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
        true
    }
    fn supports_transfer(&self, _: &dyn DemosaicAlgorithm, _: &dyn DemosaicTransfer) -> bool {
        true
    }
    fn working_bytes(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
    ) -> anyhow::Result<usize> {
        CpuBackend.working_bytes(size, algorithm)
    }
    fn transfer_working_bytes(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
        _: &dyn DemosaicTransfer,
    ) -> anyhow::Result<usize> {
        Ok(CpuBackend.working_bytes(size, algorithm)? / 2)
    }
    fn validate_frame(&self, size: Size, _: &dyn DemosaicAlgorithm) -> anyhow::Result<()> {
        if self.decline_mid_frame {
            // Force tiles, then decline transfer on tile 2 without disabling GPU.
            anyhow::ensure!(size.pixels() <= 18_000, "whole frame exceeds VRAM");
            Ok(())
        } else {
            anyhow::bail!("GPU memory limit is 0 bytes")
        }
    }
    fn fallback_backend(&self) -> Option<&dyn ComputeBackend> {
        Some(&CpuBackend)
    }
    fn try_demosaic_with_transfer(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<vkraw_core::image::Linear>,
        curve: &dyn DemosaicTransfer,
        _: &mut vkraw_core::trace::Route,
    ) -> anyhow::Result<Option<RgbImage<vkraw_core::image::Linear>>> {
        if !self.decline_mid_frame
            || self
                .calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                >= 1
        {
            return Ok(None);
        }
        let encoded = transfer::encode_bayer(
            CfaImage::new(
                Plane::new(input.size(), input.samples().to_vec())?,
                input.pattern,
            )?,
            curve,
        );
        Ok(Some(transfer::decode_rgb(
            CpuBackend.demosaic(algorithm, &encoded)?,
            curve,
        )))
    }
    fn demosaic(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Interpolation>,
    ) -> anyhow::Result<RgbImage<Interpolation>> {
        CpuBackend.demosaic(algorithm, input)
    }
}

#[test]
fn exhausted_device_vram_falls_back_to_host_full_frame_and_host_tiles() {
    use vkraw_core::{
        algorithms::{DMOD, HALF, MHC},
        color::processing::PixelColor,
    };
    let size = Size::new(241, 233).unwrap();
    let linear = CfaImage::<vkraw_core::image::Linear>::new(
        Plane::from_fn(size, |x, y| ((x * 17 + y * 31) % 97) as f32 / 97.),
        BayerPattern::Rggb,
    )
    .unwrap();
    let encoded = transfer::encode_bayer(linear.clone(), &LOG);
    let color = PixelColor::new([2., 1., 1.5], [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);

    let exhausted = ExhaustedDeviceWithFallback {
        decline_mid_frame: false,
        calls: Default::default(),
    };

    // 1. Roomy host limit (like 57 GB) with 0 free VRAM: MHC, DMOD, and untiled HALF all succeed via CPU fallback.
    let roomy = MemoryLimitedBackend::new(&exhausted, 1 << 30);
    for alg in [&MHC as &dyn DemosaicAlgorithm, &DMOD, &HALF] {
        let actual = roomy.demosaic(alg, &encoded).unwrap();
        let expected = CpuBackend.demosaic(alg, &encoded).unwrap();
        for (a, b) in actual.planes().iter().zip(expected.planes()) {
            assert_eq!(a.data(), b.data(), "{}", alg.name());
        }
        assert!(
            roomy
                .try_develop(alg, &linear, &LOG, &color, Output::Half)
                .unwrap()
                .is_none()
        );
    }

    // 2. Tight host limit AND 0 free VRAM: plans and runs efficient host tiles on CpuBackend.
    let host_tile = CpuBackend
        .working_bytes(Size::new(140, 120).unwrap(), &MLRI)
        .unwrap();
    let tight_host = MemoryLimitedBackend {
        inner: &exhausted,
        workspace_limit: 0,
        half_tiles: Some(size.pixels() * 10 + host_tile),
        transfer: Some(&LOG),
        cancel: None,
    };
    let developed = tight_host
        .try_develop(&MLRI, &linear, &LOG, &color, Output::Half)
        .unwrap()
        .expect("host half tiles");
    assert!(matches!(developed, Developed::Half(_)));

    // 3. Mid-frame transient VRAM decline (GPU stays enabled, transfer_working_bytes stays < working_bytes):
    // retry switches to Route::Generic so host tiles fit without BackendChanged failure.
    let transient = ExhaustedDeviceWithFallback {
        decline_mid_frame: true,
        calls: Default::default(),
    };
    let transient_limited = MemoryLimitedBackend {
        inner: &transient,
        workspace_limit: 0,
        half_tiles: Some(size.pixels() * 10 + host_tile),
        transfer: Some(&LOG),
        cancel: None,
    };
    let developed = transient_limited
        .try_develop(&MLRI, &linear, &LOG, &color, Output::Half)
        .unwrap()
        .expect("replanned generic tiles");
    assert!(matches!(developed, Developed::Half(_)));
}
