use vkraw_core::{
    backend::{ComputeBackend, CpuBackend, DemosaicAlgorithm, Developed},
    color::{camera::WhiteBalance, processing::PixelColor},
    develop::{self, CfaMode, DevelopOptions, DevelopedPixels},
    encoding::{ExrSampleType, ExrSettings},
    highlight::{HighlightReconstruction, OFF, RHI},
    image::{
        BayerPattern, CfaImage, CfaPattern, Interpolation, Linear, Orientation, Plane, Rect,
        RgbImage, Size, XTransPattern,
    },
    raw::{CameraMetadata, RawFrame},
    scheduling,
    transfer::{self, DemosaicTransfer},
};

struct ObservingBackend {
    expected: Vec<f32>,
    device_transfer: bool,
}
impl ComputeBackend for ObservingBackend {
    fn name(&self) -> &'static str {
        "test"
    }
    fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
        true
    }
    fn working_bytes(&self, _: Size, _: &dyn DemosaicAlgorithm) -> anyhow::Result<usize> {
        Ok(0)
    }
    fn try_develop(
        &self,
        _: &dyn DemosaicAlgorithm,
        image: &CfaImage<Linear>,
        _: &dyn DemosaicTransfer,
        color: &PixelColor,
        _: ExrSampleType,
    ) -> anyhow::Result<Option<Developed>> {
        assert_eq!(image.samples(), &self.expected);
        if !self.device_transfer {
            return Ok(None);
        }
        let mut rgb = RgbImage::from_planes(std::array::from_fn(|c| {
            Plane::new(image.size(), vec![[1., 8., 27.][c]; image.size().pixels()]).unwrap()
        }))?;
        color.apply(&mut rgb)?;
        Ok(Some(Developed::Rgb(rgb)))
    }
    fn demosaic(
        &self,
        _: &dyn DemosaicAlgorithm,
        image: &CfaImage<Interpolation>,
    ) -> anyhow::Result<RgbImage<Interpolation>> {
        assert!(!self.device_transfer);
        let mut expected = self.expected.clone();
        transfer::LOG.forward(&mut expected);
        assert_eq!(image.samples(), &expected);
        Ok(RgbImage::from_planes(std::array::from_fn(|c| {
            let mut data = vec![[1., 8., 27.][c]; image.size().pixels()];
            transfer::LOG.forward(&mut data);
            Plane::new(image.size(), data).unwrap()
        }))
        .unwrap())
    }
}

fn frame(size: Size) -> RawFrame {
    let pattern = BayerPattern::Bggr;
    RawFrame {
        mosaic: CfaImage::new(
            Plane::from_fn(size, |x, y| {
                ((0.2 + 2.5 * x as f32 / (size.width - 1) as f32)
                    * [1., 0.5, 0.2][pattern.channel(x, y)])
                .min(1.)
            }),
            pattern,
        )
        .unwrap(),
        crop: Rect::full(size),
        active_area: Rect::full(size),
        source_orientation: Orientation(1),
        applied_orientation: Orientation(1),
        clipping: [1.; 3],
        white_level: 1.,
        lateral_ca: None,
        metadata: CameraMetadata::default(),
        gpu_resident: None,
        trace: Default::default(),
    }
}

#[test]
fn rhi_precedes_host_and_device_demosaic_transfer_and_wb_stays_after() {
    let size = Size::new(13, 11).unwrap();
    let mut reference = frame(size);
    let original = reference.mosaic.samples().to_vec();
    RHI.apply_cfa(
        &mut reference.mosaic,
        Rect::full(size),
        reference.clipping,
        [2., 1., 1.5],
        &vkraw_core::highlight::Solver::new(&CpuBackend),
    )
    .unwrap()
    .unwrap();
    assert_ne!(reference.mosaic.samples(), &original);
    for device_transfer in [false, true] {
        let backend = ObservingBackend {
            expected: reference.mosaic.samples().to_vec(),
            device_transfer,
        };
        let options = DevelopOptions {
            highlight: std::sync::Arc::new(RHI),
            white_balance: WhiteBalance::Gains([2., 1., 1.5]),
            ..Default::default()
        };
        let developed = develop::develop(frame(size), &options, &backend).unwrap();
        assert_eq!(developed.metadata["highlight"], "rhi");
        assert!(developed.highlight_time.is_some());
        assert_eq!(developed.metadata["rhi-iterations"], "10");
        assert_eq!(developed.metadata["rhi-tolerance"], "0.001");
        assert_eq!(developed.metadata["highlight-stage"], "linear-bayer");
        assert_eq!(developed.metadata["rgb-gains"], "[2.0, 1.0, 1.5]");
        let DevelopedPixels::Rgb(rgb) = developed.pixels else {
            panic!("expected RGB")
        };
        for (a, b) in rgb.get(4, 4).into_iter().zip([2., 8., 40.5]) {
            assert!((a - b).abs() <= 1e-5 * b);
        }
    }
}

#[test]
fn scheduler_reserves_rhi_scratch_and_bayer_export_bypasses_it() {
    let size = Size::new(103, 97).unwrap();
    let settings = ExrSettings {
        parallel_blocks: Some(1),
        ..Default::default()
    };
    let mut options = DevelopOptions {
        highlight: std::sync::Arc::new(OFF),
        ..Default::default()
    };
    // Before decode, RHI declares 192 bytes per photosite. A declared
    // scratch is reserved beside the larger RGB buffers, as the method's stage
    // is unknown until it runs; that phase then outgrows every other phase of
    // a 1 MP frame and alone sets the reservation beside the shared workspace.
    let large = Size::new(1030, 970).unwrap();
    let baseline = scheduling::estimate(large, 1234, &options, &settings, &CpuBackend).unwrap();
    options.highlight = std::sync::Arc::new(RHI);
    let rhi = scheduling::estimate(large, 1234, &options, &settings, &CpuBackend).unwrap();
    let workspace = CpuBackend
        .resources(large, options.algorithm.as_ref())
        .unwrap()
        .workspace_bytes;
    assert!(rhi > baseline);
    assert_eq!(
        rhi,
        large.pixels() * (12 + 192) + 8 * 1024 * 1024 + workspace
    );
    options.cfa = Some(CfaMode::Normalized);
    options.white_balance = WhiteBalance::None;
    let bayer = scheduling::estimate(size, 1234, &options, &settings, &CpuBackend).unwrap();
    options.highlight = std::sync::Arc::new(OFF);
    assert_eq!(
        bayer,
        scheduling::estimate(size, 1234, &options, &settings, &CpuBackend).unwrap()
    );
    options.highlight = std::sync::Arc::new(RHI);
    let raw = frame(size);
    let original = raw.mosaic.samples().to_vec();
    let developed = develop::develop(raw, &options, &CpuBackend).unwrap();
    assert_eq!(developed.metadata["highlight"], "bypass");
    let DevelopedPixels::Cfa { plane, .. } = developed.pixels else {
        panic!("expected Bayer")
    };
    assert_eq!(plane.data(), &original);
}

struct CheckingClipping([f32; 3]);
impl HighlightReconstruction for CheckingClipping {
    fn name(&self) -> &'static str {
        "checking"
    }
    fn apply_cfa(
        &self,
        _: &mut CfaImage<Linear>,
        _: Rect,
        clipping: [f32; 3],
        gains: [f32; 3],
        _: &vkraw_core::highlight::Solver<'_>,
    ) -> anyhow::Result<Option<Vec<(String, String)>>> {
        assert_eq!(clipping, self.0);
        assert_eq!(gains, [2., 1., 1.5]);
        Ok(Some(Vec::new()))
    }
}

#[test]
fn plateau_references_reach_reconstruction_without_rescaling_cfa_or_normalization_metadata() {
    let size = Size::new(513, 511).unwrap();
    let mut raw = frame(size);
    raw.mosaic = CfaImage::new(
        Plane::from_fn(size, |x, y| {
            (0.15 + 1.9 * x as f32 / 512. + 0.3 * y as f32 / 510.).min(1.3)
        }),
        BayerPattern::Bggr,
    )
    .unwrap();
    let expected =
        vkraw_core::highlight::clipping::estimate(&raw.mosaic, raw.active_area, raw.clipping)
            .unwrap();
    assert_eq!(expected.changed, [true; 3]);
    let backend = ObservingBackend {
        expected: raw.mosaic.samples().to_vec(),
        device_transfer: true,
    };
    let options = DevelopOptions {
        highlight: std::sync::Arc::new(CheckingClipping(expected.levels)),
        white_balance: WhiteBalance::Gains([2., 1., 1.5]),
        ..Default::default()
    };
    let developed = develop::develop(raw, &options, &backend).unwrap();
    assert_eq!(developed.metadata["sensor-clipping"], "[1.0, 1.0, 1.0]");
    assert_eq!(
        developed.metadata["highlight-clipping"],
        format!("{:?}", expected.levels)
    );
    assert_eq!(
        developed.metadata["highlight-clipping-source"],
        "plateau plateau plateau"
    );
    assert_eq!(
        developed.metadata["highlight-clipping-estimator"],
        "spatial-plateau-v1"
    );
}

/// An X-Trans frame: a ramp, and a light whose green and blue clip while red
/// stays below the clip.
fn xtrans_frame(size: Size, shift: usize) -> RawFrame {
    let pattern: CfaPattern = XTransPattern::from_name("GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG")
        .unwrap()
        .shifted(shift % 6, shift / 6)
        .into();
    let light = |x: usize, y: usize| {
        let (dx, dy) = (x as f32 - 40., y as f32 - 30.);
        3. * (-(dx * dx + dy * dy) / 300.).exp()
    };
    RawFrame {
        mosaic: CfaImage::new(
            Plane::from_fn(size, |x, y| {
                let l = 0.15 + 0.2 * x as f32 / size.width as f32 + light(x, y);
                (l * [0.3, 1., 0.7][pattern.channel(x, y)]).min(1.)
            }),
            pattern,
        )
        .unwrap(),
        crop: Rect::full(size),
        active_area: Rect::full(size),
        source_orientation: Orientation(1),
        applied_orientation: Orientation(1),
        clipping: [1.; 3],
        white_level: 1.,
        lateral_ca: None,
        metadata: CameraMetadata::default(),
        gpu_resident: None,
        trace: Default::default(),
    }
}

#[test]
fn rhi_develops_xtrans_frames_on_the_linear_mosaic() {
    let size = Size::new(83, 61).unwrap();
    for shift in [0, 13, 29] {
        let options = DevelopOptions {
            white_balance: WhiteBalance::Gains([2., 1., 1.5]),
            ..Default::default()
        };
        assert_eq!(options.highlight.name(), "rhi");
        let develop = |options: &DevelopOptions| {
            develop::develop(xtrans_frame(size, shift), options, &CpuBackend).unwrap()
        };
        let developed = develop(&options);
        assert_eq!(developed.metadata["highlight"], "rhi");
        assert_eq!(developed.metadata["highlight-stage"], "linear-xtrans");
        assert_eq!(
            developed.metadata["highlight-saturation"],
            "[1.0, 1.0, 1.0]"
        );
        assert!(developed.highlight_time.is_some());
        assert!(developed.warnings.is_empty());
        let off = develop(&DevelopOptions {
            highlight: std::sync::Arc::new(OFF),
            ..options.clone()
        });
        let (DevelopedPixels::Rgb(rhi), DevelopedPixels::Rgb(off)) =
            (&developed.pixels, &off.pixels)
        else {
            panic!("expected RGB")
        };
        // At the light's centre the clipped green and blue are restored
        // above the clip, with the light's colour: green leads, then blue.
        let [r, g, b] = rhi.get(40, 30);
        let [_, g_off, _] = off.get(40, 30);
        assert!(g > 1.5 * g_off, "{g} {g_off}");
        assert!(g > b / 1.5 && b / 1.5 > r / 2., "{r} {g} {b}");
        for (a, b) in [rhi.get(80, 5), off.get(80, 5)].iter().zip([0, 1]) {
            assert!(a.iter().all(|v| v.is_finite()), "{b}");
        }
        // Unclipped corners develop as with highlights off.
        assert_eq!(rhi.get(80, 58), off.get(80, 58));
    }
}

#[test]
fn bayer_rhi_records_no_saturation_levels() {
    let size = Size::new(13, 11).unwrap();
    let options = DevelopOptions {
        white_balance: WhiteBalance::Gains([2., 1., 1.5]),
        ..Default::default()
    };
    let developed = develop::develop(frame(size), &options, &CpuBackend).unwrap();
    assert_eq!(developed.metadata["highlight-stage"], "linear-bayer");
    assert!(!developed.metadata.contains_key("highlight-saturation"));
}

/// On a Bayer frame the lateral warp and the axial pass run at the start of
/// the highlight stage, before RHI, with the clipped set held for it.
#[test]
fn ca_corrections_precede_rhi_on_the_mosaic() {
    use vkraw_core::{axial_ca, lateral_ca};
    let size = Size::new(160, 144).unwrap();
    let solve =
        lateral_ca::Solve::from_numbers(&[-2e-3, 1e-3, 0., 1e-3, 0., 2e-3, 0., -1e-3, 0., 1e-3])
            .unwrap();
    let axial = axial_ca::Settings::default();
    let mut reference = frame(size);
    let threshold = RHI.cfa_clip_fraction().unwrap();
    let pattern = reference.mosaic.pattern;
    let warped = lateral_ca::mosaic::warp(
        &reference.mosaic,
        Rect::full(size),
        &solve,
        Some([threshold; 3]),
    )
    .unwrap();
    reference.mosaic = CfaImage::new(warped, pattern).unwrap();
    let corrected = axial_ca::correct_mosaic(&reference.mosaic, [1.; 3], &axial).unwrap();
    reference.mosaic = CfaImage::new(corrected, pattern).unwrap();
    RHI.apply_cfa(
        &mut reference.mosaic,
        Rect::full(size),
        [1.; 3],
        [2., 1., 1.5],
        &vkraw_core::highlight::Solver::new(&CpuBackend),
    )
    .unwrap()
    .unwrap();
    let backend = ObservingBackend {
        expected: reference.mosaic.samples().to_vec(),
        device_transfer: false,
    };
    let options = DevelopOptions {
        highlight: std::sync::Arc::new(RHI),
        white_balance: WhiteBalance::Gains([2., 1., 1.5]),
        lateral_ca: Some(Default::default()),
        lateral_ca_source: lateral_ca::Source::Fixed(solve),
        axial_ca: Some(axial),
        ..Default::default()
    };
    let developed = develop::develop(frame(size), &options, &backend).unwrap();
    assert!(developed.metadata["lateral-ca"].starts_with("mosaic;"));
    assert!(developed.metadata["axial-ca"].starts_with("mosaic;"));
}
