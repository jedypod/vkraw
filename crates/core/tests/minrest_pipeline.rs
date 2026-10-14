use vkdemosaic_core::{
    backend::{ComputeBackend, CpuBackend, DemosaicAlgorithm},
    color::camera::WhiteBalance,
    develop::{self, CfaMode, DevelopOptions, DevelopedPixels},
    encoding::ExrSettings,
    highlight::{HighlightReconstruction, MINREST, OFF},
    image::{
        BayerImage, BayerPattern, Interpolation, Linear, Orientation, Plane, Rect, RgbImage, Size,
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
    fn try_demosaic_with_transfer(
        &self,
        _: &dyn DemosaicAlgorithm,
        image: &BayerImage<Linear>,
        _: &dyn DemosaicTransfer,
    ) -> anyhow::Result<Option<RgbImage<Linear>>> {
        assert_eq!(image.samples(), &self.expected);
        Ok(self.device_transfer.then(|| {
            RgbImage::from_planes(std::array::from_fn(|c| {
                Plane::new(image.size(), vec![[1., 8., 27.][c]; image.size().pixels()]).unwrap()
            }))
            .unwrap()
        }))
    }
    fn demosaic(
        &self,
        _: &dyn DemosaicAlgorithm,
        image: &BayerImage<Interpolation>,
    ) -> anyhow::Result<RgbImage<Interpolation>> {
        assert!(!self.device_transfer);
        let mut expected = self.expected.clone();
        transfer::SRGB.forward(&mut expected);
        assert_eq!(image.samples(), &expected);
        Ok(RgbImage::from_planes(std::array::from_fn(|c| {
            let mut data = vec![[1., 8., 27.][c]; image.size().pixels()];
            transfer::SRGB.forward(&mut data);
            Plane::new(image.size(), data).unwrap()
        }))
        .unwrap())
    }
}

fn frame(size: Size) -> RawFrame {
    let pattern = BayerPattern::Bggr;
    RawFrame {
        mosaic: BayerImage::new(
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
        orientation: Orientation(1),
        clipping: [1.; 3],
        white_level: 1.,
        metadata: CameraMetadata::default(),
    }
}

#[test]
fn minrest_precedes_host_and_device_demosaic_transfer_and_wb_stays_after() {
    let size = Size::new(13, 11).unwrap();
    let mut reference = frame(size);
    let original = reference.mosaic.samples().to_vec();
    MINREST
        .apply_bayer(
            &mut reference.mosaic,
            reference.clipping,
            [2., 1., 1.5],
            &CpuBackend,
        )
        .unwrap();
    assert_ne!(reference.mosaic.samples(), &original);
    for device_transfer in [false, true] {
        let backend = ObservingBackend {
            expected: reference.mosaic.samples().to_vec(),
            device_transfer,
        };
        let options = DevelopOptions {
            highlight: std::sync::Arc::new(MINREST),
            white_balance: WhiteBalance::Gains([2., 1., 1.5]),
            ..Default::default()
        };
        let developed = develop::develop(frame(size), &options, &backend).unwrap();
        assert_eq!(developed.metadata["highlight"], "minrest");
        assert!(developed.highlight_time.is_some());
        assert_eq!(developed.metadata["highlight-iterations"], "8");
        assert_eq!(developed.metadata["highlight-tolerance"], "0.0001");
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
fn scheduler_reserves_minrest_scratch_and_bayer_export_bypasses_it() {
    let size = Size::new(103, 97).unwrap();
    let settings = ExrSettings {
        parallel_blocks: Some(1),
        ..Default::default()
    };
    let mut options = DevelopOptions {
        highlight: std::sync::Arc::new(OFF),
        ..Default::default()
    };
    // Before decode, minrest declares 192 bytes per photosite. A declared
    // scratch is reserved beside the larger RGB buffers, as the method's stage
    // is unknown until it runs; that phase then outgrows every other phase of
    // a 1 MP frame and alone sets the reservation beside the shared workspace.
    let large = Size::new(1030, 970).unwrap();
    let baseline = scheduling::estimate(large, 1234, &options, &settings, &CpuBackend).unwrap();
    options.highlight = std::sync::Arc::new(MINREST);
    let minrest = scheduling::estimate(large, 1234, &options, &settings, &CpuBackend).unwrap();
    let workspace = CpuBackend
        .resources(large, options.algorithm)
        .unwrap()
        .workspace_bytes;
    assert!(minrest > baseline);
    assert_eq!(
        minrest,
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
    options.highlight = std::sync::Arc::new(MINREST);
    let raw = frame(size);
    let original = raw.mosaic.samples().to_vec();
    let developed = develop::develop(raw, &options, &CpuBackend).unwrap();
    assert_eq!(developed.metadata["highlight"], "bypass");
    let DevelopedPixels::Bayer { plane, .. } = developed.pixels else {
        panic!("expected Bayer")
    };
    assert_eq!(plane.data(), &original);
}

struct CheckingClipping([f32; 3]);
impl HighlightReconstruction for CheckingClipping {
    fn name(&self) -> &'static str {
        "checking"
    }
    fn apply(&self, _: &mut RgbImage<Linear>, _: [f32; 3]) -> anyhow::Result<()> {
        panic!("Bayer reconstruction must bypass the RGB method")
    }
    fn apply_bayer(
        &self,
        _: &mut BayerImage<Linear>,
        clipping: [f32; 3],
        gains: [f32; 3],
        _: &dyn ComputeBackend,
    ) -> anyhow::Result<bool> {
        assert_eq!(clipping, self.0);
        assert_eq!(gains, [2., 1., 1.5]);
        Ok(true)
    }
}

#[test]
fn plateau_references_reach_reconstruction_without_rescaling_cfa_or_normalization_metadata() {
    let size = Size::new(513, 511).unwrap();
    let mut raw = frame(size);
    raw.mosaic = BayerImage::new(
        Plane::from_fn(size, |x, y| {
            (0.15 + 1.9 * x as f32 / 512. + 0.3 * y as f32 / 510.).min(1.3)
        }),
        BayerPattern::Bggr,
    )
    .unwrap();
    let expected =
        vkdemosaic_core::highlight::clipping::estimate(&raw.mosaic, raw.active_area, raw.clipping)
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
