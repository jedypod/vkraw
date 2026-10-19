//! When the pipeline asks a backend for fused half-float output, and what it
//! does with the result.
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use vkraw_core::{
    backend::{ComputeBackend, CpuBackend, DemosaicAlgorithm, Developed},
    color::{camera::WhiteBalance, processing::PixelColor},
    develop::{self, DevelopOptions, DevelopedPixels},
    encoding::{self, ExrCompression, ExrSampleType, ExrSettings, Metadata},
    highlight::{HighlightReconstruction, OFF, RHI},
    image::{
        BayerImage, BayerPattern, HalfRgbImage, Interpolation, Linear, Orientation, Plane, Rect,
        RgbImage, Size,
    },
    raw::{CameraMetadata, RawFrame},
    transfer::DemosaicTransfer,
};

/// An RGB highlight stage, which the half hook must not skip.
struct RgbStage;
impl HighlightReconstruction for RgbStage {
    fn name(&self) -> &'static str {
        "rgb-stage"
    }
    fn apply(&self, _: &mut RgbImage<Linear>, _: [f32; 3]) -> anyhow::Result<()> {
        Ok(())
    }
}
/// CPU demosaic, plus a half hook that records its colour and reproduces the
/// host path's output exactly.
#[derive(Default)]
struct HalfBackend {
    calls: AtomicUsize,
    color: std::sync::Mutex<Option<PixelColor>>,
}
impl ComputeBackend for HalfBackend {
    fn try_develop(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<Linear>,
        curve: &dyn DemosaicTransfer,
        color: &PixelColor,
        sample_type: ExrSampleType,
    ) -> anyhow::Result<Option<Developed>> {
        if sample_type != ExrSampleType::Half {
            return Ok(None);
        }
        self.calls.fetch_add(1, Ordering::Relaxed);
        *self.color.lock().unwrap() = Some(*color);
        let encoded = vkraw_core::transfer::encode_bayer(
            BayerImage::new(
                Plane::new(input.size(), input.samples().to_vec())?,
                input.pattern,
            )?,
            curve,
        );
        let mut rgb =
            vkraw_core::transfer::decode_rgb(CpuBackend.demosaic(algorithm, &encoded)?, curve);
        vkraw_core::color::processing::apply(
            &mut rgb,
            color.gains,
            [1.; 3],
            &OFF,
            color.matrix.map(|r| r.map(f64::from)),
        )?;
        Ok(Some(Developed::Half(HalfRgbImage::from_rgb(&rgb))))
    }
    fn name(&self) -> &'static str {
        "half"
    }
    fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
        true
    }
    fn working_bytes(
        &self,
        size: Size,
        algorithm: &dyn DemosaicAlgorithm,
    ) -> anyhow::Result<usize> {
        CpuBackend.working_bytes(size, algorithm)
    }
    fn demosaic(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &BayerImage<Interpolation>,
    ) -> anyhow::Result<RgbImage<Interpolation>> {
        CpuBackend.demosaic(algorithm, input)
    }
}

fn frame(size: Size) -> RawFrame {
    let pattern = BayerPattern::Rggb;
    RawFrame {
        mosaic: BayerImage::new(
            Plane::from_fn(size, |x, y| {
                (0.05 + 1.4 * ((x * 7 + y * 3) % 23) as f32 / 22.)
                    * [0.9, 0.6, 0.4][pattern.channel(x, y)]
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
fn half_output_is_fused_only_for_half_samples_and_identity_rgb_highlights() {
    let size = Size::new(41, 29).unwrap();
    let backend = HalfBackend::default();
    let options = |highlight: vkraw_core::highlight::Method| DevelopOptions {
        highlight,
        white_balance: WhiteBalance::Gains([2., 1., 1.5]),
        ..Default::default()
    };
    // RHI handles highlights on Bayer data, so the RGB stage is identity.
    for highlight in [
        Arc::new(RHI) as vkraw_core::highlight::Method,
        Arc::new(OFF),
    ] {
        let fused = develop::develop_for_output(
            frame(size),
            &options(highlight.clone()),
            &backend,
            ExrSampleType::Half,
        )
        .unwrap();
        let DevelopedPixels::RgbHalf(half) = fused.pixels else {
            panic!("expected fused half output")
        };
        assert_eq!(fused.color_time, std::time::Duration::ZERO);
        let host = develop::develop(frame(size), &options(highlight), &CpuBackend).unwrap();
        let DevelopedPixels::Rgb(rgb) = host.pixels else {
            panic!("expected RGB")
        };
        assert_eq!(half, HalfRgbImage::from_rgb(&rgb));
        assert_eq!(
            fused.metadata,
            host.metadata
                .into_iter()
                .map(|(k, v)| (k, if v == "cpu" { "half".into() } else { v }))
                .collect::<Metadata>()
        );
        assert_eq!(backend.color.lock().unwrap().unwrap().gains, [2., 1., 1.5]);
        // The lossless half writer stores exactly these samples.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("half.exr");
        encoding::write_half(
            &path,
            &half,
            Rect::full(size),
            Orientation(1),
            &ExrSettings {
                compression: ExrCompression::Zips,
                ..Default::default()
            },
            &Metadata::new(),
            None,
        )
        .unwrap();
        let decoded = exr::prelude::read_first_flat_layer_from_file(&path).unwrap();
        for (channel, plane) in decoded.layer_data.channel_data.list.iter().zip([2, 1, 0]) {
            let exr::prelude::FlatSamples::F16(samples) = &channel.sample_data else {
                panic!("expected half samples")
            };
            let bits: Vec<u16> = samples.iter().map(|v| v.to_bits()).collect();
            assert_eq!(&bits, &half.planes()[plane]);
        }
        assert!(
            encoding::write_half(
                &dir.path().join("float.exr"),
                &half,
                Rect::full(size),
                Orientation(1),
                &ExrSettings {
                    sample_type: ExrSampleType::Float,
                    ..Default::default()
                },
                &Metadata::new(),
                None,
            )
            .is_err()
        );
    }
    let calls = backend.calls.load(Ordering::Relaxed);
    // Float output, an RGB highlight stage and plain `develop` keep f32.
    for (highlight, sample_type) in [
        (
            Arc::new(RHI) as vkraw_core::highlight::Method,
            ExrSampleType::Float,
        ),
        (Arc::new(RgbStage), ExrSampleType::Half),
    ] {
        let developed =
            develop::develop_for_output(frame(size), &options(highlight), &backend, sample_type)
                .unwrap();
        assert!(matches!(developed.pixels, DevelopedPixels::Rgb(_)));
    }
    let developed = develop::develop(frame(size), &options(Arc::new(OFF)), &backend).unwrap();
    assert!(matches!(developed.pixels, DevelopedPixels::Rgb(_)));
    assert_eq!(backend.calls.load(Ordering::Relaxed), calls);
    // Backends without the hook keep the host path for half output too.
    let developed = develop::develop_for_output(
        frame(size),
        &options(Arc::new(OFF)),
        &CpuBackend,
        ExrSampleType::Half,
    )
    .unwrap();
    assert!(matches!(developed.pixels, DevelopedPixels::Rgb(_)));
}
