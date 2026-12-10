//! Movie frames a backend converts to Y'CbCr itself ([`Output::Video`]): the
//! crop the develop hands it, the encoder taking its planes as they are, and
//! a movie export asking for them.
#[path = "../../../tests/support/dng.rs"]
#[allow(dead_code)]
mod dng;
use std::sync::{Arc, Mutex};
use vkraw_core::color::output::Transform;
use vkraw_core::{
    backend::{ComputeBackend, CpuBackend, DemosaicAlgorithm, Developed, Output, VideoOutput},
    color::{
        camera::WhiteBalance,
        curve::{Curve, CurveTable},
        processing::PixelColor,
    },
    develop::{self, DevelopOptions, DevelopedPixels},
    highlight::OFF,
    image::{
        BayerPattern, CfaImage, Interpolation, Linear, Orientation, Plane, Rect, RgbImage, Size,
    },
    prores::{
        ColorTags, FrameRate,
        encode::{self, Profile, Settings, VideoPlanes, VideoTarget},
    },
    raw::{CameraMetadata, RawFrame},
    transfer::DemosaicTransfer,
};

/// CPU demosaic and colour, then the host conversion of the crop it is
/// given, recording that crop.
#[derive(Default)]
struct VideoBackend {
    crops: Mutex<Vec<Option<Rect>>>,
}
impl ComputeBackend for VideoBackend {
    fn try_develop(
        &self,
        algorithm: &dyn DemosaicAlgorithm,
        input: &CfaImage<Linear>,
        curve: &dyn DemosaicTransfer,
        color: &PixelColor,
        output: Output,
    ) -> anyhow::Result<Option<Developed>> {
        let Output::Video(VideoOutput { target, crop }) = output else {
            return Ok(None);
        };
        self.crops.lock().unwrap().push(crop);
        let encoded = vkraw_core::transfer::encode_bayer(
            CfaImage::new(
                Plane::new(input.size(), input.samples().to_vec())?,
                input.pattern,
            )?,
            curve,
        );
        let mut rgb =
            vkraw_core::transfer::decode_rgb(CpuBackend.demosaic(algorithm, &encoded)?, curve);
        color.apply(&mut rgb)?;
        let crop = crop.unwrap_or(Rect::full(rgb.size()));
        let planes = encode::convert(&DevelopedPixels::Rgb(rgb), crop, &target)?;
        Ok(Some(Developed::Video(planes)))
    }
    fn name(&self) -> &'static str {
        "video"
    }
    fn supports_transfer(&self, _: &dyn DemosaicAlgorithm, _: &dyn DemosaicTransfer) -> bool {
        true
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
        input: &CfaImage<Interpolation>,
    ) -> anyhow::Result<RgbImage<Interpolation>> {
        CpuBackend.demosaic(algorithm, input)
    }
}

fn frame(size: Size, crop: Rect) -> RawFrame {
    let pattern = BayerPattern::Rggb;
    RawFrame {
        mosaic: CfaImage::new(
            Plane::from_fn(size, |x, y| {
                (0.05 + 1.4 * ((x * 7 + y * 3) % 23) as f32 / 22.)
                    * [0.9, 0.6, 0.4][pattern.channel(x, y)]
            }),
            pattern,
        )
        .unwrap(),
        crop,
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
fn settings(profile: Profile) -> Settings {
    Settings {
        profile,
        rate: FrameRate::new(24, 1).unwrap(),
        tags: ColorTags {
            primaries: 1,
            transfer: 1,
            matrix: 1,
        },
        pixel_aspect: vkraw_core::image::PixelAspect::Auto,
        framing: vkraw_core::framing::Framing::default(),
        capture_time: false,
    }
}
fn target(settings: &Settings) -> Arc<VideoTarget> {
    let transform = Transform {
        curve: CurveTable::new(Curve::LogC3),
        cube: None,
    };
    Arc::new(VideoTarget::new(Arc::new(transform), settings))
}

#[test]
fn a_video_develop_is_cropped_by_the_backend_and_coded_as_the_host_codes_it() {
    let size = Size::new(41, 29).unwrap();
    // An odd crop x: 4:2:2 pairs start at the crop, not the frame.
    let crop = Rect {
        x: 3,
        y: 2,
        width: 33,
        height: 21,
    };
    let options = DevelopOptions {
        highlight: Arc::new(OFF),
        white_balance: WhiteBalance::Gains([2., 1., 1.5]),
        crop: vkraw_core::develop::CropMode::Default,
        ..Default::default()
    };
    for profile in [Profile::Hq, Profile::P4444] {
        let settings = settings(profile);
        let target = target(&settings);
        let backend = VideoBackend::default();
        let output = Output::Video(VideoOutput {
            target: target.clone(),
            crop: None,
        });
        let mut video =
            develop::develop_for_output(frame(size, crop), &options, &backend, output.clone())
                .unwrap();
        assert_eq!(*backend.crops.lock().unwrap(), [Some(crop)]);
        assert_eq!(video.crop, crop);
        let DevelopedPixels::Video(planes) = &video.pixels else {
            panic!("expected Y'CbCr planes")
        };
        assert!(video.trace.step(vkraw_core::develop::VIDEO_STEP).is_some());
        assert_eq!((planes.width, planes.height), (crop.width, crop.height));
        let cw = target.chroma_width(crop.width);
        assert_eq!(
            planes.planes.each_ref().map(Vec::len),
            [
                crop.width * crop.height * 2,
                cw * crop.height * 2,
                cw * crop.height * 2
            ]
        );
        let coded = encode::encode(&mut video.pixels, video.crop, &target, &settings, 1).unwrap();
        // The host route: a backend without the conversion returns RGB.
        let mut host =
            develop::develop_for_output(frame(size, crop), &options, &CpuBackend, output.clone())
                .unwrap();
        assert!(matches!(host.pixels, DevelopedPixels::Rgb(_)));
        let expected = encode::encode(&mut host.pixels, host.crop, &target, &settings, 1).unwrap();
        assert_eq!(coded, expected, "{profile:?}");
    }
}

#[test]
fn a_set_crop_is_kept_and_mismatched_planes_are_refused() {
    let settings = settings(Profile::Hq);
    let target = target(&settings);
    let crop = Rect {
        x: 1,
        y: 1,
        width: 8,
        height: 4,
    };
    let other = Rect { x: 0, ..crop };
    let set = Output::Video(VideoOutput {
        target: target.clone(),
        crop: Some(crop),
    });
    assert_eq!(set.clone().cropped(other), set);
    assert_eq!(Output::Half.cropped(other), Output::Half);
    let planes = |width: usize, height: usize| {
        DevelopedPixels::Video(VideoPlanes {
            width,
            height,
            planes: [
                vec![0; width * height * 2],
                vec![0; width.div_ceil(2) * height * 2],
                vec![0; width.div_ceil(2) * height * 2],
            ],
        })
    };
    assert!(encode::encode(&mut planes(8, 4), crop, &target, &settings, 1).is_ok());
    assert!(encode::encode(&mut planes(8, 5), crop, &target, &settings, 1).is_err());
    // 4:2:2 planes for a 4:4:4 movie.
    let p4444 = self::settings(Profile::P4444);
    assert!(encode::encode(&mut planes(8, 4), crop, &target, &p4444, 1).is_err());
}

/// A movie export asks the backend for each frame's Y'CbCr codes, and codes
/// them as they come: the movie equals one a host backend makes.
#[test]
fn a_movie_export_asks_for_video_frames() {
    let dir = tempfile::tempdir().unwrap();
    let jobs: Vec<_> = (0..3)
        .map(|i| {
            let input = dir.path().join(format!("clip_{i:04}.DNG"));
            std::fs::write(&input, dng::fixture_with_size(66, 46)).unwrap();
            vkraw_core::scheduling::Job {
                input: input.into(),
                output: dir.path().join("unused.exr"),
            }
        })
        .collect();
    let settings = settings(Profile::Hq);
    let transform = Arc::new(Transform {
        curve: CurveTable::new(Curve::LogC3),
        cube: None,
    });
    let export = |backend: &dyn ComputeBackend, name: &str| {
        let output = dir.path().join(name);
        vkraw_core::prores::movie::run(
            &vkraw_core::prores::movie::Movie {
                jobs: &jobs,
                slots: &[0, 1, 2],
                frames: 3,
                output: &output,
                overwrite: false,
            },
            &DevelopOptions {
                highlight: Arc::new(OFF),
                ..Default::default()
            },
            &settings,
            &transform,
            &vkraw_core::scheduling::ScheduleOptions {
                threads: 2,
                max_inflight: 2,
                ..Default::default()
            },
            backend,
            None,
            |_| {},
        )
        .unwrap();
        std::fs::read(output).unwrap()
    };
    let backend = VideoBackend::default();
    let video = export(&backend, "video.mov");
    let crops = backend.crops.lock().unwrap().clone();
    assert_eq!(crops.len(), 3);
    // The fixtures are turned a quarter (EXIF 6): the crop is the turned
    // frame's.
    assert!(
        crops.iter().all(|c| c.is_some_and(|c| c.width < c.height)),
        "{crops:?}"
    );
    // The coded frames, not the header's creation time.
    assert_eq!(mdat(&video), mdat(&export(&CpuBackend, "host.mov")));
}
/// The payload of a QuickTime file's `mdat` box.
fn mdat(file: &[u8]) -> &[u8] {
    let mut at = 0;
    while at + 8 <= file.len() {
        let size = u32::from_be_bytes(file[at..at + 4].try_into().unwrap()) as usize;
        let (header, size) = match size {
            1 => (
                16,
                u64::from_be_bytes(file[at + 8..at + 16].try_into().unwrap()) as usize,
            ),
            0 => (8, file.len() - at),
            size => (8, size),
        };
        if &file[at + 4..at + 8] == b"mdat" {
            return &file[at + header..at + size];
        }
        at += size;
    }
    panic!("no mdat box")
}
