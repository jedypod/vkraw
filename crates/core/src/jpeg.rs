//! Display-referred JPEG files, one per frame: developed RGB through the
//! output [`Transform`] (the colorspace's log curve and an optional LUT),
//! rounded to 8-bit codes and coded by jpeg-encoder. vkraw adds no display
//! transform and writes no colour profile, so the LUT decides how a viewer,
//! which assumes sRGB, shows the file; without one it holds log codes.
use crate::backend::ComputeBackend;
use crate::color::output::{SPAN, Source, Transform};
use crate::develop::{DevelopOptions, DevelopedFrame, DevelopedPixels};
use crate::encoding::{self, ExrSampleType, ExrSettings, PendingFile};
use crate::framing::Framing;
use crate::image::{PixelAspect, Rect};
use crate::scheduling::{self, BatchReport, Event, Job, ScheduleOptions, SharedResources};
use anyhow::{Context, Result, bail, ensure};
use jpeg_encoder::{
    ChromaSubsamplingMethod, ColorType, Encoder, PixelDensity, PixelDensityUnit, SamplingFactor,
};
use rayon::prelude::*;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

/// Chroma subsampling: how many chroma samples the file keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Subsampling {
    /// Full-resolution chroma.
    #[default]
    S444,
    /// Half the horizontal chroma resolution.
    S422,
    /// Half the horizontal and vertical chroma resolution.
    S420,
}
impl Subsampling {
    pub const ALL: [Self; 3] = [Self::S444, Self::S422, Self::S420];
    pub fn name(self) -> &'static str {
        match self {
            Self::S444 => "444",
            Self::S422 => "422",
            Self::S420 => "420",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::S444 => "4:4:4",
            Self::S422 => "4:2:2",
            Self::S420 => "4:2:0",
        }
    }
    pub fn parse(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|s| s.name() == name)
            .with_context(|| {
                format!("unknown JPEG chroma subsampling: {name}; use 444, 422 or 420")
            })
    }
    fn factor(self) -> SamplingFactor {
        match self {
            Self::S444 => SamplingFactor::R_4_4_4,
            Self::S422 => SamplingFactor::R_4_2_2,
            Self::S420 => SamplingFactor::R_4_2_0,
        }
    }
}

/// How each frame is coded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Quantization quality, within [`Self::QUALITY_RANGE`].
    pub quality: u8,
    pub subsampling: Subsampling,
    /// Progressive scans instead of one baseline scan.
    pub progressive: bool,
    /// Huffman tables fitted to each frame: smaller files, a slower encode.
    /// Off by default: zune-jpeg 0.5, which image-rs reads JPEG with,
    /// misdecodes baseline files coded this way (libjpeg and FFmpeg agree
    /// with each other and with the source).
    pub optimize_huffman: bool,
    /// The ratio the JFIF header declares; a batch resolves Auto for each
    /// frame from its source ([`PixelAspect::resolve`]).
    pub pixel_aspect: PixelAspect,
    /// Crop and size, resampled on the colorspace's log codes.
    pub framing: Framing,
}
impl Settings {
    pub const QUALITY_RANGE: std::ops::RangeInclusive<u8> = 1..=100;
    pub const DEFAULT_QUALITY: u8 = 95;
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            quality: Self::DEFAULT_QUALITY,
            subsampling: Subsampling::default(),
            progressive: false,
            optimize_huffman: false,
            pixel_aspect: PixelAspect::Auto,
            framing: Framing::default(),
        }
    }
}

/// Host bytes per output pixel a frame's encode holds: its 8-bit RGB codes
/// and the coded file, which at quality 100 and 4:4:4 can approach them.
const CODEC_BYTES_PER_PIXEL: usize = 6;

/// `crop` of `pixels` as interleaved 8-bit RGB codes through `transform`,
/// rows converted in parallel on the current pool.
pub fn rgb8(pixels: &DevelopedPixels, crop: Rect, transform: &Transform) -> Result<Vec<u8>> {
    codes8(&Source::Developed { pixels, crop }, transform)
}
/// [`rgb8`] of a framed [`Source`].
pub fn codes8(source: &Source<'_>, transform: &Transform) -> Result<Vec<u8>> {
    let (stride, planes, crop) = source.planes()?;
    let (w, h) = (crop.width, crop.height);
    ensure!(w > 0 && h > 0, "a JPEG frame cannot be empty");
    let mut out = vec![0u8; w * h * 3];
    out.par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(row, out)| {
            let start = (crop.y + row) * stride + crop.x;
            let mut rgb = [[0f32; 3]; SPAN];
            for (i, out) in out.chunks_mut(SPAN * 3).enumerate() {
                let rgb = &mut rgb[..out.len() / 3];
                planes.codes(start + i * SPAN, rgb, transform);
                for (p, o) in rgb.iter().zip(out.as_chunks_mut::<3>().0) {
                    *o = p.map(code);
                }
            }
        });
    Ok(out)
}
/// A code value as 8 bits, clipped to [0, 1]; NaN is 0.
fn code(v: f32) -> u8 {
    (v.clamp(0., 1.) * 255. + 0.5) as u8
}

/// Code `rgb`, `width`×`height` interleaved 8-bit RGB, as a JPEG file whose
/// pixels are `pixel_aspect` times as wide as they are high.
pub fn encode(
    rgb: &[u8],
    width: usize,
    height: usize,
    pixel_aspect: f64,
    settings: &Settings,
) -> Result<Vec<u8>> {
    ensure!(
        Settings::QUALITY_RANGE.contains(&settings.quality),
        "JPEG quality must be within 1–100"
    );
    let (Ok(w), Ok(h)) = (u16::try_from(width), u16::try_from(height)) else {
        bail!("a JPEG is at most 65535 pixels wide and high, the frame is {width}x{height}");
    };
    ensure!(
        rgb.len() == width * height * 3,
        "RGB data does not match its size"
    );
    // JFIF density without a unit is the pixel aspect ratio Y:X.
    let (horizontal, vertical) = crate::image::aspect_spacing(pixel_aspect)?;
    let (Ok(x), Ok(y)) = (u16::try_from(vertical), u16::try_from(horizontal)) else {
        bail!("pixel aspect ratio {pixel_aspect} does not fit a JPEG header");
    };
    let mut data = Vec::with_capacity(rgb.len() / 4);
    let mut encoder = Encoder::new(&mut data, settings.quality);
    encoder.set_sampling_factor(settings.subsampling.factor());
    encoder.set_chroma_subsampling_method(ChromaSubsamplingMethod::Average);
    encoder.set_progressive(settings.progressive);
    encoder.set_optimized_huffman_tables(settings.optimize_huffman);
    encoder.set_density(PixelDensity {
        density: (x, y),
        unit: PixelDensityUnit::PixelAspectRatio,
    });
    encoder.encode(rgb, w, h, ColorType::Rgb)?;
    Ok(data)
}

/// Write `frame` to an unpublished file beside `path`, published by
/// [`PendingFile::finish`].
pub fn write_pending(
    path: &Path,
    frame: &DevelopedFrame,
    settings: &Settings,
    transform: &Transform,
    overwrite: bool,
) -> Result<PendingFile> {
    let aspect = settings
        .pixel_aspect
        .resolve(frame.pixel_aspect, frame.applied_orientation);
    let (source, aspect) = Source::framed(
        &frame.pixels,
        frame.crop,
        &settings.framing,
        aspect,
        transform,
    )?;
    let (width, height) = source.size();
    let rgb = codes8(&source, transform)?;
    drop(source);
    let data = encode(&rgb, width, height, aspect, settings)?;
    drop(rgb);
    let mut temporary = encoding::temporary_beside(path)?;
    temporary
        .write_all(&data)
        .with_context(|| format!("write {}", path.display()))?;
    Ok(PendingFile::new(temporary, path, overwrite))
}

/// Develop `jobs` and write each as a JPEG at its output, on the shared
/// scheduler as an EXR batch is.
#[allow(clippy::too_many_arguments)]
pub fn run(
    jobs: &[Job],
    options: &DevelopOptions,
    settings: &Settings,
    transform: &Arc<Transform>,
    overwrite: bool,
    schedule: &ScheduleOptions,
    backend: &dyn ComputeBackend,
    shared: Option<&SharedResources>,
    on_event: impl FnMut(Event<'_>),
) -> Result<BatchReport> {
    // Half sizes the plan and is what develops return: 8-bit codes need no
    // more. The EXR fields only size the plan.
    let exr = ExrSettings {
        sample_type: ExrSampleType::Half,
        overwrite,
        codec_bytes_per_pixel: CODEC_BYTES_PER_PIXEL,
        framing: settings.framing,
        ..ExrSettings::default()
    };
    scheduling::run_with_encoder(
        jobs,
        options,
        &exr,
        None,
        schedule,
        backend,
        shared,
        on_event,
        |job, frame, _, _| write_pending(&job.output, frame, settings, transform, overwrite),
        |_, pending: PendingFile| pending.finish(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::curve::{Curve, CurveTable};
    use crate::image::{Plane, RgbImage, Size};

    fn image(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 3]) -> DevelopedPixels {
        let size = Size::new(w, h).unwrap();
        let planes = std::array::from_fn(|c| {
            let data = (0..w * h).map(|i| f(i % w, i / w)[c]).collect();
            Plane::new(size, data).unwrap()
        });
        DevelopedPixels::Rgb(RgbImage::from_planes(planes).unwrap())
    }
    fn logc3() -> Transform {
        Transform {
            curve: CurveTable::new(Curve::LogC3),
            cube: None,
        }
    }
    /// The decoded RGB and size of `data`.
    fn decode(data: &[u8]) -> (Vec<u8>, usize, usize) {
        let mut decoder = jpeg_decoder::Decoder::new(data);
        let pixels = decoder.decode().unwrap();
        let info = decoder.info().unwrap();
        assert_eq!(info.pixel_format, jpeg_decoder::PixelFormat::RGB24);
        (pixels, info.width.into(), info.height.into())
    }
    fn worst(a: &[u8], b: &[u8]) -> u8 {
        a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max().unwrap()
    }

    #[test]
    fn crop_is_coded_through_the_curve() {
        let pixels = image(40, 20, |x, _| [x as f32 / 40.; 3]);
        let crop = Rect {
            x: 4,
            y: 2,
            width: 33,
            height: 15,
        };
        let transform = logc3();
        let rgb = rgb8(&pixels, crop, &transform).unwrap();
        assert_eq!(rgb.len(), 33 * 15 * 3);
        // Row 3, column 6 of the crop is source column 10.
        let expected = code(transform.curve.apply(10. / 40.));
        assert_eq!(rgb[(3 * 33 + 6) * 3..][..3], [expected; 3]);
        let settings = Settings {
            quality: 100,
            ..Settings::default()
        };
        let (decoded, w, h) = decode(&encode(&rgb, 33, 15, 1., &settings).unwrap());
        assert_eq!((w, h), (33, 15));
        assert!(worst(&decoded, &rgb) <= 3);
    }
    #[test]
    fn codes_clip_and_nan_is_black() {
        assert_eq!(
            [-1., 0., 0.5, 1., 2., f32::NAN].map(code),
            [0, 0, 128, 255, 255, 0]
        );
    }
    #[test]
    fn every_setting_decodes_and_the_aspect_is_declared() {
        // A smooth frame, so coding error stays small at quality 90.
        let pixels = image(64, 48, |x, y| [x as f32 / 64., y as f32 / 48., 0.18]);
        let rgb = rgb8(&pixels, Rect::full(Size::new(64, 48).unwrap()), &logc3()).unwrap();
        for (subsampling, bound) in Subsampling::ALL.into_iter().zip([8, 16, 16]) {
            assert_eq!(Subsampling::parse(subsampling.name()).unwrap(), subsampling);
            let mut baseline = None;
            for progressive in [false, true] {
                for optimize_huffman in [false, true] {
                    let settings = Settings {
                        quality: 90,
                        subsampling,
                        progressive,
                        optimize_huffman,
                        pixel_aspect: PixelAspect::Auto,
                        framing: crate::framing::Framing::default(),
                    };
                    let data = encode(&rgb, 64, 48, 2., &settings).unwrap();
                    let (decoded, w, h) = decode(&data);
                    assert_eq!((w, h), (64, 48));
                    assert!(worst(&decoded, &rgb) <= bound, "{settings:?}");
                    // Scans and Huffman tables are lossless: every variant
                    // decodes to the baseline file's pixels.
                    assert_eq!(&decoded, baseline.get_or_insert_with(|| decoded.clone()));
                    // APP0 JFIF: no unit, X density 1, Y density 2 (pixels
                    // twice as wide as high).
                    assert_eq!(&data[6..11], b"JFIF\0");
                    assert_eq!(&data[13..18], &[0, 0, 1, 0, 2]);
                }
            }
        }
    }
    #[test]
    fn bad_input_is_an_error() {
        let rgb = vec![0; 3 * 4];
        let settings = Settings::default();
        assert!(encode(&rgb, 2, 2, 1., &settings).is_ok());
        assert!(encode(&rgb, 3, 2, 1., &settings).is_err());
        assert!(
            encode(
                &rgb,
                2,
                2,
                1.,
                &Settings {
                    quality: 0,
                    ..settings
                }
            )
            .is_err()
        );
        assert!(encode(&[], 70000, 0, 1., &settings).is_err());
        let pixels = image(8, 8, |_, _| [0.; 3]);
        let outside = Rect {
            x: 4,
            y: 0,
            width: 8,
            height: 8,
        };
        assert!(rgb8(&pixels, outside, &logc3()).is_err());
        assert!(Subsampling::parse("411").is_err());
    }
}
