//! Developed scene-linear RGB to ProRes frames: the colorspace's log curve, an optional
//! 3D LUT on the log codes, then BT.709 video-range YCbCr (10-bit 4:2:2 or 12-bit
//! 4:4:4). Ported from Jed Smith's proresenc `convert.rs` and its encoder setup.
use super::{ColorTags, FrameRate};
use crate::color::{cube::Cube, curve::CurveTable};
use crate::develop::DevelopedPixels;
use crate::image::Rect;
use anyhow::{Context, Result, bail, ensure};
use oxideav_core::{
    CodecId, CodecParameters, Frame, PixelFormat, Rational, VideoFrame, frame::VideoPlane,
};
use oxideav_prores::{
    encoder::{EncoderConfig, make_encoder_with_config},
    frame::{FrameMeta, Profile as Codec, frame_rate_code_from_rational},
};
use rayon::prelude::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Profile {
    Proxy,
    Lt,
    Standard,
    #[default]
    Hq,
    P4444,
    P4444Xq,
}
impl Profile {
    pub const ALL: [Self; 6] = [
        Self::Proxy,
        Self::Lt,
        Self::Standard,
        Self::Hq,
        Self::P4444,
        Self::P4444Xq,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::Proxy => "proxy",
            Self::Lt => "lt",
            Self::Standard => "standard",
            Self::Hq => "hq",
            Self::P4444 => "4444",
            Self::P4444Xq => "4444xq",
        }
    }
    pub fn parse(name: &str) -> Result<Self> {
        match Self::ALL.into_iter().find(|p| p.name() == name) {
            Some(profile) => Ok(profile),
            None => bail!("unknown ProRes profile: {name}"),
        }
    }
    /// The codec name players show.
    pub fn label(self) -> &'static str {
        match self {
            Self::Proxy => "Apple ProRes 422 Proxy",
            Self::Lt => "Apple ProRes 422 LT",
            Self::Standard => "Apple ProRes 422",
            Self::Hq => "Apple ProRes 422 HQ",
            Self::P4444 => "Apple ProRes 4444",
            Self::P4444Xq => "Apple ProRes 4444 XQ",
        }
    }
    fn codec(self) -> Codec {
        match self {
            Self::Proxy => Codec::Proxy,
            Self::Lt => Codec::Lt,
            Self::Standard => Codec::Standard,
            Self::Hq => Codec::Hq,
            Self::P4444 => Codec::Prores4444,
            Self::P4444Xq => Codec::Prores4444Xq,
        }
    }
    pub fn fourcc(self) -> [u8; 4] {
        *self.codec().fourcc()
    }
    fn is444(self) -> bool {
        matches!(self, Self::P4444 | Self::P4444Xq)
    }
    /// Host bytes per pixel an encode holds besides the developed frame: 16-bit Y, Cb
    /// and Cr planes (chroma halved for 4:2:2) and an allowance for the coded packet,
    /// which stays under two bytes per pixel even for 4444 XQ.
    pub fn codec_bytes_per_pixel(self) -> usize {
        if self.is444() { 6 + 2 } else { 4 + 2 }
    }
    /// 4:2:2 is coded from 10-bit YCbCr, 4:4:4 from 12-bit.
    fn bits(self) -> u8 {
        if self.is444() { 12 } else { 10 }
    }
}

/// How frames of one movie are coded and tagged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub profile: Profile,
    pub rate: FrameRate,
    pub tags: ColorTags,
    /// The movie's pixel aspect ratio, resolved against the first frame's
    /// recorded ratio and orientation and written as its `pasp`.
    pub pixel_aspect: crate::image::PixelAspect,
}

/// Scene-linear RGB, already in the colorspace's gamut, to RGB code values.
pub struct Transform {
    pub curve: CurveTable,
    pub cube: Option<Cube>,
}
impl Transform {
    #[inline(always)]
    pub fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        let codes = rgb.map(|v| self.curve.apply(v));
        match &self.cube {
            Some(cube) => cube.apply(codes),
            None => codes,
        }
    }
}

/// `code = r·m[0] + g·m[1] + b·m[2] + m[3]` for one output component.
type Row = [f32; 4];

/// Luma weights (KR, KB) of a tagged non-constant-luminance matrix: BT.2020 (9) or
/// BT.709 (1, used for every other tag).
fn luma_weights(matrix: u8) -> (f64, f64) {
    match matrix {
        9 => (0.2627, 0.0593),
        _ => (0.2126, 0.0722),
    }
}

/// The tagged YCbCr matrix and video-range scaling as one affine row per component.
fn matrix(bits: u8, tag: u8) -> [Row; 3] {
    let s = f64::from(1u32 << (bits - 8));
    let (kr, kb) = luma_weights(tag);
    let kg = 1. - kr - kb;
    let (cb_scale, cr_scale) = (2. * (1. - kb), 2. * (1. - kr));
    let y = [kr, kg, kb];
    let cb = [-kr / cb_scale, -kg / cb_scale, (1. - kb) / cb_scale];
    let cr = [(1. - kr) / cr_scale, -kg / cr_scale, -kb / cr_scale];
    let row = |k: [f64; 3], offset: f64, span: f64| -> Row {
        [
            (k[0] * span) as f32,
            (k[1] * span) as f32,
            (k[2] * span) as f32,
            offset as f32,
        ]
    };
    [
        row(y, 16. * s, 219. * s),
        row(cb, 128. * s, 224. * s),
        row(cr, 128. * s, 224. * s),
    ]
}

/// One movie's conversion of developed scene-linear RGB to Y'CbCr codes: the
/// [`Transform`], then the tagged matrix with video-range scaling, 4:2:2 pair
/// averaging and rounding to the profile's bits. The host conversion reads it,
/// and a backend that converts on its device ([`crate::backend::Output::Video`])
/// uploads it once, keyed by [`Self::id`].
pub struct VideoTarget {
    id: u64,
    transform: Arc<Transform>,
    is444: bool,
    bits: u8,
    rows: [Row; 3],
    limits: [f32; 4],
}
impl VideoTarget {
    pub fn new(transform: Arc<Transform>, settings: &Settings) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let profile = settings.profile;
        let bits = profile.bits();
        let s = f32::from(1u16 << (bits - 8));
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            transform,
            is444: profile.is444(),
            bits,
            rows: matrix(bits, settings.tags.matrix),
            limits: [16. * s, 235. * s, 16. * s, 240. * s],
        }
    }
    /// Distinct for every target made, so a device copy keyed by it is never stale.
    pub fn id(&self) -> u64 {
        self.id
    }
    pub fn transform(&self) -> &Transform {
        &self.transform
    }
    /// 4:4:4 chroma; otherwise 4:2:2, each chroma sample the average of a
    /// horizontal pair (an odd final pixel alone).
    pub fn is444(&self) -> bool {
        self.is444
    }
    /// Code bits: 10 or 12.
    pub fn bits(&self) -> u8 {
        self.bits
    }
    /// Y, Cb and Cr as `code = r·m[0] + g·m[1] + b·m[2] + m[3]` of the RGB codes.
    pub fn rows(&self) -> [[f32; 4]; 3] {
        self.rows
    }
    /// The video range codes are clamped to: Y low and high, chroma low and high.
    pub fn limits(&self) -> [f32; 4] {
        self.limits
    }
    /// Chroma samples per row of a frame `width` pixels wide.
    pub fn chroma_width(&self, width: usize) -> usize {
        if self.is444 { width } else { width.div_ceil(2) }
    }
}
impl PartialEq for VideoTarget {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}
impl std::fmt::Debug for VideoTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoTarget")
            .field("id", &self.id)
            .field("bits", &self.bits)
            .field("is444", &self.is444)
            .field("cube", &self.transform.cube.is_some())
            .finish()
    }
}

/// A frame's Y'CbCr codes for [`VideoTarget`]: Y, Cb and Cr planes of
/// little-endian u16 codes, rows tightly packed, chroma rows
/// [`VideoTarget::chroma_width`] samples wide.
#[derive(Debug, Default)]
pub struct VideoPlanes {
    pub width: usize,
    pub height: usize,
    pub planes: [Vec<u8>; 3],
}

#[inline(always)]
fn apply(m: &Row, [r, g, b]: [f32; 3]) -> f32 {
    r * m[0] + g * m[1] + b * m[2] + m[3]
}
/// Round to nearest and clamp to `lo..=hi`, as a little-endian word.
#[inline(always)]
fn code(v: f32, lo: f32, hi: f32) -> [u8; 2] {
    ((v.clamp(lo, hi) + 0.5) as u16).to_le_bytes()
}

/// One row's RGB codes to its Y, Cb and Cr codes. 4:2:2 chroma averages each
/// horizontal pair (the matrix is linear, so this equals averaging chroma); an odd
/// final pixel is used alone.
fn encode_row(
    rgb: &[[f32; 3]],
    is444: bool,
    m: &[Row; 3],
    limits: [f32; 4],
    y_row: &mut [[u8; 2]],
    cb_row: &mut [[u8; 2]],
    cr_row: &mut [[u8; 2]],
) {
    let [my, mcb, mcr] = m;
    let [y_lo, y_hi, c_lo, c_hi] = limits;
    for (out, &p) in y_row.iter_mut().zip(rgb) {
        *out = code(apply(my, p), y_lo, y_hi);
    }
    let chroma = |p: [f32; 3]| [mcb, mcr].map(|m| code(apply(m, p), c_lo, c_hi));
    let chroma_rows = cb_row.iter_mut().zip(cr_row.iter_mut());
    if is444 {
        for ((cb, cr), &p) in chroma_rows.zip(rgb) {
            [*cb, *cr] = chroma(p);
        }
    } else {
        let (pairs, last) = rgb.as_chunks::<2>();
        let pairs = pairs
            .iter()
            .map(|[p0, p1]| std::array::from_fn(|c| (p0[c] + p1[c]) * 0.5));
        for ((cb, cr), p) in chroma_rows.zip(pairs.chain(last.iter().copied())) {
            [*cb, *cr] = chroma(p);
        }
    }
}

/// Pixels converted per step: a span's RGB codes stay in L1 cache.
const SPAN: usize = 256;

/// The developed planes as RGB per pixel, f32 or half bits.
enum Planes<'a> {
    Float([&'a [f32]; 3]),
    Half([&'a [u16]; 3]),
}
impl Planes<'_> {
    fn read(&self, start: usize, out: &mut [[f32; 3]]) {
        match self {
            Self::Float(p) => {
                for (i, px) in out.iter_mut().enumerate() {
                    *px = p.map(|p| p[start + i]);
                }
            }
            Self::Half(p) => {
                for (i, px) in out.iter_mut().enumerate() {
                    *px = p.map(|p| exr::prelude::f16::from_bits(p[start + i]).to_f32());
                }
            }
        }
    }
}

/// YCbCr planes for `crop` of `pixels`, rows converted in parallel on the current pool:
/// the host route, and the reference for a device's conversion.
pub fn convert(pixels: &DevelopedPixels, crop: Rect, target: &VideoTarget) -> Result<VideoPlanes> {
    let (stride, planes) = match pixels {
        DevelopedPixels::Rgb(image) => {
            crop.validate(image.size())?;
            (
                image.size().width,
                Planes::Float(image.planes().each_ref().map(|p| p.data())),
            )
        }
        DevelopedPixels::RgbHalf(image) => {
            crop.validate(image.size())?;
            (
                image.size().width,
                Planes::Half(image.planes().each_ref().map(|p| p.as_slice())),
            )
        }
        DevelopedPixels::Cfa { .. } => bail!("ProRes movies need demosaiced RGB, not CFA samples"),
        DevelopedPixels::Gpu(_) => bail!("a movie frame was kept on the GPU"),
        DevelopedPixels::Video(_) => bail!("a movie frame is already Y'CbCr"),
    };
    let (w, h) = (crop.width, crop.height);
    let (is444, m, limits) = (target.is444, &target.rows, target.limits);
    let transform = target.transform();
    let cw = target.chroma_width(w);
    let mut y = vec![0u8; w * h * 2];
    let mut cb = vec![0u8; cw * h * 2];
    let mut cr = vec![0u8; cw * h * 2];
    // Spans are even, so 4:2:2 pairs never straddle two spans.
    let chroma_span = if is444 { SPAN } else { SPAN / 2 };
    y.par_chunks_exact_mut(w * 2)
        .zip(cb.par_chunks_exact_mut(cw * 2))
        .zip(cr.par_chunks_exact_mut(cw * 2))
        .enumerate()
        .for_each(|(row, ((y_row, cb_row), cr_row))| {
            let start = (crop.y + row) * stride + crop.x;
            let mut rgb = [[0f32; 3]; SPAN];
            let spans = y_row.as_chunks_mut::<2>().0.chunks_mut(SPAN);
            let chroma = (cb_row.as_chunks_mut::<2>().0.chunks_mut(chroma_span))
                .zip(cr_row.as_chunks_mut::<2>().0.chunks_mut(chroma_span));
            for (i, (y, (cb, cr))) in spans.zip(chroma).enumerate() {
                let rgb = &mut rgb[..y.len()];
                planes.read(start + i * SPAN, rgb);
                for p in rgb.iter_mut() {
                    *p = transform.apply(*p);
                }
                encode_row(rgb, is444, m, limits, y, cb, cr);
            }
        });
    Ok(VideoPlanes {
        width: w,
        height: h,
        planes: [y, cb, cr],
    })
}

/// Encode one picture of `width`×`height`, its slices coded on up to `threads` threads.
fn compress(planes: VideoPlanes, settings: &Settings, threads: usize) -> Result<Vec<u8>> {
    let profile = settings.profile;
    let VideoPlanes {
        width,
        height,
        planes,
    } = planes;
    let cw = if profile.is444() {
        width
    } else {
        width.div_ceil(2)
    };
    for (plane, w) in planes.iter().zip([width, cw, cw]) {
        ensure!(
            plane.len() == w * height * 2,
            "Y'CbCr plane of {} bytes for a {width}x{height} {} frame",
            plane.len(),
            profile.name()
        );
    }
    let planes = planes
        .into_iter()
        .zip([width, cw, cw])
        .map(|(data, w)| VideoPlane {
            stride: w * 2,
            data,
        })
        .collect();
    let rate = Rational::new(
        i64::from(settings.rate.numerator()),
        i64::from(settings.rate.denominator()),
    );
    let mut params = CodecParameters::video(CodecId::new("prores"));
    params.width = Some(u32::try_from(width)?);
    params.height = Some(u32::try_from(height)?);
    params.pixel_format = Some(if profile.is444() {
        PixelFormat::Yuv444P12Le
    } else {
        PixelFormat::Yuv422P10Le
    });
    params.frame_rate = Some(rate);
    let tags = settings.tags;
    let config = EncoderConfig::signature_for_profile(profile.codec())
        .with_meta(
            FrameMeta::unknown()
                .with_aspect_ratio_information(1)
                .with_frame_rate_code(frame_rate_code_from_rational(rate))
                .with_color_primaries(tags.primaries)
                .with_transfer_characteristic(tags.transfer)
                .with_matrix_coefficients(tags.matrix),
        )
        .with_threads(threads.max(1));
    let mut encoder = make_encoder_with_config(&params, config).context("ProRes encoder")?;
    let frame = VideoFrame {
        pts: Some(0),
        planes,
    };
    encoder
        .send_frame(&Frame::Video(frame))
        .context("ProRes encode")?;
    // ProRes is intra-only: one packet per frame.
    Ok(encoder.receive_packet().context("ProRes encode")?.data)
}

/// Encode `crop` of a developed frame as one ProRes frame: scene-linear RGB
/// converted on the host, or Y'CbCr a backend already converted for `target`
/// (the crop applied, so it must match the crop's size), whose planes are moved
/// out of `pixels`.
pub fn encode(
    pixels: &mut DevelopedPixels,
    crop: Rect,
    target: &VideoTarget,
    settings: &Settings,
    threads: usize,
) -> Result<Vec<u8>> {
    let planes = match pixels {
        DevelopedPixels::Video(planes) => {
            ensure!(
                (planes.width, planes.height) == (crop.width, crop.height),
                "Y'CbCr frame is {}x{}, its crop {}x{}",
                planes.width,
                planes.height,
                crop.width,
                crop.height
            );
            std::mem::take(planes)
        }
        pixels => convert(pixels, crop, target)?,
    };
    compress(planes, settings, threads)
}

/// A video-black frame (Y at 16, chroma at 128 in 8-bit terms), for missing frames.
pub fn black(width: usize, height: usize, settings: &Settings, threads: usize) -> Result<Vec<u8>> {
    ensure!(width > 0 && height > 0, "empty frame size");
    let profile = settings.profile;
    let s = 1u16 << (profile.bits() - 8);
    let cw = if profile.is444() {
        width
    } else {
        width.div_ceil(2)
    };
    let plane = |width: usize, value: u16| value.to_le_bytes().repeat(width * height);
    let planes = VideoPlanes {
        width,
        height,
        planes: [plane(width, 16 * s), plane(cw, 128 * s), plane(cw, 128 * s)],
    };
    compress(planes, settings, threads)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::curve::Curve;
    use crate::image::{Plane, RgbImage, Size};
    use oxideav_prores::decoder::{BitDepth, decode_packet_with_depth};
    use oxideav_prores::frame::ChromaFormat;

    fn settings(profile: Profile) -> Settings {
        Settings {
            pixel_aspect: crate::image::PixelAspect::Auto,
            profile,
            rate: FrameRate::new(24, 1).unwrap(),
            tags: ColorTags {
                primaries: 2,
                transfer: 2,
                matrix: 1,
            },
        }
    }
    fn image(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 3]) -> DevelopedPixels {
        let size = Size::new(w, h).unwrap();
        let planes = std::array::from_fn(|c| {
            let data = (0..w * h).map(|i| f(i % w, i / w)[c]).collect();
            Plane::new(size, data).unwrap()
        });
        DevelopedPixels::Rgb(RgbImage::from_planes(planes).unwrap())
    }
    fn samples(frame: &VideoFrame, plane: usize) -> Vec<u16> {
        frame.planes[plane]
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b))
            .collect()
    }
    fn decode(packet: &[u8], profile: Profile) -> VideoFrame {
        let format = if profile.is444() {
            (BitDepth::Twelve, ChromaFormat::Y444)
        } else {
            (BitDepth::Ten, ChromaFormat::Y422)
        };
        decode_packet_with_depth(packet, None, Some(format)).unwrap()
    }
    fn logc3() -> Transform {
        Transform {
            curve: CurveTable::new(Curve::LogC3),
            cube: None,
        }
    }
    fn encode(
        pixels: &DevelopedPixels,
        crop: Rect,
        transform: &Arc<Transform>,
        settings: &Settings,
        threads: usize,
    ) -> Result<Vec<u8>> {
        let target = VideoTarget::new(transform.clone(), settings);
        let planes = convert(pixels, crop, &target)?;
        super::encode(
            &mut DevelopedPixels::Video(planes),
            crop,
            &target,
            settings,
            threads,
        )
    }

    #[test]
    fn grey_frames_decode_to_the_curve_codes() {
        let transform = Arc::new(logc3());
        let grey = 0.18;
        let expected = f64::from(transform.curve.apply(grey));
        for profile in [Profile::Hq, Profile::P4444Xq] {
            let pixels = image(64, 32, |_, _| [grey; 3]);
            let packet = encode(
                &pixels,
                Rect::full(Size::new(64, 32).unwrap()),
                &transform,
                &settings(profile),
                2,
            )
            .unwrap();
            let frame = decode(&packet, profile);
            let s = f64::from(1u32 << (profile.bits() - 8));
            let y_code = 16. * s + expected * 219. * s;
            for (plane, target) in [(0, y_code), (1, 128. * s), (2, 128. * s)] {
                for v in samples(&frame, plane) {
                    assert!(
                        (f64::from(v) - target).abs() <= 1.5 * s / 4.,
                        "{profile:?} plane {plane}: {v} vs {target}"
                    );
                }
            }
        }
    }
    #[test]
    fn crop_odd_width_and_half_input_round_trip_a_ramp() {
        let transform = Arc::new(logc3());
        let (w, h) = (71, 18);
        let ramp = |x: usize, y: usize| [x as f32 / 70. * 2., y as f32 / 17., 0.05];
        let full = image(w + 4, h + 2, |x, y| {
            ramp(x.saturating_sub(3), y.saturating_sub(1))
        });
        let crop = Rect {
            x: 3,
            y: 1,
            width: w,
            height: h,
        };
        let DevelopedPixels::Rgb(rgb) = &full else {
            unreachable!()
        };
        let half = DevelopedPixels::RgbHalf(crate::image::HalfRgbImage::from_rgb(rgb));
        for (pixels, tolerance) in [(&full, 3.), (&half, 4.)] {
            let packet = encode(pixels, crop, &transform, &settings(Profile::P4444Xq), 1).unwrap();
            let frame = decode(&packet, Profile::P4444Xq);
            let ys = samples(&frame, 0);
            assert_eq!(ys.len(), w * h);
            for (i, v) in ys.into_iter().enumerate() {
                let p = transform.apply(ramp(i % w, i / w));
                let y = 256. + 3504. * (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]);
                // 12-bit codes; ProRes 4444 XQ quantisation on a smooth ramp.
                assert!(
                    (f32::from(v) - y).abs() <= 4. * tolerance,
                    "pixel {i}: {v} vs {y}"
                );
            }
        }
        let packet = encode(&full, crop, &transform, &settings(Profile::Hq), 1).unwrap();
        let frame = decode(&packet, Profile::Hq);
        assert_eq!(samples(&frame, 1).len(), w.div_ceil(2) * h);
    }
    #[test]
    fn the_tagged_matrix_codes_colour() {
        // Pure red's luma is KR of the tagged matrix: BT.709 or BT.2020.
        let transform = Arc::new(logc3());
        let red = transform.apply([1e9, 0., 0.]);
        assert_eq!(red[0], 1.);
        for (matrix, kr) in [(1, 0.2126), (9, 0.2627)] {
            let mut s = settings(Profile::P4444Xq);
            s.tags.matrix = matrix;
            let pixels = image(32, 16, |_, _| [1e9, 0., 0.]);
            let packet = encode(
                &pixels,
                Rect::full(Size::new(32, 16).unwrap()),
                &transform,
                &s,
                1,
            )
            .unwrap();
            let frame = decode(&packet, Profile::P4444Xq);
            // Green and blue carry the curve's code at zero.
            let (r, rest) = (f64::from(red[0]), f64::from(red[1]));
            let expected = 256. + 3504. * (rest + kr * (r - rest));
            for v in samples(&frame, 0) {
                assert!(
                    (f64::from(v) - expected).abs() < 4.,
                    "matrix {matrix}: {v} vs {expected}"
                );
            }
        }
    }
    #[test]
    fn a_cube_is_applied_to_the_log_codes() {
        let text = "LUT_3D_SIZE 2\n".to_owned()
            + &(0..8)
                .map(|i| {
                    let v = [i & 1, i >> 1 & 1, i >> 2 & 1].map(|c| 1. - c as f32);
                    format!("{} {} {}\n", v[0], v[1], v[2])
                })
                .collect::<String>();
        let transform = Transform {
            curve: CurveTable::new(Curve::LogC3),
            cube: Some(Cube::parse(&text).unwrap()),
        };
        let code = transform.curve.apply(0.18);
        assert_eq!(transform.apply([0.18; 3]), [1. - code; 3]);
    }
    #[test]
    fn black_frames_and_bad_input() {
        for profile in Profile::ALL {
            let packet = black(33, 9, &settings(profile), 1).unwrap();
            let frame = decode(&packet, profile);
            let s = 1u16 << (profile.bits() - 8);
            assert!(
                samples(&frame, 0)
                    .iter()
                    .all(|&v| v.abs_diff(16 * s) <= s / 4),
                "{profile:?}"
            );
            assert_eq!(Profile::parse(profile.name()).unwrap(), profile);
            assert_eq!(&profile.fourcc(), profile.codec().fourcc());
        }
        assert!(black(0, 9, &settings(Profile::Hq), 1).is_err());
        let pixels = image(8, 8, |_, _| [0.; 3]);
        let outside = Rect {
            x: 4,
            y: 0,
            width: 8,
            height: 8,
        };
        assert!(
            encode(
                &pixels,
                outside,
                &Arc::new(logc3()),
                &settings(Profile::Hq),
                1
            )
            .is_err()
        );
    }
}
