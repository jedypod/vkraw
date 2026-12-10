//! Display-referred output: developed scene-linear RGB, already in an output
//! colorspace's gamut, to code values through the colorspace's log curve and
//! an optional 3D LUT on the log codes. Every display-referred format (ProRes
//! movies, JPEG files) shares this transform; vkraw adds no display transform
//! of its own, so a frame without a LUT is written as log codes.
use super::{cube::Cube, curve::CurveTable};
use crate::develop::DevelopedPixels;
use crate::framing::{self, Framing};
use crate::image::{Rect, Size};
use anyhow::{Result, bail};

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
    /// [`Self::apply`] to codes already through the curve: only the LUT.
    #[inline(always)]
    pub fn finish(&self, codes: [f32; 3]) -> [f32; 3] {
        match &self.cube {
            Some(cube) => cube.apply(codes),
            None => codes,
        }
    }
}

/// What a display-referred encoder reads: a developed frame's crop, or the
/// log codes it was resampled to for its [`Framing`].
pub enum Source<'a> {
    Developed {
        pixels: &'a DevelopedPixels,
        crop: Rect,
    },
    Codes {
        planes: [Vec<f32>; 3],
        size: Size,
    },
}
impl<'a> Source<'a> {
    /// `crop` of `pixels` framed by `framing`, whose pixels are
    /// `pixel_aspect` times as wide as high, and the ratio the output
    /// records. A resample runs on the codes of `transform`'s curve, before
    /// its LUT.
    pub fn framed(
        pixels: &'a DevelopedPixels,
        crop: Rect,
        framing: &Framing,
        pixel_aspect: f64,
        transform: &Transform,
    ) -> Result<(Self, f64)> {
        let Some(plan) = framing::plan(framing, crop, pixel_aspect)? else {
            return Ok((Self::Developed { pixels, crop }, pixel_aspect));
        };
        framing::ensure_host(pixels)?;
        let source = if plan.is_crop_only() {
            Self::Developed {
                pixels,
                crop: plan.crop,
            }
        } else {
            Self::Codes {
                planes: plan.resample(pixels, framing.filter, Some(&transform.curve))?,
                size: plan.size,
            }
        };
        Ok((source, plan.pixel_aspect))
    }
    /// The output's width and height.
    pub fn size(&self) -> (usize, usize) {
        match self {
            Self::Developed { crop, .. } => (crop.width, crop.height),
            Self::Codes { size, .. } => (size.width, size.height),
        }
    }
    /// The planes to read, their row stride and the rectangle within them.
    pub(crate) fn planes(&self) -> Result<(usize, Planes<'_>, Rect)> {
        match self {
            Self::Developed { pixels, crop } => {
                let (stride, planes) = Planes::of(pixels, *crop)?;
                Ok((stride, planes, *crop))
            }
            Self::Codes { planes, size } => Ok((
                size.width,
                Planes::Codes(planes.each_ref().map(|p| p.as_slice())),
                Rect::full(*size),
            )),
        }
    }
}

/// Pixels converted per step: a span's RGB codes stay in L1 cache.
pub(crate) const SPAN: usize = 256;

/// A developed frame's host planes as RGB per pixel, f32 or half bits.
pub(crate) enum Planes<'a> {
    Float([&'a [f32]; 3]),
    Half([&'a [u16]; 3]),
    /// Codes already through the transform's curve.
    Codes([&'a [f32]; 3]),
}
impl<'a> Planes<'a> {
    /// The host RGB planes of `pixels` and their row stride, once `crop` is
    /// checked against their size. Other pixels are an error: a CFA export
    /// is never display-referred, and GPU or Y'CbCr frames have no host RGB.
    pub(crate) fn of(pixels: &'a DevelopedPixels, crop: Rect) -> Result<(usize, Self)> {
        match pixels {
            DevelopedPixels::Rgb(image) => {
                crop.validate(image.size())?;
                Ok((
                    image.size().width,
                    Self::Float(image.planes().each_ref().map(|p| p.data())),
                ))
            }
            DevelopedPixels::RgbHalf(image) => {
                crop.validate(image.size())?;
                Ok((
                    image.size().width,
                    Self::Half(image.planes().each_ref().map(|p| p.as_slice())),
                ))
            }
            DevelopedPixels::Cfa { .. } => {
                bail!("display-referred output needs demosaiced RGB, not CFA samples")
            }
            DevelopedPixels::Gpu(_) => bail!("an output frame was kept on the GPU"),
            DevelopedPixels::Video(_) => bail!("an output frame is already Y'CbCr"),
        }
    }
    /// Channel `channel` of the pixels from `start` on, as many as `out` holds.
    pub(crate) fn read_channel(&self, channel: usize, start: usize, out: &mut [f32]) {
        match self {
            Self::Float(p) | Self::Codes(p) => {
                out.copy_from_slice(&p[channel][start..][..out.len()])
            }
            Self::Half(p) => {
                for (o, &v) in out.iter_mut().zip(&p[channel][start..]) {
                    *o = exr::prelude::f16::from_bits(v).to_f32();
                }
            }
        }
    }
    /// The pixels from `start` on, as many as `out` holds.
    pub(crate) fn read(&self, start: usize, out: &mut [[f32; 3]]) {
        match self {
            Self::Float(p) | Self::Codes(p) => {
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
    /// The pixels from `start` on through `transform`, as many as `out` holds.
    pub(crate) fn codes(&self, start: usize, out: &mut [[f32; 3]], transform: &Transform) {
        self.read(start, out);
        let coded = matches!(self, Self::Codes(_));
        for p in out.iter_mut() {
            *p = if coded {
                transform.finish(*p)
            } else {
                transform.apply(*p)
            };
        }
    }
}
