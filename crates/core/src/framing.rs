//! Output framing: an optional centred crop to a display aspect ratio, then
//! an optional resample to a new size, applied to a developed frame just
//! before it is encoded. Every output format frames the same way; what
//! differs is the space the filter runs in, which is the output's own: an
//! EXR resamples its scene-linear RGB, a display-referred format the log
//! codes of its colorspace (before any LUT).
//!
//! The resampler is separable: each output pixel's centre maps to
//! `(i + 0.5) / scale - 0.5` in the source, and a filter of `radius` source
//! pixels (widened by `1 / scale` when shrinking, so it also averages) weighs
//! the nearest pixels, normalised to sum to one. Edge pixels repeat beyond
//! the frame. This is the convention OpenImageIO's `resize` follows, and
//! [`Filter::BlackmanHarris`] has its width (3 pixels, radius 1.5).
use crate::color::curve::CurveTable;
use crate::develop::DevelopedPixels;
use crate::image::{Rect, Size};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;

/// The windowed filter a resize weighs source pixels with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Filter {
    /// Lanczos with two lobes: sharp, with slight ringing at hard edges
    /// (its negative lobes can undershoot below zero).
    #[default]
    Lanczos2,
    /// Blackman-Harris, OpenImageIO's width: softer, never negative, so it
    /// cannot ring.
    BlackmanHarris,
}
impl Filter {
    pub const ALL: [Self; 2] = [Self::Lanczos2, Self::BlackmanHarris];
    pub fn name(self) -> &'static str {
        match self {
            Self::Lanczos2 => "lanczos2",
            Self::BlackmanHarris => "blackman-harris",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Lanczos2 => "Lanczos2",
            Self::BlackmanHarris => "Blackman-Harris",
        }
    }
    pub fn parse(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|f| f.name() == name)
            .with_context(|| format!("unknown resize filter {name:?}"))
    }
    /// Half the filter's width, in source pixels at unit scale.
    pub fn radius(self) -> f64 {
        match self {
            Self::Lanczos2 => 2.,
            Self::BlackmanHarris => 1.5,
        }
    }
    /// The unnormalised weight at `x` source pixels from the centre.
    pub fn weight(self, x: f64) -> f64 {
        let r = self.radius();
        if x.abs() >= r {
            return 0.;
        }
        match self {
            Self::Lanczos2 => sinc(x) * sinc(x / r),
            Self::BlackmanHarris => {
                // The 4-term window over [-r, r].
                let t = std::f64::consts::TAU * (x / r + 1.) / 2.;
                0.35875 - 0.48829 * t.cos() + 0.14128 * (2. * t).cos() - 0.01168 * (3. * t).cos()
            }
        }
    }
}
fn sinc(x: f64) -> f64 {
    if x == 0. {
        1.
    } else {
        let x = std::f64::consts::PI * x;
        x.sin() / x
    }
}

/// How large the framed output is.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Resize {
    /// The cropped frame's own size (after any square-pixel stretch).
    #[default]
    Native,
    /// Both dimensions times this factor, within [`Resize::SCALE_RANGE`].
    Scale(f64),
    /// The longer dimension this many pixels; the shorter one keeps the shape.
    LongEdge(usize),
}
impl Resize {
    /// A scale factor's range; a larger number is a long edge.
    pub const MAX_SCALE: f64 = 4.;
    pub const MAX_LONG_EDGE: usize = 65535;
    /// The command line's one number: a factor up to [`Self::MAX_SCALE`],
    /// otherwise a long edge in whole pixels.
    pub fn parse(value: f64) -> Result<Self> {
        ensure!(
            value.is_finite() && value > 0.,
            "resize must be a positive number"
        );
        if value <= Self::MAX_SCALE {
            return Ok(Self::Scale(value));
        }
        ensure!(
            value.fract() == 0. && value <= Self::MAX_LONG_EDGE as f64,
            "resize above {} is a long edge in whole pixels, at most {}",
            Self::MAX_SCALE,
            Self::MAX_LONG_EDGE
        );
        Ok(Self::LongEdge(value as usize))
    }
    pub fn validate(self) -> Result<()> {
        match self {
            Self::Native => Ok(()),
            Self::Scale(s) => {
                ensure!(
                    s.is_finite() && s > 0. && s <= Self::MAX_SCALE,
                    "resize scale must be above 0 and at most {}",
                    Self::MAX_SCALE
                );
                Ok(())
            }
            Self::LongEdge(l) => {
                ensure!(
                    (1..=Self::MAX_LONG_EDGE).contains(&l),
                    "resize long edge must be 1–{} pixels",
                    Self::MAX_LONG_EDGE
                );
                Ok(())
            }
        }
    }
    /// The number the command line takes for this size, if any.
    pub fn number(self) -> Option<f64> {
        match self {
            Self::Native => None,
            Self::Scale(s) => Some(s),
            Self::LongEdge(l) => Some(l as f64),
        }
    }
}

/// How a developed frame is framed for output.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Framing {
    /// The displayed width over height to crop to, centred; None keeps the
    /// developed crop. Measured with the frame's pixel aspect ratio applied.
    pub crop_aspect: Option<f64>,
    /// Stretch anamorphic pixels so they are square, recording a 1:1 ratio.
    pub square_pixels: bool,
    pub resize: Resize,
    pub filter: Filter,
}
impl Framing {
    pub const CROP_ASPECT_RANGE: std::ops::RangeInclusive<f64> = 0.1..=10.;
    pub fn validate(&self) -> Result<()> {
        if let Some(a) = self.crop_aspect {
            ensure!(
                a.is_finite() && Self::CROP_ASPECT_RANGE.contains(&a),
                "crop aspect must be within {}–{}",
                Self::CROP_ASPECT_RANGE.start(),
                Self::CROP_ASPECT_RANGE.end()
            );
        }
        self.resize.validate()
    }
    /// Whether this framing leaves every frame as developed.
    pub fn is_identity(&self) -> bool {
        self.crop_aspect.is_none() && !self.square_pixels && self.resize == Resize::Native
    }
    /// Frame `crop`, whose pixels are `pixel_aspect` times as wide as high.
    pub fn plan(&self, crop: Rect, pixel_aspect: f64) -> Result<Plan> {
        self.validate()?;
        ensure!(
            pixel_aspect.is_finite() && pixel_aspect > 0.,
            "pixel aspect ratio must be positive"
        );
        ensure!(crop.width > 0 && crop.height > 0, "an empty frame");
        let crop = match self.crop_aspect {
            Some(aspect) => centred(crop, aspect / pixel_aspect),
            None => crop,
        };
        // Stretch the narrow dimension, so no source pixel is lost.
        let (mut w, mut h) = (crop.width as f64, crop.height as f64);
        let pixel_aspect = if self.square_pixels {
            if pixel_aspect > 1. {
                w *= pixel_aspect;
            } else {
                h /= pixel_aspect;
            }
            1.
        } else {
            pixel_aspect
        };
        let k = match self.resize {
            Resize::Native => 1.,
            Resize::Scale(s) => s,
            Resize::LongEdge(l) => l as f64 / w.max(h),
        };
        let size = |v: f64| (v * k).round().max(1.) as usize;
        let size = Size::new(size(w), size(h))?;
        Ok(Plan {
            crop,
            size,
            pixel_aspect,
        })
    }
    /// Host bytes a frame of `size` holds to resample: the output's f32 RGB
    /// and the pass between the two axes, which is never larger than the
    /// input or output. Zero when no frame is resampled.
    pub fn scratch_bytes(&self, size: Size) -> Result<usize> {
        if self.square_pixels || self.resize != Resize::Native {
            let output = self.bound(size)?.pixels();
            output
                .checked_add(output.max(size.pixels()))
                .and_then(|p| p.checked_mul(12))
                .context("resample allowance overflows")
        } else {
            Ok(0)
        }
    }
    /// The largest output `size` could frame to, for memory planning: a
    /// square-pixel stretch is assumed to be at most twice the width.
    pub fn bound(&self, size: Size) -> Result<Size> {
        let full = Rect::full(size);
        let plan = self.plan(full, 1.)?;
        if !self.square_pixels {
            return Ok(plan.size);
        }
        let stretched = self.plan(full, 2.)?.size;
        Size::new(
            plan.size.width.max(stretched.width),
            plan.size.height.max(stretched.height),
        )
    }
}

/// The largest rectangle of `aspect` (stored width over height) centred in `crop`.
fn centred(crop: Rect, aspect: f64) -> Rect {
    let (w, h) = (crop.width as f64, crop.height as f64);
    if w / h > aspect {
        let width = ((h * aspect).round() as usize).clamp(1, crop.width);
        Rect {
            x: crop.x + (crop.width - width) / 2,
            width,
            ..crop
        }
    } else {
        let height = ((w / aspect).round() as usize).clamp(1, crop.height);
        Rect {
            y: crop.y + (crop.height - height) / 2,
            height,
            ..crop
        }
    }
}

/// One frame's framing: the source rectangle, the size it becomes and the
/// pixel aspect ratio the output records.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    pub crop: Rect,
    pub size: Size,
    pub pixel_aspect: f64,
}
impl Plan {
    /// Whether the crop is written pixel for pixel, without a resample.
    pub fn is_crop_only(&self) -> bool {
        (self.crop.width, self.crop.height) == (self.size.width, self.size.height)
    }
    /// The `crop` of `pixels` resampled to [`Self::size`] with `filter`,
    /// each sample first passed through `curve` if given: three planes,
    /// row-major at the output size.
    pub fn resample(
        &self,
        pixels: &DevelopedPixels,
        filter: Filter,
        curve: Option<&CurveTable>,
    ) -> Result<[Vec<f32>; 3]> {
        let (stride, planes) = crate::color::output::Planes::of(pixels, self.crop)?;
        let crop = self.crop;
        let (w_in, h_in) = (crop.width, crop.height);
        let (w, h) = (self.size.width, self.size.height);
        let across = Taps::new(filter, w_in, w);
        let down = Taps::new(filter, h_in, h);
        let mut out = [(); 3].map(|_| vec![0f32; w * h]);
        for (channel, out) in out.iter_mut().enumerate() {
            // Across each source row, into `w`×`h_in`.
            let mut wide = vec![0f32; w * h_in];
            wide.par_chunks_exact_mut(w).enumerate().for_each_init(
                || vec![0f32; w_in],
                |row, (y, wide)| {
                    planes.read_channel(channel, (crop.y + y) * stride + crop.x, row);
                    if let Some(curve) = curve {
                        for v in row.iter_mut() {
                            *v = curve.apply(*v);
                        }
                    }
                    across.apply_row(row, wide);
                },
            );
            // Then down each column, a whole output row at a time.
            out.par_chunks_exact_mut(w)
                .enumerate()
                .for_each(|(y, out)| {
                    let (first, weights) = down.of(y);
                    out.fill(0.);
                    for (k, &weight) in weights.iter().enumerate() {
                        let source = down.index(first + k as isize);
                        let row = &wide[source * w..][..w];
                        for (o, &v) in out.iter_mut().zip(row) {
                            *o += weight * v;
                        }
                    }
                });
        }
        Ok(out)
    }
}

/// One axis's filter taps: for each output pixel, the first source pixel
/// and the normalised weights from it on (`len` per output pixel).
struct Taps {
    source: usize,
    len: usize,
    first: Vec<isize>,
    weights: Vec<f32>,
}
impl Taps {
    fn new(filter: Filter, source: usize, output: usize) -> Self {
        let scale = output as f64 / source as f64;
        let stretch = (1. / scale).max(1.);
        let support = filter.radius() * stretch;
        let len = 2 * support.ceil() as usize + 1;
        let mut first = Vec::with_capacity(output);
        let mut weights = Vec::with_capacity(output * len);
        for i in 0..output {
            let centre = (i as f64 + 0.5) / scale - 0.5;
            let start = (centre - support).ceil() as isize;
            let taps: Vec<f64> = (0..len)
                .map(|k| filter.weight(((start + k as isize) as f64 - centre) / stretch))
                .collect();
            let sum: f64 = taps.iter().sum();
            first.push(start);
            weights.extend(taps.iter().map(|t| (t / sum) as f32));
        }
        Self {
            source,
            len,
            first,
            weights,
        }
    }
    fn of(&self, i: usize) -> (isize, &[f32]) {
        (self.first[i], &self.weights[i * self.len..][..self.len])
    }
    /// A source index, edge pixels repeating beyond the frame.
    fn index(&self, i: isize) -> usize {
        i.clamp(0, self.source as isize - 1) as usize
    }
    fn apply_row(&self, row: &[f32], out: &mut [f32]) {
        for (i, o) in out.iter_mut().enumerate() {
            let (first, weights) = self.of(i);
            let inside = first >= 0 && first as usize + self.len <= row.len();
            *o = if inside {
                let row = &row[first as usize..][..self.len];
                row.iter().zip(weights).map(|(v, w)| v * w).sum()
            } else {
                weights
                    .iter()
                    .enumerate()
                    .map(|(k, w)| row[self.index(first + k as isize)] * w)
                    .sum()
            };
        }
    }
}

/// `framing` of `crop`, or None to write it as it is.
pub fn plan(framing: &Framing, crop: Rect, pixel_aspect: f64) -> Result<Option<Plan>> {
    if framing.is_identity() {
        return Ok(None);
    }
    framing.plan(crop, pixel_aspect).map(Some)
}

/// What `framing` records in an output's metadata.
pub fn metadata(framing: &Framing) -> Vec<(&'static str, String)> {
    let mut keys = Vec::new();
    if let Some(aspect) = framing.crop_aspect {
        keys.push(("crop-aspect", aspect.to_string()));
    }
    if framing.square_pixels {
        keys.push(("square-pixels", "true".into()));
    }
    if let Some(number) = framing.resize.number() {
        keys.push(("resize", number.to_string()));
    }
    if framing.square_pixels || framing.resize != Resize::Native {
        keys.push(("resize-filter", framing.filter.name().into()));
    }
    keys
}

/// Fail for pixels a resample cannot read.
pub fn ensure_host(pixels: &DevelopedPixels) -> Result<()> {
    match pixels {
        DevelopedPixels::Rgb(_) | DevelopedPixels::RgbHalf(_) => Ok(()),
        DevelopedPixels::Cfa { .. } => bail!("a CFA export cannot be cropped or resized"),
        DevelopedPixels::Gpu(_) => bail!("an output frame was kept on the GPU"),
        DevelopedPixels::Video(_) => bail!("a Y'CbCr frame cannot be resized"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{Plane, RgbImage};

    fn rect(width: usize, height: usize) -> Rect {
        Rect::full(Size::new(width, height).unwrap())
    }
    fn plan(framing: Framing, crop: Rect, par: f64) -> Plan {
        framing.plan(crop, par).unwrap()
    }

    #[test]
    fn resize_numbers_up_to_four_scale_and_larger_ones_are_long_edges() {
        assert_eq!(Resize::parse(0.5).unwrap(), Resize::Scale(0.5));
        assert_eq!(Resize::parse(4.).unwrap(), Resize::Scale(4.));
        assert_eq!(Resize::parse(1920.).unwrap(), Resize::LongEdge(1920));
        for bad in [0., -1., f64::NAN, 4.5, 1920.5, 70000.] {
            assert!(Resize::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn crop_aspect_centres_on_the_displayed_shape() {
        let framing = Framing {
            crop_aspect: Some(2.),
            ..Framing::default()
        };
        // Square pixels: 400x300 to 2:1 keeps the width.
        let p = plan(framing, rect(400, 300), 1.);
        assert_eq!(
            p.crop,
            Rect {
                x: 0,
                y: 50,
                width: 400,
                height: 200
            }
        );
        assert!(p.is_crop_only());
        // 2x anamorphic: 400x300 already displays 800:300, so the width shrinks to 300.
        let p = plan(framing, rect(400, 300), 2.);
        assert_eq!(
            p.crop,
            Rect {
                x: 50,
                y: 0,
                width: 300,
                height: 300
            }
        );
        assert_eq!(p.pixel_aspect, 2.);
        // Within an offset crop.
        let crop = Rect {
            x: 10,
            y: 20,
            width: 300,
            height: 300,
        };
        let p = plan(framing, crop, 1.);
        assert_eq!(
            p.crop,
            Rect {
                x: 10,
                y: 95,
                width: 300,
                height: 150
            }
        );
    }

    #[test]
    fn sizes_keep_the_shape_and_square_pixels_stretch_the_narrow_side() {
        let scale = |s| Framing {
            resize: Resize::Scale(s),
            ..Framing::default()
        };
        assert_eq!(
            plan(scale(0.5), rect(401, 300), 1.).size,
            Size::new(201, 150).unwrap()
        );
        let long = Framing {
            resize: Resize::LongEdge(1920),
            ..Framing::default()
        };
        assert_eq!(
            plan(long, rect(6000, 4000), 1.).size,
            Size::new(1920, 1280).unwrap()
        );
        assert_eq!(
            plan(long, rect(4000, 6000), 1.).size,
            Size::new(1280, 1920).unwrap()
        );
        let square = Framing {
            square_pixels: true,
            ..Framing::default()
        };
        let p = plan(square, rect(400, 300), 2.);
        assert_eq!((p.size, p.pixel_aspect), (Size::new(800, 300).unwrap(), 1.));
        let p = plan(square, rect(400, 300), 0.5);
        assert_eq!(p.size, Size::new(400, 600).unwrap());
        // The long edge is measured after the stretch.
        let both = Framing {
            square_pixels: true,
            ..long
        };
        assert_eq!(
            plan(both, rect(1000, 1000), 2.).size,
            Size::new(1920, 960).unwrap()
        );
    }

    #[test]
    fn blackman_harris_matches_openimageio() {
        // oiiotool 3.1.8: a unit impulse at 10 of 21 pixels, `--resize:filter=blackman-harris 420x1`.
        let taps = Taps::new(Filter::BlackmanHarris, 21, 420);
        for (i, expected) in [(209, 0.898_776_2), (200, 0.533_477_8), (185, 0.007_882_239)] {
            let (first, weights) = taps.of(i);
            let k = (10 - first) as usize;
            assert!((weights[k] - expected).abs() < 1e-6, "{i}: {}", weights[k]);
        }
        // Shrinking 10x widens it: `400x1 -> 40x1`, impulse at 205.
        let taps = Taps::new(Filter::BlackmanHarris, 400, 40);
        for (i, expected) in [(19, 0.003_641_413), (20, 0.092_326_71), (21, 0.007_128_214)] {
            let (first, weights) = taps.of(i);
            let k = (205 - first) as usize;
            assert!((weights[k] - expected).abs() < 1e-6, "{i}: {}", weights[k]);
        }
    }

    #[test]
    fn weights_sum_to_one_and_lanczos2_interpolates() {
        for filter in Filter::ALL {
            for (from, to) in [(100, 37), (37, 100), (64, 64), (1, 5), (5, 1)] {
                let taps = Taps::new(filter, from, to);
                for i in 0..to {
                    let sum: f32 = taps.of(i).1.iter().sum();
                    assert!((sum - 1.).abs() < 1e-5, "{filter:?} {from}->{to}");
                }
            }
        }
        // At the same size Lanczos2 lands on its zeros: a copy.
        let taps = Taps::new(Filter::Lanczos2, 9, 9);
        let row: Vec<f32> = (0..9).map(|i| (i * i) as f32).collect();
        let mut out = vec![0.; 9];
        taps.apply_row(&row, &mut out);
        for (a, b) in row.iter().zip(&out) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn a_resample_keeps_flat_fields_and_reads_only_the_crop() {
        let size = Size::new(40, 30).unwrap();
        // 0.25 inside the crop, a bright border outside that must not leak in.
        let crop = Rect {
            x: 5,
            y: 4,
            width: 30,
            height: 20,
        };
        let data: Vec<f32> = (0..size.pixels())
            .map(|i| {
                let (x, y) = (i % 40, i / 40);
                let inside = (5..35).contains(&x) && (4..24).contains(&y);
                if inside { 0.25 } else { 100. }
            })
            .collect();
        let image = RgbImage::from_planes(std::array::from_fn(|_| {
            Plane::new(size, data.clone()).unwrap()
        }))
        .unwrap();
        let pixels = DevelopedPixels::Rgb(image);
        for filter in Filter::ALL {
            for resize in [Resize::Scale(0.3), Resize::Scale(2.5)] {
                let framing = Framing {
                    resize,
                    filter,
                    ..Framing::default()
                };
                let p = framing.plan(crop, 1.).unwrap();
                let planes = p.resample(&pixels, filter, None).unwrap();
                for plane in &planes {
                    assert_eq!(plane.len(), p.size.pixels());
                    assert!(plane.iter().all(|v| (v - 0.25).abs() < 1e-5));
                }
            }
        }
    }
}
