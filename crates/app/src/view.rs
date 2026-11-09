//! Float images for the viewer, in export coordinates.
//!
//! A developed frame, already oriented at decode, becomes cropped float32 RGB
//! exactly as the EXR adapter would write it (before half rounding and
//! compression): CFA exports become the sparse RGB the adapter stores at each
//! site. A box pyramid of the same linear data serves downsampled views, so
//! filtering happens before display encoding. Pixel inspection maps display
//! coordinates back through crop and the applied orientation to sensor
//! coordinates.
//!
//! A frame kept on the GPU ([`DevelopedPixels::Gpu`]) has no host samples:
//! its levels carry their sizes only, and the window draws the GPU image's
//! levels, which hold the whole uncropped frame ([`ViewImage::gpu_origin`]).
use anyhow::{Result, ensure};
use rayon::prelude::*;
use vkraw_core::{
    develop::{DevelopedFrame, DevelopedPixels},
    image::{CfaPattern, Orientation, PixelAspect, Plane, Rect, Size},
};

/// One level of the pyramid: interleaved RGB rows.
pub struct Level {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<[f32; 3]>,
}
impl Level {
    pub fn get(&self, x: usize, y: usize) -> [f32; 3] {
        self.rgb[y * self.width + x]
    }
    /// The next level: each sample the mean of the up to four it covers.
    fn half(&self) -> Self {
        let (width, height) = (self.width.div_ceil(2), self.height.div_ceil(2));
        let mut rgb = vec![[0.; 3]; width * height];
        let row_at = |y: usize| self.rgb.get(y * self.width..(y + 1) * self.width);
        rgb.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
            let (upper, lower) = (
                row_at(2 * y).unwrap_or(&[]),
                row_at(2 * y + 1).unwrap_or(&[]),
            );
            for (x, out) in row.iter_mut().enumerate() {
                let mut sum = [0f32; 3];
                let mut n = 0.;
                for v in [upper, lower]
                    .into_iter()
                    .flat_map(|r| r.get(2 * x..).unwrap_or(&[]).iter().take(2))
                {
                    sum = std::array::from_fn(|c| sum[c] + v[c]);
                    n += 1.;
                }
                *out = sum.map(|v| v / n);
            }
        });
        Self { width, height, rgb }
    }
}
/// What the viewer shows for a CFA export.
#[derive(Clone, Copy, Debug)]
pub struct Mosaic {
    /// Pattern of the displayed (cropped, oriented) image's origin.
    pub pattern: CfaPattern,
}
pub struct ViewImage {
    pub width: usize,
    pub height: usize,
    /// levels[k] is downsampled by 2^k; levels[0] is full resolution. With
    /// `gpu`, they hold their sizes and no samples.
    pub levels: Vec<Level>,
    /// The pixels, when the frame was kept on the GPU.
    pub gpu: Option<vkraw_core::backend::GpuImage>,
    /// The crop, in the developed (already oriented) frame.
    crop: Rect,
    /// The orientation applied at decode.
    orientation: Orientation,
    /// The decoded sensor size, before orientation.
    sensor_size: Size,
    /// The developed frame's CFA pattern, for CFA exports.
    sensor_pattern: Option<CfaPattern>,
    pub mosaic: Option<Mosaic>,
    /// NaN or infinite samples in level 0; 0 for a frame kept on the GPU,
    /// whose samples are not counted.
    pub nonfinite: usize,
    /// Output gamut name, or "native".
    pub gamut: String,
    /// The lateral CA solve the frame was developed with, which the viewer
    /// offers as a fixed one.
    pub lateral_ca: Option<vkraw_core::lateral_ca::Solve>,
    /// The source's recorded pixel aspect ratio, in the sensor's
    /// orientation ([`Self::pixel_aspect`]).
    recorded_pixel_aspect: Option<f64>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inspection {
    /// Display (export) coordinates.
    pub x: usize,
    pub y: usize,
    /// Decoded sensor coordinates of the same sample.
    pub source_x: usize,
    pub source_y: usize,
    /// Original linear values, unclipped.
    pub rgb: [f32; 3],
    /// CFA colour at this site (0 R, 1 G, 2 B) for CFA exports.
    pub site: Option<usize>,
}
impl ViewImage {
    pub fn from_developed(frame: DevelopedFrame) -> Result<Self> {
        ensure!(
            (1..=8).contains(&frame.applied_orientation.0),
            "invalid EXIF orientation"
        );
        let crop = frame.crop;
        let out = Size::new(crop.width, crop.height)?;
        let orientation = frame.applied_orientation;
        let gpu = match &frame.pixels {
            DevelopedPixels::Gpu(image) => {
                crop.validate(image.size)?;
                Some(image.clone())
            }
            _ => None,
        };
        let mut rgb = match gpu {
            Some(_) => Vec::new(),
            None => vec![[0f32; 3]; out.pixels()],
        };
        let (frame_size, sensor_pattern, mosaic) = match &frame.pixels {
            DevelopedPixels::Rgb(image) => {
                crop.validate(image.size())?;
                interleave(&mut rgb, out.width, crop, image.planes());
                (image.size(), None, None)
            }
            DevelopedPixels::RgbHalf(image) => {
                crop.validate(image.size())?;
                fill(&mut rgb, out.width, |x, y| {
                    image.get(crop.x + x, crop.y + y).map(half_to_f32)
                });
                (image.size(), None, None)
            }
            DevelopedPixels::Gpu(image) => (image.size, None, None),
            DevelopedPixels::Video(_) => anyhow::bail!("a Y'CbCr movie frame cannot be viewed"),
            DevelopedPixels::Cfa {
                plane,
                pattern,
                matrix,
            } => {
                crop.validate(plane.size())?;
                let matrix = matrix.map(|row| row.map(|v| v as f32));
                fill(&mut rgb, out.width, |x, y| {
                    let (px, py) = (crop.x + x, crop.y + y);
                    let (c, v) = (pattern.channel(px, py), plane.get(px, py));
                    [matrix[0][c] * v, matrix[1][c] * v, matrix[2][c] * v]
                });
                (
                    plane.size(),
                    Some(*pattern),
                    Some(Mosaic {
                        pattern: pattern.shifted(crop.x, crop.y),
                    }),
                )
            }
        };
        let nonfinite = rgb
            .par_iter()
            .filter(|v| v.iter().any(|c| !c.is_finite()))
            .count();
        let mut levels = vec![Level {
            width: out.width,
            height: out.height,
            rgb,
        }];
        while let Some(last) = levels.last().filter(|l| l.width.max(l.height) > 1) {
            let next = match gpu {
                Some(_) => Level {
                    width: last.width.div_ceil(2),
                    height: last.height.div_ceil(2),
                    rgb: Vec::new(),
                },
                None => last.half(),
            };
            levels.push(next);
        }
        let gamut = frame
            .output_gamut
            .as_ref()
            .map_or("native".into(), |g| g.name.clone());
        let lateral_ca = frame
            .metadata
            .get("lateral-ca-model")
            .and_then(|m| m.parse().ok());
        Ok(Self {
            width: out.width,
            height: out.height,
            levels,
            gpu,
            crop,
            orientation,
            sensor_size: orientation.inverse().output_size(frame_size),
            sensor_pattern,
            mosaic,
            nonfinite,
            gamut,
            lateral_ca,
            recorded_pixel_aspect: frame.pixel_aspect,
        })
    }
    /// The pixel aspect ratio `setting` gives the displayed pixels, as the
    /// EXR records it: the viewer stretches them horizontally by it.
    pub fn pixel_aspect(&self, setting: PixelAspect) -> f64 {
        setting.resolve(self.recorded_pixel_aspect, self.orientation)
    }
    /// The orientation applied at decode (1–8): the recorded one, or 1 when
    /// it is ignored.
    pub fn orientation(&self) -> u8 {
        self.orientation.0
    }
    /// The crop, in decoded sensor coordinates, before orientation.
    pub fn crop(&self) -> Rect {
        let frame = self.orientation.output_size(self.sensor_size);
        self.orientation.inverse().rect(self.crop, frame)
    }
    /// Bytes this image holds: its host levels, or the device bytes of a
    /// frame kept on the GPU. Caches and retentions charge them to the
    /// processing budget, which so also bounds how many kept frames the
    /// preview cache holds (the GPU budget sees them too, see vkraw-vulkan's
    /// `can_keep`).
    pub fn bytes(&self) -> usize {
        self.levels
            .iter()
            .map(|l| l.rgb.len() * std::mem::size_of::<[f32; 3]>())
            .sum::<usize>()
            + self.gpu.as_ref().map_or(0, |g| g.bytes)
    }
    /// Where the displayed (cropped) frame starts in the GPU image's level
    /// 0, which holds the whole frame.
    pub fn gpu_origin(&self) -> [usize; 2] {
        [self.crop.x, self.crop.y]
    }
    /// The sample at display coordinates; None outside the frame and for a
    /// frame kept on the GPU, which has no host samples.
    pub fn inspect(&self, x: usize, y: usize) -> Option<Inspection> {
        if self.gpu.is_some() {
            return None;
        }
        self.inspect_with(x, y, |x, y| self.levels[0].get(x, y))
    }
    /// The level-0 texel of the GPU image showing display coordinates
    /// (`x`, `y`); None outside the frame or for a frame on the host.
    pub fn gpu_texel(&self, x: usize, y: usize) -> Option<[usize; 2]> {
        (x < self.width && y < self.height && self.gpu.is_some())
            .then(|| [self.crop.x + x, self.crop.y + y])
    }
    /// [`Self::inspect`] with the sample given by `rgb`, such as one read
    /// back from the GPU image at [`Self::gpu_texel`].
    pub fn inspect_with(
        &self,
        x: usize,
        y: usize,
        rgb: impl FnOnce(usize, usize) -> [f32; 3],
    ) -> Option<Inspection> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let (fx, fy) = (self.crop.x + x, self.crop.y + y);
        let (source_x, source_y) = self.orientation.source_pixel(fx, fy, self.sensor_size);
        Some(Inspection {
            x,
            y,
            source_x,
            source_y,
            rgb: rgb(x, y),
            site: self.sensor_pattern.map(|p| p.channel(fx, fy)),
        })
    }
}
fn fill(rgb: &mut [[f32; 3]], width: usize, sample: impl Fn(usize, usize) -> [f32; 3] + Sync) {
    rgb.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        for (x, out) in row.iter_mut().enumerate() {
            *out = sample(x, y);
        }
    });
}
/// The rows of `crop` of three planes, as interleaved RGB.
fn interleave(rgb: &mut [[f32; 3]], width: usize, crop: Rect, planes: &[Plane; 3]) {
    let stride = planes[0].size().width;
    rgb.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        let start = (crop.y + y) * stride + crop.x;
        let [r, g, b] = planes.each_ref().map(|p| &p.data()[start..start + width]);
        for (x, out) in row.iter_mut().enumerate() {
            *out = [r[x], g[x], b[x]];
        }
    });
}
fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1. } else { 1. };
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = (bits & 0x3ff) as f32;
    sign * match exponent {
        0 => mantissa * (-24f32).exp2(),
        31 if mantissa == 0. => f32::INFINITY,
        31 => f32::NAN,
        e => (1. + mantissa / 1024.) * (e as f32 - 15.).exp2(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use vkraw_core::{
        color::matrix::IDENTITY,
        encoding::Metadata,
        image::{BayerPattern, Plane, RgbImage},
    };
    fn developed(pixels: DevelopedPixels, crop: Rect, orientation: u8) -> DevelopedFrame {
        DevelopedFrame {
            pixels,
            crop,
            applied_orientation: Orientation(orientation),
            pixel_aspect: None,
            metadata: Metadata::new(),
            output_gamut: None,
            demosaic_time: Duration::ZERO,
            color_time: Duration::ZERO,
            highlight_time: None,
            warnings: Vec::new(),
            trace: Default::default(),
        }
    }
    fn rgb(size: Size) -> RgbImage<vkraw_core::image::Linear> {
        let planes = [0., 1000., 2000.]
            .map(|offset| Plane::from_fn(size, move |x, y| offset + (y * size.width + x) as f32));
        RgbImage::from_planes(planes).unwrap()
    }
    #[test]
    fn the_pixel_aspect_follows_the_setting_and_the_orientation() {
        let size = Size::new(4, 2).unwrap();
        for (orientation, recorded, setting, expected) in [
            (1, None, PixelAspect::Auto, 1.),
            (1, Some(2.), PixelAspect::Auto, 2.),
            (6, Some(2.), PixelAspect::Auto, 0.5),
            (1, Some(2.), PixelAspect::Custom(1.5), 1.5),
            (8, None, PixelAspect::Custom(2.), 0.5),
        ] {
            let o = Orientation(orientation);
            let mut frame = developed(
                DevelopedPixels::Rgb(rgb(o.output_size(size))),
                Rect::full(o.output_size(size)),
                orientation,
            );
            frame.pixel_aspect = recorded;
            let view = ViewImage::from_developed(frame).unwrap();
            assert_eq!(view.pixel_aspect(setting), expected);
            // Inspection stays in stored pixels.
            assert_eq!(view.inspect(1, 1).unwrap().x, 1);
        }
    }
    #[test]
    fn crop_orientation_and_inspection_match_export_coordinates() {
        let size = Size::new(7, 5).unwrap();
        let sensor_crop = Rect {
            x: 1,
            y: 1,
            width: 5,
            height: 3,
        };
        for orientation in 1..=8 {
            // Frames arrive oriented at decode, with the crop moved alike.
            let o = Orientation(orientation);
            let sensor = rgb(size);
            let oriented = RgbImage::from_planes(std::array::from_fn(|c| {
                Plane::from_fn_oriented(size, o, |x, y| sensor.planes()[c].get(x, y))
            }))
            .unwrap();
            let crop = o.rect(sensor_crop, size);
            let view = ViewImage::from_developed(developed(
                DevelopedPixels::Rgb(oriented),
                crop,
                orientation,
            ))
            .unwrap();
            let rotated = orientation >= 5;
            assert_eq!(
                (view.width, view.height),
                if rotated { (3, 5) } else { (5, 3) }
            );
            assert_eq!(view.orientation(), orientation);
            assert_eq!(view.crop(), sensor_crop);
            for y in 0..view.height {
                for x in 0..view.width {
                    let i = view.inspect(x, y).unwrap();
                    // The export gathers through orientation within the crop.
                    let (sx, sy) = o.source_pixel(x, y, Size::new(5, 3).unwrap());
                    assert_eq!(i.rgb, sensor.get(1 + sx, 1 + sy));
                    // Sensor coordinates encode the sample value.
                    assert_eq!(i.rgb[0], (i.source_y * 7 + i.source_x) as f32);
                }
            }
            assert!(view.inspect(view.width, 0).is_none());
        }
    }
    #[test]
    fn cfa_views_are_the_sparse_rgb_the_adapter_writes() {
        let size = Size::new(6, 4).unwrap();
        let plane = Plane::from_fn(size, |x, y| (1 + y * 6 + x) as f32);
        let crop = Rect {
            x: 1,
            y: 0,
            width: 4,
            height: 4,
        };
        let view = ViewImage::from_developed(developed(
            DevelopedPixels::Cfa {
                plane,
                pattern: BayerPattern::Rggb.into(),
                matrix: IDENTITY,
            },
            crop,
            1,
        ))
        .unwrap();
        // Cropped one column: the displayed origin is a green site of GRBG.
        assert_eq!(view.mosaic.unwrap().pattern, BayerPattern::Grbg);
        let i = view.inspect(0, 0).unwrap();
        assert_eq!((i.source_x, i.source_y, i.site), (1, 0, Some(1)));
        assert_eq!(i.rgb, [0., 2., 0.]);
        assert_eq!(view.inspect(1, 0).unwrap().rgb, [3., 0., 0.]);
    }
    #[test]
    fn pyramid_filters_linear_data_and_counts_nonfinite_samples() {
        let size = Size::new(5, 3).unwrap();
        let mut planes = rgb(size).into_planes();
        planes[1].data_mut()[0] = f32::NAN;
        let view = ViewImage::from_developed(developed(
            DevelopedPixels::Rgb(RgbImage::from_planes(planes).unwrap()),
            Rect::full(size),
            1,
        ))
        .unwrap();
        assert_eq!(view.nonfinite, 1);
        let dims: Vec<_> = view.levels.iter().map(|l| (l.width, l.height)).collect();
        assert_eq!(dims, [(5, 3), (3, 2), (2, 1), (1, 1)]);
        // Mean of samples 3, 4, 8, 9 (the right edge has two columns).
        assert_eq!(view.levels[1].get(1, 0)[0], (2. + 3. + 7. + 8.) / 4.);
        assert_eq!(view.levels[1].get(2, 1)[0], 14.);
        assert!(view.levels[1].get(0, 0)[1].is_nan(), "markers propagate");
    }
    #[test]
    fn half_conversion_matches_ieee_binary16() {
        assert_eq!(half_to_f32(0x3c00), 1.);
        assert_eq!(half_to_f32(0xc000), -2.);
        assert_eq!(half_to_f32(0x7bff), 65504.);
        assert_eq!(half_to_f32(0x0001), (-24f32).exp2());
        assert!(half_to_f32(0x7e00).is_nan());
        assert_eq!(half_to_f32(0x7c00), f32::INFINITY);
    }
    #[test]
    fn a_frame_kept_on_the_gpu_has_level_sizes_and_no_samples() {
        let size = Size::new(10, 7).unwrap();
        let image = vkraw_core::backend::GpuImage {
            size,
            bytes: 560,
            image: std::sync::Arc::new(()),
        };
        let crop = Rect {
            x: 1,
            y: 2,
            width: 7,
            height: 5,
        };
        let view =
            ViewImage::from_developed(developed(DevelopedPixels::Gpu(image), crop, 1)).unwrap();
        let sizes: Vec<_> = view.levels.iter().map(|l| (l.width, l.height)).collect();
        assert_eq!(sizes, [(7, 5), (4, 3), (2, 2), (1, 1)]);
        assert_eq!((view.width, view.height), (7, 5));
        // Device bytes only: no host levels.
        assert_eq!(view.bytes(), 560);
        assert_eq!(view.gpu_origin(), [1, 2]);
        assert!(view.inspect(0, 0).is_none());
        // The inspector reads the level-0 texel under the crop's origin back
        // and reports it at the display coordinates.
        assert_eq!(view.gpu_texel(3, 4), Some([4, 6]));
        assert_eq!(view.gpu_texel(7, 0), None);
        let i = view.inspect_with(3, 4, |_, _| [0.5, 0.25, 1.]).unwrap();
        assert_eq!((i.x, i.y, i.rgb), (3, 4, [0.5, 0.25, 1.]));
        assert_eq!(view.gpu.unwrap().size, size);
    }
}
