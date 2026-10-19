//! Float images for the viewer, in export coordinates.
//!
//! A developed frame becomes display-oriented, cropped float32 RGB exactly as
//! the EXR adapter would write it (before half rounding and compression):
//! CFA exports become the sparse RGB the adapter stores at each site. A box
//! pyramid of the same linear data serves downsampled views, so filtering
//! happens before display encoding. Pixel inspection maps display
//! coordinates back through orientation and crop to sensor coordinates.
use anyhow::{Result, ensure};
use rayon::prelude::*;
use vkraw_core::{
    develop::{DevelopedFrame, DevelopedPixels},
    image::{BayerPattern, Orientation, Rect, Size},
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
    fn half(&self) -> Self {
        let (width, height) = (self.width.div_ceil(2), self.height.div_ceil(2));
        let mut rgb = vec![[0.; 3]; width * height];
        rgb.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
            for (x, out) in row.iter_mut().enumerate() {
                let mut sum = [0f32; 3];
                let mut n = 0.;
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (sx, sy) = (2 * x + dx, 2 * y + dy);
                    if sx < self.width && sy < self.height {
                        let v = self.get(sx, sy);
                        for c in 0..3 {
                            sum[c] += v[c];
                        }
                        n += 1.;
                    }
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
    pub pattern: BayerPattern,
}
pub struct ViewImage {
    pub width: usize,
    pub height: usize,
    /// levels[k] is downsampled by 2^k; levels[0] is full resolution.
    pub levels: Vec<Level>,
    crop: Rect,
    orientation: Orientation,
    crop_size: Size,
    /// Sensor-coordinate CFA pattern for CFA exports.
    sensor_pattern: Option<BayerPattern>,
    pub mosaic: Option<Mosaic>,
    /// NaN or infinite samples in level 0.
    pub nonfinite: usize,
    /// Output gamut name, or "native".
    pub gamut: String,
    pub xyz: bool,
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
            (1..=8).contains(&frame.orientation.0),
            "invalid EXIF orientation"
        );
        let crop = frame.crop;
        let crop_size = Size::new(crop.width, crop.height)?;
        let orientation = frame.orientation;
        let out = orientation.output_size(crop_size);
        let mut rgb = vec![[0f32; 3]; out.pixels()];
        let (sensor_pattern, mosaic) = match &frame.pixels {
            DevelopedPixels::Rgb(image) => {
                crop.validate(image.size())?;
                fill(&mut rgb, out.width, |x, y| {
                    let (sx, sy) = orientation.source_pixel(x, y, crop_size);
                    image.get(crop.x + sx, crop.y + sy)
                });
                (None, None)
            }
            DevelopedPixels::RgbHalf(image) => {
                crop.validate(image.size())?;
                fill(&mut rgb, out.width, |x, y| {
                    let (sx, sy) = orientation.source_pixel(x, y, crop_size);
                    image.get(crop.x + sx, crop.y + sy).map(half_to_f32)
                });
                (None, None)
            }
            DevelopedPixels::Bayer {
                plane,
                pattern,
                matrix,
            } => {
                crop.validate(plane.size())?;
                let matrix = matrix.map(|row| row.map(|v| v as f32));
                fill(&mut rgb, out.width, |x, y| {
                    let (sx, sy) = orientation.source_pixel(x, y, crop_size);
                    let (px, py) = (crop.x + sx, crop.y + sy);
                    let (c, v) = (pattern.channel(px, py), plane.get(px, py));
                    [matrix[0][c] * v, matrix[1][c] * v, matrix[2][c] * v]
                });
                (
                    Some(*pattern),
                    Some(Mosaic {
                        pattern: pattern
                            .shifted(crop.x, crop.y)
                            .oriented(orientation, crop_size),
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
        while levels.last().is_some_and(|l| l.width.max(l.height) > 1) {
            let next = levels.last().unwrap().half();
            levels.push(next);
        }
        let (gamut, xyz) = frame
            .output_gamut
            .as_ref()
            .map_or(("native".into(), false), |g| (g.name.clone(), g.xyz));
        Ok(Self {
            width: out.width,
            height: out.height,
            levels,
            crop,
            orientation,
            crop_size,
            sensor_pattern,
            mosaic,
            nonfinite,
            gamut,
            xyz,
        })
    }
    /// The recorded EXIF orientation applied to the display (1–8).
    pub fn orientation(&self) -> u8 {
        self.orientation.0
    }
    /// The crop, in decoded sensor coordinates, before orientation.
    pub fn crop(&self) -> Rect {
        self.crop
    }
    /// Host bytes retained by every level.
    pub fn bytes(&self) -> usize {
        self.levels
            .iter()
            .map(|l| l.rgb.len() * std::mem::size_of::<[f32; 3]>())
            .sum()
    }
    /// The bytes [`Self::from_developed`] will retain for a display size.
    pub fn estimate_bytes(width: usize, height: usize) -> usize {
        // Level 0 plus a geometric pyramid, rounded up.
        width * height * 12 * 4 / 3 + 64
    }
    pub fn inspect(&self, x: usize, y: usize) -> Option<Inspection> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let (sx, sy) = self.orientation.source_pixel(x, y, self.crop_size);
        let (source_x, source_y) = (self.crop.x + sx, self.crop.y + sy);
        Some(Inspection {
            x,
            y,
            source_x,
            source_y,
            rgb: self.levels[0].get(x, y),
            site: self.sensor_pattern.map(|p| p.channel(source_x, source_y)),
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
        image::{Plane, RgbImage},
    };
    fn developed(pixels: DevelopedPixels, crop: Rect, orientation: u8) -> DevelopedFrame {
        DevelopedFrame {
            pixels,
            crop,
            orientation: Orientation(orientation),
            metadata: Metadata::new(),
            output_gamut: None,
            demosaic_time: Duration::ZERO,
            color_time: Duration::ZERO,
            highlight_time: None,
            warnings: Vec::new(),
        }
    }
    fn rgb(size: Size) -> RgbImage<vkraw_core::image::Linear> {
        let planes = [0., 1000., 2000.]
            .map(|offset| Plane::from_fn(size, move |x, y| offset + (y * size.width + x) as f32));
        RgbImage::from_planes(planes).unwrap()
    }
    #[test]
    fn crop_orientation_and_inspection_match_export_coordinates() {
        let size = Size::new(7, 5).unwrap();
        let crop = Rect {
            x: 1,
            y: 1,
            width: 5,
            height: 3,
        };
        for orientation in 1..=8 {
            let image = rgb(size);
            let expected = |x, y| {
                let (sx, sy) =
                    Orientation(orientation).source_pixel(x, y, Size::new(5, 3).unwrap());
                image.get(1 + sx, 1 + sy)
            };
            let view = ViewImage::from_developed(developed(
                DevelopedPixels::Rgb(rgb(size)),
                crop,
                orientation,
            ))
            .unwrap();
            let rotated = orientation >= 5;
            assert_eq!(
                (view.width, view.height),
                if rotated { (3, 5) } else { (5, 3) }
            );
            for y in 0..view.height {
                for x in 0..view.width {
                    let i = view.inspect(x, y).unwrap();
                    assert_eq!(i.rgb, expected(x, y));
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
            DevelopedPixels::Bayer {
                plane,
                pattern: BayerPattern::Rggb,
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
        assert!(view.bytes() <= ViewImage::estimate_bytes(5, 3));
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
}
