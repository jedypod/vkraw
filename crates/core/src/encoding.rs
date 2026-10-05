//! Half-float EXR adapter with adjacent temporary files and atomic publication.
use crate::{
    color::gamut::Gamut,
    image::{Linear, Orientation, Rect, RgbImage, Size},
};
use anyhow::{Context, Result, ensure};
use exr::prelude::*;
use std::{
    collections::BTreeMap,
    io::{BufWriter, Write},
    path::Path,
};
#[derive(Debug, Clone, Copy)]
pub enum ExrCompression {
    Dwaa,
    Piz,
    Zips,
    Zip,
}
impl ExrCompression {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "dwaa" => Self::Dwaa,
            "piz" => Self::Piz,
            "zips" => Self::Zips,
            "zip" => Self::Zip,
            _ => anyhow::bail!("unknown EXR compression: {s}"),
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Dwaa => "dwaa",
            Self::Piz => "piz",
            Self::Zips => "zips",
            Self::Zip => "zip",
        }
    }
    fn compression(self, level: f32) -> Compression {
        match self {
            Self::Dwaa => Compression::DWAA(Some(level)),
            Self::Piz => Compression::PIZ,
            Self::Zips => Compression::ZIP1,
            Self::Zip => Compression::ZIP16,
        }
    }
    /// Conservative sequential block codec allowance, plus DWA lookup tables.
    pub fn allowance(self, size: Size) -> Result<usize> {
        size.width
            .checked_mul(32 * 6 * 32)
            .and_then(|n| n.checked_add(2 * 1024 * 1024))
            .context("codec allowance overflows")
    }
}
#[derive(Debug, Clone)]
pub struct ExrSettings {
    pub compression: ExrCompression,
    pub dwa_level: f32,
    pub overwrite: bool,
}
impl Default for ExrSettings {
    fn default() -> Self {
        Self {
            compression: ExrCompression::Dwaa,
            dwa_level: 45.,
            overwrite: false,
        }
    }
}
pub type Metadata = BTreeMap<String, String>;
pub fn write(
    path: &Path,
    image: &RgbImage<Linear>,
    crop: Rect,
    orientation: Orientation,
    settings: &ExrSettings,
    metadata: &Metadata,
    gamut: Option<&Gamut>,
) -> Result<()> {
    crop.validate(image.size())?;
    ensure!((1..=8).contains(&orientation.0), "invalid EXIF orientation");
    ensure!(
        settings.dwa_level.is_finite() && settings.dwa_level >= 0.,
        "DWAA level must be finite and nonnegative"
    );
    image.ensure_finite()?;
    // Half cannot represent values above 65504. Reject instead of silently
    // replacing scene-linear headroom by infinities.
    ensure!(
        image
            .planes()
            .iter()
            .all(|p| p.data().iter().all(|v| v.abs() <= 65504.)),
        "RGB sample exceeds finite half-float range"
    );
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut temporary = tempfile::Builder::new()
        .prefix(".vkdemosaic-")
        .suffix(".tmp")
        .tempfile_in(parent)?;
    let mut attributes = LayerAttributes {
        software_name: Some(Text::from(concat!(
            "vkdemosaic ",
            env!("CARGO_PKG_VERSION")
        ))),
        ..Default::default()
    };
    for (key, value) in metadata {
        let key = Text::new_or_none(format!("vkdemosaic/{key}")).context("invalid metadata key")?;
        let value = Text::new_or_none(value).context("invalid metadata text")?;
        attributes.other.insert(key, AttributeValue::Text(value));
    }
    let crop_size = Size::new(crop.width, crop.height)?;
    let size = orientation.output_size(crop_size);
    let channels = SpecificChannels::rgb(|p: Vec2<usize>| {
        let (x, y) = orientation.source_pixel(p.x(), p.y(), crop_size);
        let [r, g, b] = image.get(crop.x + x, crop.y + y).map(f16::from_f32);
        (r, g, b)
    });
    let encoding = Encoding {
        compression: settings.compression.compression(settings.dwa_level),
        blocks: Blocks::ScanLines,
        line_order: LineOrder::Increasing,
    };
    let mut output = Image::from_layer(Layer::new(
        (size.width, size.height),
        attributes,
        encoding,
        channels,
    ));
    if let Some(g) = gamut
        && let Some(p) = g.primaries
    {
        output.attributes.chromaticities = Some(exr::meta::attribute::Chromaticities {
            red: Vec2(p[0][0] as f32, p[0][1] as f32),
            green: Vec2(p[1][0] as f32, p[1][1] as f32),
            blue: Vec2(p[2][0] as f32, p[2][1] as f32),
            white: Vec2(g.white_point[0] as f32, g.white_point[1] as f32),
        });
    }
    {
        let mut buffered = BufWriter::with_capacity(1024 * 1024, temporary.as_file_mut());
        output
            .write()
            .non_parallel()
            .to_buffered(&mut buffered)
            .with_context(|| format!("encode {}", path.display()))?;
        buffered.flush()?;
    }
    temporary.as_file().sync_all()?;
    if settings.overwrite {
        temporary.persist(path)?;
    } else {
        temporary.persist_noclobber(path)?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Plane;
    #[test]
    fn lossless_half_recovery_and_atomic_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let size = Size::new(13, 9).unwrap();
        let image = RgbImage::from_planes(std::array::from_fn(|c| {
            Plane::from_fn(size, |x, y| (x + y * 13 + c) as f32 / 17. - 0.4)
        }))
        .unwrap();
        for compression in [
            ExrCompression::Piz,
            ExrCompression::Zips,
            ExrCompression::Zip,
        ] {
            let path = dir.path().join(format!("{}.exr", compression.name()));
            let settings = ExrSettings {
                compression,
                ..Default::default()
            };
            write(
                &path,
                &image,
                Rect::full(size),
                Orientation(1),
                &settings,
                &Metadata::new(),
                None,
            )
            .unwrap();
            let decoded = read_first_rgba_layer_from_file(
                &path,
                |s, _| vec![[0.; 3]; s.area()],
                |v: &mut Vec<[f32; 3]>, p, (r, g, b, _): (f32, f32, f32, f32)| {
                    v[p.y() * 13 + p.x()] = [r, g, b]
                },
            )
            .unwrap();
            for y in 0..9 {
                for x in 0..13 {
                    assert_eq!(
                        decoded.layer_data.channel_data.pixels[y * 13 + x],
                        image.get(x, y).map(|v| f16::from_f32(v).to_f32())
                    );
                }
            }
            let before = std::fs::read(&path).unwrap();
            assert!(
                write(
                    &path,
                    &image,
                    Rect::full(size),
                    Orientation(1),
                    &settings,
                    &Metadata::new(),
                    None
                )
                .is_err()
            );
            assert_eq!(before, std::fs::read(&path).unwrap());
        }
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 3);
    }
    #[test]
    fn dwa_decodes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dwa.exr");
        let size = Size::new(40, 33).unwrap();
        let image = RgbImage::from_planes(std::array::from_fn(|c| {
            Plane::from_fn(size, |x, y| ((x * 7 + y * 3 + c) % 29) as f32 / 13. - 0.1)
        }))
        .unwrap();
        write(
            &path,
            &image,
            Rect::full(size),
            Orientation(1),
            &ExrSettings::default(),
            &Metadata::new(),
            None,
        )
        .unwrap();
        read_first_rgba_layer_from_file(path, |_, _| (), |_, _, _: (f32, f32, f32, f32)| {})
            .unwrap();
    }
}
