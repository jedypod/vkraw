//! EXR adapter with adjacent temporary files and atomic publication.
use crate::{
    color::{gamut::Gamut, matrix::Matrix},
    image::{BayerPattern, Linear, Orientation, Plane, Rect, RgbImage, Size},
};
use anyhow::{Context, Result, ensure};
use exr::{
    block::{self, UncompressedBlock, writer::ChunksWriter},
    image::write::{
        channels::WritableChannels,
        layers::{LayersWriter, WritableLayers},
    },
    prelude::*,
};
use rayon::prelude::*;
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
    pub const ALL: [Self; 4] = [Self::Dwaa, Self::Piz, Self::Zips, Self::Zip];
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
    /// Conservative allowance per concurrent block, plus shared lookup tables.
    pub fn allowance(self, size: Size, parallel_blocks: usize) -> Result<usize> {
        ensure!(
            parallel_blocks > 0,
            "parallel EXR block limit must be positive"
        );
        size.width
            .max(size.height)
            .checked_mul(32 * 6 * 32)
            .and_then(|n| n.checked_mul(parallel_blocks))
            .and_then(|n| n.checked_add(2 * 1024 * 1024))
            .context("codec allowance overflows")
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ExrSampleType {
    #[default]
    Half,
    Float,
}
impl ExrSampleType {
    pub fn name(self) -> &'static str {
        match self {
            Self::Half => "half",
            Self::Float => "float",
        }
    }
    fn exr(self) -> SampleType {
        match self {
            Self::Half => SampleType::F16,
            Self::Float => SampleType::F32,
        }
    }
    fn valid(self, v: f32) -> bool {
        v.is_finite() && (self == Self::Float || v.abs() <= 65504.)
    }
}
#[derive(Debug, Clone)]
pub struct ExrSettings {
    pub sample_type: ExrSampleType,
    pub compression: ExrCompression,
    pub dwa_level: f32,
    pub overwrite: bool,
    /// Maximum concurrent blocks; None lets the scheduler choose from workers and budget.
    pub parallel_blocks: Option<usize>,
}
impl ExrSettings {
    pub(crate) fn block_limit(&self, size: Size, threads: usize) -> Result<usize> {
        ensure!(
            self.parallel_blocks != Some(0),
            "parallel EXR block limit must be positive"
        );
        ensure!(threads > 0, "thread count must be positive");
        let rows = match self.compression {
            ExrCompression::Dwaa | ExrCompression::Piz => 32,
            ExrCompression::Zip => 16,
            ExrCompression::Zips => 1,
        };
        // Either orientation may be exported, so use the larger dimension.
        let blocks = size.width.max(size.height).div_ceil(rows);
        Ok(self
            .parallel_blocks
            .unwrap_or(threads)
            .min(threads)
            .min(blocks)
            .max(1))
    }
}
impl Default for ExrSettings {
    fn default() -> Self {
        Self {
            sample_type: ExrSampleType::Half,
            compression: ExrCompression::Dwaa,
            dwa_level: 45.,
            overwrite: false,
            parallel_blocks: None,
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
    ensure!(
        settings.parallel_blocks != Some(0),
        "parallel EXR block limit must be positive"
    );
    ensure!((1..=8).contains(&orientation.0), "invalid EXIF orientation");
    ensure!(
        settings.dwa_level.is_finite() && settings.dwa_level >= 0.,
        "DWAA level must be finite and nonnegative"
    );
    // Half cannot represent values above 65504. Reject instead of silently
    // replacing scene-linear headroom by infinities.
    ensure!(
        image
            .planes()
            .iter()
            .all(|p| p.data().par_iter().all(|v| settings.sample_type.valid(*v))),
        "RGB sample is nonfinite or exceeds selected EXR sample range; use --sample-type float for values above 65504"
    );
    let crop_size = Size::new(crop.width, crop.height)?;
    let size = orientation.output_size(crop_size);
    let channels = SpecificChannels::new(
        (
            ChannelDescription::named("R", settings.sample_type.exr()),
            ChannelDescription::named("G", settings.sample_type.exr()),
            ChannelDescription::named("B", settings.sample_type.exr()),
        ),
        |p: Vec2<usize>| {
            let (x, y) = orientation.source_pixel(p.x(), p.y(), crop_size);
            let [r, g, b] = image.get(crop.x + x, crop.y + y);
            (r, g, b)
        },
    );
    let mut output = Image::from_layer(Layer::new(
        (size.width, size.height),
        attributes(metadata, settings)?,
        encoding(settings),
        channels,
    ));
    set_chromaticities(&mut output.attributes, gamut);
    write_image(path, &output, size, settings)
}
fn set_chromaticities(attributes: &mut ImageAttributes, gamut: Option<&Gamut>) {
    if let Some(g) = gamut
        && let Some(p) = g.primaries
    {
        attributes.chromaticities = Some(exr::meta::attribute::Chromaticities {
            red: Vec2(p[0][0] as f32, p[0][1] as f32),
            green: Vec2(p[1][0] as f32, p[1][1] as f32),
            blue: Vec2(p[2][0] as f32, p[2][1] as f32),
            white: Vec2(g.white_point[0] as f32, g.white_point[1] as f32),
        });
    }
}
/// CFA export as RGB: each Bayer site is written as its CFA color's column of
/// `matrix` (the camera-to-output transform) times the sample, so the default
/// identity leaves the other two channels zero. `pattern` is relative to the
/// plane origin. Crop and orientation are applied as in [`write`].
#[allow(clippy::too_many_arguments)]
pub fn write_bayer(
    path: &Path,
    plane: &Plane,
    pattern: BayerPattern,
    matrix: Matrix,
    crop: Rect,
    orientation: Orientation,
    settings: &ExrSettings,
    metadata: &Metadata,
    gamut: Option<&Gamut>,
) -> Result<()> {
    crop.validate(plane.size())?;
    ensure!((1..=8).contains(&orientation.0), "invalid EXIF orientation");
    let matrix = matrix.map(|row| row.map(|v| v as f32));
    let site = |x: usize, y: usize| {
        let (c, v) = (pattern.channel(x, y), plane.get(x, y));
        (matrix[0][c] * v, matrix[1][c] * v, matrix[2][c] * v)
    };
    let width = plane.size().width;
    ensure!(
        plane.data().par_iter().enumerate().all(|(i, _)| {
            let (r, g, b) = site(i % width, i / width);
            [r, g, b].into_iter().all(|v| settings.sample_type.valid(v))
        }),
        "CFA sample is nonfinite or exceeds selected EXR sample range; use --sample-type float for values above 65504"
    );
    let crop_size = Size::new(crop.width, crop.height)?;
    let size = orientation.output_size(crop_size);
    let channels = SpecificChannels::new(
        (
            ChannelDescription::named("R", settings.sample_type.exr()),
            ChannelDescription::named("G", settings.sample_type.exr()),
            ChannelDescription::named("B", settings.sample_type.exr()),
        ),
        |p: Vec2<usize>| {
            let (x, y) = orientation.source_pixel(p.x(), p.y(), crop_size);
            site(crop.x + x, crop.y + y)
        },
    );
    let mut output = Image::from_layer(Layer::new(
        (size.width, size.height),
        attributes(metadata, settings)?,
        encoding(settings),
        channels,
    ));
    set_chromaticities(&mut output.attributes, gamut);
    write_image(path, &output, size, settings)
}
fn attributes(metadata: &Metadata, settings: &ExrSettings) -> Result<LayerAttributes> {
    let mut attributes = LayerAttributes {
        software_name: Some(Text::from(concat!(
            "vkdemosaic ",
            env!("CARGO_PKG_VERSION")
        ))),
        ..Default::default()
    };
    for (key, value) in metadata {
        let key = Text::new_or_none(format!("vkdemosaic/{key}")).context("invalid metadata key")?;
        let value = Text::from_slice_unchecked(value.as_bytes());
        attributes.other.insert(key, AttributeValue::Text(value));
    }
    attributes.other.insert(
        Text::from("vkdemosaic/sample-type"),
        AttributeValue::Text(Text::from(settings.sample_type.name())),
    );
    Ok(attributes)
}
fn encoding(settings: &ExrSettings) -> Encoding {
    Encoding {
        compression: settings.compression.compression(settings.dwa_level),
        blocks: Blocks::ScanLines,
        line_order: LineOrder::Increasing,
    }
}
fn write_image<'a, C: WritableChannels<'a>>(
    path: &Path,
    output: &'a Image<Layer<C>>,
    size: Size,
    settings: &ExrSettings,
) -> Result<()> {
    ensure!(
        settings.parallel_blocks != Some(0),
        "parallel EXR block limit must be positive"
    );
    ensure!(
        settings.dwa_level.is_finite() && settings.dwa_level >= 0.,
        "DWAA level must be finite and nonnegative"
    );
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut builder = tempfile::Builder::new();
    builder.prefix(".vkdemosaic-").suffix(".tmp");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o666));
    }
    let mut temporary = builder.tempfile_in(parent)?;
    {
        let mut buffered = BufWriter::with_capacity(1024 * 1024, temporary.as_file_mut());
        let headers = output.write().infer_meta_data();
        let layers = output.layer_data.create_writer(&headers);
        // The crate's high-level parallel writer creates a private worker pool.
        // Use its block API instead, keeping all tasks on the pipeline's pool.
        // Each batch has a fixed bound; no full-image half buffer or unbounded
        // compressed-block queue is created. Results are written in line order.
        let limit = settings.block_limit(size, rayon::current_num_threads())?;
        block::write(&mut buffered, headers, true, |meta, writer| {
            let mut indices = block::enumerate_ordered_header_block_indices(&meta.headers);
            loop {
                let batch: Vec<_> = indices.by_ref().take(limit).collect();
                if batch.is_empty() {
                    break;
                }
                let chunks: exr::error::Result<Vec<_>> = batch
                    .par_iter()
                    .map(|&(order, index)| {
                        let data = layers.extract_uncompressed_block(&meta.headers, index);
                        UncompressedBlock { index, data }
                            .compress_to_chunk(&meta.headers)
                            .map(|chunk| (order, chunk))
                    })
                    .collect();
                for (order, chunk) in chunks? {
                    writer.write_chunk(order, chunk)?;
                }
            }
            Ok(())
        })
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
