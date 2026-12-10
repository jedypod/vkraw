//! EXR adapter with adjacent temporary files and atomic publication.
use crate::{
    color::{gamut::Gamut, matrix::Matrix},
    image::{
        CfaPattern, HalfRgbImage, Linear, Orientation, PixelAspect, Plane, Rect, RgbImage, Size,
    },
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
    path::{Path, PathBuf},
    time::SystemTime,
};
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExrCompression {
    Dwaa,
    Dwab,
    Piz,
    Zips,
    Zip,
    Htj2k32,
    Htj2k256,
    Lj2k,
}
impl ExrCompression {
    pub const ALL: [Self; 8] = [
        Self::Dwaa,
        Self::Dwab,
        Self::Piz,
        Self::Zips,
        Self::Zip,
        Self::Htj2k32,
        Self::Htj2k256,
        Self::Lj2k,
    ];
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "dwaa" => Self::Dwaa,
            "dwab" => Self::Dwab,
            "piz" => Self::Piz,
            "zips" => Self::Zips,
            "zip" => Self::Zip,
            "htj2k32" => Self::Htj2k32,
            "htj2k256" => Self::Htj2k256,
            "lj2k" => Self::Lj2k,
            _ => anyhow::bail!("unknown EXR compression: {s}"),
        })
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Dwaa => "DWAA (lossy)",
            Self::Dwab => "DWAB (lossy)",
            Self::Piz => "PIZ",
            Self::Zips => "ZIPS",
            Self::Zip => "ZIP",
            Self::Htj2k32 => "HTJ2K32",
            Self::Htj2k256 => "HTJ2K256",
            Self::Lj2k => "LJ2K (lossy)",
        }
    }
    pub fn lossy(self) -> bool {
        matches!(self, Self::Dwaa | Self::Dwab | Self::Lj2k)
    }
    /// Whether the DWA quality level applies.
    pub fn uses_level(self) -> bool {
        matches!(self, Self::Dwaa | Self::Dwab)
    }
    /// Whether the LJ2K quality level applies.
    pub fn uses_lj2k_quality(self) -> bool {
        matches!(self, Self::Lj2k)
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Dwaa => "dwaa",
            Self::Dwab => "dwab",
            Self::Piz => "piz",
            Self::Zips => "zips",
            Self::Zip => "zip",
            Self::Htj2k32 => "htj2k32",
            Self::Htj2k256 => "htj2k256",
            Self::Lj2k => "lj2k",
        }
    }
    /// Scanlines per EXR block. Encoder parallelism and the codec allowance
    /// are counted in at-least-32-scanline slots; smaller blocks share a slot.
    fn rows_per_block(self) -> usize {
        match self {
            Self::Dwaa | Self::Piz | Self::Htj2k32 => 32,
            Self::Dwab | Self::Htj2k256 | Self::Lj2k => 256,
            Self::Zip => 16,
            Self::Zips => 1,
        }
    }
    fn compression(self, dwa_level: f32, lj2k_quality: f32) -> Compression {
        match self {
            Self::Dwaa => Compression::DWAA(Some(dwa_level)),
            Self::Dwab => Compression::DWAB(Some(dwa_level)),
            Self::Piz => Compression::PIZ,
            Self::Zips => Compression::ZIP1,
            Self::Zip => Compression::ZIP16,
            Self::Htj2k32 => Compression::HTJ2K32,
            Self::Htj2k256 => Compression::HTJ2K256,
            Self::Lj2k => Compression::LJ2K(Some(lj2k_quality)),
        }
    }
    /// Conservative allowance per concurrent slot, plus shared
    /// lookup tables. It covers a compressing batch and the previous batch
    /// being written, which overlap.
    pub fn allowance(self, size: Size, parallel_blocks: usize) -> Result<usize> {
        ensure!(
            parallel_blocks > 0,
            "parallel EXR block limit must be positive"
        );
        let slot_rows = self.rows_per_block().max(32);
        size.width
            .max(size.height)
            .checked_mul(slot_rows * 6 * 32)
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
    pub lj2k_quality: f32,
    pub overwrite: bool,
    /// Maximum concurrent blocks; None lets the scheduler choose from workers and budget.
    pub parallel_blocks: Option<usize>,
    /// Host bytes per output pixel that a movie encoder holds while it codes a frame
    /// (its YCbCr planes and packet), reserved on top of the EXR codec allowance.
    /// Zero for EXR output.
    pub codec_bytes_per_pixel: usize,
    /// The pixel aspect ratio the header declares. A writer knows no
    /// source, so it records a custom ratio and Auto as 1; a batch resolves
    /// Auto for each frame from its source ([`PixelAspect::resolve`]).
    pub pixel_aspect: PixelAspect,
    /// Crop and size, resampled on the scene-linear RGB. Memory planning
    /// reads it for every format.
    pub framing: crate::framing::Framing,
    /// Give each published file the capture time its source records, when
    /// it records one ([`crate::source::captured_at`]).
    pub capture_time: bool,
}
impl ExrSettings {
    /// Valid range of [`Self::lj2k_quality`], matching OpenEXR.
    pub const LJ2K_QUALITY_RANGE: std::ops::RangeInclusive<f32> =
        Compression::MIN_LJ2K_QUALITY..=Compression::MAX_LJ2K_QUALITY;
    /// Concurrent encoder slots, each with a 32-scanline codec allowance.
    pub(crate) fn block_limit(&self, size: Size, threads: usize) -> Result<usize> {
        ensure!(
            self.parallel_blocks != Some(0),
            "parallel EXR block limit must be positive"
        );
        ensure!(threads > 0, "thread count must be positive");
        // Either orientation may be exported, so use the larger dimension.
        let blocks = size
            .width
            .max(size.height)
            .div_ceil(self.compression.rows_per_block());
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
            lj2k_quality: Compression::DEFAULT_LJ2K_QUALITY,
            overwrite: false,
            parallel_blocks: None,
            codec_bytes_per_pixel: 0,
            pixel_aspect: PixelAspect::Auto,
            framing: crate::framing::Framing::default(),
            capture_time: false,
        }
    }
}
pub type Metadata = BTreeMap<String, String>;

/// A completely written output file (an EXR or JPEG) in an adjacent
/// temporary file. [`Self::finish`] makes it durable and publishes it
/// atomically; dropping it removes the temporary file. Batch encoders finish
/// on another thread, so a frame's storage sync overlaps the next frame's
/// compression.
#[must_use = "an unfinished file is discarded when dropped"]
pub struct PendingFile {
    temporary: tempfile::NamedTempFile,
    path: PathBuf,
    overwrite: bool,
    modified: Option<SystemTime>,
}
impl PendingFile {
    pub(crate) fn new(temporary: tempfile::NamedTempFile, path: &Path, overwrite: bool) -> Self {
        Self {
            temporary,
            path: path.to_path_buf(),
            overwrite,
            modified: None,
        }
    }
    /// Publish the file with this modification time instead of the time it
    /// was written. The time is set before publication, so the file never
    /// appears under its name with another one. `None` keeps the write time.
    pub fn modified(mut self, modified: Option<SystemTime>) -> Self {
        self.modified = modified;
        self
    }
    pub fn finish(self) -> Result<()> {
        if let Some(modified) = self.modified {
            self.temporary.as_file().set_modified(modified)?;
        }
        self.temporary.as_file().sync_all()?;
        if self.overwrite {
            self.temporary.persist(&self.path)?;
        } else {
            self.temporary.persist_noclobber(&self.path)?;
        }
        Ok(())
    }
}

/// An empty temporary file in `path`'s directory, so publication is a rename.
pub(crate) fn temporary_beside(path: &Path) -> Result<tempfile::NamedTempFile> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut builder = tempfile::Builder::new();
    builder.prefix(".vkraw-").suffix(".tmp");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o666));
    }
    Ok(builder.tempfile_in(parent)?)
}
/// Write `crop` of `image`, which is already in output orientation: the
/// recorded orientation is applied when the frame is decoded.
pub fn write(
    path: &Path,
    image: &RgbImage<Linear>,
    crop: Rect,
    settings: &ExrSettings,
    metadata: &Metadata,
    gamut: Option<&Gamut>,
) -> Result<()> {
    write_pending(path, image, crop, settings, metadata, gamut)?.finish()
}
/// [`write`] without the final sync and publication.
pub fn write_pending(
    path: &Path,
    image: &RgbImage<Linear>,
    crop: Rect,
    settings: &ExrSettings,
    metadata: &Metadata,
    gamut: Option<&Gamut>,
) -> Result<PendingFile> {
    crop.validate(image.size())?;
    ensure!(
        settings.parallel_blocks != Some(0),
        "parallel EXR block limit must be positive"
    );
    ensure!(
        settings.dwa_level.is_finite() && settings.dwa_level >= 0.,
        "DWA level must be finite and nonnegative"
    );
    ensure!(
        settings.lj2k_quality.is_finite()
            && (Compression::MIN_LJ2K_QUALITY..=Compression::MAX_LJ2K_QUALITY)
                .contains(&settings.lj2k_quality),
        "LJ2K quality must be finite and within {}–{}",
        Compression::MIN_LJ2K_QUALITY,
        Compression::MAX_LJ2K_QUALITY
    );
    // Half cannot represent values above 65504. Reject instead of silently
    // replacing scene-linear headroom by infinities.
    ensure!(
        image.planes().iter().all(|p| p
            .data()
            .par_chunks(CHECK_CHUNK)
            .all(|c| c.iter().all(|&v| settings.sample_type.valid(v)))),
        "RGB sample is nonfinite or exceeds selected EXR sample range; use --sample-type float for values above 65504"
    );
    let size = Size::new(crop.width, crop.height)?;
    let channels = SpecificChannels::new(
        (
            ChannelDescription::named("R", settings.sample_type.exr()),
            ChannelDescription::named("G", settings.sample_type.exr()),
            ChannelDescription::named("B", settings.sample_type.exr()),
        ),
        |p: Vec2<usize>| {
            let [r, g, b] = image.get(crop.x + p.x(), crop.y + p.y());
            (r, g, b)
        },
    );
    let mut output = Image::from_layer(Layer::new(
        (size.width, size.height),
        attributes(metadata, settings)?,
        encoding(settings),
        channels,
    ));
    image_attributes(&mut output.attributes, gamut, settings);
    // Float samples are the planes' own bytes; half ones convert per sample.
    let rows = (settings.sample_type == ExrSampleType::Float).then(|| {
        let [r, g, b] = image
            .planes()
            .each_ref()
            .map(|p| bytemuck::cast_slice(p.data()));
        PlaneRows::new(image.size().width, crop, 4, [r, g, b])
    });
    write_image(path, &output, size, settings, rows.as_ref())
}
/// [`write`] for samples already rounded to binary16; requires half output.
pub fn write_half(
    path: &Path,
    image: &HalfRgbImage,
    crop: Rect,
    settings: &ExrSettings,
    metadata: &Metadata,
    gamut: Option<&Gamut>,
) -> Result<()> {
    write_half_pending(path, image, crop, settings, metadata, gamut)?.finish()
}
/// [`write_half`] without the final sync and publication.
pub fn write_half_pending(
    path: &Path,
    image: &HalfRgbImage,
    crop: Rect,
    settings: &ExrSettings,
    metadata: &Metadata,
    gamut: Option<&Gamut>,
) -> Result<PendingFile> {
    crop.validate(image.size())?;
    ensure!(
        settings.sample_type == ExrSampleType::Half,
        "half RGB requires half EXR samples"
    );
    // Producers reject out-of-range samples; never write an infinity or NaN.
    ensure!(
        image.planes().iter().all(|p| p
            .par_chunks(CHECK_CHUNK)
            .all(|c| c.iter().all(|&v| v & 0x7c00 != 0x7c00))),
        "RGB sample is nonfinite or exceeds selected EXR sample range; use --sample-type float for values above 65504"
    );
    let size = Size::new(crop.width, crop.height)?;
    let channels = SpecificChannels::new(
        (
            ChannelDescription::named("R", SampleType::F16),
            ChannelDescription::named("G", SampleType::F16),
            ChannelDescription::named("B", SampleType::F16),
        ),
        |p: Vec2<usize>| {
            let [r, g, b] = image
                .get(crop.x + p.x(), crop.y + p.y())
                .map(exr::prelude::f16::from_bits);
            (r, g, b)
        },
    );
    let mut output = Image::from_layer(Layer::new(
        (size.width, size.height),
        attributes(metadata, settings)?,
        encoding(settings),
        channels,
    ));
    image_attributes(&mut output.attributes, gamut, settings);
    let [r, g, b] = image.planes().each_ref().map(|p| bytemuck::cast_slice(p));
    let rows = PlaneRows::new(image.size().width, crop, 2, [r, g, b]);
    write_image(path, &output, size, settings, Some(&rows))
}
/// The header's standard chromaticities and pixel aspect ratio.
fn image_attributes(
    attributes: &mut ImageAttributes,
    gamut: Option<&Gamut>,
    settings: &ExrSettings,
) {
    attributes.pixel_aspect = settings.pixel_aspect.resolve(None, Orientation::IDENTITY) as f32;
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
/// CFA export as RGB: each photosite is written as its CFA color's column of
/// `matrix` (the camera-to-output transform) times the sample, so the default
/// identity leaves the other two channels zero. `pattern` is relative to the
/// plane origin. Crop is applied as in [`write`].
#[allow(clippy::too_many_arguments)]
pub fn write_bayer(
    path: &Path,
    plane: &Plane,
    pattern: impl Into<CfaPattern>,
    matrix: Matrix,
    crop: Rect,
    settings: &ExrSettings,
    metadata: &Metadata,
    gamut: Option<&Gamut>,
) -> Result<()> {
    write_bayer_pending(
        path,
        plane,
        pattern.into(),
        matrix,
        crop,
        settings,
        metadata,
        gamut,
    )?
    .finish()
}
/// [`write_bayer`] without the final sync and publication.
#[allow(clippy::too_many_arguments)]
pub fn write_bayer_pending(
    path: &Path,
    plane: &Plane,
    pattern: impl Into<CfaPattern>,
    matrix: Matrix,
    crop: Rect,
    settings: &ExrSettings,
    metadata: &Metadata,
    gamut: Option<&Gamut>,
) -> Result<PendingFile> {
    crop.validate(plane.size())?;
    let pattern = pattern.into();
    let matrix = matrix.map(|row| row.map(|v| v as f32));
    let site = |x: usize, y: usize| {
        let (c, v) = (pattern.channel(x, y), plane.get(x, y));
        (matrix[0][c] * v, matrix[1][c] * v, matrix[2][c] * v)
    };
    // Only the cropped sites are written, so only they need to fit.
    ensure!(
        (crop.y..crop.y + crop.height).into_par_iter().all(|y| {
            (crop.x..crop.x + crop.width).all(|x| {
                let (r, g, b) = site(x, y);
                [r, g, b].into_iter().all(|v| settings.sample_type.valid(v))
            })
        }),
        "CFA sample is nonfinite or exceeds selected EXR sample range; use --sample-type float for values above 65504"
    );
    let size = Size::new(crop.width, crop.height)?;
    let channels = SpecificChannels::new(
        (
            ChannelDescription::named("R", settings.sample_type.exr()),
            ChannelDescription::named("G", settings.sample_type.exr()),
            ChannelDescription::named("B", settings.sample_type.exr()),
        ),
        |p: Vec2<usize>| site(crop.x + p.x(), crop.y + p.y()),
    );
    let mut output = Image::from_layer(Layer::new(
        (size.width, size.height),
        attributes(metadata, settings)?,
        encoding(settings),
        channels,
    ));
    image_attributes(&mut output.attributes, gamut, settings);
    write_image(path, &output, size, settings, None)
}
/// Samples per parallel task of the range checks: long enough runs for the
/// compiler to vectorize, unlike one closure call per sample.
const CHECK_CHUNK: usize = 1 << 16;
/// R, G and B planes whose native bytes are already the EXR samples: a
/// block is copied row by row, in the header's channel order, instead of
/// gathered a pixel at a time through [`SpecificChannels`]'s closure.
struct PlaneRows<'a> {
    /// Samples per plane row.
    width: usize,
    crop: Rect,
    sample_bytes: usize,
    planes: [&'a [u8]; 3],
}
impl<'a> PlaneRows<'a> {
    fn new(width: usize, crop: Rect, sample_bytes: usize, planes: [&'a [u8]; 3]) -> Self {
        Self {
            width,
            crop,
            sample_bytes,
            planes,
        }
    }
    /// [`UncompressedBlock::data`] of a scan line block: for each line, each
    /// channel's samples in turn.
    fn block(&self, header: &exr::meta::header::Header, index: block::BlockIndex) -> Vec<u8> {
        let (x0, y0) = (index.pixel_position.x(), index.pixel_position.y());
        let (w, h) = (index.pixel_size.width(), index.pixel_size.height());
        let order = header.channels.list.iter().map(|c| {
            ["R", "G", "B"]
                .iter()
                .position(|name| c.name == **name)
                .expect("the writer names only R, G and B")
        });
        let order: Vec<usize> = order.collect();
        let n = self.sample_bytes;
        let mut data = Vec::with_capacity(w * h * order.len() * n);
        for y in 0..h {
            let start = (self.crop.y + y0 + y) * self.width + self.crop.x + x0;
            for &c in &order {
                data.extend_from_slice(&self.planes[c][start * n..(start + w) * n]);
            }
        }
        data
    }
}
fn attributes(metadata: &Metadata, settings: &ExrSettings) -> Result<LayerAttributes> {
    let mut attributes = LayerAttributes {
        software_name: Some(Text::from(concat!("vkraw ", env!("CARGO_PKG_VERSION")))),
        ..Default::default()
    };
    for (key, value) in metadata {
        let key = Text::new_or_none(format!("vkraw/{key}")).context("invalid metadata key")?;
        let value = Text::from_slice_unchecked(value.as_bytes());
        attributes.other.insert(key, AttributeValue::Text(value));
    }
    attributes.other.insert(
        Text::from("vkraw/sample-type"),
        AttributeValue::Text(Text::from(settings.sample_type.name())),
    );
    Ok(attributes)
}
fn encoding(settings: &ExrSettings) -> Encoding {
    Encoding {
        compression: settings
            .compression
            .compression(settings.dwa_level, settings.lj2k_quality),
        blocks: Blocks::ScanLines,
        line_order: LineOrder::Increasing,
    }
}
fn write_image<'a, C: WritableChannels<'a>>(
    path: &Path,
    output: &'a Image<Layer<C>>,
    size: Size,
    settings: &ExrSettings,
    rows: Option<&PlaneRows>,
) -> Result<PendingFile> {
    ensure!(
        settings.parallel_blocks != Some(0),
        "parallel EXR block limit must be positive"
    );
    ensure!(
        settings.dwa_level.is_finite() && settings.dwa_level >= 0.,
        "DWA level must be finite and nonnegative"
    );
    ensure!(
        settings.lj2k_quality.is_finite()
            && (Compression::MIN_LJ2K_QUALITY..=Compression::MAX_LJ2K_QUALITY)
                .contains(&settings.lj2k_quality),
        "LJ2K quality must be finite and within {}–{}",
        Compression::MIN_LJ2K_QUALITY,
        Compression::MAX_LJ2K_QUALITY
    );
    let aspect = output.attributes.pixel_aspect;
    ensure!(
        aspect.is_finite() && aspect > 0.,
        "pixel aspect ratio must be finite and positive, not {aspect}"
    );
    let mut temporary = temporary_beside(path)?;
    {
        let mut buffered = BufWriter::with_capacity(1024 * 1024, temporary.as_file_mut());
        let headers = output.write().infer_meta_data();
        let layers = output.layer_data.create_writer(&headers);
        // The crate's high-level parallel writer creates a private worker pool.
        // Use its block API instead, keeping all tasks on the pipeline's pool.
        // Each batch has a fixed bound; no full-image half buffer or unbounded
        // compressed-block queue is created. Results are written in line order.
        // Batches are sized in 32-scanline slots, so one-line ZIPS blocks keep
        // every worker busy instead of synchronizing after each few lines.
        let blocks = settings.block_limit(size, rayon::current_num_threads())?
            * (32 / settings.compression.rows_per_block()).max(1);
        block::write(&mut buffered, headers, true, |meta, writer| {
            let mut indices = block::enumerate_ordered_header_block_indices(&meta.headers);
            let compress = |batch: Vec<(usize, block::BlockIndex)>| -> exr::error::Result<Vec<_>> {
                batch
                    .into_par_iter()
                    .map(|(order, index)| {
                        let data = match rows {
                            Some(rows) => rows.block(&meta.headers[index.layer], index),
                            None => layers.extract_uncompressed_block(&meta.headers, index),
                        };
                        UncompressedBlock { index, data }
                            .compress_to_chunk(&meta.headers)
                            .map(|chunk| (order, chunk))
                    })
                    .collect()
            };
            // Write each batch while the next one compresses.
            let mut ready = compress(indices.by_ref().take(blocks).collect())?;
            while !ready.is_empty() {
                let next: Vec<_> = indices.by_ref().take(blocks).collect();
                let (written, compressed) = rayon::join(
                    || -> exr::error::UnitResult {
                        for (order, chunk) in std::mem::take(&mut ready) {
                            writer.write_chunk(order, chunk)?;
                        }
                        Ok(())
                    },
                    || compress(next),
                );
                written?;
                ready = compressed?;
            }
            Ok(())
        })
        .with_context(|| format!("encode {}", path.display()))?;
        buffered.flush()?;
    }
    Ok(PendingFile::new(temporary, path, settings.overwrite))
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
            ExrCompression::Htj2k32,
            ExrCompression::Htj2k256,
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
                    &settings,
                    &Metadata::new(),
                    None
                )
                .is_err()
            );
            assert_eq!(before, std::fs::read(&path).unwrap());
        }
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 5);
    }
    #[test]
    fn batching_and_pipelining_do_not_change_bytes_and_pending_files_publish_once() {
        let dir = tempfile::tempdir().unwrap();
        let size = Size::new(301, 197).unwrap();
        let image = RgbImage::from_planes(std::array::from_fn(|c| {
            Plane::from_fn(size, |x, y| {
                ((x * 7 + y * 3 + c * 5) % 31) as f32 / 9. - 0.2
            })
        }))
        .unwrap();
        for compression in ExrCompression::ALL {
            let bytes = |blocks| {
                let path = dir
                    .path()
                    .join(format!("{}-{blocks}.exr", compression.name()));
                let settings = ExrSettings {
                    compression,
                    parallel_blocks: Some(blocks),
                    ..Default::default()
                };
                rayon::ThreadPoolBuilder::new()
                    .num_threads(4)
                    .build()
                    .unwrap()
                    .install(|| {
                        write(
                            &path,
                            &image,
                            Rect::full(size),
                            &settings,
                            &Metadata::new(),
                            None,
                        )
                    })
                    .unwrap();
                std::fs::read(path).unwrap()
            };
            // One slot serializes every batch; four overlap writes and
            // compression across several batches.
            assert_eq!(bytes(1), bytes(4), "{}", compression.name());
        }
        let path = dir.path().join("pending.exr");
        let pending = || {
            write_pending(
                &path,
                &image,
                Rect::full(size),
                &ExrSettings::default(),
                &Metadata::new(),
                None,
            )
            .unwrap()
        };
        let before = std::fs::read_dir(dir.path()).unwrap().count();
        drop(pending());
        assert!(!path.exists());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), before);
        pending().finish().unwrap();
        assert!(path.exists());
        assert!(pending().finish().is_err());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), before + 1);
    }
    #[test]
    fn plane_rows_give_the_blocks_the_channel_closure_gives() {
        let size = Size::new(53, 70).unwrap();
        let crop = Rect {
            x: 3,
            y: 5,
            width: 41,
            height: 61,
        };
        let float = RgbImage::<Linear>::from_planes(std::array::from_fn(|c| {
            Plane::from_fn(size, |x, y| (x * 7 + y * 131 + c * 17) as f32 / 97. - 3.)
        }))
        .unwrap();
        let half = HalfRgbImage::from_rgb(&float);
        // Each compression's block height (1, 16 and 32 lines; the last block
        // of the crop is partial) for half and float samples.
        for compression in ExrCompression::ALL {
            let settings = ExrSettings {
                compression,
                ..Default::default()
            };
            let check =
                |sample, pixel: &(dyn Fn(usize, usize) -> [f32; 3] + Sync), rows: PlaneRows| {
                    let channels = SpecificChannels::new(
                        (
                            ChannelDescription::named("R", sample),
                            ChannelDescription::named("G", sample),
                            ChannelDescription::named("B", sample),
                        ),
                        |p: Vec2<usize>| {
                            let [r, g, b] = pixel(crop.x + p.x(), crop.y + p.y());
                            (r, g, b)
                        },
                    );
                    let output = Image::from_layer(Layer::new(
                        (crop.width, crop.height),
                        LayerAttributes::default(),
                        encoding(&settings),
                        channels,
                    ));
                    let headers = output.write().infer_meta_data();
                    let layers = output.layer_data.create_writer(&headers);
                    let mut blocks = 0;
                    for (_, index) in block::enumerate_ordered_header_block_indices(&headers) {
                        assert_eq!(
                            rows.block(&headers[index.layer], index),
                            layers.extract_uncompressed_block(&headers, index),
                            "{} {sample:?} {index:?}",
                            compression.name()
                        );
                        blocks += 1;
                    }
                    assert_eq!(blocks, crop.height.div_ceil(compression.rows_per_block()));
                };
            let [r, g, b] = half.planes().each_ref().map(|p| bytemuck::cast_slice(p));
            check(
                SampleType::F16,
                &|x, y| {
                    half.get(x, y)
                        .map(|v| exr::prelude::f16::from_bits(v).to_f32())
                },
                PlaneRows::new(size.width, crop, 2, [r, g, b]),
            );
            let [r, g, b] = float
                .planes()
                .each_ref()
                .map(|p| bytemuck::cast_slice(p.data()));
            check(
                SampleType::F32,
                &|x, y| float.get(x, y),
                PlaneRows::new(size.width, crop, 4, [r, g, b]),
            );
        }
    }
    #[test]
    fn a_pending_file_publishes_with_its_modification_time() {
        let dir = tempfile::tempdir().unwrap();
        let size = Size::new(8, 8).unwrap();
        let image =
            RgbImage::from_planes(std::array::from_fn(|_| Plane::from_fn(size, |_, _| 0.5)))
                .unwrap();
        let settings = ExrSettings::default();
        let when = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        for (name, modified) in [("dated.exr", Some(when)), ("plain.exr", None)] {
            let path = dir.path().join(name);
            write_pending(
                &path,
                &image,
                Rect::full(size),
                &settings,
                &Metadata::new(),
                None,
            )
            .unwrap()
            .modified(modified)
            .finish()
            .unwrap();
            let published = std::fs::metadata(&path).unwrap().modified().unwrap();
            match modified {
                Some(when) => assert_eq!(published, when),
                None => assert!(published > when),
            }
        }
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
            &ExrSettings::default(),
            &Metadata::new(),
            None,
        )
        .unwrap();
        read_first_rgba_layer_from_file(path, |_, _| (), |_, _, _: (f32, f32, f32, f32)| {})
            .unwrap();
    }
    #[test]
    fn the_header_records_the_pixel_aspect_ratio() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("aspect.exr");
        let size = Size::new(6, 4).unwrap();
        let image = RgbImage::from_planes(std::array::from_fn(|_| Plane::from_fn(size, |_, _| 0.)))
            .unwrap();
        let written = |pixel_aspect| {
            write(
                &path,
                &image,
                Rect::full(size),
                &ExrSettings {
                    pixel_aspect,
                    overwrite: true,
                    ..Default::default()
                },
                &Metadata::new(),
                None,
            )
            .map(|()| {
                let meta = exr::meta::MetaData::read_from_file(&path, false).unwrap();
                meta.headers[0].shared_attributes.pixel_aspect
            })
        };
        assert_eq!(written(PixelAspect::Custom(2.)).unwrap(), 2.);
        assert_eq!(written(PixelAspect::Custom(0.75)).unwrap(), 0.75);
        // A writer knows no source: Auto is square.
        assert_eq!(written(PixelAspect::Auto).unwrap(), 1.);
        for bad in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(written(PixelAspect::Custom(bad)).is_err(), "{bad}");
        }
    }
}
