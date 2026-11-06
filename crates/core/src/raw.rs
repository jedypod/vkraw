//! rawler adapter. No white balance, clipping, or implicit exposure scaling.
mod dimensions;
mod dng_probe;

use crate::image::{
    BayerPattern, CfaImage, CfaPattern, Linear, OrientOptions, Orientation, Plane, Rect, RgbImage,
    Size, XTransPattern,
};
use anyhow::{Context, Result, bail, ensure};
use rawler::{
    RawImageData,
    decoders::{Decoder, RawDecodeParams, WellKnownIFD},
    formats::tiff::Value,
    imgop::raw::apply_linearization_table,
    rawimage::RawPhotometricInterpretation,
    rawsource::RawSource,
};
use rayon::prelude::*;
use std::{collections::BTreeMap, path::Path};

/// Extensions recognized by rawler (uppercase); callers may match case-insensitively.
pub fn supported_extensions() -> &'static [&'static str] {
    rawler::decoders::supported_extensions()
}

#[derive(Debug, Clone, Default)]
pub struct CameraMetadata {
    pub make: String,
    pub model: String,
    pub as_shot_gains: Option<[f64; 3]>,
    /// Numeric DNG tags retained in f64, independent of decoder ownership.
    pub tags: BTreeMap<u16, Vec<f64>>,
    pub camera_signature: String,
    pub profile_signature: String,
    /// Decoded source EXIF, including rational values and GPS fields.
    pub exif: crate::encoding::Metadata,
    /// Conditions the decoder found, reported with the developed frame.
    pub warnings: Vec<String>,
}
/// A decoded frame, already in output orientation: the mosaic, pattern and
/// rectangles are expressed after `applied_orientation`.
#[derive(Clone)]
pub struct RawFrame {
    pub mosaic: CfaImage<Linear>,
    /// Camera default crop, retained as source metadata.
    pub crop: Rect,
    pub active_area: Rect,
    /// The orientation the camera recorded.
    pub source_orientation: Orientation,
    /// The orientation applied at decode; see [`OrientOptions::resolve`].
    pub applied_orientation: Orientation,
    pub clipping: [f32; 3],
    /// Largest decoded white level, in sensor code values. Unnormalized
    /// mosaics are divided by it, so a clipped site reads 1.
    pub white_level: f32,
    /// The lateral CA solve the sensor prepass applied, for the output's
    /// metadata.
    pub lateral_ca: Option<crate::lateral_ca::Solve>,
    pub metadata: CameraMetadata,
    /// The backend's GPU copy of `mosaic`, kept by the axial CA pass.
    pub gpu_resident: Option<crate::backend::Resident>,
    /// The steps run on the frame so far, reported with the developed frame.
    pub trace: crate::trace::Trace,
}
/// A source stored already demosaiced (Canon sRAW/mRAW and LinearRaw DNG),
/// or a clip whose decoder demosaics: one linear camera-RGB triple per pixel.
/// Like [`RawFrame`], already in output orientation.
#[derive(Clone)]
pub struct RgbFrame {
    pub rgb: RgbImage<Linear>,
    pub crop: Rect,
    pub active_area: Rect,
    pub source_orientation: Orientation,
    pub applied_orientation: Orientation,
    /// Largest decoded white level, in sensor code values.
    pub white_level: f32,
    /// Each channel's clip level in normalized units, when the decoder
    /// knows it; otherwise the develop estimates it.
    pub clipping: Option<[f32; 3]>,
    /// Where the RGB came from: which decoder demosaiced, or how.
    pub demosaic: String,
    pub metadata: CameraMetadata,
    /// The steps run on the frame so far, reported with the developed frame.
    pub trace: crate::trace::Trace,
}
/// A ProRes RAW frame whose decoder demosaic the develop may run on a GPU,
/// planes and all ([`crate::backend::ComputeBackend::develops_prores_raw_resident`]):
/// what [`RgbFrame`] knows about the frame without its pixels, and the
/// packet to decode them from. [`Self::materialize`] decodes it into the
/// [`RgbFrame`] the clip would have delivered.
#[derive(Clone)]
pub struct PacketFrame {
    pub packet: Vec<u8>,
    /// The packet's header, checked against the clip.
    pub header: proresraw_rs::FrameHeader,
    pub index: u32,
    /// The planes' size, before orientation.
    pub size: Size,
    /// The camera default crop before orientation, for [`Self::materialize`].
    pub(crate) sensor_crop: Rect,
    /// As [`RgbFrame`]'s: in output orientation.
    pub crop: Rect,
    pub active_area: Rect,
    pub source_orientation: Orientation,
    pub applied_orientation: Orientation,
    pub white_level: f32,
    /// The decoder's clip levels, in normalized units.
    pub clipping: [f32; 3],
    /// Where the RGB comes from, as [`RgbFrame::demosaic`] of a host decode.
    pub demosaic: String,
    /// The frame's metadata, without the warning for tiles the decode
    /// skips, which only the decode finds.
    pub metadata: CameraMetadata,
    pub trace: crate::trace::Trace,
}
impl PacketFrame {
    /// The size of the frame in output orientation.
    pub fn oriented_size(&self) -> Size {
        self.applied_orientation.output_size(self.size)
    }
}
#[derive(Clone)]
pub enum Decoded {
    Cfa(RawFrame),
    Rgb(RgbFrame),
    /// Decoder RGB still to be decoded, by the develop.
    Packet(PacketFrame),
}
impl Decoded {
    pub fn size(&self) -> Size {
        match self {
            Self::Cfa(frame) => frame.mosaic.size(),
            Self::Rgb(frame) => frame.rgb.size(),
            Self::Packet(frame) => frame.oriented_size(),
        }
    }
    pub fn layout(&self) -> Layout {
        match self {
            Self::Cfa(_) => Layout::Mosaic,
            Self::Rgb(_) | Self::Packet(_) => Layout::Rgb,
        }
    }
    /// The steps run on the frame so far.
    pub fn trace_mut(&mut self) -> &mut crate::trace::Trace {
        match self {
            Self::Cfa(frame) => &mut frame.trace,
            Self::Rgb(frame) => &mut frame.trace,
            Self::Packet(frame) => &mut frame.trace,
        }
    }
}
/// How a source stores its samples: one per photosite, or demosaiced
/// linear RGB ([`Decoded::Rgb`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Mosaic,
    Rgb,
}
/// Stored dimensions and layout, from metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Probed {
    pub size: Size,
    pub layout: Layout,
}
impl Probed {
    pub(crate) fn mosaic(size: Size) -> Self {
        Self {
            size,
            layout: Layout::Mosaic,
        }
    }
}
/// How a clip should hand over its samples. A preference: a still, an MLV
/// clip or a clip whose decoder only gives RGB answers with the only layout
/// it has.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Samples {
    /// The mosaic; vkraw demosaics.
    #[default]
    Mosaic,
    /// The decoder demosaics at full resolution.
    DecoderRgb,
    /// The decoder's reduced-resolution RGB: one pixel per 2, 4 or 8
    /// sensels along each axis.
    Reduced(Reduction),
}
/// A reduced-resolution decode's size relative to the sensel grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Reduction {
    Half,
    Quarter,
    Eighth,
}
impl Reduction {
    /// Every reduction, smallest factor first.
    pub const ALL: [Self; 3] = [Self::Half, Self::Quarter, Self::Eighth];
    /// Sensels per delivered pixel along each axis: 2, 4 or 8.
    pub fn factor(self) -> usize {
        match self {
            Self::Half => 2,
            Self::Quarter => 4,
            Self::Eighth => 8,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Half => "half",
            Self::Quarter => "quarter",
            Self::Eighth => "eighth",
        }
    }
    /// `size` divided by the factor, rounded down; `None` when that leaves
    /// no picture.
    pub fn size(self, size: Size) -> Option<Size> {
        let f = self.factor();
        Size::new(size.width / f, size.height / f).ok()
    }
}
/// What [`crate::source::decode`] is asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeRequest {
    pub normalize: Normalize,
    pub orient: OrientOptions,
    pub samples: Samples,
    /// A frame the backend may keep on its GPU: a clip that can delivers
    /// its decoder RGB as [`Decoded::Packet`], for the develop to decode.
    pub resident: bool,
}
impl DecodeRequest {
    /// The request a develop with `options` makes: raw codes for a raw CFA
    /// export, and the mosaic for any CFA export, so CFA output stays
    /// sensor-referred whatever `options.samples` says.
    pub fn for_options(options: &crate::develop::DevelopOptions) -> Self {
        Self {
            normalize: if options.cfa == Some(crate::develop::CfaMode::Raw) {
                Normalize::RawCodes
            } else {
                Normalize::Yes
            },
            orient: options.orient,
            samples: if options.cfa.is_some() {
                Samples::Mosaic
            } else {
                options.samples
            },
            resident: false,
        }
    }
    /// [`Self::for_options`] for a develop on `backend`, which may take a
    /// frame resident: full-resolution decoder RGB on a backend that
    /// develops ProRes RAW frames on its GPU, when the develop runs no host
    /// stage on the RGB. That is no CFA export, no highlight method that
    /// reads clip levels, no axial CA, and lateral CA off or with a solve
    /// already known, so nothing is measured on the frame.
    pub fn for_develop(
        options: &crate::develop::DevelopOptions,
        backend: &dyn crate::backend::ComputeBackend,
    ) -> Self {
        let request = Self::for_options(options);
        let resident = request.samples == Samples::DecoderRgb
            && options.cfa.is_none()
            && !options.highlight.uses_clipping()
            && options.axial_ca.is_none()
            && (options.lateral_ca_rgb_source().is_none()
                || options.lateral_ca_source.known().is_some())
            && backend.develops_prores_raw_resident();
        Self {
            resident,
            ..request
        }
    }
}
/// Probe stored dimensions and layout using metadata only. Unhandled layouts
/// remain unknown and require exclusive decode admission; rawler's dummy path
/// is not used.
pub fn probe(path: &Path) -> Result<Option<Probed>> {
    if is_dng(path) {
        let mut file = dng_probe::open(path)?;
        if let Ok(Some(probed)) = dng_probe::probe(&mut file) {
            return Ok(Some(probed));
        }
        // Keep decoder sniffing and diagnostics for unusual or malformed files.
    }
    let source = RawSource::new(path)?;
    let decoder = rawler::get_decoder(&source)?;
    decoder_size(&source, decoder.as_ref())
}
/// What a raw file records about the shot, read from its headers without
/// decoding pixels.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ShotInfo {
    pub make: String,
    pub model: String,
    pub lens: Option<String>,
    /// Seconds.
    pub exposure_time: Option<f64>,
    pub f_number: Option<f64>,
    pub iso: Option<u32>,
    /// Millimetres.
    pub focal_length: Option<f64>,
    /// Stops.
    pub exposure_bias: Option<f64>,
    /// As recorded, e.g. `2024:05:01 12:00:00`.
    pub captured: Option<String>,
    /// Sensor dimensions, when the headers state them.
    pub size: Option<Size>,
}
/// Read [`ShotInfo`] from `path`.
pub fn shot_info(path: &Path) -> Result<ShotInfo> {
    let source = RawSource::new(path)?;
    let decoder = rawler::get_decoder(&source)?;
    let metadata = decoder.raw_metadata(&source, &RawDecodeParams::default())?;
    let exif = &metadata.exif;
    let ratio = |n: f64, d: f64| (d != 0.).then(|| n / d);
    let lens = metadata
        .lens
        .map(|l| {
            format!("{} {}", l.lens_make, l.lens_model)
                .trim()
                .to_owned()
        })
        .filter(|l| !l.is_empty())
        .or_else(|| exif.lens_model.clone());
    Ok(ShotInfo {
        lens,
        exposure_time: exif
            .exposure_time
            .and_then(|r| ratio(r.n as f64, r.d as f64)),
        f_number: exif.fnumber.and_then(|r| ratio(r.n as f64, r.d as f64)),
        iso: exif
            .iso_speed
            .or(exif.iso_speed_ratings.map(u32::from))
            .or(exif.recommended_exposure_index),
        focal_length: exif
            .focal_length
            .and_then(|r| ratio(r.n as f64, r.d as f64)),
        exposure_bias: exif
            .exposure_bias
            .and_then(|r| ratio(r.n as f64, r.d as f64)),
        captured: exif
            .date_time_original
            .clone()
            .or_else(|| exif.create_date.clone()),
        size: decoder_size(&source, decoder.as_ref())?.map(|p| p.size),
        make: metadata.make,
        model: metadata.model,
    })
}
fn is_dng(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("dng"))
}
fn decoder_size(source: &RawSource, decoder: &dyn Decoder) -> Result<Option<Probed>> {
    if let Some(ifd) = decoder.ifd(WellKnownIFD::Raw)?
        && let Some(probed) = dng_probe::ifd_probe(&ifd)?
    {
        return Ok(Some(probed));
    }
    dimensions::probe(source, decoder.format_hint())
}
fn numbers(v: &Value) -> Option<Vec<f64>> {
    Some(match v {
        Value::Rational(v) => v.iter().map(|r| r.n as f64 / r.d as f64).collect(),
        Value::SRational(v) => v.iter().map(|r| r.n as f64 / r.d as f64).collect(),
        Value::Double(v) => v.clone(),
        Value::Float(v) => v.iter().map(|&v| v as f64).collect(),
        Value::Short(v) => v.iter().map(|&v| v as f64).collect(),
        Value::Long(v) => v.iter().map(|&v| v as f64).collect(),
        Value::Byte(v) => v.iter().map(|&v| v as f64).collect(),
        _ => return None,
    })
}
const TAGS: &[u16] = &[
    50715, 50716, 50721, 50722, 50723, 50724, 50727, 50728, 50729, 50778, 50779, 50964, 50965,
];
/// How decoding scales the samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Normalize {
    /// Black subtracted and divided by white minus black, so a clipped site
    /// reads 1.
    Yes,
    /// The decoder's raw sensor values without black subtraction, divided by
    /// the largest white level so they are floats in [0, 1] rather than
    /// integer codes; clipping margins are still normalized.
    RawCodes,
}
pub fn load(path: &Path) -> Result<RawFrame> {
    load_with(path, Normalize::Yes)
}
/// A CFA frame decoded with `normalize`.
pub fn load_with(path: &Path, normalize: Normalize) -> Result<RawFrame> {
    match decode(path, normalize, OrientOptions::default())? {
        Decoded::Cfa(frame) => Ok(frame),
        Decoded::Rgb(_) | Decoded::Packet(_) => bail!("unsupported multichannel sensor"),
    }
}
/// [`load_with`], also accepting sources stored as linear RGB. Those are
/// normalized the same way, with one black and white level per channel.
/// The frame is written in the orientation `orient` resolves from the
/// recorded one, in the same pass that normalizes it.
pub fn decode(path: &Path, normalize: Normalize, orient: OrientOptions) -> Result<Decoded> {
    let source = RawSource::new(path).with_context(|| format!("open {}", path.display()))?;
    let decoder = rawler::get_decoder(&source)?;
    let mut raw = decoder.raw_image(&source, &RawDecodeParams::default(), false)?;
    // rawler leaves a DNG LinearizationTable for the caller to apply.
    if let (Some(table), RawImageData::Integer(samples)) =
        (raw.linearization_table.take(), &mut raw.data)
    {
        apply_linearization_table(samples, raw.width * raw.cpp, &table);
    }
    ensure!(
        raw.fuji_rotation_width.is_none(),
        "unsupported rotated sensor"
    );
    if raw.cpp == 3 && matches!(raw.photometric, RawPhotometricInterpretation::LinearRaw) {
        return decode_rgb(&source, &*decoder, &raw, normalize, orient).map(Decoded::Rgb);
    }
    ensure!(raw.cpp == 1, "unsupported multichannel sensor");
    let RawPhotometricInterpretation::Cfa(config) = &raw.photometric else {
        bail!("only RGB Bayer and X-Trans sensors are supported");
    };
    let pattern = cfa_pattern(&config.cfa)?;
    let (size, active, crop) = areas(&raw)?;
    let mut metadata = camera_metadata(decoder.as_ref(), &raw)?;
    let source_orientation = orientation(decoder.as_ref(), &source, &raw, &mut metadata)?;
    validate_levels(&raw, size, 1)?;
    let levels = &raw.whitelevel.0;
    let white = match (levels.len(), pattern) {
        (1, _) => White::Channel([levels[0] as f32; 3]),
        (3, _) => White::Channel(std::array::from_fn(|c| levels[c] as f32)),
        (4, CfaPattern::Bayer(_)) => White::Site(std::array::from_fn(|i| levels[i] as f32)),
        (4, CfaPattern::XTrans(_)) => bail!("per-site white levels need a Bayer sensor"),
        _ => bail!("unsupported white-level count"),
    };
    let delta = |tag, length| -> Result<Option<Vec<f64>>> {
        if let Some(v) = metadata.tags.get(&tag) {
            ensure!(v.len() == length, "invalid black-level delta dimensions");
            ensure!(v.iter().all(|x| x.is_finite()), "invalid black-level delta");
            Ok(Some(v.clone()))
        } else {
            Ok(None)
        }
    };
    let dh = delta(50715, active.width)?;
    let dv = delta(50716, active.height)?;
    let sensor = Sensor {
        size,
        crop,
        normalization: Normalization {
            active,
            pattern,
            black: BlackPattern::rawler(&raw.blacklevel),
            white,
            dh: dh.as_deref(),
            dv: dv.as_deref(),
        },
    };
    let applied = orient.resolve(source_orientation);
    match &raw.data {
        RawImageData::Integer(v) => {
            sensor.frame(v, normalize, source_orientation, applied, metadata)
        }
        RawImageData::Float(v) => sensor.frame(v, normalize, source_orientation, applied, metadata),
    }
    .map(Decoded::Cfa)
}
/// A CFA sensor's geometry and levels, independent of the decoder that read
/// it. The black-level pattern, white levels and channel identities are
/// anchored at the sensor origin; black deltas at the active-area origin.
pub(crate) struct Sensor<'a> {
    pub size: Size,
    /// Camera default crop.
    pub crop: Rect,
    pub normalization: Normalization<'a>,
}
impl Sensor<'_> {
    /// Normalize `samples` (sensor layout, row-major) into a frame in
    /// `applied` orientation.
    pub fn frame<T: Copy + Into<f32> + Sync>(
        &self,
        samples: &[T],
        normalize: Normalize,
        source_orientation: Orientation,
        applied: Orientation,
        metadata: CameraMetadata,
    ) -> Result<RawFrame> {
        let size = self.size;
        let n = &self.normalization;
        n.active.validate(size)?;
        ensure!(
            samples.len() == size.pixels(),
            "decoded sample count mismatch"
        );
        let white_level = n.white.max();
        // Compute black extrema and clipping margins together, before allocating
        // the mosaic. Repeating levels need only one joint black/CFA period when
        // there are no per-row/per-column deltas.
        let statistics = n.statistics()?;
        let scale = checked_scale(white_level, statistics.max_black)?;
        // Everything after normalize works in output orientation: the samples are
        // gathered in it, and the sensor-space geometry is transformed with them.
        let plane = match normalize {
            Normalize::Yes => n.apply(size, samples, scale, applied),
            Normalize::RawCodes => Plane::from_fn_oriented(size, applied, |x, y| {
                samples[y * size.width + x].into() / white_level
            }),
        };
        let clipping = statistics.margins.map(|v| v / scale);
        Ok(RawFrame {
            mosaic: CfaImage::new(plane, n.pattern.oriented(applied, size))?,
            crop: applied.rect(self.crop, size),
            active_area: applied.rect(n.active, size),
            source_orientation,
            applied_orientation: applied,
            clipping,
            white_level,
            lateral_ca: None,
            metadata,
            gpu_resident: None,
            trace: Default::default(),
        })
    }
}
/// The pattern of a rawler CFA (`color_at(row, col)`): 2x2 RGB Bayer or 6x6
/// X-Trans, anchored at the sensor origin.
fn cfa_pattern(cfa: &rawler::CFA) -> Result<CfaPattern> {
    ensure!(cfa.is_rgb(), "unsupported CFA: {}", cfa.name);
    Ok(match (cfa.width, cfa.height) {
        (2, 2) => BayerPattern::ALL
            .into_iter()
            .find(|p| (0..2).all(|y| (0..2).all(|x| p.channel(x, y) == cfa.color_at(y, x))))
            .context("invalid RGB Bayer pattern")?
            .into(),
        (6, 6) => XTransPattern::new(|x, y| cfa.color_at(y, x))
            .with_context(|| format!("invalid X-Trans pattern {}", cfa.name))?
            .into(),
        _ => bail!("unsupported CFA: {}", cfa.name),
    })
}
/// Checks shared by CFA and RGB sources: a black-level pattern of `cpp`
/// channels, `cpp` decoded samples per site and at least one white level.
/// Returns the largest white level.
fn validate_levels(raw: &rawler::RawImage, size: Size, cpp: usize) -> Result<f32> {
    let black = &raw.blacklevel;
    ensure!(
        black.cpp == cpp
            && black.width > 0
            && black.height > 0
            && black.levels.len() == black.width * black.height * cpp,
        "invalid black-level pattern"
    );
    let length = match &raw.data {
        RawImageData::Integer(v) => v.len(),
        RawImageData::Float(v) => v.len(),
    };
    ensure!(
        length == size.pixels() * cpp,
        "decoded sample count mismatch"
    );
    let white_level = raw
        .whitelevel
        .0
        .iter()
        .copied()
        .max()
        .context("unsupported white-level count")?;
    Ok(white_level as f32)
}
/// `white_level − black`, the divisor that maps black to 0 and white to 1,
/// when it is positive and finite.
fn checked_scale(white_level: f32, black: f32) -> Result<f32> {
    let scale = white_level - black;
    ensure!(
        scale.is_finite() && scale > 0. && white_level > 0.,
        "invalid normalization scale"
    );
    Ok(scale)
}
/// Decoded sample `i` as a float.
fn sample(data: &RawImageData, i: usize) -> f32 {
    match data {
        RawImageData::Integer(v) => v[i] as f32,
        RawImageData::Float(v) => v[i],
    }
}
fn decode_rgb(
    source: &RawSource,
    decoder: &dyn Decoder,
    raw: &rawler::RawImage,
    normalize: Normalize,
    orient: OrientOptions,
) -> Result<RgbFrame> {
    let (size, active, crop) = areas(raw)?;
    let mut metadata = camera_metadata(decoder, raw)?;
    let white_level = validate_levels(raw, size, 3)?;
    ensure!(
        [1, 3].contains(&raw.whitelevel.0.len()),
        "unsupported white-level count"
    );
    let black = &raw.blacklevel;
    let black_at = |x: usize, y: usize, c: usize| {
        black.levels[((y % black.height) * black.width + x % black.width) * 3 + c].as_f32()
    };
    let max_black = black
        .levels
        .iter()
        .map(|v| v.as_f32())
        .fold(f32::NEG_INFINITY, f32::max);
    let scale = match normalize {
        Normalize::Yes => checked_scale(white_level, max_black)?,
        Normalize::RawCodes => checked_scale(white_level, 0.)?,
    };
    let source_orientation = orientation(decoder, source, raw, &mut metadata)?;
    let applied = orient.resolve(source_orientation);
    let planes = std::array::from_fn(|c| {
        Plane::from_fn_oriented(size, applied, |x, y| {
            let v = sample(&raw.data, (y * size.width + x) * 3 + c);
            match normalize {
                Normalize::Yes => normalize_sample(v, black_at(x, y, c), scale),
                Normalize::RawCodes => v / scale,
            }
        })
    });
    ensure!(
        planes
            .iter()
            .all(|p: &Plane| p.data().iter().all(|v| v.is_finite())),
        "nonfinite raw sample"
    );
    Ok(RgbFrame {
        rgb: RgbImage::from_planes(planes)?,
        crop: applied.rect(crop, size),
        active_area: applied.rect(active, size),
        source_orientation,
        applied_orientation: applied,
        white_level,
        clipping: None,
        demosaic: STORED_DEMOSAICED.into(),
        metadata,
        trace: Default::default(),
    })
}
/// [`RgbFrame::demosaic`] of a source the camera stored demosaiced.
pub const STORED_DEMOSAICED: &str = "stored demosaiced (rawler)";
/// The geometry and levels of a decoder's demosaiced RGB, independent of the
/// decoder: the RGB counterpart of [`Sensor`]. Rectangles are in delivered
/// pixels.
pub(crate) struct RgbSensor {
    pub size: Size,
    /// Pixels from one row of the samples to the next, at least the width.
    pub stride: usize,
    /// Camera default crop.
    pub crop: Rect,
    pub active: Rect,
    pub black: f32,
    /// Largest white level, in the samples' codes.
    pub white: f32,
    /// Clip level per channel after normalization, when the decoder knows it.
    pub clipping: Option<[f32; 3]>,
    pub demosaic: String,
}
impl RgbSensor {
    /// Deinterleave and normalize `interleaved` (RGB per pixel, row-major
    /// with rows `stride` pixels apart) into a frame in `applied` orientation:
    /// `(v − black) / (white − black)`, or `v / white` for raw codes.
    pub fn frame<T: Copy + Into<f32> + Sync>(
        self,
        interleaved: &[T],
        normalize: Normalize,
        source_orientation: Orientation,
        applied: Orientation,
        metadata: CameraMetadata,
    ) -> Result<RgbFrame> {
        let size = self.size;
        ensure!(
            self.stride >= size.width
                && interleaved.len() >= ((size.height - 1) * self.stride + size.width) * 3,
            "decoded sample count mismatch"
        );
        let (black, scale) = self.levels(normalize)?;
        let planes = std::array::from_fn(|c| {
            Plane::from_fn_oriented(size, applied, |x, y| {
                normalize_sample(
                    interleaved[(y * self.stride + x) * 3 + c].into(),
                    black,
                    scale,
                )
            })
        });
        self.finish(planes, normalize, source_orientation, applied, metadata)
    }
    /// [`Self::frame`] for three tightly packed planes. Planes that need no
    /// turning become the frame's planes, normalized in place when they
    /// need it; turned planes are rewritten one at a time, each source plane
    /// freed after its copy, so at most one extra plane is alive.
    pub fn frame_planes(
        self,
        planes: [Vec<f32>; 3],
        normalize: Normalize,
        source_orientation: Orientation,
        applied: Orientation,
        metadata: CameraMetadata,
    ) -> Result<RgbFrame> {
        let size = self.size;
        ensure!(
            self.stride == size.width && planes.iter().all(|p| p.len() == size.pixels()),
            "decoded sample count mismatch"
        );
        let (black, scale) = self.levels(normalize)?;
        // Takes each plane by value, so its source is freed before the next.
        let convert = |mut plane: Vec<f32>| {
            if applied == Orientation::IDENTITY {
                if black != 0. || scale != 1. {
                    plane
                        .par_iter_mut()
                        .for_each(|v| *v = normalize_sample(*v, black, scale));
                }
                return Plane::new(size, plane);
            }
            Ok(Plane::from_fn_oriented(size, applied, |x, y| {
                normalize_sample(plane[y * size.width + x], black, scale)
            }))
        };
        let [r, g, b] = planes;
        let planes = [convert(r)?, convert(g)?, convert(b)?];
        self.finish(planes, normalize, source_orientation, applied, metadata)
    }
    /// Black level and scale the samples are normalized by.
    fn levels(&self, normalize: Normalize) -> Result<(f32, f32)> {
        let black = match normalize {
            Normalize::Yes => self.black,
            Normalize::RawCodes => 0.,
        };
        Ok((black, checked_scale(self.white, black)?))
    }
    /// The crop and the active area, checked against the size, in
    /// `applied` orientation.
    pub fn geometry(&self, applied: Orientation) -> Result<(Rect, Rect)> {
        let size = self.size;
        self.active.validate(size)?;
        self.crop.validate(size)?;
        Ok((
            applied.rect(self.crop, size),
            applied.rect(self.active, size),
        ))
    }
    fn finish(
        self,
        planes: [Plane; 3],
        normalize: Normalize,
        source_orientation: Orientation,
        applied: Orientation,
        metadata: CameraMetadata,
    ) -> Result<RgbFrame> {
        let (crop, active_area) = self.geometry(applied)?;
        ensure!(
            planes
                .iter()
                .all(|p: &Plane| p.data().par_iter().all(|v| v.is_finite())),
            "nonfinite decoded sample"
        );
        // Clip levels are in normalized units, which raw codes are not.
        let clipping = match normalize {
            Normalize::Yes => self.clipping,
            Normalize::RawCodes => None,
        };
        Ok(RgbFrame {
            rgb: RgbImage::from_planes(planes)?,
            crop,
            active_area,
            source_orientation,
            applied_orientation: applied,
            white_level: self.white,
            clipping,
            demosaic: self.demosaic,
            metadata,
            trace: Default::default(),
        })
    }
}
/// Sensor size with the active area and default crop, in pixels.
fn areas(raw: &rawler::RawImage) -> Result<(Size, Rect, Rect)> {
    let size = Size::new(raw.width, raw.height)?;
    let rect = |r: rawler::imgop::Rect| Rect {
        x: r.p.x,
        y: r.p.y,
        width: r.d.w,
        height: r.d.h,
    };
    let active = raw.active_area.map(rect).unwrap_or(Rect::full(size));
    active.validate(size)?;
    let crop = raw.crop_area.map(rect).unwrap_or(active);
    Ok((size, active, crop))
}
fn camera_metadata(decoder: &dyn Decoder, raw: &rawler::RawImage) -> Result<CameraMetadata> {
    let wb = raw.wb_coeffs;
    let mut metadata = CameraMetadata {
        make: raw.clean_make.clone(),
        model: raw.clean_model.clone(),
        as_shot_gains: None,
        ..Default::default()
    };
    if wb[..3].iter().all(|v| v.is_finite() && *v > 0.) {
        metadata.as_shot_gains =
            Some([wb[0] as f64 / wb[1] as f64, 1., wb[2] as f64 / wb[1] as f64]);
    }
    for kind in [WellKnownIFD::Root, WellKnownIFD::Raw] {
        if let Some(ifd) = decoder.ifd(kind)? {
            for &tag in TAGS {
                if let Some(entry) = ifd.get_entry(tag)
                    && let Some(n) = numbers(&entry.value)
                {
                    metadata.tags.insert(tag, n);
                }
            }
            for (tag, signature) in [
                (50931, &mut metadata.camera_signature),
                (50932, &mut metadata.profile_signature),
            ] {
                if let Some(entry) = ifd.get_entry(tag as u16)
                    && let Value::Ascii(s) = &entry.value
                {
                    *signature = s.first().cloned().unwrap_or_default();
                }
            }
        }
    }
    if !metadata.tags.contains_key(&50721)
        && let Some(profile) = raw.as_shot_camera_profile()
    {
        let mut slots = profile.unpack(None);
        slots.sort_by_key(|slot| u16::from(slot.illuminant));
        for (index, slot) in slots
            .into_iter()
            .filter(|slot| slot.color_matrix.len() == 9)
            .take(2)
            .enumerate()
        {
            metadata.tags.insert(
                50721 + index as u16,
                slot.color_matrix.iter().map(|&v| v as f64).collect(),
            );
            metadata.tags.insert(
                50778 + index as u16,
                vec![u16::from(slot.illuminant) as f64],
            );
        }
    }
    Ok(metadata)
}
fn orientation(
    decoder: &dyn Decoder,
    source: &RawSource,
    raw: &rawler::RawImage,
    metadata: &mut CameraMetadata,
) -> Result<Orientation> {
    let mut orientation = raw.orientation.to_u16();
    match decoder.raw_metadata(source, &RawDecodeParams::default()) {
        Ok(m) => {
            if orientation == 0 || orientation == 1 {
                orientation = m.exif.orientation.unwrap_or(orientation);
            }
            flatten_exif("exif", toml::Value::try_from(&m.exif)?, &mut metadata.exif);
        }
        Err(error) => {
            metadata
                .exif
                .insert("exif/decode-error".into(), format!("{error}"));
        }
    }
    ensure!(orientation <= 8, "invalid camera orientation");
    Ok(Orientation(if orientation == 0 {
        1
    } else {
        orientation as u8
    }))
}
fn flatten_exif(prefix: &str, value: toml::Value, output: &mut crate::encoding::Metadata) {
    match value {
        toml::Value::Table(table)
            if table.len() == 2 && table.contains_key("n") && table.contains_key("d") =>
        {
            output.insert(prefix.into(), format!("{}/{}", table["n"], table["d"]));
        }
        toml::Value::Table(table) => {
            for (key, value) in table {
                flatten_exif(&format!("{prefix}/{key}"), value, output);
            }
        }
        toml::Value::String(value) => {
            output.insert(prefix.into(), value);
        }
        other => {
            output.insert(prefix.into(), other.to_string());
        }
    }
}
/// White levels per CFA channel, or per 2x2 Bayer site.
#[derive(Clone, Copy)]
pub(crate) enum White {
    Channel([f32; 3]),
    Site([f32; 4]),
}
impl White {
    fn max(self) -> f32 {
        match self {
            Self::Channel(levels) => levels.into_iter().fold(f32::NEG_INFINITY, f32::max),
            Self::Site(levels) => levels.into_iter().fold(f32::NEG_INFINITY, f32::max),
        }
    }
}
/// Black levels in sensor code values, repeating from the sensor origin like
/// the CFA pattern. rawler rotates a DNG's active-area-relative pattern there.
pub(crate) struct BlackPattern {
    pub width: usize,
    pub height: usize,
    /// Row-major, `width * height` levels.
    pub levels: Vec<f32>,
}
impl BlackPattern {
    pub fn uniform(level: f32) -> Self {
        Self {
            width: 1,
            height: 1,
            levels: vec![level],
        }
    }
    fn rawler(black: &rawler::rawimage::BlackLevel) -> Self {
        Self {
            width: black.width,
            height: black.height,
            levels: black.levels.iter().map(|v| v.as_f32()).collect(),
        }
    }
}
/// Black statistics over fewer sites than this are gathered on one thread.
const SERIAL_SITES: usize = 4096;
/// The black-level pattern, white levels and channel identities are anchored
/// at the sensor origin; the black deltas at the active-area origin.
pub(crate) struct Normalization<'a> {
    pub active: Rect,
    pub pattern: CfaPattern,
    pub black: BlackPattern,
    pub white: White,
    /// Per-column and per-row black deltas over the active area.
    pub dh: Option<&'a [f64]>,
    pub dv: Option<&'a [f64]>,
}
#[derive(Clone, Copy)]
struct BlackStatistics {
    max_black: f32,
    margins: [f32; 3],
    valid: bool,
}
impl BlackStatistics {
    fn empty() -> Self {
        Self {
            max_black: f32::NEG_INFINITY,
            margins: [f32::INFINITY; 3],
            valid: true,
        }
    }
    fn include(&mut self, channel: usize, black: f32, white: f32) {
        self.valid &= white > black;
        self.max_black = self.max_black.max(black);
        self.margins[channel] = self.margins[channel].min(white - black);
    }
    fn combine(self, other: Self) -> Self {
        Self {
            max_black: self.max_black.max(other.max_black),
            margins: std::array::from_fn(|c| self.margins[c].min(other.margins[c])),
            valid: self.valid && other.valid,
        }
    }
}
impl Normalization<'_> {
    fn white_at(&self, x: usize, y: usize) -> f32 {
        match self.white {
            White::Channel(levels) => levels[self.pattern.channel(x, y)],
            White::Site(levels) => levels[(y % 2) * 2 + x % 2],
        }
    }
    fn black_at(&self, x: usize, y: usize) -> f32 {
        let bx = x % self.black.width;
        let by = y % self.black.height;
        let mut b = self.black.levels[by * self.black.width + bx];
        if x >= self.active.x && x < self.active.x + self.active.width {
            b += self.dh.map_or(0., |v| v[x - self.active.x] as f32);
        }
        if y >= self.active.y && y < self.active.y + self.active.height {
            b += self.dv.map_or(0., |v| v[y - self.active.y] as f32);
        }
        b
    }
    fn statistics(&self) -> Result<BlackStatistics> {
        let mut width = self.active.width;
        let mut height = self.active.height;
        if self.dh.is_none() && self.dv.is_none() {
            // LCM with the CFA period (2 or 6), so every joint black and
            // white-level/channel phase is visited.
            let cfa = self.pattern.period();
            let period = |n: usize| n.checked_mul(cfa / gcd(n, cfa));
            width = width.min(period(self.black.width).context("black period overflow")?);
            height = height.min(period(self.black.height).context("black period overflow")?);
        }
        let row = |y: usize| {
            let mut s = BlackStatistics::empty();
            for x in self.active.x..self.active.x + width {
                s.include(
                    self.pattern.channel(x, y),
                    self.black_at(x, y),
                    self.white_at(x, y),
                );
            }
            s
        };
        let rows = self.active.y..self.active.y + height;
        let stats = if width.saturating_mul(height) < SERIAL_SITES {
            rows.map(row)
                .fold(BlackStatistics::empty(), BlackStatistics::combine)
        } else {
            rows.into_par_iter()
                .map(row)
                .reduce(BlackStatistics::empty, BlackStatistics::combine)
        };
        ensure!(stats.valid, "white level is not above black level");
        Ok(stats)
    }
    /// Normalize `samples` (sensor layout) into a plane in `orientation`.
    fn apply<T: Copy + Into<f32> + Sync>(
        &self,
        size: Size,
        samples: &[T],
        scale: f32,
        orientation: Orientation,
    ) -> Plane {
        if self.dh.is_none() && self.dv.is_none() && self.black.width <= 2 && self.black.height <= 2
        {
            // Convert rationals and resolve the active-area phase only once.
            // This covers scalar and ordinary 2x2 Bayer black levels.
            let levels: [f32; 4] = std::array::from_fn(|i| self.black_at(i % 2, i / 2));
            Plane::from_fn_oriented(size, orientation, |x, y| {
                normalize_sample(
                    samples[y * size.width + x].into(),
                    levels[(y & 1) * 2 + (x & 1)],
                    scale,
                )
            })
        } else {
            Plane::from_fn_oriented(size, orientation, |x, y| {
                normalize_sample(
                    samples[y * size.width + x].into(),
                    self.black_at(x, y),
                    scale,
                )
            })
        }
    }
}
fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}
fn normalize_sample(sample: f32, black: f32, scale: f32) -> f32 {
    (sample - black) / scale
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cfa_exports_always_request_the_mosaic() {
        use crate::develop::{CfaMode, DevelopOptions};
        let reduced = Samples::Reduced(Reduction::Half);
        for (cfa, samples, normalize, requested) in [
            (None, Samples::Mosaic, Normalize::Yes, Samples::Mosaic),
            (None, reduced, Normalize::Yes, reduced),
            (
                Some(CfaMode::Raw),
                reduced,
                Normalize::RawCodes,
                Samples::Mosaic,
            ),
            (
                Some(CfaMode::Gamut),
                Samples::DecoderRgb,
                Normalize::Yes,
                Samples::Mosaic,
            ),
        ] {
            let options = DevelopOptions {
                cfa,
                samples,
                ..Default::default()
            };
            let request = DecodeRequest::for_options(&options);
            assert_eq!((request.normalize, request.samples), (normalize, requested));
        }
    }
    #[test]
    fn optimized_black_statistics_and_samples_match_full_sensor_reference() {
        use rawler::rawimage::BlackLevel;
        for pattern in BayerPattern::ALL {
            for (bw, bh) in [(1, 1), (1, 2), (2, 1), (2, 2), (3, 3), (3, 2), (2, 3)] {
                let black = BlackLevel::new(
                    &(0..bw * bh).map(|i| 10u32 + i as u32).collect::<Vec<_>>(),
                    bw,
                    bh,
                    1,
                );
                for origin in [0, 1, 2] {
                    for deltas in [false, true] {
                        let size = Size::new(13, 11).unwrap();
                        let active = Rect {
                            x: origin,
                            y: origin,
                            width: 9,
                            height: 7,
                        };
                        let dh: Vec<_> = (0..active.width).map(|i| (i as f64 - 4.) / 4.).collect();
                        let dv: Vec<_> = (0..active.height).map(|i| (i as f64 - 3.) / 2.).collect();
                        let n = Normalization {
                            active,
                            pattern: pattern.into(),
                            black: BlackPattern::rawler(&black),
                            white: White::Site([100., 110., 120., 130.]),
                            dh: deltas.then_some(dh.as_slice()),
                            dv: deltas.then_some(dv.as_slice()),
                        };
                        let reference_black = |x: usize, y: usize| {
                            let mut value = black.levels[(y % bh) * bw + x % bw].as_f32();
                            if deltas && x >= active.x && x < active.x + active.width {
                                value += dh[x - active.x] as f32;
                            }
                            if deltas && y >= active.y && y < active.y + active.height {
                                value += dv[y - active.y] as f32;
                            }
                            value
                        };
                        let mut max_black = f32::NEG_INFINITY;
                        for y in active.y..active.y + active.height {
                            for x in active.x..active.x + active.width {
                                max_black = max_black.max(reference_black(x, y));
                            }
                        }
                        let scale = 130. - max_black;
                        let mut clipping = [f32::INFINITY; 3];
                        for y in active.y..active.y + active.height {
                            for x in active.x..active.x + active.width {
                                let c = pattern.channel(x, y);
                                clipping[c] = clipping[c].min(
                                    ([100., 110., 120., 130.][(y % 2) * 2 + x % 2]
                                        - reference_black(x, y))
                                        / scale,
                                );
                            }
                        }
                        let stats = n.statistics().unwrap();
                        assert_eq!(stats.max_black, max_black);
                        assert_eq!(stats.margins.map(|v| v / scale), clipping);
                        let samples: Vec<u16> =
                            (0..size.pixels()).map(|i| (i * 2) as u16).collect();
                        let floats: Vec<f32> = samples.iter().map(|&v| v as f32 + 0.25).collect();
                        for (plane, offset) in [
                            (n.apply(size, &samples, scale, Orientation::IDENTITY), 0.),
                            (n.apply(size, &floats, scale, Orientation::IDENTITY), 0.25),
                        ] {
                            for y in 0..size.height {
                                for x in 0..size.width {
                                    assert_eq!(
                                        plane.get(x, y),
                                        (samples[y * size.width + x] as f32 + offset
                                            - reference_black(x, y))
                                            / scale
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn parallel_black_delta_reduction_validates_all_samples() {
        let black = rawler::rawimage::BlackLevel::new(&[5u32], 1, 1, 1);
        let active = Rect {
            x: 1,
            y: 1,
            width: 129,
            height: 97,
        };
        let dh = vec![0.; active.width];
        let mut dv = vec![0.; active.height];
        dv[active.height - 1] = 50.;
        let n = Normalization {
            active,
            pattern: BayerPattern::Rggb.into(),
            black: BlackPattern::rawler(&black),
            white: White::Site([100.; 4]),
            dh: Some(&dh),
            dv: Some(&dv),
        };
        let s = n.statistics().unwrap();
        assert_eq!(s.max_black, 55.);
        // The last active row contains green and blue, so red retains the
        // clipping margin from the other rows.
        assert_eq!(s.margins, [95., 45., 45.]);
        let invalid = Normalization {
            white: White::Site([50.; 4]),
            ..n
        };
        assert!(invalid.statistics().is_err());
    }
    const FUJI: &str = "GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG";
    #[test]
    fn rawler_cfas_become_bayer_or_xtrans_patterns() {
        let cfa = rawler::CFA::new(FUJI);
        let CfaPattern::XTrans(pattern) = cfa_pattern(&cfa).unwrap() else {
            panic!("X-Trans CFA");
        };
        assert_eq!(pattern.name(), FUJI);
        for y in 0..12 {
            for x in 0..12 {
                assert_eq!(pattern.channel(x, y), cfa.color_at(y, x));
            }
        }
        assert_eq!(
            cfa_pattern(&rawler::CFA::new("GRBG")).unwrap(),
            BayerPattern::Grbg
        );
        assert!(cfa_pattern(&rawler::CFA::new("RGBE")).is_err());
        assert!(cfa_pattern(&rawler::CFA::new(&"G".repeat(36))).is_err());
    }
    #[test]
    fn xtrans_statistics_visit_every_joint_black_and_cfa_phase() {
        use rawler::rawimage::BlackLevel;
        let pattern = CfaPattern::XTrans(XTransPattern::from_name(FUJI).unwrap());
        let whites = [100., 110., 120.];
        for (bw, bh) in [(1, 1), (6, 6), (4, 4), (3, 2), (5, 1)] {
            // Distinct levels, so a missed phase changes the result.
            let black = BlackLevel::new(
                &(0..bw * bh)
                    .map(|i| 10u32 + (i * 7 % 13) as u32)
                    .collect::<Vec<_>>(),
                bw,
                bh,
                1,
            );
            for origin in 0..7 {
                let size = Size::new(40, 37).unwrap();
                let active = Rect {
                    x: origin,
                    y: origin,
                    width: 31,
                    height: 29,
                };
                let n = Normalization {
                    active,
                    pattern,
                    black: BlackPattern::rawler(&black),
                    white: White::Channel(whites),
                    dh: None,
                    dv: None,
                };
                let reference_black =
                    |x: usize, y: usize| black.levels[(y % bh) * bw + x % bw].as_f32();
                let mut max_black = f32::NEG_INFINITY;
                let mut margins = [f32::INFINITY; 3];
                for y in active.y..active.y + active.height {
                    for x in active.x..active.x + active.width {
                        let c = pattern.channel(x, y);
                        max_black = max_black.max(reference_black(x, y));
                        margins[c] = margins[c].min(whites[c] - reference_black(x, y));
                    }
                }
                let stats = n.statistics().unwrap();
                assert_eq!(stats.max_black, max_black, "{bw}x{bh} at {origin}");
                assert_eq!(stats.margins, margins, "{bw}x{bh} at {origin}");
                let samples: Vec<u16> = (0..size.pixels()).map(|i| (i % 997) as u16).collect();
                let plane = n.apply(size, &samples, 50., Orientation::IDENTITY);
                for y in 0..size.height {
                    for x in 0..size.width {
                        assert_eq!(
                            plane.get(x, y),
                            (samples[y * size.width + x] as f32 - reference_black(x, y)) / 50.
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn normalization_retains_sign_headroom_and_channel_ratios() {
        assert_eq!(normalize_sample(9., 10., 100.), -0.01);
        assert_eq!(normalize_sample(210., 10., 100.), 2.);
        assert_eq!(normalize_sample(60., 10., 100.), 0.5);
        assert_eq!(normalize_sample(61., 11., 100.), 0.5);
    }
}
