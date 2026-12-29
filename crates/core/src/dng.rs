//! DNG recompression, bit-depth / `XLog Lin Ext` quantization, and RAW-to-DNG transcoding.

pub mod quantize;

use crate::encoding::{PendingFile, temporary_beside};
use anyhow::{Context, Result, anyhow, ensure};
use quantize::{LinearPlan, XLogPlan, source_linear_bounds};
use rawler::{
    Orientation, RawImage, RawImageData, Software,
    compressors::jpegxl::libjxl_version,
    decoders::{RawDecodeParams, RawMetadata, WellKnownIFD},
    dng::{
        CompressionParams, CropMode, DNG_VERSION_V1_7_1, DngCompression, DngPhotometricConversion,
        JxlParams, opcodes::OpcodeStage, writer::DngWriter,
    },
    formats::tiff::{SRational, Value},
    rawimage::RawPhotometricInterpretation,
    rawsource::RawSource,
    tags::{DngTag, ExifTag, TiffCommonTag},
};
use std::{
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::{Duration, Instant, SystemTime},
};

/// CinemaDNG root tags preserved alongside standard DNG/EXIF metadata.
const CINEMA_DNG_ROOT_TAGS: &[u16] = &[
    TiffCommonTag::TimeCodes as u16,  // 0xC763
    TiffCommonTag::FrameFrate as u16, // 0xC764
    TiffCommonTag::TStop as u16,      // 0xC772
    0xC789,                           // ReelName
    0xC7A1,                           // CameraLabel
];

/// Depth descriptors excluded from `VirtualDngRootTags` because depth SubIFDs
/// are not recreated by the transcoder.
const EXCLUDED_ROOT_TAGS: &[u16] = &[
    DngTag::DepthFormat as u16,
    DngTag::DepthNear as u16,
    DngTag::DepthFar as u16,
    DngTag::DepthUnits as u16,
    DngTag::DepthMeasureType as u16,
];

const OPCODE_LIST_TAGS: &[u16] = &[
    DngTag::OpcodeList1 as u16,
    DngTag::OpcodeList2 as u16,
    DngTag::OpcodeList3 as u16,
];

const PREVIEW_JPEG_QUALITY: f32 = 0.75;

/// Target DNG compression codec.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Compression {
    /// Lossless JPEG-92 (TIFF compression 7), predictor `1..=7`.
    Lj92 { predictor: u8 },
    /// DNG 1.7 / 1.7.1 lossless modular JPEG XL (`distance = 0.0`), effort `1..=9`.
    JxlLossless { effort: u8 },
    /// DNG 1.7 / 1.7.1 lossy XYB JPEG XL (16-bit), `distance > 0.0`.
    JxlLossy {
        distance: f32,
        effort: u8,
        decode_speed: u8,
    },
    /// Standard 16-bit uncompressed DNG.
    Uncompressed,
}

impl Default for Compression {
    fn default() -> Self {
        Self::Lj92 { predictor: 7 }
    }
}

impl Compression {
    pub fn is_jxl(self) -> bool {
        matches!(self, Self::JxlLossless { .. } | Self::JxlLossy { .. })
    }

    pub fn is_lossy_jxl(self) -> bool {
        matches!(self, Self::JxlLossy { .. })
    }

    fn rawler_compression(self) -> (DngCompression, CompressionParams) {
        match self {
            Self::Lj92 { predictor } => (
                DngCompression::Lossless,
                CompressionParams {
                    ljpeg92_predictor: predictor,
                    ..Default::default()
                },
            ),
            Self::JxlLossless { effort } => (
                DngCompression::JpegXl,
                CompressionParams {
                    jxl: JxlParams {
                        distance: 0.0,
                        effort,
                        decode_speed: 4,
                    },
                    ..Default::default()
                },
            ),
            Self::JxlLossy {
                distance,
                effort,
                decode_speed,
            } => (
                DngCompression::JpegXl,
                CompressionParams {
                    jxl: JxlParams {
                        distance,
                        effort,
                        decode_speed,
                    },
                    ..Default::default()
                },
            ),
            Self::Uncompressed => (DngCompression::Uncompressed, CompressionParams::default()),
        }
    }
}

/// Bit-depth / linearization quantization mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantization {
    /// Keep the source file's `LinearizationTable` (if any) and raw sample
    /// codes verbatim. `bits: None` keeps the source bit depth; `Some(b)`
    /// requires the source codes to fit in `b`-bit without re-quantizing.
    Source { bits: Option<u8> },
    /// Automatic shadow-preserving `XLog Lin Ext` when `bits` is smaller than
    /// the source linear range; when the range already fits in `bits`, writes
    /// exact linear samples (expanding any source LUT). `bits: None` preserves
    /// the source as-is.
    Log { bits: Option<u8> },
    /// Linear samples with no `LinearizationTable`: expands any source LUT and
    /// scales uniformly into `bits` (or keeps the expanded linear bit depth
    /// when `bits` is `None`).
    Linear { bits: Option<u8> },
}

impl Default for Quantization {
    fn default() -> Self {
        Self::Source { bits: None }
    }
}

impl Quantization {
    /// Whether this mode leaves source samples and bit depth untouched.
    pub fn is_preserve(self) -> bool {
        matches!(self, Self::Source { bits: None } | Self::Log { bits: None })
    }

    pub fn target_bits(self) -> Option<u8> {
        match self {
            Self::Source { bits } | Self::Log { bits } | Self::Linear { bits } => bits,
        }
    }
}

/// How DNG `BaselineExposure` (tag 50730) is written.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum BaselineExposurePolicy {
    /// Keep the source file's recorded `BaselineExposure` (or absence).
    #[default]
    Preserve,
    /// Write an explicit absolute EV into `BaselineExposure`.
    Set(f64),
}

/// Validated options for DNG recompression / RAW-to-DNG transcoding.
#[derive(Clone, Debug, PartialEq)]
pub struct RecompressOptions {
    pub compression: Compression,
    pub quantization: Quantization,
    pub baseline_exposure: BaselineExposurePolicy,
    pub thumbnail: bool,
    pub preview: bool,
    pub overwrite: bool,
    pub capture_time: bool,
    pub verify_digest: bool,
}

impl Default for RecompressOptions {
    fn default() -> Self {
        Self {
            compression: Compression::default(),
            quantization: Quantization::default(),
            baseline_exposure: BaselineExposurePolicy::Preserve,
            thumbnail: false,
            preview: false,
            overwrite: false,
            capture_time: true,
            verify_digest: true,
        }
    }
}

impl RecompressOptions {
    /// Validate option combinations before starting work.
    pub fn validate(&self) -> Result<()> {
        match self.compression {
            Compression::Lj92 { predictor } => {
                ensure!(
                    (1..=7).contains(&predictor),
                    "lj92 predictor must be in 1..=7, got {predictor}"
                );
            }
            Compression::JxlLossless { effort } => {
                ensure!(
                    (1..=9).contains(&effort),
                    "JXL effort must be in 1..=9, got {effort}"
                );
            }
            Compression::JxlLossy {
                distance,
                effort,
                decode_speed,
            } => {
                ensure!(
                    distance.is_finite() && distance > 0.0 && distance <= 25.0,
                    "lossy JXL distance must be in (0, 25], got {distance}"
                );
                ensure!(
                    (1..=9).contains(&effort),
                    "JXL effort must be in 1..=9, got {effort}"
                );
                ensure!(
                    (1..=4).contains(&decode_speed),
                    "JXL decode speed must be in 1..=4, got {decode_speed}"
                );
                ensure!(
                    self.quantization.is_preserve(),
                    "lossy JXL always uses its own 16-bit perceptual encoding and cannot be combined with bit-depth or linearization changes"
                );
            }
            Compression::Uncompressed => {
                ensure!(
                    self.quantization.is_preserve(),
                    "uncompressed DNG writes 16-bit samples; bit-depth or linearization changes require lj92 or lossless jxl"
                );
            }
        }
        if let Some(bits) = self.quantization.target_bits() {
            ensure!(
                [10, 12, 14, 16].contains(&bits),
                "DNG target bit depth must be 10, 12, 14, or 16, got {bits}"
            );
        }
        if let BaselineExposurePolicy::Set(ev) = self.baseline_exposure {
            ensure!(
                ev.is_finite() && (-16.0..=16.0).contains(&ev),
                "baseline exposure must be finite and within -16..=16 EV, got {ev}"
            );
        }
        Ok(())
    }
}

/// Check whether `libjxl` is loadable by `rawler` at runtime.
pub fn jxl_available() -> Result<(u32, u32, u32)> {
    libjxl_version().map_err(|msg| anyhow!("{msg}"))
}

/// Conservative host-memory estimate (bytes) for scheduling admission of one
/// in-flight DNG recompression frame.
pub fn estimate_host_bytes(
    width: usize,
    height: usize,
    cpp: usize,
    compression: Compression,
) -> usize {
    let sample_bytes = width
        .saturating_mul(height)
        .saturating_mul(cpp.max(1))
        .saturating_mul(std::mem::size_of::<u16>());
    // Raw decode buffer + work buffer; JXL also constructs interleaved planes,
    // tile buffers, and (for lossy) padded CFA fields.
    let multiplier = match compression {
        Compression::Uncompressed => 2,
        Compression::Lj92 { .. } => 3,
        Compression::JxlLossless { .. } => 5,
        Compression::JxlLossy { .. } => 6,
    };
    sample_bytes.saturating_mul(multiplier).max(4 * 1024 * 1024)
}

#[derive(Clone, Debug, PartialEq)]
enum ResolvedQuantization {
    Preserve,
    /// Keep raw sample codes and any existing source `LinearizationTable`
    /// verbatim, updating only the declared bit depth (`dst_bps >= src_bps`).
    PreserveWithBps {
        dst_bps: u8,
    },
    /// Expand an existing source `LinearizationTable` into exact linear codes
    /// at `dst_bps` without re-quantizing.
    ExpandLinear {
        dst_bps: u8,
    },
    XLog(XLogPlan),
    Linear(LinearPlan),
}

/// Immutable per-sequence quantization contract resolved once from the first
/// valid frame so all frames share one flicker-free `LinearizationTable`.
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceEncoding {
    has_anchor: bool,
    src_bps: usize,
    src_ceiling: u16,
    has_src_lut: bool,
    src_lut: Option<Vec<u16>>,
    plan: ResolvedQuantization,
}

impl SequenceEncoding {
    fn validate_bits(quantization: Quantization) -> Result<()> {
        if let Some(bits) = quantization.target_bits() {
            ensure!(
                [10, 12, 14, 16].contains(&bits),
                "DNG target bit depth must be 10, 12, 14, or 16, got {bits}"
            );
        }
        Ok(())
    }

    /// Resolve quantization from a decoded `RawImage`.
    pub fn resolve_from_image(rawimage: &RawImage, quantization: Quantization) -> Result<Self> {
        Self::validate_bits(quantization)?;
        let has_src_lut = rawimage.linearization_table.is_some();
        if quantization.is_preserve() {
            return Ok(Self {
                has_anchor: false,
                src_bps: rawimage.bps,
                src_ceiling: 0,
                has_src_lut,
                src_lut: None,
                plan: ResolvedQuantization::Preserve,
            });
        }
        let (black_min, black_max, ceiling) = source_linear_bounds(rawimage)?;
        let plan = match quantization {
            Quantization::Source { bits: None } | Quantization::Log { bits: None } => {
                ResolvedQuantization::Preserve
            }
            Quantization::Source { bits: Some(bits) } => {
                let dst_max = (1u32 << bits) - 1;
                let src_code_max = if let Some(ref table) = rawimage.linearization_table {
                    let lut_max_idx = table.len().saturating_sub(1) as u32;
                    let sample_max = match &rawimage.data {
                        RawImageData::Integer(s) => {
                            s.iter().copied().max().map(u32::from).unwrap_or(0)
                        }
                        RawImageData::Float(_) => 0,
                    };
                    lut_max_idx.max(sample_max)
                } else {
                    u32::from(ceiling)
                };
                ensure!(
                    src_code_max <= dst_max,
                    "cannot preserve source linearization/codes (max {src_code_max}) in {bits}-bit (max {dst_max}); choose Log or Linear"
                );
                if usize::from(bits) == rawimage.bps {
                    ResolvedQuantization::Preserve
                } else {
                    ResolvedQuantization::PreserveWithBps { dst_bps: bits }
                }
            }
            Quantization::Log { bits: Some(bits) } => {
                let dst_max = ((1u32 << bits) - 1) as u16;
                if has_src_lut && ceiling <= dst_max {
                    ResolvedQuantization::ExpandLinear { dst_bps: bits }
                } else if !has_src_lut && ceiling <= dst_max {
                    if usize::from(bits) == rawimage.bps {
                        ResolvedQuantization::Preserve
                    } else {
                        ResolvedQuantization::PreserveWithBps { dst_bps: bits }
                    }
                } else {
                    match XLogPlan::build(black_min, black_max, ceiling, bits)? {
                        Some(plan) => ResolvedQuantization::XLog(plan),
                        None if has_src_lut => ResolvedQuantization::ExpandLinear { dst_bps: bits },
                        None if usize::from(bits) != rawimage.bps => {
                            ResolvedQuantization::PreserveWithBps { dst_bps: bits }
                        }
                        None => ResolvedQuantization::Preserve,
                    }
                }
            }
            Quantization::Linear { bits: None } => {
                if !has_src_lut {
                    ResolvedQuantization::Preserve
                } else {
                    let dst_bps = [10u8, 12, 14, 16]
                        .into_iter()
                        .find(|&b| u32::from(ceiling) < (1u32 << b))
                        .unwrap_or(16);
                    ResolvedQuantization::ExpandLinear { dst_bps }
                }
            }
            Quantization::Linear { bits: Some(bits) } => {
                ResolvedQuantization::Linear(LinearPlan::build(ceiling, bits)?)
            }
        };
        let src_lut = if matches!(quantization, Quantization::Source { bits: Some(_) }) {
            rawimage.linearization_table.clone()
        } else {
            None
        };
        Ok(Self {
            has_anchor: true,
            src_bps: rawimage.bps,
            src_ceiling: ceiling,
            has_src_lut,
            src_lut,
            plan,
        })
    }

    /// Resolve quantization from the first valid frame on disk, decoding real
    /// samples so super-white pixels above `WhiteLevel` are accounted for.
    pub fn resolve_from_file(path: &Path, quantization: Quantization) -> Result<Self> {
        Self::validate_bits(quantization)?;
        if quantization.is_preserve() {
            return Ok(Self {
                has_anchor: false,
                src_bps: 0,
                src_ceiling: 0,
                has_src_lut: false,
                src_lut: None,
                plan: ResolvedQuantization::Preserve,
            });
        }
        let source = RawSource::new(path).with_context(|| format!("open {}", path.display()))?;
        let decoder = rawler::get_decoder(&source)
            .with_context(|| format!("decode header {}", path.display()))?;
        let params = RawDecodeParams::default();
        let raw = decoder
            .raw_image(&source, &params, false)
            .with_context(|| format!("decode anchor frame {}", path.display()))?;
        Self::resolve_from_image(&raw, quantization)
    }

    /// Resolve quantization from the first valid [`FrameSource`] (still RAW,
    /// MLV frame, or ProRes RAW frame).
    pub fn resolve_from_source(
        source: &crate::source::FrameSource,
        quantization: Quantization,
    ) -> Result<Self> {
        Self::validate_bits(quantization)?;
        if quantization.is_preserve() {
            return Ok(Self {
                has_anchor: false,
                src_bps: 0,
                src_ceiling: 0,
                has_src_lut: false,
                src_lut: None,
                plan: ResolvedQuantization::Preserve,
            });
        }
        match source.index {
            None => Self::resolve_from_file(&source.path, quantization),
            Some(_) => {
                let (input, _) = crate::source::decode_dng_input(source, false, false, false)?;
                Self::resolve_from_image(&input.rawimage, quantization)
            }
        }
    }

    /// Resolve quantization from `source` under [`crate::scheduling::SharedResources`]
    /// admission, shared Rayon pool execution, unknown-size reconciliation,
    /// full panic containment (including probing and admission), and cooperative
    /// cancellation.
    pub fn resolve_from_source_admitted(
        source: &crate::source::FrameSource,
        quantization: Quantization,
        shared: &crate::scheduling::SharedResources,
        cancel: &Arc<AtomicBool>,
    ) -> Result<Self> {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<Self> {
            Self::validate_bits(quantization)?;
            ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
            if quantization.is_preserve() {
                return Ok(Self {
                    has_anchor: false,
                    src_bps: 0,
                    src_ceiling: 0,
                    has_src_lut: false,
                    src_lut: None,
                    plan: ResolvedQuantization::Preserve,
                });
            }
            let (_lease, dng_input, _previews, _input_bytes, _decode) = decode_dng_admitted(
                source,
                Compression::Uncompressed,
                false,
                false,
                false,
                shared,
                &shared.pool(),
                cancel,
            )?;
            let resolved = Self::resolve_from_image(&dng_input.rawimage, quantization)?;
            ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
            Ok(resolved)
        }));
        match result {
            Ok(res) => res,
            Err(payload) => {
                anyhow::bail!("panic during anchor resolution: {}", panic_message(payload))
            }
        }
    }

    /// The `XLog` toe `s`, if this sequence plan uses `XLog` log compression.
    pub fn solved_toe(&self) -> Option<f64> {
        match &self.plan {
            ResolvedQuantization::XLog(plan) => plan.solved_toe,
            _ => None,
        }
    }

    fn modifies_samples(&self) -> bool {
        !matches!(
            self.plan,
            ResolvedQuantization::Preserve | ResolvedQuantization::PreserveWithBps { .. }
        )
    }

    fn apply_to_image(&self, rawimage: &mut RawImage) -> Result<()> {
        if !self.has_anchor && matches!(self.plan, ResolvedQuantization::Preserve) {
            return Ok(());
        }
        let (bmin, bmax, ceiling) = source_linear_bounds(rawimage)?;
        ensure!(
            rawimage.bps == self.src_bps
                && rawimage.linearization_table.is_some() == self.has_src_lut,
            "frame format ({}-bit, lut={}) differs from sequence anchor ({}-bit, lut={})",
            rawimage.bps,
            rawimage.linearization_table.is_some(),
            self.src_bps,
            self.has_src_lut
        );
        if let Some(ref expected_lut) = self.src_lut {
            ensure!(
                rawimage.linearization_table.as_deref() == Some(expected_lut.as_slice()),
                "frame LinearizationTable differs from sequence anchor"
            );
        }
        ensure!(
            ceiling <= self.src_ceiling,
            "frame linear ceiling ({ceiling}) exceeds sequence anchor ceiling ({})",
            self.src_ceiling
        );
        match &self.plan {
            ResolvedQuantization::Preserve => Ok(()),
            ResolvedQuantization::PreserveWithBps { dst_bps } => {
                let dst_max = ((1u32 << *dst_bps) - 1) as u16;
                if let RawImageData::Integer(ref samples) = rawimage.data
                    && let Some(&max_val) = samples.iter().max()
                {
                    ensure!(
                        max_val <= dst_max,
                        "frame sample {max_val} exceeds target {dst_bps}-bit range (max {dst_max})"
                    );
                }
                rawimage.bps = usize::from(*dst_bps);
                Ok(())
            }
            ResolvedQuantization::ExpandLinear { dst_bps } => {
                if let (Some(table), RawImageData::Integer(samples)) =
                    (rawimage.linearization_table.take(), &mut rawimage.data)
                    && let Some(&last) = table.last()
                {
                    for v in samples.iter_mut() {
                        *v = table.get(usize::from(*v)).copied().unwrap_or(last);
                    }
                }
                rawimage.bps = usize::from(*dst_bps);
                Ok(())
            }
            ResolvedQuantization::XLog(plan) => {
                // Verify per-frame black stays strictly inside the sequence's
                // guaranteed 1:1 shadow band `[black_min - neg_margin, exact_hi]`.
                let band_lo = plan.black_min.saturating_sub(plan.neg_margin);
                ensure!(
                    bmin >= band_lo && bmax <= plan.exact_hi,
                    "frame black level [{bmin}, {bmax}] falls outside sequence XLog 1:1 shadow band [{band_lo}, {}]",
                    plan.exact_hi
                );
                plan.apply_to_image(rawimage)
            }
            ResolvedQuantization::Linear(plan) => plan.apply_to_image(rawimage),
        }
    }
}

/// Decoupled input representation for the DNG writer, constructible from
/// `rawler`, MLV, or ProRes RAW frames.
pub struct DngInput {
    pub rawimage: RawImage,
    pub metadata: Option<RawMetadata>,
    pub extra_root_tags: Vec<(u16, Value)>,
    pub extra_raw_tags: Vec<(u16, Value)>,
    pub xmp: Option<Vec<u8>>,
    pub drop_makernotes: bool,
    pub raw_data_unique_id: Option<Value>,
    pub capture_time: Option<SystemTime>,
    pub warnings: Vec<String>,
}

/// Timing and compression statistics for one recompressed DNG frame.
#[derive(Clone, Debug)]
pub struct DngReport {
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub src_bps: usize,
    pub dst_bps: usize,
    /// Actual TIFF `BitsPerSample` written (always 16 for JXL and uncompressed).
    pub stored_bps: usize,
    pub solved_toe: Option<f64>,
    pub decode: Duration,
    pub quantize: Duration,
    pub encode: Duration,
    pub warnings: Vec<String>,
}

/// Decode any `rawler`-supported RAW file into a [`DngInput`] plus optional
/// embedded preview/thumbnail writers (keeping `image` out of `vkraw-core`'s
/// public API).
pub fn decode_rawler_input(
    path: &Path,
    verify_digest: bool,
    need_preview: bool,
    need_thumbnail: bool,
) -> Result<(DngInput, EmbeddedPreviews)> {
    let source = RawSource::new(path).with_context(|| format!("open {}", path.display()))?;
    let decoder = rawler::get_decoder(&source)
        .with_context(|| format!("identify raw format {}", path.display()))?;
    let mut warnings = Vec::new();
    let image_count = decoder.raw_image_count().unwrap_or(1);
    if image_count > 1 {
        warnings.push(format!(
            "source contains {image_count} raw images; recompressing image 0 only"
        ));
    }

    let params = RawDecodeParams {
        image_index: 0,
        verify_digest,
    };
    let rawimage = decoder
        .raw_image(&source, &params, false)
        .with_context(|| format!("decode raw image {}", path.display()))?;
    let metadata = decoder
        .raw_metadata(&source, &params)
        .with_context(|| format!("read raw metadata {}", path.display()))?;

    let mut extra_raw_tags = Vec::new();
    if let Some(dng_raw) = decoder.ifd(&source, &params, WellKnownIFD::VirtualDngRawTags)? {
        for (tag, val) in dng_raw.value_iter() {
            if !OPCODE_LIST_TAGS.contains(tag) {
                extra_raw_tags.push((*tag, val.clone()));
            }
        }
    }

    let mut extra_root_tags = Vec::new();
    let mut drop_makernotes = false;
    if let Some(dng_root) = decoder.ifd(&source, &params, WellKnownIFD::VirtualDngRootTags)? {
        if let Some(entry) = dng_root.get_entry(DngTag::MakerNoteSafety)
            && entry.force_u32(0) == 0
        {
            drop_makernotes = true;
        }
        for (tag, val) in dng_root.value_iter() {
            if !EXCLUDED_ROOT_TAGS.contains(tag) {
                extra_root_tags.push((*tag, val.clone()));
            }
        }
    }

    let mut raw_data_unique_id = None;
    let mut xmp = decoder.xpacket(&source, &params)?;
    if let Some(tiff_root) = decoder.ifd(&source, &params, WellKnownIFD::Root)? {
        for &tag in CINEMA_DNG_ROOT_TAGS {
            if let Some(entry) = tiff_root.get_entry(tag) {
                extra_root_tags.push((tag, entry.value.clone()));
            }
        }
        if let Some(entry) = tiff_root.get_entry(DngTag::RawDataUniqueID) {
            raw_data_unique_id = Some(entry.value.clone());
        }
        // DngDecoder does not override Decoder::xpacket(); read IFD0 tag 700 directly.
        if xmp.is_none()
            && let Some(entry) = tiff_root.get_entry(ExifTag::ApplicationNotes)
            && let Ok(bytes) = entry.value.get_data()
        {
            xmp = Some(bytes.to_vec());
        }
    }

    let capture_time = metadata
        .capture_time()
        .ok()
        .flatten()
        .or_else(|| metadata.last_modified().ok().flatten());

    let previews = if need_preview || need_thumbnail {
        let preview = if need_preview {
            match decoder.preview_image(&source, &params) {
                Ok(img) => img,
                Err(e) => {
                    warnings.push(format!("requested preview could not be decoded: {e}"));
                    None
                }
            }
        } else {
            None
        };
        let thumbnail = if need_thumbnail {
            match decoder.thumbnail_image(&source, &params) {
                Ok(Some(img)) => Some(img),
                Ok(None) => {
                    preview
                        .clone()
                        .or_else(|| match decoder.preview_image(&source, &params) {
                            Ok(img) => img,
                            Err(e) => {
                                warnings.push(format!(
                                    "requested thumbnail fallback preview could not be decoded: {e}"
                                ));
                                None
                            }
                        })
                }
                Err(e) => {
                    warnings.push(format!("requested thumbnail could not be decoded: {e}"));
                    preview.clone()
                }
            }
        } else {
            None
        };
        let write_preview = preview.map(|img| {
            Box::new(
                move |dng: &mut DngWriter<&mut BufWriter<&std::fs::File>>| -> Result<()> {
                    let mut sub = dng.subframe(1);
                    sub.preview(&img, PREVIEW_JPEG_QUALITY, None)
                        .context("write DNG preview")?;
                    sub.finalize().context("finalize DNG preview IFD")?;
                    Ok(())
                },
            ) as PreviewWriterFn
        });
        let write_thumbnail = thumbnail.map(|img| {
            Box::new(
                move |dng: &mut DngWriter<&mut BufWriter<&std::fs::File>>| -> Result<()> {
                    dng.thumbnail(&img, None).context("write DNG thumbnail")?;
                    Ok(())
                },
            ) as PreviewWriterFn
        });
        EmbeddedPreviews {
            write_preview,
            write_thumbnail,
        }
    } else {
        EmbeddedPreviews::default()
    };

    Ok((
        DngInput {
            rawimage,
            metadata: Some(metadata),
            extra_root_tags,
            extra_raw_tags,
            xmp,
            drop_makernotes,
            raw_data_unique_id,
            capture_time,
            warnings,
        },
        previews,
    ))
}

type PreviewWriterFn = Box<
    dyn for<'a, 'b> FnOnce(&mut DngWriter<&'a mut BufWriter<&'b std::fs::File>>) -> Result<()>
        + Send,
>;

/// Optional embedded preview/thumbnail writers fetched from the source decoder.
#[derive(Default)]
pub struct EmbeddedPreviews {
    write_preview: Option<PreviewWriterFn>,
    write_thumbnail: Option<PreviewWriterFn>,
}

/// Recompress any supported [`crate::source::FrameSource`] (still RAW, MLV
/// frame, or ProRes RAW frame) to `output` atomically.
pub fn recompress_source(
    source: &crate::source::FrameSource,
    output: &Path,
    options: &RecompressOptions,
    sequence: Option<&SequenceEncoding>,
    cancel: &AtomicBool,
) -> Result<DngReport> {
    let (pending, report) = recompress_source_pending(source, output, options, sequence, cancel)?;
    ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
    pending.finish()?;
    Ok(report)
}

/// [`recompress_source`] returning an unpublished [`PendingFile`].
pub fn recompress_source_pending(
    source: &crate::source::FrameSource,
    output: &Path,
    options: &RecompressOptions,
    sequence: Option<&SequenceEncoding>,
    cancel: &AtomicBool,
) -> Result<(PendingFile, DngReport)> {
    options.validate()?;
    ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
    if options.compression.is_jxl() {
        jxl_available().context("JPEG XL compression requires libjxl >= 0.11")?;
    }

    let input_bytes = match source.index {
        None => std::fs::metadata(&source.path)
            .map(|m| m.len())
            .unwrap_or(0),
        Some(_) => crate::source::stored_bytes(source).unwrap_or(0) as u64,
    };
    let t_dec = Instant::now();
    let (dng_input, previews) = crate::source::decode_dng_input(
        source,
        options.verify_digest,
        options.preview,
        options.thumbnail,
    )?;
    let decode = t_dec.elapsed();
    ensure!(!cancel.load(Ordering::Relaxed), "cancelled");

    write_dng_pending(
        dng_input,
        previews,
        input_bytes,
        decode,
        output,
        options,
        sequence,
        cancel,
    )
}

/// Recompress a `rawler`-supported RAW file to `output` atomically.
pub fn recompress_file(
    input: &Path,
    output: &Path,
    options: &RecompressOptions,
    sequence: Option<&SequenceEncoding>,
    cancel: &AtomicBool,
) -> Result<DngReport> {
    recompress_source(
        &crate::source::FrameSource::still(input),
        output,
        options,
        sequence,
        cancel,
    )
}

/// [`recompress_file`] returning an unpublished [`PendingFile`].
pub fn recompress_file_pending(
    input: &Path,
    output: &Path,
    options: &RecompressOptions,
    sequence: Option<&SequenceEncoding>,
    cancel: &AtomicBool,
) -> Result<(PendingFile, DngReport)> {
    recompress_source_pending(
        &crate::source::FrameSource::still(input),
        output,
        options,
        sequence,
        cancel,
    )
}

/// Quantize and write any [`DngInput`] (from `rawler`, MLV, or ProRes RAW) into
/// a [`PendingFile`].
#[allow(clippy::too_many_arguments)]
pub fn write_dng_pending(
    mut input: DngInput,
    previews: EmbeddedPreviews,
    input_bytes: u64,
    decode: Duration,
    output: &Path,
    options: &RecompressOptions,
    sequence: Option<&SequenceEncoding>,
    cancel: &AtomicBool,
) -> Result<(PendingFile, DngReport)> {
    options.validate()?;
    ensure!(!cancel.load(Ordering::Relaxed), "cancelled");

    let src_bps = input.rawimage.bps;
    validate_representation(&input.rawimage, options)?;

    // Resolve quantization (sequence-wide if supplied, else per-frame).
    let local_encoding;
    let encoding = match sequence {
        Some(seq) => seq,
        None => {
            local_encoding =
                SequenceEncoding::resolve_from_image(&input.rawimage, options.quantization)?;
            &local_encoding
        }
    };

    let t_quant = Instant::now();
    let modifies_samples = encoding.modifies_samples() || options.compression.is_lossy_jxl();

    // Stage 1 opcodes operate on stored pre-linearization codes; apply them
    // before changing bit depth / LinearizationTable or running lossy JXL.
    if modifies_samples
        && input
            .rawimage
            .opcode_list(OpcodeStage::List1)
            .is_some_and(|l| !l.is_empty())
    {
        input
            .rawimage
            .apply_opcode_list(OpcodeStage::List1)
            .context("apply OpcodeList1 before quantization")?;
    }

    encoding.apply_to_image(&mut input.rawimage)?;
    let quantize = t_quant.elapsed();

    // Re-validate stored sample bounds after quantization.
    // Newly generated XLog tables must cover all stored codes; source-preserved
    // tables may be short (clamping to the last entry per DNG spec / rawler).
    let require_full_lut = matches!(encoding.plan, ResolvedQuantization::XLog(_));
    validate_post_quantize(&input.rawimage, options.compression, require_full_lut)?;

    // Apply BaselineExposure policy.
    if let BaselineExposurePolicy::Set(ev) = options.baseline_exposure {
        let num = (ev * 1000.0).round() as i32;
        input.rawimage.baseline_exposure = Some(SRational::new(num, 1000));
    }

    ensure!(!cancel.load(Ordering::Relaxed), "cancelled");

    let t_enc = Instant::now();
    let temp = temporary_beside(output)?;
    let (dng_comp, comp_params) = options.compression.rawler_compression();

    let has_thumb = options.thumbnail && previews.write_thumbnail.is_some();

    {
        let mut writer = BufWriter::new(temp.as_file());
        let mut dng =
            DngWriter::new_with_version(&mut writer, DNG_VERSION_V1_7_1, DNG_VERSION_V1_7_1)
                .context("initialize DNG writer")?;

        // Write raw image: IFD0 directly unless a thumbnail occupies IFD0.
        let mut raw = if has_thumb {
            dng.subframe(0)
        } else {
            dng.subframe_on_root(0)
        };
        raw.raw_image(
            &input.rawimage,
            CropMode::Best,
            dng_comp,
            DngPhotometricConversion::Original,
            &comp_params,
        )
        .context("encode raw DNG image")?;
        for (tag, val) in &input.extra_raw_tags {
            raw.ifd_mut().copy(std::iter::once((tag, val)));
        }
        raw.finalize().context("finalize raw DNG IFD")?;

        if options.preview
            && let Some(write_prev) = previews.write_preview
        {
            write_prev(&mut dng)?;
        }
        if has_thumb && let Some(write_thumb) = previews.write_thumbnail {
            write_thumb(&mut dng)?;
        }

        dng.load_base_tags(&input.rawimage)
            .context("write base DNG tags")?;
        if let Some(ref meta) = input.metadata {
            dng.load_metadata(meta).context("write EXIF metadata")?;
        }

        // Always record a valid IFD0 Orientation without rotating raw samples.
        let orientation = input.rawimage.orientation.unwrap_or(Orientation::Normal);
        dng.root_ifd_mut()
            .add_tag(ExifTag::Orientation, orientation.to_u16());

        for (tag, val) in &input.extra_root_tags {
            dng.root_ifd_mut().copy(std::iter::once((tag, val)));
        }
        if modifies_samples {
            // Ensure neither DNG nor CR3 RawMetadata::unique_image_id survives
            // when raw samples were modified or lossily encoded.
            dng.root_ifd_mut().remove_tag(DngTag::RawDataUniqueID);
        } else if let Some(ref id) = input.raw_data_unique_id {
            dng.root_ifd_mut()
                .copy(std::iter::once((&(DngTag::RawDataUniqueID as u16), id)));
        }
        if input.drop_makernotes {
            dng.exif_ifd_mut().remove_tag(ExifTag::MakerNotes);
        }
        if let Some(ref xmp) = input.xmp {
            dng.xpacket(xmp).context("write XMP packet")?;
        }

        let software = Software {
            name: "vkraw".into(),
            version: env!("CARGO_PKG_VERSION").into(),
        };
        dng.root_ifd_mut()
            .add_tag(TiffCommonTag::Software, software.to_string().as_str());
        dng.root_ifd_mut().add_tag(
            ExifTag::ModifyDate,
            chrono::Local::now().format("%Y:%m:%d %H:%M:%S").to_string(),
        );

        dng.close().context("finalize DNG file")?;
        writer.flush().context("flush DNG output buffer")?;
    }
    let encode = t_enc.elapsed();
    let output_bytes = temp.as_file().metadata().map(|m| m.len()).unwrap_or(0);

    let dst_bps = input.rawimage.bps;
    let stored_bps = match options.compression {
        Compression::Lj92 { .. } => dst_bps,
        Compression::JxlLossless { .. } | Compression::JxlLossy { .. } => 16,
        Compression::Uncompressed => match input.rawimage.data {
            RawImageData::Integer(_) => 16,
            RawImageData::Float(_) => 32,
        },
    };

    let modified = options.capture_time.then_some(input.capture_time).flatten();
    let pending = PendingFile::new(temp, output, options.overwrite).modified(modified);

    let report = DngReport {
        input_bytes,
        output_bytes,
        src_bps,
        dst_bps,
        stored_bps,
        solved_toe: encoding.solved_toe(),
        decode,
        quantize,
        encode,
        warnings: input.warnings,
    };
    Ok((pending, report))
}

/// Validate decoded `RawImage` invariants before quantization and DNG writing.
fn validate_representation(rawimage: &RawImage, options: &RecompressOptions) -> Result<()> {
    ensure!(
        rawimage.width > 0 && rawimage.height > 0 && rawimage.cpp > 0,
        "invalid raw dimensions {}x{} (cpp={})",
        rawimage.width,
        rawimage.height,
        rawimage.cpp
    );
    let expected_len = rawimage
        .width
        .checked_mul(rawimage.height)
        .and_then(|n| n.checked_mul(rawimage.cpp))
        .ok_or_else(|| anyhow!("raw image sample count overflows usize"))?;
    let actual_len = match &rawimage.data {
        RawImageData::Integer(v) => v.len(),
        RawImageData::Float(v) => v.len(),
    };
    ensure!(
        actual_len == expected_len,
        "raw sample count mismatch: got {actual_len}, expected {expected_len}"
    );
    ensure!(
        rawimage.whitelevel.0.len() == rawimage.cpp,
        "white level count ({}) does not match samples per pixel ({})",
        rawimage.whitelevel.0.len(),
        rawimage.cpp
    );

    if matches!(rawimage.data, RawImageData::Float(_)) {
        ensure!(
            options.quantization.is_preserve(),
            "integer bit-depth quantization does not support floating-point DNG sources"
        );
        ensure!(
            !matches!(options.compression, Compression::Lj92 { .. }),
            "lj92 compression does not support floating-point DNG sources"
        );
        ensure!(
            !matches!(options.compression, Compression::JxlLossless { .. }),
            "lossless JXL does not preserve arbitrary 32-bit floating-point DNG sources without precision loss (use uncompressed or lossy JXL)"
        );
    }

    if options.compression.is_jxl() {
        ensure!(
            rawimage.cpp == 1 || rawimage.cpp == 3,
            "JPEG XL compression requires 1 or 3 samples per pixel, got {}",
            rawimage.cpp
        );
    }

    if let RawPhotometricInterpretation::Cfa(ref config) = rawimage.photometric {
        ensure!(
            rawimage.cpp == 1,
            "CFA image must have 1 sample per pixel, got {}",
            rawimage.cpp
        );
        ensure!(config.cfa.is_valid(), "invalid CFA pattern in source image");
    }

    Ok(())
}

fn validate_post_quantize(
    rawimage: &RawImage,
    compression: Compression,
    require_full_lut: bool,
) -> Result<()> {
    if let RawImageData::Integer(ref samples) = rawimage.data
        && matches!(
            compression,
            Compression::Lj92 { .. } | Compression::JxlLossless { .. }
        )
    {
        let min_bps = if matches!(compression, Compression::Lj92 { .. }) {
            2
        } else {
            1
        };
        ensure!(
            (min_bps..=16).contains(&rawimage.bps),
            "target codec requires bit depth in {min_bps}..=16, got {}",
            rawimage.bps
        );
        let max_allowed = ((1u32 << rawimage.bps) - 1) as u16;
        if let Some(&max_val) = samples.iter().max() {
            ensure!(
                max_val <= max_allowed,
                "stored sample {max_val} exceeds {}-bit range (max {max_allowed})",
                rawimage.bps
            );
            if let Some(ref table) = rawimage.linearization_table {
                ensure!(!table.is_empty(), "LinearizationTable is empty");
                if require_full_lut {
                    ensure!(
                        usize::from(max_val) < table.len(),
                        "stored sample {max_val} exceeds LinearizationTable length ({})",
                        table.len()
                    );
                }
            }
        }
    }
    Ok(())
}

/// One frame in a DNG recompression batch.
#[derive(Clone, Debug)]
pub struct BatchJob {
    pub source: crate::source::FrameSource,
    pub output: PathBuf,
    pub options: RecompressOptions,
    pub sequence: Option<Arc<SequenceEncoding>>,
}

/// Result of one frame in [`run_batch`].
#[derive(Clone, Debug)]
pub enum BatchOutcome {
    Succeeded(DngReport),
    Failed(String),
    Cancelled,
}

/// Totals of a [`run_batch`] run.
#[derive(Clone, Debug, Default)]
pub struct BatchSummary {
    pub succeeded: usize,
    pub failed: usize,
    pub cancelled: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub elapsed: Duration,
}

/// Execute `jobs` across bounded OS worker threads sharing `shared`'s host
/// memory budget and Rayon compute pool. Rayon threads are never blocked on
/// memory admission while nested tile encoders run.
pub fn run_batch(
    jobs: &[BatchJob],
    shared: &crate::scheduling::SharedResources,
    cancel: &Arc<AtomicBool>,
    mut on_frame: impl FnMut(usize, &BatchOutcome),
) -> BatchSummary {
    let start = Instant::now();
    let mut summary = BatchSummary::default();
    if jobs.is_empty() {
        return summary;
    }

    let workers = shared.max_inflight().min(jobs.len()).max(1);
    let next = AtomicUsize::new(0);
    let pool = shared.pool();

    let (tx, rx) = mpsc::channel::<(usize, BatchOutcome)>();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let tx = tx.clone();
            let next = &next;
            let pool = Arc::clone(&pool);
            scope.spawn(move || {
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= jobs.len() {
                        break;
                    }
                    let job = &jobs[idx];
                    if cancel.load(Ordering::Relaxed) {
                        let _ = tx.send((idx, BatchOutcome::Cancelled));
                        continue;
                    }
                    let outcome = run_one_job(job, shared, &pool, cancel);
                    let _ = tx.send((idx, outcome));
                }
            });
        }
        drop(tx);

        for (idx, outcome) in rx {
            match &outcome {
                BatchOutcome::Succeeded(r) => {
                    summary.succeeded += 1;
                    summary.input_bytes += r.input_bytes;
                    summary.output_bytes += r.output_bytes;
                }
                BatchOutcome::Failed(_) => summary.failed += 1,
                BatchOutcome::Cancelled => summary.cancelled += 1,
            }
            on_frame(idx, &outcome);
        }
    });

    summary.elapsed = start.elapsed();
    summary
}

fn probe_admission_bytes(
    source: &crate::source::FrameSource,
    compression: Compression,
) -> (usize, bool) {
    match crate::source::probe(source, crate::raw::Samples::Mosaic) {
        Ok(Some(probed)) => {
            let cpp = match probed.layout {
                crate::raw::Layout::Mosaic => 1,
                crate::raw::Layout::Rgb => 3,
            };
            (
                estimate_host_bytes(probed.size.width, probed.size.height, cpp, compression),
                false,
            )
        }
        Ok(None) | Err(_) => (16 * 1024 * 1024, true),
    }
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "internal panic".to_owned())
}

/// Shared admitted, panic-contained, unknown-size-reconciled DNG decode helper
/// used by both sequence-anchor resolution and batch frame workers.
#[allow(clippy::too_many_arguments)]
fn decode_dng_admitted(
    source: &crate::source::FrameSource,
    compression: Compression,
    verify_digest: bool,
    preview: bool,
    thumbnail: bool,
    shared: &crate::scheduling::SharedResources,
    pool: &rayon::ThreadPool,
    cancel: &Arc<AtomicBool>,
) -> Result<(
    crate::scheduling::Lease,
    DngInput,
    EmbeddedPreviews,
    u64,
    Duration,
)> {
    ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
    let (bytes, exclusive) = probe_admission_bytes(source, compression);
    let mut lease = shared.acquire_batch_host(bytes, exclusive, cancel)?;
    ensure!(!cancel.load(Ordering::Relaxed), "cancelled");

    let decoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.install(|| -> Result<(DngInput, EmbeddedPreviews, u64, Duration)> {
            let input_bytes = match source.index {
                None => std::fs::metadata(&source.path)
                    .map(|m| m.len())
                    .unwrap_or(0),
                Some(_) => crate::source::stored_bytes(source).unwrap_or(0) as u64,
            };
            let t_dec = Instant::now();
            let (dng_input, previews) =
                crate::source::decode_dng_input(source, verify_digest, preview, thumbnail)?;
            let decode = t_dec.elapsed();
            Ok((dng_input, previews, input_bytes, decode))
        })
    }));
    let (dng_input, previews, input_bytes, decode) = match decoded {
        Ok(res) => res?,
        Err(payload) => anyhow::bail!("panic during DNG decode: {}", panic_message(payload)),
    };
    ensure!(!cancel.load(Ordering::Relaxed), "cancelled");

    if exclusive {
        let actual_bytes = estimate_host_bytes(
            dng_input.rawimage.width,
            dng_input.rawimage.height,
            dng_input.rawimage.cpp,
            compression,
        );
        lease.reconcile_host(actual_bytes)?;
    }

    Ok((lease, dng_input, previews, input_bytes, decode))
}

fn run_one_job(
    job: &BatchJob,
    shared: &crate::scheduling::SharedResources,
    pool: &rayon::ThreadPool,
    cancel: &Arc<AtomicBool>,
) -> BatchOutcome {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<DngReport> {
        job.options.validate()?;
        ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        if job.options.compression.is_jxl() {
            jxl_available().context("JPEG XL compression requires libjxl >= 0.11")?;
        }

        let (_lease, dng_input, previews, input_bytes, decode) = decode_dng_admitted(
            &job.source,
            job.options.compression,
            job.options.verify_digest,
            job.options.preview,
            job.options.thumbnail,
            shared,
            pool,
            cancel,
        )?;

        pool.install(|| {
            let (pending, report) = write_dng_pending(
                dng_input,
                previews,
                input_bytes,
                decode,
                &job.output,
                &job.options,
                job.sequence.as_deref(),
                cancel,
            )?;
            ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
            pending.finish()?;
            Ok(report)
        })
    }));

    match result {
        Ok(Ok(report)) => BatchOutcome::Succeeded(report),
        Ok(Err(e)) => {
            if cancel.load(Ordering::Relaxed) {
                BatchOutcome::Cancelled
            } else {
                BatchOutcome::Failed(format!("{e:#}"))
            }
        }
        Err(payload) => BatchOutcome::Failed(format!(
            "panic while recompressing: {}",
            panic_message(payload)
        )),
    }
}
