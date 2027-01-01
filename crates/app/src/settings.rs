//! Typed processing settings shared by every front end: defaults, which
//! settings apply, validation, and the effective core configuration.
//!
//! Inactive values (a highlight method's settings while another method is
//! selected, white balance during a level-2 CFA export, ...) are retained so
//! switching back restores them, but they are omitted from [`Effective`] and
//! never cause validation errors.
use crate::{
    clip_exposure::ClipExposures,
    queue::Queue,
    registry::Registries,
    schema::format_list,
    sequence_name::{Naming, Template},
};
use serde::{Deserialize, Serialize};
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
};
use vkraw_core::color::output::Transform;
use vkraw_core::{
    color::{
        camera::{WhiteBalance, normalize_gains},
        colorspace::Colorspace,
        cube::Cube,
        curve::CurveTable,
        exposure::ClipExposure,
        gamut::Gamut,
        temperature,
    },
    develop::{CfaMode, CropMode, DevelopOptions},
    encoding::{ExrCompression, ExrSampleType, ExrSettings},
    framing::{Filter, Framing, Resize},
    image::{BayerPattern, PixelAspect},
    memory::MemoryPolicy,
    prores::{ColorTags, FrameRate, encode::Profile},
    raw::{Level, Samples},
    scheduling::ScheduleOptions,
    source::FrameSource,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Mode {
    /// Demosaiced, white-balanced RGB in the output gamut.
    #[default]
    Developed,
    /// The undemosaiced sensor mosaic at [`Settings::cfa_level`].
    Cfa,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum WhiteBalanceMode {
    /// The camera's as-shot white, resolved per frame.
    #[default]
    Camera,
    None,
    Gains,
    Kelvin,
}
impl WhiteBalanceMode {
    pub const ALL: [Self; 4] = [Self::Camera, Self::None, Self::Gains, Self::Kelvin];
    pub fn id(self) -> &'static str {
        match self {
            Self::Camera => "camera",
            Self::None => "none",
            Self::Gains => "gains",
            Self::Kelvin => "kelvin",
        }
    }
}
/// Lateral CA correction, and where its solve comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum LateralCaMode {
    #[default]
    Off,
    /// Measure every frame.
    Auto,
    /// Measure once per image sequence; its frames share the solve.
    Sequence,
    /// The solve in [`Settings::lateral_ca_model`].
    Fixed,
}
impl LateralCaMode {
    pub const ALL: [Self; 4] = [Self::Off, Self::Auto, Self::Sequence, Self::Fixed];
    pub fn id(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::Sequence => "sequence",
            Self::Fixed => "fixed",
        }
    }
    pub fn core(self) -> Option<vkraw_core::lateral_ca::Mode> {
        use vkraw_core::lateral_ca::Mode;
        match self {
            Self::Off => None,
            Self::Auto => Some(Mode::Auto),
            Self::Sequence => Some(Mode::Sequence),
            Self::Fixed => Some(Mode::Fixed),
        }
    }
}
/// The correlated colour temperatures white balance accepts, in kelvin.
pub const KELVIN: std::ops::RangeInclusive<f64> = 2000.0..=50000.0;
/// How recorded orientation is applied. A group, so later flip, flop and
/// rotate settings append without migrating saved files; an absent field
/// means its default.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "kebab-case")]
pub struct OrientationSettings {
    /// Write the image as the sensor stored it, ignoring recorded orientation.
    pub ignore_metadata: bool,
}
impl OrientationSettings {
    pub fn core(&self) -> vkraw_core::image::OrientOptions {
        vkraw_core::image::OrientOptions {
            ignore_metadata: self.ignore_metadata,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "kebab-case")]
pub struct WhiteBalanceSettings {
    pub mode: WhiteBalanceMode,
    /// RGB multipliers; normalized so green is 1 when applied.
    pub gains: [f64; 3],
    pub kelvin: f64,
    /// CIE 1960 delta uv; positive is greener. Kelvin mode only.
    pub tint: f64,
}
impl Default for WhiteBalanceSettings {
    fn default() -> Self {
        Self {
            mode: WhiteBalanceMode::Camera,
            gains: [1.; 3],
            kelvin: 5600.,
            tint: 0.,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum GamutMode {
    /// Camera native RGB.
    #[default]
    Native,
    Builtin,
    /// Eight xy chromaticities: rx ry gx gy bx by wx wy.
    Primaries,
    /// Row-major 3×3 RGB-to-XYZ matrix whose white has Y=1.
    Matrix,
}
impl GamutMode {
    pub const ALL: [Self; 4] = [Self::Native, Self::Builtin, Self::Primaries, Self::Matrix];
    pub fn id(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Builtin => "builtin",
            Self::Primaries => "primaries",
            Self::Matrix => "matrix",
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "kebab-case")]
pub struct GamutSettings {
    pub mode: GamutMode,
    pub builtin: String,
    pub primaries: [f64; 8],
    pub matrix: [f64; 9],
}
impl Default for GamutSettings {
    fn default() -> Self {
        Self {
            mode: GamutMode::Native,
            builtin: Gamut::BUILTIN_NAMES[0].into(),
            // Rec.709 primaries, D65 white: a valid starting point to edit.
            primaries: [0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290],
            matrix: [
                0.4124, 0.3576, 0.1805, 0.2126, 0.7152, 0.0722, 0.0193, 0.1192, 0.9505,
            ],
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Crop {
    /// Every decoded pixel.
    Full,
    #[default]
    Active,
    /// The camera's suggested crop.
    Default,
}
impl Crop {
    pub const ALL: [Self; 3] = [Self::Full, Self::Active, Self::Default];
    pub fn core(self) -> CropMode {
        match self {
            Self::Full => CropMode::Full,
            Self::Active => CropMode::ActiveArea,
            Self::Default => CropMode::Default,
        }
    }
    pub fn id(self) -> &'static str {
        self.core().name()
    }
}
/// Whether a clip's decoder downscales: full size, or one of its reduced
/// decodes ([`Level`]), whose size depends on the clip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum DecoderDownscale {
    /// Full size: vkraw demosaics a clip that has its mosaic.
    #[default]
    #[serde(rename = "full")]
    Full,
    #[serde(rename = "1")]
    Level1,
    #[serde(rename = "2")]
    Level2,
    #[serde(rename = "3")]
    Level3,
}
impl DecoderDownscale {
    pub const ALL: [Self; 4] = [Self::Full, Self::Level1, Self::Level2, Self::Level3];
    /// The decoder level, if any.
    pub fn level(self) -> Option<Level> {
        match self {
            Self::Full => None,
            Self::Level1 => Some(Level::One),
            Self::Level2 => Some(Level::Two),
            Self::Level3 => Some(Level::Three),
        }
    }
    /// What a clip is asked to decode.
    pub fn samples(self) -> Samples {
        self.level().map_or(Samples::Mosaic, Samples::Downscaled)
    }
    pub fn id(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Level1 => "1",
            Self::Level2 => "2",
            Self::Level3 => "3",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Full => "Full",
            Self::Level1 => "Level 1",
            Self::Level2 => "Level 2",
            Self::Level3 => "Level 3",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum SampleType {
    #[default]
    Half,
    Float,
}
impl SampleType {
    pub const ALL: [Self; 2] = [Self::Half, Self::Float];
    pub fn core(self) -> ExrSampleType {
        match self {
            Self::Half => ExrSampleType::Half,
            Self::Float => ExrSampleType::Float,
        }
    }
    pub fn id(self) -> &'static str {
        self.core().name()
    }
}
/// The export file format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Format {
    /// One scene-linear EXR per frame.
    #[default]
    Exr,
    /// One ProRes QuickTime movie per image sequence.
    #[serde(rename = "prores")]
    ProRes,
    /// One display-referred 8-bit JPEG per frame.
    Jpeg,
    /// One recompressed DNG per frame (raw sensor data).
    Dng,
}
impl Format {
    pub const ALL: [Self; 4] = [Self::Exr, Self::ProRes, Self::Jpeg, Self::Dng];
    pub fn id(self) -> &'static str {
        match self {
            Self::Exr => "exr",
            Self::ProRes => "prores",
            Self::Jpeg => "jpeg",
            Self::Dng => "dng",
        }
    }
    /// The extension of its files, without the dot.
    pub fn extension(self) -> &'static str {
        match self {
            Self::Exr => "exr",
            Self::ProRes => "mov",
            Self::Jpeg => "jpg",
            Self::Dng => "dng",
        }
    }
    /// Whether the format holds display-referred code values, made by the
    /// [`DisplaySettings`] colorspace and LUT, rather than scene-linear RGB.
    pub fn display_referred(self) -> bool {
        match self {
            Self::Exr | Self::Dng => false,
            Self::ProRes | Self::Jpeg => true,
        }
    }
}
/// DNG recompression codec.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum DngCodec {
    #[default]
    Lj92,
    Jxl,
    Uncompressed,
}
impl DngCodec {
    pub const ALL: [Self; 3] = [Self::Lj92, Self::Jxl, Self::Uncompressed];
    pub fn id(self) -> &'static str {
        match self {
            Self::Lj92 => "lj92",
            Self::Jxl => "jxl",
            Self::Uncompressed => "uncompressed",
        }
    }
}
/// Target bit depth for DNG recompression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum DngBitDepth {
    #[default]
    #[serde(rename = "source")]
    Source,
    #[serde(rename = "16")]
    Bits16,
    #[serde(rename = "14")]
    Bits14,
    #[serde(rename = "12")]
    Bits12,
    #[serde(rename = "10")]
    Bits10,
}
impl DngBitDepth {
    pub const ALL: [Self; 5] = [
        Self::Source,
        Self::Bits16,
        Self::Bits14,
        Self::Bits12,
        Self::Bits10,
    ];
    pub fn id(self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::Bits16 => "16",
            Self::Bits14 => "14",
            Self::Bits12 => "12",
            Self::Bits10 => "10",
        }
    }
    pub fn bits(self) -> Option<u8> {
        match self {
            Self::Source => None,
            Self::Bits16 => Some(16),
            Self::Bits14 => Some(14),
            Self::Bits12 => Some(12),
            Self::Bits10 => Some(10),
        }
    }
}
/// Linearization table mode for DNG recompression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum DngLinearization {
    /// Shadow-preserving XLog when reducing bit depth; linear when the range fits.
    #[default]
    Log,
    /// Linear samples with no LinearizationTable.
    Linear,
    /// Keep the source file's LinearizationTable (if any) and raw codes verbatim.
    Source,
}
impl DngLinearization {
    pub const ALL: [Self; 3] = [Self::Log, Self::Linear, Self::Source];
    pub fn id(self) -> &'static str {
        match self {
            Self::Log => "log",
            Self::Linear => "linear",
            Self::Source => "source",
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "kebab-case")]
pub struct DngSettings {
    pub compression: DngCodec,
    pub bit_depth: DngBitDepth,
    pub linearization: DngLinearization,
    pub lj92_predictor: u8,
    pub jxl_distance: f32,
    pub jxl_effort: u8,
    pub jxl_decode_speed: u8,
    pub baseline_exposure: bool,
    pub preserve_names: bool,
    pub copy_sidecars: bool,
    pub thumbnail: bool,
    pub preview: bool,
}
impl Default for DngSettings {
    fn default() -> Self {
        Self {
            compression: DngCodec::Lj92,
            bit_depth: DngBitDepth::Source,
            linearization: DngLinearization::Log,
            lj92_predictor: 7,
            jxl_distance: 0.0,
            jxl_effort: 3,
            jxl_decode_speed: 4,
            baseline_exposure: true,
            preserve_names: false,
            copy_sidecars: true,
            thumbnail: false,
            preview: false,
        }
    }
}
/// A resolved DNG recompression export: one DNG per frame.
#[derive(Clone, Debug)]
pub struct DngExportOptions {
    pub options: vkraw_core::dng::RecompressOptions,
    pub write_baseline_exposure: bool,
    pub preserve_names: bool,
    pub copy_sidecars: bool,
}
/// The display a LUT's output is encoded for: only the movie's colour tags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum LutOutput {
    #[default]
    Rec709,
    Srgb,
    DisplayP3,
    Rec2100Pq,
    Rec2100Hlg,
    Unspecified,
}
impl LutOutput {
    pub const ALL: [Self; 6] = [
        Self::Rec709,
        Self::Srgb,
        Self::DisplayP3,
        Self::Rec2100Pq,
        Self::Rec2100Hlg,
        Self::Unspecified,
    ];
    pub fn id(self) -> &'static str {
        match self {
            Self::Rec709 => "rec709",
            Self::Srgb => "srgb",
            Self::DisplayP3 => "display-p3",
            Self::Rec2100Pq => "rec2100-pq",
            Self::Rec2100Hlg => "rec2100-hlg",
            Self::Unspecified => "unspecified",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Rec709 => "Rec.709 (BT.1886)",
            Self::Srgb => "sRGB",
            Self::DisplayP3 => "Display P3",
            Self::Rec2100Pq => "Rec.2100 PQ",
            Self::Rec2100Hlg => "Rec.2100 HLG",
            Self::Unspecified => "Unspecified",
        }
    }
    /// ITU-T H.273 primaries, transfer and matrix. Rec.2100 uses the BT.2020 matrix,
    /// so the movie is coded with it too.
    pub fn tags(self) -> ColorTags {
        let (primaries, transfer, matrix) = match self {
            Self::Rec709 => (1, 1, 1),
            Self::Srgb => (1, 13, 1),
            Self::DisplayP3 => (12, 13, 1),
            Self::Rec2100Pq => (9, 16, 9),
            Self::Rec2100Hlg => (9, 18, 9),
            Self::Unspecified => return ColorTags::UNSPECIFIED,
        };
        ColorTags {
            primaries,
            transfer,
            matrix,
        }
    }
}
/// How every display-referred format turns developed scene-linear RGB into
/// code values: a camera log encoding, or a 3D LUT with its own shaper
/// colorspace when baked. vkraw adds no display transform of its own.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "kebab-case")]
pub struct DisplaySettings {
    /// A [`Colorspace`] id: the output's gamut and log curve when not baking a LUT.
    pub colorspace: String,
    /// A 3D `.cube` LUT for viewer preview and optional display-referred baking.
    #[serde(with = "crate::persist::optional_path")]
    pub lut: Option<PathBuf>,
    /// A [`Colorspace`] id: the gamut and log curve the LUT expects as input,
    /// independent of the EXR output gamut and display-referred log colorspace.
    pub lut_shaper: String,
    /// Bake the loaded LUT into display-referred exports (ProRes / JPEG).
    pub apply_lut: bool,
    /// The display the LUT encodes for: a movie's colour tags.
    pub lut_output: LutOutput,
}
impl Default for DisplaySettings {
    fn default() -> Self {
        Self {
            colorspace: "egamut2-tlog".into(),
            lut: None,
            lut_shaper: "egamut2-tlog".into(),
            apply_lut: false,
            lut_output: LutOutput::default(),
        }
    }
}
/// Whether output is cropped to a display aspect ratio.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum CropAspectMode {
    #[default]
    Off,
    /// [`FramingSettings::crop_aspect_ratio`], centred.
    Custom,
}
impl CropAspectMode {
    pub const ALL: [Self; 2] = [Self::Off, Self::Custom];
    pub fn id(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Custom => "custom",
        }
    }
}
/// How the output size is chosen ([`Resize`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum ResizeMode {
    #[default]
    Native,
    /// [`FramingSettings::resize_scale`].
    Scale,
    /// [`FramingSettings::resize_long_edge`].
    LongEdge,
}
impl ResizeMode {
    pub const ALL: [Self; 3] = [Self::Native, Self::Scale, Self::LongEdge];
    pub fn id(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Scale => "scale",
            Self::LongEdge => "long-edge",
        }
    }
}
/// Which active resize mode is selected when Resize is enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum ResizeMethod {
    #[default]
    Scale,
    LongEdge,
}
impl ResizeMethod {
    pub const ALL: [Self; 2] = [Self::Scale, Self::LongEdge];
    pub fn id(self) -> &'static str {
        match self {
            Self::Scale => "scale",
            Self::LongEdge => "long-edge",
        }
    }
    pub fn mode(self) -> ResizeMode {
        match self {
            Self::Scale => ResizeMode::Scale,
            Self::LongEdge => ResizeMode::LongEdge,
        }
    }
}
/// Output crop and size, for every format ([`Framing`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "kebab-case")]
pub struct FramingSettings {
    pub crop_aspect: CropAspectMode,
    /// Displayed width over height.
    pub crop_aspect_ratio: f64,
    pub square_pixels: bool,
    pub resize: ResizeMode,
    pub resize_method: ResizeMethod,
    pub resize_scale: f64,
    pub resize_long_edge: u64,
    /// A [`Filter`] name.
    pub resize_filter: String,
}
impl Default for FramingSettings {
    fn default() -> Self {
        Self {
            crop_aspect: CropAspectMode::Off,
            crop_aspect_ratio: 2.39,
            square_pixels: false,
            resize: ResizeMode::Native,
            resize_method: ResizeMethod::Scale,
            resize_scale: 0.5,
            resize_long_edge: 1920,
            resize_filter: Filter::default().name().into(),
        }
    }
}
impl FramingSettings {
    /// Whether frames are resampled, so the filter applies.
    pub fn resamples(&self) -> bool {
        self.square_pixels || self.resize != ResizeMode::Native
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "kebab-case")]
pub struct ProResSettings {
    pub profile: String,
}
impl Default for ProResSettings {
    fn default() -> Self {
        Self {
            profile: Profile::default().name().into(),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "kebab-case")]
pub struct JpegSettings {
    /// 1–100.
    pub quality: u8,
    /// A [`vkraw_core::jpeg::Subsampling`] name.
    pub subsampling: String,
    pub progressive: bool,
    pub optimize_huffman: bool,
}
impl Default for JpegSettings {
    fn default() -> Self {
        let core = vkraw_core::jpeg::Settings::default();
        Self {
            quality: core.quality,
            subsampling: core.subsampling.name().into(),
            progressive: core.progressive,
            optimize_huffman: core.optimize_huffman,
        }
    }
}
/// A resolved display-referred conversion.
#[derive(Clone, Debug)]
pub struct DisplayOptions {
    pub colorspace: &'static Colorspace,
    pub lut: Option<PathBuf>,
}
impl DisplayOptions {
    /// The per-pixel transform; reads the LUT file.
    pub fn transform(&self) -> anyhow::Result<Transform> {
        Ok(Transform {
            curve: CurveTable::new(self.colorspace.curve),
            cube: self.lut.as_deref().map(Cube::read).transpose()?,
        })
    }
}
/// A resolved JPEG export: one file per frame.
#[derive(Clone, Debug)]
pub struct JpegOptions {
    pub settings: vkraw_core::jpeg::Settings,
    pub display: DisplayOptions,
}
/// A resolved movie export.
#[derive(Clone, Debug)]
pub struct MovieOptions {
    /// The movie's settings, with the rate of clips that record none.
    pub settings: vkraw_core::prores::encode::Settings,
    /// Whether a clip's movie keeps the rate the clip records.
    pub use_clip_rate: bool,
    pub display: DisplayOptions,
}
impl MovieOptions {
    /// The rate of a movie whose clip records `recorded`, if any.
    pub fn rate_of(&self, recorded: Option<FrameRate>) -> FrameRate {
        match recorded {
            Some(rate) if self.use_clip_rate => rate,
            _ => self.settings.rate,
        }
    }
}
/// Whether `path` names a `.cube` file, ignoring case.
pub fn is_cube(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("cube"))
}
/// Where the exposure of a clip with none of its own comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum ClipExposureMode {
    /// What the source records, none when it records none.
    #[default]
    Metadata,
    /// No exposure change: output stays sensor-referred.
    Off,
    /// [`Settings::clip_exposure_ev`].
    Custom,
}
impl ClipExposureMode {
    pub const ALL: [Self; 3] = [Self::Metadata, Self::Off, Self::Custom];
    pub fn id(self) -> &'static str {
        match self {
            Self::Metadata => "metadata",
            Self::Off => "off",
            Self::Custom => "custom",
        }
    }
}
/// How the output's pixel aspect ratio is chosen ([`PixelAspect`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum PixelAspectMode {
    /// The source's recorded ratio, 1 when it records none.
    #[default]
    Auto,
    /// [`Settings::pixel_aspect_ratio`].
    Custom,
}
impl PixelAspectMode {
    pub const ALL: [Self; 2] = [Self::Auto, Self::Custom];
    pub fn id(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Custom => "custom",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Existing {
    /// Keep existing EXRs and skip their inputs.
    #[default]
    Skip,
    Replace,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum BackendChoice {
    /// GPU when available, otherwise CPU.
    #[default]
    Auto,
    Cpu,
    Gpu,
}
impl BackendChoice {
    pub const ALL: [Self; 3] = [Self::Auto, Self::Cpu, Self::Gpu];
    pub fn id(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum GpuMemory {
    /// The backend's own device policy.
    #[default]
    Default,
    /// Size automatically from device telemetry (VRAM on NVIDIA, RAM on Metal unified memory).
    Auto,
    Fixed(u64),
}

/// Every user-facing processing, export and performance choice. Output
/// destinations are session state, not part of a preset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "kebab-case")]
pub struct Settings {
    /// Repair isolated hot and cold photosites before highlight analysis.
    pub hot_pixels: bool,
    /// Square-root sensor difference before a photosite is repaired.
    pub hot_pixel_threshold: f32,
    pub hot_pixel_color_difference: bool,
    /// Correct lateral chromatic aberration, and how its solve is found.
    pub lateral_ca: LateralCaMode,
    /// The solve [`LateralCaMode::Fixed`] applies: ten numbers, red's
    /// `k0 k1 k2 tx ty` then blue's, as a render's metadata reports them.
    pub lateral_ca_model: Vec<f64>,
    /// Correct axial chromatic aberration (purple/green edge halos).
    pub axial_ca: bool,
    /// Widest fringe half-width in pixels.
    pub axial_ca_radius: f32,
    /// Axial CA pass id: transfer, spill or both.
    pub axial_ca_mode: String,
    /// Correct a channel only where it is softer than green.
    pub axial_ca_sharp_gate: bool,
    pub mode: Mode,
    /// CFA export level 1–4, retained while developing.
    pub cfa_level: u8,
    /// Decode clips at full size or at one of their decoder's levels.
    pub decoder_downscale: DecoderDownscale,
    pub algorithm: String,
    /// Algorithm id → setting id → value. Missing entries use the default.
    pub algorithm_settings: BTreeMap<String, BTreeMap<String, f64>>,
    /// The lowpass/sharpen post-filter after interpolation.
    pub lowpass: bool,
    /// The post-filter's sharpen gain, 0..1.
    pub sharpen: f64,
    pub demosaic_transfer: String,
    pub highlight: String,
    /// Method id → setting id → value. Missing entries use the default.
    pub highlight_settings: BTreeMap<String, BTreeMap<String, f64>>,
    pub white_balance: WhiteBalanceSettings,
    /// The exposure of a clip that has none of its own.
    pub clip_exposure: ClipExposureMode,
    /// The stops [`ClipExposureMode::Custom`] applies.
    pub clip_exposure_ev: f64,
    pub gamut: GamutSettings,
    pub crop: Crop,
    pub orientation: OrientationSettings,
    /// Bayer layout name (RGGB, GRBG, GBRG, BGGR); None keeps the source's.
    pub cfa_layout: Option<String>,
    pub cfa_clip_normalize: bool,
    pub sample_type: SampleType,
    pub compression: String,
    pub dwa_level: f32,
    pub lj2k_quality: f32,
    pub format: Format,
    /// The colorspace and LUT of display-referred formats.
    pub display: DisplaySettings,
    pub prores: ProResSettings,
    pub jpeg: JpegSettings,
    pub dng: DngSettings,
    /// Output crop and size, for every developed format.
    pub framing: FramingSettings,
    /// Output name template for image-sequence frames; see
    /// [`crate::sequence_name`].
    pub sequence_name: String,
    /// Frames per second of playback and of movies made from image files;
    /// NTSC rates such as 23.976 are stored as N·1000/1001.
    pub fps: f64,
    /// Play a clip, and write its movie, at the rate the clip records, when
    /// it records one; otherwise at [`Self::fps`].
    pub use_clip_fps: bool,
    /// First output frame number (default 1001); None (`auto`) keeps file
    /// sequences' own numbers and starts clips at 1001.
    #[serde(with = "start_frame_serde")]
    pub start_frame: Option<u64>,
    /// Where the declared pixel aspect ratio comes from.
    pub pixel_aspect: PixelAspectMode,
    /// The ratio [`PixelAspectMode::Custom`] declares: displayed width over
    /// height of a stored pixel, in the sensor's orientation.
    pub pixel_aspect_ratio: f64,
    pub existing: Existing,
    /// Give each output file the capture time its source records, as its
    /// modification time. Sources that record none keep the write time.
    pub capture_time: bool,
    pub backend: BackendChoice,
    /// Most frames in flight.
    pub parallel: usize,
    /// None uses every logical CPU.
    pub threads: Option<usize>,
    /// Host budget in bytes; None keeps 20% of available memory free.
    pub memory_limit: Option<u64>,
    pub gpu_memory_limit: GpuMemory,
    /// Concurrent EXR blocks; None chooses from workers and budget.
    pub encoder_blocks: Option<usize>,
}
impl Default for Settings {
    fn default() -> Self {
        let develop = DevelopOptions::default();
        let schedule = ScheduleOptions::default();
        Self {
            hot_pixels: develop.hot_pixels.is_some(),
            hot_pixel_threshold: vkraw_core::hot_pixels::Settings::default().threshold,
            hot_pixel_color_difference: true,
            lateral_ca: LateralCaMode::default(),
            lateral_ca_model: vec![0.; 10],
            axial_ca: develop.axial_ca.is_some(),
            axial_ca_radius: vkraw_core::axial_ca::Settings::default().radius,
            axial_ca_mode: vkraw_core::axial_ca::Settings::default().mode.id().into(),
            axial_ca_sharp_gate: vkraw_core::axial_ca::Settings::default().sharp_gate,
            mode: Mode::Developed,
            cfa_level: CfaMode::Normalized.number(),
            decoder_downscale: DecoderDownscale::Full,
            algorithm: develop.algorithm.name().into(),
            algorithm_settings: BTreeMap::new(),
            lowpass: develop.algorithm.post_filter().is_some(),
            sharpen: vkraw_core::backend::widen(
                develop
                    .algorithm
                    .post_filter()
                    .unwrap_or(vkraw_core::postfilter::PostFilter::DEFAULT)
                    .sharpen,
            ),
            demosaic_transfer: develop.demosaic_transfer.name().into(),
            highlight: develop.highlight.name().into(),
            highlight_settings: BTreeMap::new(),
            white_balance: WhiteBalanceSettings::default(),
            clip_exposure: ClipExposureMode::Metadata,
            clip_exposure_ev: 0.,
            gamut: GamutSettings::default(),
            crop: Crop::Active,
            orientation: OrientationSettings::default(),
            cfa_layout: None,
            cfa_clip_normalize: false,
            sample_type: SampleType::Half,
            // The command line's default; the low-level core default is DWAA.
            compression: ExrCompression::Zips.name().into(),
            dwa_level: ExrSettings::default().dwa_level,
            lj2k_quality: ExrSettings::default().lj2k_quality,
            format: Format::Exr,
            display: DisplaySettings::default(),
            prores: ProResSettings::default(),
            jpeg: JpegSettings::default(),
            dng: DngSettings::default(),
            framing: FramingSettings::default(),
            sequence_name: crate::sequence_name::DEFAULT.into(),
            fps: 24.,
            use_clip_fps: true,
            start_frame: Some(crate::sequence_name::CLIP_START),
            pixel_aspect: PixelAspectMode::Auto,
            pixel_aspect_ratio: 1.,
            existing: Existing::Skip,
            capture_time: true,
            backend: BackendChoice::Auto,
            parallel: schedule.max_inflight,
            threads: None,
            memory_limit: None,
            gpu_memory_limit: GpuMemory::Default,
            encoder_blocks: None,
        }
    }
}

/// A validation problem attributed to one setting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Issue {
    /// Descriptor id ([`crate::schema`]).
    pub field: String,
    pub message: String,
}
impl std::fmt::Display for Issue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// Requested compute backend; the actual one is reported after construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendRequest {
    pub choice: BackendChoice,
    pub gpu_memory: Option<MemoryPolicy>,
}

/// The resolved configuration a run or preview uses. Only applicable
/// settings contribute; inactive retained values are absent.
#[derive(Clone)]
pub struct Effective {
    pub develop: DevelopOptions,
    pub exr: ExrSettings,
    /// Set for ProRes output: each sequence becomes one movie.
    pub movie: Option<MovieOptions>,
    /// Set for JPEG output.
    pub jpeg: Option<JpegOptions>,
    /// Set for DNG recompression output.
    pub dng: Option<DngExportOptions>,
    /// How EXR sequence frames are named.
    pub naming: Naming,
    pub memory_policy: MemoryPolicy,
    pub max_inflight: usize,
    pub threads: usize,
    pub backend: BackendRequest,
    /// Applicable processing settings as `(id, value)`, in schema order.
    pub processing: Vec<(String, String)>,
    /// Applicable export (encoder and existing-file) settings.
    pub export: Vec<(String, String)>,
}
impl Effective {
    /// The colorspace and LUT of display-referred output; None for
    /// scene-linear output.
    pub fn display(&self) -> Option<&DisplayOptions> {
        (self.movie.as_ref().map(|m| &m.display)).or(self.jpeg.as_ref().map(|j| &j.display))
    }
    /// Changes when previewed pixels can change.
    pub fn processing_key(&self) -> u64 {
        key(&self.processing)
    }
    pub fn export_key(&self) -> u64 {
        key(&self.export)
    }
    /// These settings with the exposures chosen for individual clips. They
    /// are part of the processing key, as a develop stage setting, and do
    /// not apply to CFA exports, which stay sensor-referred.
    pub fn with_clip_exposures(mut self, exposures: &ClipExposures, queue: &Queue) -> Self {
        if self.develop.cfa.is_none() && !exposures.is_empty() {
            self.develop.clip_exposure_overrides = exposures.develop(queue);
            self.processing
                .push(("clip-exposure-clips".into(), exposures.describe()));
        }
        self
    }
    /// Scheduler options; the automatic host limit is measured now.
    pub fn schedule(&self, cancellation: Arc<AtomicBool>) -> ScheduleOptions {
        ScheduleOptions {
            memory_limit: self.memory_policy.host_limit(),
            memory_policy: self.memory_policy,
            max_inflight: self.max_inflight,
            threads: self.threads,
            fail_fast: false,
            cancellation,
        }
    }
    /// The develop options for an export of `sequences`. Sequence mode needs
    /// the export's whole set of frames to know which share a solve, so a
    /// resolved setting alone measures every frame.
    pub fn export_develop(
        &self,
        sequences: impl IntoIterator<Item = impl IntoIterator<Item = FrameSource>>,
    ) -> Cow<'_, DevelopOptions> {
        self.sequence_develop(|| sequence_lateral_ca(sequences))
    }
    /// The develop options with the lateral CA source `source` makes, under
    /// sequence mode alone: other modes have their source already.
    pub fn sequence_develop(
        &self,
        source: impl FnOnce() -> vkraw_core::lateral_ca::Source,
    ) -> Cow<'_, DevelopOptions> {
        match self.develop.lateral_ca {
            Some(s) if s.mode == vkraw_core::lateral_ca::Mode::Sequence => {
                let mut develop = self.develop.clone();
                develop.lateral_ca_source = source();
                Cow::Owned(develop)
            }
            _ => Cow::Borrowed(&self.develop),
        }
    }
}
/// A lateral CA source under which each of `sequences` shares one solve and
/// a frame outside all of them is measured alone.
pub fn sequence_lateral_ca(
    sequences: impl IntoIterator<Item = impl IntoIterator<Item = FrameSource>>,
) -> vkraw_core::lateral_ca::Source {
    let mut keys = HashMap::new();
    for (key, frames) in sequences.into_iter().enumerate() {
        for frame in frames {
            keys.insert(frame, key as u64);
        }
    }
    vkraw_core::lateral_ca::Source::Keyed(Arc::new(vkraw_core::lateral_ca::Keyed::new(
        move |input| keys.get(input).copied(),
    )))
}
fn key(values: &[(String, String)]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    values.hash(&mut hasher);
    hasher.finish()
}

/// Why a setting does not currently apply.
pub type Inactive = Option<&'static str>;

impl Settings {
    pub fn cfa(&self) -> Option<CfaMode> {
        (self.mode == Mode::Cfa).then(|| CfaMode::from_number(self.cfa_level))?
    }
    fn developed(&self) -> bool {
        self.mode == Mode::Developed
    }
    /// Whether the clip exposure contributes: developed output only, as CFA
    /// exports stay sensor-referred.
    pub fn clip_exposure_applies(&self) -> bool {
        self.developed()
    }
    /// Whether white balance contributes to the result.
    pub fn white_balance_applies(&self) -> bool {
        self.developed() || self.cfa().is_some_and(|m| m >= CfaMode::WhiteBalanced)
    }
    /// ProRes movies are made from developed output; CFA export writes EXR.
    pub fn movie(&self) -> bool {
        self.format == Format::ProRes && self.developed()
    }
    /// Whether queued file sequences are shown outside their source folder,
    /// where their outputs go: a movie takes the folder's place, and so do
    /// frames named without a folder of their own.
    pub fn lift_sequences(&self) -> bool {
        if self.dng() && self.dng.preserve_names {
            return false;
        }
        self.movie() || Template::parse(&self.sequence_name).is_ok_and(|t| !t.has_folder())
    }
    /// JPEG files are made from developed output.
    pub fn jpeg(&self) -> bool {
        self.format == Format::Jpeg && self.developed()
    }
    /// DNG recompression writes raw sensor data; mutually exclusive with CFA.
    pub fn dng(&self) -> bool {
        self.format == Format::Dng && self.developed()
    }
    /// Whether the output is display-referred, through the colorspace or
    /// baked LUT of [`Self::display`]: developed output in such a format.
    pub fn display_referred(&self) -> bool {
        self.format.display_referred() && self.developed()
    }
    /// Whether display-referred output bakes the loaded LUT using its shaper
    /// colorspace rather than writing the format's log colorspace.
    pub fn lut_baked(&self) -> bool {
        self.display_referred() && self.display.apply_lut && self.display.lut.is_some()
    }
    /// The pixel aspect ratio setting, as the viewer and the EXR apply it.
    pub fn pixel_aspect(&self) -> PixelAspect {
        match self.pixel_aspect {
            PixelAspectMode::Auto => PixelAspect::Auto,
            PixelAspectMode::Custom => PixelAspect::Custom(self.pixel_aspect_ratio),
        }
    }
    pub fn gamut_applies(&self) -> bool {
        self.developed() || self.cfa() == Some(CfaMode::Gamut)
    }
    /// The stored value of an algorithm setting, or its default.
    pub fn algorithm_value(&self, algorithm: &str, setting: &vkraw_core::backend::Setting) -> f64 {
        self.algorithm_settings
            .get(algorithm)
            .and_then(|values| values.get(setting.id))
            .copied()
            .unwrap_or(setting.default)
    }
    pub fn set_algorithm_value(&mut self, algorithm: &str, setting: &str, value: f64) {
        self.algorithm_settings
            .entry(algorithm.into())
            .or_default()
            .insert(setting.into(), value);
    }
    /// The stored value of a method setting, or its default.
    pub fn highlight_value(&self, method: &str, setting: &vkraw_core::backend::Setting) -> f64 {
        self.highlight_settings
            .get(method)
            .and_then(|values| values.get(setting.id))
            .copied()
            .unwrap_or(setting.default)
    }
    pub fn set_highlight_value(&mut self, method: &str, setting: &str, value: f64) {
        self.highlight_settings
            .entry(method.into())
            .or_default()
            .insert(setting.into(), value);
    }

    /// Resolve every applicable setting, reporting all problems at once.
    pub fn resolve(&self, registries: &Registries) -> Result<Effective, Vec<Issue>> {
        let mut issues = Vec::new();
        let mut issue = |field: &str, message: String| {
            issues.push(Issue {
                field: field.into(),
                message,
            })
        };
        let mut processing: Vec<(String, String)> = Vec::new();
        let mut record = |id: &str, value: String| processing.push((id.into(), value));
        let defaults = DevelopOptions::default();
        let cfa = self.cfa();
        if self.mode == Mode::Cfa && cfa.is_none() {
            issue("cfa-level", "CFA level must be 1, 2, 3 or 4".into());
        }
        if self.mode == Mode::Cfa && self.format == Format::Dng {
            issue(
                "format",
                "DNG format cannot be combined with CFA export".into(),
            );
        }
        record(
            "mode",
            match cfa {
                Some(mode) => format!("cfa-{}", mode.number()),
                None => "developed".into(),
            },
        );
        let mut hot_pixels = None;
        if self.hot_pixels && cfa != Some(CfaMode::Raw) {
            let settings = vkraw_core::hot_pixels::Settings {
                threshold: self.hot_pixel_threshold,
                color_difference: self.hot_pixel_color_difference,
            };
            match settings.validate() {
                Ok(()) => hot_pixels = Some(settings),
                Err(e) => issue("hot-pixel-threshold", format!("{e:#}")),
            }
            record(
                "hot-pixel-color-difference",
                self.hot_pixel_color_difference.to_string(),
            );
            record(
                "hot-pixels",
                vkraw_core::backend::widen(self.hot_pixel_threshold).to_string(),
            );
        }
        let lateral_ca = match self.lateral_ca.core() {
            Some(mode) if cfa != Some(CfaMode::Raw) => {
                let s = vkraw_core::lateral_ca::Settings {
                    mode,
                    ..Default::default()
                };
                record("lateral-ca", s.describe());
                Some(s)
            }
            _ => None,
        };
        // Sequence mode shares solves through the export's own source
        // (`Effective::export_develop`).
        let lateral_ca_source = match (lateral_ca, self.lateral_ca) {
            (Some(_), LateralCaMode::Fixed) => {
                match vkraw_core::lateral_ca::Solve::from_numbers(&self.lateral_ca_model) {
                    Ok(solve) => {
                        record("lateral-ca-model", solve.to_string());
                        vkraw_core::lateral_ca::Source::Fixed(solve)
                    }
                    Err(e) => {
                        issue("lateral-ca-model", format!("{e:#}"));
                        vkraw_core::lateral_ca::Source::Measure
                    }
                }
            }
            _ => vkraw_core::lateral_ca::Source::Measure,
        };
        let mut axial_ca = None;
        if self.axial_ca && cfa != Some(CfaMode::Raw) {
            match vkraw_core::axial_ca::Mode::from_id(&self.axial_ca_mode) {
                Some(mode) => {
                    let settings = vkraw_core::axial_ca::Settings {
                        radius: self.axial_ca_radius,
                        mode,
                        sharp_gate: self.axial_ca_sharp_gate,
                    };
                    match settings.validate() {
                        Ok(()) => axial_ca = Some(settings),
                        Err(e) => issue("axial-ca-radius", format!("{e:#}")),
                    }
                    record("axial-ca", settings.describe());
                }
                None => issue(
                    "axial-ca-mode",
                    format!("unknown axial CA mode {:?}", self.axial_ca_mode),
                ),
            }
        }
        let mut algorithm = defaults.algorithm;
        let mut demosaic_transfer = defaults.demosaic_transfer;
        let mut highlight = defaults.highlight.clone();
        let mut samples = Samples::Mosaic;
        if self.developed() {
            // Every value, `full` too, so a change always changes the keys.
            record("decoder-downscale", self.decoder_downscale.id().into());
            samples = self.decoder_downscale.samples();
            match registries.algorithm(&self.algorithm) {
                Some(found) => {
                    let mut values = Vec::new();
                    let mut valid = true;
                    for setting in found.settings() {
                        let value = self.algorithm_value(&self.algorithm, setting);
                        let id = format!("algorithm.{}.{}", self.algorithm, setting.id);
                        if let Err(e) = setting.check(value) {
                            issue(&id, format!("{e:#}"));
                            valid = false;
                        }
                        record(&id, value.to_string());
                        values.push(value);
                    }
                    if valid {
                        match vkraw_core::algorithms::configure(found, &values) {
                            Ok(configured) => algorithm = configured,
                            Err(e) => issue("algorithm", format!("{e:#}")),
                        }
                    }
                    // The post-filter follows every algorithm.
                    record("lowpass", self.lowpass.to_string());
                    if self.lowpass {
                        match vkraw_core::postfilter::PostFilter::new(self.sharpen as f32) {
                            Ok(filter) => {
                                record("sharpen", self.sharpen.to_string());
                                algorithm =
                                    vkraw_core::postfilter::Filtered::wrap(algorithm, filter);
                            }
                            Err(e) => issue("sharpen", format!("{e:#}")),
                        }
                    }
                }
                None => issue(
                    "algorithm",
                    format!("unknown demosaic algorithm: {}", self.algorithm),
                ),
            }
            record("algorithm", self.algorithm.clone());
            match registries.transfer(&self.demosaic_transfer) {
                Some(found) => demosaic_transfer = found,
                None => issue(
                    "demosaic-transfer",
                    format!("unknown demosaic transfer: {}", self.demosaic_transfer),
                ),
            }
            record("demosaic-transfer", self.demosaic_transfer.clone());
            match registries.highlight(&self.highlight) {
                Some(method) => {
                    record("highlight", self.highlight.clone());
                    let mut values = Vec::new();
                    let mut valid = true;
                    for setting in method.settings() {
                        let value = self.highlight_value(&self.highlight, setting);
                        let id = format!("highlight.{}.{}", self.highlight, setting.id);
                        if let Err(e) = setting.check(value) {
                            issue(&id, format!("{e:#}"));
                            valid = false;
                        }
                        record(&id, value.to_string());
                        values.push(value);
                    }
                    if valid {
                        match method.configure(&values) {
                            Ok(configured) => highlight = configured,
                            Err(e) => issue("highlight", format!("{e:#}")),
                        }
                    }
                }
                None => issue(
                    "highlight",
                    format!("unknown highlight method: {}", self.highlight),
                ),
            }
        }
        let white_balance = if self.white_balance_applies() {
            let wb = &self.white_balance;
            record("white-balance", wb.mode.id().into());
            match wb.mode {
                WhiteBalanceMode::Camera => WhiteBalance::AsShot,
                WhiteBalanceMode::None => WhiteBalance::None,
                WhiteBalanceMode::Gains => {
                    if !wb.gains.iter().all(|v| v.is_finite() && *v > 0.) {
                        issue(
                            "wb-gains",
                            "white-balance gains must be finite and positive".into(),
                        );
                    } else if let Err(e) = normalize_gains(wb.gains) {
                        issue("wb-gains", format!("{e:#}"));
                    }
                    let normalized = normalize_gains(wb.gains).unwrap_or(wb.gains);
                    record("wb-gains", format!("{normalized:?}"));
                    WhiteBalance::Gains(wb.gains)
                }
                WhiteBalanceMode::Kelvin => {
                    if !(wb.kelvin.is_finite() && KELVIN.contains(&wb.kelvin)) {
                        issue("wb-kelvin", kelvin_message());
                    } else if !wb.tint.is_finite() {
                        issue("wb-tint", "tint must be finite".into());
                    } else if let Err(e) = temperature::white(wb.kelvin, wb.tint) {
                        issue("wb-tint", format!("{e:#}"));
                    }
                    record("wb-kelvin", wb.kelvin.to_string());
                    record("wb-tint", wb.tint.to_string());
                    WhiteBalance::Temperature {
                        kelvin: wb.kelvin,
                        tint: wb.tint,
                    }
                }
            }
        } else {
            WhiteBalance::AsShot
        };
        let clip_exposure = if self.clip_exposure_applies() {
            record("clip-exposure", self.clip_exposure.id().into());
            match self.clip_exposure {
                ClipExposureMode::Metadata => ClipExposure::Metadata,
                ClipExposureMode::Off => ClipExposure::Off,
                ClipExposureMode::Custom => {
                    if !ClipExposure::RANGE.contains(&self.clip_exposure_ev) {
                        issue(
                            "clip-exposure-ev",
                            format!(
                                "clip exposure must be {}–{} stops",
                                ClipExposure::RANGE.start(),
                                ClipExposure::RANGE.end()
                            ),
                        );
                    }
                    record("clip-exposure-ev", self.clip_exposure_ev.to_string());
                    ClipExposure::Custom(self.clip_exposure_ev)
                }
            }
        } else {
            ClipExposure::Off
        };
        let movie = self.movie();
        let display_referred = self.display_referred();
        let lut_baked = self.lut_baked();
        let colorspace = if display_referred {
            let (field, id) = if lut_baked {
                ("lut-shaper", &self.display.lut_shaper)
            } else {
                ("colorspace", &self.display.colorspace)
            };
            let space = Colorspace::by_id(id);
            if let Err(e) = &space {
                issue(field, format!("{e:#}"));
            }
            record("colorspace", id.clone());
            space.ok()
        } else {
            None
        };
        let gamut = if display_referred {
            colorspace.map(|c| c.gamut())
        } else if self.gamut_applies() {
            let g = &self.gamut;
            let parsed = match g.mode {
                GamutMode::Native => {
                    record("gamut", g.mode.id().into());
                    Ok(None)
                }
                GamutMode::Builtin => {
                    record("gamut", g.builtin.clone());
                    if registries.gamuts.contains(&g.builtin.as_str()) {
                        Gamut::builtin(&g.builtin).map(Some)
                    } else {
                        Err(anyhow::anyhow!("unknown gamut: {}", g.builtin))
                    }
                }
                GamutMode::Primaries => {
                    let spec = format_list(&g.primaries);
                    record("gamut", format!("primaries {spec}"));
                    Gamut::parse(&spec).map(Some)
                }
                GamutMode::Matrix => {
                    let spec = format_list(&g.matrix);
                    record("gamut", format!("matrix {spec}"));
                    Gamut::parse(&spec).map(Some)
                }
            };
            match parsed {
                Ok(gamut) => gamut,
                Err(e) => {
                    let field = match g.mode {
                        GamutMode::Builtin => "gamut-builtin",
                        GamutMode::Primaries => "gamut-primaries",
                        GamutMode::Matrix => "gamut-matrix",
                        GamutMode::Native => "gamut",
                    };
                    issue(field, format!("{e:#}"));
                    None
                }
            }
        } else {
            None
        };
        record("crop", self.crop.id().into());
        record(
            "ignore-orientation",
            self.orientation.ignore_metadata.to_string(),
        );
        let mut cfa_layout = None;
        let mut cfa_clip_normalize = false;
        if let Some(mode) = cfa {
            if let Some(name) = &self.cfa_layout {
                match parse_cfa_layout(name) {
                    Some(layout) => cfa_layout = Some(layout),
                    None => issue(
                        "cfa-layout",
                        format!("expected RGGB, GRBG, GBRG or BGGR, got '{name}'"),
                    ),
                }
            }
            record(
                "cfa-layout",
                cfa_layout.map_or("source".into(), |l| l.name().into()),
            );
            if mode >= CfaMode::Normalized {
                cfa_clip_normalize = self.cfa_clip_normalize;
                record("cfa-clip-normalize", cfa_clip_normalize.to_string());
            }
        }
        let backend = BackendRequest {
            choice: if self.developed() {
                self.backend
            } else {
                BackendChoice::Cpu
            },
            gpu_memory: if self.inactive("gpu-memory-limit").is_none() {
                match self.gpu_memory_limit {
                    GpuMemory::Default => None,
                    GpuMemory::Auto => Some(MemoryPolicy::Auto),
                    GpuMemory::Fixed(0) => {
                        issue(
                            "gpu-memory-limit",
                            "GPU memory limit must be positive".into(),
                        );
                        None
                    }
                    GpuMemory::Fixed(n) => match usize::try_from(n) {
                        Ok(n) => Some(MemoryPolicy::Fixed(n)),
                        Err(_) => {
                            issue("gpu-memory-limit", "GPU memory limit overflows".into());
                            None
                        }
                    },
                }
            } else {
                None
            },
        };
        if self.developed() {
            record("backend", backend.choice.id().into());
        }

        // CFA export writes EXR whatever the format.
        let format = if self.developed() {
            self.format
        } else {
            Format::Exr
        };
        let mut export = vec![("format".to_string(), format.id().to_string())];
        let mut compression = ExrCompression::Zips;
        let sample_type = self.sample_type.core();
        let mut movie_options = None;
        let mut jpeg_options = None;
        let mut dng_options = None;
        let rate = FrameRate::from_fps(self.fps);
        if let Err(e) = &rate {
            issue("fps", format!("{e:#}"));
        }
        // CFA and DNG exports write the raw mosaic as it is (never resampled).
        let framing = if self.developed() && format != Format::Dng {
            self.framing(&mut issue, &mut export)
        } else {
            Framing::default()
        };
        if movie {
            let p = &self.prores;
            let profile = Profile::parse(&p.profile);
            if let Err(e) = &profile {
                issue("prores-profile", format!("{e:#}"));
            }
            let d = &self.display;
            let tags = if lut_baked {
                d.lut_output.tags()
            } else {
                ColorTags::UNSPECIFIED
            };
            export.push(("prores-profile".into(), p.profile.clone()));
            export.push(("fps".into(), self.fps.to_string()));
            export.push(("use-clip-fps".into(), self.use_clip_fps.to_string()));
            let display = self.display_options(colorspace, &mut issue, &mut export);
            if let (Ok(profile), Ok(rate), Some(display)) = (profile, rate, display) {
                movie_options = Some(MovieOptions {
                    settings: vkraw_core::prores::encode::Settings {
                        profile,
                        rate,
                        tags,
                        pixel_aspect: self.pixel_aspect(),
                        framing,
                        capture_time: self.capture_time,
                    },
                    use_clip_rate: self.use_clip_fps,
                    display,
                });
            }
        } else if format == Format::Jpeg {
            let j = &self.jpeg;
            if !vkraw_core::jpeg::Settings::QUALITY_RANGE.contains(&j.quality) {
                issue("jpeg-quality", "JPEG quality must be within 1–100".into());
            }
            let subsampling = vkraw_core::jpeg::Subsampling::parse(&j.subsampling);
            if let Err(e) = &subsampling {
                issue("jpeg-subsampling", format!("{e:#}"));
            }
            export.push(("jpeg-quality".into(), j.quality.to_string()));
            export.push(("jpeg-subsampling".into(), j.subsampling.clone()));
            export.push(("jpeg-progressive".into(), j.progressive.to_string()));
            export.push((
                "jpeg-optimize-huffman".into(),
                j.optimize_huffman.to_string(),
            ));
            let display = self.display_options(colorspace, &mut issue, &mut export);
            if let (Ok(subsampling), Some(display)) = (subsampling, display) {
                jpeg_options = Some(JpegOptions {
                    settings: vkraw_core::jpeg::Settings {
                        quality: j.quality,
                        subsampling,
                        progressive: j.progressive,
                        optimize_huffman: j.optimize_huffman,
                        pixel_aspect: self.pixel_aspect(),
                        framing,
                        capture_time: self.capture_time,
                    },
                    display,
                });
            }
        } else if format == Format::Dng {
            use vkraw_core::dng::{
                BaselineExposurePolicy, Compression as DngComp, Quantization, RecompressOptions,
            };
            let d = &self.dng;
            export.push(("dng-compression".into(), d.compression.id().into()));
            let mut valid = true;
            let dng_comp = match d.compression {
                DngCodec::Lj92 => {
                    if !(1..=7).contains(&d.lj92_predictor) {
                        issue("dng-lj92-predictor", "LJ92 predictor must be 1–7".into());
                        valid = false;
                    }
                    export.push(("dng-lj92-predictor".into(), d.lj92_predictor.to_string()));
                    DngComp::Lj92 {
                        predictor: d.lj92_predictor,
                    }
                }
                DngCodec::Jxl => {
                    if let Err(e) = vkraw_core::dng::jxl_available() {
                        issue(
                            "dng-compression",
                            format!("JPEG XL compression requires libjxl >= 0.11: {e:#}"),
                        );
                        valid = false;
                    }
                    if !(d.jxl_distance.is_finite() && (0.0..=25.0).contains(&d.jxl_distance)) {
                        issue(
                            "dng-jxl-distance",
                            "JPEG XL distance must be finite and within 0–25".into(),
                        );
                        valid = false;
                    }
                    if !(1..=9).contains(&d.jxl_effort) {
                        issue("dng-jxl-effort", "JPEG XL effort must be 1–9".into());
                        valid = false;
                    }
                    export.push(("dng-jxl-distance".into(), d.jxl_distance.to_string()));
                    export.push(("dng-jxl-effort".into(), d.jxl_effort.to_string()));
                    if d.jxl_distance == 0.0 {
                        DngComp::JxlLossless {
                            effort: d.jxl_effort,
                        }
                    } else {
                        if !(1..=4).contains(&d.jxl_decode_speed) {
                            issue(
                                "dng-jxl-decode-speed",
                                "JPEG XL decode speed must be 1–4".into(),
                            );
                            valid = false;
                        }
                        export.push((
                            "dng-jxl-decode-speed".into(),
                            d.jxl_decode_speed.to_string(),
                        ));
                        DngComp::JxlLossy {
                            distance: d.jxl_distance,
                            effort: d.jxl_effort,
                            decode_speed: d.jxl_decode_speed,
                        }
                    }
                }
                DngCodec::Uncompressed => DngComp::Uncompressed,
            };
            let quant_applies = d.compression != DngCodec::Uncompressed && !dng_comp.is_lossy_jxl();
            let quantization = if quant_applies {
                export.push(("dng-bit-depth".into(), d.bit_depth.id().into()));
                export.push(("dng-linearization".into(), d.linearization.id().into()));
                let bits = d.bit_depth.bits();
                match d.linearization {
                    DngLinearization::Log => Quantization::Log { bits },
                    DngLinearization::Linear => Quantization::Linear { bits },
                    DngLinearization::Source => Quantization::Source { bits },
                }
            } else {
                Quantization::Source { bits: None }
            };
            export.push((
                "dng-baseline-exposure".into(),
                d.baseline_exposure.to_string(),
            ));
            export.push(("dng-preserve-names".into(), d.preserve_names.to_string()));
            export.push(("dng-copy-sidecars".into(), d.copy_sidecars.to_string()));
            export.push(("dng-thumbnail".into(), d.thumbnail.to_string()));
            export.push(("dng-preview".into(), d.preview.to_string()));
            let opts = RecompressOptions {
                compression: dng_comp,
                quantization,
                baseline_exposure: BaselineExposurePolicy::Preserve,
                thumbnail: d.thumbnail,
                preview: d.preview,
                overwrite: self.existing == Existing::Replace,
                capture_time: self.capture_time,
                verify_digest: true,
            };
            if valid {
                match opts.validate() {
                    Ok(()) => {
                        dng_options = Some(DngExportOptions {
                            options: opts,
                            write_baseline_exposure: d.baseline_exposure,
                            preserve_names: d.preserve_names,
                            copy_sidecars: d.copy_sidecars,
                        });
                    }
                    Err(e) => issue("dng-compression", format!("{e:#}")),
                }
            }
        } else {
            compression = match ExrCompression::parse(&self.compression) {
                Ok(c) if registries.compressions.contains(&c) => c,
                _ => {
                    issue(
                        "compression",
                        format!("unknown EXR compression: {}", self.compression),
                    );
                    ExrCompression::Zips
                }
            };
            export.push(("compression".into(), compression.name().into()));
            if compression.uses_level() {
                if !(self.dwa_level.is_finite() && self.dwa_level >= 0.) {
                    issue(
                        "dwa-level",
                        "DWA level must be finite and nonnegative".into(),
                    );
                }
                export.push(("dwa-level".into(), self.dwa_level.to_string()));
            }
            if compression.uses_lj2k_quality() {
                if !(self.lj2k_quality.is_finite()
                    && ExrSettings::LJ2K_QUALITY_RANGE.contains(&self.lj2k_quality))
                {
                    issue(
                        "lj2k-quality",
                        "LJ2K quality must be finite and within 1–150".into(),
                    );
                }
                export.push(("lj2k-quality".into(), self.lj2k_quality.to_string()));
            }
            export.push(("sample-type".into(), sample_type.name().into()));
        }
        // Every developed raster format records pixel aspect; DNG preserves source tags.
        if format != Format::Dng {
            export.push(("pixel-aspect".into(), self.pixel_aspect.id().into()));
            if self.pixel_aspect == PixelAspectMode::Custom {
                export.push((
                    "pixel-aspect-ratio".into(),
                    self.pixel_aspect_ratio.to_string(),
                ));
            }
        }
        // The viewer applies a custom ratio for every format.
        if self.pixel_aspect == PixelAspectMode::Custom
            && !PixelAspect::RANGE.contains(&self.pixel_aspect_ratio)
        {
            issue(
                "pixel-aspect-ratio",
                format!(
                    "pixel aspect ratio must be {}–{}",
                    PixelAspect::RANGE.start(),
                    PixelAspect::RANGE.end()
                ),
            );
        }
        export.push((
            "existing".into(),
            match self.existing {
                Existing::Skip => "skip",
                Existing::Replace => "replace",
            }
            .into(),
        ));
        if format == Format::Exr && self.encoder_blocks == Some(0) {
            issue(
                "encoder-blocks",
                "parallel EXR block limit must be positive".into(),
            );
        }
        if self.parallel == 0 {
            issue("parallel", "frames in flight must be positive".into());
        }
        if self.threads == Some(0) {
            issue("threads", "CPU threads must be positive".into());
        }
        let memory_policy = match self.memory_limit {
            None => MemoryPolicy::Auto,
            Some(0) => {
                issue("memory-limit", "memory limit must be positive".into());
                MemoryPolicy::Auto
            }
            Some(n) => match usize::try_from(n) {
                Ok(n) => MemoryPolicy::Fixed(n),
                Err(_) => {
                    issue("memory-limit", "memory limit overflows".into());
                    MemoryPolicy::Auto
                }
            },
        };
        let naming_inactive = movie || (format == Format::Dng && self.dng.preserve_names);
        let template = if naming_inactive {
            Template::parse(crate::sequence_name::DEFAULT).expect("default template")
        } else {
            match Template::parse(&self.sequence_name) {
                Ok(t) => t,
                Err(e) => {
                    issue("sequence-name", format!("{e:#}"));
                    Template::parse(crate::sequence_name::DEFAULT).expect("default template")
                }
            }
        };
        if !naming_inactive {
            export.push(("sequence-name".into(), self.sequence_name.clone()));
            if let Some(start) = self.start_frame {
                export.push(("start-frame".into(), start.to_string()));
            }
        }
        if !issues.is_empty() {
            return Err(issues);
        }
        Ok(Effective {
            naming: Naming {
                template,
                start: (!naming_inactive).then_some(self.start_frame).flatten(),
                extension: format.extension(),
            },
            develop: DevelopOptions {
                hot_pixels,
                lateral_ca,
                lateral_ca_source,
                axial_ca,
                cfa,
                cfa_layout,
                cfa_clip_normalize,
                algorithm,
                demosaic_transfer,
                white_balance,
                clip_exposure,
                clip_exposure_overrides: Default::default(),
                highlight,
                gamut,
                crop: self.crop.core(),
                orient: self.orientation.core(),
                samples,
                // A setting of one preview request, never of the settings.
                gpu_timing: false,
            },
            exr: ExrSettings {
                sample_type,
                compression,
                dwa_level: self.dwa_level,
                lj2k_quality: self.lj2k_quality,
                overwrite: self.existing == Existing::Replace,
                parallel_blocks: self.encoder_blocks,
                codec_bytes_per_pixel: 0,
                pixel_aspect: self.pixel_aspect(),
                framing,
                capture_time: self.capture_time,
            },
            movie: movie_options,
            jpeg: jpeg_options,
            dng: dng_options,
            memory_policy,
            max_inflight: self.parallel,
            threads: self
                .threads
                .unwrap_or_else(|| ScheduleOptions::default().threads),
            backend,
            processing,
            export,
        })
    }
}
impl Settings {
    /// The resolved colorspace and LUT of display-referred output, with
    /// their export settings recorded and problems reported; None when the
    /// colorspace is unknown.
    /// The output framing, validated, its choices recorded for export.
    fn framing(
        &self,
        issue: &mut impl FnMut(&'static str, String),
        export: &mut Vec<(String, String)>,
    ) -> Framing {
        let f = &self.framing;
        let mut framing = Framing::default();
        if f.crop_aspect == CropAspectMode::Custom {
            if Framing::CROP_ASPECT_RANGE.contains(&f.crop_aspect_ratio) {
                framing.crop_aspect = Some(f.crop_aspect_ratio);
            } else {
                issue(
                    "crop-aspect-ratio",
                    format!(
                        "crop aspect ratio must be {}–{}",
                        Framing::CROP_ASPECT_RANGE.start(),
                        Framing::CROP_ASPECT_RANGE.end()
                    ),
                );
            }
            export.push(("crop-aspect".into(), f.crop_aspect_ratio.to_string()));
        }
        framing.square_pixels = f.square_pixels;
        if f.square_pixels {
            export.push(("square-pixels".into(), "true".into()));
        }
        let (resize, field) = match f.resize {
            ResizeMode::Native => (Resize::Native, "resize"),
            ResizeMode::Scale => (Resize::Scale(f.resize_scale), "resize-scale"),
            ResizeMode::LongEdge => (
                Resize::LongEdge(usize::try_from(f.resize_long_edge).unwrap_or(usize::MAX)),
                "resize-long-edge",
            ),
        };
        match resize.validate() {
            Ok(()) => framing.resize = resize,
            Err(e) => issue(field, format!("{e:#}")),
        }
        if let Some(number) = resize.number() {
            export.push(("resize".into(), number.to_string()));
        }
        if f.resamples() {
            match Filter::parse(&f.resize_filter) {
                Ok(filter) => framing.filter = filter,
                Err(e) => issue("resize-filter", format!("{e:#}")),
            }
            export.push(("resize-filter".into(), f.resize_filter.clone()));
        }
        framing
    }
    fn display_options(
        &self,
        colorspace: Option<&'static Colorspace>,
        issue: &mut impl FnMut(&str, String),
        export: &mut Vec<(String, String)>,
    ) -> Option<DisplayOptions> {
        let d = &self.display;
        let lut = d.lut.as_ref().filter(|_| self.lut_baked());
        if let Some(lut) = lut {
            if !is_cube(lut) {
                issue("lut", format!("not a .cube LUT: {}", lut.display()));
            } else if !lut.is_file() {
                issue("lut", format!("LUT file not found: {}", lut.display()));
            }
        }
        let space_id = if lut.is_some() {
            &d.lut_shaper
        } else {
            &d.colorspace
        };
        export.push(("colorspace".into(), space_id.clone()));
        if let Some(lut) = lut {
            export.push(("lut".into(), lut.display().to_string()));
            // Only a movie's colour tags record what the LUT outputs.
            if self.movie() {
                export.push(("lut-output".into(), d.lut_output.id().into()));
            }
        }
        Some(DisplayOptions {
            colorspace: colorspace?,
            lut: lut.cloned(),
        })
    }
}
mod start_frame_serde {
    use serde::{Deserialize, Deserializer, Serializer};
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Repr {
        Number(u64),
        Auto(String),
    }
    pub fn serialize<S: Serializer>(value: &Option<u64>, s: S) -> Result<S::Ok, S::Error> {
        match value {
            Some(n) => s.serialize_u64(*n),
            None => s.serialize_str("auto"),
        }
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u64>, D::Error> {
        match Repr::deserialize(d)? {
            Repr::Number(n) => Ok(Some(n)),
            Repr::Auto(s) if s.eq_ignore_ascii_case("auto") => Ok(None),
            Repr::Auto(s) => Err(serde::de::Error::custom(format!(
                "expected a start frame number or \"auto\", got {s:?}"
            ))),
        }
    }
}

/// A Bayer layout by name, ignoring ASCII case.
pub fn parse_cfa_layout(name: &str) -> Option<BayerPattern> {
    BayerPattern::ALL
        .into_iter()
        .find(|p| p.name().eq_ignore_ascii_case(name))
}
/// Why a temperature outside [`KELVIN`] is rejected.
pub fn kelvin_message() -> String {
    format!(
        "white-balance temperature must be {}–{} K",
        KELVIN.start(),
        KELVIN.end()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn resolved(settings: &Settings) -> Effective {
        settings
            .resolve(&Registries::BUILTIN)
            .unwrap_or_else(|e| panic!("{e:?}"))
    }
    #[test]
    fn clip_exposure_defaults_to_metadata_and_only_applies_to_developed_output() {
        use vkraw_core::color::exposure::ClipExposure;
        let mut s = Settings::default();
        let metadata = resolved(&s);
        assert_eq!(metadata.develop.clip_exposure, ClipExposure::Metadata);
        s.clip_exposure = ClipExposureMode::Off;
        let off = resolved(&s);
        assert_eq!(off.develop.clip_exposure, ClipExposure::Off);
        assert_ne!(off.processing_key(), metadata.processing_key());
        // The custom value is kept but ignored until selected.
        s.clip_exposure_ev = 2.;
        assert_eq!(resolved(&s).processing_key(), off.processing_key());
        assert_eq!(
            s.inactive("clip-exposure-ev"),
            Some("Applies to custom exposure")
        );
        s.clip_exposure = ClipExposureMode::Custom;
        assert_eq!(s.inactive("clip-exposure-ev"), None);
        assert_eq!(resolved(&s).develop.clip_exposure, ClipExposure::Custom(2.));
        for bad in [-6.5, 7., f64::NAN] {
            s.clip_exposure_ev = bad;
            let issues = s.resolve(&Registries::BUILTIN).err().unwrap();
            assert_eq!(issues[0].field, "clip-exposure-ev", "{bad}");
        }
        // CFA exports stay sensor-referred and record nothing.
        s.mode = Mode::Cfa;
        let cfa = resolved(&s);
        assert_eq!(cfa.develop.clip_exposure, ClipExposure::Off);
        assert!(
            cfa.processing
                .iter()
                .all(|(id, _)| !id.starts_with("clip-exposure"))
        );
    }
    #[test]
    fn clip_exposures_reach_the_develop_options_and_the_processing_key() {
        use crate::clip_exposure::ClipKey;
        use vkraw_core::{color::exposure::ClipExposure, source::FrameSource};
        let mut exposures = ClipExposures::default();
        exposures.set(ClipKey::File("/clips/a.braw".into()), 1.);
        let plain = resolved(&Settings::default());
        let queue = Queue::new();
        let with = plain.clone().with_clip_exposures(&exposures, &queue);
        assert_ne!(with.processing_key(), plain.processing_key());
        let own = FrameSource::clip_frame("/clips/a.braw", 3);
        let other = FrameSource::clip_frame("/clips/b.braw", 3);
        assert_eq!(
            with.develop.for_frame(&own).clip_exposure,
            ClipExposure::Custom(1.)
        );
        assert_eq!(
            with.develop.for_frame(&other).clip_exposure,
            ClipExposure::Metadata
        );
        // Without overrides nothing changes; a CFA export ignores them.
        let none = plain
            .clone()
            .with_clip_exposures(&ClipExposures::default(), &queue);
        assert_eq!(none.processing_key(), plain.processing_key());
        let cfa = Settings {
            mode: Mode::Cfa,
            ..Default::default()
        };
        let cfa = resolved(&cfa);
        let with = cfa.clone().with_clip_exposures(&exposures, &queue);
        assert_eq!(with.processing_key(), cfa.processing_key());
        assert!(with.develop.clip_exposure_overrides.is_empty());
    }
    #[test]
    fn a_clips_rate_is_its_own_unless_ignored_or_unrecorded() {
        let rate = |n, d| FrameRate::new(n, d).unwrap();
        let mut s = Settings {
            format: Format::ProRes,
            fps: 25.,
            ..Default::default()
        };
        let movie = resolved(&s).movie.unwrap();
        assert!(movie.use_clip_rate);
        assert_eq!(movie.rate_of(Some(rate(24000, 1001))), rate(24000, 1001));
        assert_eq!(movie.rate_of(None), rate(25, 1));
        s.use_clip_fps = false;
        let movie = resolved(&s).movie.unwrap();
        assert_eq!(movie.rate_of(Some(rate(24000, 1001))), rate(25, 1));
        // The rate is validated whatever the format, and is not a
        // processing setting.
        s.format = Format::Exr;
        s.fps = 0.;
        let fields: Vec<_> = s
            .resolve(&Registries::BUILTIN)
            .err()
            .unwrap()
            .into_iter()
            .map(|i| i.field)
            .collect();
        assert_eq!(fields, ["fps"]);
        s.fps = 30.;
        let (a, b) = (resolved(&s), resolved(&Settings::default()));
        assert_eq!(a.processing_key(), b.processing_key());
        assert_eq!(a.export_key(), b.export_key());
    }
    #[test]
    fn the_capture_time_setting_reaches_every_format_and_defaults_on() {
        let mut s = Settings::default();
        assert!(s.capture_time);
        let on = resolved(&s);
        assert!(on.exr.capture_time);
        s.format = Format::Jpeg;
        assert!(resolved(&s).jpeg.unwrap().settings.capture_time);
        s.format = Format::ProRes;
        assert!(resolved(&s).movie.unwrap().settings.capture_time);
        s.capture_time = false;
        assert!(!resolved(&s).movie.unwrap().settings.capture_time);
        assert!(!resolved(&s).exr.capture_time);
        // A file's time is not part of what was developed or exported.
        let off = Settings {
            capture_time: false,
            ..Settings::default()
        };
        assert_eq!(resolved(&off).processing_key(), on.processing_key());
        assert_eq!(resolved(&off).export_key(), on.export_key());
    }
    #[test]
    fn framing_reaches_every_format_and_never_redevelops() {
        use vkraw_core::framing::{Filter, Framing, Resize};
        let plain = resolved(&Settings::default());
        assert_eq!(plain.exr.framing, Framing::default());
        let mut s = Settings::default();
        s.framing.crop_aspect = CropAspectMode::Custom;
        s.framing.crop_aspect_ratio = 2.39;
        s.framing.resize = ResizeMode::LongEdge;
        s.framing.resize_long_edge = 1920;
        s.framing.resize_filter = "blackman-harris".into();
        let expected = Framing {
            crop_aspect: Some(2.39),
            square_pixels: false,
            resize: Resize::LongEdge(1920),
            filter: Filter::BlackmanHarris,
        };
        let framed = resolved(&s);
        assert_eq!(framed.exr.framing, expected);
        assert_eq!(framed.processing_key(), plain.processing_key());
        assert_ne!(framed.export_key(), plain.export_key());
        s.format = Format::Jpeg;
        assert_eq!(resolved(&s).jpeg.unwrap().settings.framing, expected);
        s.format = Format::ProRes;
        assert_eq!(resolved(&s).movie.unwrap().settings.framing, expected);
        // The values of modes not chosen are kept but unused.
        s.framing.resize = ResizeMode::Scale;
        s.framing.resize_scale = 0.5;
        assert_eq!(resolved(&s).exr.framing.resize, Resize::Scale(0.5));
        // A CFA export writes the mosaic as it is.
        s.mode = Mode::Cfa;
        assert_eq!(resolved(&s).exr.framing, Framing::default());
        assert!(s.inactive("resize").is_some());
        s.mode = Mode::Developed;
        // The filter applies only when resampling.
        s.framing.resize = ResizeMode::Native;
        assert!(s.inactive("resize-filter").is_some());
        s.framing.square_pixels = true;
        assert_eq!(s.inactive("resize-filter"), None);
        type Spoil = fn(&mut Settings);
        let cases: [(&str, Spoil); 3] = [
            ("crop-aspect-ratio", |s: &mut Settings| {
                s.framing.crop_aspect_ratio = 0.
            }),
            ("resize-scale", |s: &mut Settings| {
                s.framing.resize = ResizeMode::Scale;
                s.framing.resize_scale = 5.;
            }),
            ("resize-long-edge", |s: &mut Settings| {
                s.framing.resize = ResizeMode::LongEdge;
                s.framing.resize_long_edge = 0;
            }),
        ];
        for (field, bad) in cases {
            let mut s = s.clone();
            bad(&mut s);
            let issues = s.resolve(&Registries::BUILTIN).err().unwrap();
            assert_eq!(issues[0].field, field);
        }
    }
    #[test]
    fn pixel_aspect_is_an_output_setting_that_never_redevelops() {
        let mut s = Settings::default();
        let auto = resolved(&s);
        assert_eq!(auto.exr.pixel_aspect, PixelAspect::Auto);
        assert_eq!(s.pixel_aspect(), PixelAspect::Auto);
        // The custom value is kept, but Auto ignores it.
        s.pixel_aspect_ratio = 2.;
        assert_eq!(resolved(&s).exr.pixel_aspect, PixelAspect::Auto);
        assert_eq!(resolved(&s).export_key(), auto.export_key());
        assert_eq!(
            s.inactive("pixel-aspect-ratio"),
            Some("Applies to a custom ratio")
        );
        s.set(
            &Registries::BUILTIN,
            "pixel-aspect",
            crate::schema::Value::Choice("Custom".into()),
        )
        .unwrap();
        assert_eq!(s.inactive("pixel-aspect-ratio"), None);
        let custom = resolved(&s);
        assert_eq!(custom.exr.pixel_aspect, PixelAspect::Custom(2.));
        assert_eq!(s.pixel_aspect(), PixelAspect::Custom(2.));
        assert_eq!(custom.processing_key(), auto.processing_key());
        assert_ne!(custom.export_key(), auto.export_key());
        for bad in [0., 0.05, 11., f64::NAN] {
            s.pixel_aspect_ratio = bad;
            let issues = s.resolve(&Registries::BUILTIN).err().unwrap();
            assert_eq!(issues[0].field, "pixel-aspect-ratio", "{bad}");
        }
        // The viewer previews a ProRes export's ratio, so it is validated
        // and stays active there too.
        s.format = Format::ProRes;
        assert_eq!(s.inactive("pixel-aspect"), None);
        assert!(s.resolve(&Registries::BUILTIN).is_err());
        s.pixel_aspect_ratio = 1.5;
        let prores = resolved(&s);
        assert_eq!(prores.exr.pixel_aspect, PixelAspect::Custom(1.5));
        // Movies write it as `pasp`, so it reaches their settings and key.
        let movie = prores.movie.as_ref().unwrap().settings;
        assert_eq!(movie.pixel_aspect, PixelAspect::Custom(1.5));
        s.pixel_aspect_ratio = 2.;
        assert_ne!(resolved(&s).export_key(), prores.export_key());
        assert_eq!(resolved(&s).processing_key(), prores.processing_key());
    }
    #[test]
    fn ignoring_orientation_reaches_develop_and_changes_the_processing_key() {
        let mut s = Settings::default();
        let before = resolved(&s).processing_key();
        assert!(!resolved(&s).develop.orient.ignore_metadata);
        s.orientation.ignore_metadata = true;
        assert!(resolved(&s).develop.orient.ignore_metadata);
        assert_ne!(resolved(&s).processing_key(), before);
        // Saved settings without the group, or with an empty one, keep the
        // default; later fields can join the group the same way.
        let old: Settings = toml::from_str("crop = \"active\"").unwrap();
        assert_eq!(old.orientation, OrientationSettings::default());
        let empty: Settings = toml::from_str("[orientation]").unwrap();
        assert_eq!(empty.orientation, OrientationSettings::default());
        let saved = toml::to_string(&s).unwrap();
        assert!(saved.contains("[orientation]\nignore-metadata = true"));
        let loaded: Settings = toml::from_str(&saved).unwrap();
        assert_eq!(loaded, s);
    }
    #[test]
    fn decoder_downscale_reaches_develop_and_greys_vkraws_demosaic() {
        let mut s = Settings::default();
        let recorded = |s: &Settings| {
            resolved(s)
                .processing
                .into_iter()
                .find(|(id, _)| id == "decoder-downscale")
                .map(|(_, value)| value)
        };
        // Full is recorded too, so choosing a level always changes the keys.
        assert_eq!(recorded(&s).as_deref(), Some("full"));
        assert_eq!(resolved(&s).develop.samples, Samples::Mosaic);
        let before = resolved(&s).processing_key();
        for id in ["algorithm", "hot-pixels", "lowpass", "lateral-ca"] {
            assert_eq!(s.inactive(id), None, "{id}");
        }
        s.decoder_downscale = DecoderDownscale::Level1;
        assert_eq!(recorded(&s).as_deref(), Some("1"));
        assert_eq!(
            resolved(&s).develop.samples,
            Samples::Downscaled(Level::One)
        );
        assert_ne!(resolved(&s).processing_key(), before);
        for id in [
            "algorithm",
            "demosaic-transfer",
            "hot-pixels",
            "hot-pixel-threshold",
            "hot-pixel-color-difference",
            "algorithm.dmod.diag",
        ] {
            assert_eq!(
                s.inactive(id),
                Some("A decoder downscale level skips this for ProRes RAW and Blackmagic RAW"),
                "{id}"
            );
        }
        // The post-filter, lateral and axial CA and highlights still apply
        // to the RGB.
        for id in ["lowpass", "sharpen", "lateral-ca", "axial-ca", "highlight"] {
            assert_eq!(s.inactive(id), None, "{id}");
        }
        // A CFA export always takes the mosaic.
        s.mode = Mode::Cfa;
        assert!(s.inactive("decoder-downscale").is_some());
        assert_eq!(s.inactive("hot-pixels"), None);
        assert_eq!(recorded(&s), None);
        assert_eq!(resolved(&s).develop.samples, Samples::Mosaic);
        // Saved settings round-trip; older ones without the key load full.
        let saved = toml::to_string(&s).unwrap();
        assert!(saved.contains("decoder-downscale = \"1\""), "{saved}");
        assert_eq!(toml::from_str::<Settings>(&saved).unwrap(), s);
        let old: Settings = toml::from_str("crop = \"active\"").unwrap();
        assert_eq!(old.decoder_downscale, DecoderDownscale::Full);
    }
    #[test]
    fn an_rgb_source_greys_the_demosaic_settings_at_any_downscale() {
        use vkraw_core::raw::Layout;
        let mut s = Settings {
            algorithm: "dmod".into(),
            hot_pixels: true,
            ..Settings::default()
        };
        let demosaic = [
            "algorithm",
            "demosaic-transfer",
            "hot-pixels",
            "hot-pixel-threshold",
            "hot-pixel-color-difference",
            "algorithm.dmod.diag",
        ];
        let rgb_too = [
            "lowpass",
            "sharpen",
            "lateral-ca",
            "axial-ca",
            "highlight",
            "wb-kelvin",
            "gamut",
        ];
        for id in demosaic {
            assert_eq!(s.inactive_for(id, Some(Layout::Mosaic)), None, "{id}");
            assert_eq!(s.inactive_for(id, None), None, "{id}");
            assert!(
                s.inactive_for(id, Some(Layout::Rgb))
                    .is_some_and(|r| r.contains("demosaiced")),
                "{id}"
            );
        }
        for id in rgb_too {
            assert_eq!(
                s.inactive_for(id, Some(Layout::Rgb)),
                s.inactive(id),
                "{id}"
            );
        }
        // A downscale level or CFA export keeps its own, earlier reason.
        s.decoder_downscale = DecoderDownscale::Level1;
        assert_eq!(
            s.inactive_for("algorithm", Some(Layout::Rgb)),
            s.inactive("algorithm")
        );
    }
    #[test]
    fn defaults_match_the_command_line() {
        let s = Settings::default();
        assert_eq!(s.algorithm, "dmod");
        assert!(s.lowpass);
        assert_eq!(s.sharpen, 0.1);
        assert_eq!(s.demosaic_transfer, "log");
        assert_eq!(s.highlight, "rhi");
        assert_eq!(s.compression, "zips");
        assert_eq!(s.dwa_level, 45.);
        assert_eq!(s.sample_type, SampleType::Half);
        assert_eq!(s.crop, Crop::Active);
        assert_eq!(s.existing, Existing::Skip);
        assert_eq!(s.parallel, 4);
        let e = resolved(&s);
        assert!(matches!(e.develop.white_balance, WhiteBalance::AsShot));
        assert!(e.develop.gamut.is_none() && e.develop.cfa.is_none());
        assert_eq!(e.exr.compression, ExrCompression::Zips);
        assert!(!e.exr.overwrite);
        assert_eq!(e.memory_policy, MemoryPolicy::Auto);
        assert_eq!(e.develop.highlight.setting_values()[5..7], [10., 0.001]);
        assert_eq!(e.develop.algorithm.setting_values(), [1.]);
        assert_eq!(
            e.develop.algorithm.post_filter(),
            Some(vkraw_core::postfilter::PostFilter { sharpen: 0.1 })
        );
    }
    #[test]
    fn algorithm_settings_and_the_post_filter_resolve_and_validate() {
        let mut s = Settings::default();
        s.set_algorithm_value("dmod", "diag", 0.);
        s.sharpen = 0.6;
        let e = resolved(&s);
        assert_eq!(e.develop.algorithm.setting_values(), [0.]);
        assert_eq!(
            e.develop.algorithm.post_filter().map(|f| f.sharpen),
            Some(0.6)
        );
        assert_eq!(e.develop.algorithm.descriptor().halo, Some(13));
        s.lowpass = false;
        let e = resolved(&s);
        assert_eq!(e.develop.algorithm.post_filter(), None);
        assert_eq!(e.develop.algorithm.descriptor().halo, Some(9));
        assert!(s.inactive("sharpen").is_some());
        s.lowpass = true;
        s.sharpen = 1.5;
        let issues = s.resolve(&Registries::BUILTIN).err().unwrap();
        assert_eq!(issues[0].field, "sharpen");
        s.sharpen = 0.1;
        s.set_algorithm_value("dmod", "diag", 0.5);
        let issues = s.resolve(&Registries::BUILTIN).err().unwrap();
        assert_eq!(issues[0].field, "algorithm.dmod.diag");
        // Other algorithms keep their own stored values inactive.
        s.set_algorithm_value("dmod", "diag", 1.);
        s.algorithm = "dwi".into();
        assert!(s.inactive("algorithm.dmod.diag").is_some());
        let e = resolved(&s);
        assert_eq!(e.develop.algorithm.name(), "dwi");
        assert!(e.develop.algorithm.post_filter().is_some());
        // Half-size output is filtered too.
        s.algorithm = "half".into();
        assert!(s.inactive("lowpass").is_none());
        assert!(s.inactive("sharpen").is_none());
        let e = resolved(&s);
        assert_eq!(e.develop.algorithm.name(), "half");
        assert_eq!(
            e.develop.algorithm.post_filter().map(|f| f.sharpen),
            Some(0.1)
        );
    }
    #[test]
    fn prores_uses_its_colorspace_gamut_and_only_the_colorspace_redevelops() {
        let dir = tempfile::tempdir().unwrap();
        let lut = dir.path().join("Look.CUBE");
        std::fs::write(
            &lut,
            "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n",
        )
        .unwrap();
        let mut s = Settings {
            format: Format::ProRes,
            ..Default::default()
        };
        s.gamut.mode = GamutMode::Primaries;
        s.gamut.primaries = [f64::NAN; 8];
        s.compression = "unknown".into();
        let e = resolved(&s);
        let movie = e.movie.clone().unwrap();
        assert_eq!(movie.display.colorspace.id, "egamut2-tlog");
        assert_eq!(e.develop.gamut.as_ref().unwrap().name, "egamut2");
        assert_eq!(movie.settings.tags, ColorTags::UNSPECIFIED);
        assert_eq!(movie.settings.rate, FrameRate::new(24, 1).unwrap());
        let (processing, export) = (e.processing_key(), e.export_key());
        // Loading a LUT without Apply LUT leaves ProRes log-encoded in its own colorspace.
        s.display.lut = Some(lut.clone());
        s.display.lut_shaper = "awg4-logc4".into();
        s.display.lut_output = LutOutput::Rec2100Hlg;
        let e = resolved(&s);
        assert_eq!(e.processing_key(), processing);
        assert_eq!(e.export_key(), export);
        assert_eq!(
            e.movie.as_ref().unwrap().settings.tags,
            ColorTags::UNSPECIFIED
        );
        assert!(e.movie.unwrap().display.transform().unwrap().cube.is_none());
        // Enabling Apply LUT bakes it using the LUT's shaper colorspace (independent
        // of display.colorspace) and sets the movie's LUT output tags.
        s.display.apply_lut = true;
        let e = resolved(&s);
        assert_ne!(e.processing_key(), processing);
        assert_ne!(e.export_key(), export);
        assert_eq!(e.develop.gamut.as_ref().unwrap().name, "awg4");
        assert_eq!(
            e.movie.as_ref().unwrap().display.colorspace.id,
            "awg4-logc4"
        );
        assert_eq!(
            e.movie.as_ref().unwrap().settings.tags,
            LutOutput::Rec2100Hlg.tags()
        );
        assert!(e.movie.unwrap().display.transform().unwrap().cube.is_some());
        // Invalid movie settings are reported against their own fields.
        s.display.lut = Some(dir.path().join("missing.cube"));
        s.fps = 0.;
        s.prores.profile = "huge".into();
        let fields: Vec<_> = s
            .resolve(&Registries::BUILTIN)
            .err()
            .unwrap()
            .into_iter()
            .map(|i| i.field)
            .collect();
        assert_eq!(fields, ["fps", "prores-profile", "lut"]);
        // Without Apply LUT, a missing preview LUT does not block ProRes export.
        s.display.apply_lut = false;
        s.fps = 24.;
        s.prores.profile = "hq".into();
        let e = resolved(&s);
        assert_eq!(
            e.movie.as_ref().unwrap().display.colorspace.id,
            "egamut2-tlog"
        );
        assert!(e.movie.unwrap().display.lut.is_none());
        // EXR export ignores the LUT even when Apply LUT is on and the file is missing.
        s.display.apply_lut = true;
        s.format = Format::Exr;
        s.gamut.mode = GamutMode::Native;
        s.compression = "zips".into();
        let e = resolved(&s);
        assert!(e.movie.is_none());
        // CFA export writes EXR and ignores the movie settings; the frame
        // rate is a project setting, checked whatever the output.
        s.format = Format::ProRes;
        s.mode = Mode::Cfa;
        let e = resolved(&s);
        assert!(e.movie.is_none());
        assert!(e.export.contains(&("format".into(), "exr".into())));
    }
    #[test]
    fn jpeg_is_display_referred_and_validated_against_its_own_fields() {
        let mut s = Settings {
            format: Format::Jpeg,
            ..Default::default()
        };
        let e = resolved(&s);
        assert!(e.jpeg.is_some() && e.movie.is_none());
        assert_eq!(e.display().unwrap().colorspace.id, "egamut2-tlog");
        assert_eq!(e.develop.gamut.as_ref().unwrap().name, "egamut2");
        assert_eq!(e.naming.extension, "jpg");
        let (processing, export) = (e.processing_key(), e.export_key());
        s.jpeg.quality = 50;
        s.jpeg.subsampling = "420".into();
        s.jpeg.progressive = true;
        s.jpeg.optimize_huffman = true;
        let e = resolved(&s);
        assert_eq!(e.processing_key(), processing);
        assert_ne!(e.export_key(), export);
        s.display.colorspace = "awg4-logc4".into();
        let e = resolved(&s);
        assert_ne!(e.processing_key(), processing);
        assert_eq!(e.develop.gamut.unwrap().name, "awg4");
        let field_of = |s: &Settings| {
            s.resolve(&Registries::BUILTIN)
                .err()
                .unwrap()
                .into_iter()
                .map(|i| i.field)
                .collect::<Vec<_>>()
        };
        for quality in [0, 101] {
            s.jpeg.quality = quality;
            assert_eq!(field_of(&s), ["jpeg-quality"], "{quality}");
        }
        s.jpeg.quality = 90;
        s.jpeg.subsampling = "411".into();
        assert_eq!(field_of(&s), ["jpeg-subsampling"]);
        // CFA export writes EXR and ignores the JPEG settings.
        s.mode = Mode::Cfa;
        let e = resolved(&s);
        assert!(e.jpeg.is_none());
        assert_eq!(e.naming.extension, "exr");
    }
    #[test]
    fn format_decides_which_output_fields_apply() {
        let with = |format| Settings {
            format,
            ..Default::default()
        };
        let jpeg_fields = [
            "jpeg-quality",
            "jpeg-subsampling",
            "jpeg-progressive",
            "jpeg-optimize-huffman",
        ];
        let exr_fields = ["sample-type", "compression"];
        let jpeg = with(Format::Jpeg);
        for id in jpeg_fields
            .iter()
            .chain(&["colorspace", "lut", "lut-shaper"])
        {
            assert_eq!(jpeg.inactive(id), None, "{id}");
        }
        for id in exr_fields.iter().chain(&["apply-lut", "lut-output"]) {
            assert!(jpeg.inactive(id).is_some(), "{id}");
        }
        // JPEG files are named like EXR frames, unlike movies.
        for id in ["sequence-name", "start-frame"] {
            assert_eq!(jpeg.inactive(id), None, "{id}");
        }
        for id in jpeg_fields {
            assert_eq!(jpeg.inactive(id), None, "{id}");
            assert_eq!(
                with(Format::Exr).inactive(id),
                Some("Applies to JPEG output")
            );
            assert_eq!(
                with(Format::ProRes).inactive(id),
                Some("Applies to JPEG output")
            );
        }
        let mut prores = with(Format::ProRes);
        prores.display.lut = Some("look.cube".into());
        assert_eq!(prores.inactive("colorspace"), None);
        assert_eq!(prores.inactive("apply-lut"), None);
        assert!(prores.inactive("lut-output").is_some());
        prores.display.apply_lut = true;
        assert!(prores.inactive("colorspace").is_some());
        assert_eq!(prores.inactive("lut-output"), None);
        assert!(prores.inactive("sequence-name").is_some());
        assert!(prores.inactive("start-frame").is_some());
        let exr = with(Format::Exr);
        assert!(exr.inactive("colorspace").is_some());
        assert!(exr.inactive("apply-lut").is_some());
        assert_eq!(exr.inactive("lut"), None);
        assert_eq!(exr.inactive("lut-shaper"), None);
        for id in exr_fields {
            assert_eq!(exr.inactive(id), None, "{id}");
        }
        let cfa = Settings {
            mode: Mode::Cfa,
            ..Default::default()
        };
        assert!(cfa.inactive("lut").is_some());
        assert!(cfa.inactive("lut-shaper").is_some());

        // DNG disables develop/EXR/framing/CFA controls while keeping clip exposure and viewer LUT active.
        let mut dng = with(Format::Dng);
        assert!(!dng.dng.preserve_names);
        for id in [
            "dng-compression",
            "dng-lj92-predictor",
            "dng-bit-depth",
            "dng-linearization",
            "dng-baseline-exposure",
            "dng-preserve-names",
            "dng-copy-sidecars",
            "dng-thumbnail",
            "dng-preview",
            "sequence-name",
            "start-frame",
            "clip-exposure",
            "lut",
            "lut-shaper",
        ] {
            assert_eq!(dng.inactive(id), None, "{id}");
        }
        dng.dng.preserve_names = true;
        assert!(dng.inactive("sequence-name").is_some());
        assert!(dng.inactive("start-frame").is_some());
        dng.sequence_name = "invalid-without-frame-number".into();
        assert!(dng.resolve(&Registries::BUILTIN).is_ok());
        dng.dng.preserve_names = false;
        dng.sequence_name = crate::sequence_name::DEFAULT.into();
        for id in [
            "mode",
            "algorithm",
            "highlight",
            "white-balance",
            "gamut",
            "sample-type",
            "compression",
            "crop-aspect",
            "resize",
            "dng-jxl-distance",
            "dng-jxl-effort",
            "dng-jxl-decode-speed",
        ] {
            assert!(dng.inactive(id).is_some(), "{id}");
        }
        dng.dng.bit_depth = DngBitDepth::Bits10;
        assert_eq!(dng.inactive("dng-linearization"), None);
        dng.dng.compression = DngCodec::Jxl;
        assert_eq!(dng.inactive("dng-jxl-distance"), None);
        assert_eq!(dng.inactive("dng-jxl-effort"), None);
        assert!(dng.inactive("dng-jxl-decode-speed").is_some());
        dng.dng.jxl_distance = 1.0;
        assert_eq!(dng.inactive("dng-jxl-decode-speed"), None);
        assert!(dng.inactive("dng-bit-depth").is_some());
        assert!(dng.inactive("dng-linearization").is_some());

        // DNG and CFA are mutually exclusive even if combined in persisted settings.
        let both = Settings {
            mode: Mode::Cfa,
            format: Format::Dng,
            ..Default::default()
        };
        let issues = both.resolve(&Registries::BUILTIN).err().unwrap();
        assert!(issues.iter().any(|i| i.field == "format"), "{issues:?}");

        // Changing DNG export parameters changes export_key, never processing_key.
        let base_dng = with(Format::Dng);
        let eff_a = resolved(&base_dng);
        assert!(eff_a.dng.is_some());
        let mut tweaked = base_dng.clone();
        tweaked.dng.bit_depth = DngBitDepth::Bits10;
        let eff_b = resolved(&tweaked);
        assert_eq!(eff_a.processing_key(), eff_b.processing_key());
        assert_ne!(eff_a.export_key(), eff_b.export_key());
    }
    #[test]
    fn inactive_values_are_retained_but_never_validated_or_applied() {
        let mut s = Settings {
            mode: Mode::Cfa,
            cfa_level: 2,
            ..Default::default()
        };
        // Invalid but inactive values.
        s.white_balance.mode = WhiteBalanceMode::Kelvin;
        s.white_balance.kelvin = 10.;
        s.gamut.mode = GamutMode::Primaries;
        s.gamut.primaries = [f64::NAN; 8];
        s.algorithm = "removed-algorithm".into();
        s.set_highlight_value("rhi", "iterations", -1.);
        s.compression = "zip".into();
        s.dwa_level = f32::NAN;
        let e = resolved(&s);
        assert_eq!(e.develop.cfa, Some(CfaMode::Normalized));
        assert!(e.develop.gamut.is_none());
        assert_eq!(e.backend.choice, BackendChoice::Cpu);
        let ids: Vec<_> = e.processing.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "mode",
                "crop",
                "ignore-orientation",
                "cfa-layout",
                "cfa-clip-normalize"
            ],
            "only applicable settings describe the result"
        );
        assert!(s.inactive("wb-kelvin").is_some());
        // Switching back to developed output reports the retained problems.
        s.mode = Mode::Developed;
        let fields: Vec<_> = s
            .resolve(&Registries::BUILTIN)
            .err()
            .unwrap()
            .into_iter()
            .map(|i| i.field)
            .collect();
        assert_eq!(
            fields,
            [
                "algorithm",
                "highlight.rhi.iterations",
                "wb-kelvin",
                "gamut-primaries"
            ]
        );
    }
    #[test]
    fn method_settings_only_configure_their_method() {
        let mut s = Settings::default();
        s.set_highlight_value("gainmatch", "luminance-threshold", 7.);
        s.set_highlight_value("rhi", "extrapolate", 2.);
        let e = resolved(&s);
        assert_eq!(e.develop.highlight.setting_values()[0], 2.);
        s.highlight = "gainmatch".into();
        let issues = s.resolve(&Registries::BUILTIN).err().unwrap();
        assert_eq!(issues[0].field, "highlight.gainmatch.luminance-threshold");
        s.set_highlight_value("gainmatch", "luminance-threshold", 0.25);
        let e = resolved(&s);
        assert_eq!(e.develop.highlight.setting_values(), [0.25, 0.4]);
        assert!(s.inactive("highlight.rhi.extrapolate").is_some());
    }
    #[test]
    fn white_balance_gamut_and_resources_validate_like_the_command_line() {
        let mut s = Settings {
            white_balance: WhiteBalanceSettings {
                mode: WhiteBalanceMode::Kelvin,
                kelvin: 5600.,
                tint: 0.005,
                ..Default::default()
            },
            ..Default::default()
        };
        s.gamut.mode = GamutMode::Builtin;
        s.gamut.builtin = "rec2020".into();
        let e = resolved(&s);
        assert!(matches!(
            e.develop.white_balance,
            WhiteBalance::Temperature {
                kelvin: 5600.,
                tint: 0.005
            }
        ));
        assert_eq!(e.develop.gamut.as_ref().unwrap().name, "rec2020");
        s.white_balance.tint = 100.;
        s.gamut.mode = GamutMode::Matrix;
        s.gamut.matrix = [0.; 9];
        s.parallel = 0;
        s.threads = Some(0);
        s.memory_limit = Some(0);
        s.encoder_blocks = Some(0);
        s.gpu_memory_limit = GpuMemory::Fixed(0);
        let fields: Vec<_> = s
            .resolve(&Registries::BUILTIN)
            .err()
            .unwrap()
            .into_iter()
            .map(|i| i.field)
            .collect();
        assert_eq!(
            fields,
            [
                "wb-tint",
                "gamut-matrix",
                "gpu-memory-limit",
                "encoder-blocks",
                "parallel",
                "threads",
                "memory-limit"
            ]
        );
    }
    #[test]
    fn hot_pixel_repair_is_optional_validated_and_bypassed_for_raw_cfa() {
        let mut s = Settings::default();
        assert!(!s.hot_pixels && s.hot_pixel_threshold == 0.02);
        assert!(resolved(&s).develop.hot_pixels.is_none());
        assert!(s.inactive("hot-pixel-threshold").is_some());
        s.hot_pixels = true;
        s.hot_pixel_threshold = 0.03;
        let e = resolved(&s);
        assert_eq!(e.develop.hot_pixels.unwrap().threshold, 0.03);
        assert!(e.processing.contains(&("hot-pixels".into(), "0.03".into())));
        s.hot_pixel_threshold = -1.;
        let issues = s.resolve(&Registries::BUILTIN).err().unwrap();
        assert_eq!(issues[0].field, "hot-pixel-threshold");
        // Raw sensor exports bypass repair, so the invalid value is inactive.
        s.mode = Mode::Cfa;
        s.cfa_level = 1;
        assert!(resolved(&s).develop.hot_pixels.is_none());
        assert!(s.inactive("hot-pixels").is_some());
    }
    #[test]
    fn export_changes_do_not_change_the_processing_key() {
        let base = resolved(&Settings::default());
        let mut s = Settings {
            compression: "dwaa".into(),
            sample_type: SampleType::Float,
            existing: Existing::Replace,
            parallel: 2,
            threads: Some(3),
            ..Default::default()
        };
        let export = resolved(&s);
        assert_eq!(base.processing_key(), export.processing_key());
        assert_ne!(base.export_key(), export.export_key());
        s.white_balance.mode = WhiteBalanceMode::None;
        assert_ne!(base.processing_key(), resolved(&s).processing_key());
        // A DWAA level only matters for DWAA.
        let mut zip = Settings::default();
        let before = resolved(&zip).export_key();
        zip.dwa_level = 10.;
        assert_eq!(before, resolved(&zip).export_key());
    }
    #[test]
    fn sequence_mode_shares_one_solve_per_sequence_and_measures_lone_frames() {
        use vkraw_core::lateral_ca::Source;
        let still = |name: &str| FrameSource::still(format!("/shoot/{name}"));
        let sequences = [
            vec![still("a_0001.dng"), still("a_0002.dng")],
            vec![
                FrameSource::clip_frame("/shoot/b.mlv", 0),
                FrameSource::clip_frame("/shoot/b.mlv", 1),
            ],
        ];
        let mut s = Settings {
            lateral_ca: LateralCaMode::Sequence,
            ..Default::default()
        };
        let effective = resolved(&s);
        assert_eq!(effective.develop.lateral_ca_source, Source::Measure);
        let develop = effective.export_develop(sequences.clone());
        let slot = |frame: &FrameSource| match develop.for_frame(frame).lateral_ca_source.clone() {
            Source::Shared(slot) => Some(slot),
            Source::Measure => None,
            other => panic!("{other:?}"),
        };
        let a = slot(&sequences[0][0]).unwrap();
        let b = slot(&sequences[1][0]).unwrap();
        assert!(Arc::ptr_eq(&a, &slot(&sequences[0][1]).unwrap()));
        assert!(Arc::ptr_eq(&b, &slot(&sequences[1][1]).unwrap()));
        assert!(!Arc::ptr_eq(&a, &b));
        // A clip's other frame, and a still outside every sequence.
        assert!(slot(&FrameSource::clip_frame("/shoot/b.mlv", 2)).is_none());
        assert!(slot(&still("lone.dng")).is_none());
        // With no sequences every frame is measured; other modes ignore them.
        let develop = effective.export_develop(Vec::<Vec<FrameSource>>::new());
        let measured = develop.for_frame(&sequences[0][0]);
        assert_eq!(measured.lateral_ca_source, Source::Measure);
        s.lateral_ca = LateralCaMode::Auto;
        let effective = resolved(&s);
        let develop = effective.export_develop(sequences.clone());
        assert!(matches!(develop, Cow::Borrowed(_)));
        assert_eq!(develop.lateral_ca_source, Source::Measure);
    }
}
