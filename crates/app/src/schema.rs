//! Toolkit-independent descriptions of every user-facing setting.
//!
//! Choices come from the registries, and algorithm and highlight-method
//! settings from each one's own [`vkraw_core::backend::Setting`] list, so a
//! newly registered algorithm or method setting gets a generic control without
//! front-end changes. [`Settings::get`] and [`Settings::set`] bind descriptors to the
//! typed model.
use crate::{
    registry::Registries,
    settings::{
        BackendChoice, ClipExposureMode, Crop, CropAspectMode, DecoderDownscale, DngBitDepth,
        DngCodec, DngLinearization, Existing, Format, GamutMode, GpuMemory, Inactive, KELVIN,
        LateralCaMode, LutOutput, Mode, PixelAspectMode, ResizeMethod, ResizeMode, SampleType,
        Settings, WhiteBalanceMode, parse_cfa_layout,
    },
};
use std::path::PathBuf;
use vkraw_core::{
    backend::SettingKind,
    color::{colorspace::COLORSPACES, exposure::ClipExposure, gamut::Gamut},
    develop::CfaMode,
    encoding::ExrCompression,
    framing::{Filter, Framing, Resize},
    image::{BayerPattern, PixelAspect},
    prores::encode::Profile,
    raw::Layout,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Group {
    Sensor,
    Demosaic,
    Highlights,
    WhiteBalance,
    Exposure,
    Gamut,
    Geometry,
    Cfa,
    Exr,
    Display,
    ProRes,
    Jpeg,
    Dng,
    Framing,
    Output,
    Performance,
}
impl Group {
    pub const ALL: [Self; 16] = [
        Self::Sensor,
        Self::Demosaic,
        Self::Highlights,
        Self::WhiteBalance,
        Self::Exposure,
        Self::Gamut,
        Self::Geometry,
        Self::Cfa,
        Self::Exr,
        Self::Display,
        Self::ProRes,
        Self::Jpeg,
        Self::Dng,
        Self::Framing,
        Self::Output,
        Self::Performance,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Self::Sensor => "Pre-demosaic",
            Self::Demosaic => "Demosaic",
            Self::Highlights => "Highlights",
            Self::WhiteBalance => "White balance",
            Self::Exposure => "Exposure",
            Self::Gamut => "Output gamut",
            Self::Geometry => "Geometry",
            Self::Cfa => "CFA export",
            Self::Exr => "EXR",
            Self::Display => "Colorspace and LUT",
            Self::ProRes => "ProRes",
            Self::Jpeg => "JPEG",
            Self::Dng => "DNG",
            Self::Framing => "Crop and size",
            Self::Output => "Output",
            Self::Performance => "Performance",
        }
    }
    /// Groups shown expanded before the user opens them.
    pub fn common(self) -> bool {
        matches!(
            self,
            Self::Sensor
                | Self::Demosaic
                | Self::Highlights
                | Self::WhiteBalance
                | Self::Exposure
                | Self::Gamut
                | Self::Cfa
                // The output format, with the output gamut or colorspace.
                | Self::Exr
        )
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub id: String,
    pub label: String,
    pub help: String,
}
#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Bool,
    Choice(Vec<Choice>),
    /// `auto` labels the None value of an optional count.
    Integer {
        min: u64,
        max: u64,
        auto: Option<&'static str>,
        slider: Option<(f64, f64)>,
    },
    Float {
        min: f64,
        max: f64,
        log: bool,
        slider: Option<(f64, f64)>,
    },
    /// Bytes with binary/decimal units; None is automatic.
    Size,
    /// Default policy, automatic, or a size.
    GpuSize,
    /// A fixed number of reals, edited together (gains).
    Floats(usize),
    /// A fixed number of reals typed as one list, as on the command line:
    /// separated by spaces or commas.
    List(usize),
    /// An optional file with one of these extensions.
    Path(&'static [&'static str]),
    /// Free text, validated when settings resolve.
    Text,
}
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Bool(bool),
    Choice(String),
    Integer(Option<u64>),
    Float(f64),
    Size(Option<u64>),
    Gpu(GpuMemory),
    Floats(Vec<f64>),
    Path(Option<PathBuf>),
    Text(String),
}
/// How the GUI treats a setting whose [`Settings::inactive`] returns `Some`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InactiveBehavior {
    /// Keep the control visible, disabled, with the inactive reason below it.
    Disable,
    /// Omit the control from the UI while inactive (dependent sub-parameters).
    Hide,
}
#[derive(Clone, Debug)]
pub struct Descriptor {
    pub id: String,
    pub label: String,
    pub group: Group,
    pub help: String,
    pub kind: Kind,
    pub default: Value,
    pub unit: &'static str,
    /// Shown only when the group's advanced controls are open.
    pub advanced: bool,
    /// Not shown by front ends (hidden command-line options); still part of
    /// the settings model, presets and validation.
    pub hidden: bool,
    /// Whether the GUI disables or hides this control while it is inactive.
    pub inactive_behavior: InactiveBehavior,
}
impl Descriptor {
    /// Case-insensitive search over labels, help, ids and choice labels.
    pub fn matches(&self, query: &str) -> bool {
        let query = query.trim().to_lowercase();
        query.is_empty()
            || [
                &self.label,
                &self.help,
                &self.id,
                &self.group.label().to_string(),
            ]
            .iter()
            .any(|t| t.to_lowercase().contains(&query))
            || matches!(&self.kind, Kind::Choice(c) if c.iter().any(|c| c.label.to_lowercase().contains(&query)))
    }
}
fn choice(id: &str, label: &str, help: &str) -> Choice {
    Choice {
        id: id.into(),
        label: label.into(),
        help: help.into(),
    }
}
/// A fallback label from an identifier: `xyz-d65` → `Xyz d65`.
fn fallback(id: &str, label: &str) -> String {
    if !label.is_empty() && label != id {
        return label.into();
    }
    let mut text = id.replace(['-', '_'], " ");
    if let Some(first) = text.get(..1) {
        text.replace_range(..1, &first.to_uppercase());
    }
    text
}

/// A method or algorithm setting's control.
fn setting_kind(setting: &vkraw_core::backend::Setting) -> Kind {
    match setting.kind {
        SettingKind::Integer { min, max } => Kind::Integer {
            min,
            max,
            auto: None,
            slider: setting.slider,
        },
        SettingKind::Float { min, max, log, .. } => Kind::Float {
            min,
            max,
            log,
            slider: setting.slider,
        },
        SettingKind::Choice(options) => Kind::Choice(
            options
                .iter()
                .map(|o| choice(o, &fallback(o, ""), ""))
                .collect(),
        ),
        SettingKind::Bool => Kind::Bool,
    }
}
/// A stored f64 setting value as the control's value.
fn setting_value(setting: &vkraw_core::backend::Setting, value: f64) -> Value {
    match setting.kind {
        SettingKind::Integer { .. } => Value::Integer(Some(value as u64)),
        SettingKind::Float { .. } => Value::Float(value),
        SettingKind::Choice(options) => {
            Value::Choice(options.get(value as usize).copied().unwrap_or("").into())
        }
        SettingKind::Bool => Value::Bool(value != 0.),
    }
}
/// A control's value as the stored f64, or the mismatch/unknown-choice message.
fn setting_number(
    id: &str,
    setting: &vkraw_core::backend::Setting,
    value: Value,
) -> Result<f64, String> {
    Ok(match (setting.kind, value) {
        (SettingKind::Integer { .. }, Value::Integer(Some(n))) => n as f64,
        (SettingKind::Float { .. }, Value::Float(v)) => v,
        (SettingKind::Choice(options), Value::Choice(c)) => options
            .iter()
            .position(|o| *o == c)
            .ok_or_else(|| format!("unknown choice {c} for {id}"))?
            as f64,
        (SettingKind::Bool, Value::Bool(b)) => f64::from(u8::from(b)),
        _ => return Err(format!("wrong value type for {id}")),
    })
}

impl Value {
    fn bool(self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }
    fn choice(self) -> Option<String> {
        match self {
            Self::Choice(c) => Some(c),
            _ => None,
        }
    }
    fn integer(self) -> Option<Option<u64>> {
        match self {
            Self::Integer(n) => Some(n),
            _ => None,
        }
    }
    fn float(self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(v),
            _ => None,
        }
    }
    fn text(self) -> Option<String> {
        match self {
            Self::Text(t) => Some(t),
            _ => None,
        }
    }
    fn path(self) -> Option<Option<PathBuf>> {
        match self {
            Self::Path(p) => Some(p),
            _ => None,
        }
    }
    fn floats<const N: usize>(self) -> Option<[f64; N]> {
        match self {
            Self::Floats(v) => v.try_into().ok(),
            _ => None,
        }
    }
}
/// The variant of `all` whose id is `c`.
fn find<T: Copy>(all: &[T], id: fn(T) -> &'static str, c: &str) -> Option<T> {
    all.iter().copied().find(|&v| id(v) == c)
}

/// One fixed setting, declared once: its description, its binding to the
/// typed [`Settings`] and when it applies. [`descriptors`],
/// [`Settings::get`], [`Settings::set`] and [`Settings::inactive`] all read
/// this table; per-algorithm and per-method settings come from the
/// registries instead.
struct Field {
    id: &'static str,
    label: &'static str,
    group: Group,
    help: &'static str,
    /// The control; registry-backed choices are listed from the registries.
    kind: fn(&Registries) -> Kind,
    unit: &'static str,
    advanced: bool,
    hidden: bool,
    get: fn(&Settings) -> Value,
    /// Stores a value of the field's type; None on a type mismatch.
    /// [`Settings::set`] has already checked a choice against `kind`.
    set: fn(&mut Settings, Value) -> Option<()>,
    /// Why the field does not currently apply.
    inactive: fn(&Settings) -> Inactive,
}
fn applies(_: &Settings) -> Inactive {
    None
}
fn cfa_only(s: &Settings) -> Inactive {
    (s.mode == Mode::Developed).then_some("Enable Export CFA to use")
}
fn dng_only(s: &Settings) -> Inactive {
    (!s.dng()).then_some("Applies to DNG output")
}
fn dng_bypasses(s: &Settings) -> Inactive {
    s.dng().then_some("DNG export writes raw sensor data")
}
fn dng_quant_off(s: &Settings) -> Inactive {
    dng_only(s).or_else(|| {
        if s.dng.compression == DngCodec::Uncompressed {
            Some("Uncompressed DNG keeps source bit depth")
        } else if s.dng.compression == DngCodec::Jxl && s.dng.jxl_distance > 0.0 {
            Some("Lossy JPEG XL always encodes 16-bit XYB")
        } else {
            None
        }
    })
}
fn demosaic_bypassed(s: &Settings) -> Inactive {
    if s.mode != Mode::Developed {
        return Some("CFA export bypasses demosaicing and highlight reconstruction");
    }
    dng_bypasses(s)
}
/// A setting of vkraw's own demosaic or the mosaic before it, which a
/// clip decoded to RGB at a decoder downscale level skips.
fn decoder_downscales(s: &Settings) -> Inactive {
    (s.mode == Mode::Developed && s.decoder_downscale != DecoderDownscale::Full)
        .then_some("A decoder downscale level skips this for ProRes RAW and Blackmagic RAW")
}
/// The fixed settings of vkraw's own demosaic or the mosaic before it: those
/// [`decoder_downscales`] greys, and the ones an RGB source never reaches.
/// The settings of each algorithm are skipped the same way. The post-filter
/// (lowpass, sharpen) is not among them: an RGB source runs it after its
/// highlight reconstruction.
const MOSAIC_ONLY: [&str; 5] = [
    "algorithm",
    "demosaic-transfer",
    "hot-pixels",
    "hot-pixel-threshold",
    "hot-pixel-color-difference",
];
fn vkraw_demosaics(s: &Settings) -> Inactive {
    demosaic_bypassed(s).or_else(|| decoder_downscales(s))
}
fn axial_ca_off(s: &Settings) -> Inactive {
    raw_cfa(s).or_else(|| (!s.axial_ca).then_some("Enable axial CA correction to use"))
}
fn raw_cfa(s: &Settings) -> Inactive {
    if s.cfa() == Some(CfaMode::Raw) {
        return Some("CFA level 1 keeps raw sensor values, so repair is bypassed");
    }
    dng_bypasses(s)
}
fn white_balance_off(s: &Settings) -> Inactive {
    if let Some(reason) = dng_bypasses(s) {
        return Some(reason);
    }
    (!s.white_balance_applies())
        .then_some("White balance applies to developed output and CFA levels 3–4")
}
fn white_balance_mode(s: &Settings, mode: WhiteBalanceMode, reason: &'static str) -> Inactive {
    white_balance_off(s).or_else(|| (s.white_balance.mode != mode).then_some(reason))
}
fn clip_exposure_off(s: &Settings) -> Inactive {
    (!s.clip_exposure_applies()).then_some("CFA export stays sensor-referred")
}
fn clip_exposure_choice(mode: ClipExposureMode) -> Choice {
    let (label, help) = match mode {
        ClipExposureMode::Metadata => (
            "Metadata",
            "What each clip records (Blackmagic RAW and ProRes RAW baseline exposure, DNG BaselineExposure); none for a source that records none.",
        ),
        ClipExposureMode::Off => ("Off", "No exposure change; output stays sensor-referred."),
        ClipExposureMode::Custom => ("Custom", "The same stops for every clip."),
    };
    choice(mode.id(), label, help)
}
fn gamut_off(s: &Settings) -> Inactive {
    if let Some(reason) = dng_bypasses(s) {
        return Some(reason);
    }
    if s.display_referred() {
        return Some("Display-referred output uses its colorspace's gamut");
    }
    (!s.gamut_applies()).then_some("Gamut conversion applies to developed output and CFA level 4")
}
fn exr_only(s: &Settings) -> Inactive {
    (s.mode == Mode::Developed && s.format != Format::Exr).then_some("Applies to EXR output")
}
fn image_files_only(s: &Settings) -> Inactive {
    if s.movie() {
        return Some("Applies to image files; movies are named after their sequence");
    }
    if s.dng() && s.dng.preserve_names {
        return Some("Applies when renaming DNG sequences");
    }
    None
}
fn jpeg_only(s: &Settings) -> Inactive {
    (!s.jpeg()).then_some("Applies to JPEG output")
}
fn display_only(s: &Settings) -> Inactive {
    (!s.display_referred()).then_some("Applies to display-referred output")
}
fn framed(s: &Settings) -> Inactive {
    if s.mode != Mode::Developed {
        return Some("CFA export writes the mosaic as it is");
    }
    dng_bypasses(s)
}
fn resampled(s: &Settings) -> Inactive {
    framed(s)
        .or_else(|| (!s.framing.resamples()).then_some("Applies when resizing or squaring pixels"))
}
fn prores_only(s: &Settings) -> Inactive {
    (!s.movie()).then_some("Applies to ProRes output")
}
fn gamut_mode(s: &Settings, mode: GamutMode, reason: &'static str) -> Inactive {
    gamut_off(s).or_else(|| (s.gamut.mode != mode).then_some(reason))
}
fn cpu_only(s: &Settings) -> Inactive {
    (s.mode != Mode::Developed).then_some("CFA export always uses the CPU")
}
fn lateral_ca_choice(mode: LateralCaMode) -> Choice {
    let (label, help) = match mode {
        LateralCaMode::Off => ("Off", "No correction."),
        LateralCaMode::Auto => ("Each frame", "Measure every frame."),
        LateralCaMode::Sequence => (
            "Per sequence",
            "Measure the first frame of each image sequence and apply its solve to the rest: \
             one lens, one field, no frame-to-frame jitter. Frames outside a sequence are \
             measured on their own.",
        ),
        LateralCaMode::Fixed => ("Fixed", "Apply the model below to every frame."),
    };
    Choice {
        id: mode.id().into(),
        label: label.into(),
        help: help.into(),
    }
}
fn white_balance_choice(mode: WhiteBalanceMode) -> Choice {
    let (label, help) = match mode {
        WhiteBalanceMode::Camera => ("Camera (as shot)", "Each frame's recorded white balance."),
        WhiteBalanceMode::None => ("None", "Camera RGB without white balance."),
        WhiteBalanceMode::Gains => (
            "RGB gains",
            "Explicit multipliers, normalized so green is 1.",
        ),
        WhiteBalanceMode::Kelvin => (
            "Kelvin and tint",
            "A correlated colour temperature and tint.",
        ),
    };
    choice(mode.id(), label, help)
}
fn gamut_choice(mode: GamutMode) -> Choice {
    let (label, help) = match mode {
        GamutMode::Native => ("Camera native", "Camera RGB, white balanced."),
        GamutMode::Builtin => ("Built-in", "A registered working gamut."),
        GamutMode::Primaries => (
            "Custom primaries",
            "Eight xy chromaticities: rx ry gx gy bx by wx wy.",
        ),
        GamutMode::Matrix => (
            "Custom matrix",
            "A row-major 3×3 RGB-to-XYZ matrix whose white has Y=1.",
        ),
    };
    choice(mode.id(), label, help)
}
fn sample_type_choice(sample_type: SampleType) -> Choice {
    let (label, help) = match sample_type {
        SampleType::Half => (
            "Half (16-bit)",
            "Values above 65504 are rejected, not clamped.",
        ),
        SampleType::Float => ("Float (32-bit)", ""),
    };
    choice(sample_type.id(), label, help)
}
fn backend_choice(backend: BackendChoice) -> Choice {
    let (label, help) = match backend {
        BackendChoice::Auto => ("Auto", "GPU when available, otherwise CPU."),
        BackendChoice::Cpu => ("CPU", ""),
        BackendChoice::Gpu => ("GPU", "Fails if no GPU device initializes."),
    };
    choice(backend.id(), label, help)
}

/// Every fixed setting, in presentation order.
static FIELDS: &[Field] = &[
    Field {
        id: "hot-pixels",
        label: "Repair hot and cold pixels",
        group: Group::Sensor,
        help: vkraw_core::hot_pixels::TOOLTIP,
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.hot_pixels),
        set: |s, v| v.bool().map(|b| s.hot_pixels = b),
        inactive: |s| raw_cfa(s).or_else(|| decoder_downscales(s)),
    },
    Field {
        id: "hot-pixel-color-difference",
        label: "Use color difference",
        group: Group::Sensor,
        help: "Use neighbouring green samples to protect red/blue detail. Enabled by default. Turn off to repair nearby cold photosites whose defects in other colour planes can hide them from the guide; fine coloured detail may also be removed.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.hot_pixel_color_difference),
        set: |s, v| v.bool().map(|b| s.hot_pixel_color_difference = b),
        inactive: |s| {
            raw_cfa(s)
                .or_else(|| decoder_downscales(s))
                .or_else(|| (!s.hot_pixels).then_some("Enable hot pixel repair to use"))
        },
    },
    Field {
        id: "hot-pixel-threshold",
        label: "Hot pixel threshold",
        group: Group::Sensor,
        help: vkraw_core::hot_pixels::THRESHOLD_TOOLTIP,
        kind: |_| Kind::Float {
            min: 0.,
            max: f32::MAX as f64,
            log: false,
            slider: Some((0., 0.1)),
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Float(vkraw_core::backend::widen(s.hot_pixel_threshold)),
        set: |s, v| v.float().map(|v| s.hot_pixel_threshold = v as f32),
        inactive: |s| {
            raw_cfa(s)
                .or_else(|| decoder_downscales(s))
                .or_else(|| (!s.hot_pixels).then_some("Enable hot pixel repair to use"))
        },
    },
    Field {
        id: "lateral-ca",
        label: "Lateral CA",
        group: Group::Sensor,
        help: vkraw_core::lateral_ca::TOOLTIP,
        kind: |_| Kind::Choice(LateralCaMode::ALL.map(lateral_ca_choice).to_vec()),
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.lateral_ca.id().into()),
        set: |s, v| {
            find(&LateralCaMode::ALL, LateralCaMode::id, &v.choice()?).map(|m| s.lateral_ca = m)
        },
        inactive: raw_cfa,
    },
    Field {
        id: "lateral-ca-model",
        label: "Model",
        group: Group::Sensor,
        help: "The solve a fixed correction applies: ten numbers, red's k0 k1 k2 tx ty then \
            blue's, as a render's lateral-ca-model metadata reports them, as vkraw \
            --lateral-ca-solve prints them, or as the GUI's Copy solve button copies them. \
            Dimensionless, about the sensor's centre, so one solve serves every frame shot \
            with the lens whatever the crop.",
        kind: |_| Kind::Floats(10),
        unit: "",
        advanced: false,
        // Command line only: the GUI solves clips itself and copies a solve
        // out as this option.
        hidden: true,
        get: |s| Value::Floats(s.lateral_ca_model.clone()),
        set: |s, v| v.floats::<10>().map(|m| s.lateral_ca_model = m.to_vec()),
        inactive: |s| {
            raw_cfa(s).or_else(|| {
                (s.lateral_ca != LateralCaMode::Fixed)
                    .then_some("Applies to a fixed lateral CA solve")
            })
        },
    },
    Field {
        id: "axial-ca",
        label: "Axial CA",
        group: Group::Sensor,
        help: vkraw_core::axial_ca::TOOLTIP,
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.axial_ca),
        set: |s, v| v.bool().map(|b| s.axial_ca = b),
        inactive: raw_cfa,
    },
    Field {
        id: "axial-ca-radius",
        label: "Axial CA radius",
        group: Group::Sensor,
        help: vkraw_core::axial_ca::RADIUS_TOOLTIP,
        kind: |_| Kind::Float {
            min: 1.,
            max: 16.,
            log: false,
            slider: Some((1., 16.)),
        },
        unit: "px",
        advanced: false,
        hidden: false,
        get: |s| Value::Float(vkraw_core::backend::widen(s.axial_ca_radius)),
        set: |s, v| v.float().map(|v| s.axial_ca_radius = v as f32),
        inactive: axial_ca_off,
    },
    Field {
        id: "axial-ca-mode",
        label: "Axial CA mode",
        group: Group::Sensor,
        help: vkraw_core::axial_ca::MODE_TOOLTIP,
        kind: |_| {
            Kind::Choice(
                vkraw_core::axial_ca::Mode::ALL
                    .iter()
                    .map(|m| choice(m.id(), m.label(), ""))
                    .collect(),
            )
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.axial_ca_mode.clone()),
        set: |s, v| v.choice().map(|c| s.axial_ca_mode = c),
        inactive: axial_ca_off,
    },
    Field {
        id: "axial-ca-sharp-gate",
        label: "Axial CA sharpness gate",
        group: Group::Sensor,
        help: vkraw_core::axial_ca::SHARP_GATE_TOOLTIP,
        kind: |_| Kind::Bool,
        unit: "",
        advanced: true,
        hidden: false,
        get: |s| Value::Bool(s.axial_ca_sharp_gate),
        set: |s, v| v.bool().map(|b| s.axial_ca_sharp_gate = b),
        inactive: axial_ca_off,
    },
    Field {
        id: "mode",
        label: "Export CFA",
        group: Group::Cfa,
        help: "Write the undemosaiced sensor mosaic instead of developed RGB: each photosite in its own colour's channel, the other two zero. Bypasses highlight reconstruction and demosaicing; settings that do not apply are disabled.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.mode == Mode::Cfa),
        set: |s, v| {
            v.bool()
                .map(|cfa| s.mode = if cfa { Mode::Cfa } else { Mode::Developed })
        },
        inactive: |s| {
            (s.format == Format::Dng).then_some("DNG format cannot be combined with CFA export")
        },
    },
    Field {
        id: "cfa-level",
        label: "CFA level",
        group: Group::Cfa,
        help: "How much processing a CFA export applies; each level includes the previous ones.",
        kind: |_| {
            Kind::Choice(
                CfaMode::ALL
                    .iter()
                    .map(|m| choice(&m.number().to_string(), m.label(), m.description()))
                    .collect(),
            )
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.cfa_level.to_string()),
        set: |s, v| v.choice()?.parse().ok().map(|n| s.cfa_level = n),
        inactive: cfa_only,
    },
    Field {
        id: "decoder-downscale",
        label: "Decoder downscale",
        group: Group::Demosaic,
        help: "Decode ProRes RAW and Blackmagic RAW clips smaller, straight from the bitstream, much faster than at full size. Full: ProRes RAW gives its mosaic, which vkraw demosaics; Blackmagic RAW is reconstructed at full size. Levels 1, 2 and 3 are the decoder's reduced decodes, whose size depends on the clip: ProRes RAW and most Blackmagic RAW 1/2, 1/4 and 1/8; Blackmagic RAW from the URSA Cine 12K LF and 17K (large-block layout) 2/3, 1/3 and 1/6; banded and four-colour Blackmagic RAW (such as the URSA Mini Pro 12K) 1/2 and 1/4, with level 3 giving 1/4. A level a clip lacks gives its smallest. At a level the frames arrive as RGB, so vkraw's pre-demosaic repair, mosaic lateral CA and demosaic algorithm are skipped. MLV clips and stills always decode at full size.",
        kind: |_| {
            Kind::Choice(
                DecoderDownscale::ALL
                    .iter()
                    .map(|d| choice(d.id(), d.label(), ""))
                    .collect(),
            )
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.decoder_downscale.id().into()),
        set: |s, v| {
            find(&DecoderDownscale::ALL, DecoderDownscale::id, &v.choice()?)
                .map(|d| s.decoder_downscale = d)
        },
        inactive: demosaic_bypassed,
    },
    Field {
        id: "algorithm",
        label: "Algorithm",
        group: Group::Demosaic,
        help: "Demosaic algorithm; docs/src/processing/demosaic.md compares them.",
        kind: |r| {
            Kind::Choice(
                r.algorithms
                    .iter()
                    .map(|a| choice(a.name(), &fallback(a.name(), a.label()), a.description()))
                    .collect(),
            )
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.algorithm.clone()),
        set: |s, v| v.choice().map(|c| s.algorithm = c),
        inactive: vkraw_demosaics,
    },
    Field {
        id: "demosaic-transfer",
        label: "Interpolation transfer",
        group: Group::Demosaic,
        help: "Curve the mosaic is interpolated through, inverted after interpolation. Separate from the viewer's display gamma.",
        kind: |r| {
            Kind::Choice(
                r.transfers
                    .iter()
                    .map(|t| choice(t.name(), &fallback(t.name(), t.label()), t.description()))
                    .collect(),
            )
        },
        unit: "",
        advanced: true,
        // Mirrors a hidden command-line option.
        hidden: true,
        get: |s| Value::Choice(s.demosaic_transfer.clone()),
        set: |s, v| v.choice().map(|c| s.demosaic_transfer = c),
        inactive: vkraw_demosaics,
    },
    Field {
        id: "highlight",
        label: "Method",
        group: Group::Highlights,
        help: "Highlight reconstruction for clipped photosites.",
        kind: |r| {
            Kind::Choice(
                r.highlights
                    .iter()
                    .map(|h| choice(h.name(), &fallback(h.name(), h.label()), h.description()))
                    .collect(),
            )
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.highlight.clone()),
        set: |s, v| v.choice().map(|c| s.highlight = c),
        inactive: demosaic_bypassed,
    },
    Field {
        id: "lowpass",
        label: "Lowpass",
        group: Group::Demosaic,
        help: vkraw_core::postfilter::LOWPASS_HELP,
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.lowpass),
        set: |s, v| v.bool().map(|b| s.lowpass = b),
        inactive: demosaic_bypassed,
    },
    Field {
        id: "sharpen",
        label: vkraw_core::postfilter::SHARPEN.label,
        group: Group::Demosaic,
        help: vkraw_core::postfilter::SHARPEN.help,
        kind: |_| setting_kind(&vkraw_core::postfilter::SHARPEN),
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Float(s.sharpen),
        set: |s, v| v.float().map(|v| s.sharpen = v),
        inactive: |s| {
            demosaic_bypassed(s).or_else(|| (!s.lowpass).then_some("Enable the post-filter to use"))
        },
    },
    Field {
        id: "white-balance",
        label: "Mode",
        group: Group::WhiteBalance,
        help: "Applied after the demosaic transfer is inverted.",
        kind: |_| Kind::Choice(WhiteBalanceMode::ALL.map(white_balance_choice).to_vec()),
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.white_balance.mode.id().into()),
        set: |s, v| {
            find(&WhiteBalanceMode::ALL, WhiteBalanceMode::id, &v.choice()?)
                .map(|m| s.white_balance.mode = m)
        },
        inactive: white_balance_off,
    },
    Field {
        id: "wb-gains",
        label: "Gains (R G B)",
        group: Group::WhiteBalance,
        help: "Positive multipliers; normalized so green is 1.",
        kind: |_| Kind::Floats(3),
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Floats(s.white_balance.gains.to_vec()),
        set: |s, v| v.floats().map(|g| s.white_balance.gains = g),
        inactive: |s| {
            white_balance_mode(
                s,
                WhiteBalanceMode::Gains,
                "Applies to RGB-gain white balance",
            )
        },
    },
    Field {
        id: "wb-kelvin",
        label: "Temperature",
        group: Group::WhiteBalance,
        help: "Correlated colour temperature from 2000 to 50000 K.",
        kind: |_| Kind::Float {
            min: *KELVIN.start(),
            max: *KELVIN.end(),
            log: true,
            slider: Some((*KELVIN.start(), 12000.)),
        },
        unit: "K",
        advanced: false,
        hidden: false,
        get: |s| Value::Float(s.white_balance.kelvin),
        set: |s, v| v.float().map(|k| s.white_balance.kelvin = k),
        inactive: |s| {
            white_balance_mode(
                s,
                WhiteBalanceMode::Kelvin,
                "Applies to Kelvin white balance",
            )
        },
    },
    Field {
        id: "wb-tint",
        label: "Tint",
        group: Group::WhiteBalance,
        help: "Signed CIE 1960 delta uv; positive is greener. Kelvin mode only.",
        kind: |_| Kind::Float {
            min: -0.05,
            max: 0.05,
            log: false,
            slider: Some((-0.02, 0.02)),
        },
        unit: "Δuv",
        advanced: false,
        hidden: false,
        get: |s| Value::Float(s.white_balance.tint),
        set: |s, v| v.float().map(|t| s.white_balance.tint = t),
        inactive: |s| {
            white_balance_mode(
                s,
                WhiteBalanceMode::Kelvin,
                "Applies to Kelvin white balance",
            )
        },
    },
    Field {
        id: "clip-exposure",
        label: "Default exposure",
        group: Group::Exposure,
        help: "A gain in stops applied in linear light just before the gamut conversion, for every clip that has no exposure of its own. Highlight reconstruction still works in sensor terms. CFA exports are not affected.",
        kind: |_| Kind::Choice(ClipExposureMode::ALL.map(clip_exposure_choice).to_vec()),
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.clip_exposure.id().into()),
        set: |s, v| {
            find(&ClipExposureMode::ALL, ClipExposureMode::id, &v.choice()?)
                .map(|m| s.clip_exposure = m)
        },
        inactive: clip_exposure_off,
    },
    Field {
        id: "clip-exposure-ev",
        label: "Custom exposure",
        group: Group::Exposure,
        help: "Stops applied to every clip without its own exposure.",
        kind: |_| Kind::Float {
            min: *ClipExposure::RANGE.start(),
            max: *ClipExposure::RANGE.end(),
            log: false,
            slider: Some((-6., 6.)),
        },
        unit: "EV",
        advanced: false,
        hidden: false,
        get: |s| Value::Float(s.clip_exposure_ev),
        set: |s, v| v.float().map(|v| s.clip_exposure_ev = v),
        inactive: |s| {
            clip_exposure_off(s).or_else(|| {
                (s.clip_exposure != ClipExposureMode::Custom)
                    .then_some("Applies to custom exposure")
            })
        },
    },
    Field {
        id: "gamut",
        label: "Gamut",
        group: Group::Gamut,
        help: "Output RGB primaries. XYZ is stored in the RGB channels. The viewer shows these numbers without further conversion.",
        kind: |r| {
            let mut choices = vec![gamut_choice(GamutMode::Native)];
            choices.extend(
                r.gamuts
                    .iter()
                    .map(|g| choice(g, Gamut::builtin_label(g), "")),
            );
            choices.push(gamut_choice(GamutMode::Primaries));
            choices.push(gamut_choice(GamutMode::Matrix));
            Kind::Choice(choices)
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| {
            Value::Choice(match s.gamut.mode {
                GamutMode::Builtin => s.gamut.builtin.clone(),
                other => other.id().into(),
            })
        },
        set: |s, v| {
            let c = v.choice()?;
            match c.as_str() {
                "native" => s.gamut.mode = GamutMode::Native,
                "primaries" => s.gamut.mode = GamutMode::Primaries,
                "matrix" => s.gamut.mode = GamutMode::Matrix,
                _ => {
                    s.gamut.mode = GamutMode::Builtin;
                    s.gamut.builtin = c;
                }
            }
            Some(())
        },
        inactive: gamut_off,
    },
    Field {
        id: "gamut-builtin",
        label: "Built-in gamut",
        group: Group::Gamut,
        help: "Registered output gamuts.",
        kind: |r| {
            Kind::Choice(
                r.gamuts
                    .iter()
                    .map(|g| choice(g, Gamut::builtin_label(g), ""))
                    .collect(),
            )
        },
        unit: "",
        advanced: false,
        hidden: true,
        get: |s| Value::Choice(s.gamut.builtin.clone()),
        set: |s, v| v.choice().map(|c| s.gamut.builtin = c),
        inactive: |s| gamut_mode(s, GamutMode::Builtin, "Applies to built-in gamuts"),
    },
    Field {
        id: "gamut-primaries",
        label: "Primaries",
        group: Group::Gamut,
        help: "Eight xy chromaticities, rx ry gx gy bx by wx wy, separated by spaces or commas (as -g on the command line).",
        kind: |_| Kind::List(8),
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Floats(s.gamut.primaries.to_vec()),
        set: |s, v| v.floats().map(|p| s.gamut.primaries = p),
        inactive: |s| gamut_mode(s, GamutMode::Primaries, "Applies to custom primaries"),
    },
    Field {
        id: "gamut-matrix",
        label: "RGB-to-XYZ matrix",
        group: Group::Gamut,
        help: "Nine row-major RGB-to-XYZ values separated by spaces or commas (as -g on the command line); the white (sum of columns) must have Y=1.",
        kind: |_| Kind::List(9),
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Floats(s.gamut.matrix.to_vec()),
        set: |s, v| v.floats().map(|m| s.gamut.matrix = m),
        inactive: |s| gamut_mode(s, GamutMode::Matrix, "Applies to a custom matrix"),
    },
    Field {
        id: "crop",
        label: "Crop",
        group: Group::Geometry,
        help: "Image area to keep, in output orientation.",
        kind: |_| {
            Kind::Choice(
                Crop::ALL
                    .iter()
                    .map(|c| choice(c.id(), c.core().label(), ""))
                    .collect(),
            )
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.crop.id().into()),
        set: |s, v| find(&Crop::ALL, Crop::id, &v.choice()?).map(|c| s.crop = c),
        inactive: dng_bypasses,
    },
    Field {
        id: "ignore-orientation",
        label: "Ignore orientation",
        group: Group::Geometry,
        help: "Write the image as the sensor stored it, ignoring the camera's recorded orientation: no rotation or mirroring. The recorded value is still saved in the EXR metadata.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.orientation.ignore_metadata),
        set: |s, v| v.bool().map(|b| s.orientation.ignore_metadata = b),
        inactive: dng_bypasses,
    },
    Field {
        id: "cfa-layout",
        label: "Layout",
        group: Group::Cfa,
        help: "Conform every CFA output to one Bayer layout by trimming up to one photosite per edge after orientation; never resampled.",
        kind: |_| {
            Kind::Choice(
                std::iter::once(choice(
                    "source",
                    "Source layout",
                    "Keep the sensor's layout.",
                ))
                .chain(
                    BayerPattern::ALL
                        .iter()
                        .map(|p| choice(p.name(), p.name(), "")),
                )
                .collect(),
            )
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.cfa_layout.clone().unwrap_or("source".into())),
        set: |s, v| {
            let c = v.choice()?;
            s.cfa_layout = match c.as_str() {
                "source" => None,
                name => Some(parse_cfa_layout(name)?.name().into()),
            };
            Some(())
        },
        inactive: cfa_only,
    },
    Field {
        id: "cfa-clip-normalize",
        label: "Clip normalize",
        group: Group::Cfa,
        help: "Divide by the estimated sensor clip (the lowest colour), so the first channel to clip reaches 1; before white balance. Levels 2–4.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.cfa_clip_normalize),
        set: |s, v| v.bool().map(|b| s.cfa_clip_normalize = b),
        inactive: |s| {
            cfa_only(s).or_else(|| {
                (s.cfa() == Some(CfaMode::Raw))
                    .then_some("Clip normalization requires CFA level 2 or above")
            })
        },
    },
    Field {
        id: "format",
        label: "File format",
        group: Group::Exr,
        help: "EXR writes one scene-linear file per frame. ProRes and JPEG are display-referred, through the colorspace and LUT: ProRes writes one QuickTime movie per image sequence and skips frames outside a sequence; JPEG writes one 8-bit file per frame. DNG recompresses raw sensor data into compact DNG files while preserving metadata and optional BaselineExposure.",
        kind: |_| {
            Kind::Choice(vec![
                choice(Format::Exr.id(), "EXR", "One scene-linear EXR per frame."),
                choice(
                    Format::ProRes.id(),
                    "ProRes QuickTime",
                    "One movie per image sequence.",
                ),
                choice(
                    Format::Jpeg.id(),
                    "JPEG",
                    "One display-referred 8-bit JPEG per frame.",
                ),
                choice(
                    Format::Dng.id(),
                    "DNG",
                    "Recompress raw sensor data into compact DNG.",
                ),
            ])
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.format.id().into()),
        set: |s, v| {
            find(&Format::ALL, Format::id, &v.choice()?).map(|f| {
                s.format = f;
            })
        },
        inactive: |s| (s.mode != Mode::Developed).then_some("CFA export writes EXR"),
    },
    Field {
        id: "sample-type",
        label: "Precision",
        group: Group::Exr,
        help: "Channel precision. Half output does not imply half-precision processing.",
        kind: |_| Kind::Choice(SampleType::ALL.map(sample_type_choice).to_vec()),
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.sample_type.id().into()),
        set: |s, v| find(&SampleType::ALL, SampleType::id, &v.choice()?).map(|t| s.sample_type = t),
        inactive: exr_only,
    },
    Field {
        id: "compression",
        label: "Compression",
        group: Group::Exr,
        help: "DWAA, DWAB and LJ2K are lossy; the others are lossless.",
        kind: |r| {
            Kind::Choice(
                r.compressions
                    .iter()
                    .map(|c| {
                        choice(
                            c.name(),
                            c.label(),
                            if c.lossy() { "Lossy" } else { "Lossless" },
                        )
                    })
                    .collect(),
            )
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.compression.clone()),
        set: |s, v| v.choice().map(|c| s.compression = c),
        inactive: exr_only,
    },
    Field {
        id: "dwa-level",
        label: "DWA level",
        group: Group::Exr,
        help: "Higher values give smaller files with more loss.",
        kind: |_| Kind::Float {
            min: 0.,
            max: f32::MAX as f64,
            log: false,
            slider: Some((0., 200.)),
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Float(vkraw_core::backend::widen(s.dwa_level)),
        set: |s, v| v.float().map(|v| s.dwa_level = v as f32),
        inactive: |s| {
            exr_only(s).or_else(|| {
                (!ExrCompression::parse(&s.compression).is_ok_and(|c| c.uses_level()))
                    .then_some("Applies to DWAA and DWAB compression")
            })
        },
    },
    Field {
        id: "lj2k-quality",
        label: "LJ2K quality",
        group: Group::Exr,
        help: "Higher values give better quality with larger files (1–150).",
        kind: |_| Kind::Float {
            min: 1.,
            max: 150.,
            log: false,
            slider: Some((1., 150.)),
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Float(vkraw_core::backend::widen(s.lj2k_quality)),
        set: |s, v| v.float().map(|v| s.lj2k_quality = v as f32),
        inactive: |s| {
            exr_only(s).or_else(|| {
                (!ExrCompression::parse(&s.compression).is_ok_and(|c| c.uses_lj2k_quality()))
                    .then_some("Applies to LJ2K compression")
            })
        },
    },
    Field {
        id: "prores-profile",
        label: "Profile",
        group: Group::ProRes,
        help: "ProRes 422 profiles are coded from 10-bit 4:2:2 YCbCr, 4444 and 4444 XQ from 12-bit 4:4:4.",
        kind: |_| {
            Kind::Choice(
                Profile::ALL
                    .iter()
                    .map(|p| choice(p.name(), p.label(), ""))
                    .collect(),
            )
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.prores.profile.clone()),
        set: |s, v| v.choice().map(|c| s.prores.profile = c),
        inactive: prores_only,
    },
    Field {
        id: "fps",
        label: "Frame rate",
        group: Group::Output,
        help: "Frames per second of playback and of the movies made from image files. A clip with its own recorded rate uses it instead while Use clip frame rate is on. NTSC rates such as 23.976 and 29.97 are stored exactly as N×1000/1001.",
        kind: |_| Kind::Float {
            min: 1.,
            max: 1000.,
            log: false,
            slider: Some((12., 60.)),
        },
        unit: "fps",
        advanced: false,
        hidden: false,
        get: |s| Value::Float(s.fps),
        set: |s, v| v.float().map(|v| s.fps = v),
        inactive: |_| None,
    },
    Field {
        id: "use-clip-fps",
        label: "Use clip frame rate",
        group: Group::Output,
        help: "Play a clip, and write its movie, at the frame rate the clip records. A clip that records none, and image sequences, use the frame rate above.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.use_clip_fps),
        set: |s, v| v.bool().map(|b| s.use_clip_fps = b),
        inactive: |_| None,
    },
    Field {
        id: "colorspace",
        label: "Colorspace",
        group: Group::Display,
        help: "The camera log encoding of display-referred output: its gamut replaces the output gamut, and its log curve encodes scene-linear values.",
        kind: |_| {
            Kind::Choice(
                COLORSPACES
                    .iter()
                    .map(|c| choice(c.id, c.label, ""))
                    .collect(),
            )
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.display.colorspace.clone()),
        set: |s, v| v.choice().map(|c| s.display.colorspace = c),
        inactive: |s| {
            display_only(s).or_else(|| {
                s.lut_baked()
                    .then_some("Output uses the LUT's shaper colorspace")
            })
        },
    },
    Field {
        id: "apply-lut",
        label: "Apply LUT",
        group: Group::Display,
        help: "Bake the loaded .cube LUT into display-referred output, using the LUT's shaper colorspace instead of the output log colorspace.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.display.apply_lut),
        set: |s, v| v.bool().map(|b| s.display.apply_lut = b),
        inactive: |s| {
            display_only(s).or_else(|| {
                s.display
                    .lut
                    .is_none()
                    .then_some("Load a .cube LUT in the viewer first")
            })
        },
    },
    Field {
        id: "lut",
        label: "LUT",
        group: Group::Display,
        help: "A 3D .cube LUT from the shaper colorspace's log codes to display code values. Previews in the viewer regardless of format; enable Apply LUT to bake into ProRes or JPEG. Drop a .cube file on the window to load it.",
        kind: |_| Kind::Path(&["cube"]),
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Path(s.display.lut.clone()),
        set: |s, v| v.path().map(|p| s.display.lut = p),
        inactive: |s| (s.mode != Mode::Developed).then_some("Applies to developed output"),
    },
    Field {
        id: "lut-shaper",
        label: "LUT shaper",
        group: Group::Display,
        help: "The camera log encoding the .cube LUT expects: its gamut and log curve shape scene-linear RGB before the LUT, independent of the output gamut or log colorspace.",
        kind: |_| {
            Kind::Choice(
                COLORSPACES
                    .iter()
                    .map(|c| choice(c.id, c.label, ""))
                    .collect(),
            )
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.display.lut_shaper.clone()),
        set: |s, v| v.choice().map(|c| s.display.lut_shaper = c),
        inactive: |s| (s.mode != Mode::Developed).then_some("Applies to developed output"),
    },
    Field {
        id: "lut-output",
        label: "LUT output",
        group: Group::Display,
        help: "The display the LUT encodes for. Sets only the movie's colour tags; without a baked LUT movies are tagged unspecified.",
        kind: |_| {
            Kind::Choice(
                LutOutput::ALL
                    .iter()
                    .map(|o| choice(o.id(), o.label(), ""))
                    .collect(),
            )
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.display.lut_output.id().into()),
        set: |s, v| {
            find(&LutOutput::ALL, LutOutput::id, &v.choice()?).map(|o| s.display.lut_output = o)
        },
        inactive: |s| {
            prores_only(s)
                .or_else(|| (!s.lut_baked()).then_some("Applies when Apply LUT is enabled"))
        },
    },
    Field {
        id: "jpeg-quality",
        label: "Quality",
        group: Group::Jpeg,
        help: "Quantization quality: higher keeps more detail in larger files.",
        kind: |_| Kind::Integer {
            min: 1,
            max: 100,
            auto: None,
            slider: Some((50., 100.)),
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Integer(Some(s.jpeg.quality.into())),
        set: |s, v| {
            v.integer()?
                .map(|n| s.jpeg.quality = u8::try_from(n).unwrap_or(u8::MAX))
        },
        inactive: jpeg_only,
    },
    Field {
        id: "jpeg-subsampling",
        label: "Chroma subsampling",
        group: Group::Jpeg,
        help: "Colour resolution: 4:4:4 keeps all of it; 4:2:2 halves it horizontally and 4:2:0 in both directions, for smaller files.",
        kind: |_| {
            Kind::Choice(
                vkraw_core::jpeg::Subsampling::ALL
                    .iter()
                    .map(|s| choice(s.name(), s.label(), ""))
                    .collect(),
            )
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.jpeg.subsampling.clone()),
        set: |s, v| v.choice().map(|c| s.jpeg.subsampling = c),
        inactive: jpeg_only,
    },
    Field {
        id: "jpeg-progressive",
        label: "Progressive",
        group: Group::Jpeg,
        help: "Code each file in progressive scans, which load coarse to fine, instead of one baseline scan.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: true,
        hidden: false,
        get: |s| Value::Bool(s.jpeg.progressive),
        set: |s, v| v.bool().map(|b| s.jpeg.progressive = b),
        inactive: jpeg_only,
    },
    Field {
        id: "jpeg-optimize-huffman",
        label: "Optimize Huffman tables",
        group: Group::Jpeg,
        help: "Fit the entropy coding to each frame: smaller files, slower encoding. Some decoders (zune-jpeg 0.5, used by image-rs) misread baseline files coded this way.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: true,
        hidden: false,
        get: |s| Value::Bool(s.jpeg.optimize_huffman),
        set: |s, v| v.bool().map(|b| s.jpeg.optimize_huffman = b),
        inactive: jpeg_only,
    },
    Field {
        id: "dng-compression",
        label: "Compression",
        group: Group::Dng,
        help: "DNG compression codec. LJ92 is lossless JPEG-92 (universal reader compatibility). JXL (JPEG XL, DNG 1.7) supports lossless modular (distance 0) and lossy 16-bit XYB (distance > 0). Uncompressed preserves 16-bit samples.",
        kind: |_| {
            Kind::Choice(vec![
                choice(
                    DngCodec::Lj92.id(),
                    "LJ92",
                    "Lossless JPEG-92, universally supported by DNG readers.",
                ),
                choice(
                    DngCodec::Jxl.id(),
                    "JXL",
                    "JPEG XL (DNG 1.7): lossless modular (distance 0) or lossy 16-bit XYB (distance > 0).",
                ),
                choice(
                    DngCodec::Uncompressed.id(),
                    "Uncompressed",
                    "16-bit uncompressed DNG; preserves source samples with no compression.",
                ),
            ])
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.dng.compression.id().into()),
        set: |s, v| find(&DngCodec::ALL, DngCodec::id, &v.choice()?).map(|c| s.dng.compression = c),
        inactive: dng_only,
    },
    Field {
        id: "dng-lj92-predictor",
        label: "LJ92 predictor",
        group: Group::Dng,
        help: "Lossless JPEG-92 predictor mode (1–7; 7 is the default).",
        kind: |_| Kind::Integer {
            min: 1,
            max: 7,
            auto: None,
            slider: Some((1., 7.)),
        },
        unit: "",
        advanced: true,
        hidden: false,
        get: |s| Value::Integer(Some(s.dng.lj92_predictor.into())),
        set: |s, v| {
            v.integer()?
                .map(|n| s.dng.lj92_predictor = u8::try_from(n).unwrap_or(u8::MAX))
        },
        inactive: |s| {
            dng_only(s).or_else(|| {
                (s.dng.compression != DngCodec::Lj92).then_some("Applies to LJ92 compression")
            })
        },
    },
    Field {
        id: "dng-jxl-distance",
        label: "JPEG XL distance",
        group: Group::Dng,
        help: "Butteraugli distance: 0 is mathematically lossless modular; values > 0 use lossy 16-bit XYB compression (0.5–1.5 is high quality).",
        kind: |_| Kind::Float {
            min: 0.,
            max: 25.,
            log: false,
            slider: Some((0., 3.)),
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Float(vkraw_core::backend::widen(s.dng.jxl_distance)),
        set: |s, v| v.float().map(|v| s.dng.jxl_distance = v as f32),
        inactive: |s| {
            dng_only(s).or_else(|| {
                (s.dng.compression != DngCodec::Jxl).then_some("Applies to JPEG XL compression")
            })
        },
    },
    Field {
        id: "dng-jxl-effort",
        label: "JPEG XL effort",
        group: Group::Dng,
        help: "Encoder effort from 1 (fastest) to 9 (smallest). 3 is the lossless speed/size sweet spot.",
        kind: |_| Kind::Integer {
            min: 1,
            max: 9,
            auto: None,
            slider: Some((1., 9.)),
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Integer(Some(s.dng.jxl_effort.into())),
        set: |s, v| {
            v.integer()?
                .map(|n| s.dng.jxl_effort = u8::try_from(n).unwrap_or(u8::MAX))
        },
        inactive: |s| {
            dng_only(s).or_else(|| {
                (s.dng.compression != DngCodec::Jxl).then_some("Applies to JPEG XL compression")
            })
        },
    },
    Field {
        id: "dng-jxl-decode-speed",
        label: "JPEG XL decode speed",
        group: Group::Dng,
        help: "Decoding speed tier for lossy JPEG XL (1–4; 4 decodes fastest).",
        kind: |_| Kind::Integer {
            min: 1,
            max: 4,
            auto: None,
            slider: Some((1., 4.)),
        },
        unit: "",
        advanced: true,
        hidden: false,
        get: |s| Value::Integer(Some(s.dng.jxl_decode_speed.into())),
        set: |s, v| {
            v.integer()?
                .map(|n| s.dng.jxl_decode_speed = u8::try_from(n).unwrap_or(u8::MAX))
        },
        inactive: |s| {
            dng_only(s).or_else(|| {
                (s.dng.compression != DngCodec::Jxl || s.dng.jxl_distance == 0.0)
                    .then_some("Applies to lossy JPEG XL (distance > 0)")
            })
        },
    },
    Field {
        id: "dng-bit-depth",
        label: "Bit depth",
        group: Group::Dng,
        help: "Target sample bit depth. Source keeps the original bit depth and LinearizationTable. Lower bit depths apply an automatic shadow-preserving log curve to save space.",
        kind: |_| {
            Kind::Choice(vec![
                choice(
                    DngBitDepth::Source.id(),
                    "Source",
                    "Keep original bit depth and samples.",
                ),
                choice(DngBitDepth::Bits16.id(), "16-bit", "16-bit sensor samples."),
                choice(DngBitDepth::Bits14.id(), "14-bit", "14-bit sensor samples."),
                choice(DngBitDepth::Bits12.id(), "12-bit", "12-bit sensor samples."),
                choice(
                    DngBitDepth::Bits10.id(),
                    "10-bit",
                    "10-bit log sensor samples.",
                ),
            ])
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.dng.bit_depth.id().into()),
        set: |s, v| {
            find(&DngBitDepth::ALL, DngBitDepth::id, &v.choice()?).map(|b| s.dng.bit_depth = b)
        },
        inactive: dng_quant_off,
    },
    Field {
        id: "dng-linearization",
        label: "Linearization",
        group: Group::Dng,
        help: "Linearization table mode: Log uses a shadow-preserving XLog table when reducing bit depth (keeping linear when the range fits); Linear writes linear samples with no LinearizationTable; Source keeps the source file's LinearizationTable and raw codes verbatim.",
        kind: |_| {
            Kind::Choice(vec![
                choice(
                    DngLinearization::Log.id(),
                    "Log",
                    "Shadow-preserving XLog when reducing bit depth; linear when the range fits.",
                ),
                choice(
                    DngLinearization::Linear.id(),
                    "Linear",
                    "Linear samples with no LinearizationTable.",
                ),
                choice(
                    DngLinearization::Source.id(),
                    "Source",
                    "Use the source file's LinearizationTable and raw codes verbatim.",
                ),
            ])
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.dng.linearization.id().into()),
        set: |s, v| {
            find(&DngLinearization::ALL, DngLinearization::id, &v.choice()?)
                .map(|l| s.dng.linearization = l)
        },
        inactive: dng_quant_off,
    },
    Field {
        id: "dng-baseline-exposure",
        label: "Write clip exposure to BaselineExposure",
        group: Group::Dng,
        help: "Write each clip's resolved vkraw exposure into the DNG BaselineExposure tag (50730) without altering raw sensor pixels. Off preserves the source tag.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.dng.baseline_exposure),
        set: |s, v| v.bool().map(|b| s.dng.baseline_exposure = b),
        inactive: dng_only,
    },
    Field {
        id: "dng-preserve-names",
        label: "Keep original DNG folders and filenames",
        group: Group::Dng,
        help: "Mirror source folders and preserve DNG filenames and extension case verbatim (keeps SPP_metadata.xmp references intact). Clip containers (MLV, ProRes RAW) still use the default sequence naming.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.dng.preserve_names),
        set: |s, v| v.bool().map(|b| s.dng.preserve_names = b),
        inactive: dng_only,
    },
    Field {
        id: "dng-copy-sidecars",
        label: "Copy sidecar files",
        group: Group::Dng,
        help: "Copy recognized sidecar files (.wav, .xmp, .gcsv, .json, .pp3, .cube, .txt) into the output folder alongside recompressed DNGs.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.dng.copy_sidecars),
        set: |s, v| v.bool().map(|b| s.dng.copy_sidecars = b),
        inactive: dng_only,
    },
    Field {
        id: "dng-thumbnail",
        label: "Embed RGB thumbnail",
        group: Group::Dng,
        help: "Write an embedded RGB thumbnail into IFD0. Off by default for smaller files and faster encoding.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: true,
        hidden: false,
        get: |s| Value::Bool(s.dng.thumbnail),
        set: |s, v| v.bool().map(|b| s.dng.thumbnail = b),
        inactive: dng_only,
    },
    Field {
        id: "dng-preview",
        label: "Embed JPEG preview",
        group: Group::Dng,
        help: "Write an embedded JPEG preview SubIFD. Off by default for smaller files and faster encoding.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: true,
        hidden: false,
        get: |s| Value::Bool(s.dng.preview),
        set: |s, v| v.bool().map(|b| s.dng.preview = b),
        inactive: dng_only,
    },
    Field {
        id: "existing",
        label: "Replace existing files",
        group: Group::Output,
        help: "Write a new file atomically over an existing output. Off keeps existing files and skips their inputs.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.existing == Existing::Replace),
        set: |s, v| {
            v.bool().map(|replace| {
                s.existing = if replace {
                    Existing::Replace
                } else {
                    Existing::Skip
                }
            })
        },
        inactive: applies,
    },
    Field {
        id: "capture-time",
        label: "Set modified time to capture time",
        group: Group::Output,
        help: "Give each output file the capture time its source records as its modification time, read as local time. A source that records no date and time keeps the time the file was written. A movie takes the time its first frame was captured.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.capture_time),
        set: |s, v| v.bool().map(|b| s.capture_time = b),
        inactive: applies,
    },
    Field {
        id: "sequence-name",
        label: "Sequence name",
        group: Group::Output,
        help: "Output name of each image-sequence frame, replacing its source folder and file name: {name} is the clip or sequence name, {dir} the source folder, {width} and {height} the recorded resolution, and %05d or ##### the zero-padded frame number. The file format adds its extension. Use '/' for folders; {name}.%05d writes beside the source folder.",
        kind: |_| Kind::Text,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Text(s.sequence_name.clone()),
        set: |s, v| v.text().map(|t| s.sequence_name = t),
        inactive: image_files_only,
    },
    Field {
        id: "start-frame",
        label: "Start frame",
        group: Group::Output,
        help: "Number of each sequence's first frame (default 1001). Auto keeps file sequences' own numbers and starts clips at 1001.",
        kind: |_| Kind::Integer {
            min: 0,
            max: u32::MAX as u64,
            auto: Some("Auto"),
            slider: None,
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Integer(s.start_frame),
        set: |s, v| v.integer().map(|n| s.start_frame = n),
        inactive: image_files_only,
    },
    Field {
        id: "pixel-aspect",
        label: "Pixel aspect ratio",
        group: Group::Output,
        help: "The width over the height of a stored pixel, 2 for a 2x anamorphic lens. Pixels are never resampled: the viewer shows them stretched and EXRs (pixelAspectRatio) and ProRes movies (pasp) record the ratio. Auto takes the ratio the source records (Blackmagic RAW anamorphic squeeze, DNG DefaultScale, MLV sensor readout), 1 when it records none.",
        kind: |_| {
            Kind::Choice(vec![
                choice(
                    PixelAspectMode::Auto.id(),
                    "Auto",
                    "The source's recorded ratio, or square pixels.",
                ),
                choice(
                    PixelAspectMode::Custom.id(),
                    "Custom",
                    "For footage shot anamorphic whose files do not say so.",
                ),
            ])
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.pixel_aspect.id().into()),
        set: |s, v| {
            find(&PixelAspectMode::ALL, PixelAspectMode::id, &v.choice()?)
                .map(|m| s.pixel_aspect = m)
        },
        inactive: applies,
    },
    Field {
        id: "pixel-aspect-ratio",
        label: "Custom ratio",
        group: Group::Output,
        help: "The lens squeeze, as the camera holds it: a frame turned a quarter by its orientation gets the reciprocal.",
        kind: |_| Kind::Float {
            min: *PixelAspect::RANGE.start(),
            max: *PixelAspect::RANGE.end(),
            log: false,
            slider: Some((0.5, 3.)),
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Float(s.pixel_aspect_ratio),
        set: |s, v| v.float().map(|v| s.pixel_aspect_ratio = v),
        inactive: |s| {
            (s.pixel_aspect != PixelAspectMode::Custom).then_some("Applies to a custom ratio")
        },
    },
    Field {
        id: "crop-aspect",
        label: "Crop to aspect",
        group: Group::Framing,
        help: "Crop every frame to a centred rectangle of the aspect ratio below (2.39 for scope), within the sensor crop and after orientation. Anamorphic pixels count at their displayed width.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.framing.crop_aspect == CropAspectMode::Custom),
        set: |s, v| {
            v.bool().map(|on| {
                s.framing.crop_aspect = if on {
                    CropAspectMode::Custom
                } else {
                    CropAspectMode::Off
                };
            })
        },
        inactive: framed,
    },
    Field {
        id: "crop-aspect-ratio",
        label: "Aspect ratio",
        group: Group::Framing,
        help: "Displayed width over height: 1.78 for 16:9, 2.39 for scope.",
        kind: |_| Kind::Float {
            min: *Framing::CROP_ASPECT_RANGE.start(),
            max: *Framing::CROP_ASPECT_RANGE.end(),
            log: false,
            slider: Some((1., 3.)),
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Float(s.framing.crop_aspect_ratio),
        set: |s, v| v.float().map(|v| s.framing.crop_aspect_ratio = v),
        inactive: |s| {
            framed(s).or_else(|| {
                (s.framing.crop_aspect != CropAspectMode::Custom)
                    .then_some("Applies when cropping to an aspect ratio")
            })
        },
    },
    Field {
        id: "square-pixels",
        label: "Square pixels",
        group: Group::Framing,
        help: "Stretch anamorphic frames to their displayed shape, widening (or heightening) them by the pixel aspect ratio, and record square pixels: for players that ignore the declared ratio.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.framing.square_pixels),
        set: |s, v| v.bool().map(|b| s.framing.square_pixels = b),
        inactive: framed,
    },
    Field {
        id: "resize",
        label: "Resize",
        group: Group::Framing,
        help: "Resample to a new size of the same shape. EXRs resample their scene-linear RGB; ProRes and JPEG their colorspace's log codes, before the LUT.",
        kind: |_| Kind::Bool,
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Bool(s.framing.resize != ResizeMode::Native),
        set: |s, v| {
            v.bool().map(|on| {
                s.framing.resize = if on {
                    s.framing.resize_method.mode()
                } else {
                    ResizeMode::Native
                };
            })
        },
        inactive: framed,
    },
    Field {
        id: "resize-method",
        label: "Resize method",
        group: Group::Framing,
        help: "How the resampled output size is specified: by scale factor or by long edge in pixels.",
        kind: |_| {
            Kind::Choice(vec![
                choice(
                    ResizeMethod::Scale.id(),
                    "Scale",
                    "Both dimensions times a factor.",
                ),
                choice(
                    ResizeMethod::LongEdge.id(),
                    "Long edge",
                    "The longer dimension in pixels.",
                ),
            ])
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| {
            let method = match s.framing.resize {
                ResizeMode::Scale => ResizeMethod::Scale,
                ResizeMode::LongEdge => ResizeMethod::LongEdge,
                ResizeMode::Native => s.framing.resize_method,
            };
            Value::Choice(method.id().into())
        },
        set: |s, v| {
            find(&ResizeMethod::ALL, ResizeMethod::id, &v.choice()?).map(|m| {
                s.framing.resize_method = m;
                if s.framing.resize != ResizeMode::Native {
                    s.framing.resize = m.mode();
                }
            })
        },
        inactive: |s| {
            framed(s).or_else(|| {
                (s.framing.resize == ResizeMode::Native).then_some("Enable Resize to use")
            })
        },
    },
    Field {
        id: "resize-scale",
        label: "Scale",
        group: Group::Framing,
        help: "The factor both dimensions are multiplied by, up to 4.",
        kind: |_| Kind::Float {
            min: 0.01,
            max: Resize::MAX_SCALE,
            log: true,
            slider: Some((0.1, 2.)),
        },
        unit: "×",
        advanced: false,
        hidden: false,
        get: |s| Value::Float(s.framing.resize_scale),
        set: |s, v| v.float().map(|v| s.framing.resize_scale = v),
        inactive: |s| {
            framed(s).or_else(|| {
                (s.framing.resize != ResizeMode::Scale).then_some("Applies to a scaled size")
            })
        },
    },
    Field {
        id: "resize-long-edge",
        label: "Long edge",
        group: Group::Framing,
        help: "The longer dimension, in pixels.",
        kind: |_| Kind::Integer {
            min: 1,
            max: Resize::MAX_LONG_EDGE as u64,
            auto: None,
            slider: None,
        },
        unit: "px",
        advanced: false,
        hidden: false,
        get: |s| Value::Integer(Some(s.framing.resize_long_edge)),
        set: |s, v| v.integer()?.map(|n| s.framing.resize_long_edge = n),
        inactive: |s| {
            framed(s).or_else(|| {
                (s.framing.resize != ResizeMode::LongEdge).then_some("Applies to a long-edge size")
            })
        },
    },
    Field {
        id: "resize-filter",
        label: "Filter",
        group: Group::Framing,
        help: "The resampling filter.",
        kind: |_| {
            Kind::Choice(vec![
                choice(
                    Filter::Lanczos2.name(),
                    Filter::Lanczos2.label(),
                    "Sharp; can ring slightly at hard edges, and undershoot below zero in an EXR.",
                ),
                choice(
                    Filter::BlackmanHarris.name(),
                    Filter::BlackmanHarris.label(),
                    "Softer and never negative, so it cannot ring (OpenImageIO's width, 3 pixels).",
                ),
            ])
        },
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.framing.resize_filter.clone()),
        set: |s, v| {
            let c = v.choice()?;
            Filter::parse(&c).ok().map(|_| s.framing.resize_filter = c)
        },
        inactive: resampled,
    },
    Field {
        id: "backend",
        label: "Backend",
        group: Group::Performance,
        help: "Auto uses the GPU when available, otherwise the CPU. CFA export always uses the CPU.",
        kind: |_| Kind::Choice(BackendChoice::ALL.map(backend_choice).to_vec()),
        unit: "",
        advanced: false,
        hidden: false,
        get: |s| Value::Choice(s.backend.id().into()),
        set: |s, v| {
            find(&BackendChoice::ALL, BackendChoice::id, &v.choice()?).map(|b| s.backend = b)
        },
        inactive: cpu_only,
    },
    Field {
        id: "parallel",
        label: "Frames in flight",
        group: Group::Performance,
        help: "Most frames processed at once, also limited by the memory budget.",
        kind: |_| Kind::Integer {
            min: 1,
            max: 64,
            auto: None,
            slider: Some((1., 16.)),
        },
        unit: "",
        advanced: true,
        hidden: false,
        get: |s| Value::Integer(Some(s.parallel as u64)),
        set: |s, v| v.integer()?.map(|n| s.parallel = n as usize),
        inactive: applies,
    },
    Field {
        id: "threads",
        label: "CPU threads",
        group: Group::Performance,
        help: "Worker threads; Auto uses every logical CPU.",
        kind: |_| Kind::Integer {
            min: 1,
            max: 4096,
            auto: Some("Auto"),
            slider: None,
        },
        unit: "",
        advanced: true,
        hidden: false,
        get: |s| Value::Integer(s.threads.map(|n| n as u64)),
        set: |s, v| v.integer().map(|n| s.threads = n.map(|n| n as usize)),
        inactive: applies,
    },
    Field {
        id: "memory-limit",
        label: "Host memory",
        group: Group::Performance,
        help: "Auto keeps 20% of available memory free. K/M/G/T and KiB/MiB/GiB/TiB are powers of 1024; KB/MB/GB/TB powers of 1000.",
        kind: |_| Kind::Size,
        unit: "",
        advanced: true,
        hidden: false,
        get: |s| Value::Size(s.memory_limit),
        set: |s, v| match v {
            Value::Size(n) => {
                s.memory_limit = n;
                Some(())
            }
            _ => None,
        },
        inactive: applies,
    },
    Field {
        id: "gpu-memory-limit",
        label: "GPU memory",
        group: Group::Performance,
        help: "Default uses the backend's device policy; Auto follows the memory that is free; or a size.",
        kind: |_| Kind::GpuSize,
        unit: "",
        advanced: true,
        hidden: false,
        get: |s| Value::Gpu(s.gpu_memory_limit),
        set: |s, v| match v {
            Value::Gpu(g) => {
                s.gpu_memory_limit = g;
                Some(())
            }
            _ => None,
        },
        inactive: |s| {
            cpu_only(s).or_else(|| {
                (s.backend == BackendChoice::Cpu).then_some("Applies to the Auto and GPU backends")
            })
        },
    },
    Field {
        id: "encoder-blocks",
        label: "Encoder blocks",
        group: Group::Performance,
        help: "Concurrent EXR compression blocks; Auto chooses from workers and the memory budget.",
        kind: |_| Kind::Integer {
            min: 1,
            max: 4096,
            auto: Some("Auto"),
            slider: None,
        },
        unit: "",
        advanced: true,
        hidden: false,
        get: |s| Value::Integer(s.encoder_blocks.map(|n| n as u64)),
        set: |s, v| {
            v.integer()
                .map(|n| s.encoder_blocks = n.map(|n| n as usize))
        },
        inactive: exr_only,
    },
];
fn field(id: &str) -> Option<&'static Field> {
    FIELDS.iter().find(|f| f.id == id)
}

/// A registered algorithm's or highlight method's own setting, by its
/// `algorithm.<name>.<setting>` or `highlight.<name>.<setting>` id.
#[derive(Clone, Copy)]
enum Owned<'a> {
    Algorithm(&'a str, &'a str),
    Highlight(&'a str, &'a str),
}
impl<'a> Owned<'a> {
    fn parse(id: &'a str) -> Option<Self> {
        if let Some((name, setting)) = id
            .strip_prefix("algorithm.")
            .and_then(|r| r.split_once('.'))
        {
            return Some(Self::Algorithm(name, setting));
        }
        let (name, setting) = id.strip_prefix("highlight.")?.split_once('.')?;
        Some(Self::Highlight(name, setting))
    }
    fn setting(self, registries: &Registries) -> Option<vkraw_core::backend::Setting> {
        let (settings, id) = match self {
            Self::Algorithm(name, id) => (registries.algorithm(name)?.settings(), id),
            Self::Highlight(name, id) => (registries.highlight(name)?.settings(), id),
        };
        settings.iter().find(|s| s.id == id).copied()
    }
}

/// Whether the GUI hides a field when it is inactive (dependent sub-parameters)
/// or keeps it visible and disabled with an explanation (top-level controls).
pub fn inactive_behavior(id: &str) -> InactiveBehavior {
    if Owned::parse(id).is_some() {
        return InactiveBehavior::Hide;
    }
    match id {
        "hot-pixel-color-difference"
        | "hot-pixel-threshold"
        | "axial-ca-radius"
        | "axial-ca-mode"
        | "axial-ca-sharp-gate"
        | "cfa-level"
        | "cfa-layout"
        | "cfa-clip-normalize"
        | "sharpen"
        | "wb-gains"
        | "wb-kelvin"
        | "wb-tint"
        | "clip-exposure-ev"
        | "gamut-builtin"
        | "gamut-primaries"
        | "gamut-matrix"
        | "dwa-level"
        | "lj2k-quality"
        | "dng-lj92-predictor"
        | "dng-jxl-distance"
        | "dng-jxl-effort"
        | "dng-jxl-decode-speed"
        | "dng-bit-depth"
        | "dng-linearization"
        | "sequence-name"
        | "start-frame"
        | "lut-output"
        | "pixel-aspect-ratio"
        | "crop-aspect-ratio"
        | "resize-method"
        | "resize-scale"
        | "resize-long-edge"
        | "resize-filter" => InactiveBehavior::Hide,
        _ => InactiveBehavior::Disable,
    }
}

/// Every setting: the fixed ones in table order, with each registered
/// algorithm's settings before the post-filter (lowpass, sharpen) that runs
/// after demosaicing, then each highlight method's own settings.
pub fn descriptors(registries: &Registries) -> Vec<Descriptor> {
    let defaults = Settings::default();
    let mut list: Vec<_> = FIELDS
        .iter()
        .map(|f| Descriptor {
            id: f.id.into(),
            label: f.label.into(),
            group: f.group,
            help: f.help.into(),
            kind: (f.kind)(registries),
            default: (f.get)(&defaults),
            unit: f.unit,
            advanced: f.advanced,
            hidden: f.hidden,
            inactive_behavior: inactive_behavior(f.id),
        })
        .collect();
    let owned =
        |id: String, owner: String, setting: &vkraw_core::backend::Setting, group| Descriptor {
            id,
            label: format!("{owner} {}", setting.label.to_lowercase()),
            group,
            help: setting.help.into(),
            kind: setting_kind(setting),
            default: setting_value(setting, setting.default),
            unit: setting.unit,
            advanced: false,
            hidden: false,
            inactive_behavior: InactiveBehavior::Hide,
        };
    for algorithm in registries.algorithms {
        for setting in algorithm.settings() {
            list.push(owned(
                format!("algorithm.{}.{}", algorithm.name(), setting.id),
                fallback(algorithm.name(), algorithm.label()),
                setting,
                Group::Demosaic,
            ));
        }
    }
    for id in ["lowpass", "sharpen"] {
        if let Some(index) = list.iter().position(|d| d.id == id) {
            let descriptor = list.remove(index);
            list.push(descriptor);
        }
    }
    for method in registries.highlights {
        for setting in method.settings() {
            list.push(Descriptor {
                // Look controls stay visible; solver budgets and guidance are advanced.
                advanced: !matches!(setting.id, "extrapolate" | "threshold"),
                ..owned(
                    format!("highlight.{}.{}", method.name(), setting.id),
                    fallback(method.name(), method.label()),
                    setting,
                    Group::Highlights,
                )
            });
        }
    }
    list
}

/// Parse a list typed as on the command line: `count` finite numbers
/// separated by spaces or commas.
pub fn parse_list(text: &str, count: usize) -> Result<Vec<f64>, String> {
    let values = list_items(text)
        .ok_or("a value is missing between commas")?
        .into_iter()
        .map(|v| {
            v.parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("'{v}' is not a finite number"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if values.len() != count {
        return Err(format!(
            "expected {count} values separated by spaces or commas, got {}",
            values.len()
        ));
    }
    Ok(values)
}
/// The items of a list typed as on the command line, separated by spaces
/// or commas; None when a value is missing between commas.
pub(crate) fn list_items(text: &str) -> Option<Vec<&str>> {
    let text = text.trim();
    if text.contains(',') && text.split(',').any(|part| part.trim().is_empty()) {
        return None;
    }
    Some(
        text.split(|c: char| c == ',' || c.is_whitespace())
            .filter(|v| !v.is_empty())
            .collect(),
    )
}
/// A list as [`parse_list`] reads it back, with full precision.
pub fn format_list(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}
impl Settings {
    /// The current value bound to a descriptor id.
    pub fn get(&self, registries: &Registries, id: &str) -> Option<Value> {
        if let Some(field) = field(id) {
            return Some((field.get)(self));
        }
        let owned = Owned::parse(id)?;
        let setting = owned.setting(registries)?;
        let value = match owned {
            Owned::Algorithm(name, _) => self.algorithm_value(name, &setting),
            Owned::Highlight(name, _) => self.highlight_value(name, &setting),
        };
        Some(setting_value(&setting, value))
    }
    /// Store `value` for a descriptor. Type and choice membership are checked
    /// here, choices ignoring ASCII case and stored by their listed id;
    /// ranges and combinations are validated by [`Settings::resolve`].
    pub fn set(&mut self, registries: &Registries, id: &str, value: Value) -> Result<(), String> {
        if let Some(field) = field(id) {
            let value = match ((field.kind)(registries), value) {
                (Kind::Choice(choices), Value::Choice(c)) => Value::Choice(
                    choices
                        .into_iter()
                        .find(|choice| choice.id.eq_ignore_ascii_case(&c))
                        .ok_or_else(|| format!("unknown choice {c} for {id}"))?
                        .id,
                ),
                (_, value) => value,
            };
            return (field.set)(self, value).ok_or_else(|| format!("wrong value type for {id}"));
        }
        let unknown = || format!("unknown setting {id}");
        let owned = Owned::parse(id).ok_or_else(unknown)?;
        let setting = owned.setting(registries).ok_or_else(unknown)?;
        let number = setting_number(id, &setting, value)?;
        match owned {
            Owned::Algorithm(name, setting) => self.set_algorithm_value(name, setting, number),
            Owned::Highlight(name, setting) => self.set_highlight_value(name, setting, number),
        }
        Ok(())
    }
    /// [`Self::inactive`] for a viewer showing a frame stored as `viewed`:
    /// an RGB source arrives demosaiced, so vkraw's demosaic settings do not
    /// apply to it. None (no frame viewed, the command line) adds nothing.
    pub fn inactive_for(&self, id: &str, viewed: Option<Layout>) -> Inactive {
        self.inactive(id).or_else(|| {
            let mosaic_only =
                MOSAIC_ONLY.contains(&id) || matches!(Owned::parse(id), Some(Owned::Algorithm(..)));
            (viewed == Some(Layout::Rgb) && mosaic_only).then_some(
                "This source is stored demosaiced (RGB); the demosaic settings do not apply",
            )
        })
    }
    /// None when `id` (a descriptor id) applies, otherwise the reason.
    pub fn inactive(&self, id: &str) -> Inactive {
        if let Some(field) = field(id) {
            return (field.inactive)(self);
        }
        match Owned::parse(id)? {
            Owned::Algorithm(name, _) => {
                if self.mode != Mode::Developed {
                    return Some("CFA export bypasses demosaicing");
                }
                if let Some(reason) = dng_bypasses(self) {
                    return Some(reason);
                }
                if let Some(reason) = decoder_downscales(self) {
                    return Some(reason);
                }
                (name != self.algorithm).then_some("Only configures its own algorithm")
            }
            Owned::Highlight(name, _) => {
                if self.mode != Mode::Developed {
                    return Some("CFA export bypasses highlight reconstruction");
                }
                if let Some(reason) = dng_bypasses(self) {
                    return Some(reason);
                }
                (name != self.highlight).then_some("Only configures its own highlight method")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lists_parse_like_the_command_line() {
        let rec709 = [0.64, 0.33, 0.3, 0.6, 0.15, 0.06, 0.3127, 0.329];
        for text in [
            "0.64 0.33 0.3 0.6 0.15 0.06 0.3127 0.329",
            "0.64,0.33,0.3,0.6,0.15,0.06,0.3127,0.329",
            " 0.64, 0.33 0.3,  0.6 0.15 0.06 0.3127 0.329 ",
        ] {
            assert_eq!(parse_list(text, 8).unwrap(), rec709);
        }
        assert_eq!(parse_list(&format_list(&rec709), 8).unwrap(), rec709);
        assert!(
            parse_list("0.64 0.33", 8)
                .unwrap_err()
                .contains("expected 8 values")
        );
        assert!(
            parse_list("0.64 x 0.3 0.6 0.15 0.06 0.3127 0.329", 8)
                .unwrap_err()
                .contains("'x'")
        );
        assert!(parse_list("1,,2,3,4,5,6,7,8", 9).is_err());
        assert!(parse_list("inf 0 0 0 0 0 0 0", 8).is_err());
    }
    #[test]
    fn every_descriptor_round_trips_its_default_and_resolves() {
        let registries = Registries::BUILTIN;
        let list = descriptors(&registries);
        let mut ids = std::collections::HashSet::new();
        for d in &list {
            assert!(ids.insert(d.id.clone()), "duplicate {}", d.id);
            let mut s = Settings::default();
            s.set(&registries, &d.id, d.default.clone()).unwrap();
            assert_eq!(
                s.get(&registries, &d.id).as_ref(),
                Some(&d.default),
                "{}",
                d.id
            );
            s.resolve(&registries).unwrap();
            if let Kind::Choice(choices) = &d.kind {
                for c in choices {
                    let mut s = Settings::default();
                    s.set(&registries, &d.id, Value::Choice(c.id.to_lowercase()))
                        .unwrap();
                    assert_eq!(s.get(&registries, &d.id), Some(Value::Choice(c.id.clone())));
                    s.set(&registries, &d.id, Value::Choice(c.id.clone()))
                        .unwrap();
                    assert_eq!(s.get(&registries, &d.id), Some(Value::Choice(c.id.clone())));
                }
                assert!(
                    s.set(&registries, &d.id, Value::Choice("no-such".into()))
                        .is_err(),
                    "{}",
                    d.id
                );
            }
        }
        // Every registered capability is offered.
        let choices = |id: &str| match &list.iter().find(|d| d.id == id).unwrap().kind {
            Kind::Choice(c) => c.iter().map(|c| c.id.clone()).collect::<Vec<_>>(),
            _ => panic!(),
        };
        assert_eq!(
            choices("algorithm"),
            ["dmod", "dwi", "gdwi", "mlri", "mhc", "ri", "half", "halfcd"]
        );
        assert_eq!(choices("highlight"), ["rhi", "gainmatch", "off"]);
        assert_eq!(choices("demosaic-transfer"), ["log", "linear"]);
        assert_eq!(
            choices("compression"),
            [
                "dwaa", "dwab", "piz", "zips", "zip", "htj2k32", "htj2k256", "lj2k"
            ]
        );
        assert_eq!(choices("gamut-builtin").len(), Gamut::BUILTIN_NAMES.len());
        for id in [
            "lowpass",
            "sharpen",
            "algorithm.dmod.diag",
            "highlight.rhi.iterations",
            "highlight.rhi.tolerance",
            "highlight.rhi.color-spread",
            "highlight.rhi.threshold",
            "highlight.rhi.neutralize",
            "highlight.rhi.prevent-descent",
            "highlight.rhi.extrapolate",
            "highlight.gainmatch.luminance-threshold",
            "highlight.gainmatch.chrominance-threshold",
        ] {
            assert!(ids.contains(id), "{id}");
        }
        assert!(list.iter().any(|d| d.matches("extrapolate")));
    }
    #[test]
    fn resolve_describes_results_by_descriptor_ids() {
        let registries = Registries::BUILTIN;
        let ids: Vec<_> = descriptors(&registries).into_iter().map(|d| d.id).collect();
        let mut developed = Settings {
            hot_pixels: true,
            compression: "dwaa".into(),
            ..Default::default()
        };
        developed.white_balance.mode = WhiteBalanceMode::Kelvin;
        let mut gains = developed.clone();
        gains.white_balance.mode = WhiteBalanceMode::Gains;
        let cfa = Settings {
            mode: Mode::Cfa,
            cfa_level: 4,
            cfa_layout: Some("RGGB".into()),
            ..Default::default()
        };
        for s in [developed, gains, cfa] {
            let e = s.resolve(&registries).unwrap();
            for (id, _) in e.processing.iter().chain(&e.export) {
                assert!(ids.contains(id), "{id}");
            }
        }
    }
    #[test]
    fn inactive_behavior_and_crop_aspect_checkbox() {
        let registries = Registries::BUILTIN;
        let list = descriptors(&registries);
        let find = |id: &str| list.iter().find(|d| d.id == id).unwrap();

        let crop_aspect = find("crop-aspect");
        assert!(matches!(crop_aspect.kind, Kind::Bool));
        assert_eq!(crop_aspect.default, Value::Bool(false));
        assert_eq!(crop_aspect.inactive_behavior, InactiveBehavior::Disable);

        let mut s = Settings::default();
        s.set(&registries, "crop-aspect", Value::Bool(true))
            .unwrap();
        assert_eq!(s.framing.crop_aspect, CropAspectMode::Custom);
        assert_eq!(s.get(&registries, "crop-aspect"), Some(Value::Bool(true)));
        s.set(&registries, "crop-aspect", Value::Bool(false))
            .unwrap();
        assert_eq!(s.framing.crop_aspect, CropAspectMode::Off);
        assert_eq!(s.get(&registries, "crop-aspect"), Some(Value::Bool(false)));

        let resize = find("resize");
        assert!(matches!(resize.kind, Kind::Bool));
        assert_eq!(resize.default, Value::Bool(false));
        assert_eq!(resize.inactive_behavior, InactiveBehavior::Disable);
        let resize_method = find("resize-method");
        let Kind::Choice(ref methods) = resize_method.kind else {
            panic!("resize-method should be a choice");
        };
        assert_eq!(
            methods.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(),
            ["scale", "long-edge"]
        );
        s.set(&registries, "resize", Value::Bool(true)).unwrap();
        assert_eq!(s.framing.resize, ResizeMode::Scale);
        s.set(
            &registries,
            "resize-method",
            Value::Choice("long-edge".into()),
        )
        .unwrap();
        assert_eq!(s.framing.resize, ResizeMode::LongEdge);
        s.set(&registries, "resize", Value::Bool(false)).unwrap();
        assert_eq!(s.framing.resize, ResizeMode::Native);
        s.set(&registries, "resize", Value::Bool(true)).unwrap();
        assert_eq!(
            s.framing.resize,
            ResizeMode::LongEdge,
            "re-enabling Resize restores the chosen method"
        );

        for id in [
            "sharpen",
            "wb-gains",
            "wb-kelvin",
            "wb-tint",
            "gamut-primaries",
            "gamut-matrix",
            "crop-aspect-ratio",
            "resize-method",
            "resize-scale",
            "resize-long-edge",
            "resize-filter",
            "lut-output",
            "sequence-name",
            "start-frame",
            "algorithm.dmod.diag",
            "highlight.rhi.iterations",
        ] {
            assert_eq!(
                find(id).inactive_behavior,
                InactiveBehavior::Hide,
                "{id} should hide when inactive"
            );
        }
        for id in [
            "algorithm",
            "highlight",
            "white-balance",
            "gamut",
            "format",
            "apply-lut",
            "crop-aspect",
            "resize",
            "square-pixels",
        ] {
            assert_eq!(
                find(id).inactive_behavior,
                InactiveBehavior::Disable,
                "{id} should disable rather than hide when inactive"
            );
        }
    }
}
