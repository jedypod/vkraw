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
        BackendChoice, Crop, Existing, GamutMode, GpuMemory, Mode, SampleType, Settings,
        WhiteBalanceMode,
    },
};
use vkraw_core::{
    backend::SettingKind, color::gamut::Gamut, develop::CfaMode, image::BayerPattern,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Group {
    Sensor,
    Demosaic,
    Highlights,
    WhiteBalance,
    Gamut,
    Geometry,
    Cfa,
    Exr,
    Output,
    Performance,
}
impl Group {
    pub const ALL: [Self; 10] = [
        Self::Sensor,
        Self::Demosaic,
        Self::Highlights,
        Self::WhiteBalance,
        Self::Gamut,
        Self::Geometry,
        Self::Cfa,
        Self::Exr,
        Self::Output,
        Self::Performance,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Self::Sensor => "Sensor cleanup",
            Self::Demosaic => "Demosaic",
            Self::Highlights => "Highlights",
            Self::WhiteBalance => "White balance",
            Self::Gamut => "Output gamut",
            Self::Geometry => "Geometry",
            Self::Cfa => "CFA export",
            Self::Exr => "EXR",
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
                | Self::Gamut
                | Self::Cfa
        )
    }
}
/// Which work a change invalidates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Invalidation {
    /// Developed pixels: previews re-render.
    Processing,
    /// Encoder or existing-file policy: export planning only.
    Export,
    /// Scheduling resources: no pixels change.
    Resources,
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
        min_exclusive: bool,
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
    pub invalidation: Invalidation,
    /// Shown only when the group's advanced controls are open.
    pub advanced: bool,
    /// Not shown by front ends (hidden command-line options); still part of
    /// the settings model, presets and validation.
    pub hidden: bool,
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

/// Settings front ends do not show: they mirror hidden command-line options.
pub const HIDDEN: &[&str] = &["demosaic-transfer"];
/// Every setting, in presentation order.
/// A method or algorithm setting's control.
fn setting_kind(setting: &vkraw_core::backend::Setting) -> Kind {
    match setting.kind {
        SettingKind::Integer { min, max } => Kind::Integer {
            min,
            max,
            auto: None,
            slider: setting.slider,
        },
        SettingKind::Float {
            min,
            max,
            min_exclusive,
            log,
        } => Kind::Float {
            min,
            max,
            min_exclusive,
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
pub fn descriptors(registries: &Registries) -> Vec<Descriptor> {
    let defaults = Settings::default();
    let mut list = Vec::new();
    let mut add = |id: &str,
                   label: &str,
                   group: Group,
                   help: &str,
                   kind: Kind,
                   unit: &'static str,
                   invalidation: Invalidation,
                   advanced: bool| {
        let default = defaults
            .get(registries, id)
            .unwrap_or_else(|| panic!("no binding for {id}"));
        list.push(Descriptor {
            id: id.into(),
            label: label.into(),
            group,
            help: help.into(),
            kind,
            default,
            unit,
            invalidation,
            advanced,
            hidden: HIDDEN.contains(&id),
        });
    };
    use Invalidation::{Export, Processing, Resources};
    add(
        "hot-pixels",
        "Repair hot and cold pixels",
        Group::Sensor,
        vkraw_core::hot_pixels::TOOLTIP,
        Kind::Bool,
        "",
        Processing,
        false,
    );
    add(
        "hot-pixel-threshold",
        "Hot pixel threshold",
        Group::Sensor,
        vkraw_core::hot_pixels::THRESHOLD_TOOLTIP,
        Kind::Float {
            min: 0.,
            max: f32::MAX as f64,
            min_exclusive: false,
            log: false,
            slider: Some((0., 0.1)),
        },
        "",
        Processing,
        false,
    );
    add(
        "mode",
        "Export CFA",
        Group::Cfa,
        "Write the undemosaiced sensor mosaic instead of developed RGB: each photosite in its own colour's channel, the other two zero. Bypasses highlight reconstruction and demosaicing; settings that do not apply are disabled.",
        Kind::Bool,
        "",
        Processing,
        false,
    );
    add(
        "cfa-level",
        "CFA level",
        Group::Cfa,
        "How much processing a CFA export applies; each level includes the previous ones.",
        Kind::Choice(
            CfaMode::ALL
                .iter()
                .map(|m| choice(&m.number().to_string(), m.label(), m.description()))
                .collect(),
        ),
        "",
        Processing,
        false,
    );
    add(
        "algorithm",
        "Algorithm",
        Group::Demosaic,
        "Demosaic algorithm; docs/ALGORITHMS.md compares them.",
        Kind::Choice(
            registries
                .algorithms
                .iter()
                .map(|a| choice(a.name(), &fallback(a.name(), a.label()), a.description()))
                .collect(),
        ),
        "",
        Processing,
        false,
    );
    add(
        "demosaic-transfer",
        "Interpolation transfer",
        Group::Demosaic,
        "Curve the mosaic is interpolated through, inverted after interpolation. Separate from the viewer's display gamma.",
        Kind::Choice(
            registries
                .transfers
                .iter()
                .map(|t| choice(t.name(), &fallback(t.name(), t.label()), t.description()))
                .collect(),
        ),
        "",
        Processing,
        true,
    );
    add(
        "highlight",
        "Method",
        Group::Highlights,
        "Highlight reconstruction for clipped photosites.",
        Kind::Choice(
            registries
                .highlights
                .iter()
                .map(|h| choice(h.name(), &fallback(h.name(), h.label()), h.description()))
                .collect(),
        ),
        "",
        Processing,
        false,
    );
    add(
        "lowpass",
        "Lowpass",
        Group::Demosaic,
        vkraw_core::postfilter::LOWPASS_HELP,
        Kind::Bool,
        "",
        Processing,
        false,
    );
    add(
        "sharpen",
        vkraw_core::postfilter::SHARPEN.label,
        Group::Demosaic,
        vkraw_core::postfilter::SHARPEN.help,
        setting_kind(&vkraw_core::postfilter::SHARPEN),
        "",
        Processing,
        false,
    );
    for algorithm in registries.algorithms {
        for setting in algorithm.settings() {
            let id = format!("algorithm.{}.{}", algorithm.name(), setting.id);
            let label = format!(
                "{} {}",
                fallback(algorithm.name(), algorithm.label()),
                setting.label.to_lowercase()
            );
            list.push(Descriptor {
                default: Settings::default()
                    .get(registries, &id)
                    .expect("algorithm binding"),
                id,
                label,
                group: Group::Demosaic,
                help: setting.help.into(),
                kind: setting_kind(setting),
                unit: setting.unit,
                invalidation: Processing,
                advanced: false,
                hidden: false,
            });
        }
    }
    for method in registries.highlights {
        for setting in method.settings() {
            let kind = setting_kind(setting);
            let id = format!("highlight.{}.{}", method.name(), setting.id);
            let label = format!(
                "{} {}",
                fallback(method.name(), method.label()),
                setting.label.to_lowercase()
            );
            let advanced = setting.id != "dome";
            list.push(Descriptor {
                default: Settings::default()
                    .get(registries, &id)
                    .expect("method binding"),
                id,
                label,
                group: Group::Highlights,
                help: setting.help.into(),
                kind,
                unit: setting.unit,
                invalidation: Processing,
                advanced,
                hidden: false,
            });
        }
    }
    let mut add = |id: &str,
                   label: &str,
                   group: Group,
                   help: &str,
                   kind: Kind,
                   unit: &'static str,
                   invalidation: Invalidation,
                   advanced: bool| {
        let default = defaults
            .get(registries, id)
            .unwrap_or_else(|| panic!("no binding for {id}"));
        list.push(Descriptor {
            id: id.into(),
            label: label.into(),
            group,
            help: help.into(),
            kind,
            default,
            unit,
            invalidation,
            advanced,
            hidden: HIDDEN.contains(&id),
        });
    };
    add(
        "white-balance",
        "Mode",
        Group::WhiteBalance,
        "Applied after the demosaic transfer is inverted.",
        Kind::Choice(vec![
            choice(
                "camera",
                "Camera (as shot)",
                "Each frame's recorded white balance.",
            ),
            choice("none", "None", "Camera RGB without white balance."),
            choice(
                "gains",
                "RGB gains",
                "Explicit multipliers, normalized so green is 1.",
            ),
            choice(
                "kelvin",
                "Kelvin and tint",
                "A correlated colour temperature and tint.",
            ),
        ]),
        "",
        Processing,
        false,
    );
    add(
        "wb-gains",
        "Gains (R G B)",
        Group::WhiteBalance,
        "Positive multipliers; normalized so green is 1.",
        Kind::Floats(3),
        "",
        Processing,
        false,
    );
    add(
        "wb-kelvin",
        "Temperature",
        Group::WhiteBalance,
        "Correlated colour temperature from 2000 to 50000 K.",
        Kind::Float {
            min: 2000.,
            max: 50000.,
            min_exclusive: false,
            log: true,
            slider: Some((2000., 12000.)),
        },
        "K",
        Processing,
        false,
    );
    add(
        "wb-tint",
        "Tint",
        Group::WhiteBalance,
        "Signed CIE 1960 delta uv; positive is greener. Kelvin mode only.",
        Kind::Float {
            min: -0.05,
            max: 0.05,
            min_exclusive: false,
            log: false,
            slider: Some((-0.02, 0.02)),
        },
        "Δuv",
        Processing,
        false,
    );
    add(
        "gamut",
        "Gamut",
        Group::Gamut,
        "Output RGB primaries. XYZ is stored in the RGB channels. The viewer shows these numbers without further conversion.",
        Kind::Choice(vec![
            choice("native", "Camera native", "Camera RGB, white balanced."),
            choice("builtin", "Built-in", "A registered working gamut."),
            choice(
                "primaries",
                "Custom primaries",
                "Eight xy chromaticities: rx ry gx gy bx by wx wy.",
            ),
            choice(
                "matrix",
                "Custom matrix",
                "A row-major 3×3 RGB-to-XYZ matrix whose white has Y=1.",
            ),
        ]),
        "",
        Processing,
        false,
    );
    add(
        "gamut-builtin",
        "Built-in gamut",
        Group::Gamut,
        "Registered output gamuts.",
        Kind::Choice(
            registries
                .gamuts
                .iter()
                .map(|g| choice(g, Gamut::builtin_label(g), ""))
                .collect(),
        ),
        "",
        Processing,
        false,
    );
    add(
        "gamut-primaries",
        "Primaries",
        Group::Gamut,
        "Eight xy chromaticities, rx ry gx gy bx by wx wy, separated by spaces or commas (as -g on the command line).",
        Kind::List(8),
        "",
        Processing,
        false,
    );
    add(
        "gamut-matrix",
        "RGB-to-XYZ matrix",
        Group::Gamut,
        "Nine row-major RGB-to-XYZ values separated by spaces or commas (as -g on the command line); the white (sum of columns) must have Y=1.",
        Kind::List(9),
        "",
        Processing,
        false,
    );
    add(
        "crop",
        "Crop",
        Group::Geometry,
        "Image area to keep, in output orientation.",
        Kind::Choice(
            Crop::ALL
                .iter()
                .map(|c| choice(c.id(), c.core().label(), ""))
                .collect(),
        ),
        "",
        Processing,
        false,
    );
    add(
        "ignore-orientation",
        "Ignore orientation",
        Group::Geometry,
        "Write the image as the sensor stored it, ignoring the camera's recorded orientation: no rotation or mirroring. The recorded value is still saved in the EXR metadata.",
        Kind::Bool,
        "",
        Processing,
        false,
    );
    add(
        "cfa-layout",
        "Layout",
        Group::Cfa,
        "Conform every CFA output to one Bayer layout by trimming up to one photosite per edge after orientation; never resampled.",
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
        ),
        "",
        Processing,
        false,
    );
    add(
        "cfa-clip-normalize",
        "Clip normalize",
        Group::Cfa,
        "Divide by the estimated sensor clip (the lowest colour), so the first channel to clip reaches 1; before white balance. Levels 2–4.",
        Kind::Bool,
        "",
        Processing,
        false,
    );
    add(
        "sample-type",
        "Precision",
        Group::Exr,
        "Channel precision. Half output does not imply half-precision processing.",
        Kind::Choice(vec![
            choice(
                "half",
                "Half (16-bit)",
                "Values above 65504 are rejected, not clamped.",
            ),
            choice("float", "Float (32-bit)", ""),
        ]),
        "",
        Export,
        false,
    );
    add(
        "compression",
        "Compression",
        Group::Exr,
        "DWAA is lossy; the others are lossless.",
        Kind::Choice(
            registries
                .compressions
                .iter()
                .map(|c| {
                    choice(
                        c.name(),
                        c.label(),
                        if c.lossy() { "Lossy" } else { "Lossless" },
                    )
                })
                .collect(),
        ),
        "",
        Export,
        false,
    );
    add(
        "dwa-level",
        "DWAA level",
        Group::Exr,
        "Higher values give smaller files with more loss.",
        Kind::Float {
            min: 0.,
            max: f32::MAX as f64,
            min_exclusive: false,
            log: false,
            slider: Some((0., 200.)),
        },
        "",
        Export,
        false,
    );
    add(
        "existing",
        "Replace existing files",
        Group::Output,
        "Write a new EXR atomically over an existing output. Off keeps existing files and skips their inputs.",
        Kind::Bool,
        "",
        Export,
        false,
    );
    add(
        "backend",
        "Backend",
        Group::Performance,
        "Auto uses a Vulkan GPU when available, otherwise the CPU. CFA export always uses the CPU.",
        Kind::Choice(vec![
            choice("auto", "Auto", "GPU when available, otherwise CPU."),
            choice("cpu", "CPU", ""),
            choice(
                "gpu",
                "GPU (Vulkan)",
                "Fails if no Vulkan device initializes.",
            ),
        ]),
        "",
        Processing,
        false,
    );
    add(
        "parallel",
        "Frames in flight",
        Group::Performance,
        "Most frames processed at once, also limited by the memory budget.",
        Kind::Integer {
            min: 1,
            max: 64,
            auto: None,
            slider: Some((1., 16.)),
        },
        "",
        Resources,
        true,
    );
    add(
        "threads",
        "CPU threads",
        Group::Performance,
        "Worker threads; Auto uses every logical CPU.",
        Kind::Integer {
            min: 1,
            max: 4096,
            auto: Some("Auto"),
            slider: None,
        },
        "",
        Resources,
        true,
    );
    add(
        "memory-limit",
        "Host memory",
        Group::Performance,
        "Auto keeps 20% of available memory free. K/M/G/T and KiB/MiB/GiB/TiB are powers of 1024; KB/MB/GB/TB powers of 1000.",
        Kind::Size,
        "",
        Resources,
        true,
    );
    add(
        "gpu-memory-limit",
        "GPU memory",
        Group::Performance,
        "Default uses the backend's device policy; Auto keeps 10% of video memory free; or a size.",
        Kind::GpuSize,
        "",
        Resources,
        true,
    );
    add(
        "encoder-blocks",
        "Encoder blocks",
        Group::Performance,
        "Concurrent EXR compression blocks; Auto chooses from workers and the memory budget.",
        Kind::Integer {
            min: 1,
            max: 4096,
            auto: Some("Auto"),
            slider: None,
        },
        "",
        Resources,
        true,
    );
    list
}

/// Parse a list typed as on the command line: `count` finite numbers
/// separated by spaces or commas.
pub fn parse_list(text: &str, count: usize) -> Result<Vec<f64>, String> {
    let text = text.trim();
    if text.split(',').any(|part| part.trim().is_empty()) && text.contains(',') {
        return Err("a value is missing between commas".into());
    }
    let values = text
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|v| !v.is_empty())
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
        Some(match id {
            "hot-pixels" => Value::Bool(self.hot_pixels),
            "hot-pixel-threshold" => {
                Value::Float(vkraw_core::backend::widen(self.hot_pixel_threshold))
            }
            "mode" => Value::Bool(self.mode == Mode::Cfa),
            "cfa-level" => Value::Choice(self.cfa_level.to_string()),
            "algorithm" => Value::Choice(self.algorithm.clone()),
            "lowpass" => Value::Bool(self.lowpass),
            "sharpen" => Value::Float(self.sharpen),
            "demosaic-transfer" => Value::Choice(self.demosaic_transfer.clone()),
            "highlight" => Value::Choice(self.highlight.clone()),
            "white-balance" => Value::Choice(
                match self.white_balance.mode {
                    WhiteBalanceMode::Camera => "camera",
                    WhiteBalanceMode::None => "none",
                    WhiteBalanceMode::Gains => "gains",
                    WhiteBalanceMode::Kelvin => "kelvin",
                }
                .into(),
            ),
            "wb-gains" => Value::Floats(self.white_balance.gains.to_vec()),
            "wb-kelvin" => Value::Float(self.white_balance.kelvin),
            "wb-tint" => Value::Float(self.white_balance.tint),
            "gamut" => Value::Choice(
                match self.gamut.mode {
                    GamutMode::Native => "native",
                    GamutMode::Builtin => "builtin",
                    GamutMode::Primaries => "primaries",
                    GamutMode::Matrix => "matrix",
                }
                .into(),
            ),
            "gamut-builtin" => Value::Choice(self.gamut.builtin.clone()),
            "gamut-primaries" => Value::Floats(self.gamut.primaries.to_vec()),
            "gamut-matrix" => Value::Floats(self.gamut.matrix.to_vec()),
            "crop" => Value::Choice(self.crop.id().into()),
            "ignore-orientation" => Value::Bool(self.orientation.ignore_metadata),
            "cfa-layout" => Value::Choice(self.cfa_layout.clone().unwrap_or("source".into())),
            "cfa-clip-normalize" => Value::Bool(self.cfa_clip_normalize),
            "sample-type" => Value::Choice(
                match self.sample_type {
                    SampleType::Half => "half",
                    SampleType::Float => "float",
                }
                .into(),
            ),
            "compression" => Value::Choice(self.compression.clone()),
            "dwa-level" => Value::Float(vkraw_core::backend::widen(self.dwa_level)),
            "existing" => Value::Bool(self.existing == Existing::Replace),
            "backend" => Value::Choice(self.backend.id().into()),
            "parallel" => Value::Integer(Some(self.parallel as u64)),
            "threads" => Value::Integer(self.threads.map(|n| n as u64)),
            "memory-limit" => Value::Size(self.memory_limit),
            "gpu-memory-limit" => Value::Gpu(self.gpu_memory_limit),
            "encoder-blocks" => Value::Integer(self.encoder_blocks.map(|n| n as u64)),
            id => {
                if let Some((algorithm, setting)) = id
                    .strip_prefix("algorithm.")
                    .and_then(|r| r.split_once('.'))
                {
                    let s = registries
                        .algorithm(algorithm)
                        .and_then(|a| a.settings().iter().find(|s| s.id == setting).copied())?;
                    return Some(setting_value(&s, self.algorithm_value(algorithm, &s)));
                }
                let (method, setting) = id.strip_prefix("highlight.")?.split_once('.')?;
                let s = registries
                    .highlight(method)
                    .and_then(|m| m.settings().iter().find(|s| s.id == setting).copied())?;
                setting_value(&s, self.highlight_value(method, &s))
            }
        })
    }
    /// Store `value` for a descriptor. Type and choice membership are checked
    /// here; ranges and combinations are validated by [`Settings::resolve`].
    pub fn set(&mut self, registries: &Registries, id: &str, value: Value) -> Result<(), String> {
        let mismatch = || format!("wrong value type for {id}");
        let choice = |value: &Value| match value {
            Value::Choice(c) => Ok(c.clone()),
            _ => Err(mismatch()),
        };
        let float = |value: &Value| match value {
            Value::Float(v) => Ok(*v),
            _ => Err(mismatch()),
        };
        let floats = |value: &Value, n: usize| match value {
            Value::Floats(v) if v.len() == n => Ok(v.clone()),
            _ => Err(mismatch()),
        };
        let integer = |value: &Value| match value {
            Value::Integer(v) => Ok(*v),
            _ => Err(mismatch()),
        };
        let unknown = |c: &str| format!("unknown choice {c} for {id}");
        match id {
            "hot-pixels" => match value {
                Value::Bool(on) => self.hot_pixels = on,
                _ => return Err(mismatch()),
            },
            "hot-pixel-threshold" => self.hot_pixel_threshold = float(&value)? as f32,
            "mode" => match value {
                Value::Bool(cfa) => self.mode = if cfa { Mode::Cfa } else { Mode::Developed },
                _ => return Err(mismatch()),
            },
            "cfa-level" => {
                let c = choice(&value)?;
                self.cfa_level = c
                    .parse()
                    .ok()
                    .filter(|n| CfaMode::from_number(*n).is_some())
                    .ok_or_else(|| unknown(&c))?;
            }
            "algorithm" => self.algorithm = choice(&value)?,
            "lowpass" => match value {
                Value::Bool(on) => self.lowpass = on,
                _ => return Err(mismatch()),
            },
            "sharpen" => self.sharpen = float(&value)?,
            "demosaic-transfer" => self.demosaic_transfer = choice(&value)?,
            "highlight" => self.highlight = choice(&value)?,
            "white-balance" => {
                self.white_balance.mode = match choice(&value)?.as_str() {
                    "camera" => WhiteBalanceMode::Camera,
                    "none" => WhiteBalanceMode::None,
                    "gains" => WhiteBalanceMode::Gains,
                    "kelvin" => WhiteBalanceMode::Kelvin,
                    c => return Err(unknown(c)),
                }
            }
            "wb-gains" => {
                self.white_balance.gains = floats(&value, 3)?.try_into().unwrap();
            }
            "wb-kelvin" => self.white_balance.kelvin = float(&value)?,
            "wb-tint" => self.white_balance.tint = float(&value)?,
            "gamut" => {
                self.gamut.mode = match choice(&value)?.as_str() {
                    "native" => GamutMode::Native,
                    "builtin" => GamutMode::Builtin,
                    "primaries" => GamutMode::Primaries,
                    "matrix" => GamutMode::Matrix,
                    c => return Err(unknown(c)),
                }
            }
            "gamut-builtin" => self.gamut.builtin = choice(&value)?,
            "gamut-primaries" => {
                self.gamut.primaries = floats(&value, 8)?.try_into().unwrap();
            }
            "gamut-matrix" => self.gamut.matrix = floats(&value, 9)?.try_into().unwrap(),
            "crop" => {
                let c = choice(&value)?;
                self.crop = Crop::ALL
                    .into_iter()
                    .find(|crop| crop.id() == c)
                    .ok_or_else(|| unknown(&c))?;
            }
            "cfa-layout" => {
                let c = choice(&value)?;
                if c != "source" && !BayerPattern::ALL.iter().any(|p| p.name() == c) {
                    return Err(unknown(&c));
                }
                self.cfa_layout = (c != "source").then_some(c);
            }
            "cfa-clip-normalize" => match value {
                Value::Bool(b) => self.cfa_clip_normalize = b,
                _ => return Err(mismatch()),
            },
            "ignore-orientation" => match value {
                Value::Bool(b) => self.orientation.ignore_metadata = b,
                _ => return Err(mismatch()),
            },
            "sample-type" => {
                self.sample_type = match choice(&value)?.as_str() {
                    "half" => SampleType::Half,
                    "float" => SampleType::Float,
                    c => return Err(unknown(c)),
                }
            }
            "compression" => self.compression = choice(&value)?,
            "dwa-level" => self.dwa_level = float(&value)? as f32,
            "existing" => match value {
                Value::Bool(replace) => {
                    self.existing = if replace {
                        Existing::Replace
                    } else {
                        Existing::Skip
                    }
                }
                _ => return Err(mismatch()),
            },
            "backend" => {
                self.backend = match choice(&value)?.as_str() {
                    "auto" => BackendChoice::Auto,
                    "cpu" => BackendChoice::Cpu,
                    "gpu" => BackendChoice::Gpu,
                    c => return Err(unknown(c)),
                }
            }
            "parallel" => self.parallel = integer(&value)?.ok_or_else(mismatch)? as usize,
            "threads" => self.threads = integer(&value)?.map(|n| n as usize),
            "encoder-blocks" => self.encoder_blocks = integer(&value)?.map(|n| n as usize),
            "memory-limit" => match value {
                Value::Size(v) => self.memory_limit = v,
                _ => return Err(mismatch()),
            },
            "gpu-memory-limit" => match value {
                Value::Gpu(v) => self.gpu_memory_limit = v,
                _ => return Err(mismatch()),
            },
            id => {
                if let Some((algorithm, setting)) = id
                    .strip_prefix("algorithm.")
                    .and_then(|r| r.split_once('.'))
                {
                    let found = registries
                        .algorithm(algorithm)
                        .and_then(|a| a.settings().iter().find(|s| s.id == setting).copied())
                        .ok_or_else(|| format!("unknown setting {id}"))?;
                    let number = setting_number(id, &found, value)?;
                    self.set_algorithm_value(algorithm, setting, number);
                    return Ok(());
                }
                let (method, setting) = id
                    .strip_prefix("highlight.")
                    .and_then(|rest| rest.split_once('.'))
                    .ok_or_else(|| format!("unknown setting {id}"))?;
                let found = registries
                    .highlight(method)
                    .and_then(|m| m.settings().iter().find(|s| s.id == setting).copied())
                    .ok_or_else(|| format!("unknown setting {id}"))?;
                let number = setting_number(id, &found, value)?;
                self.set_highlight_value(method, setting, number);
            }
        }
        Ok(())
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
                    s.set(&registries, &d.id, Value::Choice(c.id.clone()))
                        .unwrap();
                    assert_eq!(s.get(&registries, &d.id), Some(Value::Choice(c.id.clone())));
                }
                assert!(
                    s.set(&registries, &d.id, Value::Choice("no-such".into()))
                        .is_err()
                        || [
                            "algorithm",
                            "demosaic-transfer",
                            "highlight",
                            "gamut-builtin",
                            "compression"
                        ]
                        .contains(&d.id.as_str()),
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
            [
                "dmod", "dwi", "gdwi", "mlri", "mhc", "ri", "ari", "half", "dmodx"
            ]
        );
        assert_eq!(choices("highlight"), ["rhi", "gainmatch", "off"]);
        assert_eq!(choices("demosaic-transfer"), ["log", "linear"]);
        assert_eq!(choices("compression"), ["dwaa", "piz", "zips", "zip"]);
        assert_eq!(choices("gamut-builtin").len(), Gamut::BUILTIN_NAMES.len());
        for id in [
            "lowpass",
            "sharpen",
            "algorithm.dmod.diag",
            "algorithm.dmodx.hq",
            "highlight.rhi.iterations",
            "highlight.rhi.tolerance",
            "highlight.rhi.edge-floor",
            "highlight.rhi.start",
            "highlight.rhi.exact-max",
            "highlight.rhi.dome",
            "highlight.gainmatch.luminance-threshold",
            "highlight.gainmatch.chrominance-threshold",
        ] {
            assert!(ids.contains(id), "{id}");
        }
        assert!(list.iter().any(|d| d.matches("tone dome")));
    }
}
