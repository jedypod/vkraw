//! Presets and sessions as versioned TOML, with platform paths stored
//! without lossy conversion.
//!
//! Unknown settings and identifiers no longer registered are reported as
//! compatibility notes rather than silently substituted; front ends block
//! affected submissions until the user resolves them. Sessions hold no
//! pixels and never resume work: active frames restore as interrupted.
use crate::{
    clip_exposure::{ClipExposures, ClipKey},
    clip_range::ClipRanges,
    display::Display,
    queue::{Frame, FrameId, NodeKey, Queue, Root, Status},
    registry::Registries,
    settings::Settings,
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    ffi::OsString,
    path::{Path, PathBuf},
    time::Duration,
};
use vkraw_core::source::FrameSource;

/// The one format of every `.vkraw` file. A preset is a project that holds
/// only settings (and a name); a session adds the queue and the rest.
pub const FORMAT: &str = "vkraw";
pub const VERSION: u32 = 1;

/// A platform path: UTF-8 when it is valid, otherwise its native units.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StoredPath {
    Utf8(String),
    UnixBytes(Vec<u8>),
    WindowsWide(Vec<u16>),
}
impl StoredPath {
    pub fn new(path: &Path) -> Self {
        Self::from_os(path.as_os_str())
    }
    pub fn from_os(value: &std::ffi::OsStr) -> Self {
        if let Some(text) = value.to_str() {
            return Self::Utf8(text.into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            Self::UnixBytes(value.as_bytes().to_vec())
        }
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            Self::WindowsWide(value.encode_wide().collect())
        }
        #[cfg(not(any(unix, windows)))]
        Self::Utf8(value.to_string_lossy().into_owned())
    }
    pub fn os(&self) -> Result<OsString> {
        match self {
            Self::Utf8(text) => Ok(text.into()),
            #[cfg(unix)]
            Self::UnixBytes(bytes) => {
                use std::os::unix::ffi::OsStringExt;
                Ok(OsString::from_vec(bytes.clone()))
            }
            #[cfg(windows)]
            Self::WindowsWide(wide) => {
                use std::os::windows::ffi::OsStringExt;
                Ok(OsString::from_wide(wide))
            }
            #[allow(unreachable_patterns)]
            Self::UnixBytes(_) => bail!("path was saved on Unix and is not valid on this platform"),
            #[allow(unreachable_patterns)]
            Self::WindowsWide(_) => {
                bail!("path was saved on Windows and is not valid on this platform")
            }
        }
    }
    pub fn path(&self) -> Result<PathBuf> {
        self.os().map(PathBuf::from)
    }
}
pub(crate) fn platform() -> &'static str {
    if cfg!(windows) { "windows" } else { "unix" }
}

/// A loaded value, the compatibility notes the user must resolve before
/// affected work is submitted, and informational messages.
#[derive(Debug)]
pub struct Loaded<T> {
    pub value: T,
    pub notes: Vec<String>,
    pub info: Vec<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
struct PresetFile {
    format: String,
    version: u32,
    name: String,
    settings: Settings,
}
pub fn preset_text(name: &str, settings: &Settings) -> Result<String> {
    Ok(toml::to_string_pretty(&PresetFile {
        format: FORMAT.into(),
        version: VERSION,
        name: name.into(),
        settings: settings.clone(),
    })?)
}
/// Parse a preset. Returns its name and settings with compatibility notes.
pub fn parse_preset(text: &str, registries: &Registries) -> Result<Loaded<(String, Settings)>> {
    let table: toml::Table = text.parse().context("preset is not valid TOML")?;
    header(&table, FORMAT)?;
    let name = table
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_owned();
    let raw = table
        .get("settings")
        .cloned()
        .unwrap_or(toml::Value::Table(Default::default()));
    let (settings, notes) = settings_from(raw, registries)?;
    Ok(Loaded {
        value: (name, settings),
        notes,
        info: Vec::new(),
    })
}
fn header(table: &toml::Table, format: &str) -> Result<()> {
    let found = table.get("format").and_then(|v| v.as_str());
    ensure!(
        found == Some(format),
        "not a {format} file (format {})",
        found.unwrap_or("missing")
    );
    let version = table.get("version").and_then(|v| v.as_integer());
    ensure!(
        version == Some(VERSION as i64),
        "{format} version {} is not supported; this build reads version {VERSION}",
        version.map_or("missing".into(), |v| v.to_string())
    );
    Ok(())
}
/// Report keys of `found` that are absent from `known`, the same settings
/// as the model reads and writes them back: a key the model ignored does
/// not survive the round trip.
fn unknown_keys(found: &toml::Table, known: &toml::Table, prefix: &str, notes: &mut Vec<String>) {
    for (key, value) in found {
        let id = format!("{prefix}{key}");
        match known.get(key) {
            None => notes.push(format!("unknown setting {id} was ignored")),
            Some(toml::Value::Table(inner))
                if key != "highlight-settings" && key != "algorithm-settings" =>
            {
                if let toml::Value::Table(value) = value {
                    unknown_keys(value, inner, &format!("{id}."), notes);
                }
            }
            _ => {}
        }
    }
}
fn settings_from(mut raw: toml::Value, registries: &Registries) -> Result<(Settings, Vec<String>)> {
    let mut notes = Vec::new();
    // Before sequence names, flatten-sequence removed each sequence's folder.
    if let toml::Value::Table(table) = &mut raw
        && let Some(flatten) = table.remove("flatten-sequence")
        && flatten.as_bool() == Some(true)
        && !table.contains_key("sequence-name")
    {
        let name = "{name}.%05d.exr";
        table.insert("sequence-name".into(), name.into());
        notes.push(format!(
            "flatten-sequence is replaced by sequence-name = \"{name}\""
        ));
    }
    // Before decoder downscale levels, decoder-demosaic named the sizes and
    // could let ProRes RAW's decoder demosaic at full size.
    if let toml::Value::Table(table) = &mut raw
        && let Some(old) = table.remove("decoder-demosaic")
        && !table.contains_key("decoder-downscale")
    {
        let level = match old.as_str() {
            Some("half") => "1",
            Some("quarter") => "2",
            Some("eighth") => "3",
            _ => "full",
        };
        table.insert("decoder-downscale".into(), level.into());
        if old.as_str() == Some("full") {
            notes.push(
                "decoder-demosaic = \"full\" (ProRes RAW's own demosaic) is no longer \
                 available; vkraw demosaics those clips (decoder-downscale = \"full\")"
                    .into(),
            );
        }
    }
    let settings: Settings = raw.clone().try_into().context("invalid settings values")?;
    if let (toml::Value::Table(found), toml::Value::Table(known)) =
        (&raw, toml::Value::try_from(&settings)?)
    {
        unknown_keys(found, &known, "", &mut notes);
    }
    if registries.algorithm(&settings.algorithm).is_none() {
        notes.push(format!(
            "demosaic algorithm '{}' is not available in this build; choose another",
            settings.algorithm
        ));
    }
    if registries.transfer(&settings.demosaic_transfer).is_none() {
        notes.push(format!(
            "interpolation transfer '{}' is not available in this build",
            settings.demosaic_transfer
        ));
    }
    if registries.highlight(&settings.highlight).is_none() {
        notes.push(format!(
            "highlight method '{}' is not available in this build; choose another",
            settings.highlight
        ));
    }
    if !registries.gamuts.contains(&settings.gamut.builtin.as_str()) {
        notes.push(format!(
            "built-in gamut '{}' is not available in this build",
            settings.gamut.builtin
        ));
    }
    for (algorithm, values) in &settings.algorithm_settings {
        match registries.algorithm(algorithm) {
            None => notes.push(format!(
                "settings for unavailable demosaic algorithm '{algorithm}' were kept"
            )),
            Some(a) => {
                for id in values.keys() {
                    if !a.settings().iter().any(|s| s.id == id) {
                        notes.push(format!(
                            "unknown setting algorithm.{algorithm}.{id} was ignored"
                        ));
                    }
                }
            }
        }
    }
    for (method, values) in &settings.highlight_settings {
        match registries.highlight(method) {
            None => notes.push(format!(
                "settings for unavailable highlight method '{method}' were kept"
            )),
            Some(m) => {
                for id in values.keys() {
                    if !m.settings().iter().any(|s| s.id == id) {
                        notes.push(format!(
                            "unknown setting highlight.{method}.{id} was ignored"
                        ));
                    }
                }
            }
        }
    }
    Ok((settings, notes))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum StoredStatus {
    Ready,
    Succeeded,
    Skipped,
    Failed { message: String },
    Cancelled,
    Interrupted,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
struct StoredRoot {
    id: u32,
    path: StoredPath,
    namespace: StoredPath,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
struct StoredFrame {
    id: FrameId,
    path: StoredPath,
    /// The frame's index when `path` is a clip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    index: Option<u32>,
    located: StoredPath,
    status: StoredStatus,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum StoredKey {
    Root(u32),
    Folder(u32, StoredPath),
    Loose,
    Sequence {
        directory: StoredPath,
        prefix: StoredPath,
        extension: StoredPath,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        clip: bool,
    },
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "kebab-case")]
pub struct Geometry {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}
/// An exposure the user chose, in stops, for the clip file at `path` or, for
/// a file sequence, the pattern naming its frames, like `/shoot/A_%04d.dng`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
struct StoredClipExposure {
    path: StoredPath,
    ev: f64,
}
/// In and out points the user chose for a clip, keyed like
/// [`StoredClipExposure`]: frame numbers, both included; a missing point is
/// the clip's own first or last frame.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
struct StoredClipRange {
    path: StoredPath,
    #[serde(default, rename = "in", skip_serializing_if = "Option::is_none")]
    start: Option<u64>,
    #[serde(default, rename = "out", skip_serializing_if = "Option::is_none")]
    end: Option<u64>,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
struct SessionFile {
    format: String,
    version: u32,
    /// Empty in a preset, which holds no paths.
    #[serde(default)]
    platform: String,
    #[serde(default)]
    output_directory: Option<StoredPath>,
    #[serde(default = "sequences_default")]
    detect_sequences: bool,
    #[serde(default)]
    display: Display,
    #[serde(default)]
    viewer: Option<Geometry>,
    #[serde(default)]
    viewer_open: bool,
    #[serde(default)]
    expanded: Vec<StoredKey>,
    #[serde(default)]
    roots: Vec<StoredRoot>,
    #[serde(default)]
    frames: Vec<StoredFrame>,
    /// Exposures chosen for individual clips, only for clips that changed.
    #[serde(default)]
    clip_exposure: Vec<StoredClipExposure>,
    /// In and out points, only for clips that have them.
    #[serde(default)]
    clip_range: Vec<StoredClipRange>,
    settings: toml::Value,
}
fn sequences_default() -> bool {
    true
}

/// Everything a session restores. Missing sources stay visible as missing.
pub struct Session {
    pub settings: Settings,
    pub queue: Queue,
    pub expanded: Vec<NodeKey>,
    pub output_directory: Option<PathBuf>,
    pub display: Display,
    pub viewer: Option<Geometry>,
    pub viewer_open: bool,
    pub clip_exposures: ClipExposures,
    pub clip_ranges: ClipRanges,
}
pub struct SessionRef<'a> {
    pub settings: &'a Settings,
    pub queue: &'a Queue,
    pub expanded: &'a [NodeKey],
    pub output_directory: Option<&'a Path>,
    pub display: Display,
    pub viewer: Option<Geometry>,
    pub viewer_open: bool,
    pub clip_exposures: &'a ClipExposures,
    pub clip_ranges: &'a ClipRanges,
}
/// A session's contents, copied out of the app so that writing them as text,
/// which takes a second for a queue of tens of thousands of frames, can
/// happen on another thread ([`SessionSnapshot::text`]).
pub struct SessionSnapshot(SessionFile);
impl SessionSnapshot {
    pub fn text(&self) -> Result<String> {
        Ok(toml::to_string_pretty(&self.0)?)
    }
}
pub fn session_text(session: &SessionRef<'_>) -> Result<String> {
    session_snapshot(session)?.text()
}
pub fn session_snapshot(session: &SessionRef<'_>) -> Result<SessionSnapshot> {
    let status = |s: &Status| match s {
        Status::Ready => StoredStatus::Ready,
        Status::Succeeded { .. } => StoredStatus::Succeeded,
        Status::Skipped => StoredStatus::Skipped,
        Status::Failed(message) => StoredStatus::Failed {
            message: message.clone(),
        },
        Status::Cancelled => StoredStatus::Cancelled,
        // Work in progress never resumes.
        Status::Queued | Status::Stage(_) | Status::Interrupted => StoredStatus::Interrupted,
    };
    let file = SessionFile {
        format: FORMAT.into(),
        version: VERSION,
        platform: platform().into(),
        output_directory: session.output_directory.map(StoredPath::new),
        detect_sequences: session.queue.detect_sequences(),
        display: session.display,
        viewer: session.viewer,
        viewer_open: session.viewer_open,
        expanded: session
            .expanded
            .iter()
            .filter_map(|k| match k {
                NodeKey::Root(r) => Some(StoredKey::Root(*r)),
                NodeKey::Folder(r, p) => Some(StoredKey::Folder(*r, StoredPath::new(p))),
                NodeKey::Loose => Some(StoredKey::Loose),
                NodeKey::Sequence(k) => Some(StoredKey::Sequence {
                    directory: StoredPath::new(&k.directory),
                    prefix: StoredPath::from_os(&k.prefix),
                    extension: StoredPath::from_os(&k.extension),
                    clip: k.clip,
                }),
                NodeKey::Frame(_) => None,
            })
            .collect(),
        roots: session
            .queue
            .roots()
            .iter()
            .map(|r| StoredRoot {
                id: r.id,
                path: StoredPath::new(&r.path),
                namespace: StoredPath::from_os(&r.namespace),
            })
            .collect(),
        frames: session
            .queue
            .frames()
            .map(|f| StoredFrame {
                id: f.id,
                path: StoredPath::new(&f.source.path),
                index: f.source.index,
                located: StoredPath::new(&f.located),
                status: status(&f.status),
            })
            .collect(),
        clip_exposure: session
            .clip_exposures
            .iter()
            .map(|(key, ev)| StoredClipExposure {
                path: StoredPath::new(&key.pattern()),
                ev,
            })
            .collect(),
        clip_range: session
            .clip_ranges
            .iter()
            .map(|(key, range)| StoredClipRange {
                path: StoredPath::new(&key.pattern()),
                start: range.start,
                end: range.end,
            })
            .collect(),
        settings: toml::Value::try_from(session.settings)?,
    };
    Ok(SessionSnapshot(file))
}
pub fn parse_session(text: &str, registries: &Registries) -> Result<Loaded<Session>> {
    let table: toml::Table = text.parse().context("session is not valid TOML")?;
    header(&table, FORMAT)?;
    let file: SessionFile = toml::Value::Table(table)
        .try_into()
        .context("invalid session")?;
    let (settings, notes) = settings_from(file.settings, registries)?;
    let mut info = Vec::new();
    if !file.platform.is_empty() && file.platform != platform() {
        info.push(format!(
            "session was saved on {}; its paths may not exist on {}",
            file.platform,
            platform()
        ));
    }
    let path = |stored: &StoredPath, info: &mut Vec<String>| match stored.path() {
        Ok(p) => Some(p),
        Err(e) => {
            info.push(format!("{e:#}"));
            None
        }
    };
    let mut queue = Queue::new();
    queue.set_detect_sequences(file.detect_sequences);
    for root in &file.roots {
        if let (Some(p), Ok(namespace)) = (path(&root.path, &mut info), root.namespace.os()) {
            queue.restore_root(Root {
                id: root.id,
                path: p,
                namespace,
            });
        }
    }
    let mut missing = 0;
    for frame in &file.frames {
        let (Some(p), Some(located)) = (
            path(&frame.path, &mut info),
            path(&frame.located, &mut info),
        ) else {
            continue;
        };
        let exists = p.is_file();
        missing += usize::from(!exists);
        queue.restore(Frame {
            id: frame.id,
            source: FrameSource {
                path: p,
                index: frame.index,
            },
            located,
            root: None,
            status: match &frame.status {
                StoredStatus::Ready => Status::Ready,
                StoredStatus::Succeeded => Status::Succeeded {
                    elapsed: Duration::ZERO,
                    warnings: Vec::new(),
                },
                StoredStatus::Skipped => Status::Skipped,
                StoredStatus::Failed { message } => Status::Failed(message.clone()),
                StoredStatus::Cancelled => Status::Cancelled,
                StoredStatus::Interrupted => Status::Interrupted,
            },
            missing: !exists,
        });
    }
    if missing > 0 {
        info.push(format!("{missing} queued source file(s) are missing"));
    }
    let expanded = file
        .expanded
        .iter()
        .filter_map(|k| match k {
            StoredKey::Root(r) => Some(NodeKey::Root(*r)),
            StoredKey::Folder(r, p) => p.path().ok().map(|p| NodeKey::Folder(*r, p)),
            StoredKey::Loose => Some(NodeKey::Loose),
            StoredKey::Sequence {
                directory,
                prefix,
                extension,
                clip,
            } => Some(NodeKey::Sequence(crate::sequence::Key {
                clip: *clip,
                directory: directory.path().ok()?,
                prefix: prefix.os().ok()?,
                extension: extension.os().ok()?,
            })),
        })
        .collect();
    let mut clip_exposures = ClipExposures::default();
    for stored in &file.clip_exposure {
        if let Some(p) = path(&stored.path, &mut info) {
            clip_exposures.set(ClipKey::parse(&p), stored.ev);
        }
    }
    let mut clip_ranges = ClipRanges::default();
    for stored in &file.clip_range {
        if let Some(p) = path(&stored.path, &mut info) {
            let key = ClipKey::parse(&p);
            clip_ranges.set_in(&key, stored.start);
            clip_ranges.set_out(&key, stored.end);
        }
    }
    Ok(Loaded {
        value: Session {
            settings,
            queue,
            expanded,
            output_directory: file.output_directory.and_then(|p| path(&p, &mut info)),
            display: file.display,
            viewer: file.viewer,
            viewer_open: file.viewer_open,
            clip_exposures,
            clip_ranges,
        },
        notes,
        info,
    })
}
/// Write `text` to `path` atomically: an adjacent temporary file is synced
/// and renamed over the destination.
pub fn write_atomic(path: &Path, text: &str) -> Result<()> {
    use std::io::Write;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    file.write_all(text.as_bytes())?;
    file.as_file().sync_all()?;
    file.persist(path)
        .with_context(|| format!("write {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::queue::{Added, Candidate};
    #[test]
    fn presets_round_trip_with_full_precision() {
        let mut s = Settings::default();
        s.white_balance.kelvin = 5432.123456789;
        s.white_balance.tint = -0.00123456789;
        s.set_highlight_value("rhi", "tolerance", 1.234567890123e-5);
        s.memory_limit = Some(3 * 1024 * 1024 * 1024 + 7);
        s.threads = Some(6);
        s.cfa_layout = Some("GBRG".into());
        let text = preset_text("night", &s).unwrap();
        let loaded = parse_preset(&text, &Registries::BUILTIN).unwrap();
        assert!(loaded.notes.is_empty(), "{:?}", loaded.notes);
        assert_eq!(loaded.value, ("night".into(), s));
    }
    #[test]
    fn every_optional_setting_round_trips_without_notes() {
        let mut s = Settings {
            threads: Some(6),
            memory_limit: Some(1 << 30),
            encoder_blocks: Some(2),
            cfa_layout: Some("RGGB".into()),
            gpu_memory_limit: crate::settings::GpuMemory::Fixed(1 << 30),
            ..Default::default()
        };
        s.orientation.ignore_metadata = true;
        s.set_algorithm_value("dmod", "diag", 0.);
        s.set_highlight_value("rhi", "extrapolate", 2.);
        let text = preset_text("full", &s).unwrap();
        let loaded = parse_preset(&text, &Registries::BUILTIN).unwrap();
        assert!(loaded.notes.is_empty(), "{:?}", loaded.notes);
        assert_eq!(loaded.value.1, s);
    }
    #[test]
    fn hot_pixel_guide_round_trips_and_older_presets_keep_it_enabled() {
        let s = Settings {
            hot_pixel_color_difference: false,
            ..Settings::default()
        };
        let text = preset_text("unguided", &s).unwrap();
        let loaded = parse_preset(&text, &Registries::BUILTIN).unwrap();
        assert_eq!(loaded.value.1, s);
        let old = text
            .lines()
            .filter(|line| !line.starts_with("hot-pixel-color-difference"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            parse_preset(&old, &Registries::BUILTIN)
                .unwrap()
                .value
                .1
                .hot_pixel_color_difference
        );
    }
    #[test]
    fn prores_settings_round_trip_and_old_presets_export_exr() {
        let mut s = Settings {
            format: crate::settings::Format::ProRes,
            ..Default::default()
        };
        s.prores.profile = "4444xq".into();
        s.fps = 24000. / 1001.;
        s.prores.colorspace = "awg3-logc3".into();
        s.prores.lut = Some("/looks/show.cube".into());
        s.prores.lut_output = crate::settings::LutOutput::Rec2100Pq;
        let text = preset_text("movie", &s).unwrap();
        let loaded = parse_preset(&text, &Registries::BUILTIN).unwrap();
        assert!(loaded.notes.is_empty(), "{:?}", loaded.notes);
        assert_eq!(loaded.value.1, s);
        // A preset saved before movies existed has neither key.
        let old = format!(
            "format = \"{FORMAT}\"\nversion = 1\nname = \"old\"\n[settings]\nalgorithm = \"dmod\"\n"
        );
        let loaded = parse_preset(&old, &Registries::BUILTIN).unwrap();
        assert_eq!(loaded.value.1.format, crate::settings::Format::Exr);
        assert_eq!(
            loaded.value.1.prores,
            crate::settings::ProResSettings::default()
        );
    }
    #[test]
    fn pixel_aspect_round_trips_in_presets_and_sessions_and_defaults_to_auto() {
        use crate::settings::PixelAspectMode;
        let s = Settings {
            pixel_aspect: PixelAspectMode::Custom,
            pixel_aspect_ratio: 1.33,
            ..Default::default()
        };
        let text = preset_text("scope", &s).unwrap();
        assert!(text.contains("pixel-aspect = \"custom\""), "{text}");
        assert!(text.contains("pixel-aspect-ratio = 1.33"), "{text}");
        let loaded = parse_preset(&text, &Registries::BUILTIN).unwrap();
        assert!(loaded.notes.is_empty(), "{:?}", loaded.notes);
        assert_eq!(loaded.value.1, s);
        let session = session_text(&SessionRef {
            settings: &s,
            queue: &Queue::new(),
            expanded: &[],
            output_directory: None,
            display: Display::default(),
            viewer: None,
            viewer_open: false,
            clip_exposures: &ClipExposures::default(),
            clip_ranges: &ClipRanges::default(),
        })
        .unwrap();
        let restored = parse_session(&session, &Registries::BUILTIN).unwrap();
        assert!(restored.notes.is_empty(), "{:?}", restored.notes);
        assert_eq!(restored.value.settings, s);
        // Presets saved before the setting existed are Auto.
        let old = format!(
            "format = \"{FORMAT}\"\nversion = 1\nname = \"old\"\n[settings]\nalgorithm = \"dmod\"\n"
        );
        let loaded = parse_preset(&old, &Registries::BUILTIN).unwrap().value.1;
        assert_eq!(loaded.pixel_aspect, PixelAspectMode::Auto);
        assert_eq!(loaded.pixel_aspect_ratio, 1.);
    }
    #[test]
    fn clip_exposure_round_trips_and_older_files_use_the_metadata() {
        use crate::settings::ClipExposureMode;
        let s = Settings {
            clip_exposure: ClipExposureMode::Custom,
            clip_exposure_ev: -1.5,
            ..Default::default()
        };
        let text = preset_text("scope", &s).unwrap();
        assert!(text.contains("clip-exposure = \"custom\""), "{text}");
        assert!(text.contains("clip-exposure-ev = -1.5"), "{text}");
        let loaded = parse_preset(&text, &Registries::BUILTIN).unwrap();
        assert!(loaded.notes.is_empty(), "{:?}", loaded.notes);
        assert_eq!(loaded.value.1, s);
        let old = format!(
            "format = \"{FORMAT}\"\nversion = 1\nname = \"old\"\n[settings]\nalgorithm = \"dmod\"\n"
        );
        let loaded = parse_preset(&old, &Registries::BUILTIN).unwrap().value.1;
        assert_eq!(loaded.clip_exposure, ClipExposureMode::Metadata);
        assert_eq!(loaded.clip_exposure_ev, 0.);
    }
    #[test]
    fn clip_exposures_round_trip_in_sessions_and_older_sessions_have_none() {
        let mut exposures = ClipExposures::default();
        exposures.set(ClipKey::File("/clips/a.braw".into()), 1.5);
        exposures.set(ClipKey::File("/clips/b c.mov".into()), -2.);
        // A sequence is one entry, named by a pattern, not one per frame.
        exposures.set(ClipKey::parse("/clips/shot_%06d.dng".as_ref()), 0.5);
        let text = session_text(&SessionRef {
            settings: &Settings::default(),
            queue: &Queue::new(),
            expanded: &[],
            output_directory: None,
            display: Display::default(),
            viewer: None,
            viewer_open: false,
            clip_exposures: &exposures,
            clip_ranges: &ClipRanges::default(),
        })
        .unwrap();
        assert!(text.contains("[[clip-exposure]]"), "{text}");
        assert!(text.contains("/clips/shot_%06d.dng"), "{text}");
        assert_eq!(text.matches("[[clip-exposure]]").count(), 3);
        let restored = parse_session(&text, &Registries::BUILTIN).unwrap();
        assert!(restored.notes.is_empty(), "{:?}", restored.notes);
        assert_eq!(restored.value.clip_exposures, exposures);
        // A session saved before per-clip exposure has none.
        let start = text.find("[[clip-exposure]]").unwrap();
        let end = text.find("[settings]").unwrap();
        let old = format!("{}{}", &text[..start], &text[end..]);
        assert!(
            parse_session(&old, &Registries::BUILTIN)
                .unwrap()
                .value
                .clip_exposures
                .is_empty()
        );
    }
    #[test]
    fn clip_ranges_round_trip_in_sessions() {
        let mut ranges = ClipRanges::default();
        let clip = ClipKey::File("/clips/a.braw".into());
        ranges.set_in(&clip, Some(12));
        ranges.set_out(&clip, Some(240));
        let sequence = ClipKey::parse("/clips/shot_%06d.dng".as_ref());
        ranges.set_out(&sequence, Some(1050));
        let text = session_text(&SessionRef {
            settings: &Settings::default(),
            queue: &Queue::new(),
            expanded: &[],
            output_directory: None,
            display: Display::default(),
            viewer: None,
            viewer_open: false,
            clip_exposures: &ClipExposures::default(),
            clip_ranges: &ranges,
        })
        .unwrap();
        assert_eq!(text.matches("[[clip-range]]").count(), 2, "{text}");
        assert!(
            text.contains("in = 12") && text.contains("out = 1050"),
            "{text}"
        );
        let restored = parse_session(&text, &Registries::BUILTIN).unwrap();
        assert_eq!(restored.value.clip_ranges, ranges);
    }
    #[test]
    fn unknown_settings_and_removed_identifiers_are_reported_not_substituted() {
        let text = format!(
            "format = \"{FORMAT}\"\nversion = 1\nname = \"old\"\n[settings]\nalgorithm = \"amaze\"\ngrain = 3\n[settings.white-balance]\nmode = \"kelvin\"\nhue = 1\n[settings.highlight-settings.rhi]\niterations = 4\nsmoothing = 2\n"
        );
        let loaded = parse_preset(&text, &Registries::BUILTIN).unwrap();
        let (_, settings) = &loaded.value;
        assert_eq!(settings.algorithm, "amaze", "never substituted");
        let notes = loaded.notes.join("\n");
        for expected in [
            "unknown setting grain",
            "unknown setting white-balance.hue",
            "algorithm 'amaze'",
            "highlight.rhi.smoothing",
        ] {
            assert!(notes.contains(expected), "{notes}");
        }
        // The removed algorithm blocks submission until changed.
        assert!(settings.resolve(&Registries::BUILTIN).is_err());
        assert!(
            parse_preset(
                "format = \"vkraw-preset\"\nversion = 9\n",
                &Registries::BUILTIN
            )
            .is_err()
        );
        assert!(parse_preset("[settings]\nparallel = \"x\"", &Registries::BUILTIN).is_err());
        let invalid =
            format!("format = \"{FORMAT}\"\nversion = 1\n[settings]\nparallel = \"four\"\n");
        assert!(parse_preset(&invalid, &Registries::BUILTIN).is_err());
    }
    #[test]
    fn flatten_sequence_presets_become_a_sequence_name() {
        let preset = |flatten: bool| {
            parse_preset(
                &format!(
                    "format = \"{FORMAT}\"\nversion = 1\n[settings]\nflatten-sequence = {flatten}\n"
                ),
                &Registries::BUILTIN,
            )
            .unwrap()
        };
        let flat = preset(true);
        assert_eq!(flat.value.1.sequence_name, "{name}.%05d.exr");
        assert_eq!(flat.notes.len(), 1, "{:?}", flat.notes);
        let kept = preset(false);
        assert_eq!(kept.value.1.sequence_name, crate::sequence_name::DEFAULT);
        assert!(kept.notes.is_empty(), "{:?}", kept.notes);
    }
    #[test]
    fn decoder_demosaic_presets_become_a_decoder_downscale() {
        use crate::settings::DecoderDownscale;
        let preset = |old: &str| {
            parse_preset(
                &format!(
                    "format = \"{FORMAT}\"\nversion = 1\n[settings]\ndecoder-demosaic = \"{old}\"\n"
                ),
                &Registries::BUILTIN,
            )
            .unwrap()
        };
        for (old, new) in [
            ("off", DecoderDownscale::Full),
            ("half", DecoderDownscale::Level1),
            ("quarter", DecoderDownscale::Level2),
            ("eighth", DecoderDownscale::Level3),
        ] {
            let loaded = preset(old);
            assert_eq!(loaded.value.1.decoder_downscale, new, "{old}");
            assert!(loaded.notes.is_empty(), "{old}: {:?}", loaded.notes);
        }
        // The decoder's own demosaic is gone: vkraw demosaics, with a note.
        let full = preset("full");
        assert_eq!(full.value.1.decoder_downscale, DecoderDownscale::Full);
        assert_eq!(full.notes.len(), 1, "{:?}", full.notes);
    }
    #[test]
    fn sessions_restore_queue_ids_missing_sources_and_interrupt_active_work() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().canonicalize().unwrap().join("shoot");
        std::fs::create_dir_all(root.join("a")).unwrap();
        let mut queue = Queue::new();
        queue.add_root(root.clone(), "shoot".into());
        let mut ids = Vec::new();
        for name in ["a/1.dng", "2.dng"] {
            let path = root.join(name);
            std::fs::write(&path, []).unwrap();
            let Added::New(id) = queue.add(Candidate {
                source: path.clone().into(),
                located: path,
            }) else {
                panic!()
            };
            ids.push(id);
        }
        let clip = root.join("A001.MLV");
        std::fs::write(&clip, []).unwrap();
        for index in 0..2 {
            let Added::New(id) = queue.add(Candidate {
                source: FrameSource::clip_frame(&clip, index),
                located: clip.clone(),
            }) else {
                panic!()
            };
            ids.push(id);
        }
        queue.frame_mut(ids[0]).unwrap().status =
            Status::Stage(vkraw_core::scheduling::Stage::Encoding);
        queue.frame_mut(ids[1]).unwrap().status = Status::Failed("bad".into());
        std::fs::remove_file(root.join("2.dng")).unwrap();
        queue.set_detect_sequences(false);
        let expanded = [
            NodeKey::Root(0),
            NodeKey::Folder(0, "a".into()),
            NodeKey::Sequence(crate::sequence::Key {
                directory: root.clone(),
                prefix: "clip_".into(),
                extension: "dng".into(),
                clip: false,
            }),
            NodeKey::Sequence(crate::sequence::Key {
                directory: root.clone(),
                prefix: "A001".into(),
                extension: "mlv".into(),
                clip: true,
            }),
        ];
        let display = Display {
            exposure: -1.5,
            gamma: 1.8,
            ..Default::default()
        };
        let text = session_text(&SessionRef {
            settings: &Settings::default(),
            queue: &queue,
            expanded: &expanded,
            output_directory: Some(d.path()),
            display,
            viewer: Some(Geometry {
                x: 10.,
                y: 20.,
                width: 800.,
                height: 600.,
            }),
            viewer_open: true,
            clip_exposures: &ClipExposures::default(),
            clip_ranges: &ClipRanges::default(),
        })
        .unwrap();
        let loaded = parse_session(&text, &Registries::BUILTIN).unwrap();
        assert!(loaded.notes.is_empty());
        assert_eq!(loaded.info, ["1 queued source file(s) are missing"]);
        let s = loaded.value;
        assert!(!s.queue.detect_sequences());
        let legacy = text.replace("detect-sequences = false\n", "");
        assert!(
            parse_session(&legacy, &Registries::BUILTIN)
                .unwrap()
                .value
                .queue
                .detect_sequences()
        );
        assert_eq!(s.queue.ordered().len(), 4);
        assert_eq!(
            s.queue.frame(ids[3]).unwrap().source,
            FrameSource::clip_frame(&clip, 1)
        );
        assert_eq!(
            s.queue.input(ids[3]).unwrap().relative_output,
            Path::new("shoot/A001.exr"),
            "renamed per frame only when planned"
        );
        assert_eq!(text.matches("index = ").count(), 2, "stills store no index");
        assert_eq!(s.queue.frame(ids[0]).unwrap().status, Status::Interrupted);
        assert!(s.queue.frame(ids[1]).unwrap().missing);
        assert_eq!(
            s.queue.input(ids[0]).unwrap().relative_output,
            Path::new("shoot/a/1.exr")
        );
        assert_eq!(s.expanded, expanded);
        assert_eq!(s.display, display);
        assert_eq!(s.output_directory.as_deref(), Some(d.path()));
        assert!(s.viewer_open && s.viewer.unwrap().width == 800.);
    }
    #[test]
    fn platform_paths_are_stored_without_loss() {
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let path = Path::new(std::ffi::OsStr::from_bytes(b"/tmp/caf\xe9.dng"));
            let stored = StoredPath::new(path);
            assert!(matches!(stored, StoredPath::UnixBytes(_)));
            assert_eq!(stored.path().unwrap(), path);
            assert!(StoredPath::WindowsWide(vec![0x43]).path().is_err());
        }
        let text = StoredPath::new(Path::new("/shoot/ünïcødé.dng"));
        assert_eq!(text, StoredPath::Utf8("/shoot/ünïcødé.dng".into()));
    }
    #[test]
    fn atomic_writes_replace_whole_files() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("nested/session.vkraw");
        write_atomic(&path, "one").unwrap();
        write_atomic(&path, "two").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "two");
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            1
        );
    }
}
