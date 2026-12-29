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
/// The newest version this build reads, and the one it writes sessions as.
/// Version 1 sessions held one `[[frames]]` entry for every frame; version
/// 2 holds one `[[sources]]` entry for a clip or a run of numbered files.
pub const VERSION: u32 = 2;
/// Presets have not changed since version 1, so they are still written as
/// it and older builds keep reading them.
const PRESET_VERSION: u32 = 1;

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
        version: PRESET_VERSION,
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
        version.is_some_and(|v| (1..=VERSION as i64).contains(&v)),
        "{format} version {} is not supported; this build reads versions 1 to {VERSION}",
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
        let name = "{name}.%05d";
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
    // Before JPEG output, sequence names ended in .exr; the format now
    // supplies the extension. Templates still parse with it, but it would
    // misname a JPEG export in the settings.
    if let toml::Value::Table(table) = &mut raw
        && let Some(toml::Value::String(name)) = table.get_mut("sequence-name")
        && name.to_ascii_lowercase().ends_with(".exr")
    {
        name.truncate(name.len() - ".exr".len());
    }
    // Before JPEG output, the colorspace and LUT were ProRes settings; every
    // display-referred format now shares them.
    if let toml::Value::Table(table) = &mut raw
        && !table.contains_key("display")
        && let Some(toml::Value::Table(prores)) = table.get_mut("prores")
    {
        let display: toml::Table = ["colorspace", "lut", "lut-output"]
            .into_iter()
            .filter_map(|key| Some((key.to_owned(), prores.remove(key)?)))
            .collect();
        if !display.is_empty() {
            table.insert("display".into(), display.into());
        }
    }
    // Before the global preview LUT, any loaded LUT always baked into
    // display-referred output using display.colorspace as its shaper.
    if let toml::Value::Table(table) = &mut raw
        && let Some(toml::Value::Table(display)) = table.get_mut("display")
        && display.contains_key("lut")
    {
        if !display.contains_key("lut-shaper")
            && let Some(space) = display.get("colorspace").cloned()
        {
            display.insert("lut-shaper".into(), space);
        }
        if !display.contains_key("apply-lut") {
            display.insert("apply-lut".into(), toml::Value::Boolean(true));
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
/// One queue entry of a version 2 session: a still, the frames of a clip,
/// or a run of numbered files. Frames keep their queue order: entries are
/// in that order, and an entry's frames ascend.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
struct StoredSource {
    /// The still or the clip file; for a run of numbered files, its first.
    path: StoredPath,
    /// Where the queue places it, when that is not `path`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    located: Option<StoredPath>,
    /// A clip's queued frame indices, as ranges: `"0-402"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    clip_frames: Option<String>,
    /// The numbers of a run of numbered files, as ranges: `"1-240,245"`.
    /// Each file is `path` with the last number of its name replaced,
    /// zero-padded to the same width.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    numbers: Option<String>,
    /// The frames that are not ready.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    status: Vec<StoredRun>,
}
/// The status of some of an entry's frames.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
struct StoredRun {
    /// Clip frame indices or file numbers, as ranges; every frame of the
    /// entry when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    frames: Option<String>,
    status: StoredStatus,
}
/// Ascending numbers as text: `1-240,245`.
fn ranges_text(numbers: &[u64]) -> String {
    let mut text = String::new();
    let mut rest = numbers;
    while let Some(&first) = rest.first() {
        let run = rest
            .iter()
            .zip(first..)
            .take_while(|(n, expected)| *n == expected)
            .count();
        if !text.is_empty() {
            text.push(',');
        }
        text.push_str(&first.to_string());
        if run > 1 {
            text.push_str(&format!("-{}", first + run as u64 - 1));
        }
        rest = &rest[run..];
    }
    text
}
/// The most frames one entry may name: a mistyped range must not fill
/// memory.
const MAX_ENTRY_FRAMES: u64 = 10_000_000;
/// The ranges of [`ranges_text`], which must ascend.
fn parse_ranges(text: &str) -> Result<Vec<std::ops::RangeInclusive<u64>>> {
    let mut ranges: Vec<std::ops::RangeInclusive<u64>> = Vec::new();
    let mut frames = 0u64;
    for part in text.split(',') {
        let number = |t: &str| {
            t.trim()
                .parse::<u64>()
                .with_context(|| format!("invalid frame range {text:?}"))
        };
        let (first, last) = match part.split_once('-') {
            Some((first, last)) => (number(first)?, number(last)?),
            None => (number(part)?, number(part)?),
        };
        ensure!(
            first <= last && ranges.last().is_none_or(|r| *r.end() < first),
            "frame range {text:?} does not ascend"
        );
        frames = frames.saturating_add(last - first).saturating_add(1);
        ensure!(
            frames <= MAX_ENTRY_FRAMES,
            "frame range {text:?} names more than {MAX_ENTRY_FRAMES} frames"
        );
        ranges.push(first..=last);
    }
    Ok(ranges)
}
/// The name pattern of a run of numbered files, taken from its first file.
struct Numbered {
    first: PathBuf,
    prefix: OsString,
    width: usize,
}
impl Numbered {
    /// The pattern `path` is the first file of, with its number: None for a
    /// name without a number, or one the pattern would not write back
    /// exactly.
    fn of(path: &Path) -> Option<(Self, u64)> {
        let (key, number, width) = crate::sequence::parse(path)?;
        let pattern = Self {
            first: path.to_owned(),
            prefix: key.prefix,
            width,
        };
        (pattern.file(number)? == path).then_some((pattern, number))
    }
    /// The file numbered `number`.
    fn file(&self, number: u64) -> Option<PathBuf> {
        let mut name = self.prefix.clone();
        name.push(format!("{number:0width$}", width = self.width));
        name.push(".");
        name.push(self.first.extension()?);
        Some(self.first.with_file_name(name))
    }
}
/// The frames of the queue entry being gathered for a session.
struct Gathered {
    path: PathBuf,
    located: PathBuf,
    kind: GatheredKind,
    /// Clip indices or file numbers, ascending; empty for a still.
    positions: Vec<u64>,
    statuses: Vec<StoredStatus>,
}
enum GatheredKind {
    Still,
    Clip,
    Numbered(Numbered),
}
impl Gathered {
    fn start(frame: &Frame, status: StoredStatus) -> Self {
        let path = frame.source.path.clone();
        let (kind, positions) = match frame.source.index {
            Some(index) => (GatheredKind::Clip, vec![u64::from(index)]),
            // Only a file placed under its own path joins a run: the run
            // stores one path for each member.
            None => match Numbered::of(&path).filter(|_| frame.located == path) {
                Some((pattern, number)) => (GatheredKind::Numbered(pattern), vec![number]),
                None => (GatheredKind::Still, Vec::new()),
            },
        };
        Self {
            path,
            located: frame.located.clone(),
            kind,
            positions,
            statuses: vec![status],
        }
    }
    /// Add `frame` if it continues this entry.
    fn take(&mut self, frame: &Frame, status: &StoredStatus) -> bool {
        let last = self.positions.last().copied();
        let position = match (&self.kind, frame.source.index) {
            (GatheredKind::Clip, Some(index))
                if frame.source.path == self.path && frame.located == self.located =>
            {
                u64::from(index)
            }
            (GatheredKind::Numbered(pattern), None) if frame.located == frame.source.path => {
                match crate::sequence::parse(&frame.source.path) {
                    Some((_, number, _))
                        if pattern.file(number).as_deref() == Some(&*frame.source.path) =>
                    {
                        number
                    }
                    _ => return false,
                }
            }
            _ => return false,
        };
        if last.is_some_and(|last| position <= last) {
            return false;
        }
        self.positions.push(position);
        self.statuses.push(status.clone());
        true
    }
    fn finish(self) -> StoredSource {
        let mut status = Vec::new();
        let mut at = 0;
        while at < self.statuses.len() {
            let run = self.statuses[at..]
                .iter()
                .take_while(|s| **s == self.statuses[at])
                .count();
            if self.statuses[at] != StoredStatus::Ready {
                status.push(StoredRun {
                    frames: (run < self.statuses.len())
                        .then(|| ranges_text(&self.positions[at..at + run])),
                    status: self.statuses[at].clone(),
                });
            }
            at += run;
        }
        let ranges = (!self.positions.is_empty()).then(|| ranges_text(&self.positions));
        // A lone numbered file is a still.
        let lone = self.positions.len() == 1;
        let (clip_frames, numbers) = match self.kind {
            GatheredKind::Clip => (ranges, None),
            GatheredKind::Numbered(_) if !lone => (None, ranges),
            GatheredKind::Numbered(_) | GatheredKind::Still => (None, None),
        };
        StoredSource {
            located: (self.located != self.path).then(|| StoredPath::new(&self.located)),
            path: StoredPath::new(&self.path),
            clip_frames,
            numbers,
            status,
        }
    }
}
/// The queue's frames as one entry for each still, clip and run of numbered
/// files.
fn stored_sources(queue: &Queue) -> Vec<StoredSource> {
    let mut sources = Vec::new();
    let mut open: Option<Gathered> = None;
    for frame in queue.frames() {
        let status = stored_status(&frame.status);
        if open.as_mut().is_some_and(|open| open.take(frame, &status)) {
            continue;
        }
        sources.extend(open.take().map(Gathered::finish));
        open = Some(Gathered::start(frame, status));
    }
    sources.extend(open.map(Gathered::finish));
    sources
}
fn stored_status(status: &Status) -> StoredStatus {
    match status {
        Status::Ready => StoredStatus::Ready,
        Status::Succeeded { .. } => StoredStatus::Succeeded,
        Status::Skipped => StoredStatus::Skipped,
        Status::Failed(message) => StoredStatus::Failed {
            message: message.clone(),
        },
        Status::Cancelled => StoredStatus::Cancelled,
        // Work in progress never resumes.
        Status::Queued | Status::Stage(_) | Status::Interrupted => StoredStatus::Interrupted,
    }
}
fn restored_status(status: &StoredStatus) -> Status {
    match status {
        StoredStatus::Ready => Status::Ready,
        StoredStatus::Succeeded => Status::Succeeded {
            elapsed: Duration::ZERO,
            warnings: Vec::new(),
        },
        StoredStatus::Skipped => Status::Skipped,
        StoredStatus::Failed { message } => Status::Failed(message.clone()),
        StoredStatus::Cancelled => Status::Cancelled,
        StoredStatus::Interrupted => Status::Interrupted,
    }
}
impl StoredSource {
    /// The entry's frames in order: source, placement and status.
    fn frames(&self) -> Result<Vec<(FrameSource, PathBuf, Status)>> {
        let path = self.path.path()?;
        let located = match &self.located {
            Some(located) => located.path()?,
            None => path.clone(),
        };
        let mut runs = Vec::new();
        for run in &self.status {
            let ranges = run.frames.as_deref().map(parse_ranges).transpose()?;
            runs.push((ranges, restored_status(&run.status)));
        }
        let status = |position: u64| {
            runs.iter()
                .find(|(ranges, _)| {
                    ranges
                        .as_ref()
                        .is_none_or(|ranges| ranges.iter().any(|r| r.contains(&position)))
                })
                .map_or(Status::Ready, |(_, status)| status.clone())
        };
        let mut frames = Vec::new();
        match (&self.clip_frames, &self.numbers) {
            (Some(_), Some(_)) => bail!("a queue entry is a clip or numbered files, not both"),
            (Some(indices), None) => {
                for index in parse_ranges(indices)?.into_iter().flatten() {
                    let index = u32::try_from(index).context("clip frame index")?;
                    frames.push((
                        FrameSource::clip_frame(&path, index),
                        located.clone(),
                        status(u64::from(index)),
                    ));
                }
            }
            (None, Some(numbers)) => {
                let (pattern, _) = Numbered::of(&path)
                    .with_context(|| format!("{} has no frame number", path.display()))?;
                for number in parse_ranges(numbers)?.into_iter().flatten() {
                    let file = pattern.file(number).context("numbered file name")?;
                    frames.push((FrameSource::still(&file), file, status(number)));
                }
            }
            (None, None) => frames.push((FrameSource::still(&path), located, status(0))),
        }
        Ok(frames)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum StoredKey {
    Root(u32),
    Folder(u32, StoredPath),
    Loose,
    /// Legacy: sequences are no longer expandable folders, accepted on read.
    Sequence(toml::Value),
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
    /// Version 1's queue, one entry for every frame: read, never written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    frames: Vec<StoredFrame>,
    #[serde(default)]
    sources: Vec<StoredSource>,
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
    let used_roots: std::collections::HashSet<_> =
        session.queue.frames().filter_map(|f| f.root).collect();
    let live_folders = session.queue.folder_keys(session.settings.lift_sequences());
    let mut expanded: Vec<&NodeKey> = session
        .expanded
        .iter()
        .filter(|k| live_folders.contains(*k))
        .collect();
    expanded.sort();
    expanded.dedup();
    let file = SessionFile {
        format: FORMAT.into(),
        version: VERSION,
        platform: platform().into(),
        output_directory: session.output_directory.map(StoredPath::new),
        detect_sequences: session.queue.detect_sequences(),
        display: session.display,
        viewer: session.viewer,
        viewer_open: session.viewer_open,
        expanded: expanded
            .into_iter()
            .filter_map(|k| match k {
                NodeKey::Root(r) => Some(StoredKey::Root(*r)),
                NodeKey::Folder(r, p) => Some(StoredKey::Folder(*r, StoredPath::new(p))),
                NodeKey::Loose => Some(StoredKey::Loose),
                NodeKey::Sequence(_) | NodeKey::Frame(_) => None,
            })
            .collect(),
        roots: session
            .queue
            .roots()
            .iter()
            .filter(|r| used_roots.contains(&r.id))
            .map(|r| StoredRoot {
                id: r.id,
                path: StoredPath::new(&r.path),
                namespace: StoredPath::from_os(&r.namespace),
            })
            .collect(),
        frames: Vec::new(),
        sources: stored_sources(session.queue),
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
    // A clip's file is looked up once, not for each of its frames.
    let mut found = std::collections::HashMap::new();
    let mut restore = |queue: &mut Queue, id, source: FrameSource, located, status| {
        let exists = *found
            .entry(source.path.clone())
            .or_insert_with(|| source.path.is_file());
        missing += usize::from(!exists);
        queue.restore(Frame {
            id,
            source,
            located,
            root: None,
            status,
            missing: !exists,
        });
    };
    let mut next = 0;
    for frame in &file.frames {
        let (Some(p), Some(located)) = (
            path(&frame.path, &mut info),
            path(&frame.located, &mut info),
        ) else {
            continue;
        };
        let source = FrameSource {
            path: p,
            index: frame.index,
        };
        next = next.max(frame.id + 1);
        let status = restored_status(&frame.status);
        restore(&mut queue, frame.id, source, located, status);
    }
    // Version 2 stores no ids: frames are numbered in their stored order.
    for stored in &file.sources {
        match stored.frames() {
            Ok(frames) => {
                for (source, located, status) in frames {
                    restore(&mut queue, next, source, located, status);
                    next += 1;
                }
            }
            Err(e) => info.push(format!("a queue entry was not restored: {e:#}")),
        }
    }
    if missing > 0 {
        info.push(format!("{missing} queued source file(s) are missing"));
    }
    queue.prune_unused_roots();
    let live_folders = queue.folder_keys(settings.lift_sequences());
    let expanded = file
        .expanded
        .iter()
        .filter_map(|k| match k {
            StoredKey::Root(r) => Some(NodeKey::Root(*r)),
            StoredKey::Folder(r, p) => p.path().ok().map(|p| NodeKey::Folder(*r, p)),
            StoredKey::Loose => Some(NodeKey::Loose),
            StoredKey::Sequence(_) => None,
        })
        .filter(|k| live_folders.contains(k))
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
        s.display.colorspace = "awg3-logc3".into();
        s.display.lut = Some("/looks/show.cube".into());
        s.display.lut_shaper = "awg4-logc4".into();
        s.display.apply_lut = true;
        s.display.lut_output = crate::settings::LutOutput::Rec2100Pq;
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
    fn colorspace_and_lut_saved_as_prores_settings_load_as_display_settings() {
        let old = format!(
            "format = \"{FORMAT}\"\nversion = 1\nname = \"old\"\n[settings]\nformat = \"prores\"\n\
             [settings.prores]\nprofile = \"4444\"\ncolorspace = \"awg3-logc3\"\n\
             lut = \"/looks/show.cube\"\nlut-output = \"rec2100-pq\"\n"
        );
        let loaded = parse_preset(&old, &Registries::BUILTIN).unwrap();
        assert!(loaded.notes.is_empty(), "{:?}", loaded.notes);
        let s = loaded.value.1;
        assert_eq!(s.prores.profile, "4444");
        assert_eq!(s.display.colorspace, "awg3-logc3");
        assert_eq!(s.display.lut_shaper, "awg3-logc3");
        assert!(s.display.apply_lut);
        assert_eq!(
            s.display.lut.as_deref(),
            Some(Path::new("/looks/show.cube"))
        );
        assert_eq!(s.display.lut_output, crate::settings::LutOutput::Rec2100Pq);
    }
    #[test]
    fn legacy_display_lut_migrates_shaper_and_apply_lut() {
        let old = format!(
            "format = \"{FORMAT}\"\nversion = 2\nname = \"legacy\"\n[settings]\nformat = \"prores\"\n\
             [settings.display]\ncolorspace = \"awg4-logc4\"\n\
             lut = \"/looks/show.cube\"\nlut-output = \"rec709\"\n"
        );
        let loaded = parse_preset(&old, &Registries::BUILTIN).unwrap();
        assert!(loaded.notes.is_empty(), "{:?}", loaded.notes);
        let d = &loaded.value.1.display;
        assert_eq!(d.colorspace, "awg4-logc4");
        assert_eq!(d.lut_shaper, "awg4-logc4");
        assert!(d.apply_lut);
    }
    #[test]
    fn start_frame_defaults_to_1001_and_round_trips_auto_and_numbers() {
        assert_eq!(Settings::default().start_frame, Some(1001));
        for start in [None, Some(0), Some(1), Some(1001)] {
            let s = Settings {
                start_frame: start,
                ..Default::default()
            };
            let text = preset_text("start", &s).unwrap();
            let loaded = parse_preset(&text, &Registries::BUILTIN).unwrap();
            assert!(loaded.notes.is_empty(), "{:?}", loaded.notes);
            assert_eq!(loaded.value.1.start_frame, start);
        }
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
        assert_eq!(flat.value.1.sequence_name, "{name}.%05d");
        assert_eq!(flat.notes.len(), 1, "{:?}", flat.notes);
        let kept = preset(false);
        assert_eq!(kept.value.1.sequence_name, crate::sequence_name::DEFAULT);
        assert!(kept.notes.is_empty(), "{:?}", kept.notes);
    }
    #[test]
    fn sequence_names_saved_with_exr_lose_it() {
        for (saved, loaded) in [
            ("{name}/{name}.%05d.exr", crate::sequence_name::DEFAULT),
            ("{name}_####.EXR", "{name}_####"),
            ("{name}.%05d", "{name}.%05d"),
        ] {
            let preset = format!(
                "format = \"{FORMAT}\"\nversion = 1\n[settings]\nsequence-name = \"{saved}\"\n"
            );
            let preset = parse_preset(&preset, &Registries::BUILTIN).unwrap();
            assert_eq!(preset.value.1.sequence_name, loaded);
            assert!(preset.notes.is_empty(), "{:?}", preset.notes);
        }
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
    fn sessions_restore_the_queue_in_order_missing_sources_and_interrupt_active_work() {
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
        let expanded = [NodeKey::Root(0), NodeKey::Folder(0, "a".into())];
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
        assert_eq!(
            (
                text.matches("[[sources]]").count(),
                text.matches("clip-frames = \"0-1\"").count()
            ),
            (3, 1),
            "the clip is one entry: {text}"
        );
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
    /// The queue's frames as `(source, placement, status)`, in order.
    fn frames_of(queue: &Queue) -> Vec<(FrameSource, PathBuf, Status)> {
        queue
            .frames()
            .map(|f| (f.source.clone(), f.located.clone(), f.status.clone()))
            .collect()
    }
    fn session_of(queue: &Queue) -> String {
        session_text(&SessionRef {
            settings: &Settings::default(),
            queue,
            expanded: &[],
            output_directory: None,
            display: Display::default(),
            viewer: None,
            viewer_open: false,
            clip_exposures: &ClipExposures::default(),
            clip_ranges: &ClipRanges::default(),
        })
        .unwrap()
    }
    /// A session holds one entry for a clip and one for a run of numbered
    /// files, however many frames they have, and restores every frame with
    /// its place in the queue and its status.
    #[test]
    fn a_clip_or_a_run_of_numbered_files_is_one_session_entry() {
        use crate::queue::{Added, Candidate};
        let d = tempfile::tempdir().unwrap();
        let root = d.path().canonicalize().unwrap();
        let mut queue = Queue::new();
        let add = |queue: &mut Queue, source: FrameSource, located: PathBuf| {
            if source.index.is_none_or(|i| i == 0) {
                std::fs::write(&source.path, []).unwrap();
            }
            let Added::New(id) = queue.add(Candidate { source, located }) else {
                panic!("duplicate")
            };
            id
        };
        let clip = root.join("A001.braw");
        let clip_ids: Vec<_> = (0..400)
            .map(|i| add(&mut queue, FrameSource::clip_frame(&clip, i), clip.clone()))
            .collect();
        // Numbered files with a gap, an upper-case extension and a number
        // that outgrows its padding.
        let numbered: Vec<_> = [8, 9, 10, 12, 13]
            .into_iter()
            .map(|n| root.join(format!("take_{n:02}.DNG")))
            .collect();
        let numbered_ids: Vec<_> = numbered
            .iter()
            .map(|p| add(&mut queue, FrameSource::still(p), p.clone()))
            .collect();
        // Not a member of that run: other padding, then no number at all,
        // then a numbered file the queue places elsewhere.
        let other = root.join("take_014.DNG");
        add(&mut queue, FrameSource::still(&other), other);
        let plain = root.join("still.dng");
        add(&mut queue, FrameSource::still(&plain), plain);
        let linked = root.join("take_15.DNG");
        add(
            &mut queue,
            FrameSource::still(&linked),
            root.join("link_15.DNG"),
        );
        for id in &clip_ids[10..20] {
            queue.frame_mut(*id).unwrap().status = Status::Failed("bad".into());
        }
        queue.frame_mut(clip_ids[399]).unwrap().status = Status::Cancelled;
        for id in &numbered_ids {
            queue.frame_mut(*id).unwrap().status = Status::Skipped;
        }
        let text = session_of(&queue);
        assert_eq!(text.matches("[[sources]]").count(), 5, "{text}");
        assert!(!text.contains("[[frames]]"), "{text}");
        assert!(text.contains("clip-frames = \"0-399\""), "{text}");
        assert!(text.contains("numbers = \"8-10,12-13\""), "{text}");
        assert!(text.contains("frames = \"10-19\""), "{text}");
        assert!(text.contains("frames = \"399\""), "{text}");
        assert_eq!(text.matches("located").count(), 1, "{text}");
        assert!(text.len() < 4000, "{} bytes", text.len());
        let loaded = parse_session(&text, &Registries::BUILTIN).unwrap();
        assert!(loaded.info.is_empty(), "{:?}", loaded.info);
        let restored = frames_of(&loaded.value.queue);
        assert_eq!(restored.len(), 408);
        assert_eq!(restored, frames_of(&queue));
    }
    /// Version 1 sessions, with an entry and an id for every frame, still
    /// load, and are written back as version 2.
    #[test]
    fn version_1_sessions_load_and_are_saved_as_version_2() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().canonicalize().unwrap();
        let clip = root.join("A001.braw");
        std::fs::write(&clip, []).unwrap();
        let path = clip.to_str().unwrap();
        let mut text =
            String::from("format = \"vkraw\"\nversion = 1\nplatform = \"unix\"\nroots = []\n");
        for (id, index) in [(40, 0), (41, 1), (43, 2)] {
            let status = if index == 1 {
                "\"skipped\""
            } else {
                "\"ready\""
            };
            text.push_str(&format!(
                "[[frames]]\nid = {id}\nindex = {index}\nstatus = {status}\n\
                 [frames.path]\nutf8 = {path:?}\n[frames.located]\nutf8 = {path:?}\n"
            ));
        }
        text.push_str("[settings]\n");
        let loaded = parse_session(&text, &Registries::BUILTIN).unwrap();
        let queue = loaded.value.queue;
        assert_eq!(
            queue.frames().map(|f| f.id).collect::<Vec<_>>(),
            [40, 41, 43]
        );
        assert_eq!(queue.frame(41).unwrap().status, Status::Skipped);
        let saved = session_of(&queue);
        assert!(saved.contains("version = 2") && saved.contains("clip-frames = \"0-2\""));
        assert!(!saved.contains("[[frames]]"), "{saved}");
        assert_eq!(
            frames_of(
                &parse_session(&saved, &Registries::BUILTIN)
                    .unwrap()
                    .value
                    .queue
            ),
            frames_of(&queue)
        );
        // A later version is refused, not read as an empty queue.
        let later = saved.replace("version = 2", "version = 3");
        assert!(parse_session(&later, &Registries::BUILTIN).is_err());
    }
    #[test]
    fn frame_ranges_round_trip_and_reject_what_does_not_ascend() {
        for (numbers, text) in [
            (vec![5], "5"),
            (vec![0, 1, 2], "0-2"),
            (vec![1, 2, 4, 7, 8, 9], "1-2,4,7-9"),
        ] {
            assert_eq!(ranges_text(&numbers), text);
            let parsed: Vec<u64> = parse_ranges(text).unwrap().into_iter().flatten().collect();
            assert_eq!(parsed, numbers);
        }
        for bad in ["", "a", "3-1", "1-2,2-3", "5,1", "0-99999999999"] {
            assert!(parse_ranges(bad).is_err(), "{bad:?}");
        }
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
    #[test]
    fn sessions_omit_unreferenced_roots_and_stale_expanded_keys() {
        let mut queue = Queue::new();
        let old = queue.add_root("/old".into(), "old".into());
        let old_frame = match queue.add(Candidate {
            source: PathBuf::from("/old/sub/1.dng").into(),
            located: PathBuf::from("/old/sub/1.dng"),
        }) {
            Added::New(id) => id,
            _ => panic!(),
        };
        // Removing leaves the old root in undo history, not in active frames.
        assert_eq!(queue.remove(&[old_frame]).removed, 1);

        let live = queue.add_root("/live".into(), "live".into());
        queue.add(Candidate {
            source: PathBuf::from("/live/day1/a.dng").into(),
            located: PathBuf::from("/live/day1/a.dng"),
        });

        let expanded = [
            NodeKey::Root(old),
            NodeKey::Folder(old, "sub".into()),
            NodeKey::Loose,
            NodeKey::Sequence(crate::sequence::Key {
                directory: "/old".into(),
                prefix: "clip_".into(),
                extension: "dng".into(),
                clip: false,
            }),
            NodeKey::Root(live),
            NodeKey::Folder(live, "day1".into()),
            NodeKey::Folder(live, "gone".into()),
        ];

        let text = session_text(&SessionRef {
            settings: &Settings::default(),
            queue: &queue,
            expanded: &expanded,
            output_directory: None,
            display: Display::default(),
            viewer: None,
            viewer_open: false,
            clip_exposures: &ClipExposures::default(),
            clip_ranges: &ClipRanges::default(),
        })
        .unwrap();

        assert_eq!(text.matches("[[roots]]").count(), 1, "{text}");
        assert!(!text.contains("/old"), "{text}");
        assert!(!text.contains("gone"), "{text}");
        assert!(!text.contains("loose"), "{text}");
        assert!(!text.contains("clip_"), "{text}");

        let restored = parse_session(&text, &Registries::BUILTIN).unwrap().value;
        assert_eq!(restored.queue.roots().len(), 1);
        assert_eq!(restored.queue.roots()[0].id, live);
        assert_eq!(
            restored.expanded,
            [NodeKey::Root(live), NodeKey::Folder(live, "day1".into())]
        );

        // Undo in memory still restores the removed frame under its original root.
        assert_eq!(queue.undo(), 1);
        assert_eq!(queue.frame(old_frame).unwrap().root, Some(old));
    }
    #[test]
    fn loading_a_legacy_session_prunes_dead_roots_and_expanded_entries() {
        let text = r#"
format = "vkraw"
version = 2
platform = "unix"
expanded = [
    { root = 0 },
    { folder = [0, { utf8 = "sub" }] },
    { root = 5 },
    { folder = [5, { utf8 = "missing" }] },
    "loose",
    { sequence = { directory = { utf8 = "/old" }, prefix = { utf8 = "shot_" }, extension = { utf8 = "dng" } } },
]

[[roots]]
id = 0
path = { utf8 = "/old" }
namespace = { utf8 = "old" }

[[roots]]
id = 5
path = { utf8 = "/live" }
namespace = { utf8 = "live" }

[[sources]]
path = { utf8 = "/live/a.dng" }

[settings]
algorithm = "dmod"
"#;
        let loaded = parse_session(text, &Registries::BUILTIN).unwrap().value;
        assert_eq!(loaded.queue.roots().len(), 1);
        assert_eq!(loaded.queue.roots()[0].id, 5);
        assert_eq!(loaded.expanded, [NodeKey::Root(5)]);
    }
    #[test]
    fn dng_settings_round_trip_through_presets_and_legacy_presets_default_cleanly() {
        use crate::settings::{DngBitDepth, DngCodec, DngLinearization, Format};
        let mut s = Settings {
            format: Format::Dng,
            ..Default::default()
        };
        s.dng.compression = DngCodec::Lj92;
        s.dng.bit_depth = DngBitDepth::Bits10;
        s.dng.linearization = DngLinearization::Source;
        s.dng.lj92_predictor = 4;
        s.dng.baseline_exposure = false;
        s.dng.preserve_names = false;
        s.dng.copy_sidecars = false;
        s.dng.thumbnail = true;
        s.dng.preview = true;
        let text = preset_text("Sigma FP 10-bit", &s).unwrap();
        let loaded = parse_preset(&text, &Registries::BUILTIN).unwrap();
        assert!(loaded.notes.is_empty(), "{:?}", loaded.notes);
        assert_eq!(loaded.value.0, "Sigma FP 10-bit");
        assert_eq!(loaded.value.1, s);

        // Genuine pre-DNG legacy preset TOML (no `[settings.dng]` table) loads cleanly.
        let legacy = r#"
format = "vkraw"
version = 1
name = "Pre-DNG Legacy"

[settings]
algorithm = "dmod"
format = "exr"
compression = "zips"
"#;
        let legacy_loaded = parse_preset(legacy, &Registries::BUILTIN).unwrap();
        assert!(legacy_loaded.notes.is_empty(), "{:?}", legacy_loaded.notes);
        assert_eq!(legacy_loaded.value.1.format, Format::Exr);
        assert_eq!(
            legacy_loaded.value.1.dng,
            crate::settings::DngSettings::default()
        );
    }
}
