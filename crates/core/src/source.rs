//! Frames to develop, by source file, and the single entry point for reading
//! them. A still is one raw file; a clip is a container holding a sequence of
//! frames, read through the [`Clip`] of its [`Format`].
mod mlv;

use crate::{
    image::OrientOptions,
    raw::{self, Decoded, Normalize, Probed, ShotInfo},
};
use anyhow::{Context, Result, ensure};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::SystemTime,
};

/// One frame to develop: a still raw file, or frame `index` of a clip.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FrameSource {
    pub path: PathBuf,
    pub index: Option<u32>,
}
impl FrameSource {
    pub fn still(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            index: None,
        }
    }
    pub fn clip_frame(path: impl Into<PathBuf>, index: u32) -> Self {
        Self {
            path: path.into(),
            index: Some(index),
        }
    }
}
impl From<PathBuf> for FrameSource {
    fn from(path: PathBuf) -> Self {
        Self::still(path)
    }
}
impl From<&Path> for FrameSource {
    fn from(path: &Path) -> Self {
        Self::still(path)
    }
}
impl std::fmt::Display for FrameSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.index {
            None => write!(f, "{}", self.path.display()),
            Some(index) => write!(f, "{} [{index}]", self.path.display()),
        }
    }
}

/// What every frame of a clip shares.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipSummary {
    pub frames: u32,
    /// Frames per second, as numerator and denominator.
    pub fps: (u32, u32),
    pub probed: Probed,
    /// Conditions that apply to every frame; each developed frame repeats them.
    pub warnings: Vec<String>,
}
/// An open clip. Implementations index the container once when opened and
/// read frames with positional I/O, so one clip serves many threads.
pub trait Clip: Send + Sync {
    fn summary(&self) -> &ClipSummary;
    fn decode(&self, index: u32, normalize: Normalize, orient: OrientOptions) -> Result<Decoded>;
    fn shot_info(&self, index: u32) -> Result<ShotInfo>;
    /// Bytes read from storage to decode frame `index`.
    fn stored_bytes(&self, index: u32) -> Result<usize>;
}
/// A clip container format.
struct Format {
    /// Lowercase.
    extensions: &'static [&'static str],
    /// Files that belong to a clip but are never inputs themselves.
    is_companion: fn(&Path) -> bool,
    open: fn(&Path) -> Result<Arc<dyn Clip>>,
}
const FORMATS: &[Format] = &[mlv::FORMAT];

fn format(path: &Path) -> Option<&'static Format> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    FORMATS
        .iter()
        .find(|f| f.extensions.contains(&extension.as_str()))
}
/// Extensions of every readable input, stills and clips; callers match
/// case-insensitively.
pub fn supported_extensions() -> impl Iterator<Item = &'static str> {
    raw::supported_extensions()
        .iter()
        .copied()
        .chain(FORMATS.iter().flat_map(|f| f.extensions.iter().copied()))
}
/// Whether `path` names a still or clip vkraw can read.
pub fn supported(path: &Path) -> bool {
    is_clip(path)
        || path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
            raw::supported_extensions()
                .iter()
                .any(|s| s.eq_ignore_ascii_case(e))
        })
}
/// Whether `path` names a clip container.
pub fn is_clip(path: &Path) -> bool {
    format(path).is_some()
}
/// Whether `path` is part of a clip but not an input itself, such as an MLV
/// chunk `.M00`.
pub fn is_companion(path: &Path) -> bool {
    FORMATS.iter().any(|f| (f.is_companion)(path))
}

/// Clips kept open, most recently used last.
const CACHED_CLIPS: usize = 16;
struct Cached {
    path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
    clip: Arc<dyn Clip>,
}
static CLIPS: Mutex<Vec<Cached>> = Mutex::new(Vec::new());

/// The clip at `path`, indexed once per process and reopened only when the
/// file's length or modification time changes.
pub fn open_clip(path: &Path) -> Result<Arc<dyn Clip>> {
    let format = format(path).with_context(|| format!("{} is not a clip", path.display()))?;
    let stat = std::fs::metadata(path).with_context(|| format!("open {}", path.display()))?;
    let (len, modified) = (stat.len(), stat.modified().ok());
    {
        let mut clips = CLIPS.lock().unwrap();
        if let Some(i) = clips.iter().position(|c| c.path == path) {
            let cached = clips.remove(i);
            if cached.len == len && cached.modified == modified {
                let clip = cached.clip.clone();
                clips.push(cached);
                return Ok(clip);
            }
        }
    }
    // Index outside the lock: other clips stay available meanwhile.
    let clip = (format.open)(path).with_context(|| format!("open {}", path.display()))?;
    let mut clips = CLIPS.lock().unwrap();
    clips.retain(|c| c.path != path);
    if clips.len() == CACHED_CLIPS {
        clips.remove(0);
    }
    clips.push(Cached {
        path: path.to_owned(),
        len,
        modified,
        clip: clip.clone(),
    });
    Ok(clip)
}
/// The clip holding `source`, with its frame index checked.
fn clip_frame(source: &FrameSource, index: u32) -> Result<Arc<dyn Clip>> {
    let clip = open_clip(&source.path)?;
    ensure!(
        index < clip.summary().frames,
        "{source}: the clip has {} frames",
        clip.summary().frames
    );
    Ok(clip)
}

/// Decode `source`; see [`raw::decode`].
pub fn decode(
    source: &FrameSource,
    normalize: Normalize,
    orient: OrientOptions,
) -> Result<Decoded> {
    match source.index {
        None => raw::decode(still(source)?, normalize, orient),
        Some(i) => clip_frame(source, i)?
            .decode(i, normalize, orient)
            .with_context(|| format!("decode {source}")),
    }
}
/// Stored dimensions and layout from metadata; see [`raw::probe`].
pub fn probe(source: &FrameSource) -> Result<Option<Probed>> {
    match source.index {
        None => raw::probe(still(source)?),
        Some(i) => Ok(Some(clip_frame(source, i)?.summary().probed)),
    }
}
/// What `source` records about its shot; see [`raw::shot_info`].
pub fn shot_info(source: &FrameSource) -> Result<ShotInfo> {
    match source.index {
        None => raw::shot_info(still(source)?),
        Some(i) => clip_frame(source, i)?.shot_info(i),
    }
}
/// What a file looked like when its frames were cached.
pub type Identity = (u64, Option<SystemTime>);
/// The length and modification time of `source`'s file, which identify its
/// contents for the preview cache.
pub fn identity(source: &FrameSource) -> Result<Identity> {
    let stat = std::fs::metadata(&source.path)
        .with_context(|| format!("open {}", source.path.display()))?;
    Ok((stat.len(), stat.modified().ok()))
}
/// Bytes read from storage to decode `source`, for memory planning.
pub fn stored_bytes(source: &FrameSource) -> Result<usize> {
    match source.index {
        None => Ok(usize::try_from(std::fs::metadata(still(source)?)?.len())?),
        Some(i) => clip_frame(source, i)?.stored_bytes(i),
    }
}
/// The path of a still, rejecting a clip named without a frame.
fn still(source: &FrameSource) -> Result<&Path> {
    ensure!(
        !is_clip(&source.path),
        "{source} is a clip; name one of its frames"
    );
    Ok(&source.path)
}
