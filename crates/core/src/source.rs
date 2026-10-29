//! Frames to develop, by source file, and the single entry point for reading
//! them.
use crate::{
    image::OrientOptions,
    raw::{self, Decoded, Normalize, Probed, ShotInfo},
};
use anyhow::{Result, bail};
use std::path::{Path, PathBuf};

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

/// Decode `source`; see [`raw::decode`].
pub fn decode(
    source: &FrameSource,
    normalize: Normalize,
    orient: OrientOptions,
) -> Result<Decoded> {
    match source.index {
        None => raw::decode(&source.path, normalize, orient),
        Some(_) => not_a_clip(source),
    }
}
/// Stored dimensions and layout from metadata; see [`raw::probe`].
pub fn probe(source: &FrameSource) -> Result<Option<Probed>> {
    match source.index {
        None => raw::probe(&source.path),
        Some(_) => not_a_clip(source),
    }
}
/// What `source` records about its shot; see [`raw::shot_info`].
pub fn shot_info(source: &FrameSource) -> Result<ShotInfo> {
    match source.index {
        None => raw::shot_info(&source.path),
        Some(_) => not_a_clip(source),
    }
}
/// Bytes read from storage to decode `source`, for memory planning.
pub fn stored_bytes(source: &FrameSource) -> Result<usize> {
    match source.index {
        None => Ok(usize::try_from(std::fs::metadata(&source.path)?.len())?),
        Some(_) => not_a_clip(source),
    }
}
fn not_a_clip<T>(source: &FrameSource) -> Result<T> {
    bail!("{} is not a clip", source.path.display())
}
