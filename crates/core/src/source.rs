//! Frames to develop, by source file, and the single entry point for reading
//! them. A still is one raw file; a clip is a container holding a sequence of
//! frames, read through the [`Clip`] of its [`Format`].
mod braw;
mod mlv;
pub(crate) mod prores_raw;

use crate::{
    backend::{ComputeBackend, CpuBackend, Route},
    image::Size,
    raw::{self, DecodeRequest, Decoded, Layout, Level, Probed, Samples, ShotInfo},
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
    /// Sensel size.
    pub size: Size,
    pub layouts: Layouts,
}
impl ClipSummary {
    /// What [`Clip::decode`] yields for `samples`: layout and size. A level
    /// the clip lacks gives its smallest. Without levels an RGB-only clip
    /// decodes at full size and a clip that has its mosaic gives that.
    pub fn probed(&self, samples: Samples) -> Probed {
        let rgb = |size| Probed {
            size,
            layout: Layout::Rgb,
        };
        let level = |levels: Levels| match samples {
            Samples::Downscaled(l) => levels.resolve(l).map(|(_, size)| size),
            Samples::Mosaic => None,
        };
        match self.layouts {
            Layouts::Mosaic => Probed::mosaic(self.size),
            Layouts::Rgb { levels } => rgb(level(levels).unwrap_or(self.size)),
            Layouts::Either { levels } => level(levels).map_or(Probed::mosaic(self.size), rgb),
        }
    }
}
/// The layouts a clip's decoder can deliver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layouts {
    /// Only the mosaic (MLV).
    Mosaic,
    /// Only demosaiced RGB (a decoder that cannot give its mosaic, such as
    /// Blackmagic RAW's): at full size for every request but these levels.
    Rgb { levels: Levels },
    /// The mosaic at full size, or the decoder's RGB at these levels.
    Either { levels: Levels },
}
/// The sizes of a clip's reduced decodes ([`Level`]), level 1 first. A clip
/// offers its levels from 1 up to its smallest.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Levels([Option<Size>; 3]);
impl Levels {
    /// Levels delivering `sizes`, largest first; at most three are kept.
    pub fn new(sizes: impl IntoIterator<Item = Size>) -> Self {
        let mut levels = [None; 3];
        for (level, size) in levels.iter_mut().zip(sizes) {
            *level = Some(size);
        }
        Self(levels)
    }
    /// The level a request for `level` decodes at, that level or the clip's
    /// smallest when it has fewer, and its size; None without levels.
    pub fn resolve(&self, level: Level) -> Option<(Level, Size)> {
        Level::ALL[..=level.index()]
            .iter()
            .rev()
            .find_map(|&l| self.0[l.index()].map(|size| (l, size)))
    }
}
/// A clip known at least by its summary. Implementations index the container
/// once, when a frame is first requested, and read frames with positional
/// I/O, so one clip serves many threads.
pub trait Clip: Send + Sync {
    fn summary(&self) -> &ClipSummary;
    /// Frame `index` as `request` asks, or in the layout the clip has when
    /// it cannot honour `request.samples`; [`ClipSummary::probed`] says which.
    /// A decoder that can run on a GPU asks `backend` and reports where it
    /// ran in `route`.
    fn decode(
        &self,
        index: u32,
        request: DecodeRequest,
        backend: &dyn ComputeBackend,
        route: &mut Route,
    ) -> Result<Decoded>;
    /// Frame `index` as `request` asks, deferred for a backend that decodes
    /// it with the rest of the develop ([`raw::DeferredFrame`]); None for a
    /// frame whose decode only runs on the host, which [`Self::decode`]
    /// then decodes.
    fn deferred(
        &self,
        _index: u32,
        _source: &FrameSource,
        _request: DecodeRequest,
        _allow: Deferral,
    ) -> Result<Option<raw::DeferredFrame>> {
        Ok(None)
    }
    fn shot_info(&self, index: u32) -> Result<ShotInfo>;
    /// Bytes read from storage to decode frame `index`.
    fn stored_bytes(&self, index: u32) -> Result<usize>;
    /// Files this clip holds open.
    fn open_files(&self) -> usize;
    /// Decode frame `index` into a raw [`crate::dng::DngInput`] for DNG transcoding.
    fn decode_dng_input(&self, _index: u32) -> Result<crate::dng::DngInput> {
        anyhow::bail!("DNG export does not support this clip container")
    }
}
/// A clip container format.
struct Format {
    /// Lowercase.
    extensions: &'static [&'static str],
    /// Whether a file with one of the extensions is this format, for an
    /// extension other containers share; the error says what the file is.
    /// Only [`supported`] asks, so the per-frame paths never pay for it.
    accepts: fn(&Path) -> Result<()>,
    /// Files that belong to a clip but are never inputs themselves.
    is_companion: fn(&Path) -> bool,
    open: fn(&Path) -> Result<Arc<dyn Clip>>,
}
const FORMATS: &[Format] = &[mlv::FORMAT, prores_raw::FORMAT, braw::FORMAT];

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
/// Whether `path` names a still or clip vkraw can read. For a clip
/// extension that other containers share (`.mov`), the file's contents
/// decide, so a walk skips other movies as it skips any other file.
pub fn supported(path: &Path) -> bool {
    format(path).is_some_and(|f| (f.accepts)(path).is_ok())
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

/// Files the clip cache may hold open. A clip indexed since it was cached can
/// overrun this until the next lookup.
const OPEN_FILES: usize = 128;
struct Cached {
    path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
    clip: Arc<dyn Clip>,
}
/// Most recently used last.
static CLIPS: Mutex<Vec<Cached>> = Mutex::new(Vec::new());

/// Drop the least recently used clips holding files until `OPEN_FILES` is
/// met. Clips that hold none cost only their summary, so they stay.
fn evict(clips: &mut Vec<Cached>) {
    let mut open: usize = clips.iter().map(|c| c.clip.open_files()).sum();
    clips.retain(|c| {
        let files = c.clip.open_files();
        let keep = files == 0 || open <= OPEN_FILES;
        if !keep {
            open -= files;
        }
        keep
    });
}
/// The clip at `path`, indexed at most once per process and reopened only
/// when the file's length or modification time changes.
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
                evict(&mut clips);
                return Ok(clip);
            }
        }
    }
    // Open outside the lock: other clips stay available meanwhile.
    let clip = (format.open)(path).with_context(|| format!("open {}", path.display()))?;
    let mut clips = CLIPS.lock().unwrap();
    clips.retain(|c| c.path != path);
    clips.push(Cached {
        path: path.to_owned(),
        len,
        modified,
        clip: clip.clone(),
    });
    evict(&mut clips);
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

/// Decode `source` on the host; see [`decode_on`].
pub fn decode(source: &FrameSource, request: DecodeRequest) -> Result<Decoded> {
    decode_on(source, request, &CpuBackend, &mut Route::default())
}
/// Decode `source`; see [`raw::decode`]. A still ignores
/// `request.samples`. A clip whose decoder can run on a GPU asks `backend`
/// (Blackmagic RAW's full-size decode) and reports where it ran in `route`.
pub fn decode_on(
    source: &FrameSource,
    request: DecodeRequest,
    backend: &dyn ComputeBackend,
    route: &mut Route,
) -> Result<Decoded> {
    match source.index {
        None => raw::decode(still(source)?, request.normalize, request.orient),
        Some(i) => clip_frame(source, i)?
            .decode(i, request, backend, route)
            .with_context(|| format!("decode {source}")),
    }
}
/// Which deferred frames a develop takes ([`Clip::deferred`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Deferral {
    /// RGB decoded and developed in one go: no host stage reads the RGB
    /// ([`crate::develop::defers`]).
    pub rgb: bool,
    /// A mosaic kept on the GPU whose host stages read only its highlights
    /// ([`crate::develop::defers_sparse`]).
    pub mosaic: bool,
}
impl Deferral {
    pub fn any(self) -> bool {
        self.rgb || self.mosaic
    }
}
/// `source` as `request` asks, its RGB deferred to the develop when its clip
/// can be decoded with it ([`Clip::deferred`]); otherwise decoded as
/// [`decode_on`] decodes it.
pub fn decode_deferred(
    source: &FrameSource,
    request: DecodeRequest,
    backend: &dyn ComputeBackend,
    route: &mut Route,
) -> Result<Decoded> {
    let allow = Deferral {
        rgb: true,
        mosaic: false,
    };
    decode_deferred_with(source, request, allow, backend, route)
}
/// [`decode_deferred`] for the deferred frames `allow` names.
pub fn decode_deferred_with(
    source: &FrameSource,
    request: DecodeRequest,
    allow: Deferral,
    backend: &dyn ComputeBackend,
    route: &mut Route,
) -> Result<Decoded> {
    if let Some(i) = source.index
        && let Some(frame) = clip_frame(source, i)?
            .deferred(i, source, request, allow)
            .with_context(|| format!("decode {source}"))?
    {
        return Ok(Decoded::Deferred(frame));
    }
    decode_on(source, request, backend, route)
}
/// Decode `source` (still RAW, MLV frame, or ProRes RAW frame) into a
/// [`crate::dng::DngInput`] for DNG recompression / transcoding.
pub fn decode_dng_input(
    source: &FrameSource,
    verify_digest: bool,
    preview: bool,
    thumbnail: bool,
) -> Result<(crate::dng::DngInput, crate::dng::EmbeddedPreviews)> {
    match source.index {
        None => crate::dng::decode_rawler_input(still(source)?, verify_digest, preview, thumbnail),
        Some(i) => {
            let input = clip_frame(source, i)?
                .decode_dng_input(i)
                .with_context(|| format!("decode {source} for DNG export"))?;
            Ok((input, crate::dng::EmbeddedPreviews::default()))
        }
    }
}
/// Dimensions and layout from metadata of what [`decode`] yields for
/// `samples`; see [`raw::probe`].
pub fn probe(source: &FrameSource, samples: Samples) -> Result<Option<Probed>> {
    match source.index {
        None => raw::probe(still(source)?),
        Some(i) => Ok(Some(clip_frame(source, i)?.summary().probed(samples))),
    }
}
/// What `source` records about its shot; see [`raw::shot_info`].
pub fn shot_info(source: &FrameSource) -> Result<ShotInfo> {
    match source.index {
        None => raw::shot_info(still(source)?),
        Some(i) => clip_frame(source, i)?.shot_info(i),
    }
}
/// When `source` was captured, if it records a full date and time. Sources
/// record the wall-clock time without a zone, which is read as local time.
/// A source that cannot be read, or records only a date, has no capture time.
pub fn captured_at(source: &FrameSource) -> Option<SystemTime> {
    local_time(&shot_info(source).ok()?.captured?)
}
/// `recorded`, as `YYYY:MM:DD HH:MM:SS` wall-clock time, in the local zone.
pub(crate) fn local_time(recorded: &str) -> Option<SystemTime> {
    let time = chrono::NaiveDateTime::parse_from_str(recorded, "%Y:%m:%d %H:%M:%S").ok()?;
    Some(time.and_local_timezone(chrono::Local).earliest()?.into())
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

/// Positional read of `buf.len()` bytes at `offset`, without moving the
/// file's cursor, so one `File` serves every decoding thread of a clip.
/// A short file is an error.
pub fn read_at(file: &std::fs::File, offset: u64, buf: &mut [u8]) -> Result<()> {
    read_exact_at(file, offset, buf)
        .with_context(|| format!("reading {} bytes at byte {offset}", buf.len()))
}
#[cfg(unix)]
fn read_exact_at(file: &std::fs::File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}
/// Windows has no `read_exact_at`: `seek_read` may return fewer bytes than
/// asked, so loop until the buffer is full.
#[cfg(windows)]
fn read_exact_at(file: &std::fs::File, offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::{io::ErrorKind, os::windows::fs::FileExt};
    let mut offset = offset;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_recorded_time_is_local_wall_clock() {
        let utc = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_714_564_800);
        let local = super::local_time("2024:05:01 12:00:00").unwrap();
        // The same wall-clock reading is at most a day from its UTC instant.
        let apart = local.duration_since(utc).unwrap_or_else(|e| e.duration());
        assert!(apart <= std::time::Duration::from_secs(14 * 3600));
        assert_eq!(super::local_time("2024:05:01"), None);
        assert_eq!(super::local_time("2024:13:40 12:00:00"), None);
        assert_eq!(super::local_time(""), None);
    }
    use super::*;
    use anyhow::bail;

    struct Stub(usize);
    impl Clip for Stub {
        fn summary(&self) -> &ClipSummary {
            unimplemented!()
        }
        fn decode(
            &self,
            _: u32,
            _: DecodeRequest,
            _: &dyn ComputeBackend,
            _: &mut Route,
        ) -> Result<Decoded> {
            bail!("stub")
        }
        fn shot_info(&self, _: u32) -> Result<ShotInfo> {
            bail!("stub")
        }
        fn stored_bytes(&self, _: u32) -> Result<usize> {
            bail!("stub")
        }
        fn open_files(&self) -> usize {
            self.0
        }
    }
    fn cached(files: &[usize]) -> Vec<Cached> {
        files
            .iter()
            .enumerate()
            .map(|(i, &files)| Cached {
                path: i.to_string().into(),
                len: 0,
                modified: None,
                clip: Arc::new(Stub(files)),
            })
            .collect()
    }
    fn paths(clips: &[Cached]) -> Vec<String> {
        clips.iter().map(|c| c.path.display().to_string()).collect()
    }

    #[test]
    fn summaries_say_what_each_request_yields() {
        let size = Size::new(4000, 2250).unwrap();
        let summary = |layouts| ClipSummary {
            frames: 1,
            fps: (24, 1),
            size,
            layouts,
        };
        let probed = |layout, width, height| Probed {
            size: Size::new(width, height).unwrap(),
            layout,
        };
        let one = Samples::Downscaled(Level::One);
        let two = Samples::Downscaled(Level::Two);
        let three = Samples::Downscaled(Level::Three);
        let mosaic = summary(Layouts::Mosaic);
        for samples in [Samples::Mosaic, two] {
            assert_eq!(mosaic.probed(samples), probed(Layout::Mosaic, 4000, 2250));
        }
        let rgb = summary(Layouts::Rgb {
            levels: Levels::default(),
        });
        for samples in [Samples::Mosaic, two] {
            assert_eq!(rgb.probed(samples), probed(Layout::Rgb, 4000, 2250));
        }
        // Two levels at a large-block clip's two thirds and third.
        let levels =
            Levels::new([(2666, 1500), (1333, 750)].map(|(w, h)| Size::new(w, h).unwrap()));
        let leveled = summary(Layouts::Rgb { levels });
        assert_eq!(
            leveled.probed(Samples::Mosaic),
            probed(Layout::Rgb, 4000, 2250)
        );
        assert_eq!(leveled.probed(one), probed(Layout::Rgb, 2666, 1500));
        assert_eq!(leveled.probed(two), probed(Layout::Rgb, 1333, 750));
        // A level the clip lacks gives its smallest.
        assert_eq!(leveled.probed(three), probed(Layout::Rgb, 1333, 750));
        // A clip with its mosaic gives that at full size, RGB at its levels,
        // and the mosaic again when it has no levels.
        let either = summary(Layouts::Either { levels });
        assert_eq!(
            either.probed(Samples::Mosaic),
            probed(Layout::Mosaic, 4000, 2250)
        );
        assert_eq!(either.probed(three), probed(Layout::Rgb, 1333, 750));
        let tiny = summary(Layouts::Either {
            levels: Levels::default(),
        });
        assert_eq!(tiny.probed(one), probed(Layout::Mosaic, 4000, 2250));
    }

    #[test]
    fn the_cache_evicts_the_oldest_clips_holding_files() {
        let mut clips = cached(&[100, 0, 30, 90]);
        evict(&mut clips);
        // 220 open: dropping the oldest leaves 120; unindexed clips stay.
        assert_eq!(paths(&clips), ["1", "2", "3"]);
    }

    #[test]
    fn the_cache_keeps_every_clip_within_the_limit() {
        let mut clips = cached(&[1; OPEN_FILES]);
        evict(&mut clips);
        assert_eq!(clips.len(), OPEN_FILES);
        let mut clips = cached(&[1; OPEN_FILES + 1]);
        evict(&mut clips);
        assert_eq!(paths(&clips)[0], "1");
        assert_eq!(clips.len(), OPEN_FILES);
    }

    #[test]
    fn the_cache_holds_any_number_of_clips_without_open_files() {
        let mut clips = cached(&[0; OPEN_FILES * 4]);
        evict(&mut clips);
        assert_eq!(clips.len(), OPEN_FILES * 4);
    }

    #[test]
    fn read_at_reads_in_place_and_rejects_a_short_file() {
        use std::io::Write;
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"0123456789").unwrap();
        let mut buf = [0; 4];
        read_at(&file, 3, &mut buf).unwrap();
        assert_eq!(&buf, b"3456");
        read_at(&file, 0, &mut buf).unwrap();
        assert_eq!(&buf, b"0123");
        let error = read_at(&file, 8, &mut buf).unwrap_err();
        assert_eq!(error.to_string(), "reading 4 bytes at byte 8");
    }
}
