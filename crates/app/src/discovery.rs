//! Discover inputs without losing the source root used for output mapping.
use crate::naming::natural;
use anyhow::{Context, Result, ensure};
use glob::{MatchOptions, Pattern};
use std::{
    collections::HashMap,
    ffi::{OsStr, OsString},
    fs, io,
    path::{Component, Path, PathBuf},
};
use vkraw_core::source::{self, FrameSource};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredInput {
    /// Imported location, preserving a file symlink's own name.
    pub located: PathBuf,
    /// Canonical source path and clip frame: the frame's identity.
    pub source: FrameSource,
    /// Output path relative to the destination directory, with `.exr`.
    pub relative_output: PathBuf,
    /// Canonical source folder the input was found under, if any.
    pub root: Option<PathBuf>,
    /// Output folder name for that root: its basename as specified.
    pub namespace: Option<OsString>,
}
struct Root {
    path: PathBuf,
    namespace: Option<OsString>,
}
pub fn supported(path: &Path) -> bool {
    source::supported(path)
}
/// The frames of the file at canonical `path`: each frame of a clip, which
/// is opened and indexed, or the still itself.
pub fn frames(path: &Path) -> Result<Vec<FrameSource>> {
    if !source::is_clip(path) {
        return Ok(vec![FrameSource::still(path)]);
    }
    let clip = source::open_clip(path)?;
    Ok((0..clip.summary().frames)
        .map(|i| FrameSource::clip_frame(path, i))
        .collect())
}
/// The first output frame number of a clip.
pub const CLIP_START: u32 = 1001;
/// `path` with its folder resolved (directory aliases removed) but its own
/// filename kept, so a file symlink retains its name.
pub(crate) fn located(path: &Path) -> io::Result<PathBuf> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::other("input has no filename"))?;
    Ok(parent.canonicalize()?.join(name))
}
/// The output path relative to the destination: `inside` (the input's path
/// below its source root, or its filename) under the root's `namespace`,
/// with `.exr`. Clip frame `index` is numbered from [`CLIP_START`]:
/// `A001.MLV` frame 0 writes `A001.01001.exr`.
pub(crate) fn relative_output(
    namespace: Option<&OsStr>,
    inside: &Path,
    index: Option<u32>,
) -> PathBuf {
    let mut relative = namespace
        .map_or_else(PathBuf::new, PathBuf::from)
        .join(inside);
    match index {
        Some(index) => {
            let mut name = relative.file_stem().unwrap_or_default().to_owned();
            name.push(format!(
                ".{:05}.exr",
                u64::from(CLIP_START) + u64::from(index)
            ));
            relative.set_file_name(name);
        }
        None => {
            relative.set_extension("exr");
        }
    }
    relative
}
/// Strip the immediate parent directory from the `relative_output` of every
/// input that belongs to a detected image sequence.
pub fn flatten_sequence_dirs(inputs: &mut [DiscoveredInput]) {
    use crate::sequence;
    let sequences = sequence::detect(
        inputs
            .iter()
            .enumerate()
            .map(|(i, d)| (i, d.located.as_path(), d.source.index)),
    );
    for member in sequences.iter().flat_map(|s| &s.members) {
        let input = &mut inputs[member.id];
        input.relative_output = without_parent(&input.relative_output);
    }
}
/// `path` without its immediate parent directory, if it has one.
pub(crate) fn without_parent(path: &Path) -> PathBuf {
    match (path.parent(), path.file_name()) {
        (Some(parent), Some(name)) if !parent.as_os_str().is_empty() => {
            parent.parent().unwrap_or(Path::new("")).join(name)
        }
        _ => path.to_owned(),
    }
}
/// What a directory entry is, following file symlinks. Directory symlinks
/// are reported rather than followed, so walks cannot cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EntryKind {
    Directory,
    File,
    DirectoryLink,
    /// Neither a regular file nor a directory.
    Other,
}
pub(crate) fn entry_kind(entry: &fs::DirEntry) -> io::Result<EntryKind> {
    let link = entry.file_type()?.is_symlink();
    let metadata = if link {
        fs::metadata(entry.path())?
    } else {
        entry.metadata()?
    };
    Ok(match (metadata.is_dir(), metadata.is_file()) {
        (true, _) if link => EntryKind::DirectoryLink,
        (true, _) => EntryKind::Directory,
        (_, true) => EntryKind::File,
        _ => EntryKind::Other,
    })
}
fn add(path: &Path, root: Option<&Root>, inputs: &mut Vec<DiscoveredInput>) -> Result<()> {
    let canonical = path
        .canonicalize()
        .with_context(|| format!("read input {}", path.display()))?;
    let located = located(path).with_context(|| format!("read input {}", path.display()))?;
    let inside = match root {
        Some(root) => located
            .strip_prefix(&root.path)
            .context("glob matched outside its source root")?,
        None => Path::new(path.file_name().context("input has no filename")?),
    };
    let namespace = root.and_then(|r| r.namespace.as_deref());
    for source in frames(&canonical)? {
        inputs.push(DiscoveredInput {
            relative_output: relative_output(namespace, inside, source.index),
            located: located.clone(),
            source,
            root: root.map(|r| r.path.clone()),
            namespace: namespace.map(OsString::from),
        });
    }
    Ok(())
}
/// A directory's entries in natural order, without directory links
/// (including cycles); file links are still inputs.
fn children(directory: &Path) -> Result<Vec<(PathBuf, EntryKind)>> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(directory)
        .with_context(|| format!("read directory {}", directory.display()))?
    {
        let entry =
            entry.with_context(|| format!("read directory entry in {}", directory.display()))?;
        match entry_kind(&entry).with_context(|| format!("read {}", entry.path().display()))? {
            EntryKind::DirectoryLink => {}
            kind => paths.push((entry.path(), kind)),
        }
    }
    paths.sort_by(|(a, _), (b, _)| natural(&a.to_string_lossy(), &b.to_string_lossy()));
    Ok(paths)
}
fn directory(path: &Path, root: &Root, inputs: &mut Vec<DiscoveredInput>) -> Result<()> {
    for (child, kind) in children(path)? {
        match kind {
            EntryKind::Directory => directory(&child, root, inputs)?,
            EntryKind::File if supported(&child) => add(&child, Some(root), inputs)?,
            _ => {}
        }
    }
    Ok(())
}
// Component expansion avoids glob::glob's directory-symlink traversal. Only
// directories required by a pattern are opened; unrelated branches stay unread.
fn expand(path: &Path, parts: &[&str], matches: &mut Vec<PathBuf>) -> Result<()> {
    let Some((part, tail)) = parts.split_first() else {
        matches.push(path.to_owned());
        return Ok(());
    };
    if !path.is_dir() {
        return Ok(());
    }
    if *part == "**" {
        expand(path, tail, matches)?;
        for (child, _) in children(path)? {
            expand(&child, parts, matches)?;
        }
    } else if *part == "." || *part == ".." {
        expand(&path.join(part), tail, matches)?;
    } else {
        let pattern = Pattern::new(part)?;
        let options = MatchOptions {
            case_sensitive: !cfg!(windows),
            require_literal_separator: true,
            require_literal_leading_dot: false,
        };
        for (child, _) in children(path)? {
            if child
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| pattern.matches_with(n, options))
            {
                expand(&child, tail, matches)?;
            }
        }
    }
    Ok(())
}
fn source(spec: &Path, base: &Path, inputs: &mut Vec<DiscoveredInput>) -> Result<()> {
    let path = base.join(spec);
    let components: Vec<_> = spec.components().collect();
    // Windows rejects wildcard-containing paths during metadata lookup; a
    // valid pattern must still reach expansion rather than fail as a filename.
    let wildcard = components.iter().position(|c| {
        matches!(c, Component::Normal(_))
            && c.as_os_str()
                .to_str()
                .is_some_and(|s| s.contains(['*', '?', '[']))
    });

    match fs::metadata(&path) {
        Ok(metadata) if metadata.is_file() => {
            ensure!(
                !source::is_companion(&path),
                "{} is part of a clip; supply the clip's first file",
                path.display()
            );
            return add(&path, None, inputs);
        }
        Ok(metadata) if metadata.is_dir() => {
            let canonical = path.canonicalize()?;
            let root = Root {
                namespace: path
                    .file_name()
                    .or(canonical.file_name())
                    .map(OsString::from),
                path: canonical,
            };
            let before = inputs.len();
            directory(&root.path, &root, inputs)?;
            ensure!(
                inputs.len() > before,
                "no supported raw files in directory: {}",
                path.display()
            );
            return Ok(());
        }
        Ok(_) => anyhow::bail!(
            "input is not a regular file or directory: {}",
            path.display()
        ),
        Err(e) if e.kind() != std::io::ErrorKind::NotFound && wildcard.is_none() => {
            return Err(e).with_context(|| format!("read input {}", path.display()));
        }
        Err(_) => (),
    }
    let wildcard = wildcard.with_context(|| format!("input does not exist: {}", path.display()))?;
    Pattern::new(
        spec.to_str()
            .context("glob patterns must be valid Unicode")?,
    )
    .context("invalid input glob")?;
    let prefix: PathBuf = components[..wildcard].iter().collect();
    let canonical = base
        .join(&prefix)
        .canonicalize()
        .with_context(|| format!("read glob root {}", base.join(&prefix).display()))?;
    ensure!(
        canonical.is_dir(),
        "glob root is not a directory: {}",
        canonical.display()
    );
    let root = Root {
        namespace: (!prefix.as_os_str().is_empty())
            .then(|| {
                prefix
                    .file_name()
                    .or(canonical.file_name())
                    .map(OsString::from)
            })
            .flatten(),
        path: canonical,
    };
    let parts: Vec<_> = components[wildcard..]
        .iter()
        .map(|c| {
            c.as_os_str()
                .to_str()
                .context("glob patterns must be valid Unicode")
        })
        .collect::<Result<_>>()?;
    let mut matches = Vec::new();
    expand(&root.path, &parts, &mut matches)?;
    matches.sort_by(|a, b| {
        a.components()
            .count()
            .cmp(&b.components().count())
            .then_with(|| natural(&a.to_string_lossy(), &b.to_string_lossy()))
    });
    let mut selected_directories: Vec<PathBuf> = Vec::new();
    let before = inputs.len();
    for path in matches {
        if selected_directories
            .iter()
            .any(|selected| path.starts_with(selected))
        {
            continue;
        }
        if path.is_dir() {
            directory(&path, &root, inputs)?;
            selected_directories.push(path);
        } else if path.is_file() && supported(&path) {
            add(&path, Some(&root), inputs)?;
        }
    }
    ensure!(
        inputs.len() > before,
        "glob matched no supported raw files: {}",
        spec.display()
    );
    Ok(())
}
fn preferred(a: &DiscoveredInput, b: &DiscoveredInput) -> bool {
    let depth = |i: &DiscoveredInput| i.root.as_ref().map_or(0, |r| r.components().count());
    depth(a)
        .cmp(&depth(b))
        .then_with(|| {
            natural(
                &b.root
                    .as_ref()
                    .map_or(String::new(), |r| r.to_string_lossy().into_owned()),
                &a.root
                    .as_ref()
                    .map_or(String::new(), |r| r.to_string_lossy().into_owned()),
            )
        })
        .then_with(|| a.namespace.is_some().cmp(&b.namespace.is_some()))
        .then_with(|| {
            natural(
                &b.relative_output.to_string_lossy(),
                &a.relative_output.to_string_lossy(),
            )
        })
        .is_gt()
}
pub fn discover(paths: &[PathBuf]) -> Result<Vec<DiscoveredInput>> {
    let cwd = std::env::current_dir()?;
    let mut candidates = Vec::new();
    for spec in paths {
        source(spec, &cwd, &mut candidates)?;
    }
    let mut unique: HashMap<FrameSource, DiscoveredInput> = HashMap::new();
    for candidate in candidates {
        match unique.entry(candidate.source.clone()) {
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(candidate);
            }
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                if preferred(&candidate, entry.get()) {
                    entry.insert(candidate);
                }
            }
        }
    }
    let mut inputs: Vec<_> = unique.into_values().collect();
    inputs.sort_by(|a, b| {
        natural(
            &a.source.path.to_string_lossy(),
            &b.source.path.to_string_lossy(),
        )
        .then(a.source.index.cmp(&b.source.index))
    });
    ensure!(
        !inputs.is_empty(),
        "no inputs; supply files, directories or globs"
    );
    Ok(inputs)
}
