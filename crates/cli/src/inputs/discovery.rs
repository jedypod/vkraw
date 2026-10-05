//! Discover inputs without losing the source root used for output mapping.
use super::natural;
use anyhow::{Context, Result, ensure};
use glob::{MatchOptions, Pattern};
use std::{
    collections::HashMap,
    ffi::OsString,
    fs,
    path::{Component, Path, PathBuf},
};
use vkdemosaic_core::raw;

#[derive(Debug, Clone)]
pub struct DiscoveredInput {
    pub path: PathBuf,
    pub relative_output: PathBuf,
    pub(super) root: Option<PathBuf>,
    pub(super) namespace: Option<OsString>,
}
struct Root {
    path: PathBuf,
    namespace: Option<OsString>,
}
fn supported(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|extension| {
            raw::supported_extensions()
                .iter()
                .any(|e| e.eq_ignore_ascii_case(extension))
        })
}
fn add(path: &Path, root: Option<&Root>, inputs: &mut Vec<DiscoveredInput>) -> Result<()> {
    let canonical = path
        .canonicalize()
        .with_context(|| format!("read input {}", path.display()))?;
    // Resolve directory aliases while retaining a file symlink's own filename.
    let located = path
        .parent()
        .context("input has no parent")?
        .canonicalize()?
        .join(path.file_name().context("input has no filename")?);
    let mut relative = match root {
        Some(root) => {
            let inside = located
                .strip_prefix(&root.path)
                .context("glob matched outside its source root")?;
            root.namespace
                .as_ref()
                .map_or_else(PathBuf::new, PathBuf::from)
                .join(inside)
        }
        None => PathBuf::from(path.file_name().context("input has no filename")?),
    };
    relative.set_extension("exr");
    inputs.push(DiscoveredInput {
        path: canonical,
        relative_output: relative,
        root: root.map(|r| r.path.clone()),
        namespace: root.and_then(|r| r.namespace.clone()),
    });
    Ok(())
}
fn children(directory: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(directory)
        .with_context(|| format!("read directory {}", directory.display()))?
    {
        let entry =
            entry.with_context(|| format!("read directory entry in {}", directory.display()))?;
        let kind = entry.file_type()?;
        // Skip directory links, including cycles; file links are still inputs.
        if kind.is_symlink()
            && fs::metadata(entry.path())
                .with_context(|| format!("read link {}", entry.path().display()))?
                .is_dir()
        {
            continue;
        }
        paths.push(entry.path());
    }
    paths.sort_by(|a, b| natural(&a.to_string_lossy(), &b.to_string_lossy()));
    Ok(paths)
}
fn directory(path: &Path, root: &Root, inputs: &mut Vec<DiscoveredInput>) -> Result<()> {
    for child in children(path)? {
        let metadata = fs::metadata(&child)?;
        if metadata.is_dir() {
            directory(&child, root, inputs)?;
        } else if metadata.is_file() && supported(&child) {
            add(&child, Some(root), inputs)?;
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
        for child in children(path)? {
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
        for child in children(path)? {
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
        Ok(metadata) if metadata.is_file() => return add(&path, None, inputs),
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
pub fn discover(paths: &[PathBuf], lists: &[PathBuf]) -> Result<Vec<DiscoveredInput>> {
    let cwd = std::env::current_dir()?;
    let mut candidates = Vec::new();
    for spec in paths {
        source(spec, &cwd, &mut candidates)?;
    }
    for list in lists {
        let list = list
            .canonicalize()
            .with_context(|| format!("read file list {}", list.display()))?;
        let text = fs::read_to_string(&list)?;
        let parent = list.parent().context("file list has no parent")?;
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            source(Path::new(line), parent, &mut candidates)?;
        }
    }
    let mut unique: HashMap<PathBuf, DiscoveredInput> = HashMap::new();
    for candidate in candidates {
        match unique.entry(candidate.path.clone()) {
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
    inputs.sort_by(|a, b| natural(&a.path.to_string_lossy(), &b.path.to_string_lossy()));
    ensure!(
        !inputs.is_empty(),
        "no inputs; supply files, directories, globs or --files-from"
    );
    Ok(inputs)
}
