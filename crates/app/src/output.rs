//! Resolve destination intent and validate the complete mapping before any
//! directory is created. Planning only reads the filesystem.
use crate::{discovery::DiscoveredInput, settings::Existing};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Component, Path, PathBuf},
};
use vkraw_core::{scheduling::Job, source::FrameSource};

/// What happens when distinct inputs map to the same output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Collisions {
    /// The command line's behaviour: with overwrite (or an existing output)
    /// the naturally last input wins once; otherwise a collision is an error.
    LastWins,
    /// Every collision is an error, so no frame is silently omitted.
    Reject,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Destination<'a> {
    /// One output per input below this directory, keeping source trees.
    Directory(&'a Path),
    /// One explicit output file for a single input.
    File(&'a Path),
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    Write,
    /// The output exists and existing files are kept.
    Skip,
}
#[derive(Debug, Clone)]
pub struct Planned {
    pub input: FrameSource,
    pub output: PathBuf,
    pub action: Action,
}
/// A validated mapping. Nothing has been created yet.
#[derive(Debug, Clone, Default)]
pub struct OutputPlan {
    /// In input order; collisions resolved under [`Collisions::LastWins`]
    /// keep only their winner.
    pub entries: Vec<Planned>,
}
impl OutputPlan {
    pub fn jobs(&self) -> Vec<Job> {
        self.entries
            .iter()
            .filter(|e| e.action == Action::Write)
            .map(|e| Job {
                input: e.input.clone(),
                output: e.output.clone(),
            })
            .collect()
    }
    pub(crate) fn skipped(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.action == Action::Skip)
            .count()
    }
    /// Create the parent directories of every output to be written. Call only
    /// after the complete plan is accepted.
    pub fn create_directories(&self) -> Result<()> {
        for entry in self.entries.iter().filter(|e| e.action == Action::Write) {
            if let Some(parent) = entry.output.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)
                    .with_context(|| format!("create output directory {}", parent.display()))?;
            }
        }
        Ok(())
    }
}

// Resolve existing aliases component by component, including symlink/.. paths;
// nonexistent suffixes remain lexical until create_dir_all publishes them.
fn resolved(path: &Path) -> Result<PathBuf> {
    let mut result = PathBuf::new();
    for component in std::path::absolute(path)?.components() {
        match component {
            Component::CurDir => (),
            Component::ParentDir => {
                result.pop();
            }
            other => result.push(other.as_os_str()),
        }
        match fs::symlink_metadata(&result) {
            Ok(_) => {
                result = result
                    .canonicalize()
                    .with_context(|| format!("resolve output {}", path.display()))?
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e).with_context(|| format!("resolve output {}", path.display())),
        }
    }
    Ok(result)
}
/// Case-folded comparison key, so case-equivalent destinations collide on
/// case-insensitive filesystems.
fn key(path: &Path) -> PathBuf {
    PathBuf::from(path.to_string_lossy().to_lowercase())
}
fn trailing_separator(path: &Path) -> bool {
    let text = path.as_os_str().to_string_lossy();
    text.ends_with(std::path::MAIN_SEPARATOR) || (cfg!(windows) && text.ends_with('/'))
}
/// The command line's single `--output`: an existing directory, or a file
/// for one input unless the path looks like a directory.
pub(crate) fn infer_destination(path: &Path, count: usize) -> Result<Destination<'_>> {
    Ok(match fs::metadata(path) {
        Ok(metadata) if metadata.is_dir() => Destination::Directory(path),
        Ok(metadata) if metadata.is_file() => {
            ensure!(
                count == 1 && !trailing_separator(path),
                "multiple inputs require an output directory: {}",
                path.display()
            );
            Destination::File(path)
        }
        Ok(_) => anyhow::bail!(
            "output is not a regular file or directory: {}",
            path.display()
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if count != 1 || trailing_separator(path) || path.extension().is_none() {
                Destination::Directory(path)
            } else {
                Destination::File(path)
            }
        }
        Err(e) => return Err(e).with_context(|| format!("inspect output {}", path.display())),
    })
}
/// Map `inputs` to outputs and validate the whole submission: source-root
/// namespaces, input protection, file/directory ancestry, collisions under
/// `collisions`, and `existing` outputs.
pub fn plan(
    inputs: &[DiscoveredInput],
    destination: Destination<'_>,
    existing: Existing,
    collisions: Collisions,
) -> Result<OutputPlan> {
    let overwrite = existing == Existing::Replace;
    ensure!(!inputs.is_empty(), "no discovered inputs");
    let directory = match destination {
        Destination::Directory(_) => true,
        Destination::File(_) => {
            ensure!(
                inputs.len() == 1,
                "multiple inputs require an output directory"
            );
            false
        }
    };
    let (Destination::Directory(destination) | Destination::File(destination)) = destination;
    if directory {
        let mut roots = HashMap::new();
        for input in inputs {
            if let (Some(root), Some(namespace)) = (&input.root, &input.namespace) {
                let name = namespace.to_string_lossy().to_lowercase();
                if let Some(previous) = roots.insert(name, root) {
                    ensure!(
                        previous == root,
                        "source folder names collide: {} and {}",
                        previous.display(),
                        root.display()
                    );
                }
            }
        }
    }
    let sources: HashSet<_> = inputs.iter().map(|i| key(&i.source.path)).collect();
    let mut names = HashSet::new();
    let mut dirs = HashSet::new();
    let mut entries: Vec<Planned> = Vec::new();
    let mut planned = HashMap::<PathBuf, usize>::new();
    for input in inputs {
        let output = if directory {
            destination.join(&input.relative_output)
        } else {
            destination.to_owned()
        };
        let absolute = key(&resolved(&output)?);
        ensure!(
            !sources.contains(&absolute),
            "output would replace an input: {}",
            output.display()
        );
        let repeated = !names.insert(absolute.clone());
        match collisions {
            Collisions::LastWins => ensure!(
                !repeated || overwrite || output.is_file(),
                "output collision: {}",
                output.display()
            ),
            Collisions::Reject => ensure!(
                !repeated,
                "output collision: {} and {} both map to {}",
                entries[planned[&absolute]].input,
                input.source,
                output.display()
            ),
        }
        ensure!(
            !dirs.contains(&absolute) && !absolute.ancestors().skip(1).any(|a| names.contains(a)),
            "output file/directory collision: {}",
            output.display()
        );
        for ancestor in absolute.ancestors().skip(1) {
            if !dirs.insert(ancestor.to_path_buf()) {
                break;
            }
        }
        let action = match fs::metadata(&output) {
            Ok(metadata) => {
                ensure!(
                    metadata.is_file(),
                    "output is not a regular file: {}",
                    output.display()
                );
                if overwrite {
                    Action::Write
                } else {
                    Action::Skip
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Action::Write,
            Err(e) => {
                return Err(e).with_context(|| format!("inspect output {}", output.display()));
            }
        };
        let entry = Planned {
            input: input.source.clone(),
            output,
            action,
        };
        if let Some(&index) = planned.get(&absolute) {
            // Input discovery is naturally sorted; the last input wins once,
            // avoiding concurrent publication to the same destination.
            if entry.action == Action::Write || entries[index].action == Action::Write {
                entries[index] = entry;
            } else {
                // Both kept existing outputs: each counts as skipped.
                entries.push(entry);
            }
        } else {
            planned.insert(absolute, entries.len());
            entries.push(entry);
        }
    }
    Ok(OutputPlan { entries })
}
/// The command line's mapping: plan with last-wins collisions, then create
/// output directories. Returns the jobs to write and the skipped count.
pub fn jobs(
    inputs: &[DiscoveredInput],
    output: Option<&Path>,
    existing: Existing,
) -> Result<(Vec<Job>, usize)> {
    ensure!(!inputs.is_empty(), "no discovered inputs");
    let cwd = std::env::current_dir()?;
    let destination = match output {
        Some(path) => infer_destination(path, inputs.len())?,
        None => Destination::Directory(&cwd),
    };
    let plan = plan(inputs, destination, existing, Collisions::LastWins)?;
    plan.create_directories()?;
    Ok((plan.jobs(), plan.skipped()))
}
