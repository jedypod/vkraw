//! Resolve destination intent and validate the complete mapping before mkdir.
use super::DiscoveredInput;
use anyhow::{Context, Result, ensure};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Component, Path, PathBuf},
};
use vkdemosaic_core::scheduling::Job;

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
fn key(path: &Path) -> PathBuf {
    PathBuf::from(path.to_string_lossy().to_lowercase())
}
fn trailing_separator(path: &Path) -> bool {
    let text = path.as_os_str().to_string_lossy();
    text.ends_with(std::path::MAIN_SEPARATOR) || (cfg!(windows) && text.ends_with('/'))
}
fn directory_output(path: &Path, count: usize) -> Result<bool> {
    match fs::metadata(path) {
        Ok(metadata) if metadata.is_dir() => Ok(true),
        Ok(metadata) if metadata.is_file() => {
            ensure!(
                count == 1 && !trailing_separator(path),
                "multiple inputs require an output directory: {}",
                path.display()
            );
            Ok(false)
        }
        Ok(_) => anyhow::bail!(
            "output is not a regular file or directory: {}",
            path.display()
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            Ok(count != 1 || trailing_separator(path) || path.extension().is_none())
        }
        Err(e) => Err(e).with_context(|| format!("inspect output {}", path.display())),
    }
}
pub fn jobs(
    inputs: &[DiscoveredInput],
    output: Option<&Path>,
    overwrite: bool,
) -> Result<(Vec<Job>, usize)> {
    ensure!(!inputs.is_empty(), "no discovered inputs");
    let cwd = std::env::current_dir()?;
    let destination = output.unwrap_or(&cwd);
    let directory = output.is_none() || directory_output(destination, inputs.len())?;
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
    let sources: HashSet<_> = inputs.iter().map(|i| key(&i.path)).collect();
    let mut names = HashSet::new();
    let mut jobs = Vec::new();
    let mut skipped = 0;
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
        ensure!(
            names.insert(absolute.clone()) || overwrite || (!overwrite && output.is_file()),
            "output collision: {}",
            output.display()
        );
        ensure!(
            !absolute.ancestors().skip(1).any(|a| names.contains(a))
                && !names
                    .iter()
                    .any(|n| n != &absolute && n.starts_with(&absolute)),
            "output file/directory collision: {}",
            output.display()
        );
        match fs::metadata(&output) {
            Ok(metadata) => {
                ensure!(
                    metadata.is_file(),
                    "output is not a regular file: {}",
                    output.display()
                );
                if !overwrite {
                    skipped += 1;
                    continue;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => {
                return Err(e).with_context(|| format!("inspect output {}", output.display()));
            }
        }
        let job = Job {
            input: input.path.clone(),
            output,
        };
        if let Some(&index) = planned.get(&absolute) {
            // Input discovery is naturally sorted; the last input wins once,
            // avoiding concurrent publication to the same destination.
            jobs[index] = job;
        } else {
            planned.insert(absolute, jobs.len());
            jobs.push(job);
        }
    }
    for job in &jobs {
        if let Some(parent) = job.output.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .with_context(|| format!("create output directory {}", parent.display()))?;
        }
    }
    Ok((jobs, skipped))
}
