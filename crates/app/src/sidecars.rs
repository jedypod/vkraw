//! Sidecar file planning and atomic copying for DNG recompression sequences.
//!
//! Uses a positive extension allowlist so unrelated files in a directory
//! (rendered movies, project files, backups) are never copied accidentally.

use crate::output::Action;
use anyhow::{Context, Result, ensure};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
};

/// Recognized sidecar extensions copied alongside recompressed RAW sequences
/// (lowercase, without dot).
pub const ALLOWLIST: &[&str] = &["wav", "xmp", "gcsv", "json", "pp3", "cube", "txt"];

/// A single planned sidecar copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedSidecar {
    pub source: PathBuf,
    pub output: PathBuf,
    pub action: Action,
    /// Optional group key (e.g. sequence index) so sequence-wide sidecars are
    /// only published when at least one frame of that sequence succeeded.
    pub group: Option<usize>,
}

/// Scope of sidecars to collect for a batch unit.
#[derive(Clone, Debug)]
pub struct SidecarScope {
    /// Source directory containing the frame(s).
    pub src_dir: PathBuf,
    /// Destination directory where the frame(s) are written.
    pub dst_dir: PathBuf,
    /// If `Some(stems)`, only copy sidecars matching one of those filenames or
    /// stems (for single stills or partial selections). If `None`, copy all
    /// allowlisted regular non-symlink sidecars in `src_dir` (complete sequence).
    pub only_matching_files: Option<Vec<PathBuf>>,
    /// Group key matching frame outcomes (None = always publish if non-empty).
    pub group: Option<usize>,
}

/// Plan sidecar copies for `scopes`, rejecting collisions against `frame_outputs`
/// or between two sidecars targeting the same destination path.
pub fn plan(
    scopes: &[SidecarScope],
    frame_outputs: &[PathBuf],
    overwrite: bool,
) -> Result<Vec<PlannedSidecar>> {
    let mut taken: HashMap<PathBuf, PathBuf> = frame_outputs
        .iter()
        .map(|p| (canonical_key(p), p.clone()))
        .collect();
    let mut seen_src = HashSet::new();
    let mut planned = Vec::new();

    for scope in scopes {
        if canonical_key(&scope.src_dir) == canonical_key(&scope.dst_dir) {
            continue;
        }
        let entries = match fs::read_dir(&scope.src_dir) {
            Ok(entries) => entries,
            Err(_) => continue,
        };
        let mut candidates: Vec<PathBuf> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_file() {
                continue;
            }
            if !is_allowlisted_sidecar(&path) {
                continue;
            }
            if let Some(ref files) = scope.only_matching_files
                && !matches_any_frame(&path, files)
            {
                continue;
            }
            candidates.push(path);
        }
        candidates.sort();

        for src in candidates {
            let src_key = canonical_key(&src);
            if !seen_src.insert(src_key.clone()) {
                continue;
            }
            let Some(name) = src.file_name() else {
                continue;
            };
            let dst = scope.dst_dir.join(name);
            let dst_key = canonical_key(&dst);
            if src_key == dst_key {
                continue;
            }
            if let Some(prev) = taken.insert(dst_key, src.clone()) {
                ensure!(
                    canonical_key(&prev) == src_key,
                    "sidecar collision: {} and {} both map to {}",
                    prev.display(),
                    src.display(),
                    dst.display()
                );
                continue;
            }
            let action = match fs::metadata(&dst) {
                Ok(meta) => {
                    ensure!(
                        meta.is_file(),
                        "sidecar destination is not a regular file: {}",
                        dst.display()
                    );
                    if overwrite {
                        Action::Write
                    } else {
                        Action::Skip
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Action::Write,
                Err(e) => {
                    return Err(e).with_context(|| format!("inspect sidecar {}", dst.display()));
                }
            };
            planned.push(PlannedSidecar {
                source: src,
                output: dst,
                action,
                group: scope.group,
            });
        }
    }

    Ok(planned)
}

/// Summary of sidecar copy execution.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CopySummary {
    pub copied: usize,
    pub skipped: usize,
    pub errors: Vec<String>,
}

/// Execute planned sidecar copies atomically, skipping groups with no
/// successful frames in `succeeded_groups`.
pub fn execute(
    planned: &[PlannedSidecar],
    succeeded_groups: &HashSet<usize>,
    overwrite: bool,
) -> CopySummary {
    let mut summary = CopySummary::default();
    for item in planned {
        if let Some(g) = item.group
            && !succeeded_groups.contains(&g)
        {
            continue;
        }
        if item.action == Action::Skip {
            summary.skipped += 1;
            continue;
        }
        match copy_atomic(&item.source, &item.output, overwrite) {
            Ok(()) => summary.copied += 1,
            Err(e) => summary
                .errors
                .push(format!("{}: {e:#}", item.source.display())),
        }
    }
    summary
}

fn copy_atomic(src: &Path, dst: &Path, overwrite: bool) -> Result<()> {
    let parent = dst
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    let mut builder = tempfile::Builder::new();
    builder.prefix(".vkraw-sidecar-").suffix(".tmp");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o666));
    }
    let mut temp = builder.tempfile_in(parent)?;
    let mut reader = fs::File::open(src).with_context(|| format!("open {}", src.display()))?;
    std::io::copy(&mut reader, temp.as_file_mut())
        .with_context(|| format!("copy {}", src.display()))?;
    if let Ok(modified) = fs::metadata(src).and_then(|m| m.modified()) {
        let _ = temp.as_file().set_modified(modified);
    }
    temp.as_file().sync_all()?;
    if overwrite {
        temp.persist(dst)?;
    } else {
        temp.persist_noclobber(dst)?;
    }
    Ok(())
}

fn is_allowlisted_sidecar(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    ALLOWLIST.contains(&lower.as_str())
}

fn matches_any_frame(sidecar: &Path, frames: &[PathBuf]) -> bool {
    let Some(sc_name) = sidecar.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let sc_lower = sc_name.to_ascii_lowercase();
    frames.iter().any(|frame| {
        let fname = frame
            .file_name()
            .and_then(|n| n.to_str())
            .map(|s| s.to_ascii_lowercase());
        let stem = frame
            .file_stem()
            .and_then(|n| n.to_str())
            .map(|s| s.to_ascii_lowercase());
        fname
            .as_deref()
            .is_some_and(|f| sc_lower.starts_with(&format!("{f}.")))
            || stem
                .as_deref()
                .is_some_and(|s| sc_lower.starts_with(&format!("{s}.")))
    })
}

fn canonical_key(path: &Path) -> PathBuf {
    let resolved = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    #[cfg(any(target_os = "windows", target_os = "macos"))]
    {
        PathBuf::from(resolved.to_string_lossy().to_lowercase())
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        resolved
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequence_scope_copies_allowlisted_sidecars_and_ignores_unrelated_files() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("A002_001");
        let dst = dir.path().join("out/A002_001");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("A002_001.WAV"), b"wav").unwrap();
        fs::write(src.join("SPP_metadata.xmp"), b"xmp").unwrap();
        fs::write(src.join("gyro.gcsv"), b"gcsv").unwrap();
        fs::write(src.join("movie.mov"), b"not-a-sidecar").unwrap();
        fs::write(src.join("frame_0001.DNG"), b"raw").unwrap();

        let scopes = vec![SidecarScope {
            src_dir: src.clone(),
            dst_dir: dst.clone(),
            only_matching_files: None,
            group: Some(0),
        }];
        let planned = plan(&scopes, &[dst.join("frame_0001.DNG")], false).unwrap();
        let names: Vec<_> = planned
            .iter()
            .map(|p| p.output.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["A002_001.WAV", "SPP_metadata.xmp", "gyro.gcsv"]);

        let mut ok = HashSet::new();
        ok.insert(0);
        let summary = execute(&planned, &ok, false);
        assert_eq!(summary.copied, 3);
        assert!(summary.errors.is_empty());
        assert!(dst.join("A002_001.WAV").is_file());
        assert!(!dst.join("movie.mov").exists());
    }

    #[test]
    fn flat_destination_rejects_colliding_sidecar_names() {
        let dir = tempfile::tempdir().unwrap();
        let s1 = dir.path().join("clip1");
        let s2 = dir.path().join("clip2");
        let flat = dir.path().join("out");
        fs::create_dir_all(&s1).unwrap();
        fs::create_dir_all(&s2).unwrap();
        fs::write(s1.join("SPP_metadata.xmp"), b"1").unwrap();
        fs::write(s2.join("SPP_metadata.xmp"), b"2").unwrap();

        let scopes = vec![
            SidecarScope {
                src_dir: s1,
                dst_dir: flat.clone(),
                only_matching_files: None,
                group: Some(0),
            },
            SidecarScope {
                src_dir: s2,
                dst_dir: flat,
                only_matching_files: None,
                group: Some(1),
            },
        ];
        let err = plan(&scopes, &[], true).unwrap_err();
        assert!(err.to_string().contains("sidecar collision"), "{err}");
    }

    #[test]
    fn still_scope_copies_only_matching_stem_sidecars() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        let dst = dir.path().join("dst");
        fs::create_dir_all(&src).unwrap();
        let frame = src.join("frame_0001.DNG");
        fs::write(&frame, b"raw").unwrap();
        fs::write(src.join("frame_0001.DNG.pp3"), b"pp3").unwrap();
        fs::write(src.join("frame_0001.xmp"), b"xmp").unwrap();
        fs::write(src.join("SPP_metadata.xmp"), b"clip-wide").unwrap();
        fs::write(src.join("clip.WAV"), b"audio").unwrap();

        let scopes = vec![SidecarScope {
            src_dir: src,
            dst_dir: dst.clone(),
            only_matching_files: Some(vec![frame]),
            group: None,
        }];
        let planned = plan(&scopes, &[], false).unwrap();
        let names: Vec<_> = planned
            .iter()
            .map(|p| p.output.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["frame_0001.DNG.pp3", "frame_0001.xmp"]);
    }
}
