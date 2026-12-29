//! Sidecar file planning and atomic copying for DNG recompression sequences.
//!
//! Uses a positive extension allowlist so unrelated files in a directory
//! (rendered movies, project files, backups) are never copied accidentally.

use crate::output::Action;
use anyhow::{Context, Result, ensure};
use std::{
    collections::{HashMap, HashSet},
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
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
    /// Owning group keys (sequence indices or standalone frame keys); the sidecar
    /// is published if at least one owning group succeeded or was intentionally
    /// skipped as existing. Explicit frame-specific ownership takes precedence
    /// over directory-wide sequence discovery.
    pub groups: Vec<usize>,
}

/// Scope of sidecars to collect for a batch unit.
#[derive(Clone, Debug)]
pub struct SidecarScope {
    /// Source directory containing the frame(s).
    pub src_dir: PathBuf,
    /// Destination directory where the frame(s) are written.
    pub dst_dir: PathBuf,
    /// If `Some(files)`, only copy sidecars matching one of those filenames or
    /// stems (for single stills, clip containers, or partial sequence
    /// selections). If `None`, copy all allowlisted regular non-symlink
    /// sidecars in `src_dir` (complete file sequence).
    pub only_matching_files: Option<Vec<PathBuf>>,
    /// Owning group key matching frame outcomes.
    pub group: usize,
}

/// One submitted frame entry for [`build_scopes`].
pub struct ScopeItem<'a> {
    pub source_path: &'a Path,
    pub output_path: &'a Path,
    /// Sequence index (`0..sequence_count`) if this frame belongs to a sequence.
    pub sequence: Option<usize>,
    /// True when the sequence is a clip container (MLV / ProRes RAW).
    pub is_clip: bool,
    /// Total member count of the full sequence (used to distinguish complete
    /// sequences from partial selections).
    pub sequence_total_members: usize,
}

/// Build [`SidecarScope`]s for a batch, distinguishing:
/// - complete file sequences (all allowlisted directory sidecars),
/// - partial file sequence selections (only sidecars matching submitted frames),
/// - clip containers (only sidecars matching the clip filename/stem), and
/// - standalone stills (only sidecars matching that still, with its own group key).
///
/// Group keys are `seq_idx` for sequences/clips (`0..sequence_count`) and
/// `sequence_count + item_idx` for standalone frames.
pub fn build_scopes(items: &[ScopeItem<'_>], sequence_count: usize) -> Vec<SidecarScope> {
    let mut seq_submitted: HashMap<usize, Vec<usize>> = HashMap::new();
    for (idx, item) in items.iter().enumerate() {
        if let Some(seq_idx) = item.sequence {
            seq_submitted.entry(seq_idx).or_default().push(idx);
        }
    }

    let mut scopes = Vec::new();
    let mut handled_seqs = HashSet::new();

    for (idx, item) in items.iter().enumerate() {
        let Some(src_dir) = item.source_path.parent() else {
            continue;
        };
        let Some(dst_dir) = item.output_path.parent() else {
            continue;
        };

        if let Some(seq_idx) = item.sequence {
            if !handled_seqs.insert(seq_idx) {
                continue;
            }
            let members = &seq_submitted[&seq_idx];
            if item.is_clip {
                scopes.push(SidecarScope {
                    src_dir: src_dir.to_path_buf(),
                    dst_dir: dst_dir.to_path_buf(),
                    only_matching_files: Some(vec![item.source_path.to_path_buf()]),
                    group: seq_idx,
                });
            } else if members.len() >= item.sequence_total_members
                && item.sequence_total_members > 0
            {
                // Claim frame-specific sidecars (e.g. `a_0001.xmp`) exclusively
                // for this sequence before directory-wide discovery so another
                // complete sequence sharing the same directories cannot overwrite
                // them if this sequence fails.
                let files = members
                    .iter()
                    .map(|&m| items[m].source_path.to_path_buf())
                    .collect();
                scopes.push(SidecarScope {
                    src_dir: src_dir.to_path_buf(),
                    dst_dir: dst_dir.to_path_buf(),
                    only_matching_files: Some(files),
                    group: seq_idx,
                });
                scopes.push(SidecarScope {
                    src_dir: src_dir.to_path_buf(),
                    dst_dir: dst_dir.to_path_buf(),
                    only_matching_files: None,
                    group: seq_idx,
                });
            } else {
                // Partial file-sequence selection: only copy sidecars matching
                // the selected frame files, not unrelated directory files.
                let files = members
                    .iter()
                    .map(|&m| items[m].source_path.to_path_buf())
                    .collect();
                scopes.push(SidecarScope {
                    src_dir: src_dir.to_path_buf(),
                    dst_dir: dst_dir.to_path_buf(),
                    only_matching_files: Some(files),
                    group: seq_idx,
                });
            }
        } else {
            scopes.push(SidecarScope {
                src_dir: src_dir.to_path_buf(),
                dst_dir: dst_dir.to_path_buf(),
                only_matching_files: Some(vec![item.source_path.to_path_buf()]),
                group: sequence_count + idx,
            });
        }
    }

    scopes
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
    // Process explicit frame-specific scopes before directory-wide sequence
    // scopes so a standalone frame's sidecar (e.g. `lone.xmp`) is owned solely
    // by that frame rather than claimed by a complete sequence sharing the
    // same source and destination directories.
    let mut ordered: Vec<&SidecarScope> = scopes
        .iter()
        .filter(|s| s.only_matching_files.is_some())
        .collect();
    ordered.extend(scopes.iter().filter(|s| s.only_matching_files.is_none()));

    let mut pair_index: HashMap<(PathBuf, PathBuf), (usize, usize)> = HashMap::new();
    let mut planned: Vec<PlannedSidecar> = Vec::new();

    for scope in ordered {
        if canonical_key(&scope.src_dir) == canonical_key(&scope.dst_dir) {
            continue;
        }
        let entries = match fs::read_dir(&scope.src_dir) {
            Ok(entries) => entries,
            Err(_) => continue,
        };
        let mut candidates: Vec<(PathBuf, usize)> = Vec::new();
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
            let specificity = match scope.only_matching_files {
                Some(ref files) => {
                    let Some(spec) = frame_match_specificity(&path, files) else {
                        continue;
                    };
                    spec
                }
                None => 0,
            };
            candidates.push((path, specificity));
        }
        candidates.sort_by(|a, b| a.0.cmp(&b.0));

        for (src, specificity) in candidates {
            let src_key = canonical_key(&src);
            let Some(name) = src.file_name() else {
                continue;
            };
            let dst = scope.dst_dir.join(name);
            let dst_key = canonical_key(&dst);
            if src_key == dst_key {
                continue;
            }
            let pair = (src_key.clone(), dst_key.clone());
            if let Some(&mut (idx, ref mut best_spec)) = pair_index.get_mut(&pair) {
                // Most specific matching frame (longest matched stem/filename)
                // takes ownership precedence; equal specificity accumulates
                // owners (e.g. genuinely directory-wide sidecars at spec=0).
                if specificity > *best_spec {
                    *best_spec = specificity;
                    planned[idx].groups = vec![scope.group];
                } else if specificity == *best_spec && !planned[idx].groups.contains(&scope.group) {
                    planned[idx].groups.push(scope.group);
                }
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
            let idx = planned.len();
            pair_index.insert(pair, (idx, specificity));
            planned.push(PlannedSidecar {
                source: src,
                output: dst,
                action,
                groups: vec![scope.group],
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
/// successful frames in `succeeded_groups` and stopping cooperatively on `cancel`.
pub fn execute(
    planned: &[PlannedSidecar],
    succeeded_groups: &HashSet<usize>,
    overwrite: bool,
    cancel: &AtomicBool,
) -> CopySummary {
    let mut summary = CopySummary::default();
    for item in planned {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        if !item.groups.iter().any(|g| succeeded_groups.contains(g)) {
            continue;
        }
        if item.action == Action::Skip {
            summary.skipped += 1;
            continue;
        }
        match copy_atomic(&item.source, &item.output, overwrite, cancel) {
            Ok(true) => summary.copied += 1,
            Ok(false) => break, // cancelled mid-file; temp dropped cleanly
            Err(e) => summary
                .errors
                .push(format!("{}: {e:#}", item.source.display())),
        }
    }
    summary
}

/// Copy `src` to `dst` atomically in cancellable 1 MiB chunks.
/// Returns `Ok(true)` if published, `Ok(false)` if cancelled before publish.
fn copy_atomic(src: &Path, dst: &Path, overwrite: bool, cancel: &AtomicBool) -> Result<bool> {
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
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("read {}", src.display()))?;
        if n == 0 {
            break;
        }
        temp.as_file_mut()
            .write_all(&buf[..n])
            .with_context(|| format!("write {}", dst.display()))?;
    }
    if cancel.load(Ordering::Relaxed) {
        return Ok(false);
    }
    if let Ok(modified) = fs::metadata(src).and_then(|m| m.modified()) {
        let _ = temp.as_file().set_modified(modified);
    }
    temp.as_file().sync_all()?;
    if cancel.load(Ordering::Relaxed) {
        return Ok(false);
    }
    if overwrite {
        temp.persist(dst)?;
    } else {
        temp.persist_noclobber(dst)?;
    }
    Ok(true)
}

fn is_allowlisted_sidecar(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    ALLOWLIST.contains(&lower.as_str())
}

/// Returns the longest matched frame prefix length (`> 0`) if `sidecar` matches
/// any frame filename (`frame.ext.sidecar`) or stem (`frame.sidecar`), or `None`.
fn frame_match_specificity(sidecar: &Path, frames: &[PathBuf]) -> Option<usize> {
    let sc_name = sidecar.file_name().and_then(|n| n.to_str())?;
    let sc_lower = sc_name.to_ascii_lowercase();
    frames
        .iter()
        .filter_map(|frame| {
            let fname_match = frame
                .file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.to_ascii_lowercase())
                .filter(|f| sc_lower.starts_with(&format!("{f}.")))
                .map(|f| f.len());
            let stem_match = frame
                .file_stem()
                .and_then(|n| n.to_str())
                .map(|s| s.to_ascii_lowercase())
                .filter(|s| sc_lower.starts_with(&format!("{s}.")))
                .map(|s| s.len());
            fname_match.max(stem_match)
        })
        .max()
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
            group: 0,
        }];
        let planned = plan(&scopes, &[dst.join("frame_0001.DNG")], false).unwrap();
        let names: Vec<_> = planned
            .iter()
            .map(|p| p.output.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["A002_001.WAV", "SPP_metadata.xmp", "gyro.gcsv"]);

        let mut ok = HashSet::new();
        ok.insert(0);
        let cancel = AtomicBool::new(false);
        let summary = execute(&planned, &ok, false, &cancel);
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
                group: 0,
            },
            SidecarScope {
                src_dir: s2,
                dst_dir: flat,
                only_matching_files: None,
                group: 1,
            },
        ];
        let err = plan(&scopes, &[], true).unwrap_err();
        assert!(err.to_string().contains("sidecar collision"), "{err}");
    }

    #[test]
    fn still_scope_copies_only_matching_stem_sidecars_and_respects_failure_ownership() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        let dst = dir.path().join("dst");
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(&dst).unwrap();
        let frame = src.join("frame_0001.DNG");
        fs::write(&frame, b"raw").unwrap();
        fs::write(src.join("frame_0001.DNG.pp3"), b"new-pp3").unwrap();
        fs::write(src.join("frame_0001.xmp"), b"new-xmp").unwrap();
        fs::write(src.join("SPP_metadata.xmp"), b"clip-wide").unwrap();
        fs::write(src.join("clip.WAV"), b"audio").unwrap();
        // Pre-existing destination sidecar must stay untouched if the still fails.
        fs::write(dst.join("frame_0001.xmp"), b"keep-existing").unwrap();

        let scopes = vec![SidecarScope {
            src_dir: src,
            dst_dir: dst.clone(),
            only_matching_files: Some(vec![frame]),
            group: 42,
        }];
        let planned = plan(&scopes, &[], true).unwrap();
        let names: Vec<_> = planned
            .iter()
            .map(|p| p.output.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["frame_0001.DNG.pp3", "frame_0001.xmp"]);

        let empty_ok = HashSet::new();
        let cancel = AtomicBool::new(false);
        let summary = execute(&planned, &empty_ok, true, &cancel);
        assert_eq!(summary.copied, 0);
        assert_eq!(
            fs::read(dst.join("frame_0001.xmp")).unwrap(),
            b"keep-existing"
        );
    }

    #[test]
    fn shared_source_folder_copies_sidecars_to_separate_sequence_outputs_and_clips() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("shared");
        let out_a = dir.path().join("out/seqA");
        let out_b = dir.path().join("out/seqB");
        let out_clip = dir.path().join("out/M001");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("note.txt"), b"shared-note").unwrap();
        fs::write(src.join("M001.WAV"), b"clip-wav").unwrap();

        let a1 = src.join("a_0001.DNG");
        let a2 = src.join("a_0002.DNG");
        let b1 = src.join("b_0001.DNG");
        let b2 = src.join("b_0002.DNG");
        let clip = src.join("M001.MLV");

        let oa1 = out_a.join("a_0001.DNG");
        let oa2 = out_a.join("a_0002.DNG");
        let ob1 = out_b.join("b_0001.DNG");
        let ob2 = out_b.join("b_0002.DNG");
        let oc1 = out_clip.join("M001.01001.dng");

        let items = [
            ScopeItem {
                source_path: &a1,
                output_path: &oa1,
                sequence: Some(0),
                is_clip: false,
                sequence_total_members: 2,
            },
            ScopeItem {
                source_path: &a2,
                output_path: &oa2,
                sequence: Some(0),
                is_clip: false,
                sequence_total_members: 2,
            },
            ScopeItem {
                source_path: &b1,
                output_path: &ob1,
                sequence: Some(1),
                is_clip: false,
                sequence_total_members: 2,
            },
            ScopeItem {
                source_path: &b2,
                output_path: &ob2,
                sequence: Some(1),
                is_clip: false,
                sequence_total_members: 2,
            },
            ScopeItem {
                source_path: &clip,
                output_path: &oc1,
                sequence: Some(2),
                is_clip: true,
                sequence_total_members: 1,
            },
        ];
        let scopes = build_scopes(&items, 3);
        let planned = plan(&scopes, &[], false).unwrap();
        let mut ok = HashSet::new();
        ok.extend([0, 1, 2]);
        let cancel = AtomicBool::new(false);
        let summary = execute(&planned, &ok, false, &cancel);
        assert!(summary.errors.is_empty());
        assert!(out_a.join("note.txt").is_file());
        assert!(out_b.join("note.txt").is_file());
        assert!(out_clip.join("M001.WAV").is_file());
        assert!(!out_clip.join("note.txt").exists());
    }

    #[test]
    fn shared_dir_accumulates_owners_and_gives_frame_sidecars_precedence() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        let dst = dir.path().join("dst");
        fs::create_dir_all(&src).unwrap();
        fs::create_dir_all(&dst).unwrap();

        fs::write(src.join("shared.wav"), b"AUDIO").unwrap();
        fs::write(src.join("a_0001.xmp"), b"NEW-A-XMP").unwrap();
        fs::write(dst.join("a_0001.xmp"), b"OLD-A-XMP").unwrap();
        fs::write(src.join("a_0001.0001.xmp"), b"NEW-OVERLAP-XMP").unwrap();
        fs::write(dst.join("a_0001.0001.xmp"), b"OLD-OVERLAP-XMP").unwrap();
        fs::write(src.join("lone.xmp"), b"NEW-XMP").unwrap();
        fs::write(dst.join("lone.xmp"), b"OLD-XMP").unwrap();

        let a1 = src.join("a_0001.DNG");
        let a2 = src.join("a_0002.DNG");
        let b1 = src.join("b_0001.DNG");
        let b2 = src.join("b_0002.DNG");
        let c1 = src.join("a_0001.0001.DNG");
        let c2 = src.join("a_0001.0002.DNG");
        let lone = src.join("lone.DNG");

        let oa1 = dst.join("a_0001.DNG");
        let oa2 = dst.join("a_0002.DNG");
        let ob1 = dst.join("b_0001.DNG");
        let ob2 = dst.join("b_0002.DNG");
        let oc1 = dst.join("a_0001.0001.DNG");
        let oc2 = dst.join("a_0001.0002.DNG");
        let olone = dst.join("lone.DNG");

        let items = [
            ScopeItem {
                source_path: &a1,
                output_path: &oa1,
                sequence: Some(0),
                is_clip: false,
                sequence_total_members: 2,
            },
            ScopeItem {
                source_path: &a2,
                output_path: &oa2,
                sequence: Some(0),
                is_clip: false,
                sequence_total_members: 2,
            },
            ScopeItem {
                source_path: &b1,
                output_path: &ob1,
                sequence: Some(1),
                is_clip: false,
                sequence_total_members: 2,
            },
            ScopeItem {
                source_path: &b2,
                output_path: &ob2,
                sequence: Some(1),
                is_clip: false,
                sequence_total_members: 2,
            },
            ScopeItem {
                source_path: &c1,
                output_path: &oc1,
                sequence: Some(2),
                is_clip: false,
                sequence_total_members: 2,
            },
            ScopeItem {
                source_path: &c2,
                output_path: &oc2,
                sequence: Some(2),
                is_clip: false,
                sequence_total_members: 2,
            },
            ScopeItem {
                source_path: &lone,
                output_path: &olone,
                sequence: None,
                is_clip: false,
                sequence_total_members: 0,
            },
        ];
        let scopes = build_scopes(&items, 3);
        let planned = plan(&scopes, &[], true).unwrap();

        // Sequence 0 (`a_0001`) fails, sequence 1 (`b_0001`) succeeds,
        // sequence 2 (`a_0001.0001`) fails, standalone frame `lone` fails.
        let mut ok = HashSet::new();
        ok.insert(1);
        let cancel = AtomicBool::new(false);
        let summary = execute(&planned, &ok, true, &cancel);
        assert!(summary.errors.is_empty());
        assert_eq!(fs::read(dst.join("shared.wav")).unwrap(), b"AUDIO");
        assert_eq!(fs::read(dst.join("a_0001.xmp")).unwrap(), b"OLD-A-XMP");
        assert_eq!(
            fs::read(dst.join("a_0001.0001.xmp")).unwrap(),
            b"OLD-OVERLAP-XMP"
        );
        assert_eq!(fs::read(dst.join("lone.xmp")).unwrap(), b"OLD-XMP");

        // Now sequence 0 (`a_0001`) succeeds while overlapping sequence 2
        // (`a_0001.0001`) still fails: `a_0001.xmp` IS updated, while
        // `a_0001.0001.xmp` remains owned exclusively by sequence 2 (longest stem).
        let mut ok_a = HashSet::new();
        ok_a.insert(0);
        let summary_a = execute(&planned, &ok_a, true, &cancel);
        assert!(summary_a.errors.is_empty());
        assert_eq!(fs::read(dst.join("a_0001.xmp")).unwrap(), b"NEW-A-XMP");
        assert_eq!(
            fs::read(dst.join("a_0001.0001.xmp")).unwrap(),
            b"OLD-OVERLAP-XMP"
        );
    }
}
