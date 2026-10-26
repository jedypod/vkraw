//! Background discovery of dropped or chosen paths for the queue.
//!
//! Paths are used literally (wildcards in real filenames are ordinary
//! characters) and never round-tripped through UTF-8. Directories are walked
//! recursively; directory symlinks inside a walk are skipped as on the
//! command line, while an explicitly chosen symlink is followed. Visited
//! folders are tracked by canonical identity, so aliases and mount loops
//! cannot recurse forever. A failure in one folder does not discard others.
//! Files with a recognized extension are probed by the decoder before they
//! are added; a recognized extension alone does not admit a frame. Frames of
//! one sequence share their properties, so of the numbered files in a folder
//! with the same prefix, extension and padding only the first is probed; the
//! rest take its CFA kind unopened. If the first is rejected, the rest are
//! probed one by one.
use crate::{
    discovery::{self, EntryKind, entry_kind, located},
    queue::Candidate,
    sequence,
};
use std::{
    collections::{HashMap, HashSet},
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use vkraw_core::image::CfaKind;

#[derive(Debug, Clone, PartialEq)]
pub enum ImportEvent {
    /// An imported folder; frames below it are placed under it.
    Root {
        path: PathBuf,
        namespace: OsString,
    },
    /// Probed frames ready to add, committed as a batch.
    Frames(Vec<Candidate>),
    /// A file with a RAW extension the decoder rejected.
    Unsupported {
        path: PathBuf,
        reason: String,
    },
    /// A path or folder that could not be read; the scan continues.
    Error {
        path: PathBuf,
        message: String,
    },
    Progress {
        folders: usize,
        files: usize,
    },
    Finished(ImportSummary),
}
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImportSummary {
    pub found: usize,
    pub unsupported: usize,
    pub errors: usize,
    /// Directory symlinks found inside walked folders and not followed.
    pub skipped_links: usize,
    pub cancelled: bool,
}

const PROBE_THREADS: usize = 4;
// Make frames available and observe cancellation without waiting for a whole
// sequence to finish validation, while amortizing probe thread creation.
const PROBE_BATCH: usize = 16;
struct Scan<'a> {
    cancel: &'a AtomicBool,
    emit: &'a mut dyn FnMut(ImportEvent),
    visited: HashSet<PathBuf>,
    summary: ImportSummary,
    folders: usize,
    probe: &'a (dyn Fn(&Path) -> anyhow::Result<CfaKind> + Sync),
}
impl Scan<'_> {
    fn cancelled(&mut self) -> bool {
        if self.cancel.load(Ordering::Relaxed) {
            self.summary.cancelled = true;
        }
        self.summary.cancelled
    }
    fn error(&mut self, path: &Path, message: String) {
        self.summary.errors += 1;
        (self.emit)(ImportEvent::Error {
            path: path.to_owned(),
            message,
        });
    }
    /// Probe and commit files, preserving their order. A sequence run's
    /// first file ends its batch, so the rest of the run can take its kind.
    fn commit(&mut self, files: Vec<PathBuf>) {
        if files.is_empty() {
            self.commit_batch(&[]);
            return;
        }
        let keys: Vec<_> = files.iter().map(|path| run_key(path)).collect();
        let mut members = HashMap::<_, usize>::new();
        for key in keys.iter().flatten() {
            *members.entry(key).or_default() += 1;
        }
        // Each run's first file's kind once committed; None if rejected.
        let mut runs = HashMap::new();
        let mut batch = Vec::with_capacity(PROBE_BATCH);
        for (path, key) in files.iter().zip(&keys) {
            let known = key.as_ref().and_then(|key| runs.get(key));
            let first = match key {
                Some(key) if known.is_none() && members[key] > 1 => Some(key),
                _ => None,
            };
            batch.push((path.clone(), known.copied().flatten()));
            if first.is_some() || batch.len() == PROBE_BATCH {
                if self.cancelled() {
                    return;
                }
                let kind = self.commit_batch(&std::mem::take(&mut batch));
                if let Some(key) = first {
                    runs.insert(key, kind);
                }
            }
        }
        if !batch.is_empty() && !self.cancelled() {
            self.commit_batch(&batch);
        }
    }
    /// Commit `files`, probing those without a known kind. Returns the last
    /// file's kind when it was admitted.
    fn commit_batch(&mut self, files: &[(PathBuf, Option<CfaKind>)]) -> Option<CfaKind> {
        let probe = self.probe;
        let one = |(path, known): (PathBuf, Option<CfaKind>)| {
            let located = located(&path);
            let canonical = path.canonicalize();
            let result = match (&canonical, &located, known) {
                (Ok(_), Ok(_), Some(kind)) => Ok(kind),
                (Ok(_), Ok(_), None) => probe(&path).map_err(|e| format!("{e:#}")),
                (Err(e), _, _) | (_, Err(e), _) => Err(format!("read input: {e}")),
            };
            (path, canonical, located, result)
        };
        // Metadata probes are I/O bound: a few short-lived threads, not the
        // shared compute pool or Rayon's global pool.
        let chunk = files.len().div_ceil(PROBE_THREADS).max(1);
        let probed: Vec<_> = std::thread::scope(|scope| {
            let workers: Vec<_> = files
                .chunks(chunk)
                .map(|part| {
                    let part = part.to_vec();
                    scope.spawn(move || part.into_iter().map(one).collect::<Vec<_>>())
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|w| w.join().expect("probe thread"))
                .collect()
        });
        let mut frames = Vec::new();
        let mut last = None;
        for (path, canonical, located, result) in probed {
            last = result.as_ref().ok().copied();
            match result {
                Ok(cfa) => frames.push(Candidate {
                    path: canonical.unwrap(),
                    located: located.unwrap(),
                    cfa: Some(cfa),
                }),
                Err(reason) if canonical.is_err() || located.is_err() => {
                    self.error(&path, reason);
                }
                Err(reason) => {
                    self.summary.unsupported += 1;
                    (self.emit)(ImportEvent::Unsupported { path, reason });
                }
            }
        }
        if !frames.is_empty() {
            self.summary.found += frames.len();
            (self.emit)(ImportEvent::Frames(frames));
        }
        (self.emit)(ImportEvent::Progress {
            folders: self.folders,
            files: self.summary.found,
        });
        last
    }
    fn walk(&mut self, directory: &Path) {
        let mut stack = vec![directory.to_owned()];
        while let Some(directory) = stack.pop() {
            if self.cancelled() {
                return;
            }
            match directory.canonicalize() {
                Ok(identity) => {
                    if !self.visited.insert(identity) {
                        continue;
                    }
                }
                Err(e) => {
                    self.error(&directory, format!("read directory: {e}"));
                    continue;
                }
            }
            self.folders += 1;
            let entries = match fs::read_dir(&directory) {
                Ok(entries) => entries,
                Err(e) => {
                    self.error(&directory, format!("read directory: {e}"));
                    continue;
                }
            };
            let mut files = Vec::new();
            let mut folders = Vec::new();
            for entry in entries {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(e) => {
                        self.error(&directory, format!("read directory entry: {e}"));
                        continue;
                    }
                };
                let path = entry.path();
                match entry_kind(&entry) {
                    Ok(EntryKind::Directory) => folders.push(path),
                    Ok(EntryKind::File) if discovery::supported(&path) => files.push(path),
                    Ok(EntryKind::DirectoryLink) => self.summary.skipped_links += 1,
                    Ok(_) => {}
                    Err(e) => self.error(&path, format!("read metadata: {e}")),
                }
            }
            files.sort_by(|a, b| crate::naming::natural_path(a, b));
            self.commit(files);
            // Natural order: the stack pops the first folder first.
            folders.sort_by(|a, b| crate::naming::natural_path(b, a));
            stack.extend(folders);
        }
    }
}
/// The sequence run a file belongs to: its folder, prefix, extension and
/// number padding.
fn run_key(path: &Path) -> Option<(sequence::Key, usize)> {
    sequence::parse(path).map(|(key, _, padding)| (key, padding))
}
/// Decoder validation used for imports, and the sensor's CFA kind: metadata
/// only.
pub(crate) fn probe(path: &Path) -> anyhow::Result<CfaKind> {
    Ok(vkraw_core::raw::probe_frame(path)?.cfa)
}
/// Import `paths` (files and folders, used literally). Events are emitted on
/// the calling thread in a deterministic order; already emitted frames stay
/// committed if the scan is cancelled.
pub fn scan(
    paths: &[PathBuf],
    cancel: &AtomicBool,
    probe: &(dyn Fn(&Path) -> anyhow::Result<CfaKind> + Sync),
    emit: &mut dyn FnMut(ImportEvent),
) -> ImportSummary {
    let mut scan = Scan {
        cancel,
        emit,
        visited: HashSet::new(),
        summary: ImportSummary::default(),
        folders: 0,
        probe,
    };
    for path in paths {
        if scan.cancelled() {
            break;
        }
        match fs::metadata(path) {
            Ok(metadata) if metadata.is_dir() => match path.canonicalize() {
                Ok(canonical) => {
                    let namespace = path
                        .file_name()
                        .or(canonical.file_name())
                        .map(OsString::from)
                        .unwrap_or_else(|| canonical.as_os_str().to_owned());
                    (scan.emit)(ImportEvent::Root {
                        path: canonical.clone(),
                        namespace,
                    });
                    let before = scan.summary.found;
                    scan.walk(&canonical);
                    if scan.summary.found == before && !scan.summary.cancelled {
                        scan.error(path, "no supported raw files in this folder".into());
                    }
                }
                Err(e) => scan.error(path, format!("read input: {e}")),
            },
            Ok(metadata) if metadata.is_file() => {
                if discovery::supported(path) {
                    scan.commit(vec![path.clone()]);
                } else {
                    scan.summary.unsupported += 1;
                    (scan.emit)(ImportEvent::Unsupported {
                        path: path.clone(),
                        reason: "not a supported RAW extension".into(),
                    });
                }
            }
            Ok(_) => scan.error(path, "not a regular file or directory".into()),
            Err(e) => scan.error(path, format!("read input: {e}")),
        }
    }
    let summary = scan.summary.clone();
    (scan.emit)(ImportEvent::Finished(summary.clone()));
    summary
}
/// Import a command-line style glob (quoted pattern), as `vkraw` would.
pub(crate) fn scan_glob(
    pattern: &Path,
    cancel: &AtomicBool,
    emit: &mut dyn FnMut(ImportEvent),
) -> ImportSummary {
    let mut summary = ImportSummary::default();
    match discovery::discover(&[pattern.to_owned()]) {
        Ok(inputs) => {
            let mut roots = Vec::new();
            for input in &inputs {
                if let (Some(root), Some(namespace)) = (&input.root, &input.namespace)
                    && !roots.contains(root)
                {
                    roots.push(root.clone());
                    emit(ImportEvent::Root {
                        path: root.clone(),
                        namespace: namespace.clone(),
                    });
                }
            }
            let mut frames = Vec::new();
            for input in inputs
                .into_iter()
                .take_while(|_| !cancel.load(Ordering::Relaxed))
            {
                match located(&input.path) {
                    Ok(located) => frames.push(Candidate {
                        path: input.path,
                        located,
                        cfa: None,
                    }),
                    Err(e) => {
                        summary.errors += 1;
                        emit(ImportEvent::Error {
                            path: input.path,
                            message: format!("read input: {e}"),
                        });
                    }
                }
            }
            summary.found = frames.len();
            emit(ImportEvent::Frames(frames));
        }
        Err(e) => {
            summary.errors = 1;
            emit(ImportEvent::Error {
                path: pattern.to_owned(),
                message: format!("{e:#}"),
            });
        }
    }
    summary.cancelled = cancel.load(Ordering::Relaxed);
    emit(ImportEvent::Finished(summary.clone()));
    summary
}
/// How [`Importer::spawn`] reads its paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportKind {
    /// Files and folders, used literally.
    Paths,
    /// Command-line style glob patterns.
    Glob,
}
/// A scan on its own thread with a cancellation handle.
pub struct Importer {
    pub cancel: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}
impl Importer {
    pub fn spawn(
        paths: Vec<PathBuf>,
        kind: ImportKind,
        mut emit: impl FnMut(ImportEvent) + Send + 'static,
    ) -> Self {
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        let thread = std::thread::Builder::new()
            .name("vkraw-import".into())
            .spawn(move || match kind {
                ImportKind::Glob => {
                    for pattern in &paths {
                        scan_glob(pattern, &flag, &mut emit);
                    }
                }
                ImportKind::Paths => {
                    scan(&paths, &flag, &probe, &mut emit);
                }
            })
            .expect("spawn import thread");
        Self {
            cancel,
            thread: Some(thread),
        }
    }
    pub fn is_finished(&self) -> bool {
        self.thread.as_ref().is_none_or(|t| t.is_finished())
    }
}
impl Drop for Importer {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn file(root: &Path, relative: &str) -> PathBuf {
        let path = root.join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, []).unwrap();
        path
    }
    /// Accept files whose name does not contain "bad".
    fn fake_probe(path: &Path) -> anyhow::Result<CfaKind> {
        anyhow::ensure!(
            !path.to_string_lossy().contains("bad"),
            "decoder rejected the file"
        );
        Ok(CfaKind::Bayer)
    }
    fn run(paths: &[PathBuf]) -> (Vec<ImportEvent>, ImportSummary) {
        let mut events = Vec::new();
        let summary = scan(paths, &AtomicBool::new(false), &fake_probe, &mut |e| {
            events.push(e)
        });
        (events, summary)
    }
    fn frames(events: &[ImportEvent]) -> Vec<PathBuf> {
        events
            .iter()
            .filter_map(|e| match e {
                ImportEvent::Frames(f) => Some(f.iter().map(|c| c.located.clone())),
                _ => None,
            })
            .flatten()
            .collect()
    }
    #[test]
    fn large_folder_commits_before_all_probes_and_cancels_between_batches() {
        use std::sync::atomic::AtomicUsize;
        let directory = tempfile::tempdir().unwrap();
        // Not a sequence: every file is probed.
        for index in 0..40 {
            file(directory.path(), &format!("frame_{index:04}_x.dng"));
        }
        let cancel = AtomicBool::new(false);
        let probed = AtomicUsize::new(0);
        let mut admitted = Vec::new();
        let summary = scan(
            &[directory.path().to_owned()],
            &cancel,
            &|_| {
                probed.fetch_add(1, Ordering::Relaxed);
                Ok(CfaKind::Bayer)
            },
            &mut |event| {
                if let ImportEvent::Frames(frames) = event {
                    assert!(
                        probed.load(Ordering::Relaxed) < 40,
                        "whole folder probed before first admission"
                    );
                    admitted.extend(frames);
                    cancel.store(true, Ordering::Relaxed);
                }
            },
        );
        assert!(summary.cancelled);
        assert_eq!(summary.found, admitted.len());
        assert_eq!(probed.load(Ordering::Relaxed), admitted.len());
        assert!(!admitted.is_empty());
        assert!(
            admitted
                .windows(2)
                .all(|pair| pair[0].located < pair[1].located)
        );
        let (events, complete) = run(&[directory.path().to_owned()]);
        let all = frames(&events);
        assert_eq!(complete.found, 40);
        assert!(!complete.cancelled);
        assert!(all.windows(2).all(|pair| pair[0] < pair[1]));
    }

    /// Scan `root`, recording which files `probe` was called for.
    fn run_counting(
        root: &Path,
        probe: impl Fn(&Path) -> anyhow::Result<CfaKind> + Sync,
    ) -> (Vec<ImportEvent>, ImportSummary, Vec<PathBuf>) {
        let probed = std::sync::Mutex::new(Vec::new());
        let mut events = Vec::new();
        let summary = scan(
            &[root.to_owned()],
            &AtomicBool::new(false),
            &|path| {
                probed.lock().unwrap().push(path.to_owned());
                probe(path)
            },
            &mut |e| events.push(e),
        );
        let mut probed = probed.into_inner().unwrap();
        probed.sort();
        (events, summary, probed)
    }
    #[test]
    fn sequence_runs_probe_only_their_first_frame() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().canonicalize().unwrap();
        let sequence: Vec<_> = (1..=40)
            .map(|i| file(&root, &format!("clip_{i:04}.dng")))
            .collect();
        // Loose files, and runs broken by padding, prefix or extension.
        let loose = [
            file(&root, "clip_7.dng"),
            file(&root, "clip_8.dng"),
            file(&root, "clip_0041.nef"),
            file(&root, "other_0001.dng"),
            file(&root, "still.dng"),
        ];
        let (events, summary, probed) = run_counting(&root, |path| {
            Ok(if path.to_string_lossy().contains("clip_0") {
                CfaKind::XTrans
            } else {
                CfaKind::Bayer
            })
        });
        assert_eq!(summary.found, 45);
        let mut expected = vec![
            sequence[0].clone(),
            loose[0].clone(),
            loose[2].clone(),
            loose[3].clone(),
            loose[4].clone(),
        ];
        expected.sort();
        assert_eq!(probed, expected);
        let admitted: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                ImportEvent::Frames(f) => Some(f.iter()),
                _ => None,
            })
            .flatten()
            .collect();
        // Every member takes the first frame's kind, in natural order.
        let members: Vec<_> = admitted
            .iter()
            .filter(|c| c.cfa == Some(CfaKind::XTrans))
            .map(|c| c.located.clone())
            .collect();
        assert_eq!(members, [&sequence[..], &loose[2..3]].concat());
        // The first frame commits alone; the rest follow in probe batches.
        let sizes: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                ImportEvent::Frames(f) => Some(f.len()),
                _ => None,
            })
            .collect();
        assert_eq!(sizes[0], 1);
        assert!(sizes.iter().all(|&size| size <= PROBE_BATCH));
    }
    #[test]
    fn a_rejected_first_frame_probes_the_rest_of_its_run() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().canonicalize().unwrap();
        let sequence: Vec<_> = (1..=20)
            .map(|i| file(&root, &format!("clip_{i:04}.dng")))
            .collect();
        let (events, summary, probed) = run_counting(&root, |path| {
            anyhow::ensure!(!path.ends_with("clip_0001.dng"), "truncated");
            Ok(CfaKind::Bayer)
        });
        assert_eq!(probed, sequence);
        assert_eq!((summary.found, summary.unsupported), (19, 1));
        assert_eq!(frames(&events), sequence[1..]);
    }
    #[test]
    fn mixed_imports_probe_and_report_without_losing_valid_frames() {
        let d = tempfile::tempdir().unwrap();
        let base = d.path().canonicalize().unwrap();
        let root = base.join("shoot");
        file(&root, "b/f10.CR3");
        file(&root, "b/f2.cr3");
        file(&root, "a/one.DNG");
        file(&root, "a/bad.dng");
        file(&root, "notes.txt");
        // Literal wildcard characters in a real filename.
        let wild = file(&base, "loose/[x]*?.dng");
        let (events, summary) = run(&[root.clone(), wild.clone(), base.join("missing")]);
        assert_eq!(
            events[0],
            ImportEvent::Root {
                path: root.clone(),
                namespace: "shoot".into()
            }
        );
        assert_eq!(
            frames(&events),
            [
                root.join("a/one.DNG"),
                root.join("b/f2.cr3"),
                root.join("b/f10.CR3"),
                wild
            ]
        );
        assert_eq!(summary.found, 4);
        // Every frame carries the kind its probe reported.
        assert!(events.iter().all(|e| match e {
            ImportEvent::Frames(f) => f.iter().all(|c| c.cfa == Some(CfaKind::Bayer)),
            _ => true,
        }));
        assert_eq!(summary.unsupported, 1);
        assert_eq!(summary.errors, 1, "missing input");
        assert!(matches!(events.last(), Some(ImportEvent::Finished(_))));
    }
    #[cfg(unix)]
    #[test]
    fn symlink_cycles_terminate_and_explicit_links_are_followed() {
        let d = tempfile::tempdir().unwrap();
        let base = d.path().canonicalize().unwrap();
        let root = base.join("r");
        file(&root, "a/x.dng");
        std::os::unix::fs::symlink(&root, root.join("a/loop")).unwrap();
        let link = base.join("link");
        std::os::unix::fs::symlink(&root, &link).unwrap();
        let (events, summary) = run(std::slice::from_ref(&link));
        assert_eq!(summary.skipped_links, 1);
        assert_eq!(frames(&events), [root.join("a/x.dng")]);
        assert_eq!(
            events[0],
            ImportEvent::Root {
                path: root,
                namespace: "link".into()
            }
        );
    }
    #[cfg(unix)]
    #[test]
    fn unreadable_folders_are_reported_and_siblings_still_import() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempfile::tempdir().unwrap();
        let root = d.path().canonicalize().unwrap().join("r");
        file(&root, "ok/a.dng");
        file(&root, "locked/b.dng");
        fs::set_permissions(root.join("locked"), fs::Permissions::from_mode(0o000)).unwrap();
        let readable = fs::read_dir(root.join("locked")).is_ok(); // running as root
        let (events, summary) = run(std::slice::from_ref(&root));
        fs::set_permissions(root.join("locked"), fs::Permissions::from_mode(0o755)).unwrap();
        assert!(frames(&events).contains(&root.join("ok/a.dng")));
        if !readable {
            assert_eq!(summary.errors, 1);
        }
    }
    #[cfg(unix)]
    #[test]
    fn non_utf8_names_survive_as_platform_paths() {
        use std::os::unix::ffi::OsStrExt;
        let d = tempfile::tempdir().unwrap();
        let root = d.path().canonicalize().unwrap();
        let name = std::ffi::OsStr::from_bytes(b"caf\xe9.dng");
        let path = root.join(name);
        if fs::write(&path, []).is_err() {
            return; // filesystem requires UTF-8 names
        }
        let (events, _) = run(std::slice::from_ref(&root));
        assert_eq!(frames(&events), [path]);
    }
    #[test]
    fn cancellation_keeps_committed_batches_and_stops() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().canonicalize().unwrap().join("r");
        for i in 0..5 {
            file(&root, &format!("d{i}/f.dng"));
        }
        let cancel = AtomicBool::new(false);
        let mut batches = 0;
        let summary = scan(
            std::slice::from_ref(&root),
            &cancel,
            &fake_probe,
            &mut |e| {
                if matches!(e, ImportEvent::Frames(_)) {
                    batches += 1;
                    cancel.store(true, Ordering::Relaxed);
                }
            },
        );
        assert!(summary.cancelled);
        assert_eq!((batches, summary.found), (1, 1));
    }
}
