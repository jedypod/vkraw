//! Background discovery of dropped or chosen paths for the queue.
//!
//! Paths are used literally (wildcards in real filenames are ordinary
//! characters) and never round-tripped through UTF-8. Directories are walked
//! recursively; directory symlinks inside a walk are skipped as on the
//! command line, while an explicitly chosen symlink is followed. Visited
//! folders are tracked by canonical identity, so aliases and mount loops
//! cannot recurse forever. A failure in one folder does not discard others.
//! Stills are admitted by extension without being opened: the decoder first
//! reads a frame when it is previewed or exported, and reports files it
//! rejects then. A clip is opened and indexed once, to list its frames.
use crate::{
    discovery::{self, EntryKind, entry_kind, located},
    queue::Candidate,
};
use std::{
    collections::HashSet,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

#[derive(Debug, Clone, PartialEq)]
pub enum ImportEvent {
    /// An imported folder; frames below it are placed under it.
    Root {
        path: PathBuf,
        namespace: OsString,
    },
    /// Frames ready to add, committed as a batch.
    Frames(Vec<Candidate>),
    /// An explicitly chosen file without a RAW extension.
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

struct Scan<'a> {
    cancel: &'a AtomicBool,
    emit: &'a mut dyn FnMut(ImportEvent),
    visited: HashSet<PathBuf>,
    summary: ImportSummary,
    folders: usize,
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
    /// Commit `files` as one batch, preserving their order.
    fn commit(&mut self, files: Vec<PathBuf>) {
        let mut frames = Vec::with_capacity(files.len());
        for path in files {
            match (path.canonicalize(), located(&path)) {
                (Ok(canonical), Ok(located)) => match discovery::frames(&canonical) {
                    Ok(sources) => frames.extend(sources.into_iter().map(|source| Candidate {
                        source,
                        located: located.clone(),
                    })),
                    Err(e) => self.error(&path, format!("{e:#}")),
                },
                (Err(e), _) | (_, Err(e)) => self.error(&path, format!("read input: {e}")),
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
/// Import `paths` (files and folders, used literally). Events are emitted on
/// the calling thread in a deterministic order; already emitted frames stay
/// committed if the scan is cancelled.
pub fn scan(
    paths: &[PathBuf],
    cancel: &AtomicBool,
    emit: &mut dyn FnMut(ImportEvent),
) -> ImportSummary {
    let mut scan = Scan {
        cancel,
        emit,
        visited: HashSet::new(),
        summary: ImportSummary::default(),
        folders: 0,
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
                match located(&input.source.path) {
                    Ok(located) => frames.push(Candidate {
                        source: input.source,
                        located,
                    }),
                    Err(e) => {
                        summary.errors += 1;
                        emit(ImportEvent::Error {
                            path: input.source.path,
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
                    scan(&paths, &flag, &mut emit);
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
    fn run(paths: &[PathBuf]) -> (Vec<ImportEvent>, ImportSummary) {
        let mut events = Vec::new();
        let summary = scan(paths, &AtomicBool::new(false), &mut |e| events.push(e));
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
    #[cfg(unix)]
    #[test]
    fn files_are_admitted_without_being_opened() {
        use std::os::unix::fs::PermissionsExt;
        let d = tempfile::tempdir().unwrap();
        let root = d.path().canonicalize().unwrap();
        let files: Vec<_> = (0..40)
            .map(|i| file(&root, &format!("frame_{i:04}_x.dng")))
            .collect();
        for path in &files {
            fs::set_permissions(path, fs::Permissions::from_mode(0o000)).unwrap();
        }
        let (events, summary) = run(std::slice::from_ref(&root));
        assert_eq!(frames(&events), files);
        assert_eq!((summary.found, summary.unsupported), (40, 0));
        let batches = events
            .iter()
            .filter(|e| matches!(e, ImportEvent::Frames(_)))
            .count();
        assert_eq!(batches, 1, "a folder commits as one batch");
    }
    #[test]
    fn mixed_imports_report_without_losing_valid_frames() {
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
                root.join("a/bad.dng"),
                root.join("a/one.DNG"),
                root.join("b/f2.cr3"),
                root.join("b/f10.CR3"),
                wild
            ]
        );
        assert_eq!(summary.found, 5);
        assert_eq!(summary.unsupported, 0);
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
        let summary = scan(std::slice::from_ref(&root), &cancel, &mut |e| {
            if matches!(e, ImportEvent::Frames(_)) {
                batches += 1;
                cancel.store(true, Ordering::Relaxed);
            }
        });
        assert!(summary.cancelled);
        assert_eq!((batches, summary.found), (1, 1));
    }
}
#[cfg(test)]
mod clip_tests {
    use super::*;
    use crate::test_mlv as mlv;
    #[test]
    fn an_imported_folder_lists_each_clip_frame_and_skips_chunks() {
        let d = tempfile::tempdir().unwrap();
        mlv::write_clip(&d.path().join("A001.MLV"), 2);
        fs::create_dir(d.path().join("chunks")).unwrap();
        fs::write(d.path().join("chunks/B002.M00"), []).unwrap();
        let mut frames = Vec::new();
        let summary = scan(
            &[d.path().to_owned()],
            &AtomicBool::new(false),
            &mut |event| {
                if let ImportEvent::Frames(batch) = event {
                    frames.extend(batch);
                }
            },
        );
        assert_eq!((summary.found, summary.errors), (2, 0));
        // The folder holding only a chunk contributes nothing.
        let indices: Vec<_> = frames.iter().map(|c| c.source.index).collect();
        assert_eq!(indices, [Some(0), Some(1)]);
        assert!(frames.iter().all(|c| c.located.ends_with("A001.MLV")));
    }
}
