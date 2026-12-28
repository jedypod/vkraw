//! The curated frame queue: stable identities, source roots, a folder tree
//! for presentation, removal with undo, and per-frame export status.
//!
//! Frames are identified by their canonical source path and keep their
//! [`FrameId`] for the whole session, independent of rows, sorting, tree
//! expansion or later reparenting. Each frame belongs to the outermost
//! imported folder that contains it, or to the loose files group.
//! Removing a frame only removes it from the queue; source files are never
//! modified by this module.
use crate::{
    discovery::{DiscoveredInput, relative_output},
    naming::{NaturalKey, natural_path},
    sequence::{self, Sequence},
};
use std::{
    cell::OnceCell,
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    ffi::OsString,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use vkraw_core::{scheduling::Stage, source::FrameSource};

pub type FrameId = u64;
pub type RootId = u32;
/// Undo groups retained for queue removal.
pub(crate) const UNDO_LIMIT: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Root {
    pub id: RootId,
    /// Canonical folder.
    pub path: PathBuf,
    /// Output folder name: the basename as imported.
    pub namespace: OsString,
}
/// Export state, separate from any preview state.
#[derive(Clone, Debug, PartialEq)]
pub enum Status {
    Ready,
    /// Admitted to the active submission, not yet started.
    Queued,
    /// An observed scheduler stage of the active submission.
    Stage(Stage),
    /// The output was published.
    Succeeded {
        elapsed: Duration,
        warnings: Vec<String>,
    },
    /// The output existed and existing files are kept.
    Skipped,
    Failed(String),
    Cancelled,
    /// A run was active when the session was saved.
    Interrupted,
}
impl Status {
    pub fn kind(&self) -> StatusKind {
        match self {
            Self::Ready => StatusKind::Ready,
            Self::Queued | Self::Stage(_) => StatusKind::Active,
            Self::Succeeded { .. } => StatusKind::Succeeded,
            Self::Skipped => StatusKind::Skipped,
            Self::Failed(_) => StatusKind::Failed,
            Self::Cancelled => StatusKind::Cancelled,
            Self::Interrupted => StatusKind::Interrupted,
        }
    }
    /// Text shown in the status column; status never relies on colour alone.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Ready => "Ready",
            Self::Queued => "Queued",
            Self::Stage(Stage::Waiting) => "Waiting for resources",
            Self::Stage(Stage::Decoding) => "Decoding",
            Self::Stage(Stage::Developing) => "Developing",
            Self::Stage(Stage::Encoding) => "Encoding",
            Self::Stage(Stage::Finalizing) => "Finalizing",
            Self::Succeeded { .. } => "Succeeded",
            Self::Skipped => "Skipped",
            Self::Failed(_) => "Failed",
            Self::Cancelled => "Cancelled",
            Self::Interrupted => "Interrupted",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum StatusKind {
    Ready,
    Active,
    Succeeded,
    Skipped,
    Failed,
    Cancelled,
    Interrupted,
    Missing,
}
impl StatusKind {
    pub const ALL: [Self; 8] = [
        Self::Ready,
        Self::Active,
        Self::Succeeded,
        Self::Skipped,
        Self::Failed,
        Self::Cancelled,
        Self::Interrupted,
        Self::Missing,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Self::Ready => "Ready",
            Self::Active => "In progress",
            Self::Succeeded => "Succeeded",
            Self::Skipped => "Skipped",
            Self::Failed => "Failed",
            Self::Cancelled => "Cancelled",
            Self::Interrupted => "Interrupted",
            Self::Missing => "Missing",
        }
    }
}
#[derive(Clone, Debug)]
pub struct Frame {
    pub id: FrameId,
    /// Canonical source path and clip frame: the identity used for
    /// deduplication.
    pub source: FrameSource,
    /// Canonical parent joined with the frame's own name (a file symlink
    /// keeps its name); output paths are relative to this.
    pub located: PathBuf,
    pub root: Option<RootId>,
    pub status: Status,
    /// The source was not found when a session was restored.
    pub missing: bool,
}
impl Frame {
    pub fn name(&self) -> String {
        let name = self.located.file_name().map_or_else(
            || self.located.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        match self.source.index {
            Some(index) => format!("{name} [{index}]"),
            None => name,
        }
    }
    pub fn status_kind(&self) -> StatusKind {
        if self.missing {
            StatusKind::Missing
        } else {
            self.status.kind()
        }
    }
}
/// A frame found by discovery, ready to add.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub source: FrameSource,
    pub located: PathBuf,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Added {
    New(FrameId),
    /// Already queued; its status is unchanged.
    Duplicate(FrameId),
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Removal {
    pub removed: usize,
    /// Frames in the active submission, which stay until it finishes.
    pub locked: usize,
}

#[derive(Default)]
struct SequenceIndex {
    groups: Vec<Arc<Sequence<FrameId>>>,
    by_frame: HashMap<FrameId, usize>,
}
#[derive(Default)]
pub struct Queue {
    sequences_disabled: bool,
    sequences: OnceCell<SequenceIndex>,
    roots: Vec<Root>,
    frames: BTreeMap<FrameId, Frame>,
    by_source: HashMap<FrameSource, FrameId>,
    next: FrameId,
    undo: VecDeque<Vec<Frame>>,
    locked: HashSet<FrameId>,
    /// Changes whenever membership or placement changes.
    revision: u64,
}

impl Queue {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn detect_sequences(&self) -> bool {
        !self.sequences_disabled
    }
    pub fn set_detect_sequences(&mut self, enabled: bool) {
        if enabled != self.detect_sequences() {
            self.sequences_disabled = !enabled;
            self.changed();
        }
    }
    fn changed(&mut self) {
        self.revision += 1;
        self.sequences.take();
    }
    fn sequence_index(&self) -> &SequenceIndex {
        self.sequences.get_or_init(|| {
            // Clips are sequences whether or not stills are grouped.
            let groups: Vec<_> = sequence::detect(
                self.frames
                    .values()
                    .filter(|f| self.detect_sequences() || f.source.index.is_some())
                    .map(|f| (f.id, f.located.as_path(), f.source.index)),
            )
            .into_iter()
            .map(Arc::new)
            .collect();
            let by_frame = groups
                .iter()
                .enumerate()
                .flat_map(|(i, s)| s.members.iter().map(move |m| (m.id, i)))
                .collect();
            SequenceIndex { groups, by_frame }
        })
    }
    pub fn sequences(&self) -> &[Arc<Sequence<FrameId>>] {
        &self.sequence_index().groups
    }
    pub fn sequence_for(&self, frame: FrameId) -> Option<&Arc<Sequence<FrameId>>> {
        let index = self.sequence_index();
        index.by_frame.get(&frame).map(|i| &index.groups[*i])
    }
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn len(&self) -> usize {
        self.frames.len()
    }
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }
    pub fn roots(&self) -> &[Root] {
        &self.roots
    }
    pub fn root(&self, id: RootId) -> Option<&Root> {
        self.roots.iter().find(|r| r.id == id)
    }
    pub fn frame(&self, id: FrameId) -> Option<&Frame> {
        self.frames.get(&id)
    }
    pub fn frame_mut(&mut self, id: FrameId) -> Option<&mut Frame> {
        self.frames.get_mut(&id)
    }
    pub fn frames(&self) -> impl Iterator<Item = &Frame> {
        self.frames.values()
    }
    /// The still at `path`, or the first frame of the clip at `path`.
    pub fn find(&self, path: &Path) -> Option<FrameId> {
        [FrameSource::still(path), FrameSource::clip_frame(path, 0)]
            .iter()
            .find_map(|source| self.by_source.get(source).copied())
    }
    /// Register an imported folder (canonical path). Existing frames inside
    /// it move to the outermost containing root, keeping their ids.
    pub fn add_root(&mut self, path: PathBuf, namespace: OsString) -> RootId {
        if let Some(root) = self.roots.iter().find(|r| r.path == path) {
            return root.id;
        }
        let id = self.roots.iter().map(|r| r.id + 1).max().unwrap_or(0);
        self.roots.push(Root {
            id,
            path,
            namespace,
        });
        self.replace_all();
        id
    }
    /// The outermost root containing `located`.
    fn placement(&self, located: &Path) -> Option<RootId> {
        self.roots
            .iter()
            .filter(|r| located.starts_with(&r.path) && located != r.path)
            .min_by_key(|r| r.path.components().count())
            .map(|r| r.id)
    }
    fn replace_all(&mut self) {
        let placements: Vec<_> = self
            .frames
            .values()
            .map(|f| (f.id, self.placement(&f.located)))
            .collect();
        for (id, root) in placements {
            let frame = self.frames.get_mut(&id).unwrap();
            if frame.root != root {
                frame.root = root;
            }
        }
        self.changed();
    }
    pub fn add(&mut self, candidate: Candidate) -> Added {
        if let Some(&id) = self.by_source.get(&candidate.source) {
            return Added::Duplicate(id);
        }
        let id = self.next;
        self.next += 1;
        let root = self.placement(&candidate.located);
        self.by_source.insert(candidate.source.clone(), id);
        self.frames.insert(
            id,
            Frame {
                id,
                source: candidate.source,
                located: candidate.located,
                root,
                status: Status::Ready,
                missing: false,
            },
        );
        self.changed();
        Added::New(id)
    }
    /// Restore a frame with a known id (session restore).
    pub fn restore(&mut self, frame: Frame) {
        if self.by_source.contains_key(&frame.source) || self.frames.contains_key(&frame.id) {
            return;
        }
        self.next = self.next.max(frame.id + 1);
        let mut frame = frame;
        frame.root = self.placement(&frame.located);
        self.by_source.insert(frame.source.clone(), frame.id);
        self.frames.insert(frame.id, frame);
        self.changed();
    }
    pub fn restore_root(&mut self, root: Root) {
        if self
            .roots
            .iter()
            .any(|r| r.id == root.id || r.path == root.path)
        {
            return;
        }
        self.roots.push(root);
        self.replace_all();
    }
    /// Lock frames admitted to the active submission against removal.
    pub fn lock(&mut self, ids: impl IntoIterator<Item = FrameId>) {
        self.locked.extend(ids);
    }
    pub fn unlock_all(&mut self) {
        self.locked.clear();
    }
    pub fn is_locked(&self, id: FrameId) -> bool {
        self.locked.contains(&id)
    }
    /// Remove frames from the queue (never from disk). Locked frames stay.
    pub fn remove(&mut self, ids: &[FrameId]) -> Removal {
        let mut outcome = Removal::default();
        let mut group = Vec::new();
        for id in ids {
            if self.locked.contains(id) {
                outcome.locked += 1;
                continue;
            }
            if let Some(frame) = self.frames.remove(id) {
                self.by_source.remove(&frame.source);
                group.push(frame);
            }
        }
        outcome.removed = group.len();
        if !group.is_empty() {
            self.undo.push_back(group);
            while self.undo.len() > UNDO_LIMIT {
                self.undo.pop_front();
            }
            self.prune_unused_roots();
            self.changed();
        }
        outcome
    }
    /// Drop roots not referenced by any queued or undoable frame.
    pub fn prune_unused_roots(&mut self) {
        let used: HashSet<RootId> = self
            .frames
            .values()
            .chain(self.undo.iter().flatten())
            .filter_map(|f| f.root)
            .collect();
        self.roots.retain(|r| used.contains(&r.id));
    }
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }
    /// Re-add the most recently removed group with its original ids and
    /// statuses. Frames re-imported meanwhile keep their newer entry.
    pub fn undo(&mut self) -> usize {
        let Some(group) = self.undo.pop_back() else {
            return 0;
        };
        let mut restored = 0;
        for frame in group {
            if !self.by_source.contains_key(&frame.source) {
                self.restore(frame);
                restored += 1;
            }
        }
        self.changed();
        restored
    }
    /// Every queued frame in deterministic natural path order.
    pub fn ordered(&self) -> Vec<FrameId> {
        let mut frames: Vec<_> = self.frames.values().collect();
        // One lossy name per frame rather than two per comparison.
        frames.sort_by_cached_key(|f| {
            (
                NaturalKey(f.source.path.to_string_lossy().into_owned()),
                f.source.index,
            )
        });
        frames.into_iter().map(|f| f.id).collect()
    }
    /// The output mapping input for planning, before sequence frames are
    /// renamed by [`crate::sequence_name::apply`].
    pub fn input(&self, id: FrameId) -> Option<DiscoveredInput> {
        let frame = self.frames.get(&id)?;
        let root = frame.root.and_then(|r| self.root(r));
        let name = Path::new(frame.located.file_name()?);
        let inside = root.map_or(name, |r| {
            frame.located.strip_prefix(&r.path).unwrap_or(name)
        });
        let relative = relative_output(root.map(|r| r.namespace.as_os_str()), inside);
        Some(DiscoveredInput {
            located: frame.located.clone(),
            source: frame.source.clone(),
            relative_output: relative,
            root: root.map(|r| r.path.clone()),
            namespace: root.map(|r| r.namespace.clone()),
        })
    }

    /// The presentation tree, keeping ancestors of matching frames. With
    /// `lift_sequences`, set when file sequences' outputs replace their
    /// folder, their frames sit where their outputs go: in their folder's
    /// parent, or with the loose files at the top level. A clip's outputs stay
    /// in its folder.
    pub fn tree(&self, filter: &Filter, lift_sequences: bool) -> Vec<Node> {
        let flattened = |frame: &Frame| {
            lift_sequences && frame.source.index.is_none() && self.sequence_for(frame.id).is_some()
        };
        let mut by_root: BTreeMap<Option<RootId>, Vec<&Frame>> = BTreeMap::new();
        for frame in self.frames.values() {
            let root = frame.root.and_then(|r| self.root(r));
            let lifted = flattened(frame)
                && root.is_some_and(|r| frame.located.parent() == Some(r.path.as_path()));
            let root = root.filter(|_| !lifted).map(|r| r.id);
            by_root.entry(root).or_default().push(frame);
        }
        // Disambiguate roots sharing a basename with their parent paths.
        let mut names: HashMap<String, usize> = HashMap::new();
        for root in self
            .roots
            .iter()
            .filter(|r| by_root.contains_key(&Some(r.id)))
        {
            *names
                .entry(root.namespace.to_string_lossy().to_lowercase())
                .or_default() += 1;
        }
        let mut nodes = Vec::new();
        let mut roots: Vec<_> = self
            .roots
            .iter()
            .filter(|r| by_root.contains_key(&Some(r.id)))
            .collect();
        roots.sort_by(|a, b| {
            natural_path(Path::new(&a.namespace), Path::new(&b.namespace))
                .then_with(|| natural_path(&a.path, &b.path))
        });
        for root in roots {
            let frames = &by_root[&Some(root.id)];
            let namespace = root.namespace.to_string_lossy().into_owned();
            let name = if names[&namespace.to_lowercase()] > 1 {
                format!(
                    "{namespace} — {}",
                    root.path
                        .parent()
                        .map_or(String::new(), |p| p.display().to_string())
                )
            } else {
                namespace
            };
            let mut node = Node::folder(NodeKey::Root(root.id), name);
            for frame in frames {
                let relative = frame
                    .located
                    .strip_prefix(&root.path)
                    .unwrap_or(&frame.located);
                let mut parent = PathBuf::new();
                let mut cursor = &mut node;
                let mut components: Vec<_> = relative.components().collect();
                if flattened(frame) {
                    components.remove(components.len() - 2);
                }
                for component in &components[..components.len().saturating_sub(1)] {
                    parent.push(component);
                    let key = NodeKey::Folder(root.id, parent.clone());
                    let index = match cursor.children.iter().position(|c| c.key == key) {
                        Some(i) => i,
                        None => {
                            cursor.children.push(Node::folder(
                                key,
                                component.as_os_str().to_string_lossy().into_owned(),
                            ));
                            cursor.children.len() - 1
                        }
                    };
                    cursor.frames.push(frame.id);
                    cursor = &mut cursor.children[index];
                }
                cursor.frames.push(frame.id);
                cursor.children.push(Node::frame(frame));
            }
            node.sort();
            nodes.push(node);
        }
        if let Some(loose) = by_root.get(&None) {
            let mut node = Node::folder(NodeKey::Loose, "Loose files".into());
            for frame in loose {
                node.frames.push(frame.id);
                node.children.push(Node::frame(frame));
            }
            node.sort();
            nodes.push(node);
        }
        for node in &mut nodes {
            node.group_sequences(self);
            node.filter(self, filter);
        }
        nodes.retain(|n| !n.children.is_empty());
        nodes
    }
    /// Every folder key currently present in the unfiltered queue tree.
    pub fn folder_keys(&self, lift_sequences: bool) -> HashSet<NodeKey> {
        let mut keys = HashSet::new();
        for frame in self.frames.values() {
            let flattened = lift_sequences
                && frame.source.index.is_none()
                && self.sequence_for(frame.id).is_some();
            let root = frame.root.and_then(|r| self.root(r));
            let lifted =
                flattened && root.is_some_and(|r| frame.located.parent() == Some(r.path.as_path()));
            let Some(root) = root.filter(|_| !lifted) else {
                keys.insert(NodeKey::Loose);
                continue;
            };
            keys.insert(NodeKey::Root(root.id));
            if let Ok(relative) = frame.located.strip_prefix(&root.path) {
                let mut components: Vec<_> = relative.components().collect();
                if flattened && components.len() >= 2 {
                    components.remove(components.len() - 2);
                }
                let mut folder = PathBuf::new();
                for component in &components[..components.len().saturating_sub(1)] {
                    folder.push(component);
                    keys.insert(NodeKey::Folder(root.id, folder.clone()));
                }
            }
        }
        keys
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NodeKey {
    Root(RootId),
    /// A nested folder: its root and path relative to the root.
    Folder(RootId, PathBuf),
    Loose,
    Sequence(sequence::Key),
    Frame(FrameId),
}
#[derive(Clone, Debug)]
pub struct Node {
    pub key: NodeKey,
    pub name: String,
    pub children: Vec<Node>,
    /// Every descendant frame, for curation of folder selections.
    pub frames: Vec<FrameId>,
}
impl Node {
    fn folder(key: NodeKey, name: String) -> Self {
        Self {
            key,
            name,
            children: Vec::new(),
            frames: Vec::new(),
        }
    }
    fn frame(frame: &Frame) -> Self {
        Self {
            key: NodeKey::Frame(frame.id),
            name: frame.name(),
            children: Vec::new(),
            frames: vec![frame.id],
        }
    }
    pub fn is_frame(&self) -> bool {
        matches!(self.key, NodeKey::Frame(_))
    }
    /// A sequence (a clip or numbered files): one row for all of its
    /// frames, which are not listed.
    pub fn is_sequence(&self) -> bool {
        matches!(self.key, NodeKey::Sequence(_))
    }
    /// A row that lists other rows below it.
    pub fn is_folder(&self) -> bool {
        !self.is_frame() && !self.is_sequence()
    }
    /// Replace the frames of each sequence with one row for the sequence.
    fn group_sequences(&mut self, queue: &Queue) {
        let mut seen: HashSet<&sequence::Key> = HashSet::new();
        let mut children: Vec<Node> = Vec::new();
        for mut child in std::mem::take(&mut self.children) {
            if let NodeKey::Frame(id) = child.key
                && let Some(sequence) = queue.sequence_for(id)
            {
                if seen.insert(&sequence.key) {
                    let mut node =
                        Self::folder(NodeKey::Sequence(sequence.key.clone()), sequence.label());
                    node.frames = sequence.members.iter().map(|m| m.id).collect();
                    children.push(node);
                }
            } else {
                child.group_sequences(queue);
                children.push(child);
            }
        }
        self.children = children;
        self.sort();
    }
    fn filter(&mut self, queue: &Queue, filter: &Filter) {
        self.children.retain_mut(|n| {
            if let NodeKey::Frame(id) = n.key {
                queue.frame(id).is_some_and(|f| filter.matches(f))
            } else if n.is_sequence() {
                n.frames
                    .iter()
                    .any(|id| queue.frame(*id).is_some_and(|f| filter.matches(f)))
            } else {
                n.filter(queue, filter);
                !n.children.is_empty()
            }
        });
    }
    /// Folders and sequences first, then clips and frames, each in natural
    /// name order.
    fn sort(&mut self) {
        self.children.sort_by(|a, b| {
            (!a.is_folder())
                .cmp(&!b.is_folder())
                .then_with(|| crate::naming::natural(&a.name, &b.name))
        });
        for child in &mut self.children {
            child.sort();
        }
    }
    /// Depth-first visit of the rows shown with `expanded` folders open.
    pub fn visible<'a>(
        nodes: &'a [Node],
        expanded: &HashSet<NodeKey>,
        out: &mut Vec<(usize, &'a Node)>,
    ) {
        fn walk<'a>(
            node: &'a Node,
            depth: usize,
            expanded: &HashSet<NodeKey>,
            out: &mut Vec<(usize, &'a Node)>,
        ) {
            out.push((depth, node));
            if expanded.contains(&node.key) {
                for child in &node.children {
                    walk(child, depth + 1, expanded, out);
                }
            }
        }
        for node in nodes {
            walk(node, 0, expanded, out);
        }
    }
    /// Every folder key below and including these nodes.
    pub fn folders(nodes: &[Node], out: &mut Vec<NodeKey>) {
        for node in nodes {
            if node.is_folder() {
                out.push(node.key.clone());
                Self::folders(&node.children, out);
            }
        }
    }
}

/// Filename and status filters. Filtering only affects presentation; every
/// queued frame is still submitted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Filter {
    pub text: String,
    /// None shows every status.
    pub statuses: Option<HashSet<StatusKind>>,
}
impl Filter {
    pub fn is_active(&self) -> bool {
        !self.text.trim().is_empty() || self.statuses.is_some()
    }
    pub fn matches(&self, frame: &Frame) -> bool {
        let text = self.text.trim().to_lowercase();
        (text.is_empty() || frame.name().to_lowercase().contains(&text))
            && self
                .statuses
                .as_ref()
                .is_none_or(|s| s.contains(&frame.status_kind()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn candidate(path: &str) -> Candidate {
        Candidate {
            source: PathBuf::from(path).into(),
            located: PathBuf::from(path),
        }
    }
    fn names(nodes: &[Node]) -> Vec<String> {
        nodes.iter().map(|n| n.name.clone()).collect()
    }
    #[test]
    fn duplicates_keep_ids_and_status() {
        let mut q = Queue::new();
        let Added::New(id) = q.add(candidate("/s/a.dng")) else {
            panic!()
        };
        q.frame_mut(id).unwrap().status = Status::Failed("x".into());
        assert_eq!(q.add(candidate("/s/a.dng")), Added::Duplicate(id));
        assert_eq!(q.frame(id).unwrap().status, Status::Failed("x".into()));
        assert_eq!(q.len(), 1);
    }
    #[test]
    fn parent_imports_reparent_loose_files_and_nested_roots_without_new_ids() {
        let mut q = Queue::new();
        let Added::New(loose) = q.add(candidate("/shoot/day1/a.dng")) else {
            panic!()
        };
        q.add_root("/shoot/day2".into(), "day2".into());
        let Added::New(nested) = q.add(candidate("/shoot/day2/b.dng")) else {
            panic!()
        };
        assert_eq!(q.input(loose).unwrap().relative_output, Path::new("a.exr"));
        assert_eq!(
            q.input(nested).unwrap().relative_output,
            Path::new("day2/b.exr")
        );
        let before = q.revision();
        let shoot = q.add_root("/shoot".into(), "shoot".into());
        assert!(q.revision() > before);
        for (id, out) in [(loose, "shoot/day1/a.exr"), (nested, "shoot/day2/b.exr")] {
            assert_eq!(q.frame(id).unwrap().root, Some(shoot));
            assert_eq!(q.input(id).unwrap().relative_output, Path::new(out));
        }
        // Importing the parent again adds nothing.
        assert_eq!(
            q.add(candidate("/shoot/day1/a.dng")),
            Added::Duplicate(loose)
        );
        let tree = q.tree(&Filter::default(), false);
        assert_eq!(names(&tree), ["shoot"]);
        assert_eq!(names(&tree[0].children), ["day1", "day2"]);
        assert_eq!(tree[0].frames.len(), 2);
    }
    #[test]
    fn removal_respects_locks_and_undo_restores_ids_and_status() {
        let mut q = Queue::new();
        q.add_root("/r".into(), "r".into());
        let ids: Vec<_> = ["/r/1.dng", "/r/sub/2.dng", "/r/sub/10.dng"]
            .map(|p| match q.add(candidate(p)) {
                Added::New(id) => id,
                _ => panic!(),
            })
            .to_vec();
        q.frame_mut(ids[1]).unwrap().status = Status::Skipped;
        q.lock([ids[0]]);
        let folder = q.tree(&Filter::default(), false)[0].children[0]
            .frames
            .clone();
        assert_eq!(folder.len(), 2, "sub folder selects its descendants");
        assert_eq!(
            q.remove(&[ids[0], ids[1], ids[2]]),
            Removal {
                removed: 2,
                locked: 1
            }
        );
        assert_eq!(q.len(), 1);
        // Repainting the tree never brings removed frames back.
        assert_eq!(q.tree(&Filter::default(), false)[0].frames, [ids[0]]);
        assert_eq!(q.undo(), 2);
        assert_eq!(q.frame(ids[1]).unwrap().status, Status::Skipped);
        assert_eq!(q.ordered(), ids);
        assert_eq!(q.undo(), 0);
    }
    #[test]
    fn a_clip_is_one_row_holding_all_its_frames() {
        let mut q = Queue::new();
        q.add_root("/r".into(), "r".into());
        let clip: Vec<_> = (0..3)
            .map(|i| {
                let candidate = Candidate {
                    source: FrameSource::clip_frame("/r/A001.MLV", i),
                    located: "/r/A001.MLV".into(),
                };
                match q.add(candidate) {
                    Added::New(id) => id,
                    _ => panic!(),
                }
            })
            .collect();
        q.add(candidate("/r/still.dng"));
        let tree = q.tree(&Filter::default(), false);
        let rows = &tree[0].children;
        assert_eq!(rows.len(), 2);
        let row = rows.iter().find(|n| n.is_sequence()).unwrap();
        assert!(!row.is_folder() && !row.is_frame());
        assert!(row.children.is_empty());
        assert_eq!(row.frames, clip);
        // Not a folder for Expand all.
        let mut folders = Vec::new();
        Node::folders(&tree, &mut folders);
        assert_eq!(folders, [NodeKey::Root(0)]);
        // A filter keeps the clip while any of its frames matches.
        q.frame_mut(clip[1]).unwrap().status = Status::Failed("x".into());
        let failed = |kind| Filter {
            text: String::new(),
            statuses: Some([kind].into()),
        };
        let tree = q.tree(&failed(StatusKind::Failed), false);
        assert_eq!(tree[0].children.len(), 1);
        assert!(tree[0].children[0].is_sequence());
        assert!(q.tree(&failed(StatusKind::Skipped), false).is_empty());
    }
    #[test]
    fn filters_keep_ancestors_and_natural_order() {
        let mut q = Queue::new();
        q.set_detect_sequences(false);
        q.add_root("/r".into(), "r".into());
        for p in ["/r/a/f10.dng", "/r/a/f2.dng", "/r/b/x.dng", "/loose/f3.dng"] {
            q.add(candidate(p));
        }
        let all = q.tree(&Filter::default(), false);
        assert_eq!(names(&all), ["r", "Loose files"]);
        assert_eq!(names(&all[0].children[0].children), ["f2.dng", "f10.dng"]);
        let filtered = q.tree(
            &Filter {
                text: "F1".into(),
                statuses: None,
            },
            false,
        );
        assert_eq!(names(&filtered), ["r"]);
        assert_eq!(names(&filtered[0].children), ["a"]);
        assert_eq!(names(&filtered[0].children[0].children), ["f10.dng"]);
        let mut expanded = HashSet::new();
        expanded.insert(NodeKey::Root(0));
        let mut rows = Vec::new();
        Node::visible(&all, &expanded, &mut rows);
        assert_eq!(rows.len(), 4, "r, a, b, Loose files");
        assert_eq!(q.ordered().len(), 4, "filters never change membership");
    }
    #[test]
    fn identical_root_names_are_disambiguated() {
        let mut q = Queue::new();
        q.add_root("/one/shoot".into(), "shoot".into());
        q.add_root("/two/shoot".into(), "shoot".into());
        q.add(candidate("/one/shoot/a.dng"));
        q.add(candidate("/two/shoot/a.dng"));
        assert_eq!(
            names(&q.tree(&Filter::default(), false)),
            ["shoot — /one", "shoot — /two"]
        );
    }

    #[test]
    fn sequence_membership_survives_filters_removal_undo_and_detection_toggle() {
        let mut q = Queue::new();
        assert!(q.detect_sequences());
        q.add_root("/shoot".into(), "shoot".into());
        let ids: Vec<_> = [
            "/shoot/take_0001.dng",
            "/shoot/take_2.DNG",
            "/shoot/take_003.dng",
        ]
        .map(|p| match q.add(candidate(p)) {
            Added::New(id) => id,
            _ => panic!(),
        })
        .into();
        let key = q.sequences()[0].key.clone();
        let tree = q.tree(&Filter::default(), false);
        let group = &tree[0].children[0];
        assert_eq!(group.key, NodeKey::Sequence(key.clone()));
        assert_eq!(group.frames, ids);
        assert!(group.is_sequence() && group.children.is_empty(), "one row");
        let filtered = q.tree(
            &Filter {
                text: "003".into(),
                statuses: None,
            },
            false,
        );
        let group = &filtered[0].children[0];
        assert_eq!(group.key, NodeKey::Sequence(key.clone()));
        assert_eq!(group.frames, ids, "filtered group selects every member");
        assert_eq!(
            filtered[0].frames, ids,
            "folder selection also includes hidden frames"
        );
        q.frame_mut(ids[0]).unwrap().status = Status::Skipped;
        assert_eq!(q.sequence_for(ids[0]).unwrap().key, key);
        q.remove(&[ids[0]]);
        assert_eq!(
            q.sequences()[0].key,
            key,
            "removing first frame keeps group identity"
        );
        assert_eq!(q.sequences()[0].members.len(), 2);
        q.undo();
        assert_eq!(q.sequence_for(ids[0]).unwrap().members.len(), 3);
        let outputs: Vec<_> = ids
            .iter()
            .map(|id| q.input(*id).unwrap().relative_output)
            .collect();
        q.set_detect_sequences(false);
        assert!(q.sequences().is_empty());
        assert!(q.sequence_for(ids[0]).is_none());
        assert!(
            q.tree(&Filter::default(), false)[0]
                .children
                .iter()
                .all(Node::is_frame)
        );
        assert_eq!(
            ids.iter()
                .map(|id| q.input(*id).unwrap().relative_output)
                .collect::<Vec<_>>(),
            outputs
        );
        q.set_detect_sequences(true);
        assert_eq!(q.sequences()[0].key, key);
    }
    #[test]
    fn templates_leaving_the_folder_lift_sequences_out_of_it() {
        use crate::sequence_name::{Naming, Template, apply_detected};
        let mut q = Queue::new();
        let shoot = q.add_root("/shoot".into(), "shoot".into());
        let add = |q: &mut Queue, p: &str| match q.add(candidate(p)) {
            Added::New(id) => id,
            _ => panic!(),
        };
        let nested = add(&mut q, "/shoot/day1/A001/A001_0001.dng");
        add(&mut q, "/shoot/day1/A001/A001_0002.dng");
        let still = add(&mut q, "/shoot/day1/still.dng");
        let top = q.add_root("/B002".into(), "B002".into());
        let level = add(&mut q, "/B002/B002_0001.dng");
        add(&mut q, "/B002/B002_0002.dng");
        let output = |q: &Queue, id, template: &str| {
            let ids = q.ordered();
            let mut inputs: Vec<_> = ids.iter().map(|&f| q.input(f).unwrap()).collect();
            let naming = Naming {
                template: Template::parse(template).unwrap(),
                ..Naming::default()
            };
            apply_detected(&mut inputs, &naming, q.detect_sequences()).unwrap();
            let i = ids.iter().position(|&f| f == id).unwrap();
            inputs.swap_remove(i).relative_output
        };
        let flat = "{name}_####.exr";
        assert_eq!(
            output(&q, nested, "{dir}/{name}_####.exr"),
            Path::new("shoot/day1/A001/A001_0001.exr")
        );
        assert_eq!(
            output(&q, nested, flat),
            Path::new("shoot/day1/A001_0001.exr")
        );
        assert_eq!(output(&q, still, flat), Path::new("shoot/day1/still.exr"));
        assert_eq!(output(&q, level, flat), Path::new("B002_0001.exr"));

        let tree = q.tree(&Filter::default(), true);
        assert_eq!(names(&tree), ["shoot", "Loose files"]);
        let day1 = &tree[0].children[0];
        assert_eq!(day1.key, NodeKey::Folder(shoot, "day1".into()));
        assert!(matches!(day1.children[0].key, NodeKey::Sequence(_)));
        assert_eq!(day1.children[1].key, NodeKey::Frame(still));
        assert_eq!(day1.frames.len(), 3);
        assert!(matches!(tree[1].children[0].key, NodeKey::Sequence(_)));
        assert_eq!(tree[1].frames.len(), 2);

        let tree = q.tree(&Filter::default(), false);
        assert_eq!(names(&tree), ["B002", "shoot"]);
        assert_eq!(tree[0].key, NodeKey::Root(top));
        q.set_detect_sequences(false);
        assert_eq!(
            output(&q, nested, flat),
            Path::new("shoot/day1/A001/A001_0001.exr")
        );
        assert_eq!(names(&q.tree(&Filter::default(), true)), ["B002", "shoot"]);
    }
}
