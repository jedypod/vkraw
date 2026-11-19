//! The queue tree: folders and frames with status, selection and curation.
//! Rows are painted directly and virtualized, so large queues stay fast.
use crate::{
    app::{Level, VKrawApp, duration},
    settings_ui,
};
use eframe::egui::{self, Align2, Color32, FontId, Key, Rect, Sense, Ui, pos2, vec2};
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    rc::Rc,
};
use vkraw_app::{
    output::Action,
    queue::{Filter, FrameId, Node, NodeKey, Queue, Status, StatusKind},
};
use vkraw_core::scheduling::Stage;

const ROW: f32 = 22.;
const INDENT: f32 = 16.;
const COPY_PATHS_SHORTCUT: egui::KeyboardShortcut = egui::KeyboardShortcut::new(
    egui::Modifiers::COMMAND.plus(egui::Modifiers::SHIFT),
    Key::C,
);

#[derive(Default)]
pub struct QueueView {
    pub expanded: HashSet<NodeKey>,
    pub selected: HashSet<NodeKey>,
    /// The most recently focused RAW leaf; it drives the open viewer.
    pub active: Option<FrameId>,
    anchor: Option<NodeKey>,
    cursor: Option<NodeKey>,
    pub filter: Filter,
    /// Shared so rows can borrow it while they mutate the rest of the app.
    tree: Rc<[Node]>,
    built: Option<(u64, Filter, u64, bool)>,
    status_revision: u64,
    /// Each folder row's status summary, for the tree and statuses of
    /// `summarized`.
    summaries: HashMap<NodeKey, String>,
    summarized: Option<(u64, u64)>,
    scroll_to: Option<usize>,
    /// Rows shown last frame, to scroll only when the active row is hidden.
    visible: std::ops::Range<usize>,
    /// Bring the active frame's row into view on the next frame.
    reveal_active: bool,
}
fn status_text(status: &Status, missing: bool) -> (&'static str, &'static str) {
    if missing {
        return ("?", "Missing");
    }
    let icon = match status {
        Status::Ready => "•",
        Status::Queued => "…",
        Status::Stage(Stage::Waiting) => "⏳",
        Status::Stage(_) => "⚙",
        Status::Succeeded { warnings, .. } if !warnings.is_empty() => "✔⚠",
        Status::Succeeded { .. } => "✔",
        Status::Skipped => "⏭",
        Status::Failed(_) => "✖",
        Status::Cancelled => "🚫",
        Status::Interrupted => "⚠",
    };
    (icon, status.label())
}
fn status_color(ui: &Ui, kind: StatusKind) -> Color32 {
    match kind {
        StatusKind::Failed | StatusKind::Missing => ui.visuals().error_fg_color,
        StatusKind::Interrupted | StatusKind::Cancelled => ui.visuals().warn_fg_color,
        _ => ui.visuals().text_color(),
    }
}
impl QueueView {
    fn rebuild(&mut self, queue: &Queue, lift_sequences: bool) {
        let key = (
            queue.revision(),
            self.filter.clone(),
            if self.filter.statuses.is_some() {
                self.status_revision
            } else {
                0
            },
            lift_sequences,
        );
        if self.built.as_ref() == Some(&key) {
            self.summarize(queue);
            return;
        }
        self.tree = queue.tree(&self.filter, lift_sequences).into();
        self.summarized = None;
        self.summarize(queue);
        // Removed rows leave the selection; expansion is kept by key.
        self.selected.retain(|k| match k {
            NodeKey::Frame(f) => queue.frame(*f).is_some(),
            NodeKey::Sequence(k) => queue.sequences().iter().any(|s| s.key == *k),
            _ => true,
        });
        if self.active.is_some_and(|f| queue.frame(f).is_none()) {
            self.active = None;
        }
        self.built = Some(key);
    }
    /// Recount the folder rows' statuses after the tree or a status changed.
    fn summarize(&mut self, queue: &Queue) {
        let key = (queue.revision(), self.status_revision);
        if self.summarized == Some(key) {
            return;
        }
        fn walk(nodes: &[Node], queue: &Queue, out: &mut HashMap<NodeKey, String>) {
            for node in nodes.iter().filter(|n| !n.is_frame()) {
                let mut counts: HashMap<StatusKind, usize> = HashMap::new();
                for frame in node.frames.iter().filter_map(|f| queue.frame(*f)) {
                    *counts.entry(frame.status_kind()).or_default() += 1;
                }
                let summary: Vec<String> = [
                    (StatusKind::Succeeded, "✔"),
                    (StatusKind::Active, "⚙"),
                    (StatusKind::Failed, "✖"),
                    (StatusKind::Skipped, "⏭"),
                    (StatusKind::Cancelled, "🚫"),
                    (StatusKind::Interrupted, "⚠"),
                    (StatusKind::Missing, "?"),
                ]
                .into_iter()
                .filter_map(|(k, icon)| {
                    counts
                        .get(&k)
                        .map(|n| format!("{icon} {n} {}", k.label().to_lowercase()))
                })
                .collect();
                out.insert(node.key.clone(), summary.join(" · "));
                walk(&node.children, queue, out);
            }
        }
        self.summaries.clear();
        walk(&self.tree, queue, &mut self.summaries);
        self.summarized = Some(key);
    }
    /// The listed node with this key.
    fn node(&self, key: &NodeKey) -> Option<&Node> {
        fn find<'a>(nodes: &'a [Node], key: &NodeKey) -> Option<&'a Node> {
            nodes.iter().find_map(|n| {
                (n.key == *key)
                    .then_some(n)
                    .or_else(|| find(&n.children, key))
            })
        }
        find(&self.tree, key)
    }
    /// Frames for curation actions: every selected leaf and every frame
    /// below a selected folder, in queue order. Hidden rows of a selected
    /// folder are included.
    pub fn selected_frames(&self, queue: &Queue) -> Vec<FrameId> {
        let set = self.selected_set(queue);
        if set.is_empty() {
            return Vec::new();
        }
        queue
            .ordered()
            .into_iter()
            .filter(|f| set.contains(f))
            .collect()
    }
    /// Whether the selection spans more than one clip: a file sequence or a
    /// clip file counts once however many of its frames are selected.
    pub fn selects_several_clips(&self, queue: &Queue) -> bool {
        let mut first = None;
        for frame in self.selected_set(queue) {
            let clip = match queue.sequence_for(frame) {
                Some(sequence) => Ok(sequence.key.clone()),
                None => Err(queue.frame(frame).map(|f| f.source.path.clone())),
            };
            if *first.get_or_insert(clip.clone()) != clip {
                return true;
            }
        }
        false
    }
    /// How many frames [`Self::selected_frames`] lists, without ordering them.
    pub fn selected_count(&self, queue: &Queue) -> usize {
        self.selected_set(queue).len()
    }
    /// Filepaths of the selected rows in tree order, without duplicates.
    pub fn selected_paths(&self, queue: &Queue) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut push = |path: PathBuf| {
            if seen.insert(path.clone()) {
                out.push(path);
            }
        };
        fn walk(
            nodes: &[Node],
            selected: &HashSet<NodeKey>,
            queue: &Queue,
            push: &mut impl FnMut(PathBuf),
        ) {
            for node in nodes {
                if selected.contains(&node.key) {
                    match &node.key {
                        NodeKey::Root(id) => {
                            if let Some(root) = queue.root(*id) {
                                push(root.path.clone());
                            }
                        }
                        NodeKey::Folder(id, rel) => {
                            if let Some(root) = queue.root(*id) {
                                push(root.path.join(rel));
                            }
                        }
                        NodeKey::Loose => {
                            for &frame_id in &node.frames {
                                if let Some(frame) = queue.frame(frame_id) {
                                    push(frame.located.clone());
                                }
                            }
                        }
                        NodeKey::Sequence(seq_key) => {
                            if seq_key.clip {
                                if let Some(frame) =
                                    node.frames.first().and_then(|&id| queue.frame(id))
                                {
                                    push(frame.located.clone());
                                }
                            } else if let Some(sequence) =
                                queue.sequences().iter().find(|s| s.key == *seq_key)
                                && let Some(first) = sequence.members.first()
                            {
                                let mut name = seq_key.prefix.clone();
                                name.push("#".repeat(first.padding.max(1)));
                                let ext = queue
                                    .frame(first.id)
                                    .and_then(|f| f.located.extension())
                                    .unwrap_or(seq_key.extension.as_os_str());
                                if !ext.is_empty() {
                                    name.push(".");
                                    name.push(ext);
                                }
                                push(seq_key.directory.join(name));
                            }
                        }
                        NodeKey::Frame(id) => {
                            if let Some(frame) = queue.frame(*id) {
                                push(frame.located.clone());
                            }
                        }
                    }
                }
                walk(&node.children, selected, queue, push);
            }
        }
        walk(&self.tree, &self.selected, queue, &mut push);
        out
    }
    /// Expand visible selected folders: first level only, or all nested folders
    /// when `recursive`.
    fn expand_selected(&mut self, rows: &[(usize, &Node)], recursive: bool) {
        let mut to_expand = Vec::new();
        for (_, node) in rows {
            if self.selected.contains(&node.key) && node.is_folder() {
                if recursive {
                    Node::folders(std::slice::from_ref(*node), &mut to_expand);
                } else {
                    to_expand.push(node.key.clone());
                }
            }
        }
        self.expanded.extend(to_expand);
    }
    /// Collapse visible selected folders: first level only, or all nested
    /// folders when `recursive`. Descendants hidden by a collapsed folder are
    /// dropped from `selected` so a subsequent `Right` expands only the first
    /// level (the collapsed parent still selects its frames for export/removal).
    /// Returns whether any folder was collapsed.
    fn collapse_selected(&mut self, rows: &[(usize, &Node)], recursive: bool) -> bool {
        fn collect_descendants(nodes: &[Node], out: &mut Vec<NodeKey>) {
            for node in nodes {
                out.push(node.key.clone());
                collect_descendants(&node.children, out);
            }
        }
        let mut to_collapse = Vec::new();
        let mut to_deselect = Vec::new();
        for (_, node) in rows {
            if self.selected.contains(&node.key) && node.is_folder() {
                if recursive {
                    Node::folders(std::slice::from_ref(*node), &mut to_collapse);
                } else {
                    to_collapse.push(node.key.clone());
                }
                collect_descendants(&node.children, &mut to_deselect);
            }
        }
        let mut changed = false;
        for key in to_collapse {
            changed |= self.expanded.remove(&key);
        }
        for key in to_deselect {
            self.selected.remove(&key);
        }
        changed
    }
    fn selected_set(&self, queue: &Queue) -> HashSet<FrameId> {
        let mut set = HashSet::new();
        for key in &self.selected {
            match key {
                NodeKey::Frame(f) => {
                    set.insert(*f);
                }
                NodeKey::Sequence(key) => {
                    if let Some(sequence) = queue.sequences().iter().find(|s| s.key == *key) {
                        set.extend(sequence.members.iter().map(|m| m.id));
                    }
                }
                folder => {
                    if let Some(node) = self.node(folder) {
                        set.extend(node.frames.iter().copied());
                    }
                }
            }
        }
        // Rows can outlive their frames until the next rebuild.
        set.retain(|f| queue.frame(*f).is_some());
        set
    }
    /// Frames in the order the tree lists them: each folder's subfolders,
    /// then its clips and frames, folder by folder.
    pub fn frame_order(&self) -> Vec<FrameId> {
        fn walk(nodes: &[Node], out: &mut Vec<FrameId>) {
            for node in nodes {
                match node.key {
                    NodeKey::Frame(f) => out.push(f),
                    _ if node.is_sequence() => out.extend(&node.frames),
                    _ => walk(&node.children, out),
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.tree, &mut out);
        out
    }
    /// Expand the folders above `frame`.
    pub fn reveal(&mut self, queue: &Queue, frame: FrameId) {
        if let Some(sequence) = queue.sequence_for(frame) {
            self.expanded
                .insert(NodeKey::Sequence(sequence.key.clone()));
        }
        let Some(f) = queue.frame(frame) else {
            return;
        };
        let Some(root) = f.root.and_then(|r| queue.root(r)) else {
            self.expanded.insert(NodeKey::Loose);
            return;
        };
        self.expanded.insert(NodeKey::Root(root.id));
        if let Ok(relative) = f.located.strip_prefix(&root.path) {
            let mut folder = std::path::PathBuf::new();
            let parts: Vec<_> = relative.components().collect();
            for part in &parts[..parts.len().saturating_sub(1)] {
                folder.push(part);
                self.expanded
                    .insert(NodeKey::Folder(root.id, folder.clone()));
            }
        }
    }
    /// Scrubbing a selected sequence keeps the whole sequence selected for export.
    pub fn navigate(&mut self, queue: &Queue, frame: FrameId) {
        if let Some(sequence) = queue.sequence_for(frame)
            && self
                .selected
                .contains(&NodeKey::Sequence(sequence.key.clone()))
        {
            self.active = Some(frame);
        } else {
            self.reveal(queue, frame);
            self.select_frame(queue, frame);
        }
    }
    /// Make `frame`'s row, its own or its sequence's, the only selection, and
    /// the frame the active leaf.
    pub fn select_frame(&mut self, queue: &Queue, frame: FrameId) {
        let key = match queue.sequence_for(frame) {
            Some(sequence) => NodeKey::Sequence(sequence.key.clone()),
            None => NodeKey::Frame(frame),
        };
        self.selected.clear();
        self.selected.insert(key.clone());
        self.anchor = Some(key.clone());
        self.cursor = Some(key);
        self.active = Some(frame);
        self.reveal_active = true;
    }
    pub fn mark_status_changed(&mut self) {
        self.status_revision += 1;
    }
    fn select(&mut self, key: NodeKey, rows: &[NodeKey], modifiers: egui::Modifiers) {
        if modifiers.shift
            && let Some(anchor) = &self.anchor
            && let (Some(a), Some(b)) = (
                rows.iter().position(|k| k == anchor),
                rows.iter().position(|k| *k == key),
            )
        {
            if !modifiers.command {
                self.selected.clear();
            }
            let (a, b) = (a.min(b), a.max(b));
            self.selected.extend(rows[a..=b].iter().cloned());
        } else if modifiers.command {
            if !self.selected.remove(&key) {
                self.selected.insert(key.clone());
            }
            self.anchor = Some(key.clone());
        } else {
            self.selected.clear();
            self.selected.insert(key.clone());
            self.anchor = Some(key.clone());
        }
        if let NodeKey::Frame(f) = key {
            self.active = Some(f);
        } else if matches!(key, NodeKey::Sequence(_))
            && let Some(node) = self.node(&key)
            && !self.active.is_some_and(|f| node.frames.contains(&f))
        {
            self.active = node.frames.first().copied();
        }
        self.cursor = Some(key);
    }

    pub fn show(app: &mut VKrawApp, ui: &mut Ui) {
        let lift = app.lift_sequences();
        app.queue_view.rebuild(&app.queue, lift);
        if app.queue.is_empty() {
            empty(app, ui);
            return;
        }
        toolbar(app, ui);
        ui.separator();
        let tree = app.queue_view.tree.clone();
        let mut rows = Vec::new();
        Node::visible(&tree, &app.queue_view.expanded, &mut rows);
        let keys: Vec<NodeKey> = rows.iter().map(|(_, n)| n.key.clone()).collect();
        if tree.is_empty() {
            ui.label("No queued frames match the filter. Process queue still includes every queued frame.");
            return;
        }
        // Not while typing, and not while the pointer is over the docked
        // viewer or a floating window such as an embedded viewer, which have
        // their own keys.
        let over_window = ui.ctx().input(|i| i.pointer.hover_pos()).is_some_and(|p| {
            app.docked_viewer.is_some_and(|r| r.contains(p))
                || ui
                    .ctx()
                    .layer_id_at(p)
                    .is_some_and(|l| l.order != egui::Order::Background)
        });
        let keyboard = ui.memory(|m| m.focused().is_none()) && !over_window;
        if keyboard {
            keys_input(app, ui, &keys, &rows);
        }
        if std::mem::take(&mut app.queue_view.reveal_active)
            && let Some(active) = app.queue_view.active
            && let Some(index) = rows.iter().position(|(_, n)| {
                n.key == NodeKey::Frame(active) || (n.is_sequence() && n.frames.contains(&active))
            })
            && !app.queue_view.visible.contains(&index)
        {
            app.queue_view.scroll_to = Some(index);
        }
        let mut scroll = settings_ui::scroll_area(egui::ScrollArea::vertical().auto_shrink(false));
        if let Some(index) = app.queue_view.scroll_to.take() {
            scroll = scroll.vertical_scroll_offset((index as f32 * ROW - 3. * ROW).max(0.));
        }
        let mut actions = Vec::new();
        scroll.show_rows(ui, ROW, rows.len(), |ui, range| {
            settings_ui::alt_drag(ui);
            // Fully shown rows only (the first and last may be cut off).
            app.queue_view.visible = range.start + 1..range.end.saturating_sub(1);
            for i in range {
                let (depth, node) = rows[i];
                if let Some(action) = row(app, ui, depth, node, &keys) {
                    actions.push(action);
                }
            }
        });
        drop(rows);
        for action in actions {
            match action {
                RowAction::Toggle(key) => {
                    if !app.queue_view.expanded.remove(&key) {
                        app.queue_view.expanded.insert(key);
                    }
                }
                RowAction::Open(frame) => {
                    let ctx = ui.ctx().clone();
                    app.open_viewer(frame, &ctx);
                }
                RowAction::Details(frame) => app.details = Some(frame),
                RowAction::CopyPaths => copy_selected_paths(app, ui.ctx()),
                RowAction::Remove => remove(app),
                RowAction::Render => app.render_selection(),
            }
        }
    }
}
enum RowAction {
    Toggle(NodeKey),
    Open(FrameId),
    Details(FrameId),
    CopyPaths,
    Remove,
    Render,
}
fn empty(app: &mut VKrawApp, ui: &mut Ui) {
    let rect = ui.available_rect_before_wrap();
    let hovering = ui.ctx().input(|i| !i.raw.hovered_files.is_empty());
    ui.painter().rect_stroke(
        rect.shrink(12.),
        8.,
        egui::Stroke::new(
            2_f32,
            if hovering {
                ui.visuals().selection.stroke.color
            } else {
                ui.visuals().widgets.noninteractive.bg_stroke.color
            },
        ),
        egui::StrokeKind::Inside,
    );
    ui.scope_builder(egui::UiBuilder::new().max_rect(rect.shrink(40.)), |ui| {
        ui.vertical_centered(|ui| {
            ui.add_space(rect.height() * 0.3);
            ui.heading("Drop RAW files or folders here");
            ui.label("Folders are searched recursively. Source files are never modified.");
            ui.add_space(12.);
            ui.horizontal(|ui| {
                ui.add_space((ui.available_width() - 240.).max(0.) / 2.);
                let ctx = ui.ctx().clone();
                if ui.button("➕ Add files…").clicked() {
                    app.dialogs.open(
                        &ctx,
                        crate::dialogs::Request::AddFiles,
                        app.last_directory.clone(),
                        None,
                    );
                }
                if ui.button("📁 Add folder…").clicked() {
                    app.dialogs.open(
                        &ctx,
                        crate::dialogs::Request::AddFolders,
                        app.last_directory.clone(),
                        None,
                    );
                }
            });
            if app.queue.can_undo() && ui.button("⟲ Undo removal").clicked() {
                let n = app.queue.undo();
                app.info(Level::Info, format!("Restored {n} frames to the queue"));
            }
        });
    });
}
fn copy_selected_paths(app: &mut VKrawApp, ctx: &egui::Context) {
    let paths = app.queue_view.selected_paths(&app.queue);
    if paths.is_empty() {
        return;
    }
    let text = paths
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join("\n");
    ctx.copy_text(text);
    let message = if paths.len() == 1 {
        format!("Copied filepath: {}", paths[0].display())
    } else {
        format!("Copied {} filepaths", paths.len())
    };
    app.info(Level::Info, message);
}
fn remove(app: &mut VKrawApp) {
    let frames = app.queue_view.selected_frames(&app.queue);
    if frames.is_empty() {
        return;
    }
    let outcome = app.queue.remove(&frames);
    if app.clip_exposures.retain_in_queue(&app.queue) {
        app.settings_changed();
    }
    app.clip_ranges.retain_in_queue(&app.queue);
    let mut text = format!(
        "Removed {} frames from the queue (source files are unchanged)",
        outcome.removed
    );
    if outcome.locked > 0 {
        text.push_str(&format!(
            "; {} frames in the active batch stay until it finishes",
            outcome.locked
        ));
    }
    app.info(Level::Info, text);
    app.queue_view.selected.clear();
}
fn toolbar(app: &mut VKrawApp, ui: &mut Ui) {
    ui.horizontal_wrapped(|ui| {
        ui.label("Filter:");
        let response = ui.add(
            egui::TextEdit::singleline(&mut app.queue_view.filter.text)
                .hint_text("file name")
                .desired_width(150.),
        );
        response.on_hover_text(
            "Filters change only what is shown; Process queue includes every queued frame",
        );
        let label = match &app.queue_view.filter.statuses {
            None => "All statuses".to_owned(),
            Some(s) => format!("{} statuses", s.len()),
        };
        ui.menu_button(label, |ui| {
            let mut all = app.queue_view.filter.statuses.is_none();
            if ui.checkbox(&mut all, "All").changed() {
                app.queue_view.filter.statuses = (!all).then(HashSet::new);
            }
            for kind in StatusKind::ALL {
                let mut on = app
                    .queue_view
                    .filter
                    .statuses
                    .as_ref()
                    .is_none_or(|s| s.contains(&kind));
                if ui.checkbox(&mut on, kind.label()).changed() {
                    let set = app
                        .queue_view
                        .filter
                        .statuses
                        .get_or_insert_with(|| StatusKind::ALL.into_iter().collect());
                    if on {
                        set.insert(kind);
                    } else {
                        set.remove(&kind);
                    }
                }
            }
        });
        if app.queue_view.filter.is_active() && ui.small_button("✖ Clear").clicked() {
            app.queue_view.filter = Filter::default();
        }
    });
    ui.horizontal_wrapped(|ui| {
        if ui.small_button("⊞ Expand all").clicked() {
            let mut keys = Vec::new();
            Node::folders(&app.queue_view.tree, &mut keys);
            app.queue_view.expanded.extend(keys);
        }
        if ui.small_button("⊟ Collapse all").clicked() {
            app.queue_view.expanded.clear();
        }
        ui.separator();
        let selected = app.queue_view.selected_count(&app.queue);
        if ui
            .add_enabled(
                selected > 0,
                egui::Button::new(format!("🗑 Remove ({selected})")),
            )
            .on_hover_text("Remove the selected frames, or every frame in selected folders, from the queue. Source files are never deleted. (Delete)")
            .clicked()
        {
            remove(app);
        }
        if ui
            .add_enabled(app.queue.can_undo(), egui::Button::new("⟲ Undo"))
            .on_hover_text("Restore the most recently removed frames (Ctrl/Cmd+Z)")
            .clicked()
        {
            let n = app.queue.undo();
            app.info(Level::Info, format!("Restored {n} frames to the queue"));
        }
    });
}
fn keys_input(app: &mut VKrawApp, ui: &Ui, keys: &[NodeKey], rows: &[(usize, &Node)]) {
    let copy_paths = ui.input_mut(|i| i.consume_shortcut(&COPY_PATHS_SHORTCUT));
    let input = ui.input(|i| {
        (
            i.key_pressed(Key::ArrowUp),
            i.key_pressed(Key::ArrowDown),
            i.key_pressed(Key::ArrowLeft),
            i.key_pressed(Key::ArrowRight),
            i.key_pressed(Key::Enter),
            i.key_pressed(Key::Delete) || i.key_pressed(Key::Backspace),
            i.modifiers.command && i.key_pressed(Key::Z),
            i.modifiers.command && i.key_pressed(Key::A),
            i.modifiers,
        )
    });
    let (up, down, left, right, enter, delete, undo, select_all, modifiers) = input;
    let view = &mut app.queue_view;
    if select_all {
        // Every listed row; a collapsed folder brings its frames.
        view.selected = keys.iter().cloned().collect();
    }
    let position = view
        .cursor
        .as_ref()
        .and_then(|c| keys.iter().position(|k| k == c));
    if up || down {
        let next = match position {
            None => 0,
            Some(p) if up => p.saturating_sub(1),
            Some(p) => (p + 1).min(keys.len() - 1),
        };
        let mut m = modifiers;
        m.command = false;
        view.select(keys[next].clone(), keys, m);
        view.scroll_to = Some(next);
    }
    if right {
        view.expand_selected(rows, modifiers.shift);
    }
    if left {
        let collapsed = view.collapse_selected(rows, modifiers.shift);
        if !collapsed
            && !modifiers.shift
            && let Some(p) = position
        {
            // Move to the parent folder row.
            let depth = rows[p].0;
            if let Some(parent) = (0..p).rev().find(|&i| rows[i].0 < depth) {
                view.select(keys[parent].clone(), keys, egui::Modifiers::NONE);
                view.scroll_to = Some(parent);
            }
        }
    }
    if let Some(p) = position {
        let key = keys[p].clone();
        if enter {
            match key {
                NodeKey::Frame(f) => {
                    let ctx = ui.ctx().clone();
                    app.open_viewer(f, &ctx);
                }
                NodeKey::Sequence(_) => {
                    if let Some(frame) = view.active {
                        let ctx = ui.ctx().clone();
                        app.open_viewer(frame, &ctx);
                    }
                }
                folder => {
                    if !view.expanded.remove(&folder) {
                        view.expanded.insert(folder);
                    }
                }
            }
        }
    }
    if copy_paths {
        copy_selected_paths(app, ui.ctx());
    }
    if delete {
        remove(app);
    }
    if undo && app.queue.can_undo() {
        let n = app.queue.undo();
        app.info(Level::Info, format!("Restored {n} frames to the queue"));
    }
}
fn row(
    app: &mut VKrawApp,
    ui: &mut Ui,
    depth: usize,
    node: &Node,
    keys: &[NodeKey],
) -> Option<RowAction> {
    let width = ui.available_width();
    let (rect, response) = ui.allocate_exact_size(vec2(width, ROW), Sense::click());
    let selected = app.queue_view.selected.contains(&node.key);
    response.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::WidgetType::SelectableLabel,
            true,
            selected,
            &node.name,
        )
    });
    let cursor = app.queue_view.cursor.as_ref() == Some(&node.key);
    let visuals = ui.visuals();
    let painter = ui.painter_at(rect);
    if selected {
        painter.rect_filled(rect, 2., visuals.selection.bg_fill);
    } else if response.hovered() {
        painter.rect_filled(rect, 2., visuals.widgets.hovered.weak_bg_fill);
    }
    if cursor {
        // Keyboard focus indicator, independent of colour fill.
        painter.rect_stroke(
            rect.shrink(1.),
            2.,
            visuals.selection.stroke,
            egui::StrokeKind::Inside,
        );
    }
    let text = if selected {
        visuals.selection.stroke.color
    } else {
        visuals.text_color()
    };
    let font = FontId::proportional(13.5);
    let x = rect.left() + 4. + depth as f32 * INDENT;
    let mid = rect.center().y;
    let folder = node.is_folder();
    let disclosure = Rect::from_min_size(pos2(x, rect.top()), vec2(INDENT, ROW));
    // A narrow column keeps only a status icon beside the details button, so
    // the name gets the rest; a wide one shows status, time and destination.
    let narrow = width < 600.;
    let name_width = if narrow {
        width - 64.
    } else {
        (width * 0.42).max(140.)
    };
    let status_x = rect.left() + name_width + 8.;
    let time_x = status_x + 150.;
    let dest_x = time_x + 70.;
    let details = Rect::from_min_size(pos2(rect.right() - 24., rect.top()), vec2(22., ROW));
    let clip = |r: Rect| painter.with_clip_rect(r.intersect(rect));
    let mut tooltip = String::new();
    if folder {
        let open = app.queue_view.expanded.contains(&node.key);
        painter.text(
            pos2(x + 4., mid),
            Align2::LEFT_CENTER,
            if open { "⏷" } else { "⏵" },
            font.clone(),
            text,
        );
        clip(Rect::from_x_y_ranges(
            x + INDENT..=status_x - 8.,
            rect.y_range(),
        ))
        .text(
            pos2(x + INDENT + 2., mid),
            Align2::LEFT_CENTER,
            format!("📁 {}  ({})", node.name, node.frames.len()),
            font.clone(),
            text,
        );
        let summary = app.queue_view.summaries.get(&node.key);
        if !narrow {
            clip(Rect::from_x_y_ranges(
                status_x..=rect.right(),
                rect.y_range(),
            ))
            .text(
                pos2(status_x, mid),
                Align2::LEFT_CENTER,
                summary.map_or("", String::as_str),
                FontId::proportional(12.),
                visuals.weak_text_color(),
            );
        }
        tooltip = format!(
            "{} frames below this folder. Double-click or Left/Right to expand; Shift+Left/Right collapses/expands nested folders; selecting a folder selects its frames for Remove from queue.",
            node.frames.len()
        );
        if narrow && let Some(summary) = summary.filter(|s| !s.is_empty()) {
            tooltip.push_str(&format!("\n{summary}"));
        }
    } else if node.is_sequence() {
        clip(Rect::from_x_y_ranges(x..=status_x - 8., rect.y_range())).text(
            pos2(x + INDENT + 2., mid),
            Align2::LEFT_CENTER,
            format!("🎞 {}  ({})", node.name, node.frames.len()),
            font.clone(),
            text,
        );
        let summary = app.queue_view.summaries.get(&node.key);
        if !narrow {
            clip(Rect::from_x_y_ranges(
                status_x..=rect.right(),
                rect.y_range(),
            ))
            .text(
                pos2(status_x, mid),
                Align2::LEFT_CENTER,
                summary.map_or("", String::as_str),
                FontId::proportional(12.),
                visuals.weak_text_color(),
            );
        }
        tooltip = format!(
            "A sequence of {} frames. Double-click or Enter to inspect it; Left/Right step its frames in the viewer. Selecting the sequence includes all its frames for export and removal.",
            node.frames.len()
        );
        if narrow && let Some(summary) = summary.filter(|s| !s.is_empty()) {
            tooltip.push_str(&format!("\n{summary}"));
        }
    } else if let NodeKey::Frame(id) = node.key
        && let Some(frame) = app.queue.frame(id)
    {
        let locked = app.queue.is_locked(id);
        clip(Rect::from_x_y_ranges(x..=status_x - 8., rect.y_range())).text(
            pos2(x + INDENT + 2., mid),
            Align2::LEFT_CENTER,
            format!("{}{}", if locked { "🔒 " } else { "" }, node.name),
            font.clone(),
            text,
        );
        let (icon, label) = status_text(&frame.status, frame.missing);
        painter.text(
            pos2(status_x, mid),
            Align2::LEFT_CENTER,
            if narrow {
                icon.to_owned()
            } else {
                format!("{icon} {label}")
            },
            font.clone(),
            status_color(ui, frame.status_kind()),
        );
        if !narrow
            && let Status::Succeeded { elapsed, .. } = &frame.status
            && !elapsed.is_zero()
        {
            painter.text(
                pos2(time_x, mid),
                Align2::LEFT_CENTER,
                duration(*elapsed),
                FontId::proportional(12.),
                visuals.weak_text_color(),
            );
        }
        let destination = app
            .run
            .as_ref()
            .filter(|r| r.finished.is_none())
            .and_then(|r| r.writes.get(&id).map(|p| (p.clone(), Action::Write)))
            .or_else(|| app.plan.outputs.get(&id).cloned());
        if let Some((path, action)) = &destination {
            let shown = app
                .output_directory
                .as_ref()
                .and_then(|d| path.strip_prefix(d).ok())
                .unwrap_or(path);
            clip(Rect::from_x_y_ranges(
                dest_x..=details.left() - 4.,
                rect.y_range(),
            ))
            .text(
                pos2(dest_x, mid),
                Align2::LEFT_CENTER,
                format!(
                    "➡ {}{}",
                    shown.display(),
                    if *action == Action::Skip {
                        "  (exists: skip)"
                    } else {
                        ""
                    }
                ),
                FontId::proportional(12.),
                visuals.weak_text_color(),
            );
        }
        painter.text(
            details.center(),
            Align2::CENTER_CENTER,
            "ℹ",
            font,
            visuals.weak_text_color(),
        );
        tooltip = format!("{}\n{label}", frame.source);
        if let Some((path, _)) = &destination {
            tooltip.push_str(&format!("\n➡ {}", path.display()));
        }
        if let Status::Failed(message) = &frame.status {
            tooltip.push_str(&format!(": {message}"));
        }
        if locked {
            tooltip.push_str("\nIn the active batch: removal waits until it finishes.");
        }
        tooltip.push_str("\nDouble-click or Enter opens the viewer.");
    }
    let mut action = None;
    if response.clicked() {
        let pointer = response.interact_pointer_pos();
        if folder && pointer.is_some_and(|p| disclosure.contains(p)) {
            action = Some(RowAction::Toggle(node.key.clone()));
        } else if let (NodeKey::Frame(id), Some(p)) = (&node.key, pointer)
            && details.contains(p)
        {
            action = Some(RowAction::Details(*id));
        } else {
            let modifiers = ui.input(|i| i.modifiers);
            app.queue_view.select(node.key.clone(), keys, modifiers);
            ui.memory_mut(|m| m.surrender_focus(egui::Id::NULL));
        }
    }
    if response.double_clicked() {
        action = Some(match node.key {
            NodeKey::Frame(id) => RowAction::Open(id),
            NodeKey::Sequence(_) => RowAction::Open(
                app.queue_view
                    .active
                    .filter(|f| node.frames.contains(f))
                    .unwrap_or(node.frames[0]),
            ),
            ref folder => RowAction::Toggle(folder.clone()),
        });
    }
    response.context_menu(|ui| {
        if !app.queue_view.selected.contains(&node.key) {
            app.queue_view
                .select(node.key.clone(), keys, egui::Modifiers::NONE);
        }
        if node.is_sequence() && ui.button("Open sequence in viewer").clicked() {
            action = Some(RowAction::Open(
                app.queue_view
                    .active
                    .filter(|f| node.frames.contains(f))
                    .unwrap_or(node.frames[0]),
            ));
            ui.close();
        }
        if let NodeKey::Frame(id) = node.key {
            if ui.button("Open in viewer").clicked() {
                action = Some(RowAction::Open(id));
                ui.close();
            }
            if ui.button("Details").clicked() {
                action = Some(RowAction::Details(id));
                ui.close();
            }
        }
        let selected = app.queue_view.selected_count(&app.queue);
        if selected > 1
            && ui
                .add_enabled(
                    app.output_directory.is_some() && app.submit_blocker().is_none(),
                    egui::Button::new(format!("Render {selected} selected frames")),
                )
                .on_hover_text(
                    "Export the selected frames, including every frame in selected folders",
                )
                .on_disabled_hover_text("Needs an output folder and valid settings")
                .clicked()
        {
            action = Some(RowAction::Render);
            ui.close();
        }
        let copy_label = if app.queue_view.selected.len() > 1 {
            "Copy filepaths"
        } else {
            "Copy filepath"
        };
        let copy_shortcut = ui.ctx().format_shortcut(&COPY_PATHS_SHORTCUT);
        if ui
            .add(egui::Button::new(copy_label).shortcut_text(copy_shortcut))
            .clicked()
        {
            action = Some(RowAction::CopyPaths);
            ui.close();
        }
        if ui
            .button("Remove from queue")
            .on_hover_text("Source files are never deleted")
            .clicked()
        {
            action = Some(RowAction::Remove);
            ui.close();
        }
    });
    if !tooltip.is_empty() {
        response.on_hover_text(tooltip);
    }
    action
}
