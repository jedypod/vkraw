//! A project changes identity only after a successful read or write.
use super::*;
use persist::StoredPath;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct Preferences {
    display: vkraw_app::display::Display,
    geometry: Option<persist::Geometry>,
    floating: bool,
    group_sequences: bool,
    last_directory: Option<StoredPath>,
    recent: Vec<StoredPath>,
}
const PREFERENCES: &str = "vkraw-preferences";

pub(super) enum ProjectAction {
    New,
    Open(PathBuf),
    Revert,
    Save,
    SaveAs,
    Quit,
}

// Compare decisions, not export progress, navigation or viewer preferences.
// The queue revision avoids walking every frame on each repaint.
#[derive(Default)]
struct Decisions {
    queue: u64,
    settings: Settings,
    output: Option<PathBuf>,
    exposures: ClipExposures,
    ranges: ClipRanges,
    solves: u64,
}

struct Write {
    path: PathBuf,
    decisions: Decisions,
    worker: std::thread::JoinHandle<anyhow::Result<()>>,
    next: Option<ProjectAction>,
}

#[derive(Default)]
enum Prompt {
    #[default]
    None,
    Save(ProjectAction),
    Revert,
    Batch,
    Error(String),
}

pub(super) struct ProjectState {
    saved: Decisions,
    prompt: Prompt,
    after_picker: Option<ProjectAction>,
    write: Option<Write>,
    pub(super) quitting: bool,
    title: String,
    pub(super) group_sequences: bool,
}
impl Default for ProjectState {
    fn default() -> Self {
        Self {
            saved: Decisions::default(),
            prompt: Prompt::None,
            after_picker: None,
            write: None,
            quitting: false,
            title: String::new(),
            group_sequences: true,
        }
    }
}

impl VKrawApp {
    pub(super) fn restore_preferences(&mut self, storage: &dyn eframe::Storage) {
        let Some(p) = eframe::get_value::<Preferences>(storage, PREFERENCES) else {
            return;
        };
        let mut viewer = self.viewer.lock().unwrap();
        viewer.state.display = p.display;
        viewer.geometry = p.geometry;
        viewer.floating = p.floating;
        viewer.sync_display_text();
        self.project.group_sequences = p.group_sequences;
        self.queue.set_detect_sequences(p.group_sequences);
        self.last_directory = p.last_directory.and_then(|path| path.path().ok());
        self.recent_projects = p
            .recent
            .iter()
            .filter_map(|path| path.path().ok())
            .collect();
    }

    pub(super) fn save_preferences(&self, storage: &mut dyn eframe::Storage) {
        let viewer = self.viewer.lock().unwrap();
        eframe::set_value(
            storage,
            PREFERENCES,
            &Preferences {
                display: viewer.state.display,
                geometry: viewer.geometry,
                floating: viewer.floating,
                group_sequences: self.project.group_sequences,
                last_directory: self.last_directory.as_deref().map(StoredPath::new),
                recent: self
                    .recent_projects
                    .iter()
                    .map(|path| StoredPath::new(path))
                    .collect(),
            },
        );
    }

    // Grouping an empty queue only changes the preference for new projects.
    fn queue_version(&self) -> u64 {
        if self.queue.is_empty() {
            0
        } else {
            self.queue.revision()
        }
    }

    fn decisions(&self) -> Decisions {
        Decisions {
            queue: self.queue_version(),
            settings: self.settings.clone(),
            output: self.output_directory.clone(),
            exposures: self.clip_exposures.clone(),
            ranges: self.clip_ranges.clone(),
            solves: self.clip_solves.reset_revision(),
        }
    }

    pub(super) fn mark_clean(&mut self) {
        self.project.saved = self.decisions();
    }

    pub(crate) fn modified(&self) -> bool {
        let saved = &self.project.saved;
        self.queue_version() != saved.queue
            || self.settings != saved.settings
            || self.output_directory != saved.output
            || self.clip_exposures != saved.exposures
            || self.clip_ranges != saved.ranges
            || self.clip_solves.reset_revision() != saved.solves
            || !self.field_errors.is_empty()
    }

    pub(super) fn saving_project(&self) -> bool {
        self.project.write.is_some()
    }

    pub(super) fn project_busy(&self) -> bool {
        self.saving_project()
            || self.project.quitting
            || !matches!(self.project.prompt, Prompt::None)
    }

    pub(super) fn project_directory(&self) -> Option<PathBuf> {
        self.project_path
            .as_ref()
            .or_else(|| self.recent_projects.first())
            .and_then(|p| p.parent())
            .map(PathBuf::from)
    }

    fn remember_project(&mut self, path: PathBuf) {
        self.recent_projects.retain(|p| p != &path);
        self.recent_projects.insert(0, path.clone());
        self.recent_projects.truncate(10);
        self.project_path = Some(path);
    }

    fn project_name(&self) -> String {
        self.project_path
            .as_ref()
            .and_then(|p| p.file_name())
            .map_or_else(|| "Untitled".into(), |s| s.to_string_lossy().into_owned())
    }

    pub(super) fn project_error(&mut self, message: impl Into<String>) {
        let message = message.into();
        self.info(Level::Error, &message);
        self.project.prompt = Prompt::Error(message);
    }

    pub(super) fn project_action(&mut self, ctx: &egui::Context, action: ProjectAction) {
        if self.project_busy() || self.dialogs.is_open() {
            return;
        }
        match action {
            ProjectAction::Save | ProjectAction::SaveAs => {
                self.save_project(ctx, matches!(action, ProjectAction::SaveAs), None)
            }
            _ if !matches!(action, ProjectAction::Quit)
                && self.coordinator.export_active().is_some() =>
            {
                self.project_error("Wait for the batch to finish before switching projects.")
            }
            ProjectAction::Revert => {
                if self.project_path.is_some() {
                    self.project.prompt = Prompt::Revert;
                }
            }
            _ if self.modified() => self.project.prompt = Prompt::Save(action),
            _ => self.proceed(ctx, action),
        }
    }

    fn proceed(&mut self, ctx: &egui::Context, action: ProjectAction) {
        match action {
            ProjectAction::Quit => {
                if self.coordinator.export_active().is_some() {
                    self.project.prompt = Prompt::Batch;
                } else {
                    self.begin_quit();
                }
            }
            ProjectAction::New => self.replace_project(ctx, None),
            ProjectAction::Open(path) => {
                let path = std::path::absolute(&path).unwrap_or(path);
                let result = std::fs::read_to_string(&path)
                    .map_err(anyhow::Error::from)
                    .and_then(|text| persist::parse_session(&text, &self.registries));
                match result {
                    Ok(loaded) => {
                        self.replace_project(ctx, Some(loaded));
                        self.info(Level::Info, format!("Opened project {}", path.display()));
                        self.remember_project(path);
                    }
                    Err(e) => {
                        self.project_error(format!("Could not open {}. {e:#}", path.display()))
                    }
                }
            }
            _ => unreachable!("only new, open and quit can follow a save"),
        }
    }

    fn replace_project(
        &mut self,
        ctx: &egui::Context,
        loaded: Option<persist::Loaded<persist::Session>>,
    ) {
        // Old frame IDs can recur immediately. Isolate worker events and cached
        // results, including previews made with a different held CA solve.
        self.cancel_scans();
        self.scans.clear();
        (self.scan_tx, self.scan_rx) = mpsc::channel();
        self.scan = ScanStatus::default();
        let ctx = ctx.clone();
        self.coordinator = Coordinator::new(move || ctx.request_repaint());
        self.run = None;
        self.records.clear();
        self.plan = PlanView::default();
        self.playing = None;
        self.dragging = None;
        self.clip_frames.clear();
        self.clip_rates = Default::default();
        self.measure_viewed = None;
        self.scrub_plans.clear();
        self.scrub_effective = None;
        self.browse_changed = Instant::now() - BROWSE_SETTLE;
        self.browse_target = None;
        self.browse_until = None;
        self.synced_target = None;
        self.pending_view = None;
        self.shot_info = None;
        self.details = None;
        self.glob_entry = None;
        self.queue_view = QueueView::default();
        self.settings_view = SettingsView::new(&self.registries);
        self.field_errors.clear();
        self.viewer_lut = None;
        {
            let mut viewer = self.viewer.lock().unwrap();
            let mut fresh = ViewerShared::new();
            fresh.state.display = viewer.state.display;
            fresh.geometry = viewer.geometry;
            fresh.floating = viewer.floating;
            fresh.render_state = self.render_state.clone();
            fresh.sync_display_text();
            *viewer = fresh;
        }
        self.project_path = None;
        self.compatibility.clear();
        if let Some(loaded) = loaded {
            let project = loaded.value;
            self.settings = project.settings;
            self.queue = project.queue;
            self.output_directory = project.output_directory;
            self.clip_exposures = project.clip_exposures;
            self.clip_ranges = project.clip_ranges;
            self.clip_solves = project.clip_solves;
            self.compatibility = loaded.notes;
            for note in loaded.info {
                self.info(Level::Warning, note);
            }
        } else {
            self.settings = Settings::default();
            self.queue = Queue::new();
            self.queue
                .set_detect_sequences(self.project.group_sequences);
            self.output_directory = None;
            self.clip_exposures = ClipExposures::default();
            self.clip_ranges = ClipRanges::default();
            self.clip_solves = ClipSolves::default();
        }
        self.settings_changed();
        self.mark_clean();
    }

    fn save_project(&mut self, ctx: &egui::Context, save_as: bool, next: Option<ProjectAction>) {
        if !save_as && let Some(path) = self.project_path.clone() {
            self.start_write(path, next);
            return;
        }
        self.project.after_picker = next;
        let name = self
            .project_path
            .as_ref()
            .and_then(|p| p.file_name())
            .map_or_else(
                || format!("Untitled.{FILE_EXTENSION}"),
                |s| s.to_string_lossy().into_owned(),
            );
        self.dialogs.open(
            ctx,
            Request::SaveSession,
            self.project_directory(),
            Some(name),
        );
    }

    pub(super) fn save_dialog_result(&mut self, path: Option<PathBuf>) {
        let next = self.project.after_picker.take();
        if let Some(mut path) = path {
            if !is_project(&path) {
                path.as_mut_os_string().push(format!(".{FILE_EXTENSION}"));
                if path.exists() {
                    self.project_error(format!(
                        "{} already exists. Select that file in Save As to confirm replacement.",
                        path.display()
                    ));
                    return;
                }
            }
            self.start_write(path, next);
        }
    }

    fn start_write(&mut self, path: PathBuf, next: Option<ProjectAction>) {
        if !self.field_errors.is_empty() {
            self.project_error("Correct invalid fields before saving.");
            return;
        }
        if self.clip_solves_apply()
            && (self.measure_viewed.is_some() || self.coordinator.preview_busy())
            && self.clip_solves.has_pending_reset(self.queue.sequences())
        {
            self.project_error(
                "Wait for the current frame's lateral CA solve to finish before saving.",
            );
            return;
        }
        let snapshot = persist::session_snapshot(&persist::SessionRef {
            queue: &self.queue,
            settings: &self.settings,
            output_directory: self.output_directory.as_deref(),
            clip_exposures: &self.clip_exposures,
            clip_ranges: &self.clip_ranges,
            clip_solves: &self.clip_solves,
        });
        let snapshot = match snapshot {
            Ok(snapshot) => snapshot,
            Err(e) => {
                self.project_error(format!("Could not prepare project. {e:#}"));
                return;
            }
        };
        let destination = path.clone();
        let worker = std::thread::Builder::new()
            .name("save-project".into())
            .spawn(move || persist::write_atomic(&destination, &snapshot.text()?));
        match worker {
            Ok(worker) => {
                self.project.write = Some(Write {
                    path,
                    decisions: self.decisions(),
                    worker,
                    next,
                })
            }
            Err(e) => self.project_error(format!("Could not start project save. {e}")),
        }
    }

    pub(super) fn finish_write(&mut self) -> Option<ProjectAction> {
        let write = self.project.write.take()?;
        let result = write
            .worker
            .join()
            .unwrap_or_else(|_| Err(anyhow::anyhow!("Project writer stopped unexpectedly")));
        if let Err(e) = result {
            self.project_error(format!("Could not save {}. {e:#}", write.path.display()));
            return None;
        }
        self.info(
            Level::Info,
            format!("Saved project {}", write.path.display()),
        );
        self.remember_project(write.path);
        self.project.saved = write.decisions;
        write.next
    }

    fn begin_quit(&mut self) {
        self.project.quitting = true;
        self.cancel_scans();
        self.coordinator.shutdown();
    }

    pub(super) fn update_project(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| i.viewport().close_requested()) && !self.project.quitting {
            if let Some(write) = &mut self.project.write {
                write.next.get_or_insert(ProjectAction::Quit);
            } else {
                self.project_action(ctx, ProjectAction::Quit);
            }
            if !self.project.quitting {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            }
        }
        if let Some(write) = &self.project.write {
            if write.worker.is_finished() {
                // Recheck the guard: an import or edit may have landed since
                // we took the snapshot, or an export may have started.
                if let Some(action) = self.finish_write() {
                    self.project_action(ctx, action);
                }
            } else {
                ctx.request_repaint_after(QUIT_POLL);
            }
        }
        let title = format!(
            "{}{} — vkraw",
            if self.modified() { "*" } else { "" },
            self.project_name()
        );
        if title != self.project.title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.project.title = title;
        }
        if !matches!(self.project.prompt, Prompt::None) {
            self.project_prompt(ctx);
        }
        if self.project.quitting {
            if self.coordinator.idle() {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            } else {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                ctx.request_repaint_after(QUIT_POLL);
            }
        }
    }

    fn project_prompt(&mut self, ctx: &egui::Context) {
        let prompt = std::mem::take(&mut self.project.prompt);
        let mut confirm = false;
        let mut save = false;
        let mut cancel = false;
        let response = egui::Modal::new(egui::Id::new("project-prompt")).show(ctx, |ui| {
            ui.set_max_width(480.);
            match &prompt {
                Prompt::Save(_) => {
                    ui.heading(format!("Save changes to {}?", self.project_name()));
                    ui.label("Your changes will be lost if you don’t save them.");
                    ui.horizontal(|ui| {
                        confirm = ui.button("Don't Save").clicked();
                        cancel = ui.button("Cancel").clicked();
                        save = ui.button("Save").clicked();
                    });
                }
                Prompt::Revert => {
                    ui.heading(format!("Revert {} to the saved version?", self.project_name()));
                    ui.label("All changes since the last save will be lost.");
                    ui.horizontal(|ui| {
                        cancel = ui.button("Cancel").clicked();
                        confirm = ui.button("Revert").clicked();
                    });
                }
                Prompt::Batch => {
                    ui.heading("A batch is running");
                    ui.label("Completed outputs are kept. Cancelling waits for in-flight work to finish safely before quitting.");
                    ui.horizontal(|ui| {
                        cancel = ui.button("Keep running").clicked();
                        confirm = ui.button("Cancel batch and quit").clicked();
                    });
                }
                Prompt::Error(message) => {
                    ui.heading("Project");
                    ui.label(message);
                    cancel = ui.button("OK").clicked();
                }
                Prompt::None => {}
            }
        });
        if cancel || response.should_close() {
            return;
        }
        match prompt {
            Prompt::Save(action) if save => self.save_project(ctx, false, Some(action)),
            Prompt::Save(action) if confirm => self.proceed(ctx, action),
            Prompt::Revert if confirm => {
                if let Some(path) = self.project_path.clone() {
                    self.proceed(ctx, ProjectAction::Open(path));
                }
            }
            Prompt::Batch if confirm => {
                self.cancel_batch();
                self.begin_quit();
            }
            _ => self.project.prompt = prompt,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::App;

    #[derive(Default)]
    struct Storage(HashMap<String, String>);
    impl eframe::Storage for Storage {
        fn get_string(&self, key: &str) -> Option<String> {
            self.0.get(key).cloned()
        }
        fn set_string(&mut self, key: &str, value: String) {
            self.0.insert(key.into(), value);
        }
        fn flush(&mut self) {}
    }

    #[test]
    fn preferences_and_exit_never_write_or_reopen_a_project() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("job.vkraw");
        let mut cc = eframe::CreationContext::_new_kittest(egui::Context::default());
        let mut app = VKrawApp::new(&cc, vec![], Startup::default());
        app.set_detect_sequences(false);
        app.viewer.lock().unwrap().state.display.exposure = 2.;
        assert!(!app.modified());
        app.settings.parallel = 3;
        app.start_write(path.clone(), None);
        app.finish_write();
        assert!(!app.modified());
        let bytes = std::fs::read(&path).unwrap();
        app.settings.parallel = 7;
        let mut storage = Storage::default();
        app.save(&mut storage);
        app.on_exit();
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        cc.storage = Some(&storage);
        let fresh = VKrawApp::new(&cc, vec![], Startup::default());
        assert_eq!(fresh.recent_projects, std::slice::from_ref(&path));
        assert!(!fresh.queue.detect_sequences());
        assert_eq!(fresh.viewer.lock().unwrap().state.display.exposure, 2.);
        assert!(fresh.project_path.is_none() && !fresh.modified());
        let opened = VKrawApp::new(&cc, vec![path.clone()], Startup::default());
        assert_eq!(opened.project_path, Some(path));
        assert_eq!(opened.settings.parallel, 3);
        assert!(!opened.modified());
    }

    #[test]
    fn repeated_window_close_requests_cannot_bypass_the_save_prompt() {
        let ctx = egui::Context::default();
        let cc = eframe::CreationContext::_new_kittest(ctx.clone());
        let mut app = VKrawApp::new(&cc, vec![], Startup::default());
        app.output_directory = Some("renders".into());
        for _ in 0..2 {
            let mut input = egui::RawInput::default();
            input
                .viewports
                .get_mut(&egui::ViewportId::ROOT)
                .unwrap()
                .events
                .push(egui::ViewportEvent::Close);
            let out = ctx.run(input, |ctx| app.update_project(ctx));
            let root = &out.viewport_output[&egui::ViewportId::ROOT];
            assert!(root.commands.contains(&egui::ViewportCommand::CancelClose));
            assert!(!app.project.quitting);
            assert!(matches!(
                app.project.prompt,
                Prompt::Save(ProjectAction::Quit)
            ));
        }
    }

    #[test]
    fn a_pending_quit_rechecks_edits_after_the_saved_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("first.vkraw");
        let cc = eframe::CreationContext::_new_kittest(egui::Context::default());
        let mut app = VKrawApp::new(&cc, vec![], Startup::default());
        app.settings.parallel = 2;
        app.start_write(path.clone(), Some(ProjectAction::Quit));
        assert!(app.project_path.is_none());
        app.settings.parallel = 4;
        let next = app.finish_write().unwrap();
        app.project_action(&cc.egui_ctx, next);
        assert!(matches!(
            app.project.prompt,
            Prompt::Save(ProjectAction::Quit)
        ));
        assert!(app.modified() && !app.project.quitting);
        let text = std::fs::read_to_string(path).unwrap();
        assert_eq!(
            persist::parse_session(&text, &app.registries)
                .unwrap()
                .value
                .settings
                .parallel,
            2
        );
    }
}
