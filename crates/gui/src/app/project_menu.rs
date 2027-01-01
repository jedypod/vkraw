use super::{FILE_EXTENSION, ProjectAction, Request, VKrawApp};
use eframe::egui::{self, Event, Key, KeyboardShortcut, Modifiers};

#[derive(Clone, Copy)]
pub(super) enum ProjectCommand {
    New,
    Open,
    Save,
    SaveAs,
    Quit,
}

impl ProjectCommand {
    const SHORTCUTS: [Self; 5] = [Self::SaveAs, Self::Save, Self::New, Self::Open, Self::Quit];

    fn shortcut(self) -> KeyboardShortcut {
        let (modifiers, key) = match self {
            Self::New => (Modifiers::COMMAND, Key::N),
            Self::Open => (Modifiers::COMMAND, Key::O),
            Self::Save => (Modifiers::COMMAND, Key::S),
            Self::SaveAs => (Modifiers::COMMAND | Modifiers::SHIFT, Key::S),
            Self::Quit => (Modifiers::COMMAND, Key::Q),
        };
        KeyboardShortcut::new(modifiers, key)
    }

    pub(super) fn take_shortcut(ctx: &egui::Context) -> Option<Self> {
        ctx.input_mut(|input| {
            let mut command = None;
            input.events.retain(|event| {
                let Event::Key {
                    key,
                    pressed: true,
                    modifiers,
                    repeat,
                    ..
                } = event
                else {
                    return true;
                };
                for candidate in Self::SHORTCUTS {
                    let shortcut = candidate.shortcut();
                    if *key == shortcut.logical_key && modifiers.matches_exact(shortcut.modifiers) {
                        if !repeat {
                            command.get_or_insert(candidate);
                        }
                        return false;
                    }
                }
                true
            });
            command
        })
    }

    pub(super) fn invoke(self, app: &mut VKrawApp, ctx: &egui::Context) {
        if app.project_busy() || app.dialogs.is_open() {
            return;
        }
        let action = match self {
            Self::New => ProjectAction::New,
            Self::Open => {
                app.dialogs
                    .open(ctx, Request::OpenSession, app.project_directory(), None);
                return;
            }
            Self::Save => ProjectAction::Save,
            Self::SaveAs => ProjectAction::SaveAs,
            Self::Quit => ProjectAction::Quit,
        };
        app.project_action(ctx, action);
    }

    fn button(self, ui: &mut egui::Ui, label: &str) -> egui::Response {
        ui.add(egui::Button::new(label).shortcut_text(ui.ctx().format_shortcut(&self.shortcut())))
    }
}

impl VKrawApp {
    pub(super) fn project_shortcuts(&mut self, ctx: &egui::Context) {
        if let Some(command) = ProjectCommand::take_shortcut(ctx) {
            command.invoke(self, ctx);
        }
    }

    pub(super) fn file_menu(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        ui.menu_button("File", |ui| {
            ui.add_enabled_ui(!self.project_busy() && !self.dialogs.is_open(), |ui| {
                for (command, label) in [
                    (ProjectCommand::New, "New Project"),
                    (ProjectCommand::Open, "Open Project…"),
                ] {
                    if command.button(ui, label).clicked() {
                        command.invoke(self, &ctx);
                        ui.close();
                    }
                }
                let mut recent = None;
                ui.add_enabled_ui(!self.recent_projects.is_empty(), |ui| {
                    ui.menu_button("Open Recent", |ui| {
                        ui.set_max_width(480.);
                        for path in &self.recent_projects {
                            let label = path.display().to_string();
                            if ui
                                .add(egui::Button::new(&label).truncate())
                                .on_hover_text(label)
                                .clicked()
                            {
                                recent = Some(path.clone());
                                ui.close();
                            }
                        }
                    });
                });
                if let Some(path) = recent {
                    self.project_action(&ctx, ProjectAction::Open(path));
                    ui.close();
                }
                ui.separator();
                for (command, label) in [
                    (ProjectCommand::Save, "Save Project"),
                    (ProjectCommand::SaveAs, "Save Project As…"),
                ] {
                    if command.button(ui, label).clicked() {
                        command.invoke(self, &ctx);
                        ui.close();
                    }
                }
                if ui
                    .add_enabled(
                        self.project_path.is_some(),
                        egui::Button::new("Revert Project…"),
                    )
                    .clicked()
                {
                    self.project_action(&ctx, ProjectAction::Revert);
                    ui.close();
                }
                ui.separator();
                if ui.button("Load processing preset…").clicked() {
                    self.dialogs.open(&ctx, Request::LoadPreset, None, None);
                    ui.close();
                }
                if ui.button("Save processing preset…").clicked() {
                    self.dialogs.open(
                        &ctx,
                        Request::SavePreset,
                        None,
                        Some(format!("preset.{FILE_EXTENSION}")),
                    );
                    ui.close();
                }
                ui.separator();
                if ProjectCommand::Quit.button(ui, "Quit").clicked() {
                    ProjectCommand::Quit.invoke(self, &ctx);
                    ui.close();
                }
            });
        });
    }
}
