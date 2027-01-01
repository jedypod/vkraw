//! Native file dialogs. On Linux and Windows they run on a helper thread so
//! the window keeps repainting; macOS requires its panels on the main thread.
use eframe::egui;
use std::{
    path::PathBuf,
    sync::mpsc::{Receiver, Sender, channel},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    AddFiles,
    AddFolders,
    OutputDirectory,
    SavePreset,
    LoadPreset,
    SaveSession,
    OpenSession,
    LoadLut,
}
pub struct Reply {
    pub request: Request,
    pub paths: Vec<PathBuf>,
}
pub struct Dialogs {
    tx: Sender<Reply>,
    rx: Receiver<Reply>,
    open: Option<Request>,
}
impl Dialogs {
    pub fn new() -> Self {
        let (tx, rx) = channel();
        Self { tx, rx, open: None }
    }
    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }
    #[cfg(test)]
    pub fn answer(&self, request: Request, paths: Vec<PathBuf>) {
        assert_eq!(self.open, Some(request));
        self.tx.send(Reply { request, paths }).unwrap();
    }
    pub fn poll(&mut self) -> Option<Reply> {
        let reply = self.rx.try_recv().ok()?;
        self.open = None;
        Some(reply)
    }
    pub fn open(
        &mut self,
        ctx: &egui::Context,
        request: Request,
        directory: Option<PathBuf>,
        file_name: Option<String>,
    ) {
        if self.open.is_some() {
            return;
        }
        self.open = Some(request);
        // The harness answers through the same channel without a native window.
        if cfg!(test) {
            return;
        }
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let run = move || {
            let mut dialog = rfd::FileDialog::new();
            if let Some(directory) = directory.filter(|d| d.is_dir()) {
                dialog = dialog.set_directory(directory);
            }
            if let Some(name) = file_name {
                dialog = dialog.set_file_name(name);
            }
            let raw: Vec<String> = vkraw_core::source::supported_extensions()
                .flat_map(|e| [e.to_uppercase(), e.to_lowercase()])
                .collect();
            let paths = match request {
                Request::AddFiles => dialog
                    .set_title("Add RAW files")
                    .add_filter("RAW images", &raw)
                    .add_filter("All files", &["*"])
                    .pick_files()
                    .unwrap_or_default(),
                Request::AddFolders => dialog
                    .set_title("Add folders (searched recursively)")
                    .pick_folders()
                    .unwrap_or_default(),
                Request::OutputDirectory => dialog
                    .set_title("Output folder")
                    .pick_folder()
                    .into_iter()
                    .collect(),
                Request::SavePreset => dialog
                    .set_title("Save processing preset")
                    .add_filter("vkraw preset", &[crate::app::FILE_EXTENSION])
                    .save_file()
                    .into_iter()
                    .collect(),
                Request::LoadPreset => dialog
                    .set_title("Load processing preset")
                    .add_filter("vkraw preset", &[crate::app::FILE_EXTENSION])
                    .pick_file()
                    .into_iter()
                    .collect(),
                Request::SaveSession => dialog
                    .set_title("Save Project As")
                    .add_filter("vkraw project", &[crate::app::FILE_EXTENSION])
                    .save_file()
                    .into_iter()
                    .collect(),
                Request::LoadLut => dialog
                    .set_title("Load a 3D LUT")
                    .add_filter("3D LUT", &["cube", "CUBE"])
                    .pick_file()
                    .into_iter()
                    .collect(),
                Request::OpenSession => dialog
                    .set_title("Open Project")
                    .add_filter("vkraw project", &[crate::app::FILE_EXTENSION])
                    .pick_file()
                    .into_iter()
                    .collect(),
            };
            let _ = tx.send(Reply { request, paths });
            ctx.request_repaint();
        };
        if cfg!(target_os = "macos") {
            run();
        } else {
            std::thread::Builder::new()
                .name("vkraw-dialog".into())
                .spawn(run)
                .expect("spawn dialog thread");
        }
    }
}
