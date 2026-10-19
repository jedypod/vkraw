//! The single viewer's state, independent of any toolkit: which frame it
//! targets, which preview request is current, and what may be shown.
//!
//! Only the most recently requested revision is accepted, so a slow older
//! result can never replace a newer one. A frame change drops the previous
//! frame's image at once; until the new frame's pixels arrive a placeholder
//! names the new frame. A same-frame settings change keeps the last good
//! image, marked as showing previous settings, until the current one arrives.
use crate::{
    coordinator::{PreviewEvent, PreviewImage, PreviewRequest},
    display::Display,
    queue::FrameId,
    settings::Effective,
};
use std::{path::PathBuf, sync::Arc};
use vkraw_core::scheduling::Stage;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewTarget {
    pub frame: FrameId,
    pub name: String,
    pub path: PathBuf,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Requested {
    revision: u64,
    frame: FrameId,
    processing_key: u64,
}
/// What the viewer presents now.
#[derive(Clone, Debug, PartialEq)]
pub enum Presentation {
    /// No RAW frame targeted.
    Empty,
    /// The target's first pixels are being developed.
    Loading { name: String, stage: Option<Stage> },
    /// The target could not be developed and no image of it is held.
    Error { name: String, message: String },
    Image {
        /// Developed with the current settings.
        current: bool,
        /// A newer request for this frame is pending or developing.
        updating: bool,
        /// The latest request for this frame failed; the image is older.
        error: Option<String>,
        stage: Option<Stage>,
    },
}
#[derive(Default)]
pub struct ViewerState {
    pub open: bool,
    pub display: Display,
    target: Option<ViewTarget>,
    next_revision: u64,
    requested: Option<Requested>,
    image: Option<Arc<PreviewImage>>,
    error: Option<(u64, String)>,
    stage: Option<(u64, Stage, bool)>,
}
impl ViewerState {
    pub fn target(&self) -> Option<&ViewTarget> {
        self.target.as_ref()
    }
    pub fn image(&self) -> Option<&Arc<PreviewImage>> {
        self.image.as_ref()
    }
    /// Target `frame`. Returns true when it changed; the old frame's image is
    /// released immediately and display controls are kept.
    pub fn set_target(&mut self, target: Option<ViewTarget>) -> bool {
        if self.target.as_ref().map(|t| t.frame) == target.as_ref().map(|t| t.frame) {
            if let (Some(current), Some(new)) = (&mut self.target, target) {
                *current = new;
            }
            return false;
        }
        self.target = target;
        self.image = None;
        self.error = None;
        self.stage = None;
        self.requested = None;
        true
    }
    /// Whether the current settings need a new request for the target.
    pub fn needs_request(&self, processing_key: u64) -> bool {
        let Some(target) = &self.target else {
            return false;
        };
        self.open
            && self
                .requested
                .is_none_or(|r| r.frame != target.frame || r.processing_key != processing_key)
    }
    /// A request for the target with a new revision.
    pub fn request(&mut self, effective: &Effective) -> Option<PreviewRequest> {
        let target = self.target.clone()?;
        self.next_revision += 1;
        let revision = self.next_revision;
        self.requested = Some(Requested {
            revision,
            frame: target.frame,
            processing_key: effective.processing_key(),
        });
        self.error = None;
        Some(PreviewRequest {
            frame: target.frame,
            path: target.path,
            revision,
            effective: effective.clone(),
        })
    }
    fn latest(&self, revision: u64, frame: FrameId) -> bool {
        self.requested
            .is_some_and(|r| r.revision == revision && r.frame == frame)
    }
    /// Apply a worker event; stale or foreign results are ignored. Returns
    /// true when a new image was accepted.
    pub fn apply(&mut self, event: PreviewEvent) -> bool {
        match event {
            PreviewEvent::Stage {
                revision,
                frame,
                stage,
                batch_active,
            } if self.latest(revision, frame) => {
                self.stage = Some((revision, stage, batch_active));
            }
            PreviewEvent::Ready(image) if self.latest(image.revision, image.frame) => {
                self.image = Some(image);
                self.stage = None;
                self.error = None;
                return true;
            }
            PreviewEvent::Failed {
                revision,
                frame,
                message,
                ..
            } if self.latest(revision, frame) => {
                self.stage = None;
                self.error = Some((revision, message));
            }
            _ => {}
        }
        false
    }
    /// The developing stage, and whether a batch is running.
    pub fn stage(&self) -> Option<(Stage, bool)> {
        self.stage.map(|(_, s, b)| (s, b))
    }
    pub fn presentation(&self, processing_key: Option<u64>) -> Presentation {
        let Some(target) = &self.target else {
            return Presentation::Empty;
        };
        let stage = self.stage();
        match &self.image {
            Some(image) if image.frame == target.frame => {
                let current = processing_key == Some(image.processing_key);
                let updating = self.requested.is_some_and(|r| r.revision != image.revision)
                    && self.error.is_none();
                Presentation::Image {
                    current,
                    updating,
                    error: self.error.as_ref().map(|(_, m)| m.clone()),
                    stage: stage.map(|(s, _)| s),
                }
            }
            _ => match &self.error {
                Some((_, message)) => Presentation::Error {
                    name: target.name.clone(),
                    message: message.clone(),
                },
                None => Presentation::Loading {
                    name: target.name.clone(),
                    stage: stage.map(|(s, _)| s),
                },
            },
        }
    }
    /// Close: release the image; keep the target and display controls.
    pub fn close(&mut self) {
        self.open = false;
        self.image = None;
        self.requested = None;
        self.stage = None;
        self.error = None;
    }
}
