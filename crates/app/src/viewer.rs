//! The single viewer's state, independent of any toolkit: which frame it
//! targets, which preview request is current, and what may be shown.
//!
//! Only the most recently requested revision is accepted, so a slow older
//! result can never replace a newer one. Navigation keeps the last completed
//! image while developing the new target; image_target identifies those
//! displayed pixels separately from the requested target. Clearing or closing
//! the viewer releases the image.
use crate::{
    coordinator::{PreviewEvent, PreviewImage, PreviewRequest},
    display::Display,
    live_color::Correction,
    queue::FrameId,
    settings::Effective,
};
use std::sync::Arc;
use vkraw_core::{scheduling::Stage, source::FrameSource};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewTarget {
    pub frame: FrameId,
    pub name: String,
    pub source: FrameSource,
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
        /// The requested frame, developed with the current settings.
        current: bool,
        /// A newer frame or settings request is pending or developing.
        updating: bool,
        /// The latest request failed; the displayed image is older.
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
    image_target: Option<ViewTarget>,
    error: Option<String>,
    /// The developing stage, and whether a batch is running.
    stage: Option<(Stage, bool)>,
    /// Requests time their GPU steps ([`PreviewRequest::gpu_timing`]).
    gpu_timing: bool,
}
impl ViewerState {
    pub fn target(&self) -> Option<&ViewTarget> {
        self.target.as_ref()
    }
    pub fn image(&self) -> Option<&Arc<PreviewImage>> {
        self.image.as_ref()
    }
    /// The source whose pixels are displayed, which may precede the target.
    pub fn image_target(&self) -> Option<&ViewTarget> {
        self.image_target.as_ref()
    }
    /// Target `frame`. Returns true when it changed. Keep the last completed
    /// image until its replacement arrives; None releases it immediately.
    pub fn set_target(&mut self, target: Option<ViewTarget>) -> bool {
        if self.target.as_ref().map(|t| t.frame) == target.as_ref().map(|t| t.frame) {
            if let (Some(current), Some(new)) = (&mut self.target, target) {
                *current = new;
            }
            return false;
        }
        self.target = target;
        if self.target.is_none() {
            self.image = None;
            self.image_target = None;
        }
        self.error = None;
        self.stage = None;
        self.requested = None;
        true
    }
    /// Time the target's GPU steps from now on; turning it on requests the
    /// target again, so its steps are timed.
    pub fn set_gpu_timing(&mut self, on: bool) {
        if on && !self.gpu_timing {
            self.requested = None;
        }
        self.gpu_timing = on;
    }
    pub fn gpu_timing(&self) -> bool {
        self.gpu_timing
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
            source: target.source,
            revision,
            effective: effective.clone(),
            neighbours: Vec::new(),
            presolve: None,
            gpu_timing: self.gpu_timing,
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
                self.stage = Some((stage, batch_active));
            }
            PreviewEvent::Ready(image) if self.latest(image.revision, image.frame) => {
                self.image = Some(image);
                self.image_target = self.target.clone();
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
                self.error = Some(message);
            }
            _ => {}
        }
        false
    }
    /// A revision no request has used, for images developed elsewhere (the
    /// playback lane), so every image's `(revision, frame)` stays unique.
    pub fn next_revision(&mut self) -> u64 {
        self.next_revision += 1;
        self.next_revision
    }
    /// Show `image` of `image_target` while the target moves on, as during a
    /// drag through a clip. The target is requested again afterwards, and no
    /// outstanding preview result replaces the image meanwhile.
    pub fn show_passing(&mut self, image: Arc<PreviewImage>, image_target: ViewTarget) {
        self.next_revision = self.next_revision.max(image.revision);
        self.requested = None;
        self.image = Some(image);
        self.image_target = Some(image_target);
        self.stage = None;
        self.error = None;
    }
    /// Restore an already completed preview for this target. Revisions remain
    /// monotonic, so outstanding worker results cannot replace it.
    pub fn restore_cached(&mut self, image: Arc<PreviewImage>, target: ViewTarget) {
        if self.target.as_ref() != Some(&target) {
            return;
        }
        self.next_revision = self.next_revision.max(image.revision);
        self.requested = Some(Requested {
            revision: image.revision,
            frame: image.frame,
            processing_key: image.processing_key,
        });
        self.image = Some(image);
        self.image_target = Some(target);
        self.stage = None;
        self.error = None;
    }
    /// The matrix showing the displayed image in `effective`'s colour while
    /// its develop runs. None once that develop arrives, or failed: the image
    /// is then shown as it was developed.
    pub fn correction(&self, effective: &Effective) -> Option<Correction> {
        let image = self.image.as_ref()?;
        let waiting = self.target.as_ref()?.frame == image.frame
            && image.processing_key != effective.processing_key()
            && self.error.is_none();
        waiting.then(|| image.correction(effective)).flatten()
    }
    /// How the displayed image maps into a preview LUT's shaper `gamut`.
    pub fn lut_gamut(
        &self,
        effective: Option<&Effective>,
        gamut: &vkraw_core::color::gamut::Gamut,
    ) -> crate::live_color::LutGamut {
        let Some(image) = self.image.as_ref() else {
            return crate::live_color::LutGamut::Identity;
        };
        let waiting = effective.is_some_and(|e| {
            self.target.as_ref().is_some_and(|t| t.frame == image.frame)
                && image.processing_key != e.processing_key()
                && self.error.is_none()
        });
        image.lut_gamut(effective, waiting, gamut)
    }
    /// The developing stage, and whether a batch is running.
    pub fn stage(&self) -> Option<(Stage, bool)> {
        self.stage
    }
    pub fn presentation(&self, processing_key: Option<u64>) -> Presentation {
        let Some(target) = &self.target else {
            return Presentation::Empty;
        };
        let stage = self.stage();
        match &self.image {
            Some(image) => {
                let same_frame = image.frame == target.frame;
                let current = same_frame && processing_key == Some(image.processing_key);
                let updating = (!same_frame
                    || self.requested.is_some_and(|r| r.revision != image.revision))
                    && self.error.is_none();
                Presentation::Image {
                    current,
                    updating,
                    error: self.error.clone(),
                    stage: stage.map(|(s, _)| s),
                }
            }
            _ => match &self.error {
                Some(message) => Presentation::Error {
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
        self.image_target = None;
        self.requested = None;
        self.stage = None;
        self.error = None;
    }
}
