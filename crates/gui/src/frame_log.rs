//! `VKRAW_FRAME_LOG=1`: where the window's time goes, on stderr.
//!
//! The app sees only `update`. What follows it (tessellation, the paint
//! callbacks, the submission and the wait for a swapchain image) happens in
//! eframe, and a stall there looks like a slow app although `update` took a
//! few milliseconds. So each update notes when it began and ended and
//! whether it asked for another frame at once; the next one then knows how
//! long the window took to come back, and reports it when that was long.
//! An update that is itself slow is reported too.
//! Mark keys are followed until the frame that shows them has been handed
//! over, since they need two updates.
use eframe::egui;
use std::time::{Duration, Instant};

/// A frame that was due at once and came later than this is reported.
const LATE: Duration = Duration::from_millis(40);

struct Last {
    began: Instant,
    update: Duration,
    /// The update asked for the next frame without delay.
    due: bool,
}
pub struct FrameLog {
    start: Instant,
    began: Instant,
    last: Option<Last>,
    /// A mark key's name, when its update began, and the updates since.
    key: Option<(&'static str, Instant, u32)>,
}
impl FrameLog {
    /// None unless `VKRAW_FRAME_LOG` is set.
    pub fn from_env() -> Option<Self> {
        std::env::var_os("VKRAW_FRAME_LOG").map(|_| {
            let now = Instant::now();
            eprintln!(
                "frame log: updates over {LATE:?}, frames due at once that came later than that, \
                 and mark keys"
            );
            Self {
                start: now,
                began: now,
                last: None,
                key: None,
            }
        })
    }
    /// At the start of an update. `working` says what else the app is
    /// doing, for the report.
    pub fn begin(&mut self, ctx: &egui::Context, working: &str) {
        let now = Instant::now();
        self.began = now;
        let at = now.duration_since(self.start).as_secs_f64();
        if let Some(last) = &self.last {
            if last.update > LATE {
                eprintln!(
                    "{at:9.3} slow update: the last one took {:.0} ms",
                    last.update.as_secs_f64() * 1e3
                );
            }
            let away = now.duration_since(last.began).saturating_sub(last.update);
            if last.due && away > LATE {
                eprintln!(
                    "{at:9.3} late frame: update took {:.1} ms, then {:.0} ms outside update \
                     before this one began ({working})",
                    last.update.as_secs_f64() * 1e3,
                    away.as_secs_f64() * 1e3,
                );
            }
        }
        if let Some((name, pressed, updates)) = &mut self.key {
            *updates += 1;
            // The update after the key's draws the mark; when the one after
            // that begins, that frame has been painted and handed over.
            if *updates == 2 {
                eprintln!(
                    "{at:9.3} key {name}: its mark's frame was handed over {:.0} ms after the \
                     key's update began ({working})",
                    now.duration_since(*pressed).as_secs_f64() * 1e3
                );
                self.key = None;
            }
        }
        let pressed = ctx.input(|i| {
            [
                (egui::Key::I, "I"),
                (egui::Key::O, "O"),
                (egui::Key::Backslash, "\\"),
            ]
            .into_iter()
            .find(|(key, _)| i.key_pressed(*key))
        });
        if let Some((_, name)) = pressed {
            eprintln!("{at:9.3} key {name} reached update ({working})");
            self.key = Some((name, now, 0));
        }
    }
    /// At the end of an update.
    pub fn end(&mut self, ctx: &egui::Context) {
        self.last = Some(Last {
            began: self.began,
            update: self.began.elapsed(),
            due: ctx.has_requested_repaint(),
        });
        if self.key.is_some() {
            // Keep the frames coming until the key's report is out.
            ctx.request_repaint();
        }
    }
}
