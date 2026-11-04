//! What a frame's processing ran: each step, where it ran and how long it
//! took. The trace travels with the frame, never with a shared backend:
//! frames overlap on the GPU.
use std::time::Duration;

/// Where a step ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ran {
    /// The whole frame on the GPU.
    Gpu,
    /// The GPU, one tile at a time.
    GpuTiles,
    Cpu,
    /// Taken from a cached frame; the time is what it took when computed.
    Cached,
}
impl Ran {
    pub fn label(self) -> &'static str {
        match self {
            Self::Gpu => "GPU",
            Self::GpuTiles => "GPU tiles",
            Self::Cpu => "CPU",
            Self::Cached => "cached",
        }
    }
}

/// One processing step of a frame. A step that did not run is absent.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// Short and user-facing, such as "demosaic".
    pub name: &'static str,
    pub ran: Ran,
    /// Wall time.
    pub time: Duration,
    /// Why the step ran where it did, when that is not the plain choice.
    pub note: Option<String>,
}

/// A frame's steps in the order they ran.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trace {
    pub steps: Vec<Step>,
}
impl Trace {
    /// Record `name`, which ran as `route` says for `time`.
    pub fn push(&mut self, name: &'static str, route: Route, time: Duration) {
        self.steps.push(Step {
            name,
            ran: route.ran,
            time,
            note: route.note,
        });
    }
    /// Record a step that ran on the CPU, which has no other route.
    pub fn cpu(&mut self, name: &'static str, time: Duration) {
        self.push(name, Route::default(), time);
    }
    /// Mark every step so far as taken from a cache.
    pub fn cache(&mut self) {
        for step in &mut self.steps {
            step.ran = Ran::Cached;
        }
    }
    /// Wall time of the steps that ran for this frame, without cached ones.
    pub fn time(&self) -> Duration {
        self.steps
            .iter()
            .filter(|s| s.ran != Ran::Cached)
            .map(|s| s.time)
            .sum()
    }
    pub fn step(&self, name: &str) -> Option<&Step> {
        self.steps.iter().find(|s| s.name == name)
    }
}

/// Where a backend call ran, reported by the backend through an out
/// parameter: the call site starts from [`Route::default`], the CPU, and a
/// backend that runs the work on its GPU, or falls back from it, says so.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Route {
    pub ran: Ran,
    /// The fallback's reason, or how the GPU had to run it.
    pub note: Option<String>,
}
impl Default for Route {
    fn default() -> Self {
        Self {
            ran: Ran::Cpu,
            note: None,
        }
    }
}
impl Route {
    pub fn gpu() -> Self {
        Self {
            ran: Ran::Gpu,
            note: None,
        }
    }
    /// One step from two of its parts: on the CPU if either part was, else
    /// in GPU tiles if either part was. The first note is kept.
    pub fn join(self, other: Route) -> Route {
        let rank = |ran| match ran {
            Ran::Gpu => 0,
            Ran::GpuTiles => 1,
            Ran::Cpu | Ran::Cached => 2,
        };
        Route {
            ran: if rank(other.ran) > rank(self.ran) {
                other.ran
            } else {
                self.ran
            },
            note: self.note.or(other.note),
        }
    }
    /// This route, taken after `declined` passed the work on: the earlier
    /// note, which says why, comes first.
    pub fn after(self, declined: Route) -> Route {
        Route {
            ran: self.ran,
            note: declined.note.or(self.note),
        }
    }
    /// This route for a frame that ran as tiles: a GPU route becomes
    /// [`Ran::GpuTiles`].
    pub fn tiled(mut self) -> Route {
        if self.ran == Ran::Gpu {
            self.ran = Ran::GpuTiles;
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cpu_part_makes_the_step_cpu_and_tiles_stay_tiles() {
        let note = |ran, note: &str| Route {
            ran,
            note: Some(note.into()),
        };
        assert_eq!(Route::gpu().join(Route::gpu()), Route::gpu());
        assert_eq!(
            Route::gpu().join(note(Ran::Cpu, "declined")),
            note(Ran::Cpu, "declined")
        );
        assert_eq!(
            note(Ran::GpuTiles, "first").join(note(Ran::Gpu, "second")),
            note(Ran::GpuTiles, "first")
        );
        assert_eq!(Route::gpu().tiled().ran, Ran::GpuTiles);
        assert_eq!(
            note(Ran::Cpu, "later").after(note(Ran::Cpu, "first")),
            note(Ran::Cpu, "first")
        );
        assert_eq!(Route::default().tiled().ran, Ran::Cpu);
    }

    #[test]
    fn cached_steps_keep_their_time_but_leave_the_sum() {
        let mut trace = Trace::default();
        trace.cpu("decode", Duration::from_millis(5));
        trace.cache();
        trace.push("demosaic", Route::gpu(), Duration::from_millis(3));
        assert_eq!(trace.steps[0].ran, Ran::Cached);
        assert_eq!(trace.steps[0].time, Duration::from_millis(5));
        assert_eq!(trace.time(), Duration::from_millis(3));
    }
}
