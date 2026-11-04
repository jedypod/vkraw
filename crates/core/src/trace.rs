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
    /// What the GPU backend measured, for a step it ran.
    pub gpu: Option<GpuDetail>,
}

/// What a GPU backend measured of a step it ran: wall-clock times and byte
/// counts always, and the GPU's own execution time when the frame asked
/// for it ([`Route::timing`]). Parts of a step, such as tiles or solves,
/// add up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuDetail {
    /// Bytes uploaded to the GPU.
    pub uploaded: u64,
    /// Staging and submitting those uploads.
    pub upload: Duration,
    /// Bytes of a copy parked on the GPU, claimed instead of uploaded.
    pub claimed: u64,
    /// Waiting for the GPU to finish the work and its download.
    pub wait: Duration,
    /// Copying the results out of mapped memory.
    pub copy: Duration,
    /// Waiting for the GPU lock, for this step's own acquisitions.
    pub lock_wait: Duration,
    /// The GPU's execution time of the step's passes, when timed.
    pub execution: Option<Duration>,
}
/// Both parts of one step: sums, and an execution time if either part was
/// timed.
impl std::ops::Add for GpuDetail {
    type Output = GpuDetail;
    fn add(self, other: GpuDetail) -> GpuDetail {
        GpuDetail {
            uploaded: self.uploaded + other.uploaded,
            upload: self.upload + other.upload,
            claimed: self.claimed + other.claimed,
            wait: self.wait + other.wait,
            copy: self.copy + other.copy,
            lock_wait: self.lock_wait + other.lock_wait,
            execution: match (self.execution, other.execution) {
                (Some(a), Some(b)) => Some(a + b),
                (a, b) => a.or(b),
            },
        }
    }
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
            gpu: route.gpu,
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
/// parameter: the call site starts from [`Route::timed`] (or
/// [`Route::default`]), the CPU, and a backend that runs the work on its
/// GPU, or falls back from it, says so.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Route {
    pub ran: Ran,
    /// The fallback's reason, or how the GPU had to run it.
    pub note: Option<String>,
    /// The caller's request, read by the backend: time the GPU's execution
    /// of this call ([`GpuDetail::execution`]). Off by default; the frame's
    /// develop options set it ([`crate::develop::DevelopOptions::gpu_timing`]).
    pub timing: bool,
    /// What the GPU backend measured, when the GPU ran the call.
    pub gpu: Option<GpuDetail>,
}
impl Default for Route {
    fn default() -> Self {
        Self::timed(false)
    }
}
impl Route {
    /// A call's route, asking for GPU timing when `timing` is set.
    pub fn timed(timing: bool) -> Self {
        Self {
            ran: Ran::Cpu,
            note: None,
            timing,
            gpu: None,
        }
    }
    /// A route for part of this call's work, such as a tile or an attempt:
    /// the same request, nothing reported yet.
    pub fn part(&self) -> Self {
        Self::timed(self.timing)
    }
    /// The call ran on the GPU, which may have measured it in [`Self::gpu`].
    pub fn ran_on_gpu(&mut self) {
        self.ran = Ran::Gpu;
        self.note = None;
    }
    /// One step from two of its parts: on the CPU if either part was, else
    /// in GPU tiles if either part was. The first note is kept, and the GPU
    /// details add up.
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
            timing: self.timing || other.timing,
            gpu: match (self.gpu, other.gpu) {
                (Some(a), Some(b)) => Some(a + b),
                (a, b) => a.or(b),
            },
        }
    }
    /// This route, taken after `declined` passed the work on: the earlier
    /// note, which says why, comes first.
    pub fn after(self, declined: Route) -> Route {
        Route {
            note: declined.note.or(self.note),
            ..self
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

    fn gpu() -> Route {
        let mut route = Route::default();
        route.ran_on_gpu();
        route
    }

    #[test]
    fn a_cpu_part_makes_the_step_cpu_and_tiles_stay_tiles() {
        let note = |ran, note: &str| Route {
            ran,
            note: Some(note.into()),
            ..Route::default()
        };
        assert_eq!(gpu().join(gpu()), gpu());
        assert_eq!(
            gpu().join(note(Ran::Cpu, "declined")),
            note(Ran::Cpu, "declined")
        );
        assert_eq!(
            note(Ran::GpuTiles, "first").join(note(Ran::Gpu, "second")),
            note(Ran::GpuTiles, "first")
        );
        assert_eq!(gpu().tiled().ran, Ran::GpuTiles);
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
        trace.push("demosaic", gpu(), Duration::from_millis(3));
        assert_eq!(trace.steps[0].ran, Ran::Cached);
        assert_eq!(trace.steps[0].time, Duration::from_millis(5));
        assert_eq!(trace.time(), Duration::from_millis(3));
    }

    /// Parts of a step keep the request and add their details; an execution
    /// time is kept when only one part was timed.
    #[test]
    fn joined_parts_add_their_gpu_details() {
        let ms = Duration::from_millis;
        let part = |uploaded, execution| Route {
            gpu: Some(GpuDetail {
                uploaded,
                wait: ms(2),
                lock_wait: ms(1),
                execution,
                ..GpuDetail::default()
            }),
            ..gpu()
        };
        let timed = Route::timed(true);
        assert!(timed.part().timing && !Route::default().part().timing);
        let joined = part(10, Some(ms(4))).join(part(5, Some(ms(3))));
        let detail = joined.gpu.unwrap();
        assert_eq!(
            (
                detail.uploaded,
                detail.wait,
                detail.lock_wait,
                detail.execution
            ),
            (15, ms(4), ms(2), Some(ms(7)))
        );
        assert_eq!(
            part(1, None)
                .join(part(1, Some(ms(3))))
                .gpu
                .unwrap()
                .execution,
            Some(ms(3))
        );
        assert_eq!(gpu().join(part(1, None)).gpu.unwrap().uploaded, 1);
        let mut trace = Trace::default();
        trace.push("demosaic", joined, ms(9));
        assert_eq!(trace.steps[0].gpu, Some(detail));
    }
}
