//! What GPU calls measure. Timestamp queries are created only for a call
//! that asked for timing; every other call allocates no timing resources.
use std::time::Instant;

pub(crate) const QUERY_CAPACITY: u32 = 2048;
/// Untracked profiling storage: the query set and driver-side allocations
/// (224 KiB).
const QUERY_SET_ALLOWANCE: usize = 7 * 32 * 1024;
/// GPU bytes a timed demosaic adds to its lease: the resolve and readback
/// buffers (8 bytes per query each) and the query set allowance.
pub(crate) const RESERVED_BYTES: usize = QUERY_CAPACITY as usize * 16 + QUERY_SET_ALLOWANCE;

/// Stage names encode phase, filter, direction, iteration and color.
#[derive(Clone, Debug)]
pub struct StageTiming {
    pub name: String,
    pub gpu_ms: Option<f64>,
}

/// Host intervals are wall-clock milliseconds. Mapping/wait includes time
/// waiting for submission completion; it is not an additional GPU duration.
#[derive(Clone, Debug, Default)]
pub struct BenchmarkProfile {
    pub host_allocation_upload_ms: f64,
    /// Of that, staging and submitting the frame's whole-plane uploads.
    pub upload_ms: f64,
    pub upload_bytes: usize,
    /// Planes uploaded whole, and parked planes claimed instead.
    pub uploads: usize,
    pub claims: usize,
    /// Bytes of the parked planes claimed.
    pub claim_bytes: usize,
    /// Waiting for the GPU lock, in this call's own acquisitions.
    pub lock_wait_ms: f64,
    pub host_encode_submit_ms: f64,
    pub mapping_wait_ms: f64,
    pub host_copy_ms: f64,
    pub gpu_execution_ms: Option<f64>,
    pub gpu_copies_ms: Option<f64>,
    pub total_ms: f64,
    pub stages: Vec<StageTiming>,
    pub processed_pixels: usize,
    pub workspace_reused: bool,
    pub allocations: usize,
    pub reuses: usize,
    /// Bytes of the frame's own buffers.
    pub cached_bytes: usize,
    /// Bytes of the GPU arena's free blocks once the frame returned.
    pub free_bytes: usize,
    /// Bytes charged then to other operations' open leases.
    pub leased_bytes: usize,
    /// Each owner's last returned lease, by owner.
    pub leases: Vec<LeaseMark>,
}
/// What an owner's last returned lease declared and requested.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeaseMark {
    pub owner: &'static str,
    pub declared: u64,
    pub used: u64,
}

/// A timed call's timestamp queries and the buffers that read them back,
/// created only for a call that asked for timing.
pub(crate) struct Timestamps {
    queries: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// The readback buffer's map, once [`Self::map`] asked for it.
    mapped: Option<crate::Mapped>,
    /// Timestamps can be written anywhere in an encoder, not only at the
    /// boundaries of compute passes.
    pub inside_encoders: bool,
}
impl Timestamps {
    /// `count` queries, or None when the GPU has no timestamp queries.
    pub fn new(backend: &crate::VulkanBackend, count: u32) -> Option<Self> {
        let device = &backend.device;
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        #[cfg(test)]
        backend
            .hooks
            .query_sets
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let bytes = u64::from(count) * 8;
        Some(Self {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("GPU timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count,
            }),
            resolved: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GPU timestamp resolve"),
                size: bytes,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GPU timestamp readback"),
                size: bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            mapped: None,
            inside_encoders: device
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
        })
    }
    /// Write timestamp `index` at this point of `encoder`.
    pub fn stamp(&self, encoder: &mut wgpu::CommandEncoder, index: u32) {
        if self.inside_encoders {
            encoder.write_timestamp(&self.queries, index);
        } else {
            // Basic timestamp queries only support compute-pass boundaries.
            let _pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("timestamp boundary"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &self.queries,
                    beginning_of_pass_write_index: Some(index),
                    end_of_pass_write_index: None,
                }),
            });
        }
    }
    /// Timestamps `begin` and `begin + 1` at the start and the end of a
    /// compute pass.
    pub fn pass(&self, begin: u32) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(begin),
            end_of_pass_write_index: Some(begin + 1),
        }
    }
    /// Resolve the first `count` timestamps into the readback buffer, after
    /// every pass `encoder` records before.
    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder, count: u32) {
        encoder.resolve_query_set(&self.queries, 0..count, &self.resolved, 0);
        encoder.copy_buffer_to_buffer(&self.resolved, 0, &self.readback, 0, u64::from(count) * 8);
    }
    /// Map the readback buffer, once the submission that resolved it is done.
    pub fn map(&mut self) {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        self.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        self.mapped = Some(rx);
    }
    /// The timestamps, once the map [`Self::map`] asked for completes, after
    /// the submission that resolved them; unmaps the readback buffer. A
    /// failed or late map is the timing's alone, never the call's: it warns
    /// and returns None, and the call's results stand.
    pub fn read(&mut self, backend: &crate::VulkanBackend) -> Option<Ticks> {
        self.try_read(backend)
            .inspect_err(|error| eprintln!("warning: GPU timing lost ({error:#})"))
            .ok()
    }
    fn try_read(&mut self, backend: &crate::VulkanBackend) -> anyhow::Result<Ticks> {
        use anyhow::Context;
        let mapped = self
            .mapped
            .take()
            .context("GPU timestamps were not mapped")?;
        #[cfg(test)]
        if backend
            .hooks
            .timestamps_fail
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            anyhow::bail!("injected timestamp failure");
        }
        mapped
            .recv_timeout(std::time::Duration::from_secs(1))
            .context("GPU timestamp map timeout")??;
        let queue = &backend.queue;
        let mapped = self.readback.slice(..).get_mapped_range();
        let ticks = bytemuck::cast_slice::<u8, u64>(&mapped).to_vec();
        drop(mapped);
        self.readback.unmap();
        Ok(Ticks {
            ticks,
            ms_per_tick: f64::from(queue.get_timestamp_period()) / 1e6,
        })
    }
}
/// Timestamps read back.
pub(crate) struct Ticks {
    ticks: Vec<u64>,
    ms_per_tick: f64,
}
impl Ticks {
    /// Milliseconds from timestamp `begin` to `end`.
    pub fn span(&self, begin: usize, end: usize) -> f64 {
        self.ticks[end].wrapping_sub(self.ticks[begin]) as f64 * self.ms_per_tick
    }
}

/// What one GPU call measured. Each call has its own, created when it takes
/// the GPU lock: the wall-clock times and byte counts always, the GPU's
/// timestamps and the benchmark's detail only when the call asked for
/// timing. It never outlives the call or passes to another.
pub(crate) struct Frame {
    pub start: Instant,
    /// Whether the call asked for timing.
    pub timing: bool,
    pub encode: Option<Instant>,
    pub encoded_allocation_ms: f64,
    pub profile: BenchmarkProfile,
    pub timestamps: Option<Timestamps>,
}
impl Frame {
    /// A call's record, with `queries` timestamps when it asked for timing.
    pub fn new(backend: &crate::VulkanBackend, timing: bool, queries: u32) -> Self {
        Self {
            start: Instant::now(),
            timing,
            encode: None,
            encoded_allocation_ms: 0.,
            profile: BenchmarkProfile::default(),
            timestamps: timing.then(|| Timestamps::new(backend, queries)).flatten(),
        }
    }
    pub fn stage(&mut self, encoder: &mut wgpu::CommandEncoder, name: String) -> Option<u32> {
        self.timestamps.as_ref()?;
        let start = 4 + self.profile.stages.len() as u32 * 2;
        if start + 1 >= QUERY_CAPACITY {
            return None;
        }
        self.profile.stages.push(StageTiming { name, gpu_ms: None });
        self.stamp(encoder, start);
        Some(start + 1)
    }
    pub fn query_count(&self) -> u32 {
        4 + self.profile.stages.len() as u32 * 2
    }
    pub fn stamp(&self, encoder: &mut wgpu::CommandEncoder, index: u32) {
        if let Some(timestamps) = &self.timestamps {
            timestamps.stamp(encoder, index);
        }
    }
    /// Add a wait for the GPU lock.
    pub fn lock_wait(&mut self, wait: std::time::Duration) {
        self.profile.lock_wait_ms += wait.as_secs_f64() * 1000.;
    }
    /// Add a staged upload of `bytes` that took from `start` until now.
    pub fn uploaded(&mut self, start: Instant, bytes: usize) {
        self.profile.upload_ms += start.elapsed().as_secs_f64() * 1000.;
        self.profile.upload_bytes += bytes;
        self.profile.uploads += 1;
    }
    /// What the trace shows of the call.
    pub fn detail(&self) -> vkraw_core::trace::GpuDetail {
        let time = |ms: f64| std::time::Duration::from_secs_f64(ms.max(0.) / 1000.);
        let profile = &self.profile;
        vkraw_core::trace::GpuDetail {
            uploaded: profile.upload_bytes as u64,
            upload: time(profile.upload_ms),
            claimed: profile.claim_bytes as u64,
            wait: time(profile.mapping_wait_ms),
            copy: time(profile.host_copy_ms),
            lock_wait: time(profile.lock_wait_ms),
            execution: profile.gpu_execution_ms.map(time),
        }
    }
}

/// Time spent waiting for and holding the GPU lock by one holder, summed
/// since the backend was created: what an operation costs the others.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LockStat {
    pub holder: &'static str,
    pub acquisitions: u64,
    pub wait: std::time::Duration,
    pub longest_wait: std::time::Duration,
    pub held: std::time::Duration,
    pub longest_hold: std::time::Duration,
}
impl LockStat {
    pub(crate) fn record(&mut self, wait: std::time::Duration, held: std::time::Duration) {
        self.acquisitions += 1;
        self.wait += wait;
        self.longest_wait = self.longest_wait.max(wait);
        self.held += held;
        self.longest_hold = self.longest_hold.max(held);
    }
}
