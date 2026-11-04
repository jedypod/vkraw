//! Opt-in frame profiling. Normal processing allocates no timestamp resources.
use std::time::Instant;

pub(crate) const QUERY_CAPACITY: u32 = 2048;
/// Untracked profiling storage: the query set and driver-side allocations
/// (224 KiB).
const QUERY_SET_ALLOWANCE: usize = 7 * 32 * 1024;
/// Device bytes reserved for profiling: the resolve and readback buffers
/// (8 bytes per query each) and the query set allowance.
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

pub(crate) struct Frame {
    pub start: Instant,
    pub encode: Option<Instant>,
    pub encoded_allocation_ms: f64,
    pub profile: BenchmarkProfile,
    pub timestamps: Option<(wgpu::QuerySet, wgpu::Buffer, wgpu::Buffer)>,
    pub encoder_timestamps: bool,
}
impl Frame {
    pub fn new(device: &wgpu::Device) -> Self {
        let start = Instant::now();
        let encoder_timestamps = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
        let timestamps = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| {
                let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("benchmark timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: QUERY_CAPACITY,
                });
                let resolved = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("benchmark timestamp resolve"),
                    size: u64::from(QUERY_CAPACITY) * 8,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let readback = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("benchmark timestamp readback"),
                    size: u64::from(QUERY_CAPACITY) * 8,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                (queries, resolved, readback)
            });
        Self {
            start,
            encode: None,
            encoded_allocation_ms: 0.,
            profile: BenchmarkProfile::default(),
            timestamps,
            encoder_timestamps,
        }
    }
    pub fn stage(&mut self, encoder: &mut wgpu::CommandEncoder, name: String) -> Option<u32> {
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
        if let Some((queries, _, _)) = &self.timestamps {
            if self.encoder_timestamps {
                encoder.write_timestamp(queries, index);
            } else {
                // Basic timestamp queries only support compute-pass boundaries.
                let _pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("benchmark boundary"),
                    timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                        query_set: queries,
                        beginning_of_pass_write_index: Some(index),
                        end_of_pass_write_index: None,
                    }),
                });
            }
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
