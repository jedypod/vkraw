//! Opt-in frame profiling. Normal processing allocates no timestamp resources.
use std::time::Instant;

/// Host intervals are wall-clock milliseconds. Mapping/wait includes time
/// waiting for submission completion; it is not an additional GPU duration.
#[derive(Clone, Debug, Default)]
pub struct BenchmarkProfile {
    pub host_allocation_upload_ms: f64,
    pub host_encode_submit_ms: f64,
    pub mapping_wait_ms: f64,
    pub host_copy_ms: f64,
    pub gpu_execution_ms: Option<f64>,
    pub gpu_copies_ms: Option<f64>,
    pub total_ms: f64,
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
                    count: 4,
                });
                let resolved = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("benchmark timestamp resolve"),
                    size: 32,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let readback = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("benchmark timestamp readback"),
                    size: 32,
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
