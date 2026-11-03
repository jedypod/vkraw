//! Whole planes reach the GPU through a staging block that the uploading
//! operation leases: mapped for writing, filled by a parallel chunked copy,
//! unmapped and copied on the GPU. `queue.write_buffer` allocates a fresh
//! staging buffer for every call and fills it on one thread, which costs
//! about six times as much for a 24 MP plane (`examples/bus.rs`). Small
//! uniforms keep `write_buffer`.
use anyhow::{Context, Result};
use rayon::prelude::*;
use std::time::Duration;

/// The usage of staging blocks.
pub(crate) const USAGE: wgpu::BufferUsages =
    wgpu::BufferUsages::MAP_WRITE.union(wgpu::BufferUsages::COPY_SRC);

/// The bytes each task of the parallel fill copies.
const CHUNK_BYTES: usize = 1 << 20;

/// One upload: `data` at byte `offset` of `buffer`.
pub(crate) struct Write<'a> {
    pub buffer: &'a wgpu::Buffer,
    pub offset: u64,
    pub data: &'a [u8],
}

/// Copy `source` into the equally long `destination` in parallel chunks.
fn fill(destination: &mut [u8], source: &[u8]) {
    destination
        .par_chunks_mut(CHUNK_BYTES)
        .zip(source.par_chunks(CHUNK_BYTES))
        .for_each(|(destination, source)| destination.copy_from_slice(source));
}

impl super::VulkanBackend {
    /// Upload `writes` through `staging`, a block of at least their combined
    /// bytes: map it, fill it with each write in turn, unmap it and submit
    /// the copies, which every later submission follows. The block must
    /// stay leased until the copies complete; an operation's lease, restored
    /// only after its last submission, guarantees that.
    pub(crate) fn upload(&self, staging: &wgpu::Buffer, writes: &[Write<'_>]) -> Result<()> {
        let total: usize = writes.iter().map(|write| write.data.len()).sum();
        if total == 0 {
            return Ok(());
        }
        let slice = staging.slice(..total as u64);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Write, move |result| {
            let _ = tx.send(result);
        });
        // An idle block maps on the next poll. Waiting on the queue, which
        // may hold another frame's work, is only for a block still copying.
        self.device.poll(wgpu::PollType::Poll)?;
        let mapped = match rx.try_recv() {
            Ok(mapped) => mapped,
            Err(_) => {
                self.device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(Duration::from_secs(60)),
                })?;
                rx.recv_timeout(Duration::from_secs(1))
                    .context("GPU staging map timeout")?
            }
        };
        mapped?;
        {
            let mut view = slice.get_mapped_range_mut();
            let mut rest: &mut [u8] = &mut view;
            for write in writes {
                let (head, tail) = std::mem::take(&mut rest).split_at_mut(write.data.len());
                fill(head, write.data);
                rest = tail;
            }
        }
        staging.unmap();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("staged upload"),
            });
        let mut at = 0;
        for write in writes.iter().filter(|write| !write.data.is_empty()) {
            let bytes = write.data.len() as u64;
            encoder.copy_buffer_to_buffer(staging, at, write.buffer, write.offset, bytes);
            at += bytes;
        }
        self.queue.submit([encoder.finish()]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_copies_every_byte_across_chunk_boundaries() {
        for length in [0, 1, CHUNK_BYTES - 1, CHUNK_BYTES, CHUNK_BYTES * 3 + 17] {
            let source: Vec<u8> = (0..length).map(|i| (i * 31 % 251) as u8).collect();
            let mut destination = vec![0; length];
            fill(&mut destination, &source);
            assert_eq!(destination, source);
        }
    }

    /// Writes land at their offsets, empty ones are skipped, and a block
    /// reused while its last copy may still run waits for it.
    #[test]
    fn uploads_land_at_their_offsets_through_a_reused_block() {
        let gpu = match crate::VulkanBackend::new() {
            Ok(gpu) => gpu,
            Err(error) => {
                assert!(
                    std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
                    "{error:#}"
                );
                return;
            }
        };
        let samples = CHUNK_BYTES / 4 * 3 + 5;
        let buffer = |usage| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (samples * 8) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as U;
        let destination = buffer(U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let download = buffer(U::COPY_DST | U::MAP_READ);
        let staging = buffer(USAGE);
        let first: Vec<f32> = (0..samples).map(|i| i as f32).collect();
        let second: Vec<f32> = (0..samples).map(|i| -(i as f32)).collect();
        fn write<'a>(buffer: &'a wgpu::Buffer, offset: u64, data: &'a [f32]) -> Write<'a> {
            Write {
                buffer,
                offset,
                data: bytemuck::cast_slice(data),
            }
        }
        let half = (samples * 4) as u64;
        let written = [
            write(&destination, 0, &first),
            write(&destination, half, &[]),
        ];
        gpu.upload(&staging, &written).unwrap();
        gpu.upload(&staging, &[write(&destination, half, &second)])
            .unwrap();
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(&destination, 0, &download, 0, half * 2);
        let submission = gpu.queue.submit([encoder.finish()]);
        let actual = gpu.read_axial_ca(&download, half * 2, submission).unwrap();
        assert_eq!(actual, [first, second].concat());
    }
}
