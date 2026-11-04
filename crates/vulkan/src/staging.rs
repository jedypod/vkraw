//! Whole planes reach the GPU through a staging block that the uploading
//! operation leases: mapped for writing, filled by a parallel chunked copy,
//! unmapped and copied on the GPU. `queue.write_buffer` allocates a fresh
//! staging buffer for every call and fills it on one thread, which costs
//! about six times as much for a 24 MP plane (`examples/bus.rs`). Small
//! uniforms keep `write_buffer`.
use anyhow::{Context, Result, ensure};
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

/// A staging buffer and the submission of the copies it last fed, if this
/// holder submitted any: a reused block waits for exactly that.
pub(crate) struct Block {
    buffer: wgpu::Buffer,
    copy: Option<wgpu::SubmissionIndex>,
}
impl Block {
    /// A block taken from a lease. The lease that held it before returned
    /// after its last submission, so no copy of it is pending.
    pub fn new(buffer: wgpu::Buffer) -> Self {
        Self { buffer, copy: None }
    }
}

/// The staging bytes `writes` take. Copies need their lengths and offsets
/// aligned, which a misaligned slice would otherwise fail inside wgpu.
pub(crate) fn staged_bytes(writes: &[Write<'_>]) -> Result<u64> {
    let align = wgpu::COPY_BUFFER_ALIGNMENT;
    writes.iter().try_fold(0, |at, write| {
        let bytes = write.data.len() as u64;
        ensure!(
            bytes.is_multiple_of(align) && write.offset.is_multiple_of(align),
            "GPU upload of {bytes} bytes at offset {} is not aligned to {align} bytes",
            write.offset
        );
        Ok(at + bytes)
    })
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
    ///
    /// An error leaves the block mapped or its map pending. None is a
    /// [`crate::FrameError`], so [`crate::keeps_buffers`] drops the lease
    /// that holds the block instead of returning it to the free list.
    pub(crate) fn upload(&self, staging: &mut Block, writes: &[Write<'_>]) -> Result<()> {
        let total = staged_bytes(writes)?;
        ensure!(
            total <= staging.buffer.size(),
            "GPU upload of {total} bytes exceeds its {}-byte staging block",
            staging.buffer.size()
        );
        if total == 0 {
            return Ok(());
        }
        let slice = staging.buffer.slice(..total);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Write, move |result| {
            let _ = tx.send(result);
        });
        // An idle block maps in this poll, or in another thread's poll that
        // took it first and is about to call back. A block still copying
        // waits for its own copy's submission, not for later frames' work.
        self.device.poll(wgpu::PollType::Poll)?;
        let mapped = match rx.try_recv() {
            Ok(mapped) => mapped,
            Err(_) => {
                if let Some(copy) = staging.copy.take() {
                    self.device.poll(wgpu::PollType::Wait {
                        submission_index: Some(copy),
                        timeout: Some(Duration::from_secs(60)),
                    })?;
                }
                rx.recv_timeout(Duration::from_secs(1))
                    .context("GPU staging map timeout")?
            }
        };
        mapped?;
        {
            let mut view = slice.get_mapped_range_mut();
            let view: &mut [u8] = &mut view;
            self.host(|| {
                let mut rest = view;
                for write in writes {
                    let (head, tail) = std::mem::take(&mut rest).split_at_mut(write.data.len());
                    fill(head, write.data);
                    rest = tail;
                }
            });
        }
        staging.buffer.unmap();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("staged upload"),
            });
        let mut at = 0;
        for write in writes.iter().filter(|write| !write.data.is_empty()) {
            let bytes = write.data.len() as u64;
            encoder.copy_buffer_to_buffer(&staging.buffer, at, write.buffer, write.offset, bytes);
            at += bytes;
        }
        staging.copy = Some(self.queue.submit([encoder.finish()]));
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

    /// A misaligned write fails at the boundary, and as a GPU failure, so the
    /// lease holding the block is dropped rather than restored.
    #[test]
    fn misaligned_writes_are_rejected_before_the_gpu_sees_them() {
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
        let buffer = |usage| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 16,
                usage,
                mapped_at_creation: false,
            })
        };
        let destination = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let mut staging = Block::new(buffer(USAGE));
        for (offset, data) in [(0, &[1u8, 2, 3][..]), (2, &[1, 2, 3, 4][..])] {
            let write = Write {
                buffer: &destination,
                offset,
                data,
            };
            let result = gpu.upload(&mut staging, &[write]);
            let error = result.as_ref().unwrap_err().to_string();
            assert!(error.contains("not aligned"), "{error}");
            assert!(!crate::keeps_buffers(&result));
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
        let mut staging = Block::new(buffer(USAGE));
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
        gpu.upload(&mut staging, &written).unwrap();
        gpu.upload(&mut staging, &[write(&destination, half, &second)])
            .unwrap();
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(&destination, 0, &download, 0, half * 2);
        let submission = gpu.queue.submit([encoder.finish()]);
        let actual = gpu
            .read_axial_ca(
                &download,
                half * 2,
                submission,
                &mut crate::profile::Frame::new(&gpu, false, 0),
            )
            .unwrap();
        assert_eq!(actual, [first, second].concat());
    }
}
