//! ProRes RAW frames decoded and converted on the GPU by `proresraw_rs`:
//! its decode and Apple's raw conversion recorded into one submission, in
//! buffers taken through the arena, the three planes read back.
//!
//! The conversion runs in row bands through scratch of one band. The band
//! is the crate's default (the whole frame when its scratch fits the
//! binding limits), halved while the frame does not fit the GPU memory
//! limit, down to [`MIN_BAND_ROWS`]; a frame that does not fit then is
//! left to the host. Bands only shrink the conversion's scratch, so the
//! halving rarely matters: the planes and their readback are most of it.
use crate::arena::{Footprint, Request};
use anyhow::{Context, Result};
use proresraw_rs::{
    DemosaicParams, FrameHeader, Stage,
    gpu::{self, BufferRequest, DecodeBuffers, DevelopBuffers, GpuError, GpuPipelines},
};
use std::time::{Duration, Instant};
use vkraw_core::{backend::DecoderPlanes, trace::Route};

/// The owner of the operation's leases.
const OWNER: &str = "ProRes RAW develop";
/// The shortest band the memory limit halves to: 64-row bands cost the
/// conversion 10–15 % over whole frames on an RTX 3060, shorter ones more.
const MIN_BAND_ROWS: usize = 64;
/// Timestamps of a timed call: the start and the end of its work.
const QUERIES: u32 = 2;
/// Buffers of one frame: the decode's six, the conversion's seven and the
/// readback.
const BUFFERS: usize = 14;

/// Every buffer a frame with `header` in a packet of `packet_len` bytes
/// takes, converted in bands of `band_rows` rows, in the order of
/// [`DecodeBuffers`] and [`DevelopBuffers`] (without the samples again),
/// then the readback, which holds all three planes.
fn footprint(
    header: &FrameHeader,
    packet_len: usize,
    band_rows: usize,
    limits: &wgpu::Limits,
) -> Footprint<BUFFERS> {
    use wgpu::BufferUsages as U;
    let request = |r: BufferRequest| Request {
        label: r.label,
        bytes: r.bytes,
        usage: r.usage,
    };
    // With a usage added: the samples are cleared, the planes copied out.
    let with = |r: BufferRequest, usage| Request {
        usage: r.usage | usage,
        ..request(r)
    };
    let d = gpu::decode_footprint(header, packet_len);
    let v = gpu::develop_footprint(header, band_rows, limits);
    Footprint::new([
        request(d.params),
        request(d.packet),
        request(d.streams),
        request(d.coefs),
        request(d.skipped),
        with(d.samples, U::COPY_DST),
        request(v.params),
        request(v.lut),
        request(v.rb),
        request(v.gr),
        with(v.red, U::COPY_SRC),
        with(v.green, U::COPY_SRC),
        with(v.blue, U::COPY_SRC),
        Request {
            label: "ProRes RAW readback",
            bytes: 3 * v.red.bytes,
            usage: U::COPY_DST | U::MAP_READ,
        },
    ])
}

/// Whether every buffer of `footprint` fits the device's limits, as the
/// crate checks them when it records: a frame beyond them is the host's.
fn within_limits(footprint: &Footprint<BUFFERS>, packet_len: usize, limits: &wgpu::Limits) -> bool {
    let binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
    // The decoder addresses the packet in bits with 32-bit arithmetic.
    let packet = (packet_len as u64) < u64::from(u32::MAX / 8) - 16;
    packet
        && footprint.requests.iter().all(|request| {
            let limit = if request.usage.contains(wgpu::BufferUsages::STORAGE) {
                binding
            } else {
                limits.max_buffer_size
            };
            request.bytes <= limit
        })
}

/// A failure of the crate: a malformed frame is the frame's, which the
/// host then reports in its own words; anything else is the GPU's.
fn gpu_error(error: GpuError) -> anyhow::Error {
    match error {
        GpuError::Format(error) => crate::FrameError(format!("ProRes RAW frame: {error}")).into(),
        error => anyhow::Error::new(error).context("ProRes RAW on the GPU"),
    }
}

/// What a submitted frame still needs: its readback mapped, then copied.
struct Submitted {
    readback: wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
    mapped: crate::Mapped,
    plane: u64,
    skipped_tiles: usize,
}

impl super::VulkanBackend {
    /// The band height and footprint of a frame, or None when it is left to
    /// the host: beyond the device's limits, or not fitting the GPU memory
    /// limit even in [`MIN_BAND_ROWS`]-row bands. `band_rows` forces the
    /// band height.
    fn prores_raw_plan(
        &self,
        header: &FrameHeader,
        packet_len: usize,
        band_rows: Option<usize>,
    ) -> Option<(usize, Footprint<BUFFERS>)> {
        let limits = &self.limits;
        let limit = self
            .memory
            .limit(self.memory_policy, self.retained_bytes(), false);
        let mut rows = band_rows.unwrap_or_else(|| gpu::default_band_rows(header, limits));
        loop {
            let footprint = footprint(header, packet_len, rows, limits);
            if !within_limits(&footprint, packet_len, limits) {
                return None;
            }
            if usize::try_from(footprint.bytes).is_ok_and(|bytes| bytes <= limit) {
                return Some((rows, footprint));
            }
            let half = rows / 2 / 16 * 16;
            if band_rows.is_some() || half < MIN_BAND_ROWS {
                return None;
            }
            rows = half;
        }
    }

    /// [`vkraw_core::backend::ComputeBackend::try_develop_prores_raw`]: the
    /// planes, or None when [`Self::prores_raw_plan`] leaves the frame to
    /// the host. Its measures go in `route`'s GPU detail.
    pub(crate) fn gpu_develop_prores_raw(
        &self,
        packet: &[u8],
        header: &FrameHeader,
        stage: Stage,
        route: &mut Route,
    ) -> Result<Option<DecoderPlanes>> {
        self.develop_prores_raw(packet, header, stage, None, route)
    }

    /// [`Self::gpu_develop_prores_raw`], in bands of `band_rows` rows when
    /// given.
    pub(crate) fn develop_prores_raw(
        &self,
        packet: &[u8],
        header: &FrameHeader,
        stage: Stage,
        band_rows: Option<usize>,
        route: &mut Route,
    ) -> Result<Option<DecoderPlanes>> {
        let Some((rows, footprint)) = self.prores_raw_plan(header, packet.len(), band_rows) else {
            return Ok(None);
        };
        let guard = self.lock_state(OWNER);
        let state: &crate::State = &guard;
        let mut frame = crate::profile::Frame::new(self, route.timing, QUERIES);
        frame.lock_wait(guard.wait());
        let pipelines = self.prores_raw_pipelines()?;
        let mut lease = self.open_lease(state, OWNER, footprint.bytes)?;
        // Admission cannot prevent another process consuming VRAM between the
        // check and the allocation: balance both scopes on every return path.
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let buffers = footprint.requests.map(|request| {
            state
                .borrow_mut()
                .arena
                .buffer(&mut lease, request.label, request.bytes, request.usage)
        });
        let recording = Instant::now();
        let submitted =
            self.submit_prores_raw(pipelines, packet, header, stage, rows, &buffers, &mut frame);
        // The packet, its stream table and skipped squares, the parameters
        // and the conversion's table, staged and copied with the work.
        let uploaded = [0, 1, 2, 4, 6, 7].map(|i| footprint.requests[i].bytes as usize);
        frame.uploaded(recording, uploaded.iter().sum());
        let validation = pollster::block_on(self.device.pop_error_scope());
        let allocation = pollster::block_on(self.device.pop_error_scope());
        drop(buffers);
        let submitted = match allocation.or(validation) {
            Some(error) => Err(anyhow::Error::new(error).context("ProRes RAW on the GPU")),
            None => submitted,
        };
        let submitted = match submitted {
            Ok(submitted) => submitted,
            Err(error) => {
                // A malformed frame fails before anything is submitted, so
                // its buffers are untouched; after any other failure they
                // are dropped.
                if crate::classify(&error) == crate::Failure::Frame {
                    self.restore_lease(state, lease, None);
                } else {
                    drop(lease);
                }
                self.publish(state);
                return Err(error);
            }
        };
        // Wait for the download and copy it out without the GPU lock, as a
        // demosaic does: the readback is this lease's, which no other
        // operation records into until it returns.
        self.publish(state);
        drop(guard);
        let planes = self.read_prores_raw(submitted, &mut frame);
        let guard = self.lock_state("ProRes RAW return");
        frame.lock_wait(guard.wait());
        let state: &crate::State = &guard;
        if crate::keeps_buffers(&planes) {
            self.restore_lease(state, lease, None);
        } else {
            drop(lease);
        }
        self.publish(state);
        let planes = planes?;
        route.gpu = Some(frame.detail());
        Ok(Some(planes))
    }

    /// The crate's pipelines, compiled on first use.
    fn prores_raw_pipelines(&self) -> Result<&GpuPipelines> {
        if let Some(pipelines) = self.prores_raw.get() {
            return Ok(pipelines);
        }
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipelines = GpuPipelines::new(&self.device);
        if let Some(error) = pollster::block_on(self.device.pop_error_scope()) {
            anyhow::bail!("ProRes RAW shader initialization failed: {error}");
        }
        Ok(self.prores_raw.get_or_init(|| pipelines))
    }

    /// Record the decode, the conversion and the planes' copy to the
    /// readback into one encoder, submit it and map the readback.
    #[allow(clippy::too_many_arguments)]
    fn submit_prores_raw(
        &self,
        pipelines: &GpuPipelines,
        packet: &[u8],
        header: &FrameHeader,
        stage: Stage,
        band_rows: usize,
        buffers: &[wgpu::Buffer; BUFFERS],
        frame: &mut crate::profile::Frame,
    ) -> Result<Submitted> {
        let b = |i: usize| buffers[i].as_entire_buffer_binding();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ProRes RAW develop"),
            });
        frame.stamp(&mut encoder, 0);
        // The decode leaves the squares of skipped tiles unwritten, and the
        // host decodes them as 0: an arena block may hold an earlier frame.
        encoder.clear_buffer(&buffers[5], 0, None);
        let decode = DecodeBuffers {
            params: b(0),
            packet: b(1),
            streams: b(2),
            coefs: b(3),
            skipped: b(4),
            samples: b(5),
        };
        let info = pipelines
            .record_decode(&self.device, &mut encoder, packet, &decode)
            .map_err(gpu_error)?;
        let params = DemosaicParams::new(&info.header, info.quantizer());
        let develop = DevelopBuffers {
            params: b(6),
            lut: b(7),
            samples: b(5),
            rb: b(8),
            gr: b(9),
            red: b(10),
            green: b(11),
            blue: b(12),
        };
        pipelines
            .record_develop(
                &self.device,
                &mut encoder,
                &info.header,
                &params,
                stage,
                band_rows,
                &develop,
            )
            .map_err(gpu_error)?;
        let plane = gpu::plane_bytes(header);
        let readback = &buffers[13];
        for (i, source) in buffers[10..13].iter().enumerate() {
            encoder.copy_buffer_to_buffer(source, 0, readback, plane * i as u64, plane);
        }
        frame.stamp(&mut encoder, 1);
        if let Some(timestamps) = &frame.timestamps {
            timestamps.resolve(&mut encoder, QUERIES);
        }
        let submission = self.queue.submit([encoder.finish()]);
        if let Some(timestamps) = &mut frame.timestamps {
            timestamps.map();
        }
        let (tx, mapped) = std::sync::mpsc::sync_channel(1);
        readback
            .slice(..3 * plane)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        Ok(Submitted {
            readback: readback.clone(),
            submission,
            mapped,
            plane,
            skipped_tiles: info.skipped_tiles.len(),
        })
    }

    /// Wait for a submitted frame and copy its planes out of the readback.
    fn read_prores_raw(
        &self,
        submitted: Submitted,
        frame: &mut crate::profile::Frame,
    ) -> Result<DecoderPlanes> {
        let Submitted {
            readback,
            submission,
            mapped,
            plane,
            skipped_tiles,
        } = submitted;
        let waiting = Instant::now();
        self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(60)),
        })?;
        mapped
            .recv_timeout(Duration::from_secs(1))
            .context("ProRes RAW readback timeout")??;
        let copying = Instant::now();
        frame.profile.mapping_wait_ms += (copying - waiting).as_secs_f64() * 1000.;
        if let Some(ticks) = frame.timestamps.as_mut().and_then(|t| t.read(self)) {
            frame.profile.gpu_execution_ms = Some(ticks.span(0, 1));
        }
        let bytes = readback.slice(..3 * plane).get_mapped_range();
        // The host's planes are not checked for finite values either.
        let planes = std::array::from_fn(|i| {
            let at = i * plane as usize;
            crate::readback::copy_plane(&bytes[at..at + plane as usize]).0
        });
        drop(bytes);
        readback.unmap();
        frame.profile.host_copy_ms += copying.elapsed().as_secs_f64() * 1000.;
        Ok(DecoderPlanes {
            planes,
            skipped_tiles,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AutoBackend, VulkanBackend};
    use proresraw_rs::{
        BayerPattern,
        synth::{Rng, Spec, random_frame},
    };
    use vkraw_core::backend::ComputeBackend;

    fn gpu() -> Option<VulkanBackend> {
        match VulkanBackend::new() {
            Ok(gpu) => Some(gpu),
            Err(error) => {
                assert!(
                    std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
                    "{error:#}"
                );
                None
            }
        }
    }

    /// The host's decode and conversion of `packet`, and its skipped tiles.
    fn host(packet: &[u8]) -> ([Vec<f32>; 3], usize) {
        convert(proresraw_rs::decode_frame(packet).unwrap())
    }
    /// The host's conversion of `frame`, and its skipped tiles.
    fn convert(frame: proresraw_rs::Frame) -> ([Vec<f32>; 3], usize) {
        let params = DemosaicParams::new(&frame.header, frame.quantizer());
        let n = frame.width() * frame.height();
        let mut planes: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.; n]);
        let [r, g, b] = &mut planes;
        proresraw_rs::develop_planar_into(&frame, &params, Stage::Demosaiced, [r, g, b]);
        (planes, frame.skipped_tiles.len())
    }

    fn develop(
        gpu: &VulkanBackend,
        packet: &[u8],
        band_rows: Option<usize>,
    ) -> Option<DecoderPlanes> {
        let header = proresraw_rs::parse_header(packet).unwrap();
        let mut route = Route::default();
        gpu.develop_prores_raw(packet, &header, Stage::Demosaiced, band_rows, &mut route)
            .unwrap()
    }

    fn assert_identical(gpu: &DecoderPlanes, host: &([Vec<f32>; 3], usize), what: &str) {
        assert_eq!(gpu.skipped_tiles, host.1, "{what}");
        for (c, (g, h)) in gpu.planes.iter().zip(&host.0).enumerate() {
            assert_eq!(g.len(), h.len(), "{what}");
            let differ = g
                .iter()
                .zip(h)
                .position(|(g, h)| g.to_bits() != h.to_bits());
            assert_eq!(differ, None, "{what}: plane {c}");
        }
    }

    /// Random frames of every pattern, with invalid tiles among them, give
    /// the host's conversion of the crate's GPU decode bit for bit, at the
    /// default band height and in 16-row bands, and report the tiles the
    /// host skips.
    ///
    /// The reference is the crate's own GPU decode, not the host's: on rare
    /// random frames with extreme quantizers (the last one here) the
    /// crate's decode differs from the host's in a few samples, which is
    /// the crate's to fix. The conversion matches the host on every frame,
    /// and real clips match the host end to end (`tests/prores_raw.rs`).
    #[test]
    fn frames_match_the_host_conversion_in_any_band_height() {
        let Some(gpu) = gpu() else { return };
        let mut decoder = proresraw_rs::GpuDecoder::new(&gpu.device);
        let mut rng = Rng::new(11);
        let mut skipped = 0;
        for (i, pattern) in [
            BayerPattern::Rggb,
            BayerPattern::Grbg,
            BayerPattern::Gbrg,
            BayerPattern::Bggr,
        ]
        .into_iter()
        .enumerate()
        {
            let (width, height) = [(256, 160), (198, 134), (96, 64), (320, 250)][i];
            let spec = Spec {
                alignment: i as u8,
                valid_tiles: i % 2 == 0,
                ..Spec::new(width, height, pattern)
            };
            let packet = random_frame(&spec, &mut rng);
            let decoded = decoder
                .decode(&gpu.device, &gpu.queue, &packet)
                .and_then(|frame| frame.download(&gpu.device, &gpu.queue))
                .unwrap();
            let expected = convert(decoded);
            assert_eq!(expected.1, host(&packet).1);
            skipped += expected.1;
            for rows in [None, Some(16), Some(48)] {
                let planes = develop(&gpu, &packet, rows).expect("the GPU takes the frame");
                assert_identical(&planes, &expected, &format!("{pattern:?} in {rows:?} rows"));
            }
        }
        assert!(skipped > 0, "no frame had invalid tiles");
        // The lease came back to the arena, and the next frame reuses it.
        assert!(gpu.retained_bytes() > 0);
    }

    /// A frame that does not fit the GPU memory limit, even in the
    /// shortest bands, is left to the host; one that fits only in shorter
    /// bands gets them.
    #[test]
    fn the_memory_limit_shortens_bands_then_declines() {
        let Some(base) = gpu() else { return };
        let spec = Spec::new(512, 512, BayerPattern::Rggb);
        let packet = random_frame(&spec, &mut Rng::new(5));
        let header = proresraw_rs::parse_header(&packet).unwrap();
        let limits = &base.limits;
        let whole = footprint(&header, packet.len(), 512, limits).bytes;
        let banded = footprint(&header, packet.len(), MIN_BAND_ROWS, limits).bytes;
        assert!(banded < whole);
        let gpu = base.with_memory_limit(banded as usize).unwrap();
        assert_eq!(
            gpu.prores_raw_plan(&header, packet.len(), None)
                .map(|(rows, _)| rows),
            Some(MIN_BAND_ROWS)
        );
        let expected = host(&packet);
        assert_identical(&develop(&gpu, &packet, None).unwrap(), &expected, "banded");
        let gpu = gpu.with_memory_limit(banded as usize - 1).unwrap();
        assert!(develop(&gpu, &packet, None).is_none());
        // Through the auto backend, the host then converts it.
        let auto = AutoBackend::with_gpu(Some(gpu));
        let mut route = Route::default();
        let planes = auto
            .try_develop_prores_raw(&packet, &header, Stage::Demosaiced, &mut route)
            .unwrap();
        assert!(planes.is_none());
        assert_eq!(route.ran, vkraw_core::trace::Ran::Cpu);
    }

    /// A malformed frame fails as the frame's: the auto backend leaves it
    /// to the host and keeps the GPU for the next frame.
    #[test]
    fn a_malformed_frame_keeps_the_gpu() {
        let Some(gpu) = gpu() else { return };
        let spec = Spec {
            valid_tiles: true,
            ..Spec::new(128, 96, BayerPattern::Rggb)
        };
        let packet = random_frame(&spec, &mut Rng::new(3));
        let header = proresraw_rs::parse_header(&packet).unwrap();
        // The header survives; the tiles are cut short.
        let cut = &packet[..packet.len() / 2];
        assert!(proresraw_rs::decode_frame(cut).is_err());
        let mut route = Route::default();
        let error = gpu
            .develop_prores_raw(cut, &header, Stage::Demosaiced, None, &mut route)
            .unwrap_err();
        assert_eq!(crate::classify(&error), crate::Failure::Frame, "{error:#}");
        let auto = AutoBackend::with_gpu(Some(gpu));
        let mut route = Route::default();
        let declined = auto
            .try_develop_prores_raw(cut, &header, Stage::Demosaiced, &mut route)
            .unwrap();
        assert!(declined.is_none());
        assert!(route.note.is_some());
        let mut route = Route::default();
        let planes = auto
            .try_develop_prores_raw(&packet, &header, Stage::Demosaiced, &mut route)
            .unwrap()
            .expect("the GPU stays enabled");
        assert_eq!(route.ran, vkraw_core::trace::Ran::Gpu);
        assert!(route.gpu.is_some());
        assert_identical(&planes, &host(&packet), "after the failure");
    }

    /// The first clip in `VKRAW_PRORES_RAW_DATASET` (or a directory in it)
    /// whose file name contains `name`, case-insensitively.
    fn dataset_clip(root: &std::path::Path, name: &str) -> Option<std::path::PathBuf> {
        let mut clips = Vec::new();
        for entry in std::fs::read_dir(root).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                clips.extend(std::fs::read_dir(&path).unwrap().map(|e| e.unwrap().path()));
            } else {
                clips.push(path);
            }
        }
        clips.sort();
        clips.into_iter().find(|p| {
            vkraw_core::source::supported(p)
                && p.file_name()
                    .is_some_and(|f| f.to_string_lossy().to_lowercase().contains(name))
        })
    }

    /// Real clips, when `VKRAW_PRORES_RAW_DATASET` names a directory of
    /// them: the first frame of each camera's clip decodes and converts on
    /// the GPU to the host's planes bit for bit, at the default band height
    /// and in the shortest bands the memory limit halves to.
    #[test]
    fn dataset_frames_match_the_host() {
        let Some(root) = std::env::var_os("VKRAW_PRORES_RAW_DATASET") else {
            return;
        };
        let Some(gpu) = gpu() else { return };
        for name in ["fx6", "a7s", "a001", "prores_raw_test"] {
            let Some(path) = dataset_clip(root.as_ref(), name) else {
                eprintln!("no clip named like {name} in the dataset; skipped");
                continue;
            };
            let file = std::fs::File::open(&path).unwrap();
            let track =
                proresraw_rs::mov::read_video_track(&file, proresraw_rs::is_prores_raw_fourcc)
                    .unwrap();
            let sample = &track.samples[0];
            let mut packet = vec![0; sample.size as usize];
            proresraw_rs::mov::read_at(&file, sample.offset, &mut packet).unwrap();
            let start = Instant::now();
            let expected = host(&packet);
            let host_time = start.elapsed();
            for rows in [None, Some(MIN_BAND_ROWS)] {
                let start = Instant::now();
                let planes = develop(&gpu, &packet, rows).expect("the GPU takes the frame");
                eprintln!(
                    "{}: host {host_time:.1?}, GPU in {rows:?} rows {:.1?}",
                    path.display(),
                    start.elapsed()
                );
                assert_identical(
                    &planes,
                    &expected,
                    &format!("{} in {rows:?} rows", path.display()),
                );
            }
        }
    }
}
