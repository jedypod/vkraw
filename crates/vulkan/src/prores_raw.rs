//! ProRes RAW frames decoded and converted on the GPU by `proresraw_rs`:
//! its decode and Apple's raw conversion recorded into one submission, in
//! buffers taken through the arena, the three planes read back. A frame
//! the develop needs nothing of on the host continues in the same
//! submission through the demosaic routes' tail (lateral CA with a known
//! solve, colour, orientation and half rounding), and only its output is
//! read back.
//!
//! The conversion runs in row bands through scratch of one band. The band
//! is the crate's default (the whole frame when its scratch fits the
//! binding limits), halved while the frame does not fit the GPU memory
//! limit, down to [`MIN_BAND_ROWS`]; a frame that does not fit then is
//! left to the host. Bands only shrink the conversion's scratch, so the
//! halving rarely matters: the planes and their readback are most of it.
use crate::{
    Epilogue, Output, Tail,
    arena::{Footprint, Request},
    output,
};
use anyhow::{Context, Result};
use proresraw_rs::{
    DemosaicParams, FrameHeader, Stage,
    gpu::{self, BufferRequest, DecodeBuffers, DevelopBuffers, GpuError, GpuPipelines},
};
use std::time::{Duration, Instant};
use vkraw_core::{
    backend::{DecoderPlanes, Developed, GpuDeveloped},
    color::processing::PixelColor,
    encoding::ExrSampleType,
    image::{Orientation, Plane, RgbImage, Size},
    lateral_ca::Correction,
    trace::Route,
};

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
/// The buffers a resident develop takes before its tail: all but the
/// readback.
const RECORDED: usize = BUFFERS - 1;
/// Bytes of the tail's parameter blocks beyond those
/// [`crate::lateral_ca::device_bytes`] counts: the output stage's.
const TAIL_PARAMETERS: u64 = 256;

/// Bytes the tail of a resident develop of a frame of `size` takes, whose
/// f32 planes are `plane` bytes each: the lateral CA correction's
/// workspace with `lateral`, then for half output the packed planes and
/// their readback, or the three f32 planes' readback.
fn tail_bytes(size: Size, plane: u64, half: bool, lateral: bool) -> Option<u64> {
    let lateral = match lateral {
        true => u64::try_from(crate::lateral_ca::device_bytes(size, false)?).ok()?,
        false => 0,
    };
    let output = match half {
        true => output::packed_bytes(size).checked_mul(2)?,
        false => plane.checked_mul(3)?,
    };
    lateral.checked_add(output)?.checked_add(TAIL_PARAMETERS)
}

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
    // With a usage added: the planes are copied out.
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
        request(d.samples),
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
    /// The band height and footprint of a frame, and the bytes its lease
    /// declares, or None when it is left to the host: beyond the device's
    /// limits, or not fitting the GPU memory limit even in
    /// [`MIN_BAND_ROWS`]-row bands. `band_rows` forces the band height.
    /// With `tail`, the bytes of a resident develop's tail take the place
    /// of the planes' readback.
    fn prores_raw_plan(
        &self,
        header: &FrameHeader,
        packet_len: usize,
        band_rows: Option<usize>,
        tail: Option<u64>,
    ) -> Option<(usize, Footprint<BUFFERS>, u64)> {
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
            let bytes = match tail {
                None => footprint.bytes,
                Some(tail) => {
                    (footprint.bytes - footprint.requests[RECORDED].bytes).saturating_add(tail)
                }
            };
            if usize::try_from(bytes).is_ok_and(|bytes| bytes <= limit) {
                return Some((rows, footprint, bytes));
            }
            let half = rows / 2 / 16 * 16;
            if band_rows.is_some() || half < MIN_BAND_ROWS {
                return None;
            }
            rows = half;
        }
    }

    /// [`vkraw_core::backend::ComputeBackend::prores_raw_resident_lanes`]:
    /// 2 when two resident develops of such frames fit the GPU memory limit
    /// at once in the default band height, else 1. Each resident develop
    /// waits for and copies its output outside the GPU lock, in a lease of
    /// its own, so a second lane records and computes meanwhile.
    pub(crate) fn gpu_prores_raw_resident_lanes(
        &self,
        header: &FrameHeader,
        packet_len: usize,
        lateral: bool,
    ) -> usize {
        let Ok(size) = Size::new(header.width.into(), header.height.into()) else {
            return 1;
        };
        let plane = gpu::plane_bytes(header);
        // Half and f32 output differ by a few bytes: plan for the larger.
        let Some(tail) = [true, false]
            .into_iter()
            .filter_map(|half| tail_bytes(size, plane, half, lateral))
            .max()
        else {
            return 1;
        };
        let limit = self
            .memory
            .limit(self.memory_policy, self.retained_bytes(), false);
        let whole = gpu::default_band_rows(header, &self.limits);
        match self.prores_raw_plan(header, packet_len, None, Some(tail)) {
            Some((rows, _, bytes))
                if rows == whole
                    && bytes
                        .checked_mul(2)
                        .and_then(|both| usize::try_from(both).ok())
                        .is_some_and(|both| both <= limit) =>
            {
                2
            }
            _ => 1,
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
        let Some((rows, footprint, _)) =
            self.prores_raw_plan(header, packet.len(), band_rows, None)
        else {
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
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ProRes RAW develop"),
            });
        frame.stamp(&mut encoder, 0);
        let info = self.record_prores_raw(
            pipelines,
            &mut encoder,
            packet,
            stage,
            band_rows,
            buffers[..RECORDED]
                .try_into()
                .expect("the recorded buffers"),
        )?;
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

    /// Record the decode of `packet` and the conversion up to `stage`, in
    /// `band_rows`-row bands, into `encoder`, with `buffers` in
    /// [`footprint`]'s order. The planes are left in buffers 10 to 12.
    fn record_prores_raw(
        &self,
        pipelines: &GpuPipelines,
        encoder: &mut wgpu::CommandEncoder,
        packet: &[u8],
        stage: Stage,
        band_rows: usize,
        buffers: &[wgpu::Buffer; RECORDED],
    ) -> Result<gpu::DecodeInfo> {
        let b = |i: usize| buffers[i].as_entire_buffer_binding();
        let decode = DecodeBuffers {
            params: b(0),
            packet: b(1),
            streams: b(2),
            coefs: b(3),
            skipped: b(4),
            samples: b(5),
        };
        let info = pipelines
            .record_decode(&self.device, encoder, packet, &decode)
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
                encoder,
                &info.header,
                &params,
                stage,
                band_rows,
                &develop,
            )
            .map_err(gpu_error)?;
        Ok(info)
    }

    /// [`vkraw_core::backend::ComputeBackend::try_develop_prores_raw_resident`]:
    /// the developed frame, or None when [`Self::prores_raw_plan`] leaves
    /// it to the host. Its measures go in `route`'s GPU detail.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gpu_develop_prores_raw_resident(
        &self,
        packet: &[u8],
        header: &FrameHeader,
        orientation: Orientation,
        color: &PixelColor,
        sample_type: ExrSampleType,
        correction: Option<Correction>,
        route: &mut Route,
    ) -> Result<Option<GpuDeveloped>> {
        self.develop_prores_raw_resident(
            packet,
            header,
            orientation,
            color,
            sample_type,
            correction,
            None,
            route,
        )
    }

    /// [`Self::gpu_develop_prores_raw_resident`], in bands of `band_rows`
    /// rows when given: one submission records the decode, the conversion
    /// and [`Self::read_rgb`]'s tail on the conversion's planes, as the
    /// demosaic routes record theirs, and only the output is read back.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn develop_prores_raw_resident(
        &self,
        packet: &[u8],
        header: &FrameHeader,
        orientation: Orientation,
        color: &PixelColor,
        sample_type: ExrSampleType,
        correction: Option<Correction>,
        band_rows: Option<usize>,
        route: &mut Route,
    ) -> Result<Option<GpuDeveloped>> {
        let size = Size::new(header.width.into(), header.height.into())?;
        let limits = &self.limits;
        // Packed half planes are bound as one buffer; beyond the binding
        // limit, the host rounds instead, as for a demosaic.
        let half = sample_type == ExrSampleType::Half
            && output::packed_bytes(size)
                <= u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let plane = gpu::plane_bytes(header);
        let Some(tail) = tail_bytes(size, plane, half, correction.is_some()) else {
            return Ok(None);
        };
        let Some((rows, footprint, budget)) =
            self.prores_raw_plan(header, packet.len(), band_rows, Some(tail))
        else {
            return Ok(None);
        };
        let lateral = correction
            .map(|correction| -> Result<_> {
                Ok(crate::lateral_ca::Lateral {
                    rect: vkraw_core::lateral_ca::analysis(correction.area, size)?,
                    correction,
                    native_log: false,
                })
            })
            .transpose()?;
        let guard = self.lock_state(OWNER);
        let state: &crate::State = &guard;
        let mut frame =
            crate::profile::Frame::new(self, route.timing, crate::profile::QUERY_CAPACITY);
        frame.lock_wait(guard.wait());
        let pipelines = self.prores_raw_pipelines()?;
        let lease = self.open_lease(state, OWNER, budget)?;
        frame.profile.processed_pixels = size.pixels();
        {
            // The tail's helpers take their buffers through the frame's
            // lease and add to its record, as in a demosaic.
            let mut held = state.borrow_mut();
            held.frame = Some(lease);
            held.profile = Some(frame);
        }
        // Admission cannot prevent another process consuming VRAM between the
        // check and the allocation: balance both scopes on every return path.
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let recorded = (|| -> Result<(crate::Readback, usize)> {
            let recording = Instant::now();
            let buffers: [wgpu::Buffer; RECORDED] = std::array::from_fn(|i| {
                let request = &footprint.requests[i];
                self.workspace_buffer(state, request.label, request.bytes, request.usage)
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ProRes RAW resident develop"),
                });
            self.begin_profiled_encoder(state, &mut encoder);
            let stage = self.profile_stage_started(state, &mut encoder, || "prores-raw".into());
            let info = self.record_prores_raw(
                pipelines,
                &mut encoder,
                packet,
                Stage::Demosaiced,
                rows,
                &buffers,
            )?;
            self.profile_stage_finished(state, &mut encoder, stage);
            // The packet, its stream table and skipped squares, the
            // parameters and the conversion's table.
            let uploaded = [0, 1, 2, 4, 6, 7].map(|i| footprint.requests[i].bytes as usize);
            self.profile(state, |frame| {
                frame.uploaded(recording, uploaded.iter().sum())
            });
            let tail = Tail {
                transfer: None,
                post: None,
                lateral,
                mosaic: None,
                resident: None,
                orientation,
                // Promised bit for bit to the host's develop.
                epilogue: Epilogue::Color {
                    color,
                    half,
                    unfused: true,
                },
            };
            let planes = [&buffers[10], &buffers[11], &buffers[12]];
            let readback = self.read_rgb(state, encoder, planes, size, plane, tail)?;
            Ok((readback, info.skipped_tiles.len()))
        })();
        let validation = pollster::block_on(self.device.pop_error_scope());
        let allocation = pollster::block_on(self.device.pop_error_scope());
        let recorded = match allocation.or(validation) {
            Some(error) => Err(anyhow::Error::new(error).context("ProRes RAW on the GPU")),
            None => recorded,
        };
        let lease = state.borrow_mut().frame.take();
        // Invariant: put in place above, before the recording.
        let mut frame = state
            .borrow_mut()
            .profile
            .take()
            .expect("the frame's record is in place");
        let ((readback, skipped_tiles), lease) = match (recorded, lease) {
            (Ok(recorded), Some(lease)) => (recorded, lease),
            (recorded, lease) => {
                let error = recorded
                    .err()
                    .unwrap_or_else(|| anyhow::anyhow!("GPU frame lease missing"));
                // A malformed frame fails before anything is submitted, so
                // its buffers are untouched; after any other failure they
                // are dropped.
                if let Some(lease) = lease {
                    if crate::classify(&error) == crate::Failure::Frame {
                        self.restore_lease(state, lease, None);
                    } else {
                        drop(lease);
                    }
                }
                self.publish(state);
                return Err(error);
            }
        };
        // Wait for the download and copy it out without the GPU lock, as a
        // demosaic does: the readback is this lease's.
        self.publish(state);
        drop(guard);
        let output = readback.finish(self, &mut frame);
        #[cfg(test)]
        let output = output.and_then(|output| self.hooks.fault().map(|()| output));
        let counts = lease.counts();
        let guard = self.lock_state("ProRes RAW return");
        frame.lock_wait(guard.wait());
        let state: &crate::State = &guard;
        if crate::keeps_buffers(&output) {
            self.restore_lease(state, lease, None);
        } else {
            drop(lease);
        }
        self.publish(state);
        if output.is_ok() {
            route.gpu = Some(frame.detail());
        }
        self.finish_profile(state, counts, frame);
        drop(guard);
        let developed = match output? {
            Output::Half(half) => Developed::Half(half),
            // Coloured in place as stored: turned here, as the host turns
            // the planes it converts.
            Output::Rgb(rgb) => {
                Developed::Rgb(RgbImage::from_planes(rgb.into_planes().map(|plane| {
                    if orientation == Orientation::IDENTITY {
                        return plane;
                    }
                    let samples = plane.data();
                    Plane::from_fn_oriented(size, orientation, |x, y| samples[y * size.width + x])
                }))?)
            }
        };
        Ok(Some(GpuDeveloped {
            developed,
            skipped_tiles,
        }))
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
            gpu.prores_raw_plan(&header, packet.len(), None, None)
                .map(|(rows, _, _)| rows),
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

    /// Packets develop two at a time when two resident develops fit the
    /// memory limit at the default band height, and one at a time when
    /// only one does; the auto backend counts as its GPU does.
    #[test]
    fn resident_lanes_count_the_develops_that_fit_twice() {
        let Some(base) = gpu() else { return };
        let spec = Spec::new(512, 512, BayerPattern::Rggb);
        let packet = random_frame(&spec, &mut Rng::new(7));
        let header = proresraw_rs::parse_header(&packet).unwrap();
        let size = Size::new(512, 512).unwrap();
        let plane = gpu::plane_bytes(&header);
        let one = |lateral| {
            let tail = [true, false]
                .map(|half| tail_bytes(size, plane, half, lateral).unwrap())
                .into_iter()
                .max()
                .unwrap();
            let (rows, _, bytes) = base
                .prores_raw_plan(&header, packet.len(), None, Some(tail))
                .unwrap();
            assert_eq!(rows, gpu::default_band_rows(&header, &base.limits));
            bytes as usize
        };
        let (plain, warped) = (one(false), one(true));
        assert!(warped > plain);
        // The backend is not Clone: each limit takes it and gives it back.
        let mut gpu = Some(base);
        let mut lanes = |limit: usize, lateral| {
            let limited = gpu.take().unwrap().with_memory_limit(limit).unwrap();
            let lanes = limited.gpu_prores_raw_resident_lanes(&header, packet.len(), lateral);
            gpu = Some(limited);
            lanes
        };
        assert_eq!(lanes(2 * plain, false), 2);
        assert_eq!(lanes(2 * plain - 1, false), 1);
        // A lateral CA warp in each develop needs room for both warps.
        assert_eq!(lanes(2 * plain, true), 1);
        assert_eq!(lanes(2 * warped, true), 2);
        let limited = gpu.take().unwrap().with_memory_limit(2 * plain).unwrap();
        let auto = AutoBackend::with_gpu(Some(limited));
        assert_eq!(
            auto.prores_raw_resident_lanes(&header, packet.len(), false),
            2
        );
        let auto = AutoBackend::with_gpu(None);
        assert_eq!(
            auto.prores_raw_resident_lanes(&header, packet.len(), false),
            1
        );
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

    const COLOR: PixelColor = PixelColor {
        gains: [2.1, 1., 1.6],
        matrix: [
            [1.62, -0.48, -0.14],
            [-0.21, 1.37, -0.16],
            [0.04, -0.33, 1.29],
        ],
    };

    /// The host's develop of `packet`'s planes as the crate's GPU decode
    /// gives them (see the test above): converted, coloured, turned by
    /// `orientation`, and rounded to binary16 for half output.
    fn host_developed(
        gpu: &VulkanBackend,
        packet: &[u8],
        orientation: Orientation,
        sample_type: ExrSampleType,
    ) -> Developed {
        let header = proresraw_rs::parse_header(packet).unwrap();
        let size = Size::new(header.width.into(), header.height.into()).unwrap();
        let decoded = proresraw_rs::GpuDecoder::new(&gpu.device)
            .decode(&gpu.device, &gpu.queue, packet)
            .and_then(|frame| frame.download(&gpu.device, &gpu.queue))
            .unwrap();
        let (planes, _) = convert(decoded);
        let planes = planes.map(|plane| {
            Plane::from_fn_oriented(size, orientation, |x, y| plane[y * size.width + x])
        });
        let mut rgb = RgbImage::from_planes(planes).unwrap();
        COLOR.apply(&mut rgb).unwrap();
        match sample_type {
            ExrSampleType::Half => Developed::Half(vkraw_core::image::HalfRgbImage::from_rgb(&rgb)),
            _ => Developed::Rgb(rgb),
        }
    }
    fn resident(
        gpu: &VulkanBackend,
        packet: &[u8],
        orientation: Orientation,
        sample_type: ExrSampleType,
        band_rows: Option<usize>,
    ) -> Option<GpuDeveloped> {
        let header = proresraw_rs::parse_header(packet).unwrap();
        let mut route = Route::timed(true);
        let developed = gpu
            .develop_prores_raw_resident(
                packet,
                &header,
                orientation,
                &COLOR,
                sample_type,
                None,
                band_rows,
                &mut route,
            )
            .unwrap();
        if developed.is_some() {
            assert!(route.gpu.is_some_and(|d| d.uploaded > 0));
        }
        developed
    }
    fn assert_same_output(gpu: &Developed, host: &Developed, what: &str) {
        match (gpu, host) {
            (Developed::Half(a), Developed::Half(b)) => {
                assert_eq!(a.size(), b.size(), "{what}");
                assert_eq!(a.planes(), b.planes(), "{what}");
            }
            (Developed::Rgb(a), Developed::Rgb(b)) => {
                assert_eq!(a.size(), b.size(), "{what}");
                for (a, b) in a.planes().iter().zip(b.planes()) {
                    let differ = a
                        .data()
                        .iter()
                        .zip(b.data())
                        .position(|(a, b)| a.to_bits() != b.to_bits());
                    assert_eq!(differ, None, "{what}");
                }
            }
            _ => panic!("{what}: half and f32 output"),
        }
    }

    /// A resident develop of a frame of each pattern, in any orientation and
    /// band height, gives the host's colour, turn and rounding of the host's
    /// planes bit for bit, with the tiles the host skips, and stays within
    /// the lease it declares (`restore_lease` asserts it in tests).
    #[test]
    fn resident_develops_match_the_host_in_any_orientation_and_band_height() {
        let Some(gpu) = gpu() else { return };
        let mut rng = Rng::new(17);
        for (i, pattern) in [BayerPattern::Rggb, BayerPattern::Bggr]
            .into_iter()
            .enumerate()
        {
            let (width, height) = [(256, 160), (198, 134)][i];
            let spec = Spec {
                valid_tiles: i == 1,
                ..Spec::new(width, height, pattern)
            };
            let packet = random_frame(&spec, &mut rng);
            let skipped = host(&packet).1;
            for exif in 1..=8 {
                let orientation = Orientation(exif);
                for sample_type in [ExrSampleType::Half, ExrSampleType::Float] {
                    let expected = host_developed(&gpu, &packet, orientation, sample_type);
                    for rows in [None, Some(16)] {
                        let what = format!("{pattern:?} {exif} {sample_type:?} {rows:?}");
                        let developed = resident(&gpu, &packet, orientation, sample_type, rows)
                            .expect("the GPU takes the frame");
                        assert_eq!(developed.skipped_tiles, skipped, "{what}");
                        assert_same_output(&developed.developed, &expected, &what);
                    }
                }
            }
        }
    }

    /// The resident develop declares its tail instead of the planes'
    /// readback (for half output, the packed planes and their readback),
    /// and is declined, like the readback, at a memory limit it does not
    /// fit even in the shortest bands.
    #[test]
    fn resident_develops_fit_the_memory_limit_or_are_declined() {
        let Some(base) = gpu() else { return };
        let spec = Spec::new(512, 512, BayerPattern::Rggb);
        let packet = random_frame(&spec, &mut Rng::new(5));
        let header = proresraw_rs::parse_header(&packet).unwrap();
        let size = Size::new(512, 512).unwrap();
        let plane = gpu::plane_bytes(&header);
        let tail = tail_bytes(size, plane, true, false).unwrap();
        let banded = footprint(&header, packet.len(), MIN_BAND_ROWS, &base.limits);
        let needed = banded.bytes - banded.requests[RECORDED].bytes + tail;
        let gpu = base.with_memory_limit(needed as usize).unwrap();
        let expected = host_developed(&gpu, &packet, Orientation::IDENTITY, ExrSampleType::Half);
        let developed = resident(
            &gpu,
            &packet,
            Orientation::IDENTITY,
            ExrSampleType::Half,
            None,
        )
        .expect("fits in the shortest bands");
        assert_same_output(&developed.developed, &expected, "banded");
        let gpu = gpu.with_memory_limit(needed as usize - 1).unwrap();
        assert!(
            resident(
                &gpu,
                &packet,
                Orientation::IDENTITY,
                ExrSampleType::Half,
                None
            )
            .is_none()
        );
    }

    /// Through the auto backend, a device fault during a resident develop
    /// leaves the frame to the host with a note and disables the GPU, as a
    /// fault in any route does; a malformed frame is the frame's and keeps
    /// the GPU.
    #[test]
    fn auto_resident_develops_fall_back_to_the_host() {
        let Some(gpu) = gpu() else { return };
        let spec = Spec {
            valid_tiles: true,
            ..Spec::new(128, 96, BayerPattern::Rggb)
        };
        let packet = random_frame(&spec, &mut Rng::new(3));
        let header = proresraw_rs::parse_header(&packet).unwrap();
        let auto = AutoBackend::with_gpu(Some(gpu));
        let develop = |packet: &[u8]| {
            let mut route = Route::default();
            let developed = auto
                .try_develop_prores_raw_resident(
                    packet,
                    &header,
                    Orientation(6),
                    &COLOR,
                    ExrSampleType::Half,
                    None,
                    &mut route,
                )
                .unwrap();
            (developed, route)
        };
        assert!(auto.develops_prores_raw_resident());
        let cut = &packet[..packet.len() / 2];
        let (declined, route) = develop(cut);
        assert!(declined.is_none());
        assert!(route.note.is_some());
        let (developed, route) = develop(&packet);
        assert_eq!(route.ran, vkraw_core::trace::Ran::Gpu);
        let expected = host_developed(
            auto.gpu.as_ref().unwrap(),
            &packet,
            Orientation(6),
            ExrSampleType::Half,
        );
        assert_same_output(
            &developed.unwrap().developed,
            &expected,
            "after the frame's failure",
        );
        auto.gpu.as_ref().unwrap().hooks.fail_next_download();
        let (failed, route) = develop(&packet);
        assert!(failed.is_none());
        assert_eq!(route.ran, vkraw_core::trace::Ran::Cpu);
        assert!(
            route
                .note
                .as_ref()
                .is_some_and(|n| n.contains("injected device fault")),
            "{:?}",
            route.note
        );
        // The develop then asks for no more packets.
        assert!(!auto.develops_prores_raw_resident());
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
            vkraw_core::source::read_at(&file, sample.offset, &mut packet).unwrap();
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
