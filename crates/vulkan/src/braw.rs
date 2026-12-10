//! Blackmagic RAW frames decoded and reconstructed on the GPU by `braw_rs`:
//! the entropy decode on the calling thread (each tile is one serial
//! stream, which the GPU cannot share out), then the inverse transforms,
//! deblocking and reconstruction of the crop to linear camera RGB recorded
//! into one submission, in buffers taken through the arena, and the three
//! planes read back.
//!
//! The reconstruction runs in row bands through scratch of one band (only
//! the lattice method has any). The band is the crate's default (the whole
//! crop when the lattice scratch fits the binding limits), halved while the
//! frame does not fit the GPU memory limit, down to [`MIN_BAND_ROWS`]; a
//! frame that does not fit then is left to the host. The planes and their
//! readback are most of the footprint, so halving rarely helps.
use crate::arena::{Footprint, Request};
use anyhow::{Context, Result};
use braw_rs::{
    DecodeOptions, Scale,
    decoder::Coefficients,
    gpu::{
        self, BufferRequest, DecodeBuffers, DevelopBuffers, FrameShape, GpuError, GpuPipelines,
        Stage,
    },
    header::{FrameHeader, parse_header, split_sample},
    reconstruct::{CameraParams, Rect},
};
use std::time::{Duration, Instant};
use vkraw_core::{backend::DecoderPlanes, trace::Route};

/// The owner of the operation's leases.
const OWNER: &str = "Blackmagic RAW develop";
/// The shortest band the memory limit halves to.
const MIN_BAND_ROWS: usize = 64;
/// Timestamps of a timed call: the start and the end of its work.
const QUERIES: u32 = 2;
/// Buffers of one frame: the transform's seven, the reconstruction's six
/// and the readback.
const BUFFERS: usize = 14;
/// Index of the first output plane; the three are consecutive.
const RED: usize = 10;
/// Index of the readback.
const READBACK: usize = 13;
/// The uploaded buffers: the transform's parameters, coefficients,
/// decoded flags and side codes, the reconstruction's parameters and
/// lattice tables.
const UPLOADED: [usize; 6] = [0, 1, 2, 3, 7, 8];

/// Every buffer a frame with `header` takes to reconstruct `crop` with
/// `params` in bands of `band_rows` rows, in the order of [`DecodeBuffers`]
/// and [`DevelopBuffers`] (without the coded planes again), then the
/// readback, which holds all three output planes.
fn footprint(
    header: &FrameHeader,
    params: &CameraParams,
    crop: Rect,
    band_rows: usize,
    limits: &wgpu::Limits,
    scale: Scale,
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
    let shape = FrameShape::new(header, scale);
    let d = gpu::decode_footprint(header, scale, limits);
    let v = gpu::develop_footprint(&shape, params, crop, band_rows, limits);
    Footprint::new([
        request(d.params),
        request(d.coefs),
        request(d.decoded),
        request(d.side),
        request(d.luma),
        request(d.chroma0),
        request(d.chroma1),
        request(v.params),
        request(v.tables),
        request(v.ys),
        with(v.red, U::COPY_SRC),
        with(v.green, U::COPY_SRC),
        with(v.blue, U::COPY_SRC),
        Request {
            label: "Blackmagic RAW readback",
            bytes: 3 * v.red.bytes,
            usage: U::COPY_DST | U::MAP_READ,
        },
    ])
}

/// Whether every buffer of `footprint` fits the device's limits, as the
/// crate checks them when it records: a frame beyond them is the host's.
fn within_limits(footprint: &Footprint<BUFFERS>, limits: &wgpu::Limits) -> bool {
    let binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
    footprint.requests.iter().all(|request| {
        let limit = if request.usage.contains(wgpu::BufferUsages::STORAGE) {
            binding
        } else {
            limits.max_buffer_size
        };
        request.bytes <= limit
    })
}

/// A failure of the crate: a malformed frame, or parameters that do not
/// apply to it, is the frame's, which the host then reports in its own
/// words; anything else is the GPU's.
fn gpu_error(error: GpuError) -> anyhow::Error {
    match error {
        GpuError::Host(error) => frame_error(error),
        error => anyhow::Error::new(error).context("Blackmagic RAW on the GPU"),
    }
}
fn frame_error(error: braw_rs::Error) -> anyhow::Error {
    crate::FrameError(format!("Blackmagic RAW frame: {error}")).into()
}

/// Record the transforms and the reconstruction of `crop` into `encoder`,
/// in the buffers of [`footprint`]'s order (without the readback): the
/// planes land in `buffers[RED..RED + 3]`.
///
/// braw_rs packs the coefficients for upload with a rayon parallel loop on
/// the calling pool. Callers hold the GPU lock, so they run this through
/// [`VulkanBackend::host`]: on the frame pool a thread waiting in that loop
/// can pick up another frame's decode, which then waits for the lock
/// forever (seen as a hung preview after pausing BRAW playback).
#[allow(clippy::too_many_arguments)]
fn record_braw(
    device: &wgpu::Device,
    pipelines: &GpuPipelines,
    encoder: &mut wgpu::CommandEncoder,
    coefficients: &Coefficients,
    params: &CameraParams,
    crop: Rect,
    band_rows: usize,
    buffers: &[&wgpu::Buffer; READBACK],
) -> Result<()> {
    let b = |i: usize| buffers[i].as_entire_buffer_binding();
    let decode = DecodeBuffers {
        params: b(0),
        coefs: b(1),
        decoded: b(2),
        side: b(3),
        luma: b(4),
        chroma0: b(5),
        chroma1: b(6),
    };
    pipelines
        .record_decode(
            device,
            encoder,
            coefficients,
            &DecodeOptions::default(),
            &decode,
        )
        .map_err(gpu_error)?;
    let develop = DevelopBuffers {
        params: b(7),
        tables: b(8),
        luma: b(4),
        chroma0: b(5),
        chroma1: b(6),
        ys: b(9),
        red: b(RED),
        green: b(RED + 1),
        blue: b(RED + 2),
    };
    let shape = FrameShape::new(&coefficients.header, coefficients.scale);
    pipelines
        .record_develop(
            device,
            encoder,
            &shape,
            params,
            crop,
            None,
            Stage::Camera,
            band_rows,
            &develop,
        )
        .map_err(gpu_error)?;
    Ok(())
}

/// What a submitted frame still needs: its readback mapped, then copied.
struct Submitted {
    readback: wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
    mapped: crate::Mapped,
    plane: u64,
}

impl super::VulkanBackend {
    /// The band height and footprint of a frame, and the bytes its lease
    /// declares, or None when it is left to the host: beyond the device's
    /// limits, or not fitting the GPU memory limit even in
    /// [`MIN_BAND_ROWS`]-row bands. `band_rows` forces the band height.
    /// With `tail`, the bytes of a deferred develop's tail take the place of
    /// the planes' readback.
    fn braw_plan(
        &self,
        header: &FrameHeader,
        params: &CameraParams,
        crop: Rect,
        band_rows: Option<usize>,
        tail: Option<u64>,
        scale: Scale,
    ) -> Option<(usize, Footprint<BUFFERS>, u64)> {
        let limits = &self.limits;
        let limit = self.memory_limit(self.retained_bytes(), false);
        let shape = FrameShape::new(header, scale);
        let mut rows =
            band_rows.unwrap_or_else(|| gpu::default_band_rows(&shape, params, crop, limits));
        loop {
            let footprint = footprint(header, params, crop, rows, limits, scale);
            if !within_limits(&footprint, limits) {
                return None;
            }
            let bytes = match tail {
                None => footprint.bytes,
                Some(tail) => {
                    (footprint.bytes - footprint.requests[READBACK].bytes).saturating_add(tail)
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

    /// [`vkraw_core::backend::ComputeBackend::try_develop_braw`]: the
    /// planes, or None when [`Self::braw_plan`] leaves the frame to the
    /// host. Its measures go in `route`'s GPU detail.
    pub(crate) fn gpu_develop_braw(
        &self,
        sample: &[u8],
        params: &CameraParams,
        crop: Rect,
        route: &mut Route,
    ) -> Result<Option<DecoderPlanes>> {
        self.develop_braw(sample, params, crop, None, route)
    }

    /// [`Self::gpu_develop_braw`], in bands of `band_rows` rows when given.
    pub(crate) fn develop_braw(
        &self,
        sample: &[u8],
        params: &CameraParams,
        crop: Rect,
        band_rows: Option<usize>,
        route: &mut Route,
    ) -> Result<Option<DecoderPlanes>> {
        let header = split_sample(sample)
            .and_then(|s| parse_header(s.picture))
            .map_err(frame_error)?;
        let Some((rows, footprint, _)) =
            self.braw_plan(&header, params, crop, band_rows, None, Scale::Full)
        else {
            return Ok(None);
        };
        // The long serial part, on this thread before the GPU lock, so
        // several frames' entropy decodes overlap.
        let coefficients = braw_rs::decoder::decode_coefficients(sample).map_err(frame_error)?;
        let incomplete = coefficients.incomplete_tiles.len();
        let guard = self.lock_state(OWNER);
        let state: &crate::State = &guard;
        let mut frame = crate::profile::Frame::new(self, route.timing, QUERIES);
        frame.lock_wait(guard.wait());
        let pipelines = self.braw_pipelines()?;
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
        let submitted = self.submit_braw(
            pipelines,
            &coefficients,
            params,
            crop,
            rows,
            &buffers,
            &mut frame,
        );
        drop(coefficients);
        let uploaded = UPLOADED.map(|i| footprint.requests[i].bytes as usize);
        frame.uploaded(recording, uploaded.iter().sum());
        let validation = pollster::block_on(self.device.pop_error_scope());
        let allocation = pollster::block_on(self.device.pop_error_scope());
        drop(buffers);
        let submitted = match allocation.or(validation) {
            Some(error) => Err(anyhow::Error::new(error).context("Blackmagic RAW on the GPU")),
            None => submitted,
        };
        let submitted = match submitted {
            Ok(submitted) => submitted,
            Err(error) => {
                // A frame the crate refuses fails before anything is
                // submitted, so its buffers are untouched; after any other
                // failure they are dropped.
                if crate::classify(&error) == crate::Failure::Frame {
                    self.restore_lease(state, lease, None);
                } else {
                    drop(lease);
                }
                self.publish(state);
                return Err(error);
            }
        };
        // Wait for the download and copy it out without the GPU lock: the
        // readback is this lease's, which no other operation records into
        // until it returns.
        self.publish(state);
        drop(guard);
        let planes = self.read_braw(submitted, &mut frame);
        let guard = self.lock_state("Blackmagic RAW return");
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
        Ok(Some(DecoderPlanes {
            planes,
            skipped_tiles: incomplete,
        }))
    }

    /// The GPU bytes [`Self::develop_braw_deferred`] leases for these
    /// `coefficients` with a tail of `tail` bytes, in its default bands.
    pub(crate) fn braw_deferred_budget(
        &self,
        coefficients: &Coefficients,
        params: &CameraParams,
        crop: Rect,
        scale: Scale,
        tail: u64,
    ) -> Option<u64> {
        self.braw_plan(&coefficients.header, params, crop, None, Some(tail), scale)
            .map(|(_, _, budget)| budget)
    }

    /// [`crate::decoded`]'s Blackmagic RAW adapter, in bands of `band_rows`
    /// rows when given, from the frame's entropy decoded `coefficients`: one
    /// submission records the transforms, the reconstruction,
    /// the normalization by `levels` and the develop's tail, and only the
    /// output is read back. None when [`Self::braw_plan`] leaves the frame
    /// to the host.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn develop_braw_deferred(
        &self,
        coefficients: &Coefficients,
        params: &CameraParams,
        crop: Rect,
        scale: Scale,
        levels: (f32, f32),
        develop: crate::decoded::Develop<'_>,
        band_rows: Option<usize>,
        route: &mut Route,
    ) -> Result<Option<vkraw_core::backend::GpuDeveloped>> {
        let finish = crate::decoded::Finish::Develop(develop);
        let finished = self.decode_braw_deferred(
            coefficients,
            params,
            crop,
            scale,
            levels,
            finish,
            band_rows,
            route,
        )?;
        Ok(finished.and_then(crate::decoded::Finished::developed))
    }

    /// The decode of [`Self::develop_braw_deferred`], finished by `develop`:
    /// developed, or parked ([`crate::decoded::Finish`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_braw_deferred(
        &self,
        coefficients: &Coefficients,
        params: &CameraParams,
        crop: Rect,
        scale: Scale,
        levels: (f32, f32),
        develop: crate::decoded::Finish<'_>,
        band_rows: Option<usize>,
        route: &mut Route,
    ) -> Result<Option<crate::decoded::Finished>> {
        use vkraw_core::image::Size;
        let header = &coefficients.header;
        let size = Size::new(crop.width, crop.height)?;
        let plane = gpu::rgb_plane_bytes(crop);
        let Some(tail) = develop.tail_bytes(size, plane, &self.limits) else {
            return Ok(None);
        };
        let Some((rows, footprint, budget)) =
            self.braw_plan(header, params, crop, band_rows, Some(tail), scale)
        else {
            return Ok(None);
        };
        let incomplete = coefficients.incomplete_tiles.len();
        let uploaded = UPLOADED
            .map(|i| footprint.requests[i].bytes as usize)
            .iter()
            .sum();
        let pipelines = self.braw_pipelines()?;
        let developed = self.run_deferred(
            OWNER,
            &footprint.requests[..READBACK],
            budget,
            (size, plane),
            develop,
            |state, encoder, buffers| {
                // Under the GPU lock: its rayon upload runs on the host pool.
                self.host(|| {
                    record_braw(
                        &self.device,
                        pipelines,
                        encoder,
                        coefficients,
                        params,
                        crop,
                        rows,
                        &std::array::from_fn(|i| &buffers[i]),
                    )
                })?;
                let planes = [&buffers[RED], &buffers[RED + 1], &buffers[RED + 2]];
                self.dispatch_normalize(state, encoder, planes, size.pixels(), levels)?;
                Ok(crate::decoded::Recorded {
                    planes: [RED, RED + 1, RED + 2],
                    uploaded,
                    skipped_tiles: incomplete,
                })
            },
            route,
        )?;
        Ok(Some(developed))
    }

    /// The crate's pipelines, compiled on first use.
    fn braw_pipelines(&self) -> Result<&GpuPipelines> {
        if let Some(pipelines) = self.braw.get() {
            return Ok(pipelines);
        }
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        // Recording runs on the host pool (`Self::host`), entered from a
        // plain thread, where no job takes the GPU lock: packing its
        // uploads in parallel there is safe.
        let pipelines =
            GpuPipelines::new(&self.device).with_packing(braw_rs::gpu::Packing::Parallel);
        if let Some(error) = pollster::block_on(self.device.pop_error_scope()) {
            anyhow::bail!("Blackmagic RAW shader initialization failed: {error}");
        }
        Ok(self.braw.get_or_init(|| pipelines))
    }

    /// Record the transforms, the reconstruction of `crop` and the planes'
    /// copy to the readback into one encoder, submit it and map the
    /// readback.
    #[allow(clippy::too_many_arguments)]
    fn submit_braw(
        &self,
        pipelines: &GpuPipelines,
        coefficients: &Coefficients,
        params: &CameraParams,
        crop: Rect,
        band_rows: usize,
        buffers: &[wgpu::Buffer; BUFFERS],
        frame: &mut crate::profile::Frame,
    ) -> Result<Submitted> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Blackmagic RAW develop"),
            });
        frame.stamp(&mut encoder, 0);
        // Under the GPU lock: its rayon upload runs on the host pool.
        self.host(|| {
            record_braw(
                &self.device,
                pipelines,
                &mut encoder,
                coefficients,
                params,
                crop,
                band_rows,
                &std::array::from_fn(|i| &buffers[i]),
            )
        })?;
        let plane = gpu::rgb_plane_bytes(crop);
        let readback = &buffers[READBACK];
        for (i, source) in buffers[RED..RED + 3].iter().enumerate() {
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
        })
    }

    /// Wait for a submitted frame's readback and copy its planes out.
    fn read_braw(
        &self,
        submitted: Submitted,
        frame: &mut crate::profile::Frame,
    ) -> Result<[Vec<f32>; 3]> {
        let Submitted {
            readback,
            submission,
            mapped,
            plane,
        } = submitted;
        let waiting = Instant::now();
        self.wait(submission)?;
        mapped
            .recv_timeout(Duration::from_secs(1))
            .context("Blackmagic RAW readback timeout")??;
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
        Ok(planes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AutoBackend, VulkanBackend};
    use braw_rs::fixtures::Fixture;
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

    /// The fixture directory, or None (the test skips) without it.
    fn fixtures() -> Option<std::path::PathBuf> {
        let dir = braw_rs::fixtures::dir();
        if dir.is_none() {
            eprintln!("BRAW_FIXTURES not set; skipping");
        }
        dir
    }

    /// A fixture frame's sample, its parameters for its analog gain and
    /// as-shot white balance, and its clip's crop.
    fn frame(dir: &std::path::Path, f: &Fixture) -> (Vec<u8>, CameraParams, Rect) {
        let sample = f.read(dir).unwrap();
        let header = parse_header(split_sample(&sample).unwrap().picture).unwrap();
        let camera = f.camera();
        let cc = camera.calibration(f.viewing_bmdgen as u8).unwrap();
        let frame_meta = braw_rs::FrameMetadata::parse(&sample).unwrap();
        let settings = frame_meta
            .as_ref()
            .map(braw_rs::PipelineSettings::from_frame_metadata)
            .unwrap_or_default();
        let gains = braw_rs::color::white_balance_gains(cc, settings.kelvin as f32, settings.tint);
        let gain = camera.analog_gain(frame_meta.as_ref(), &braw_rs::ClipMetadata::default());
        let params = camera.params(header.mode, gains, gain).unwrap();
        let crop = Rect {
            x: f.crop_origin[0] as usize,
            y: f.crop_origin[1] as usize,
            width: f.crop_size[0] as usize,
            height: f.crop_size[1] as usize,
        };
        (sample, params, crop)
    }

    /// The host's reconstruction and incomplete tile count.
    fn host(sample: &[u8], params: &CameraParams, crop: Rect) -> ([Vec<f32>; 3], usize) {
        let frame = braw_rs::decode_frame(sample).unwrap();
        let planes = braw_rs::reconstruct::interpolate(&frame, params).unwrap();
        let rgb = braw_rs::reconstruct::convert_planar(&planes, params, crop).unwrap();
        (rgb.planes, frame.incomplete_tiles.len())
    }

    fn assert_identical(gpu: &DecoderPlanes, host: &([Vec<f32>; 3], usize), what: &str) {
        assert_eq!(gpu.skipped_tiles, host.1, "{what}: incomplete tiles");
        for (c, (g, h)) in gpu.planes.iter().zip(&host.0).enumerate() {
            assert_eq!(g.len(), h.len(), "{what}: channel {c} length");
            let differ = g
                .iter()
                .zip(h)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(differ, 0, "{what}: channel {c} differs in {differ} samples");
        }
    }

    fn develop(
        gpu: &VulkanBackend,
        sample: &[u8],
        params: &CameraParams,
        crop: Rect,
        rows: Option<usize>,
    ) -> Option<DecoderPlanes> {
        let mut route = Route::default();
        let planes = gpu
            .develop_braw(sample, params, crop, rows, &mut route)
            .unwrap();
        if planes.is_some() {
            assert!(route.gpu.is_some());
        }
        planes
    }

    /// Every fixture frame, of every camera and codec layout, reconstructs
    /// on the GPU bit for bit as on the host, and the lattice frames do in
    /// any band height. Frames that do not fit the device are left to the
    /// host; most must fit.
    #[test]
    fn fixture_frames_match_the_host() {
        let (Some(gpu), Some(dir)) = (gpu(), fixtures()) else {
            return;
        };
        let mut taken = 0;
        for f in &braw_rs::fixtures::FIXTURES {
            let (sample, params, crop) = frame(&dir, f);
            let Some(planes) = develop(&gpu, &sample, &params, crop, None) else {
                eprintln!("{}: left to the host", f.name);
                continue;
            };
            taken += 1;
            let expected = host(&sample, &params, crop);
            assert_identical(&planes, &expected, f.name);
            if params.method == braw_rs::reconstruct::ChromaMethod::Lattice {
                for rows in [64, 48] {
                    let banded = develop(&gpu, &sample, &params, crop, Some(rows))
                        .expect("the GPU takes the frame");
                    assert_identical(&banded, &expected, &format!("{} in {rows} rows", f.name));
                }
            }
        }
        assert!(
            taken * 4 >= braw_rs::fixtures::FIXTURES.len() * 3,
            "only {taken} frames fit"
        );
        // The lease came back to the arena, and the next frame reuses it.
        assert!(gpu.retained_bytes() > 0);
    }

    /// A sample cut short decodes as far as its data goes, with the same
    /// incomplete tiles and values as on the host.
    #[test]
    fn a_cut_sample_matches_the_host() {
        let (Some(gpu), Some(dir)) = (gpu(), fixtures()) else {
            return;
        };
        let (sample, params, crop) = frame(&dir, braw_rs::fixtures::find("pocket4k").unwrap());
        let cut = &sample[..sample.len() * 2 / 3];
        let expected = host(cut, &params, crop);
        assert!(expected.1 > 0, "the cut left every tile complete");
        let planes = develop(&gpu, cut, &params, crop, None).unwrap();
        assert_identical(&planes, &expected, "cut");
    }

    /// A frame that does not fit the GPU memory limit, even in the
    /// shortest bands, is left to the host; one that fits only in shorter
    /// bands gets them.
    #[test]
    fn the_memory_limit_shortens_bands_then_declines() {
        let (Some(base), Some(dir)) = (gpu(), fixtures()) else {
            return;
        };
        // a lattice frame: only its scratch shrinks with the band
        let (sample, params, crop) =
            frame(&dir, braw_rs::fixtures::find("ump12k_headlight").unwrap());
        let header = parse_header(split_sample(&sample).unwrap().picture).unwrap();
        let limits = &base.limits;
        let shape = FrameShape::new(&header, Scale::Full);
        let whole = gpu::default_band_rows(&shape, &params, crop, limits);
        let full = footprint(&header, &params, crop, whole, limits, Scale::Full).bytes;
        let banded = footprint(&header, &params, crop, MIN_BAND_ROWS, limits, Scale::Full).bytes;
        assert!(banded < full);
        let gpu = base.with_memory_limit(banded as usize).unwrap();
        let (rows, _, _) = gpu
            .braw_plan(&header, &params, crop, None, None, Scale::Full)
            .unwrap();
        assert!((MIN_BAND_ROWS..whole).contains(&rows), "{rows}");
        let expected = host(&sample, &params, crop);
        assert_identical(
            &develop(&gpu, &sample, &params, crop, None).unwrap(),
            &expected,
            "banded",
        );
        let gpu = gpu.with_memory_limit(banded as usize - 1).unwrap();
        assert!(develop(&gpu, &sample, &params, crop, None).is_none());
        // Through the auto backend, the host then decodes it.
        let auto = AutoBackend::with_gpu(Some(gpu));
        let mut route = Route::default();
        let planes = auto
            .try_develop_braw(&sample, &params, crop, &mut route)
            .unwrap();
        assert!(planes.is_none());
        assert_eq!(route.ran, vkraw_core::trace::Ran::Cpu);
    }

    /// A frame the crate refuses (here a crop outside its picture) fails
    /// as the frame's: the auto backend leaves it to the host and keeps
    /// the GPU for the next frame.
    #[test]
    fn a_refused_frame_keeps_the_gpu() {
        let (Some(gpu), Some(dir)) = (gpu(), fixtures()) else {
            return;
        };
        let (sample, params, crop) = frame(&dir, braw_rs::fixtures::find("pocket4k").unwrap());
        let outside = Rect {
            x: crop.x + 64,
            ..crop
        };
        let mut route = Route::default();
        let error = gpu
            .develop_braw(&sample, &params, outside, None, &mut route)
            .unwrap_err();
        assert_eq!(crate::classify(&error), crate::Failure::Frame, "{error:#}");
        let auto = AutoBackend::with_gpu(Some(gpu));
        let mut route = Route::default();
        let declined = auto
            .try_develop_braw(&sample, &params, outside, &mut route)
            .unwrap();
        assert!(declined.is_none());
        assert!(route.note.is_some());
        let mut route = Route::default();
        let planes = auto
            .try_develop_braw(&sample, &params, crop, &mut route)
            .unwrap()
            .expect("the GPU stays enabled");
        assert_eq!(route.ran, vkraw_core::trace::Ran::Gpu);
        assert!(route.gpu.is_some());
        assert_identical(&planes, &host(&sample, &params, crop), "after the failure");
    }

    /// Every `.braw` file under `root`, following links, sorted.
    fn dataset_clips(root: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut clips = Vec::new();
        let mut dirs = vec![root.to_path_buf()];
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    dirs.push(path);
                } else if path
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("braw"))
                {
                    clips.push(path);
                }
            }
        }
        clips.sort();
        clips
    }

    /// Real clips, when `VKRAW_BRAW_DATASET` names a directory of them: the
    /// first frame of one clip per camera and codec layout decodes through
    /// the source on the GPU to the CPU backend's frame bit for bit.
    #[test]
    fn dataset_frames_match_the_host() {
        use vkraw_core::{
            backend::CpuBackend,
            image::OrientOptions,
            raw::{DecodeRequest, Decoded, Normalize, Samples},
            source::{self, FrameSource},
        };
        let Some(root) = std::env::var_os("VKRAW_BRAW_DATASET") else {
            return;
        };
        let Some(gpu) = gpu() else { return };
        let request = || DecodeRequest {
            normalize: Normalize::Yes,
            orient: OrientOptions::default(),
            samples: Samples::Mosaic,
        };
        let decode = |path: &std::path::Path, backend: &dyn ComputeBackend| {
            let mut route = Route::default();
            let start = Instant::now();
            let decoded = source::decode_on(
                &FrameSource::clip_frame(path, 0),
                request(),
                backend,
                &mut route,
            )
            .unwrap();
            let Decoded::Rgb(rgb) = decoded else {
                panic!("a Blackmagic RAW frame is RGB")
            };
            (rgb, route, start.elapsed())
        };
        let mut seen = std::collections::BTreeSet::new();
        for path in dataset_clips(root.as_ref()) {
            let Ok(mut clip) = braw_rs::Clip::open(&path) else {
                continue;
            };
            let camera = braw_rs::Camera::from_clip(&clip);
            if camera.sensor().is_none() {
                continue;
            }
            let sample = clip.read_frame(0).unwrap();
            let mode = parse_header(split_sample(&sample).unwrap().picture)
                .unwrap()
                .mode;
            if !seen.insert((camera.camera_type().to_owned(), format!("{mode:?}"))) {
                continue;
            }
            let what = format!("{} ({}, {mode:?})", path.display(), camera.camera_type());
            let (host, _, host_time) = decode(&path, &CpuBackend);
            let (developed, route, gpu_time) = decode(&path, &gpu);
            eprintln!("{what}: CPU {host_time:.1?}, GPU {gpu_time:.1?}");
            assert_eq!(route.ran, vkraw_core::trace::Ran::Gpu, "{what}");
            assert_eq!(developed.demosaic, format!("{} (GPU)", host.demosaic));
            assert_eq!(
                developed.metadata.warnings, host.metadata.warnings,
                "{what}"
            );
            for (c, (g, h)) in developed
                .rgb
                .planes()
                .iter()
                .zip(host.rgb.planes())
                .enumerate()
            {
                assert!(
                    g.data()
                        .iter()
                        .zip(h.data())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{what}: channel {c} differs"
                );
            }
        }
        assert!(!seen.is_empty(), "no clip of a known camera in the dataset");
    }

    /// What a deferred develop must equal: the host's reconstruction,
    /// normalized by `levels` as the host's decode normalizes it, coloured
    /// as the host colours it and turned to `orientation`.
    fn host_developed(
        planes: &[Vec<f32>; 3],
        crop: Rect,
        (black, white): (f32, f32),
        color: &vkraw_core::color::processing::PixelColor,
        orientation: vkraw_core::image::Orientation,
    ) -> vkraw_core::image::RgbImage<vkraw_core::image::Linear> {
        use vkraw_core::image::{Plane, RgbImage, Size};
        let size = Size::new(crop.width, crop.height).unwrap();
        let planes = planes.each_ref().map(|p| {
            Plane::from_fn_oriented(size, orientation, |x, y| {
                (p[y * size.width + x] - black) / (white - black)
            })
        });
        let mut rgb = RgbImage::from_planes(planes).unwrap();
        color.apply(&mut rgb).unwrap();
        rgb
    }

    /// Every fixture frame developed in one submission, decode to output,
    /// equals the host's decode, normalization and colour within the GPU's
    /// division rounding, in f32 and half output and in turned orientations;
    /// the lease declares what the develop takes.
    #[test]
    fn deferred_develops_match_the_host_develop() {
        use vkraw_core::{
            backend::{Developed, Output},
            color::processing::PixelColor,
            image::{HalfRgbImage, Orientation},
        };
        let (Some(gpu), Some(dir)) = (gpu(), fixtures()) else {
            return;
        };
        let color = PixelColor {
            gains: [1.9, 1., 1.4],
            matrix: [
                [1.62, -0.48, -0.14],
                [-0.21, 1.37, -0.16],
                [0.04, -0.33, 1.29],
            ],
        };
        let levels = |params: &CameraParams| (params.black, 65535.);
        let mut taken = 0;
        let mut worst = 0f32;
        for (i, f) in braw_rs::fixtures::FIXTURES.iter().enumerate() {
            let (sample, params, crop) = frame(&dir, f);
            // Every orientation in turn, to keep the run short.
            let orientation = Orientation(1 + (i % 8) as u8);
            let (planes, incomplete) = host(&sample, &params, crop);
            let expected = host_developed(&planes, crop, levels(&params), &color, orientation);
            drop(planes);
            for output in [Output::Float, Output::Half] {
                let mut route = Route::default();
                let develop = crate::decoded::Develop {
                    orientation,
                    color: &color,
                    output: output.clone(),
                    correction: None,
                    post: None,
                };
                let coefficients =
                    braw_rs::decoder::decode_coefficients_scaled(&sample, Scale::Full).unwrap();
                let Some(developed) = gpu
                    .develop_braw_deferred(
                        &coefficients,
                        &params,
                        crop,
                        Scale::Full,
                        levels(&params),
                        develop,
                        None,
                        &mut route,
                    )
                    .unwrap()
                else {
                    eprintln!("{}: left to the host", f.name);
                    continue;
                };
                assert!(route.gpu.is_some());
                taken += 1;
                assert_eq!(developed.skipped_tiles, incomplete);
                match developed.developed {
                    Developed::Rgb(rgb) => {
                        assert_eq!(output, Output::Float);
                        assert_eq!(rgb.size(), expected.size(), "{}", f.name);
                        for (a, b) in rgb.planes().iter().zip(expected.planes()) {
                            for (a, b) in a.data().iter().zip(b.data()) {
                                let error = (a - b).abs() / b.abs().max(1.);
                                worst = worst.max(error);
                                assert!(error <= 1e-6, "{}: {a} against {b}", f.name);
                            }
                        }
                    }
                    Developed::Gpu(_) | Developed::Video(_) => unreachable!("RGB output requested"),
                    Developed::Half(half) => {
                        assert_eq!(output, Output::Half);
                        let expected = HalfRgbImage::from_rgb(&expected);
                        assert_eq!(half.size(), expected.size(), "{}", f.name);
                        for (a, b) in half.planes().iter().zip(expected.planes()) {
                            // One binary16 step where the division rounds
                            // a sample across a rounding boundary; a sum
                            // near zero may change sign.
                            let off = a
                                .iter()
                                .zip(b)
                                .filter(|&(&a, &b)| {
                                    let (a, b) = (f16_value(a), f16_value(b));
                                    (a - b).abs() > b.abs().max(1. / 16384.) / 1024. + 1e-7
                                })
                                .count();
                            assert_eq!(off, 0, "{}: {off} samples beyond one step", f.name);
                        }
                    }
                }
            }
        }
        eprintln!("worst relative difference {worst:.2e}");
        assert!(
            taken * 4 >= braw_rs::fixtures::FIXTURES.len() * 2 * 3,
            "only {taken} develops fit"
        );
    }

    /// The post-filter of a deferred develop runs on the device as on the
    /// host: the decoded planes encoded to the transfer, filtered, decoded,
    /// then coloured; in a turned orientation too, which the filter
    /// commutes with.
    #[test]
    fn a_filtered_deferred_develop_matches_the_host_filter() {
        use vkraw_core::{
            backend::{Developed, Output},
            color::processing::PixelColor,
            image::Orientation,
            postfilter::{PostFilter, RgbPostFilter},
            transfer::{BuiltinTransfer, LINEAR, LOG},
        };
        let (Some(gpu), Some(dir)) = (gpu(), fixtures()) else {
            return;
        };
        let color = PixelColor {
            gains: [1.9, 1., 1.4],
            matrix: [
                [1.62, -0.48, -0.14],
                [-0.21, 1.37, -0.16],
                [0.04, -0.33, 1.29],
            ],
        };
        let identity = PixelColor {
            gains: [1.; 3],
            matrix: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        };
        let f = braw_rs::fixtures::find("pocket4k").unwrap();
        let (sample, params, crop) = frame(&dir, f);
        let levels = (params.black, 65535.);
        let (planes, _) = host(&sample, &params, crop);
        let filter = PostFilter::new(0.3).unwrap();
        for (orientation, curve, builtin) in [
            (
                Orientation::IDENTITY,
                &LOG as &'static dyn vkraw_core::transfer::DemosaicTransfer,
                BuiltinTransfer::Log,
            ),
            (Orientation(6), &LINEAR, BuiltinTransfer::Linear),
        ] {
            let post = RgbPostFilter {
                filter,
                transfer: curve,
            };
            let unfiltered = host_developed(&planes, crop, levels, &identity, orientation);
            let mut expected = post.apply(unfiltered);
            color.apply(&mut expected).unwrap();
            let develop = crate::decoded::Develop {
                orientation,
                color: &color,
                output: Output::Float,
                correction: None,
                post: Some((filter, builtin)),
            };
            let coefficients =
                braw_rs::decoder::decode_coefficients_scaled(&sample, Scale::Full).unwrap();
            let developed = gpu
                .develop_braw_deferred(
                    &coefficients,
                    &params,
                    crop,
                    Scale::Full,
                    levels,
                    develop,
                    None,
                    &mut Route::default(),
                )
                .unwrap()
                .expect("the frame fits");
            let Developed::Rgb(rgb) = developed.developed else {
                unreachable!("host output requested");
            };
            assert_eq!(rgb.size(), expected.size());
            let mut worst = 0f32;
            for (a, b) in rgb.planes().iter().zip(expected.planes()) {
                for (a, b) in a.data().iter().zip(b.data()) {
                    worst = worst.max((a - b).abs() / b.abs().max(1.));
                }
            }
            eprintln!(
                "{} {orientation:?}: worst relative difference {worst:.2e}",
                curve.name()
            );
            assert!(worst <= 1e-5, "{}: {worst:e}", curve.name());
        }
    }

    /// RHI on parked RGB: the decode parked turned, its gathered tiles the
    /// host decode's (normalized and turned) within the division's
    /// rounding, zeros elsewhere; RHI on those tiles and the parked copy
    /// patched with it develops as RHI on the whole host frame does, in
    /// several orientations. The lease declarations hold (a test build
    /// asserts them).
    #[test]
    fn a_parked_develop_with_rhi_matches_the_whole_frame_repair() {
        use vkraw_core::{
            backend::{ComputeBackend, Developed, Output, RgbHotTiles},
            color::processing::PixelColor,
            highlight::{HighlightReconstruction, Solver, rhi::RHI},
            image::Orientation,
        };
        let (Some(gpu), Some(dir)) = (gpu(), fixtures()) else {
            return;
        };
        let color = PixelColor {
            gains: [1.9, 1., 1.4],
            matrix: [
                [1.62, -0.48, -0.14],
                [-0.21, 1.37, -0.16],
                [0.04, -0.33, 1.29],
            ],
        };
        let identity = PixelColor {
            gains: [1.; 3],
            matrix: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        };
        let mut worst = 0f32;
        for (name, orientation) in [
            ("pocket4k", Orientation::IDENTITY),
            ("pocket4k", Orientation(6)),
            ("cc6k_c116", Orientation(3)),
        ] {
            let f = braw_rs::fixtures::find(name).unwrap();
            let (sample, params, crop) = frame(&dir, f);
            let levels = (params.black, 65535.);
            let (planes, _) = host(&sample, &params, crop);
            let whole = host_developed(&planes, crop, levels, &identity, orientation);
            drop(planes);
            // A clip low enough that the fixture's frame has highlights.
            let clip = 0.3;
            let fraction = RHI.sparse_rgb_fraction().unwrap();
            let tiles = RgbHotTiles {
                size: whole.size(),
                tile: 32,
                thresholds: [clip * fraction * 0.999; 3],
                grow: 2,
            };
            let coefficients =
                braw_rs::decoder::decode_coefficients_scaled(&sample, Scale::Full).unwrap();
            let mut route = Route::default();
            let parked = gpu
                .decode_braw_deferred(
                    &coefficients,
                    &params,
                    crop,
                    Scale::Full,
                    levels,
                    crate::decoded::Finish::Park(orientation),
                    None,
                    &mut route,
                )
                .unwrap()
                .and_then(crate::decoded::Finished::parked)
                .expect("the frame parks");
            let mut gathered = gpu
                .try_gather_rgb_tiles(&parked.resident, &tiles, &mut route)
                .unwrap()
                .expect("the parked RGB is there");
            let expected = tiles.gather(&whole).unwrap();
            for (a, b) in gathered.planes().iter().zip(expected.planes()) {
                for (a, b) in a.data().iter().zip(b.data()) {
                    assert!(
                        (a - b).abs() <= b.abs().max(1.) * 1e-6,
                        "{name}: {a} vs {b}"
                    );
                }
            }
            let solver = Solver::new(&gpu);
            let clipping = [Some(clip); 3];
            let mut sites = Vec::new();
            RHI.apply_rgb_recorded(
                &mut gathered,
                vkraw_core::image::Rect::full(whole.size()),
                clipping,
                color.gains,
                &solver,
                &mut sites,
            )
            .unwrap();
            assert!(sites.len() > 100, "{name}: {} sites repaired", sites.len());
            let mut resident = parked.resident;
            resident.record(sites);
            let developed = gpu
                .try_develop_parked_rgb(
                    &resident,
                    &gathered,
                    &color,
                    Output::Float,
                    None,
                    None,
                    &mut route,
                )
                .unwrap()
                .expect("the parked RGB develops");
            let mut repaired = whole;
            let area = vkraw_core::image::Rect::full(repaired.size());
            RHI.apply_rgb(&mut repaired, area, clipping, color.gains, &solver)
                .unwrap();
            color.apply(&mut repaired).unwrap();
            let Developed::Rgb(rgb) = developed.developed else {
                unreachable!("host output requested");
            };
            for (a, b) in rgb.planes().iter().zip(repaired.planes()) {
                for (a, b) in a.data().iter().zip(b.data()) {
                    worst = worst.max((a - b).abs() / b.abs().max(1.));
                }
            }
        }
        eprintln!("worst relative difference {worst:.2e}");
        assert!(worst <= 1e-5, "{worst:e}");
    }

    /// A deferred develop asked for a movie's Y'CbCr codes returns what the
    /// same develop's half readback converts to on the host, cropped and
    /// turned, 4:2:2 and 4:4:4.
    #[test]
    fn a_deferred_video_develop_matches_its_half_readback_converted() {
        use vkraw_core::color::output::Transform;
        use vkraw_core::{
            backend::{Developed, Output, VideoOutput},
            color::{
                curve::{Curve, CurveTable},
                processing::PixelColor,
            },
            develop::DevelopedPixels,
            image::{Orientation, Rect},
            prores::{
                ColorTags, FrameRate,
                encode::{Profile, Settings, VideoTarget, convert},
            },
        };
        let (Some(gpu), Some(dir)) = (gpu(), fixtures()) else {
            return;
        };
        let color = PixelColor {
            gains: [1.9, 1., 1.4],
            matrix: [
                [1.62, -0.48, -0.14],
                [-0.21, 1.37, -0.16],
                [0.04, -0.33, 1.29],
            ],
        };
        let f = braw_rs::fixtures::find("pocket4k").unwrap();
        let (sample, params, crop) = frame(&dir, f);
        let levels = (params.black, 65535.);
        let coefficients =
            braw_rs::decoder::decode_coefficients_scaled(&sample, Scale::Full).unwrap();
        let develop = |orientation, output| {
            let develop = crate::decoded::Develop {
                orientation,
                color: &color,
                output,
                correction: None,
                post: None,
            };
            gpu.develop_braw_deferred(
                &coefficients,
                &params,
                crop,
                Scale::Full,
                levels,
                develop,
                None,
                &mut Route::default(),
            )
            .unwrap()
            .expect("the frame fits")
            .developed
        };
        let codes = |b: &[u8]| -> Vec<u16> {
            b.as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect()
        };
        let (mut samples, mut differ) = (0usize, 0usize);
        for (orientation, profile) in [
            (Orientation::IDENTITY, Profile::Hq),
            (Orientation(6), Profile::P4444),
            (Orientation(3), Profile::Hq),
        ] {
            let settings = Settings {
                profile,
                rate: FrameRate::new(24, 1).unwrap(),
                tags: ColorTags {
                    primaries: 1,
                    transfer: 1,
                    matrix: 1,
                },
                pixel_aspect: vkraw_core::image::PixelAspect::Auto,
                framing: vkraw_core::framing::Framing::default(),
                capture_time: false,
            };
            let target = std::sync::Arc::new(VideoTarget::new(
                std::sync::Arc::new(Transform {
                    curve: CurveTable::new(Curve::LogC3),
                    cube: None,
                }),
                &settings,
            ));
            let Developed::Half(half) = develop(orientation, Output::Half) else {
                panic!("half readback")
            };
            let output = half.size();
            let cropped = Rect {
                x: 13,
                y: 6,
                width: output.width - 20,
                height: output.height - 9,
            };
            let host = convert(&DevelopedPixels::RgbHalf(half), cropped, &target).unwrap();
            let video = Output::Video(VideoOutput {
                target: target.clone(),
                crop: Some(cropped),
            });
            let Developed::Video(device) = develop(orientation, video) else {
                panic!("Y'CbCr codes")
            };
            assert_eq!((device.width, device.height), (host.width, host.height));
            for (p, (d, h)) in device.planes.iter().zip(&host.planes).enumerate() {
                assert_eq!(d.len(), h.len(), "{orientation:?} plane {p}");
                for (i, (d, h)) in codes(d).into_iter().zip(codes(h)).enumerate() {
                    assert!(
                        d.abs_diff(h) <= 1,
                        "{orientation:?} plane {p} sample {i}: {d} vs {h}"
                    );
                    differ += usize::from(d != h);
                    samples += 1;
                }
            }
        }
        eprintln!("{differ} of {samples} codes differ by one");
        assert!(
            differ * 1000 <= samples,
            "{differ} of {samples} codes differ"
        );
    }

    /// The value of binary16 `bits`.
    fn f16_value(bits: u16) -> f32 {
        let sign = if bits & 0x8000 != 0 { -1. } else { 1. };
        let exponent = i32::from((bits >> 10) & 0x1f);
        let mantissa = f32::from(bits & 0x3ff);
        sign * match exponent {
            0 => mantissa * 2f32.powi(-24),
            31 => f32::INFINITY,
            e => (1. + mantissa / 1024.) * 2f32.powi(e - 15),
        }
    }

    /// A deferred develop that does not fit the GPU memory limit, even in
    /// the shortest bands, is declined for the host.
    #[test]
    fn a_deferred_develop_beyond_the_memory_limit_is_declined() {
        use vkraw_core::{backend::Output, color::processing::PixelColor, image::Orientation};
        let (Some(gpu), Some(dir)) = (gpu(), fixtures()) else {
            return;
        };
        let (sample, params, crop) = frame(&dir, braw_rs::fixtures::find("pocket4k").unwrap());
        let gpu = gpu.with_memory_limit(1 << 20).unwrap();
        let color = PixelColor {
            gains: [1.; 3],
            matrix: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        };
        let develop = crate::decoded::Develop {
            orientation: Orientation::IDENTITY,
            color: &color,
            output: Output::Half,
            correction: None,
            post: None,
        };
        let mut route = Route::default();
        let coefficients =
            braw_rs::decoder::decode_coefficients_scaled(&sample, Scale::Full).unwrap();
        let developed = gpu
            .develop_braw_deferred(
                &coefficients,
                &params,
                crop,
                Scale::Full,
                (params.black, 65535.),
                develop,
                None,
                &mut route,
            )
            .unwrap();
        assert!(developed.is_none());
    }

    /// Two deferred develops run at once only while two of the frame's GPU
    /// budgets fit the memory limit.
    #[test]
    fn deferred_frames_take_two_lanes_when_two_budgets_fit() {
        use vkraw_core::{backend::ComputeBackend, image::Size};
        let (Some(gpu), Some(dir)) = (gpu(), fixtures()) else {
            return;
        };
        let (sample, params, crop) = frame(&dir, braw_rs::fixtures::find("pocket4k").unwrap());
        let coefficients =
            braw_rs::decoder::decode_coefficients_scaled(&sample, Scale::Full).unwrap();
        let black = params.black;
        let job = vkraw_core::backend::DecodeJob::Braw {
            sample: sample.into(),
            coefficients: std::sync::Arc::new(coefficients),
            scale: Scale::Full,
            params,
            crop,
            black,
            white: 65535.,
        };
        let size = Size::new(crop.width, crop.height).unwrap();
        let budget = gpu.deferred_budget(&job, size, false, false).unwrap() as usize;
        let lanes = |limit| {
            let gpu = VulkanBackend::new()
                .unwrap()
                .with_memory_limit(limit)
                .unwrap();
            gpu.deferred_lanes(&job, size, false, false, false)
        };
        assert_eq!(lanes(2 * budget), 2);
        assert_eq!(lanes(2 * budget - 1), 1);
        // A lateral CA correction's workspace counts too.
        let lateral = gpu.deferred_budget(&job, size, true, false).unwrap() as usize;
        assert!(lateral > budget);
        assert_eq!(
            VulkanBackend::new()
                .unwrap()
                .with_memory_limit(2 * budget)
                .unwrap()
                .deferred_lanes(&job, size, true, false, false),
            1
        );
    }
}
