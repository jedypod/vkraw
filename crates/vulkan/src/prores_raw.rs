//! ProRes RAW mosaics decoded on the GPU by `proresraw_rs`
//! ([`vkraw_core::backend::ComputeBackend::try_decode_mosaic`]): the
//! crate's decode records into buffers of a lease, then one pass looks each
//! visible sensel's code value up in a table of the host's linearization
//! and normalization and writes the mosaic in its orientation. The mosaic is
//! read back for the host stages and parked in the arena, so the frame's
//! demosaic claims it instead of uploading it ([`crate::resident`]).
//!
//! The crate's decode is bit for bit the host's except that its transform's
//! column pass may be fused into multiply-adds by a driver, which can move a
//! few code values by one; the lookup itself adds no rounding.
use crate::{
    arena::{Footprint, Request},
    gpu,
};
use anyhow::{Context, Result, ensure};
use proresraw_rs::{
    FrameHeader,
    gpu::{BufferRequest, DecodeBuffers, GpuError, GpuPipelines},
};
use std::time::{Duration, Instant};
use vkraw_core::{
    backend::{ClipSampling, DecodedMosaic, ParkedMosaic, Resident},
    image::{Orientation, Plane, Size},
    trace::Route,
};

/// The owner of the operation's leases.
const OWNER: &str = "ProRes RAW decode";
/// Timestamps of a timed call: the start and the end of its work.
const QUERIES: u32 = 2;
/// The decode's six buffers, the table, the mosaic, the readback (of the
/// mosaic, or of the clip estimator's samples) and the samples.
const BUFFERS: usize = 10;
const TABLE: usize = 6;
const MOSAIC: usize = 7;
const READBACK: usize = 8;
const SAMPLES: usize = 9;
/// The uploaded buffers: the decode's parameters, packet, streams and
/// skipped squares, and the table.
const UPLOADED: [usize; 5] = [0, 1, 2, 4, TABLE];
const WORKGROUP: u32 = 256;

pub(crate) struct Pipelines {
    decode: GpuPipelines,
    layout: wgpu::BindGroupLayout,
    mosaic: wgpu::ComputePipeline,
    levels_layout: wgpu::BindGroupLayout,
    levels: wgpu::ComputePipeline,
    sampling_layout: wgpu::BindGroupLayout,
    sampling: wgpu::ComputePipeline,
}

/// What a parked decode samples for the clip estimate: nothing (an area too
/// small to sample), or `sampling`.
#[derive(Clone, Copy)]
enum Sampling<'a> {
    None,
    Clip(&'a ClipSampling),
}

/// Every buffer a frame with `header` in a packet of `packet_len` bytes
/// takes to decode a mosaic of `pixels` sensels: the decode's, in
/// [`DecodeBuffers`] order, then the table, the mosaic and its readback.
/// With `samples` bytes of the clip estimator's samples, those are read
/// back instead of the mosaic.
fn footprint(
    header: &FrameHeader,
    packet_len: usize,
    pixels: u64,
    clip_samples: Option<u64>,
) -> Footprint<BUFFERS> {
    use wgpu::BufferUsages as U;
    let request = |r: BufferRequest| Request {
        label: r.label,
        bytes: r.bytes,
        usage: r.usage,
    };
    let [params, packet, streams, coefs, skipped, samples] =
        proresraw_rs::gpu::decode_footprint(header, packet_len)
            .requests()
            .map(request);
    Footprint::new([
        params,
        packet,
        streams,
        coefs,
        skipped,
        samples,
        Request {
            label: "ProRes RAW table",
            bytes: 65536 * 4,
            usage: U::STORAGE | U::COPY_DST,
        },
        // As the axial CA pass's mosaic, so the demosaic may claim it.
        Request {
            label: "ProRes RAW mosaic",
            bytes: pixels * 4,
            usage: U::STORAGE | U::COPY_SRC | U::COPY_DST,
        },
        Request {
            label: "ProRes RAW readback",
            bytes: clip_samples.unwrap_or(pixels * 4),
            usage: U::COPY_DST | U::MAP_READ,
        },
        Request {
            label: "ProRes RAW clip samples",
            bytes: clip_samples.unwrap_or(4),
            usage: U::STORAGE | U::COPY_SRC | U::COPY_DST,
        },
    ])
}

/// Bytes of `count` clip samples and their flat bits.
fn sample_bytes(count: usize) -> u64 {
    (count + count.div_ceil(32)) as u64 * 4
}

/// What a decode reads back: the mosaic, or (its mosaic only parked) the
/// clip estimator's samples.
enum Readback {
    Mosaic(Plane),
    Samples(Option<vkraw_core::highlight::clipping::Samples>),
}

/// A failure of the crate: a malformed frame is the frame's, which the host
/// then reports in its own words; anything else is the GPU's.
fn gpu_error(error: GpuError) -> anyhow::Error {
    match error {
        GpuError::Format(error) => crate::FrameError(format!("ProRes RAW frame: {error}")).into(),
        error => anyhow::Error::new(error).context("ProRes RAW on the GPU"),
    }
}

impl super::VulkanBackend {
    /// [`vkraw_core::backend::ComputeBackend::try_decode_mosaic`] for a
    /// ProRes RAW frame: the normalized mosaic of `size` in `orientation`,
    /// read back and parked, or None when the frame does not fit the
    /// device's limits or the GPU memory limit, which leaves it to the host.
    pub(crate) fn gpu_decode_prores_raw(
        &self,
        packet: &[u8],
        header: &FrameHeader,
        table: &[f32],
        size: Size,
        orientation: Orientation,
        route: &mut Route,
    ) -> Result<Option<DecodedMosaic>> {
        let decoded =
            self.decode_prores_raw(packet, header, table, (size, orientation), None, route)?;
        Ok(
            decoded.map(|(readback, parked, skipped_tiles)| match readback {
                Readback::Mosaic(plane) => DecodedMosaic {
                    plane,
                    resident: parked.map(Resident::new),
                    skipped_tiles,
                },
                Readback::Samples(_) => unreachable!("the mosaic was asked for"),
            }),
        )
    }

    /// [`vkraw_core::backend::ComputeBackend::try_park_mosaic`] for a ProRes
    /// RAW frame: the mosaic parked, only `sampling`'s samples read back;
    /// None when the frame does not fit or the mosaic could not be parked.
    pub(crate) fn gpu_park_prores_raw(
        &self,
        packet: &[u8],
        header: &FrameHeader,
        table: &[f32],
        (size, orientation): (Size, Orientation),
        sampling: Option<&ClipSampling>,
        route: &mut Route,
    ) -> Result<Option<ParkedMosaic>> {
        let sampling = sampling.map_or(Sampling::None, Sampling::Clip);
        let decoded = self.decode_prores_raw(
            packet,
            header,
            table,
            (size, orientation),
            Some(sampling),
            route,
        )?;
        Ok(decoded.and_then(|(readback, parked, skipped_tiles)| {
            let Readback::Samples(samples) = readback else {
                unreachable!("only samples were asked for");
            };
            Some(ParkedMosaic {
                resident: Resident::sparse(parked?),
                samples,
                skipped_tiles,
            })
        }))
    }

    /// The decode, its readback (the mosaic, or with `parking` only the clip
    /// samples it asks for), the name of the parked mosaic and the skipped
    /// tiles.
    fn decode_prores_raw(
        &self,
        packet: &[u8],
        header: &FrameHeader,
        table: &[f32],
        (size, orientation): (Size, Orientation),
        parking: Option<Sampling<'_>>,
        route: &mut Route,
    ) -> Result<Option<(Readback, Option<u64>, usize)>> {
        ensure!(table.len() == 65536, "a table of every 16-bit code");
        ensure!(
            (usize::from(header.width), usize::from(header.height)) == (size.width, size.height),
            "the frame is {}x{}, the clip {}x{}",
            header.width,
            header.height,
            size.width,
            size.height
        );
        let pixels = size.pixels() as u64;
        let grid = match parking {
            Some(Sampling::Clip(sampling)) => {
                let (bx, by) = sampling.grid.blocks();
                Some((sampling, bx, by))
            }
            _ => None,
        };
        let samples = parking.map(|_| sample_bytes(grid.map_or(0, |(_, bx, by)| 4 * bx * by)));
        let footprint = footprint(header, packet.len(), pixels, samples);
        let limits = &self.limits;
        let binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        // Stream offsets are addressed in bits with 32-bit arithmetic.
        let fits = footprint.requests.iter().all(|r| {
            r.bytes
                <= if r.usage.contains(wgpu::BufferUsages::STORAGE) {
                    binding
                } else {
                    limits.max_buffer_size
                }
        }) && footprint.requests[1].bytes <= u64::from(u32::MAX / 8);
        let limit = self
            .memory
            .limit(self.memory_policy, self.retained_bytes(), false);
        if !fits || usize::try_from(footprint.bytes).map_or(true, |bytes| bytes > limit) {
            return Ok(None);
        }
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
        let submitted = self.submit_prores_raw(
            pipelines,
            packet,
            header,
            table,
            (size, orientation),
            parking.map(|_| grid),
            &buffers,
            &mut frame,
        );
        let uploaded = UPLOADED.map(|i| footprint.requests[i].bytes as usize);
        frame.uploaded(recording, uploaded.iter().sum());
        let validation = pollster::block_on(self.device.pop_error_scope());
        let allocation = pollster::block_on(self.device.pop_error_scope());
        let submitted = match allocation.or(validation) {
            Some(error) => Err(anyhow::Error::new(error).context("ProRes RAW on the GPU")),
            None => submitted,
        };
        let (submission, mapped, skipped) = match submitted {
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
        let readback = self.read_prores_raw(
            &buffers[READBACK],
            submission,
            mapped,
            match parking {
                None => Err((size, orientation)),
                Some(_) => Ok(grid.map(|(_, bx, by)| 4 * bx * by)),
            },
            &mut frame,
        );
        let guard = self.lock_state("ProRes RAW return");
        frame.lock_wait(guard.wait());
        let state: &crate::State = &guard;
        let name = crate::resident::next_frame();
        let parked = if crate::keeps_buffers(&readback) {
            let tag = crate::resident::tag(name, pixels * 4, parking.is_some());
            let park = readback.is_ok().then_some((&buffers[MOSAIC], tag));
            self.restore_lease(state, lease, park)
        } else {
            drop(lease);
            false
        };
        self.publish(state);
        drop(buffers);
        let readback = readback?;
        route.gpu = Some(frame.detail());
        Ok(Some((readback, parked.then_some(name), skipped)))
    }

    /// The crate's pipelines and the lookup's, compiled on first use.
    fn prores_raw_pipelines(&self) -> Result<&Pipelines> {
        if let Some(pipelines) = self.prores_raw.get() {
            return Ok(pipelines);
        }
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let decode = GpuPipelines::new(&self.device);
        use gpu::Binding::{Read, Uniform, Write};
        let layout = gpu::layout(&self.device, "mosaic", &[Read, Read, Write, Uniform]);
        let [mosaic] = gpu::pipelines(
            &self.device,
            &layout,
            "mosaic",
            include_str!("mosaic.wgsl"),
            ["mosaic"],
        );
        let levels_layout = gpu::layout(
            &self.device,
            "levels",
            &[Read, Read, Write, Write, Write, Uniform],
        );
        let [levels] = gpu::pipelines(
            &self.device,
            &levels_layout,
            "levels",
            include_str!("levels.wgsl"),
            ["levels"],
        );
        let sampling_layout = gpu::layout(&self.device, "clip sampling", &[Read, Write, Uniform]);
        let [sampling] = gpu::pipelines(
            &self.device,
            &sampling_layout,
            "clip sampling",
            include_str!("sampling.wgsl"),
            ["sample"],
        );
        if let Some(error) = pollster::block_on(self.device.pop_error_scope()) {
            anyhow::bail!("ProRes RAW shader initialization failed: {error}");
        }
        Ok(self.prores_raw.get_or_init(|| Pipelines {
            decode,
            layout,
            mosaic,
            levels_layout,
            levels,
            sampling_layout,
            sampling,
        }))
    }

    /// Record the decode, the table's upload, the lookup and the mosaic's
    /// copy to the readback into one encoder, submit it and map the
    /// readback: the submission, the mapping's signal and the skipped
    /// tiles.
    #[allow(clippy::too_many_arguments)]
    fn submit_prores_raw(
        &self,
        pipelines: &Pipelines,
        packet: &[u8],
        header: &FrameHeader,
        table: &[f32],
        (size, orientation): (Size, Orientation),
        sampling: Option<Option<(&ClipSampling, usize, usize)>>,
        buffers: &[wgpu::Buffer; BUFFERS],
        frame: &mut crate::profile::Frame,
    ) -> Result<(wgpu::SubmissionIndex, crate::Mapped, usize)> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ProRes RAW decode"),
            });
        frame.stamp(&mut encoder, 0);
        let b = |i: usize| buffers[i].as_entire_buffer_binding();
        let info = pipelines
            .decode
            .record_decode(
                &self.device,
                &mut encoder,
                packet,
                &DecodeBuffers {
                    params: b(0),
                    packet: b(1),
                    streams: b(2),
                    coefs: b(3),
                    skipped: b(4),
                    samples: b(5),
                },
            )
            .map_err(gpu_error)?;
        self.queue
            .write_buffer(&buffers[TABLE], 0, bytemuck::cast_slice(table));
        let count = u32::try_from(size.pixels())?;
        let groups = count.div_ceil(WORKGROUP);
        let gx = groups.min(self.limits.max_compute_workgroups_per_dimension);
        let gy = groups.div_ceil(gx);
        let params: [u32; 8] = [
            count,
            gx * WORKGROUP,
            u32::from(orientation.0),
            u32::from(header.width),
            u32::from(header.height),
            u32::try_from(header.coded_width())?,
            0,
            0,
        ];
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ProRes RAW mosaic parameters"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&uniform, 0, bytemuck::cast_slice(&params));
        let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ProRes RAW mosaic"),
            layout: &pipelines.layout,
            entries: &[
                (0, &buffers[5]),
                (1, &buffers[TABLE]),
                (2, &buffers[MOSAIC]),
                (3, &uniform),
            ]
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }),
        });
        gpu::dispatch(
            &mut encoder,
            "ProRes RAW mosaic",
            &pipelines.mosaic,
            &bindings,
            &[],
            [gx, gy],
        );
        let bytes = match sampling {
            // The mosaic itself.
            None => {
                let bytes = size.pixels() as u64 * 4;
                encoder.copy_buffer_to_buffer(&buffers[MOSAIC], 0, &buffers[READBACK], 0, bytes);
                bytes
            }
            // Parked: only the clip samples, if any.
            Some(grid) => {
                let (n, bytes) = grid.map_or((0, 4), |(_, bx, by)| {
                    (4 * bx * by, sample_bytes(4 * bx * by))
                });
                if let Some((sampling, bx, by)) = grid {
                    encoder.clear_buffer(&buffers[SAMPLES], 0, Some(bytes));
                    self.record_clip_samples(
                        pipelines,
                        &mut encoder,
                        (&buffers[MOSAIC], &buffers[SAMPLES]),
                        orientation.output_size(size),
                        sampling,
                        (bx, by, n),
                    )?;
                    encoder.copy_buffer_to_buffer(
                        &buffers[SAMPLES],
                        0,
                        &buffers[READBACK],
                        0,
                        bytes,
                    );
                }
                bytes
            }
        };
        frame.stamp(&mut encoder, 1);
        if let Some(timestamps) = &frame.timestamps {
            timestamps.resolve(&mut encoder, QUERIES);
        }
        let submission = self.queue.submit([encoder.finish()]);
        if let Some(timestamps) = &mut frame.timestamps {
            timestamps.map();
        }
        let (tx, mapped) = std::sync::mpsc::sync_channel(1);
        buffers[READBACK]
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        Ok((submission, mapped, info.skipped_tiles.len()))
    }

    /// Record the clip estimator's sampling of `mosaic` (of `size`, output
    /// orientation) into `out`: `n` values of `bx` × `by` blocks, then their
    /// flat bits.
    fn record_clip_samples(
        &self,
        pipelines: &Pipelines,
        encoder: &mut wgpu::CommandEncoder,
        (mosaic, out): (&wgpu::Buffer, &wgpu::Buffer),
        size: Size,
        sampling: &ClipSampling,
        (bx, by, n): (usize, usize, usize),
    ) -> Result<()> {
        let blocks = u32::try_from(bx * by)?;
        let groups = blocks.div_ceil(WORKGROUP);
        let gx = groups
            .min(self.limits.max_compute_workgroups_per_dimension)
            .max(1);
        let gy = groups.div_ceil(gx).max(1);
        let words: [u32; 16] = [
            u32::try_from(size.width)?,
            u32::try_from(bx)?,
            u32::try_from(by)?,
            u32::try_from(sampling.grid.xs.start)?,
            u32::try_from(sampling.grid.ys.start)?,
            u32::try_from(n)?,
            gx * WORKGROUP,
            0,
            sampling.ranges[0].to_bits(),
            sampling.ranges[1].to_bits(),
            sampling.ranges[2].to_bits(),
            0,
            sampling.channels[0] as u32,
            sampling.channels[1] as u32,
            sampling.channels[2] as u32,
            sampling.channels[3] as u32,
        ];
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ProRes RAW clip sampling parameters"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&uniform, 0, bytemuck::cast_slice(&words));
        let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ProRes RAW clip sampling"),
            layout: &pipelines.sampling_layout,
            entries: &[(0, mosaic), (1, out), (2, &uniform)].map(|(binding, buffer)| {
                wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                }
            }),
        });
        gpu::dispatch(
            encoder,
            "clip sampling",
            &pipelines.sampling,
            &bindings,
            &[],
            [gx, gy],
        );
        Ok(())
    }

    /// Wait for a submitted frame's readback and copy it out: the mosaic of
    /// `Err((size, orientation))`, or `Ok(count)` clip samples (none when
    /// the area was too small to sample).
    fn read_prores_raw(
        &self,
        readback: &wgpu::Buffer,
        submission: wgpu::SubmissionIndex,
        mapped: crate::Mapped,
        what: std::result::Result<Option<usize>, (Size, Orientation)>,
        frame: &mut crate::profile::Frame,
    ) -> Result<Readback> {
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
        let readback_of = |bytes: u64| -> Vec<u32> {
            let mapped = readback.slice(..bytes).get_mapped_range();
            let words = bytemuck::cast_slice::<u8, u32>(&mapped).to_vec();
            drop(mapped);
            readback.unmap();
            words
        };
        let out = match what {
            Err((size, orientation)) => {
                let bytes = size.pixels() as u64 * 4;
                let mapped = readback.slice(..bytes).get_mapped_range();
                let (samples, _) = crate::readback::copy_plane(&mapped);
                drop(mapped);
                readback.unmap();
                Readback::Mosaic(Plane::new(orientation.output_size(size), samples)?)
            }
            Ok(None) => {
                readback_of(4);
                Readback::Samples(None)
            }
            Ok(Some(n)) => {
                let words = readback_of(sample_bytes(n));
                Readback::Samples(Some(vkraw_core::highlight::clipping::Samples {
                    values: words[..n].iter().map(|&w| f32::from_bits(w)).collect(),
                    flat: words[n..].to_vec(),
                }))
            }
        };
        frame.profile.host_copy_ms += copying.elapsed().as_secs_f64() * 1000.;
        Ok(out)
    }

    /// The buffers of a level develop of a `packet_len`-byte packet with
    /// `header` to planes of `size`, and their budget with a tail of `tail`
    /// bytes; None when a buffer exceeds a binding or the budget the memory
    /// limit.
    pub(crate) fn prores_level_plan(
        &self,
        header: &FrameHeader,
        packet_len: usize,
        scale: proresraw_rs::Scale,
        size: Size,
        tail: u64,
    ) -> Option<(Vec<Request>, u64)> {
        use wgpu::BufferUsages as U;
        let request = |r: BufferRequest| Request {
            label: r.label,
            bytes: r.bytes,
            usage: r.usage,
        };
        let decode = proresraw_rs::gpu::reduced_footprint(header, packet_len, scale)
            .requests()
            .map(request);
        let planes = Request {
            label: "ProRes RAW level plane",
            bytes: size.pixels() as u64 * 4,
            usage: U::STORAGE | U::COPY_SRC | U::COPY_DST,
        };
        let requests: Vec<Request> = decode
            .into_iter()
            .chain([
                Request {
                    label: "ProRes RAW table",
                    bytes: 65536 * 4,
                    usage: U::STORAGE | U::COPY_DST,
                },
                planes,
                planes,
                planes,
            ])
            .collect();
        let limits = &self.limits;
        let binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        // Stream offsets are addressed in bits with 32-bit arithmetic.
        let fits = requests.iter().all(|r| r.bytes <= binding)
            && requests[1].bytes <= u64::from(u32::MAX / 8);
        let budget = requests
            .iter()
            .map(|r| r.bytes)
            .fold(tail, u64::saturating_add);
        let limit = self
            .memory
            .limit(self.memory_policy, self.retained_bytes(), false);
        (fits && usize::try_from(budget).is_ok_and(|bytes| bytes <= limit))
            .then_some((requests, budget))
    }

    /// [`crate::decoded`]'s adapter for ProRes RAW at a decoder downscale
    /// level: proresraw_rs's reduced decode at `scale`, then one pass that
    /// looks each code up in `table` into three planes of `size`, as stored,
    /// then the develop's tail, in one submission. None when the frame does
    /// not fit the device's limits or the GPU memory limit.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn develop_prores_raw_level(
        &self,
        packet: &[u8],
        scale: proresraw_rs::Scale,
        table: &[f32],
        (size, stride): (Size, usize),
        develop: crate::decoded::Develop<'_>,
        route: &mut Route,
    ) -> Result<Option<vkraw_core::backend::GpuDeveloped>> {
        use wgpu::BufferUsages as U;
        ensure!(table.len() == 65536, "a table of every 16-bit code");
        let header =
            proresraw_rs::parse_header(packet).map_err(|e| gpu_error(GpuError::Format(e)))?;
        let plane = size.pixels() as u64 * 4;
        let Some(tail) = develop.tail_bytes(size, plane, &self.limits) else {
            return Ok(None);
        };
        let Some((requests, budget)) =
            self.prores_level_plan(&header, packet.len(), scale, size, tail)
        else {
            return Ok(None);
        };
        let pipelines = self.prores_raw_pipelines()?;
        // The decode's parameters, packet, streams and skipped squares, and
        // the table.
        let uploaded = [0, 1, 2, 4, TABLE]
            .map(|i| requests[i].bytes as usize)
            .iter()
            .sum();
        let developed = self.run_deferred(
            OWNER,
            &requests,
            budget,
            (size, plane),
            develop,
            |state, encoder, buffers| {
                let b = |i: usize| buffers[i].as_entire_buffer_binding();
                let info = pipelines
                    .decode
                    .record_decode_reduced(
                        &self.device,
                        encoder,
                        packet,
                        scale,
                        &DecodeBuffers {
                            params: b(0),
                            packet: b(1),
                            streams: b(2),
                            coefs: b(3),
                            skipped: b(4),
                            samples: b(5),
                        },
                    )
                    .map_err(gpu_error)?;
                self.queue
                    .write_buffer(&buffers[TABLE], 0, bytemuck::cast_slice(table));
                let count = u32::try_from(size.pixels())?;
                let groups = count.div_ceil(WORKGROUP);
                let gx = groups.min(self.limits.max_compute_workgroups_per_dimension);
                let gy = groups.div_ceil(gx);
                let parameters = self.workspace_upload(
                    state,
                    "ProRes RAW level parameters",
                    bytemuck::cast_slice(&[
                        u32::try_from(size.width)?,
                        u32::try_from(size.height)?,
                        u32::try_from(stride)?,
                        u32::try_from(proresraw_rs::gpu::reduced_plane_codes(&header, scale))?,
                        gx * WORKGROUP,
                        0,
                        0,
                        0,
                    ]),
                    U::UNIFORM,
                );
                let bindings = gpu::group(
                    self,
                    state,
                    &pipelines.levels_layout,
                    "ProRes RAW levels",
                    &[
                        &buffers[5],
                        &buffers[TABLE],
                        &buffers[TABLE + 1],
                        &buffers[TABLE + 2],
                        &buffers[TABLE + 3],
                        &parameters,
                    ],
                );
                gpu::dispatch(
                    encoder,
                    "ProRes RAW levels",
                    &pipelines.levels,
                    &bindings,
                    &[],
                    [gx, gy],
                );
                Ok(crate::decoded::Recorded {
                    planes: [TABLE + 1, TABLE + 2, TABLE + 3],
                    uploaded,
                    skipped_tiles: info.skipped_tiles.len(),
                })
            },
            route,
        )?;
        Ok(Some(developed))
    }
}
