//! Frame resource calculations, separate from live admission reservations.
use super::ScheduleOptions;
use crate::{
    backend::ComputeBackend,
    develop::DevelopOptions,
    encoding::{ExrSampleType, ExrSettings},
    image::Size,
    memory::format_bytes,
    raw::{Layout, Probed},
    tiling::{
        FRAME_BUFFER_BYTES_PER_PIXEL, HALF_FRAME_BUFFER_BYTES_PER_PIXEL, MemoryLimitedBackend,
    },
};
use anyhow::{Context, Result, bail};

#[derive(Clone, Copy)]
pub(super) struct DecodeRequirement {
    pub total_bytes: usize,
    pub shared_workspace_bytes: usize,
    pub exclusive: bool,
}

pub(super) struct ReservationTarget {
    pub total_bytes: usize,
    pub shared_workspace_bytes: usize,
}

pub(super) struct ProcessingResources {
    pub settings: ExrSettings,
    pub reservation_target: Option<ReservationTarget>,
    /// [`MemoryLimitedBackend::workspace_limit`] for this frame.
    pub processing_allowance: usize,
    /// [`MemoryLimitedBackend::half_tiles`] for this frame.
    pub half_tile_allowance: Option<usize>,
}

/// Carries pre-decode encoder choices without owning an admission reservation.
pub(super) struct FrameResourcePlan<'a> {
    requirement: DecodeRequirement,
    file_bytes: usize,
    /// The admitted layout; unknown-size admissions assume a mosaic.
    layout: Layout,
    options: &'a DevelopOptions,
    settings: ExrSettings,
    schedule: &'a ScheduleOptions,
    overlap: usize,
    automatic_blocks: bool,
}

impl<'a> FrameResourcePlan<'a> {
    pub(super) fn prepare(
        probed: Option<Probed>,
        file_bytes: usize,
        options: &'a DevelopOptions,
        settings: &ExrSettings,
        schedule: &'a ScheduleOptions,
        frame_count: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<Self> {
        let overlap = frame_count.min(schedule.max_inflight);
        let automatic_blocks = settings.parallel_blocks.is_none();
        // Admit known dimensions without speculative full-sensor graph scratch.
        // After decode, the sole producer grows this lease to the measured bound
        // before queueing processing. Other frames may finish during that wait.
        let Some(frame) = probed else {
            return Ok(Self {
                requirement: DecodeRequirement {
                    total_bytes: schedule.memory_limit,
                    shared_workspace_bytes: if options.cfa.is_some() {
                        0
                    } else {
                        schedule.memory_limit
                    },
                    exclusive: true,
                },
                file_bytes,
                layout: Layout::Mosaic,
                options,
                settings: settings.clone(),
                schedule,
                overlap,
                automatic_blocks,
            });
        };
        let scratch = admission_scratch(frame.layout, options);
        let (settings, total_bytes) = resolve_frame_settings(
            frame,
            file_bytes,
            options,
            settings,
            schedule,
            backend,
            ReservationSizing { overlap, scratch },
        )?;
        let minimum_codec = ExrSettings {
            parallel_blocks: Some(1),
            ..settings.clone()
        };
        let limited = limited_backend(
            backend,
            schedule.memory_limit,
            frame,
            file_bytes,
            options,
            &minimum_codec,
            scratch,
        )?;
        let output = output(frame, options, &limited)?;
        let shared_workspace_bytes =
            shared_workspace(frame, options, &limited, output)?.min(total_bytes);
        Ok(Self {
            requirement: DecodeRequirement {
                total_bytes,
                shared_workspace_bytes,
                exclusive: false,
            },
            file_bytes,
            layout: frame.layout,
            options,
            settings,
            schedule,
            overlap,
            automatic_blocks,
        })
    }

    pub(super) fn decode_requirement(&self) -> DecodeRequirement {
        self.requirement
    }

    /// Requery the live backend using decoded dimensions. The scheduler must
    /// apply any reservation target successfully before queueing processing.
    #[cfg(test)]
    pub(super) fn after_decode(
        self,
        actual_size: Size,
        admitted_total: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<ProcessingResources> {
        let scratch = admission_scratch(Layout::Mosaic, self.options);
        let options = self.options;
        self.after_decode_with_scratch(
            options,
            false,
            Probed::mosaic(actual_size),
            admitted_total,
            backend,
            scratch,
        )
    }

    pub(super) fn after_decode_raw(
        self,
        frame: &crate::raw::RawFrame,
        clipping: [f32; 3],
        admitted_total: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<ProcessingResources> {
        // The frame's CFA may substitute the algorithm or highlight method
        // the plan was admitted with; plan again with the ones that run.
        let options = self.options.for_cfa(frame.mosaic.pattern.kind())?;
        let substituted = matches!(options, std::borrow::Cow::Owned(_));
        let scratch = if options.cfa.is_none() && options.highlight.measures_scratch() {
            Some(
                options
                    .highlight
                    .scratch_bytes(&frame.mosaic, frame.active_area, clipping)?,
            )
        } else {
            None
        };
        let replanned = substituted || self.layout != Layout::Mosaic;
        self.after_decode_with_scratch(
            &options,
            replanned,
            Probed::mosaic(frame.mosaic.size()),
            admitted_total,
            backend,
            scratch,
        )
    }

    /// A source stored as RGB, with its measured clips. When admission
    /// planned a mosaic (the probe could not tell, or the size was unknown),
    /// the reservation grows to the RGB plan, as it does to a measured graph.
    pub(super) fn after_decode_rgb(
        self,
        frame: &crate::raw::RgbFrame,
        clipping: [Option<f32>; 3],
        admitted_total: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<ProcessingResources> {
        let options = self.options;
        let scratch = if options.cfa.is_none() && options.highlight.measures_scratch() {
            Some(
                options
                    .highlight
                    .scratch_bytes_rgb(&frame.rgb, frame.active_area, clipping)?,
            )
        } else {
            None
        };
        let stored = Probed {
            size: frame.rgb.size(),
            layout: Layout::Rgb,
        };
        let replanned = self.layout != Layout::Rgb;
        self.after_decode_with_scratch(options, replanned, stored, admitted_total, backend, scratch)
    }

    /// A deferred frame that develops to `size`: planned as the frame it
    /// decodes to, which the host route develops when the backend declines
    /// it. An RGB one measures no clip levels. A mosaic (ProRes RAW at full
    /// size with RHI, `develop::defers_sparse`) keeps the scratch admission
    /// planned with: its reconstruction runs on the gathered clipped tiles,
    /// which nothing measures before develop. Planning it with the method's
    /// per-pixel declaration instead doubled the requirement over the
    /// admitted one and failed every such frame.
    pub(super) fn after_decode_deferred(
        self,
        size: Size,
        layout: Layout,
        admitted_total: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<ProcessingResources> {
        let options = self.options;
        let stored = Probed { size, layout };
        let replanned = self.layout != layout;
        let scratch = admission_scratch(layout, options);
        self.after_decode_with_scratch(options, replanned, stored, admitted_total, backend, scratch)
    }

    /// `replanned` marks options or a layout that differ from those
    /// admitted: like a measured scratch, the reservation then grows to the
    /// new requirement.
    fn after_decode_with_scratch(
        self,
        options: &DevelopOptions,
        replanned: bool,
        actual: Probed,
        admitted_total: usize,
        backend: &dyn ComputeBackend,
        scratch: Option<usize>,
    ) -> Result<ProcessingResources> {
        // Unknown-size admission may have granted less than the startup
        // ceiling. Resolve automatic codec blocks and tiles inside that lease.
        // Known-size plans retain their already-selected encoder cap/estimates.
        let schedule = ScheduleOptions {
            memory_limit: if self.requirement.exclusive {
                self.schedule.memory_limit.min(admitted_total)
            } else {
                self.schedule.memory_limit
            },
            ..self.schedule.clone()
        };
        let mut requested = self.settings.clone();
        let mut schedule = schedule;
        if scratch.is_some() && self.automatic_blocks {
            // A graph discovered after decode may need fewer codec workers.
            // Preserve the initial cap, but allow automatic mode to shrink it.
            schedule.threads = schedule
                .threads
                .min(requested.parallel_blocks.unwrap_or(schedule.threads));
            requested.parallel_blocks = None;
        }
        let (settings, required) = resolve_frame_settings(
            actual,
            self.file_bytes,
            options,
            &requested,
            &schedule,
            backend,
            ReservationSizing {
                overlap: self.overlap,
                scratch,
            },
        )?;
        let measured = scratch.is_some() || replanned;
        if !(measured && !self.requirement.exclusive) && required > admitted_total {
            if required > self.schedule.memory_limit {
                bail!(super::floor_error(
                    "decoded frame",
                    required,
                    self.schedule.memory_limit
                ));
            }
            bail!(
                "decoded frame requires {}; admitted estimate was {}",
                format_bytes(required),
                format_bytes(admitted_total)
            );
        }
        let limited = |total| {
            limited_backend(
                backend,
                total,
                actual,
                self.file_bytes,
                options,
                &settings,
                scratch,
            )
        };
        let reservation_target = if self.requirement.exclusive || measured {
            let limited = limited(required)?;
            Some(ReservationTarget {
                total_bytes: required,
                shared_workspace_bytes: shared_workspace(
                    actual,
                    options,
                    &limited,
                    output(actual, options, &limited)?,
                )?,
            })
        } else {
            None
        };
        // Successful exclusive resolution makes the lease's total equal actual.
        // Known-size leases retain their original admission allowance.
        let effective_total = if reservation_target.is_some() {
            required
        } else {
            admitted_total
        };
        let processing = limited(self.schedule.memory_limit.min(effective_total))?;
        Ok(ProcessingResources {
            reservation_target,
            processing_allowance: processing.workspace_limit,
            half_tile_allowance: processing.half_tiles,
            settings,
        })
    }
}

pub(super) fn estimate(
    size: Size,
    file_bytes: usize,
    options: &DevelopOptions,
    settings: &ExrSettings,
    backend: &dyn ComputeBackend,
) -> Result<usize> {
    let frame = Probed::mosaic(size);
    let device_lateral_ca = device_lateral_ca(frame, options, backend).is_some();
    host_bytes(
        frame,
        file_bytes,
        options,
        settings,
        None,
        Output::F32,
        device_lateral_ca,
    )?
    .checked_add(shared_workspace(frame, options, backend, Output::F32)?)
    .context("resource estimate overflows")
}

/// Graph scratch admission reserves before decode: known dimensions are
/// admitted without speculative full-sensor scratch, and after decode the
/// sole producer grows the lease to the measured bound before queueing
/// processing (other frames may finish during that wait). RGB sources run
/// no highlight stage.
fn admission_scratch(layout: Layout, options: &DevelopOptions) -> Option<usize> {
    (layout == Layout::Mosaic && options.cfa.is_none() && options.highlight.measures_scratch())
        .then_some(0)
}

/// How a frame holds its demosaiced output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Output {
    /// Whole-frame or f32-tiled RGB, then a full-frame colour pass.
    F32,
    /// Binary16 RGB assembled from tiles that finish their own colour.
    HalfTiles,
}
impl Output {
    /// The mosaic and output RGB, which every working set includes.
    fn frame_buffers(self, size: Size) -> Result<usize> {
        size.pixels()
            .checked_mul(match self {
                Self::F32 => FRAME_BUFFER_BYTES_PER_PIXEL,
                Self::HalfTiles => HALF_FRAME_BUFFER_BYTES_PER_PIXEL,
            })
            .context("resource estimate overflows")
    }
}

/// A frame can write half tiles when it is demosaiced and its EXR stores
/// binary16.
fn half_tiles(options: &DevelopOptions, settings: &ExrSettings) -> bool {
    options.cfa.is_none() && settings.sample_type == ExrSampleType::Half
}

/// The demosaic backend that keeps a frame within `total` bytes, with an
/// allowance for whole frames or f32 tiles and, when the frame can write
/// them, one for half tiles. Each allows for the frame's own phases.
fn limited_backend<'b>(
    backend: &'b dyn ComputeBackend,
    total: usize,
    frame: Probed,
    file_bytes: usize,
    options: &DevelopOptions,
    settings: &ExrSettings,
    scratch: Option<usize>,
) -> Result<MemoryLimitedBackend<'b>> {
    let device_lateral_ca = device_lateral_ca(frame, options, backend).is_some();
    let allowance = |output: Output| -> Result<usize> {
        let host = host_bytes(
            frame,
            file_bytes,
            options,
            settings,
            scratch,
            output,
            device_lateral_ca,
        )?;
        Ok(total
            .saturating_sub(host)
            .saturating_add(frame_buffers(frame, output)?))
    };
    Ok(MemoryLimitedBackend {
        inner: backend,
        workspace_limit: allowance(Output::F32)?,
        half_tiles: (frame.layout == Layout::Mosaic && half_tiles(options, settings))
            .then(|| allowance(Output::HalfTiles))
            .transpose()?,
        transfer: options.cfa.is_none().then(|| options.transfer()),
        cancel: None,
    })
}

/// How `backend` develops this frame. RGB sources keep their f32 planes.
fn output(
    frame: Probed,
    options: &DevelopOptions,
    backend: &MemoryLimitedBackend,
) -> Result<Output> {
    Ok(
        if frame.layout == Layout::Mosaic
            && options.cfa.is_none()
            && backend.writes_half_tiles(frame.size, options.algorithm.as_ref())?
        {
            Output::HalfTiles
        } else {
            Output::F32
        },
    )
}

/// The mosaic and demosaiced output a frame's own phases include, which the
/// demosaic workspace may reuse; RGB sources are not demosaiced.
fn frame_buffers(frame: Probed, output: Output) -> Result<usize> {
    match frame.layout {
        Layout::Mosaic => output.frame_buffers(frame.size),
        Layout::Rgb => Ok(0),
    }
}

/// The demosaic workspace beyond the frame's own buffers for `output`.
/// Demosaic runs on the processing thread one frame at a time, so frames
/// share one such allowance. RGB sources and CFA exports need none.
fn shared_workspace(
    frame: Probed,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    output: Output,
) -> Result<usize> {
    if options.cfa.is_some() || frame.layout == Layout::Rgb {
        return Ok(0);
    }
    Ok(backend
        .working_bytes(frame.size, options.algorithm.as_ref())?
        .saturating_add(device_lateral_ca(frame, options, backend).unwrap_or(0))
        .saturating_add(gpu_axial_ca(frame, options, backend).unwrap_or(0))
        .saturating_sub(output.frame_buffers(frame.size)?))
}

/// The device workspace lateral CA correction adds when `backend` runs it on
/// its device, beside the demosaic; None when the frame is not corrected or
/// is corrected on the host route. A probe does not tell Bayer from X-Trans,
/// so it is the larger of the mosaic and the demosaiced corrections.
fn device_lateral_ca(
    frame: Probed,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
) -> Option<usize> {
    options.lateral_ca?;
    if options.cfa.is_some() || frame.layout != Layout::Mosaic {
        return None;
    }
    let (algorithm, curve) = (options.algorithm.as_ref(), options.transfer());
    match (
        backend.lateral_ca_bytes(frame.size, algorithm, curve),
        options
            .device_mosaic_lateral_ca()
            .then(|| backend.mosaic_lateral_ca_bytes(frame.size, algorithm, curve))
            .flatten(),
    ) {
        (Some(demosaiced), Some(mosaic)) => Some(demosaiced.max(mosaic)),
        (demosaiced, mosaic) => demosaiced.or(mosaic),
    }
}

/// The GPU workspace the axial CA pass holds when `backend` runs it on its
/// GPU, beside the demosaic's; None when the frame is not corrected that way,
/// or is a CFA export, which reserves no demosaic workspace. The host pass
/// keeps the mosaic it already holds and needs no more. A probe does not tell
/// Bayer from X-Trans, so X-Trans frames, which the GPU does not take, are
/// reserved for as well.
fn gpu_axial_ca(
    frame: Probed,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
) -> Option<usize> {
    let settings = options.axial_ca?;
    if options.cfa.is_some() || frame.layout != Layout::Mosaic {
        return None;
    }
    backend.axial_ca_bytes(frame.size, &settings)
}

/// A frame's own reservation, excluding the shared demosaic workspace: its
/// largest sequential phase. Decoding holds the source file, decoder samples
/// and the new mosaic; Bayer highlights hold the mosaic and their scratch;
/// demosaic holds the mosaic and output; colour holds f32 RGB; encoding
/// holds the output and its codec buffers. Each phase releases the previous
/// one's storage. Half tiles finish colour per tile, within demosaic.
/// `device_lateral_ca` marks lateral CA correction on the device, which
/// holds only its measurement on the host, beside the mosaic.
fn host_bytes(
    frame: Probed,
    file_bytes: usize,
    options: &DevelopOptions,
    settings: &ExrSettings,
    scratch: Option<usize>,
    output: Output,
    device_lateral_ca: bool,
) -> Result<usize> {
    let size = frame.size;
    // Scheduled settings are already resolved: do not initialize Rayon's global
    // pool from the decoder/control thread while estimating their reservation.
    let threads = settings
        .parallel_blocks
        .unwrap_or_else(rayon::current_num_threads);
    // A framed output may be larger than the frame, and its resample holds
    // the new pixels beside the developed ones.
    let framed = settings.framing.bound(size)?;
    let coded = Size::new(size.width.max(framed.width), size.height.max(framed.height))?;
    let resample = settings.framing.scratch_bytes(size)?;
    let codec = settings
        .compression
        .allowance(coded, settings.block_limit(coded, threads)?)?
        .checked_add(
            coded
                .pixels()
                .checked_mul(settings.codec_bytes_per_pixel)
                .context("codec allowance overflows")?,
        )
        .and_then(|c| c.checked_add(resample))
        .context("codec allowance overflows")?;
    if frame.layout == Layout::Rgb {
        let post = options.rgb_post_filter().is_some();
        return rgb_host_bytes(size, file_bytes, codec, scratch, post);
    }
    let (highlight, clipping) = if options.cfa.is_some() {
        let clipping = if options.cfa_clip_normalize {
            crate::highlight::clipping::SCRATCH_BYTES
        } else {
            0
        };
        (0, clipping)
    } else {
        (
            // Measured scratch replaces the per-pixel declaration. A declared
            // scratch is reserved in both highlight stages, Bayer and RGB.
            if scratch.is_some() {
                0
            } else {
                options.highlight.scratch_bytes_per_pixel()
            },
            if options.highlight.uses_clipping() {
                crate::highlight::clipping::SCRATCH_BYTES
            } else {
                0
            },
        )
    };
    let frame_buffers = output.frame_buffers(size)?;
    let phases = || -> Option<[usize; 6]> {
        let pixels = |bytes: usize| size.pixels().checked_mul(bytes);
        // The CPU prepass holds its input and output planes. It runs after
        // decoding, before clipping, under the same frame reservation.
        let repairs = options.cfa != Some(crate::develop::CfaMode::Raw);
        let prepass = if options.hot_pixels.is_some() && repairs {
            crate::hot_pixels::BYTES_PER_PIXEL
        } else {
            0
        };
        // Lateral CA on a Bayer mosaic ends the highlight stage, holding its
        // input and output planes and one channel's half planes.
        let mosaic_ca = if options.lateral_ca.is_some() && repairs {
            crate::lateral_ca::mosaic::BYTES_PER_PIXEL
        } else {
            0
        };
        let prepass = pixels(prepass)?;
        let decode = pixels(DECODER_BYTES_PER_PIXEL + 4)?
            .checked_add(file_bytes.checked_mul(2)?)?
            .checked_add(clipping)?;
        if options.cfa.is_some() {
            // The CFA plane is written directly; nothing is demosaiced.
            return Some([
                decode,
                prepass.max(pixels(mosaic_ca)?),
                0,
                0,
                0,
                pixels(4)?.checked_add(codec)?,
            ]);
        }
        let (colour, rgb) = match output {
            Output::F32 => (pixels(12usize.checked_add(highlight)?)?, 12),
            Output::HalfTiles => (0, 6),
        };
        // Lateral CA on the host route holds its working planes beside the
        // RGB; on the device route, its measurement beside the mosaic.
        let (demosaic, colour) = match options.lateral_ca {
            Some(_) if device_lateral_ca => (
                frame_buffers.max(pixels(
                    crate::lateral_ca::MEASUREMENT_BYTES_PER_PIXEL.checked_add(4)?,
                )?),
                colour,
            ),
            Some(_) => (
                frame_buffers,
                colour.max(pixels(
                    crate::lateral_ca::BYTES_PER_PIXEL
                        .checked_add(12)?
                        .checked_add(highlight)?,
                )?),
            ),
            None => (frame_buffers, colour),
        };
        Some([
            decode,
            prepass,
            pixels(4usize.checked_add(highlight)?.max(mosaic_ca))?
                .checked_add(scratch.unwrap_or(0))?,
            demosaic,
            colour,
            pixels(rgb)?.checked_add(codec)?,
        ])
    };
    phases()
        .and_then(|phases| phases.into_iter().max()?.checked_add(FIXED_BYTES))
        .context("resource estimate overflows")
}
/// A source stored as RGB: decoding holds the source file, the decoder's
/// samples and three f32 planes; highlights hold the planes and their
/// measured scratch; the post-filter, with `post`, holds them, their
/// filtered copies and one row-pass plane; colour runs in place on the
/// planes, and encoding holds them with its codec buffers. Nothing is
/// demosaiced.
fn rgb_host_bytes(
    size: Size,
    file_bytes: usize,
    codec: usize,
    scratch: Option<usize>,
    post: bool,
) -> Result<usize> {
    let pixels = |bytes: usize| size.pixels().checked_mul(bytes);
    let phases = || -> Option<usize> {
        let decode =
            pixels(RGB_DECODER_BYTES_PER_PIXEL + 12)?.checked_add(file_bytes.checked_mul(2)?)?;
        let highlights = pixels(12)?.checked_add(scratch.unwrap_or(0))?;
        let encode = pixels(12)?.checked_add(codec)?;
        let filter = if post { pixels(28)? } else { 0 };
        decode
            .max(highlights)
            .max(filter)
            .max(encode)
            .checked_add(FIXED_BYTES)
    };
    phases().context("resource estimate overflows")
}
/// Host storage of decoding alone: the source file, the decoder's samples
/// and the decoded frame, as in the decode phase of [`host_bytes`].
pub(super) fn decode_bytes(frame: Probed, file_bytes: usize) -> Result<usize> {
    let per_pixel = match frame.layout {
        Layout::Mosaic => DECODER_BYTES_PER_PIXEL + 4,
        Layout::Rgb => RGB_DECODER_BYTES_PER_PIXEL + 12,
    };
    frame
        .size
        .pixels()
        .checked_mul(per_pixel)
        .and_then(|n| n.checked_add(file_bytes.checked_mul(2)?))
        .and_then(|n| n.checked_add(FIXED_BYTES))
        .context("resource estimate overflows")
}
/// Metadata and other per-frame allowances outside any one phase.
const FIXED_BYTES: usize = 8 * 1024 * 1024;
/// Decoded sensor samples, alive alongside the new f32 mosaic during decode.
const DECODER_BYTES_PER_PIXEL: usize = 4;
/// Decoded RGB samples, alive alongside the three new f32 planes: rawler's
/// sRAW decoder holds two 16-bit YCbCr buffers while it rearranges stripes;
/// proresraw_rs's demosaic writes the planes themselves, beside its 2-byte
/// coded frame and per-worker band scratch (about 38 rows each; measured
/// peak 18-22 bytes per pixel with the planes on 32 threads, 2026-11-05),
/// and its reduced decodes leave u16 RGB with tile padding (19-20 with the
/// packet); braw_rs interpolates three f32 planes of the coded picture and
/// converts them into the three planes of the crop (measured peak 24.0
/// bytes per delivered pixel plus the sample on every codec layout, at full
/// and reduced size, on 1 and 32 threads, 2026-11-06).
const RGB_DECODER_BYTES_PER_PIXEL: usize = 12;

// Keep up to three stages overlapped when the budget permits. Automatic mode
// spends the remaining per-frame allowance on compression workers. Explicit
// limits are capped to available work/workers, but never reduced for the budget.
struct ReservationSizing {
    overlap: usize,
    scratch: Option<usize>,
}
fn resolve_frame_settings(
    frame: Probed,
    file_bytes: usize,
    options: &DevelopOptions,
    settings: &ExrSettings,
    schedule: &ScheduleOptions,
    backend: &dyn ComputeBackend,
    sizing: ReservationSizing,
) -> Result<(ExrSettings, usize)> {
    let ReservationSizing { overlap, scratch } = sizing;
    let limit = settings.block_limit(frame.size, schedule.threads)?;
    let with_blocks = |blocks| ExrSettings {
        parallel_blocks: Some(blocks),
        ..settings.clone()
    };
    let explicit = settings.parallel_blocks.is_some();
    let backend = limited_backend(
        backend,
        schedule.memory_limit,
        frame,
        file_bytes,
        options,
        &with_blocks(if explicit { limit } else { 1 }),
        scratch,
    )?;
    let output = output(frame, options, &backend)?;
    let device_lateral_ca = device_lateral_ca(frame, options, &backend).is_some();
    let host = |blocks| {
        host_bytes(
            frame,
            file_bytes,
            options,
            &with_blocks(blocks),
            scratch,
            output,
            device_lateral_ca,
        )
    };
    let shared = shared_workspace(frame, options, &backend, output)?;
    let blocks = if explicit {
        limit
    } else {
        // Encoder blocks cost nothing until encoding becomes the frame's
        // largest phase. Choose the most that fit each frame's share.
        (1..=overlap.clamp(1, 3))
            .rev()
            .map(|frames| -> Result<Option<usize>> {
                let share = schedule.memory_limit.saturating_sub(shared) / frames;
                if host(1)? > share {
                    return Ok(None);
                }
                let (mut lo, mut hi) = (1, limit);
                while lo < hi {
                    let blocks = hi - (hi - lo) / 2;
                    if host(blocks)? <= share {
                        lo = blocks;
                    } else {
                        hi = blocks - 1;
                    }
                }
                Ok(Some(lo))
            })
            .find_map(Result::transpose)
            .transpose()?
            .unwrap_or(1)
    };
    let bytes = host(blocks)?
        .checked_add(shared)
        .context("resource estimate overflows")?;
    Ok((with_blocks(blocks), bytes))
}

#[cfg(test)]
mod tests;
