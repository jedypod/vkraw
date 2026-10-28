//! Frame resource calculations, separate from live admission reservations.
use super::ScheduleOptions;
use crate::{
    backend::ComputeBackend,
    develop::DevelopOptions,
    encoding::{ExrSampleType, ExrSettings},
    image::Size,
    memory::format_bytes,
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
    options: &'a DevelopOptions,
    settings: ExrSettings,
    schedule: &'a ScheduleOptions,
    overlap: usize,
    automatic_blocks: bool,
}

impl<'a> FrameResourcePlan<'a> {
    pub(super) fn prepare(
        probed_size: Option<Size>,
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
        let scratch = (options.cfa.is_none() && options.highlight.measures_scratch()).then_some(0);
        let Some(size) = probed_size else {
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
                options,
                settings: settings.clone(),
                schedule,
                overlap,
                automatic_blocks,
            });
        };
        let (settings, total_bytes) = resolve_frame_settings(
            size,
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
            size,
            file_bytes,
            options,
            &minimum_codec,
            scratch,
        )?;
        let output = output(size, options, &limited)?;
        let shared_workspace_bytes =
            shared_workspace(size, options, &limited, output)?.min(total_bytes);
        Ok(Self {
            requirement: DecodeRequirement {
                total_bytes,
                shared_workspace_bytes,
                exclusive: false,
            },
            file_bytes,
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
        let scratch =
            (self.options.cfa.is_none() && self.options.highlight.measures_scratch()).then_some(0);
        let options = self.options;
        self.after_decode_with_scratch(
            options,
            false,
            actual_size,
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
        self.after_decode_with_scratch(
            &options,
            substituted,
            frame.mosaic.size(),
            admitted_total,
            backend,
            scratch,
        )
    }

    /// A source stored as RGB holds three f32 planes where a mosaic holds
    /// one, and its decoder three samples per pixel. Plan it as a mosaic
    /// three times as wide: every phase then covers the RGB working set.
    /// Admission planned a mosaic of the probed size, so the reservation
    /// grows to this replan. RGB sources skip highlight reconstruction.
    pub(super) fn after_decode_rgb(
        self,
        size: Size,
        admitted_total: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<ProcessingResources> {
        let equivalent = Size::new(
            size.width.checked_mul(3).context("frame size overflows")?,
            size.height,
        )?;
        let options = DevelopOptions {
            highlight: std::sync::Arc::new(crate::highlight::OFF),
            ..self.options.clone()
        };
        self.after_decode_with_scratch(&options, true, equivalent, admitted_total, backend, None)
    }

    /// `replanned` marks options that differ from those admitted: like a
    /// measured scratch, the reservation then grows to the new requirement.
    fn after_decode_with_scratch(
        self,
        options: &DevelopOptions,
        replanned: bool,
        actual_size: Size,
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
        let (settings, actual) = resolve_frame_settings(
            actual_size,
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
        if !(measured && !self.requirement.exclusive) && actual > admitted_total {
            if actual > self.schedule.memory_limit {
                bail!(super::floor_error(
                    "decoded frame",
                    actual,
                    self.schedule.memory_limit
                ));
            }
            bail!(
                "decoded frame requires {}; admitted estimate was {}",
                format_bytes(actual),
                format_bytes(admitted_total)
            );
        }
        let limited = |total| {
            limited_backend(
                backend,
                total,
                actual_size,
                self.file_bytes,
                options,
                &settings,
                scratch,
            )
        };
        let reservation_target = if self.requirement.exclusive || measured {
            let limited = limited(actual)?;
            Some(ReservationTarget {
                total_bytes: actual,
                shared_workspace_bytes: shared_workspace(
                    actual_size,
                    options,
                    &limited,
                    output(actual_size, options, &limited)?,
                )?,
            })
        } else {
            None
        };
        // Successful exclusive resolution makes the lease's total equal actual.
        // Known-size leases retain their original admission allowance.
        let effective_total = if reservation_target.is_some() {
            actual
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
    estimate_with_scratch(size, file_bytes, options, settings, backend, None)
}
fn estimate_with_scratch(
    size: Size,
    file_bytes: usize,
    options: &DevelopOptions,
    settings: &ExrSettings,
    backend: &dyn ComputeBackend,
    scratch: Option<usize>,
) -> Result<usize> {
    host_bytes(size, file_bytes, options, settings, scratch, Output::F32)?
        .checked_add(shared_workspace(size, options, backend, Output::F32)?)
        .context("resource estimate overflows")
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
    size: Size,
    file_bytes: usize,
    options: &DevelopOptions,
    settings: &ExrSettings,
    scratch: Option<usize>,
) -> Result<MemoryLimitedBackend<'b>> {
    let allowance = |output: Output| -> Result<usize> {
        let host = host_bytes(size, file_bytes, options, settings, scratch, output)?;
        Ok(total
            .saturating_sub(host)
            .saturating_add(output.frame_buffers(size)?))
    };
    Ok(MemoryLimitedBackend {
        inner: backend,
        workspace_limit: allowance(Output::F32)?,
        half_tiles: half_tiles(options, settings)
            .then(|| allowance(Output::HalfTiles))
            .transpose()?,
        transfer: options.cfa.is_none().then(|| options.transfer()),
    })
}

/// How `backend` develops this frame.
fn output(size: Size, options: &DevelopOptions, backend: &MemoryLimitedBackend) -> Result<Output> {
    Ok(
        if options.cfa.is_none() && backend.writes_half_tiles(size, options.algorithm.as_ref())? {
            Output::HalfTiles
        } else {
            Output::F32
        },
    )
}

/// The demosaic workspace beyond the frame's own buffers for `output`.
/// Demosaic runs on the processing thread one frame at a time, so frames
/// share one such allowance.
fn shared_workspace(
    size: Size,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
    output: Output,
) -> Result<usize> {
    if options.cfa.is_some() {
        return Ok(0);
    }
    Ok(backend
        .working_bytes(size, options.algorithm.as_ref())?
        .saturating_sub(output.frame_buffers(size)?))
}

/// A frame's own reservation, excluding the shared demosaic workspace: its
/// largest sequential phase. Decoding holds the source file, decoder samples
/// and the new mosaic; Bayer highlights hold the mosaic and their scratch;
/// demosaic holds the mosaic and output; colour holds f32 RGB; encoding
/// holds the output and its codec buffers. Each phase releases the previous
/// one's storage. Half tiles finish colour per tile, within demosaic.
fn host_bytes(
    size: Size,
    file_bytes: usize,
    options: &DevelopOptions,
    settings: &ExrSettings,
    scratch: Option<usize>,
    output: Output,
) -> Result<usize> {
    // Scheduled settings are already resolved: do not initialize Rayon's global
    // pool from the decoder/control thread while estimating their reservation.
    let threads = settings
        .parallel_blocks
        .unwrap_or_else(rayon::current_num_threads);
    let codec = settings
        .compression
        .allowance(size, settings.block_limit(size, threads)?)?;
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
        let prepass =
            if options.hot_pixels.is_some() && options.cfa != Some(crate::develop::CfaMode::Raw) {
                crate::hot_pixels::BYTES_PER_PIXEL
            } else {
                0
            };
        let prepass = pixels(prepass)?;
        let decode = pixels(DECODER_BYTES_PER_PIXEL + 4)?
            .checked_add(file_bytes.checked_mul(2)?)?
            .checked_add(clipping)?;
        if options.cfa.is_some() {
            // The CFA plane is written directly; nothing is demosaiced.
            return Some([decode, prepass, 0, 0, 0, pixels(4)?.checked_add(codec)?]);
        }
        let (colour, rgb) = match output {
            Output::F32 => (pixels(12usize.checked_add(highlight)?)?, 12),
            Output::HalfTiles => (0, 6),
        };
        Some([
            decode,
            prepass,
            pixels(4usize.checked_add(highlight)?)?.checked_add(scratch.unwrap_or(0))?,
            frame_buffers,
            colour,
            pixels(rgb)?.checked_add(codec)?,
        ])
    };
    phases()
        .and_then(|phases| phases.into_iter().max()?.checked_add(FIXED_BYTES))
        .context("resource estimate overflows")
}
/// Metadata and other per-frame allowances outside any one phase.
const FIXED_BYTES: usize = 8 * 1024 * 1024;
/// Decoded sensor samples, alive alongside the new f32 mosaic during decode.
const DECODER_BYTES_PER_PIXEL: usize = 4;

// Keep up to three stages overlapped when the budget permits. Automatic mode
// spends the remaining per-frame allowance on compression workers. Explicit
// limits are capped to available work/workers, but never reduced for the budget.
struct ReservationSizing {
    overlap: usize,
    scratch: Option<usize>,
}
fn resolve_frame_settings(
    size: Size,
    file_bytes: usize,
    options: &DevelopOptions,
    settings: &ExrSettings,
    schedule: &ScheduleOptions,
    backend: &dyn ComputeBackend,
    sizing: ReservationSizing,
) -> Result<(ExrSettings, usize)> {
    let ReservationSizing { overlap, scratch } = sizing;
    let limit = settings.block_limit(size, schedule.threads)?;
    let with_blocks = |blocks| ExrSettings {
        parallel_blocks: Some(blocks),
        ..settings.clone()
    };
    let explicit = settings.parallel_blocks.is_some();
    let backend = limited_backend(
        backend,
        schedule.memory_limit,
        size,
        file_bytes,
        options,
        &with_blocks(if explicit { limit } else { 1 }),
        scratch,
    )?;
    let output = output(size, options, &backend)?;
    let host = |blocks| {
        host_bytes(
            size,
            file_bytes,
            options,
            &with_blocks(blocks),
            scratch,
            output,
        )
    };
    let shared = shared_workspace(size, options, &backend, output)?;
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
