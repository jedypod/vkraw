//! Frame resource calculations, separate from live admission reservations.
use super::ScheduleOptions;
use crate::{
    backend::ComputeBackend,
    develop::DevelopOptions,
    encoding::ExrSettings,
    image::Size,
    memory::format_bytes,
    tiling::{FRAME_BUFFER_BYTES_PER_PIXEL, MemoryLimitedBackend},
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
    pub processing_allowance: usize,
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
        let limited = MemoryLimitedBackend {
            inner: backend,
            workspace_limit: workspace_limit(
                schedule.memory_limit,
                host_bytes(size, file_bytes, options, &minimum_codec, scratch)?,
                size,
            )?,
        };
        let shared_workspace_bytes = shared_workspace(size, options, &limited)?.min(total_bytes);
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
        self.after_decode_with_scratch(actual_size, admitted_total, backend, scratch)
    }

    pub(super) fn after_decode_raw(
        self,
        frame: &crate::raw::RawFrame,
        clipping: [f32; 3],
        admitted_total: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<ProcessingResources> {
        let scratch = if self.options.cfa.is_none() && self.options.highlight.measures_scratch() {
            Some(
                self.options
                    .highlight
                    .scratch_bytes(&frame.mosaic, clipping)?,
            )
        } else {
            None
        };
        self.after_decode_with_scratch(frame.mosaic.size(), admitted_total, backend, scratch)
    }

    fn after_decode_with_scratch(
        self,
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
            self.options,
            &requested,
            &schedule,
            backend,
            ReservationSizing {
                overlap: self.overlap,
                scratch,
            },
        )?;
        if !(scratch.is_some() && !self.requirement.exclusive) && actual > admitted_total {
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
        let host = host_bytes(
            actual_size,
            self.file_bytes,
            self.options,
            &settings,
            scratch,
        )?;
        let reservation_target = if self.requirement.exclusive || scratch.is_some() {
            let limited = MemoryLimitedBackend {
                inner: backend,
                workspace_limit: workspace_limit(actual, host, actual_size)?,
            };
            Some(ReservationTarget {
                total_bytes: actual,
                shared_workspace_bytes: shared_workspace(actual_size, self.options, &limited)?,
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
        let processing_allowance = workspace_limit(
            self.schedule.memory_limit.min(effective_total),
            host,
            actual_size,
        )?;
        Ok(ProcessingResources {
            settings,
            reservation_target,
            processing_allowance,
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
    host_bytes(size, file_bytes, options, settings, scratch)?
        .checked_add(shared_workspace(size, options, backend)?)
        .context("resource estimate overflows")
}

/// The demosaic workspace beyond the frame's own buffers. Demosaic runs on the
/// processing thread one frame at a time, so frames share one such allowance.
fn shared_workspace(
    size: Size,
    options: &DevelopOptions,
    backend: &dyn ComputeBackend,
) -> Result<usize> {
    if options.cfa.is_some() {
        return Ok(0);
    }
    Ok(backend
        .working_bytes(size, options.algorithm)?
        .saturating_sub(frame_buffers(size)?))
}

/// Full-frame mosaic and RGB, which every backend working set includes.
fn frame_buffers(size: Size) -> Result<usize> {
    size.pixels()
        .checked_mul(FRAME_BUFFER_BYTES_PER_PIXEL)
        .context("resource estimate overflows")
}

/// The workspace limit for [`MemoryLimitedBackend`], whose working sets include
/// the frame buffers, that keeps the frame within `total` bytes.
fn workspace_limit(total: usize, host: usize, size: Size) -> Result<usize> {
    Ok(total
        .saturating_sub(host)
        .saturating_add(frame_buffers(size)?))
}

/// A frame's own reservation, excluding the shared demosaic workspace: its
/// largest sequential phase. Decoding holds the source file, decoder samples
/// and the new mosaic; Bayer highlights hold the mosaic and their scratch;
/// demosaic holds the mosaic and RGB; colour holds RGB; encoding holds RGB
/// and its codec buffers. Each phase releases the previous one's storage.
fn host_bytes(
    size: Size,
    file_bytes: usize,
    options: &DevelopOptions,
    settings: &ExrSettings,
    scratch: Option<usize>,
) -> Result<usize> {
    // Scheduled settings are already resolved: do not initialize Rayon's global
    // pool from the decoder/control thread while estimating their reservation.
    let threads = settings
        .parallel_blocks
        .unwrap_or_else(rayon::current_num_threads);
    let codec = settings
        .compression
        .allowance(size, settings.block_limit(size, threads)?)?;
    let (highlight, clipping, transfer) = if options.cfa.is_some() {
        (0, 0, 0)
    } else {
        (
            // Measured scratch replaces the per-pixel declaration. A declared
            // scratch is reserved in both highlight stages, Bayer and RGB.
            if scratch.is_some() {
                0
            } else {
                options.highlight.requirements().scratch_bytes_per_pixel
            },
            if options.highlight.uses_clipping() {
                crate::highlight::clipping::SCRATCH_BYTES
            } else {
                0
            },
            options.demosaic_transfer.scratch_bytes_per_pixel(),
        )
    };
    let phases = || -> Option<[usize; 5]> {
        let pixels = |bytes: usize| size.pixels().checked_mul(bytes);
        let decode = pixels(DECODER_BYTES_PER_PIXEL + 4)?
            .checked_add(file_bytes.checked_mul(2)?)?
            .checked_add(clipping)?;
        if options.cfa.is_some() {
            // The CFA plane is written directly; nothing is demosaiced.
            return Some([decode, 0, 0, 0, pixels(4)?.checked_add(codec)?]);
        }
        Some([
            decode,
            pixels(4usize.checked_add(highlight)?)?.checked_add(scratch.unwrap_or(0))?,
            pixels(FRAME_BUFFER_BYTES_PER_PIXEL.checked_add(transfer)?)?,
            pixels(12usize.checked_add(highlight)?)?,
            pixels(12)?.checked_add(codec)?,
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
    let host = |blocks| host_bytes(size, file_bytes, options, &with_blocks(blocks), scratch);
    let explicit = settings.parallel_blocks.is_some();
    let backend = MemoryLimitedBackend {
        inner: backend,
        workspace_limit: workspace_limit(
            schedule.memory_limit,
            host(if explicit { limit } else { 1 })?,
            size,
        )?,
    };
    let shared = shared_workspace(size, options, &backend)?;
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
