//! Frame resource calculations, separate from live admission reservations.
use super::ScheduleOptions;
use crate::{
    backend::ComputeBackend, develop::DevelopOptions, encoding::ExrSettings, image::Size,
    memory::format_bytes, tiling::MemoryLimitedBackend,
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
        let shared_workspace_bytes = if options.cfa.is_some() {
            0
        } else {
            let minimum_codec = ExrSettings {
                parallel_blocks: Some(1),
                ..settings.clone()
            };
            let limited = MemoryLimitedBackend {
                inner: backend,
                workspace_limit: schedule.memory_limit.saturating_sub(overhead(
                    size,
                    file_bytes,
                    options,
                    &minimum_codec,
                    scratch,
                )?),
            };
            limited
                .resources(size, options.algorithm)?
                .workspace_bytes
                .min(total_bytes)
        };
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
        let overhead = overhead(
            actual_size,
            self.file_bytes,
            self.options,
            &settings,
            scratch,
        )?;
        let reservation_target = if self.requirement.exclusive || scratch.is_some() {
            let limited = MemoryLimitedBackend {
                inner: backend,
                workspace_limit: actual.saturating_sub(overhead),
            };
            let shared_workspace_bytes = if self.options.cfa.is_some() {
                0
            } else {
                limited
                    .resources(actual_size, self.options.algorithm)?
                    .workspace_bytes
            };
            Some(ReservationTarget {
                total_bytes: actual,
                shared_workspace_bytes,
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
        let processing_allowance = self
            .schedule
            .memory_limit
            .min(effective_total)
            .saturating_sub(overhead);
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
    let working = if options.cfa.is_some() {
        size.pixels()
            .checked_mul(4)
            .context("raw workspace overflow")?
    } else {
        backend.working_bytes(size, options.algorithm)?
    };
    overhead(size, file_bytes, options, settings, scratch)?
        .checked_add(working)
        .context("resource estimate overflows")
}

fn overhead(
    size: Size,
    file_bytes: usize,
    options: &DevelopOptions,
    settings: &ExrSettings,
    scratch: Option<usize>,
) -> Result<usize> {
    // Decoder storage, transfer/highlight scratch, compressed source, codec
    // and metadata allowances. Mosaic/RGB/algorithm workspace is separate.
    let extra = if options.cfa.is_some() {
        0
    } else {
        options
            .demosaic_transfer
            .scratch_bytes_per_pixel()
            .checked_add(if scratch.is_some() {
                0
            } else {
                options.highlight.requirements().scratch_bytes_per_pixel
            })
            .context("scratch overflow")?
    };
    let per_pixel = 4usize.checked_add(extra).context("scratch overflow")?;
    // Scheduled settings are already resolved: do not initialize Rayon's global
    // pool from the decoder/control thread while estimating their reservation.
    let threads = settings
        .parallel_blocks
        .unwrap_or_else(rayon::current_num_threads);
    let codec_bytes = settings
        .compression
        .allowance(size, settings.block_limit(size, threads)?)?;
    size.pixels()
        .checked_mul(per_pixel)
        .and_then(|n| {
            n.checked_add(
                if options.cfa.is_none() && options.highlight.uses_clipping() {
                    crate::highlight::clipping::SCRATCH_BYTES
                } else {
                    0
                },
            )
        })
        .and_then(|n| n.checked_add(scratch.unwrap_or(0)))
        .and_then(|n| n.checked_add(file_bytes.checked_mul(2)?))
        .and_then(|n| n.checked_add(codec_bytes))
        .and_then(|n| n.checked_add(8 * 1024 * 1024))
        .context("resource estimate overflows")
}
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
    let mut resolved = settings.clone();
    resolved.parallel_blocks = Some(1);
    let mut workspace_settings = resolved.clone();
    if settings.parallel_blocks.is_some() {
        workspace_settings.parallel_blocks = Some(limit);
    }
    let backend = MemoryLimitedBackend {
        inner: backend,
        workspace_limit: schedule.memory_limit.saturating_sub(overhead(
            size,
            file_bytes,
            options,
            &workspace_settings,
            scratch,
        )?),
    };
    let minimum = estimate_with_scratch(size, file_bytes, options, &resolved, &backend, scratch)?;
    let blocks = if settings.parallel_blocks.is_some() {
        limit
    } else {
        let block_bytes = settings.compression.allowance(size, 1)? - 2 * 1024 * 1024;
        let base = minimum - block_bytes;
        let shared = if options.cfa.is_some() {
            0
        } else {
            backend
                .resources(size, options.algorithm)?
                .workspace_bytes
                .min(base)
        };
        (1..=overlap.clamp(1, 3))
            .rev()
            .find_map(|frames| {
                let available = (schedule.memory_limit.saturating_sub(shared) / frames)
                    .checked_sub(base - shared)?;
                let fit = (available / block_bytes).min(limit);
                (fit > 0).then_some(fit)
            })
            .unwrap_or(1)
    };
    resolved.parallel_blocks = Some(blocks);
    // Resolve outside the pool, but estimate using the same worker count that
    // will encode this frame rather than the unrelated global Rayon pool.
    let bytes = minimum
        .checked_add(
            settings.compression.allowance(size, blocks)?
                - settings.compression.allowance(size, 1)?,
        )
        .context("resource estimate overflows")?;
    Ok((resolved, bytes))
}

#[cfg(test)]
mod tests;
