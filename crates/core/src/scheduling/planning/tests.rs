use super::*;
use crate::encoding;
use crate::{
    backend::CpuBackend, encoding::ExrCompression, highlight, memory::MemoryPolicy, transfer,
};

#[test]
fn known_frame_keeps_coherent_reservation_and_processing_allowance() {
    let size = Size::new(16, 8).unwrap();
    let options = DevelopOptions {
        // Pinned planning figures assume the unfiltered DWI working set.
        algorithm: crate::algorithms::configure(&crate::algorithms::DWI, &[]).unwrap(),
        demosaic_transfer: &transfer::LINEAR,
        highlight: std::sync::Arc::new(highlight::OFF),
        ..Default::default()
    };
    let settings = ExrSettings {
        compression: ExrCompression::Zips,
        parallel_blocks: Some(2),
        ..Default::default()
    };
    let schedule = ScheduleOptions {
        memory_limit: 64 * 1024 * 1024,
        memory_policy: MemoryPolicy::Fixed(64 * 1024 * 1024),
        threads: 2,
        ..Default::default()
    };
    let plan = FrameResourcePlan::prepare(
        Some(Probed::mosaic(size)),
        100,
        &options,
        &settings,
        &schedule,
        4,
        &CpuBackend,
    )
    .unwrap();
    let requirement = plan.decode_requirement();
    // Encoding 128 photosites with two ZIPS blocks is this frame's largest
    // phase; DWI's 8-byte scratch is the shared workspace.
    assert_eq!(requirement.total_bytes, 10_684_928);
    assert_eq!(requirement.shared_workspace_bytes, 1024);
    assert!(!requirement.exclusive);
    let processing = plan
        .after_decode(size, requirement.total_bytes, &CpuBackend)
        .unwrap();
    assert_eq!(processing.settings.parallel_blocks, Some(2));
    assert!(processing.reservation_target.is_none());
    assert_eq!(processing.processing_allowance, 3072);
}

#[test]
fn unknown_frame_resolves_a_smaller_reservation_before_processing() {
    let size = Size::new(16, 8).unwrap();
    let options = DevelopOptions {
        // Pinned planning figures assume the unfiltered DWI working set.
        algorithm: crate::algorithms::configure(&crate::algorithms::DWI, &[]).unwrap(),
        demosaic_transfer: &transfer::LINEAR,
        highlight: std::sync::Arc::new(highlight::OFF),
        ..Default::default()
    };
    let settings = ExrSettings {
        compression: ExrCompression::Zips,
        ..Default::default()
    };
    let schedule = ScheduleOptions {
        memory_limit: 64 * 1024 * 1024,
        threads: 2,
        ..Default::default()
    };
    let plan =
        FrameResourcePlan::prepare(None, 100, &options, &settings, &schedule, 4, &CpuBackend)
            .unwrap();
    let required = plan.decode_requirement();
    assert_eq!(required.total_bytes, 64 * 1024 * 1024);
    assert_eq!(required.shared_workspace_bytes, required.total_bytes);
    assert!(required.exclusive);
    let processing = plan
        .after_decode(size, required.total_bytes, &CpuBackend)
        .unwrap();
    let replacement = processing.reservation_target.unwrap();
    assert_eq!(replacement.total_bytes, 10_684_928);
    assert_eq!(replacement.shared_workspace_bytes, 1024);
    assert_eq!(processing.settings.parallel_blocks, Some(2));
    assert_eq!(processing.processing_allowance, 3072);
}

#[test]
fn known_auto_choice_stays_capped_after_decode_and_keeps_the_admission_allowance() {
    let probed = Size::new(256, 256).unwrap();
    let decoded = Size::new(16, 8).unwrap();
    let options = DevelopOptions {
        // Pinned planning figures assume the unfiltered DWI working set.
        algorithm: crate::algorithms::configure(&crate::algorithms::DWI, &[]).unwrap(),
        demosaic_transfer: &transfer::LINEAR,
        highlight: std::sync::Arc::new(highlight::OFF),
        ..Default::default()
    };
    let settings = ExrSettings {
        compression: ExrCompression::Zips,
        ..Default::default()
    };
    let schedule = ScheduleOptions {
        memory_limit: 64 * 1024 * 1024,
        threads: 32,
        ..Default::default()
    };
    let known = FrameResourcePlan::prepare(
        Some(Probed::mosaic(probed)),
        100,
        &options,
        &settings,
        &schedule,
        4,
        &CpuBackend,
    )
    .unwrap();
    let requirement = known.decode_requirement();
    assert_eq!(requirement.total_bytes, 21_233_664);
    assert_eq!(requirement.shared_workspace_bytes, 524_288);
    let known = known
        .after_decode(decoded, requirement.total_bytes, &CpuBackend)
        .unwrap();
    assert_eq!(known.settings.parallel_blocks, Some(6));
    assert!(known.reservation_target.is_none());
    assert_eq!(known.processing_allowance, 10_158_592);

    let unknown =
        FrameResourcePlan::prepare(None, 100, &options, &settings, &schedule, 4, &CpuBackend)
            .unwrap()
            .after_decode(decoded, schedule.memory_limit, &CpuBackend)
            .unwrap();
    assert_eq!(unknown.settings.parallel_blocks, Some(16));
    assert_eq!(unknown.processing_allowance, 3072);
    let replacement = unknown.reservation_target.unwrap();
    assert_eq!(replacement.total_bytes, 12_061_184);
    assert_eq!(replacement.shared_workspace_bytes, 1024);
}

#[test]
fn known_shared_attribution_uses_one_block_even_when_explicit_blocks_force_tiles() {
    let size = Size::new(64, 64).unwrap();
    let options = DevelopOptions {
        // Pinned planning figures assume the unfiltered DWI working set.
        algorithm: crate::algorithms::configure(&crate::algorithms::DWI, &[]).unwrap(),
        demosaic_transfer: &transfer::LINEAR,
        highlight: std::sync::Arc::new(highlight::OFF),
        ..Default::default()
    };
    // Float samples keep f32 tiles, whose buffers this arithmetic assumes.
    let settings = ExrSettings {
        compression: ExrCompression::Zips,
        parallel_blocks: Some(2),
        sample_type: crate::encoding::ExrSampleType::Float,
        ..Default::default()
    };
    // The two-block frame plus 24,576 bytes: less than DWI's 32,768-byte
    // full-frame scratch, but enough for smaller halo tiles. One block leaves
    // room for the full frame.
    let schedule = ScheduleOptions {
        memory_limit: host_bytes(
            Probed::mosaic(size),
            100,
            &options,
            &settings,
            None,
            Output::F32,
            false,
        )
        .unwrap()
            + 24_576,
        threads: 2,
        ..Default::default()
    };
    let known = FrameResourcePlan::prepare(
        Some(Probed::mosaic(size)),
        100,
        &options,
        &settings,
        &schedule,
        4,
        &CpuBackend,
    )
    .unwrap();
    let requirement = known.decode_requirement();
    // Attribution uses one-block overhead, leaving room for full-frame scratch.
    assert_eq!(requirement.shared_workspace_bytes, 32_768);
    assert!(requirement.total_bytes <= schedule.memory_limit);
    let known = known
        .after_decode(size, requirement.total_bytes, &CpuBackend)
        .unwrap();
    assert!(known.processing_allowance <= 24_576 + 65_536);
    assert_eq!(known.settings.parallel_blocks, Some(2));

    let unknown =
        FrameResourcePlan::prepare(None, 100, &options, &settings, &schedule, 4, &CpuBackend)
            .unwrap()
            .after_decode(size, schedule.memory_limit, &CpuBackend)
            .unwrap();
    assert_eq!(unknown.processing_allowance, known.processing_allowance);
    let target = unknown.reservation_target.unwrap();
    assert_eq!(target.total_bytes, requirement.total_bytes);
    // Unknown attribution uses the resolved two-block frame and tiled storage,
    // beyond the 65,536 bytes of full-frame buffers.
    assert_eq!(
        target.shared_workspace_bytes,
        unknown.processing_allowance - 65_536
    );
    assert!(target.shared_workspace_bytes < requirement.shared_workspace_bytes);
}

#[test]
fn every_cfa_level_bypasses_demosaic_transfer_and_highlight_storage() {
    use crate::develop::CfaMode;
    let size = Size::new(16, 8).unwrap();
    let settings = ExrSettings {
        compression: ExrCompression::Zips,
        parallel_blocks: Some(2),
        ..Default::default()
    };
    let schedule = ScheduleOptions {
        memory_limit: 64 * 1024 * 1024,
        threads: 2,
        ..Default::default()
    };
    for mode in [
        CfaMode::Raw,
        CfaMode::Normalized,
        CfaMode::WhiteBalanced,
        CfaMode::Gamut,
    ] {
        // Leave transfer/highlight enabled; CFA must omit their scratch anyway.
        let options = DevelopOptions {
            cfa: Some(mode),
            ..Default::default()
        };
        for probed in [Some(Probed::mosaic(size)), None] {
            let plan = FrameResourcePlan::prepare(
                probed,
                100,
                &options,
                &settings,
                &schedule,
                4,
                &CpuBackend,
            )
            .unwrap();
            let requirement = plan.decode_requirement();
            assert_eq!(requirement.shared_workspace_bytes, 0);
            assert_eq!(requirement.exclusive, probed.is_none());
            assert_eq!(
                requirement.total_bytes,
                if probed.is_some() {
                    10_682_880
                } else {
                    schedule.memory_limit
                }
            );
            let resources = plan
                .after_decode(size, requirement.total_bytes, &CpuBackend)
                .unwrap();
            // No demosaic workspace: only the frame buffers the limit includes.
            assert_eq!(resources.processing_allowance, 2048);
            if let Some(target) = resources.reservation_target {
                assert_eq!(target.total_bytes, 10_682_880);
                assert_eq!(target.shared_workspace_bytes, 0);
            } else {
                assert!(probed.is_some());
            }
        }
    }
}

#[test]
fn each_phase_queries_the_live_backend_and_rejects_growth_beyond_admission() {
    use crate::backend::{DemosaicAlgorithm, ResourceEstimate};
    use crate::image::{CfaImage, Interpolation, RgbImage};
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct ChangingBackend(AtomicUsize);
    impl ComputeBackend for ChangingBackend {
        fn name(&self) -> &'static str {
            "changing-cpu"
        }
        fn supports(&self, _: &dyn DemosaicAlgorithm) -> bool {
            true
        }
        fn working_bytes(&self, size: Size, algorithm: &dyn DemosaicAlgorithm) -> Result<usize> {
            let resources = self.resources(size, algorithm)?;
            Ok(resources.host_bytes + resources.workspace_bytes)
        }
        fn resources(&self, size: Size, _: &dyn DemosaicAlgorithm) -> Result<ResourceEstimate> {
            Ok(ResourceEstimate {
                host_bytes: size.pixels() * 16,
                workspace_bytes: size.pixels() * self.0.load(Ordering::Relaxed),
                device_bytes: 0,
            })
        }
        fn demosaic(
            &self,
            algorithm: &dyn DemosaicAlgorithm,
            input: &CfaImage<Interpolation>,
        ) -> Result<RgbImage<Interpolation>> {
            CpuBackend.demosaic(algorithm, input)
        }
    }
    let backend = ChangingBackend(AtomicUsize::new(16));
    let size = Size::new(16, 8).unwrap();
    let options = DevelopOptions {
        // Pinned planning figures assume the unfiltered DWI working set.
        algorithm: crate::algorithms::configure(&crate::algorithms::DWI, &[]).unwrap(),
        demosaic_transfer: &transfer::LINEAR,
        highlight: std::sync::Arc::new(highlight::OFF),
        ..Default::default()
    };
    let settings = ExrSettings {
        compression: ExrCompression::Zips,
        parallel_blocks: Some(2),
        ..Default::default()
    };
    let schedule = ScheduleOptions {
        memory_limit: 64 * 1024 * 1024,
        threads: 2,
        ..Default::default()
    };
    let plan = FrameResourcePlan::prepare(
        Some(Probed::mosaic(size)),
        100,
        &options,
        &settings,
        &schedule,
        4,
        &backend,
    )
    .unwrap();
    let requirement = plan.decode_requirement();
    assert_eq!(requirement.total_bytes, 10_685_952);
    assert_eq!(requirement.shared_workspace_bytes, 2048);
    backend.0.store(8, Ordering::Relaxed);
    let resolved = plan
        .after_decode(size, requirement.total_bytes, &backend)
        .unwrap();
    assert!(resolved.reservation_target.is_none());
    assert_eq!(resolved.processing_allowance, 4096);

    let plan = FrameResourcePlan::prepare(
        Some(Probed::mosaic(size)),
        100,
        &options,
        &settings,
        &schedule,
        4,
        &backend,
    )
    .unwrap();
    let admitted = plan.decode_requirement().total_bytes;
    backend.0.store(16, Ordering::Relaxed);
    let error = plan
        .after_decode(size, admitted, &backend)
        .err()
        .unwrap()
        .to_string();
    assert!(error.starts_with("decoded frame requires "), "{error}");
    assert!(error.contains("admitted estimate was"), "{error}");
}

#[test]
fn overflow_and_larger_decoded_dimensions_keep_existing_errors() {
    let size = Size::new(16, 8).unwrap();
    let options = DevelopOptions {
        highlight: std::sync::Arc::new(highlight::OFF),
        ..Default::default()
    };
    let settings = ExrSettings {
        parallel_blocks: Some(2),
        ..Default::default()
    };
    let schedule = ScheduleOptions {
        memory_limit: 64 * 1024 * 1024,
        threads: 2,
        ..Default::default()
    };
    let error = FrameResourcePlan::prepare(
        Some(Probed::mosaic(size)),
        usize::MAX,
        &options,
        &settings,
        &schedule,
        4,
        &CpuBackend,
    )
    .err()
    .unwrap()
    .to_string();
    assert_eq!(error, "resource estimate overflows");
    let unknown = FrameResourcePlan::prepare(
        None,
        usize::MAX,
        &options,
        &settings,
        &schedule,
        4,
        &CpuBackend,
    )
    .unwrap();
    assert_eq!(
        unknown
            .after_decode(size, schedule.memory_limit, &CpuBackend)
            .err()
            .unwrap()
            .to_string(),
        "resource estimate overflows"
    );
    let plan = FrameResourcePlan::prepare(
        Some(Probed::mosaic(size)),
        100,
        &options,
        &settings,
        &schedule,
        4,
        &CpuBackend,
    )
    .unwrap();
    let admitted = plan.decode_requirement().total_bytes;
    let error = plan
        .after_decode(Size::new(32, 16).unwrap(), admitted, &CpuBackend)
        .err()
        .unwrap()
        .to_string();
    assert!(error.starts_with("decoded frame requires "), "{error}");
}

#[test]
fn public_estimate_keeps_unresolved_blocks_tied_to_the_calling_rayon_pool() {
    let size = Size::new(16, 8).unwrap();
    let options = DevelopOptions {
        // Pinned planning figures assume the unfiltered DWI working set.
        algorithm: crate::algorithms::configure(&crate::algorithms::DWI, &[]).unwrap(),
        demosaic_transfer: &transfer::LINEAR,
        highlight: std::sync::Arc::new(highlight::OFF),
        ..Default::default()
    };
    let settings = ExrSettings {
        compression: ExrCompression::Zips,
        ..Default::default()
    };
    for (workers, expected) in [(1, 10_586_624), (2, 10_684_928), (4, 10_881_536)] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        assert_eq!(
            pool.install(|| super::super::estimate(size, 100, &options, &settings, &CpuBackend))
                .unwrap(),
            expected
        );
    }
}

// Exercise encoder choices through the planner's phase boundary.
fn resolve_plan(
    size: Size,
    file_bytes: usize,
    options: &DevelopOptions,
    settings: &ExrSettings,
    schedule: &ScheduleOptions,
    frame_count: usize,
    backend: &dyn ComputeBackend,
) -> Result<(ExrSettings, usize)> {
    let plan = FrameResourcePlan::prepare(
        Some(Probed::mosaic(size)),
        file_bytes,
        options,
        settings,
        schedule,
        frame_count,
        backend,
    )?;
    let bytes = plan.decode_requirement().total_bytes;
    let resources = plan.after_decode(size, bytes, backend)?;
    Ok((resources.settings, bytes))
}

#[test]
fn automatic_blocks_follow_workers_budget_and_frame_count() {
    let size = Size::new(3464, 2304).unwrap();
    // Isolate encoder-block admission from the selected highlight algorithm.
    // The default RHI global solver has a larger conservative reservation.
    let options = DevelopOptions {
        highlight: std::sync::Arc::new(crate::highlight::OFF),
        ..Default::default()
    };
    let settings = ExrSettings::default();
    let mut schedule = ScheduleOptions {
        memory_limit: 4 * 1024 * 1024 * 1024,
        memory_policy: MemoryPolicy::Fixed(4 * 1024 * 1024 * 1024),
        threads: 32,
        ..Default::default()
    };
    assert_eq!(schedule.memory_limit, 4usize * 1024 * 1024 * 1024);
    // Deliberately resolve from a different pool than the scheduled workers.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let (resolved, bytes) = pool
        .install(|| {
            resolve_plan(
                size,
                24 * 1024 * 1024,
                &options,
                &settings,
                &schedule,
                4,
                &CpuBackend,
            )
        })
        .unwrap();
    assert_eq!(resolved.parallel_blocks, Some(32));
    let shared = CpuBackend
        .resources(size, options.algorithm.as_ref())
        .unwrap()
        .workspace_bytes;
    // Three overlapped frames each hold their own phases; demosaic scratch
    // is shared.
    assert!((bytes - shared) * 3 + shared <= schedule.memory_limit);
    let file = 24 * 1024 * 1024;
    let host = |blocks| {
        let settings = ExrSettings {
            parallel_blocks: Some(blocks),
            ..settings.clone()
        };
        host_bytes(
            Probed::mosaic(size),
            file,
            &options,
            &settings,
            None,
            Output::F32,
            false,
        )
        .unwrap()
    };
    // Encoding is the largest phase from two blocks on, so each block adds
    // its codec allowance.
    assert!(host(2) > host(1));
    schedule.memory_limit = host(7) * 3 + shared;
    let (resolved, bytes) =
        resolve_plan(size, file, &options, &settings, &schedule, 4, &CpuBackend).unwrap();
    assert_eq!(resolved.parallel_blocks, Some(7));
    assert_eq!((bytes - shared) * 3 + shared, schedule.memory_limit);
    // One frame alone may spend the whole budget on blocks.
    let (resolved, _) =
        resolve_plan(size, file, &options, &settings, &schedule, 1, &CpuBackend).unwrap();
    let alone = (1..=32)
        .rev()
        .find(|&b| host(b) + shared <= schedule.memory_limit)
        .unwrap();
    assert!(alone > 7);
    assert_eq!(resolved.parallel_blocks, Some(alone));
    schedule.memory_limit = host(1) + shared;
    let (resolved, bytes) =
        resolve_plan(size, file, &options, &settings, &schedule, 4, &CpuBackend).unwrap();
    assert_eq!(resolved.parallel_blocks, Some(1));
    assert_eq!(bytes, schedule.memory_limit);
    schedule.memory_limit -= 1;
    let (_, bytes) =
        resolve_plan(size, file, &options, &settings, &schedule, 4, &CpuBackend).unwrap();
    // A budget just below the full-frame minimum now tiles demosaic
    // scratch instead of rejecting a frame that can fit smaller work.
    assert!(bytes <= schedule.memory_limit);
    // Without any workspace beyond the frame's own phases, nothing fits: not
    // even half tiles, whose phases hold binary16 RGB.
    schedule.memory_limit = host_bytes(
        Probed::mosaic(size),
        file,
        &options,
        &ExrSettings {
            parallel_blocks: Some(1),
            ..settings.clone()
        },
        None,
        Output::HalfTiles,
        false,
    )
    .unwrap();
    let (_, bytes) =
        resolve_plan(size, file, &options, &settings, &schedule, 4, &CpuBackend).unwrap();
    assert!(bytes > schedule.memory_limit);
}
#[test]
fn explicit_blocks_keep_their_cap_and_small_images_bound_work() {
    let size = Size::new(3464, 2304).unwrap();
    let options = DevelopOptions::default();
    let mut settings = ExrSettings {
        parallel_blocks: Some(32),
        ..Default::default()
    };
    let schedule = ScheduleOptions {
        threads: 8,
        memory_limit: 1,
        ..Default::default()
    };
    let plan = FrameResourcePlan::prepare(
        Some(Probed::mosaic(size)),
        0,
        &options,
        &settings,
        &schedule,
        4,
        &CpuBackend,
    )
    .unwrap();
    let bytes = plan.decode_requirement().total_bytes;
    let resources = plan.after_decode(size, bytes, &CpuBackend).unwrap();
    assert_eq!(resources.settings.parallel_blocks, Some(8));
    assert!(bytes > schedule.memory_limit); // Explicit mode never silently falls back.
    settings.parallel_blocks = None;
    for compression in [
        encoding::ExrCompression::Dwaa,
        encoding::ExrCompression::Piz,
        encoding::ExrCompression::Zip,
        encoding::ExrCompression::Zips,
    ] {
        settings.compression = compression;
        assert_eq!(
            settings.block_limit(Size::new(1, 1).unwrap(), 32).unwrap(),
            1
        );
        assert_eq!(settings.block_limit(size, 1).unwrap(), 1);
    }
    settings.parallel_blocks = Some(0);
    assert!(settings.block_limit(size, 32).is_err());
    settings.parallel_blocks = None;
    assert!(settings.block_limit(size, 0).is_err());
}

#[test]
fn rhi_known_frame_refines_the_lease_from_measured_scratch() {
    let size = Size::new(1024, 768).unwrap();
    let options = DevelopOptions::default();
    let settings = ExrSettings {
        parallel_blocks: Some(1),
        ..Default::default()
    };
    let schedule = ScheduleOptions {
        memory_limit: 256 * 1024 * 1024,
        threads: 2,
        ..Default::default()
    };
    let plan = FrameResourcePlan::prepare(
        Some(Probed::mosaic(size)),
        100,
        &options,
        &settings,
        &schedule,
        4,
        &CpuBackend,
    )
    .unwrap();
    let initial = plan.decode_requirement();
    assert!(!initial.exclusive);
    let scratch = 32 * 1024 * 1024;
    let resources = plan
        .after_decode_with_scratch(
            &options,
            false,
            Probed::mosaic(size),
            initial.total_bytes,
            &CpuBackend,
            Some(scratch),
        )
        .unwrap();
    let target = resources.reservation_target.unwrap();
    // Measured scratch joins the Bayer phase, which now outgrows encoding;
    // it is not added to the demosaic or encode storage released before it.
    assert_eq!(
        target.total_bytes,
        host_bytes(
            Probed::mosaic(size),
            100,
            &options,
            &settings,
            Some(scratch),
            Output::F32,
            false,
        )
        .unwrap()
            + initial.shared_workspace_bytes
    );
    assert!(target.total_bytes > initial.total_bytes);
    assert!(target.total_bytes < initial.total_bytes + scratch);
    assert_eq!(
        target.shared_workspace_bytes,
        initial.shared_workspace_bytes
    );
    assert_eq!(resources.settings.parallel_blocks, Some(1));
    assert!(target.total_bytes < estimate(size, 100, &options, &settings, &CpuBackend).unwrap());
}

/// An RGB source whose left `clipped` columns sit at 0.9 in every channel.
fn rgb_frame(size: Size, clipped: usize) -> crate::raw::RgbFrame {
    use crate::image::{Orientation, Plane, Rect, RgbImage};
    crate::raw::RgbFrame {
        rgb: RgbImage::from_planes(std::array::from_fn(|_| {
            Plane::from_fn(size, |x, y| {
                if x < clipped {
                    0.9
                } else {
                    0.2 + 0.1 * ((x + y) % 7) as f32 / 7.
                }
            })
        }))
        .unwrap(),
        crop: Rect::full(size),
        active_area: Rect::full(size),
        source_orientation: Orientation(1),
        applied_orientation: Orientation(1),
        white_level: 65535.,
        clipping: None,
        demosaic: String::new(),
        metadata: Default::default(),
        trace: Default::default(),
    }
}

#[test]
fn rgb_sources_reserve_decoded_planes_without_demosaic_workspace() {
    let size = Size::new(1024, 768).unwrap();
    let file = 1024 * 1024;
    // RHI configured: an unclipped RGB source measures no graph scratch.
    // The post-filter is off here; see the next test for it on.
    let defaults = DevelopOptions::default();
    let options = DevelopOptions {
        algorithm: defaults.algorithm.unfiltered().unwrap().clone(),
        ..defaults
    };
    let settings = ExrSettings {
        parallel_blocks: Some(1),
        ..Default::default()
    };
    let schedule = ScheduleOptions {
        memory_limit: 1024 * 1024 * 1024,
        threads: 2,
        ..Default::default()
    };
    let prepare = |probed| {
        FrameResourcePlan::prepare(
            Some(probed),
            file,
            &options,
            &settings,
            &schedule,
            1,
            &CpuBackend,
        )
        .unwrap()
    };
    // Decoding holds the file twice, the decoder's samples and three f32
    // planes; that outweighs encoding a frame this size.
    let expected = size.pixels() * 24 + 2 * file + FIXED_BYTES;
    let rgb = Probed {
        size,
        layout: Layout::Rgb,
    };
    let frame = rgb_frame(size, 0);
    let plan = prepare(rgb);
    let admitted = plan.decode_requirement();
    assert_eq!(admitted.total_bytes, expected);
    assert_eq!(admitted.shared_workspace_bytes, 0);
    let target = plan
        .after_decode_rgb(&frame, [None; 3], admitted.total_bytes, &CpuBackend)
        .unwrap()
        .reservation_target
        .unwrap();
    assert_eq!(target.total_bytes, expected);
    // A probe that only knew the size admitted a mosaic: grow to the RGB plan.
    let plan = prepare(Probed::mosaic(size));
    let admitted = plan.decode_requirement().total_bytes;
    let target = plan
        .after_decode_rgb(&frame, [None; 3], admitted, &CpuBackend)
        .unwrap()
        .reservation_target
        .unwrap();
    assert_eq!(target.total_bytes, expected);
    assert_eq!(target.shared_workspace_bytes, 0);
}

/// The post-filter of an RGB source holds the planes, their filtered
/// copies and one row-pass plane, more than decoding a frame this size.
#[test]
fn the_rgb_post_filter_reserves_its_planes() {
    let size = Size::new(1024, 768).unwrap();
    let file = 1024 * 1024;
    let options = DevelopOptions::default();
    assert!(options.rgb_post_filter().is_some());
    let settings = ExrSettings {
        parallel_blocks: Some(1),
        ..Default::default()
    };
    let schedule = ScheduleOptions {
        memory_limit: 1024 * 1024 * 1024,
        threads: 2,
        ..Default::default()
    };
    let rgb = Probed {
        size,
        layout: Layout::Rgb,
    };
    let plan = FrameResourcePlan::prepare(
        Some(rgb),
        file,
        &options,
        &settings,
        &schedule,
        1,
        &CpuBackend,
    )
    .unwrap();
    let filter = size.pixels() * 28 + FIXED_BYTES;
    assert!(filter > size.pixels() * 24 + 2 * file + FIXED_BYTES);
    assert_eq!(plan.decode_requirement().total_bytes, filter);
}

#[test]
fn clipped_rgb_sources_grow_to_their_measured_graph() {
    let size = Size::new(1024, 768).unwrap();
    let file = 1024 * 1024;
    let options = DevelopOptions::default();
    let settings = ExrSettings {
        parallel_blocks: Some(1),
        ..Default::default()
    };
    let schedule = ScheduleOptions {
        memory_limit: 4 * 1024 * 1024 * 1024,
        threads: 2,
        ..Default::default()
    };
    let rgb = Probed {
        size,
        layout: Layout::Rgb,
    };
    let plan = FrameResourcePlan::prepare(
        Some(rgb),
        file,
        &options,
        &settings,
        &schedule,
        1,
        &CpuBackend,
    )
    .unwrap();
    let admitted = plan.decode_requirement().total_bytes;
    // A third of the frame clipped in every channel.
    let frame = rgb_frame(size, 340);
    let clipping = [Some(0.9); 3];
    let scratch = options
        .highlight
        .scratch_bytes_rgb(&frame.rgb, frame.active_area, clipping)
        .unwrap();
    assert!(scratch > size.pixels() * 12, "{scratch}");
    let target = plan
        .after_decode_rgb(&frame, clipping, admitted, &CpuBackend)
        .unwrap()
        .reservation_target
        .unwrap();
    // The highlight phase holds the planes and the graph, and now leads.
    assert_eq!(
        target.total_bytes,
        size.pixels() * 12 + scratch + FIXED_BYTES
    );
    assert!(target.total_bytes > admitted);
}

#[test]
fn infeasible_frames_report_a_sufficient_tiled_floor() {
    let size = Size::new(6000, 4000).unwrap();
    let file_bytes = 30_000_000;
    let options = DevelopOptions {
        algorithm: crate::algorithms::configure(&crate::algorithms::MLRI, &[]).unwrap(),
        highlight: std::sync::Arc::new(highlight::OFF),
        ..Default::default()
    };
    let settings = ExrSettings::default();
    let plan = |memory_limit| {
        let schedule = ScheduleOptions {
            memory_limit,
            memory_policy: MemoryPolicy::Fixed(memory_limit),
            threads: 4,
            ..Default::default()
        };
        FrameResourcePlan::prepare(
            Some(Probed::mosaic(size)),
            file_bytes,
            &options,
            &settings,
            &schedule,
            1,
            &CpuBackend,
        )
        .unwrap()
        .decode_requirement()
        .total_bytes
    };
    let limit = 128 * 1024 * 1024;
    let floor = plan(limit);
    let untiled = estimate(
        size,
        file_bytes,
        &options,
        &ExrSettings {
            parallel_blocks: Some(1),
            ..Default::default()
        },
        &CpuBackend,
    )
    .unwrap();
    // MLRI's 224-byte scratch is tiled away; full host images remain.
    assert!(floor > limit && floor < untiled / 4, "{floor} {untiled}");
    assert_eq!(plan(floor), floor);
    assert_eq!(
        super::super::floor_error("frame", floor, limit),
        format!(
            "frame needs at least {} of memory; memory limit is 128M",
            format_bytes(floor)
        )
    );
}

#[test]
fn sequential_phases_reserve_their_largest_not_their_sum() {
    // 24.5 MP: RHI scratch and decoder storage are released before the
    // full-frame buffers are allocated, so neither adds to the reservation.
    let size = Size::new(6064, 4042).unwrap();
    let file = 26 * 1024 * 1024;
    let options = DevelopOptions {
        algorithm: crate::algorithms::configure(&crate::algorithms::MLRI, &[]).unwrap(),
        ..Default::default()
    };
    let settings = ExrSettings {
        parallel_blocks: Some(1),
        ..Default::default()
    };
    let host = |scratch| {
        host_bytes(
            Probed::mosaic(size),
            file,
            &options,
            &settings,
            Some(scratch),
            Output::F32,
            false,
        )
        .unwrap()
    };
    let buffers = Output::F32.frame_buffers(size).unwrap();
    // The demosaic phase (mosaic and RGB) is the largest.
    assert_eq!(host(0), buffers + FIXED_BYTES);
    // A 247 MB measured graph still fits inside that phase.
    assert_eq!(host(247_000_000), host(0));
    // A larger graph sets the Bayer phase: the mosaic plus the graph.
    let large = 400_000_000;
    assert_eq!(host(large), size.pixels() * 4 + large + FIXED_BYTES);
}

#[test]
fn half_tiles_hold_binary16_rgb_and_skip_the_colour_pass() {
    let size = Size::new(6064, 4042).unwrap();
    let file = 26 * 1024 * 1024;
    let mut options = DevelopOptions {
        algorithm: crate::algorithms::configure(&crate::algorithms::MLRI, &[]).unwrap(),
        highlight: std::sync::Arc::new(highlight::OFF),
        ..Default::default()
    };
    let settings = ExrSettings {
        parallel_blocks: Some(1),
        ..Default::default()
    };
    let host = |output| {
        host_bytes(
            Probed::mosaic(size),
            file,
            &options,
            &settings,
            None,
            output,
            false,
        )
        .unwrap()
    };
    // Decoding (sensor samples, mosaic and source) now outgrows demosaic's
    // mosaic and half RGB; both are below f32 RGB's demosaic phase.
    let pixels = size.pixels();
    assert_eq!(host(Output::HalfTiles), pixels * 8 + 2 * file + FIXED_BYTES);
    assert_eq!(host(Output::F32), pixels * 16 + FIXED_BYTES);
    // A budget the f32 frame cannot meet tiles in binary16 instead.
    let total = host(Output::HalfTiles) + 64 * 1024 * 1024;
    let limited = limited_backend(
        &CpuBackend,
        total,
        Probed::mosaic(size),
        file,
        &options,
        &settings,
        None,
    )
    .unwrap();
    assert!(
        limited
            .writes_half_tiles(size, options.algorithm.as_ref())
            .unwrap()
    );
    assert_eq!(
        output(Probed::mosaic(size), &options, &limited).unwrap(),
        Output::HalfTiles
    );
    let workspace =
        shared_workspace(Probed::mosaic(size), &options, &limited, Output::HalfTiles).unwrap();
    assert!(workspace > 0 && host(Output::HalfTiles) + workspace <= total);
    // Float samples, and RGB highlight stages that are not pointwise, keep f32.
    let float = ExrSettings {
        sample_type: crate::encoding::ExrSampleType::Float,
        ..settings.clone()
    };
    assert!(!half_tiles(&options, &float));
    assert!(half_tiles(&options, &settings));
    options.highlight = std::sync::Arc::new(crate::highlight::RHI);
    assert!(half_tiles(&options, &settings));
}

/// A backend that runs the axial CA pass on its GPU adds the bytes it holds to
/// the shared workspace, once the pass is on and for mosaics only.
#[test]
fn the_axial_pass_reserves_its_gpu_bytes_in_the_shared_workspace() {
    struct Axial;
    impl ComputeBackend for Axial {
        fn axial_ca_bytes(&self, _: Size, _: &crate::axial_ca::Settings) -> Option<usize> {
            Some(1 << 20)
        }
        fn name(&self) -> &'static str {
            "axial"
        }
        fn supports(&self, algorithm: &dyn crate::backend::DemosaicAlgorithm) -> bool {
            CpuBackend.supports(algorithm)
        }
        fn working_bytes(
            &self,
            size: Size,
            algorithm: &dyn crate::backend::DemosaicAlgorithm,
        ) -> Result<usize> {
            CpuBackend.working_bytes(size, algorithm)
        }
        fn demosaic(
            &self,
            algorithm: &dyn crate::backend::DemosaicAlgorithm,
            input: &crate::image::CfaImage<crate::image::Interpolation>,
        ) -> Result<crate::image::RgbImage<crate::image::Interpolation>> {
            CpuBackend.demosaic(algorithm, input)
        }
    }
    let size = Size::new(64, 48).unwrap();
    let frame = Probed::mosaic(size);
    let off = DevelopOptions::default();
    let on = DevelopOptions {
        axial_ca: Some(Default::default()),
        ..DevelopOptions::default()
    };
    let shared =
        |options: &DevelopOptions| shared_workspace(frame, options, &Axial, Output::F32).unwrap();
    assert_eq!(shared(&on), shared(&off) + (1 << 20));
    assert_eq!(gpu_axial_ca(frame, &off, &Axial), None);
    assert_eq!(gpu_axial_ca(frame, &on, &CpuBackend), None);
    assert_eq!(gpu_axial_ca(frame, &on, &Axial), Some(1 << 20));
}

#[test]
fn decoder_downscaled_clips_are_planned_as_the_rgb_they_deliver() {
    use crate::{
        prores::{ColorTags, FrameRate, mov},
        raw::{DecodeRequest, Decoded, Level, Samples},
        source::{self, FrameSource},
    };
    use proresraw_rs::synth::{Rng, Spec, random_frame};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("A001.mov");
    let spec = Spec {
        valid_tiles: true,
        ..Spec::new(128, 96, proresraw_rs::BayerPattern::Rggb)
    };
    let format = mov::VideoFormat {
        fourcc: *b"aprn",
        compressor: "Apple ProRes RAW",
        width: spec.width,
        height: spec.height,
        rate: FrameRate::new(25, 1).unwrap(),
        color: ColorTags::UNSPECIFIED,
        pixel_aspect: (1, 1),
    };
    let mut writer = mov::MovWriter::create(&path, format, 1, true).unwrap();
    writer
        .write(0, &random_frame(&spec, &mut Rng::new(7)))
        .unwrap();
    writer.finish().unwrap().finish().unwrap();
    let input = FrameSource::clip_frame(&path, 0);
    let file = source::stored_bytes(&input).unwrap();
    let settings = ExrSettings::default();
    let schedule = ScheduleOptions {
        memory_limit: 1 << 32,
        threads: 2,
        ..Default::default()
    };
    for samples in Level::ALL.map(Samples::Downscaled) {
        let options = DevelopOptions {
            samples,
            highlight: std::sync::Arc::new(highlight::OFF),
            ..Default::default()
        };
        let probed = source::probe(&input, samples).unwrap();
        let plan = FrameResourcePlan::prepare(
            probed,
            file,
            &options,
            &settings,
            &schedule,
            1,
            &CpuBackend,
        )
        .unwrap();
        assert_eq!(plan.layout, Layout::Rgb);
        let Decoded::Rgb(frame) =
            source::decode(&input, DecodeRequest::for_options(&options)).unwrap()
        else {
            panic!("asked the decoder for RGB");
        };
        assert_eq!(probed.map(|p| p.size), Some(frame.rgb.size()));
        // Admitted as the RGB it is: nothing to replan after decode.
        let admitted = plan.decode_requirement().total_bytes;
        let resources = plan
            .after_decode_rgb(&frame, [Some(1.); 3], admitted, &CpuBackend)
            .unwrap();
        assert!(
            resources.reservation_target.is_none(),
            "{samples:?} replanned"
        );
    }
}

/// A deferred mosaic (ProRes RAW at full size, RHI on the gathered tiles)
/// develops within what admission granted: it is planned with the same
/// scratch, not RHI's per-pixel declaration.
#[test]
fn a_deferred_mosaic_fits_its_admission() {
    let size = Size::new(4224, 3024).unwrap();
    let file = 8 * 1024 * 1024;
    let options = DevelopOptions::default();
    assert!(options.highlight.measures_scratch());
    let settings = ExrSettings {
        parallel_blocks: Some(1),
        ..Default::default()
    };
    let schedule = ScheduleOptions {
        memory_limit: 64 * 1024 * 1024 * 1024,
        threads: 2,
        ..Default::default()
    };
    let plan = FrameResourcePlan::prepare(
        Some(Probed::mosaic(size)),
        file,
        &options,
        &settings,
        &schedule,
        4,
        &CpuBackend,
    )
    .unwrap();
    let admitted = plan.decode_requirement().total_bytes;
    let resources = plan
        .after_decode_deferred(size, Layout::Mosaic, admitted, &CpuBackend)
        .unwrap();
    if let Some(target) = resources.reservation_target {
        assert!(
            target.total_bytes <= admitted,
            "{} > {admitted}",
            target.total_bytes
        );
    }
}
