//! A frame's mosaic kept on the GPU between operations: a GPU decode parks
//! the mosaic it decodes in the arena, the axial CA pass its corrected
//! mosaic, and the demosaic claims it
//! instead of uploading the plane, patched with the sites the host rewrote
//! since ([`vkraw_core::backend::Resident`]).
use crate::{State, arena, gpu, staging};
use anyhow::{Context, Result};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};
use vkraw_core::backend::Resident;

/// Names every parked mosaic in the process, so a token never matches a
/// block of another backend.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// A name for the next parked mosaic.
pub(crate) fn next_frame() -> u64 {
    FRAMES.fetch_add(1, Ordering::Relaxed)
}

/// The tag of a parked mosaic of `bytes` named `frame`, `sparse` when its
/// host frame holds only some tiles ([`Resident::sparse`]).
pub(crate) fn tag(frame: u64, bytes: u64, sparse: bool) -> arena::Tag {
    arena::Tag {
        frame,
        stage: match sparse {
            true => arena::Stage::SparseMosaic,
            false => arena::Stage::Mosaic,
        },
        bytes,
    }
}

/// The tag of a deferred frame's parked RGB, `bytes` long, named `frame`
/// ([`vkraw_core::backend::ParkedRgb`]).
pub(crate) fn rgb_tag(frame: u64, bytes: u64) -> arena::Tag {
    arena::Tag {
        frame,
        stage: arena::Stage::SparseRgb,
        bytes,
    }
}

pub(crate) struct Pipelines {
    layout: wgpu::BindGroupLayout,
    scatter: wgpu::ComputePipeline,
}
impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        use gpu::Binding::{Read, Uniform, Write};
        let layout = gpu::layout(device, "patch", &[Write, Read, Read, Uniform]);
        let [scatter] = gpu::pipelines(
            device,
            &layout,
            "patch",
            include_str!("patch.wgsl"),
            ["scatter"],
        );
        Self { layout, scatter }
    }
}

const WORKGROUP: u32 = 256;

/// The patch of `resident` when it may be claimed for a plane of `pixels`:
/// no unrecorded write since the park, and at most a quarter of the sites,
/// beyond which uploading the plane is cheaper; a sparse copy has no plane
/// to upload, so any patch is claimed.
fn claimable_patch(resident: &Resident, pixels: usize) -> Option<&[u32]> {
    resident
        .patch()
        .filter(|patch| resident.is_sparse() || patch.len() * 4 <= pixels)
}

/// The bytes a claim's patch adds to the frame's declaration: its sites
/// and values, staged and on the GPU, 16 per site.
pub(crate) fn patch_bytes(resident: Option<&Resident>, pixels: usize) -> usize {
    resident
        .and_then(|resident| claimable_patch(resident, pixels))
        .map_or(0, |patch| patch.len() * 16)
}

/// The bits of `samples` at `sites`, and how many: the patch the host
/// rewrote, checked against the plane before the GPU sees it.
fn patch_values(samples: &[f32], sites: &[u32]) -> Result<(Vec<u32>, u32)> {
    let count = u32::try_from(sites.len()).context("GPU patch too large")?;
    let values = sites
        .par_iter()
        .map(|&site| samples.get(site as usize).map(|v| v.to_bits()))
        .collect::<Option<_>>()
        .context("GPU patch site outside the mosaic")?;
    Ok((values, count))
}

impl super::VulkanBackend {
    /// The frame's input plane in the recording frame's lease. When
    /// `resident` names a parked block that is still there and its patch is
    /// at most a quarter of the plane's sites, that block is claimed, copied
    /// into a working plane and the patch scattered into the copy: the
    /// demosaic transforms its input in place, and the claimed block, left
    /// as it was parked, is parked again when the frame's lease returns.
    /// Otherwise `samples` are uploaded.
    pub(crate) fn input_plane(
        &self,
        state: &State,
        label: &'static str,
        samples: &[f32],
        usage: wgpu::BufferUsages,
        resident: Option<&Resident>,
    ) -> Result<wgpu::Buffer> {
        let bytes = (samples.len() * 4) as u64;
        if let Some(resident) = resident
            && let Some(patch) = claimable_patch(resident, samples.len())
        {
            let tag = tag(resident.frame(), bytes, resident.is_sparse());
            let claimed = {
                let mut held = state.borrow_mut();
                let crate::DeviceState { arena, frame, .. } = &mut *held;
                // Invariant: as for `workspace_buffer`.
                let lease = frame.as_mut().expect("no frame lease is open");
                arena.claim(lease, tag, usage | wgpu::BufferUsages::COPY_SRC)
            };
            if let Some(parked) = claimed {
                self.profile(state, |frame| frame.profile.claim_bytes += bytes as usize);
                return match self.host(|| patch_values(samples, patch)) {
                    Ok((values, count)) => {
                        // The working plane takes the place of the upload's
                        // staging block in the frame's declaration.
                        let input = self.workspace_buffer(
                            state,
                            label,
                            bytes,
                            usage | wgpu::BufferUsages::COPY_DST,
                        );
                        let mut encoder =
                            self.device
                                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                    label: Some("resident copy"),
                                });
                        encoder.copy_buffer_to_buffer(&parked, 0, &input, 0, bytes);
                        self.queue.submit([encoder.finish()]);
                        self.patch(state, &input, patch, &values, count)?;
                        state.borrow_mut().repark = Some((parked, tag));
                        Ok(input)
                    }
                    // A patch the plane cannot take is the token's fault, not
                    // the GPU's: overwrite the claimed block with the plane,
                    // which then no longer holds what was parked.
                    Err(_) if resident.is_sparse() => {
                        return Err(vkraw_core::backend::SparseDeclined.into());
                    }
                    Err(error) => {
                        eprintln!("warning: {error:#}; uploading the plane instead");
                        self.upload_into(state, &parked, bytemuck::cast_slice(samples))?;
                        Ok(parked)
                    }
                };
            }
        }
        // A sparse frame's host samples are not the mosaic.
        if resident.is_some_and(Resident::is_sparse) {
            return Err(vkraw_core::backend::SparseDeclined.into());
        }
        self.upload_plane(state, label, bytemuck::cast_slice(samples), usage)
    }

    /// Write `values` at `sites`, `count` of each, into `mosaic`: one staged
    /// upload of both, and one dispatch.
    pub(crate) fn patch(
        &self,
        state: &State,
        mosaic: &wgpu::Buffer,
        sites: &[u32],
        values: &[u32],
        count: u32,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let bytes = (sites.len() * 4) as u64;
        let input = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let site_buffer = self.workspace_buffer(state, "patch sites", bytes, input);
        let value_buffer = self.workspace_buffer(state, "patch values", bytes, input);
        let mut block =
            staging::Block::new(self.workspace_buffer(state, "staging", bytes * 2, staging::USAGE));
        let start = std::time::Instant::now();
        self.upload(
            &mut block,
            &[
                staging::Write {
                    buffer: &site_buffer,
                    offset: 0,
                    data: bytemuck::cast_slice(sites),
                },
                staging::Write {
                    buffer: &value_buffer,
                    offset: 0,
                    data: bytemuck::cast_slice(values),
                },
            ],
        )?;
        // Uploaded bytes, though the plane counts as claimed.
        self.profile(state, |frame| {
            frame.profile.upload_ms += start.elapsed().as_secs_f64() * 1000.;
            frame.profile.upload_bytes += bytes as usize * 2;
        });
        let groups = count.div_ceil(WORKGROUP);
        let gx = groups.min(self.limits.max_compute_workgroups_per_dimension);
        let gy = groups.div_ceil(gx);
        let parameters = self.workspace_upload(
            state,
            "patch parameters",
            bytemuck::cast_slice(&[count, gx * WORKGROUP, 0, 0]),
            wgpu::BufferUsages::UNIFORM,
        );
        let pipelines = self.patch.get_or_init(|| Pipelines::new(&self.device));
        let bindings = gpu::group(
            self,
            state,
            &pipelines.layout,
            "patch",
            &[mosaic, &site_buffer, &value_buffer, &parameters],
        );
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("patch"),
            });
        gpu::dispatch(
            &mut encoder,
            "patch",
            &pipelines.scatter,
            &bindings,
            &[],
            [gx, gy],
        );
        self.queue.submit([encoder.finish()]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::VulkanBackend;
    use vkraw_core::{
        axial_ca::Settings,
        backend::{ComputeBackend, DemosaicAlgorithm, Developed, Output, Resident},
        color::processing::PixelColor,
        develop::{CropMode, DevelopOptions, DevelopedPixels},
        image::{BayerPattern, CfaImage, Linear, Plane, Rect, Size},
        raw::RawFrame,
        transfer::{DemosaicTransfer, LOG},
    };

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

    const PATTERN: BayerPattern = BayerPattern::Rggb;

    /// An RGGB mosaic with coloured edges for the axial pass, and a disc
    /// clipped at 1 for the highlight method.
    fn mosaic(size: Size) -> CfaImage<Linear> {
        let plane = Plane::from_fn(size, |x, y| {
            let c = PATTERN.channel(x, y);
            let (fx, fy) = (x as f32, y as f32);
            let edge = 0.5 + 0.5 * ((fx.rem_euclid(41.) - 20.) / [2., 1., 3.][c]).tanh();
            let disc = (fx - 90.).hypot(fy - 70.) < 18.;
            let noise = ((x * 7919 + y * 104_729) % 97) as f32 * 1e-4;
            if disc {
                1.
            } else {
                0.05 + [0.5, 0.6, 0.4][c] * edge + noise
            }
        });
        CfaImage::new(plane, PATTERN).unwrap()
    }

    fn color() -> PixelColor {
        PixelColor::new([1.8, 1., 1.4], vkraw_core::color::matrix::IDENTITY)
    }

    /// The f32 RGB bits of a timed develop of `input`, and the profile's
    /// claims and uploads.
    fn develop(
        gpu: &VulkanBackend,
        input: &CfaImage<Linear>,
        resident: Option<&Resident>,
    ) -> (Vec<u32>, usize, usize) {
        let algorithm = vkraw_core::algorithms::default_bayer();
        let developed = gpu
            .try_develop_resident(
                algorithm.as_ref(),
                input,
                &LOG,
                &color(),
                Output::Float,
                resident,
                &mut vkraw_core::trace::Route::timed(true),
            )
            .unwrap()
            .unwrap();
        let Developed::Rgb(rgb) = developed else {
            panic!("float output")
        };
        let bits = rgb
            .planes()
            .iter()
            .flat_map(|plane| plane.data().iter().map(|v| v.to_bits()))
            .collect();
        let profile = gpu.last_benchmark_profile().unwrap();
        (bits, profile.claims, profile.uploads)
    }

    /// The axial pass's corrected mosaic and its token.
    fn park(gpu: &VulkanBackend, input: &CfaImage<Linear>) -> (Plane, Resident) {
        let (plane, resident) = gpu
            .gpu_axial_ca_mosaic(
                input,
                [1.; 3],
                &Settings::default(),
                &mut Default::default(),
            )
            .unwrap()
            .unwrap();
        (plane, resident.unwrap())
    }
    fn cfa(plane: Plane) -> CfaImage<Linear> {
        CfaImage::new(plane, PATTERN).unwrap()
    }

    #[test]
    fn every_develop_of_a_parked_mosaic_claims_it_until_it_is_evicted() {
        let Some(gpu) = gpu() else { return };
        let (corrected, resident) = park(&gpu, &mosaic(Size::new(192, 144).unwrap()));
        let corrected = cfa(corrected);
        let (uploaded, claims, uploads) = develop(&gpu, &corrected, None);
        assert_eq!((claims, uploads), (0, 1));
        for _ in 0..3 {
            let (claimed, claims, uploads) = develop(&gpu, &corrected, Some(&resident));
            assert_eq!((claims, uploads), (1, 0));
            assert!(
                claimed == uploaded,
                "the claimed mosaic develops differently"
            );
        }
        // Evicted between develops, the copy is gone: the next upload.
        gpu.release_workspace();
        let (developed, claims, uploads) = develop(&gpu, &corrected, Some(&resident));
        assert_eq!((claims, uploads), (0, 1));
        assert!(developed == uploaded);
    }

    /// The parked block keeps the axial pass's mosaic, so each develop
    /// patches its own copy: frames that rewrote the same sites with
    /// different values, as RHI's finish does under another white balance,
    /// each develop what their upload develops, in either order.
    #[test]
    fn frames_with_different_values_at_the_patched_sites_each_develop_their_own() {
        let Some(gpu) = gpu() else { return };
        let (corrected, mut resident) = park(&gpu, &mosaic(Size::new(192, 144).unwrap()));
        let sites: Vec<usize> = (0..corrected.size().pixels()).step_by(41).collect();
        resident.record(sites.iter().copied());
        let rewritten = |scale: f32| {
            let mut plane = corrected.clone();
            for &site in &sites {
                plane.data_mut()[site] *= scale;
            }
            cfa(plane)
        };
        let frames = [rewritten(1.5), rewritten(0.7), rewritten(1.5)];
        for frame in &frames {
            let (patched, claims, uploads) = develop(&gpu, frame, Some(&resident));
            assert_eq!((claims, uploads), (1, 0));
            assert!(patched == develop(&gpu, frame, None).0);
        }
    }

    #[test]
    fn a_patched_claim_develops_as_the_upload_of_the_rewritten_mosaic() {
        let Some(gpu) = gpu() else { return };
        let (mut corrected, mut resident) = park(&gpu, &mosaic(Size::new(192, 144).unwrap()));
        let sites: Vec<usize> = (0..corrected.size().pixels()).step_by(37).collect();
        for &site in &sites {
            let sample = &mut corrected.data_mut()[site];
            *sample = *sample * 1.5 + 1e-3;
        }
        resident.record(sites);
        let corrected = cfa(corrected);
        let (patched, claims, uploads) = develop(&gpu, &corrected, Some(&resident));
        assert_eq!((claims, uploads), (1, 0));
        let (uploaded, _, _) = develop(&gpu, &corrected, None);
        assert!(
            patched == uploaded,
            "the patched mosaic develops differently"
        );
    }

    #[test]
    fn a_patch_outside_the_mosaic_uploads_the_plane_into_the_claimed_block() {
        let Some(gpu) = gpu() else { return };
        let (corrected, mut resident) = park(&gpu, &mosaic(Size::new(192, 144).unwrap()));
        resident.record([0, corrected.size().pixels() + 5]);
        let corrected = cfa(corrected);
        let (developed, claims, uploads) = develop(&gpu, &corrected, Some(&resident));
        assert_eq!((claims, uploads), (1, 1));
        assert!(developed == develop(&gpu, &corrected, None).0);
    }

    #[test]
    fn an_unrecorded_host_write_after_the_park_prevents_the_claim() {
        let Some(gpu) = gpu() else { return };
        let (mut corrected, mut resident) = park(&gpu, &mosaic(Size::new(192, 144).unwrap()));
        corrected.data_mut()[1000] += 0.25;
        resident.bump();
        let corrected = cfa(corrected);
        let (developed, claims, uploads) = develop(&gpu, &corrected, Some(&resident));
        assert_eq!((claims, uploads), (0, 1));
        assert!(developed == develop(&gpu, &corrected, None).0);
    }

    #[test]
    fn a_parked_mosaic_evicted_under_a_tight_limit_falls_back_to_the_upload() {
        let size = Size::new(192, 144).unwrap();
        let Some(probe) = gpu() else { return };
        let algorithm = vkraw_core::algorithms::default_bayer();
        let axial = probe
            .gpu_axial_ca_bytes(size, &Settings::default())
            .unwrap();
        let frame = probe.working_bytes(size, algorithm.as_ref()).unwrap();
        drop(probe);
        let tight = VulkanBackend::new()
            .unwrap()
            .with_memory_limit(axial.max(frame))
            .unwrap();
        let (corrected, resident) = park(&tight, &mosaic(size));
        let corrected = cfa(corrected);
        // Admitting the frame's lease evicts the free blocks the pass left,
        // the parked mosaic first.
        let (developed, claims, uploads) = develop(&tight, &corrected, Some(&resident));
        assert_eq!((claims, uploads), (0, 1));
        assert!(developed == develop(&tight, &corrected, None).0);
    }

    /// The upload route of a backend: everything a develop calls, except
    /// that the parked mosaic is never claimed.
    struct Uploading<'a>(&'a VulkanBackend);
    impl ComputeBackend for Uploading<'_> {
        fn name(&self) -> &'static str {
            self.0.name()
        }
        fn supports(&self, algorithm: &dyn DemosaicAlgorithm) -> bool {
            self.0.supports(algorithm)
        }
        fn working_bytes(
            &self,
            size: Size,
            algorithm: &dyn DemosaicAlgorithm,
        ) -> anyhow::Result<usize> {
            self.0.working_bytes(size, algorithm)
        }
        fn demosaic(
            &self,
            algorithm: &dyn DemosaicAlgorithm,
            input: &CfaImage<vkraw_core::image::Interpolation>,
        ) -> anyhow::Result<vkraw_core::image::RgbImage<vkraw_core::image::Interpolation>> {
            self.0.demosaic(algorithm, input)
        }
        fn solve_laplacian(
            &self,
            system: &vkraw_core::laplacian::Hierarchy,
            budget: vkraw_core::laplacian::Budget,
            route: &mut vkraw_core::trace::Route,
        ) -> anyhow::Result<Vec<f32>> {
            self.0.solve_laplacian(system, budget, route)
        }
        fn try_axial_ca_mosaic(
            &self,
            mosaic: &CfaImage<Linear>,
            clipping: [f32; 3],
            settings: &Settings,
            route: &mut vkraw_core::trace::Route,
        ) -> anyhow::Result<Option<(Plane, Option<Resident>)>> {
            self.0
                .try_axial_ca_mosaic(mosaic, clipping, settings, route)
        }
        fn supports_transfer(
            &self,
            algorithm: &dyn DemosaicAlgorithm,
            curve: &dyn DemosaicTransfer,
        ) -> bool {
            self.0.supports_transfer(algorithm, curve)
        }
        /// Uploads: the parked copy is never named.
        fn try_develop_resident(
            &self,
            algorithm: &dyn DemosaicAlgorithm,
            input: &CfaImage<Linear>,
            curve: &dyn DemosaicTransfer,
            color: &PixelColor,
            output: Output,
            _: Option<&Resident>,
            route: &mut vkraw_core::trace::Route,
        ) -> anyhow::Result<Option<Developed>> {
            self.0
                .try_develop_resident(algorithm, input, curve, color, output, None, route)
        }
    }

    /// The whole develop with the axial pass on the GPU, highlights off or
    /// RHI, whole or with the border mirrored: the demosaic claims the
    /// parked mosaic, patched with what the host rewrote, and develops
    /// what the upload route develops.
    #[test]
    fn developing_with_the_parked_mosaic_matches_the_upload_route() {
        let Some(gpu) = gpu() else { return };
        let size = Size::new(192, 144).unwrap();
        let inset = Rect {
            x: 6,
            y: 4,
            width: 178,
            height: 132,
        };
        for (highlight, active, crop) in [
            ("off", Rect::full(size), CropMode::Full),
            ("off", inset, CropMode::ActiveArea),
            ("rhi", inset, CropMode::ActiveArea),
            ("rhi", Rect::full(size), CropMode::Full),
        ] {
            let frame = RawFrame {
                mosaic: mosaic(size),
                crop: active,
                active_area: active,
                source_orientation: vkraw_core::image::Orientation(1),
                applied_orientation: vkraw_core::image::Orientation(1),
                clipping: [1.; 3],
                white_level: 1.,
                lateral_ca: None,
                metadata: Default::default(),
                gpu_resident: None,
                trace: Default::default(),
            };
            let options = DevelopOptions {
                axial_ca: Some(Settings::default()),
                highlight: vkraw_core::highlight::lookup(highlight).unwrap(),
                crop,
                white_balance: vkraw_core::color::camera::WhiteBalance::Gains([1.8, 1., 1.4]),
                gpu_timing: true,
                ..Default::default()
            };
            let bits = |backend: &dyn ComputeBackend| {
                let developed =
                    vkraw_core::develop::develop(frame.clone(), &options, backend).unwrap();
                let DevelopedPixels::Rgb(rgb) = developed.pixels else {
                    panic!("float output")
                };
                let profile = gpu.last_benchmark_profile().unwrap();
                let bits: Vec<u32> = rgb
                    .planes()
                    .iter()
                    .flat_map(|plane| plane.data().iter().map(|v| v.to_bits()))
                    .collect();
                (bits, profile.claims, profile.uploads, profile.upload_bytes)
            };
            let context = format!("{highlight} {crop:?}");
            let (claimed, claims, uploads, patched) = bits(&gpu);
            assert_eq!((claims, uploads), (1, 0), "{context}");
            // Only a whole frame without highlight repairs needs no patch.
            assert_eq!(patched == 0, (highlight, crop) == ("off", CropMode::Full));
            let (uploaded, claims, uploads, _) = bits(&Uploading(&gpu));
            assert_eq!((claims, uploads), (0, 1), "{context}");
            assert!(claimed == uploaded, "{context}: the routes differ");
        }
    }
}
