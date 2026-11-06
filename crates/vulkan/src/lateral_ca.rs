//! Lateral CA correction on the device ([`vkraw_core::lateral_ca`]).
//!
//! X-Trans frames are corrected between the post-filter's lowpass and its
//! sharpen term as on the host route. The analysis downsample is downloaded
//! for the measurement, which runs on the host; the model comes back as
//! uniforms for the band-split warp of red and blue, in place.
//!
//! Bayer frames are corrected on the mosaic
//! ([`vkraw_core::lateral_ca::mosaic`]), at the front of the demosaic
//! submit: the host resolves the solve in its highlight stage and leaves
//! the resampling, which is most of the cost once nothing is measured, to
//! the device.
use crate::{gpu, readback};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use std::time::Duration;
use vkraw_core::{
    image::{CfaImage, Linear, Rect, Size},
    lateral_ca::{self, Correction, Model, mosaic::MosaicCorrection},
    postfilter::PostFilter,
};

const _: () = assert!(
    lateral_ca::ANALYSIS_SCALE == 2,
    "the analysis shader tents 2x2 blocks"
);

/// A frame's correction as the device runs it.
#[derive(Clone)]
pub(crate) struct Lateral {
    pub correction: Correction,
    /// The analysis rectangle; None when the area is too small to measure,
    /// which leaves the planes as they are.
    pub rect: Option<Rect>,
    /// Whether the planes are in the warp's signed log domain already; the
    /// only other built-in curve is linear.
    pub native_log: bool,
}
const TABLE_BYTES: usize = (lateral_ca::LANCZOS_PHASES + 1) * lateral_ca::LANCZOS_TAPS * 4;

/// Device bytes beyond the demosaic's own: the low band, the analysis planes
/// and their download (three quarter planes each), a scratch plane unless the
/// post-filter's is there to share, the Lanczos taps and the parameters.
pub(crate) fn device_bytes(size: Size, filtered: bool) -> Option<usize> {
    let per_pixel = 4 + 3 + 3 + if filtered { 0 } else { 4 };
    size.pixels()
        .checked_mul(per_pixel)?
        .checked_add(TABLE_BYTES + 4 * 256)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AnalysisParams {
    size: [u32; 2],
    rect: [u32; 4],
    out: [u32; 2],
    native_log: u32,
    pad: [u32; 3],
    taps: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WarpParams {
    size: [u32; 2],
    rect: [u32; 4],
    area: [u32; 4],
    native_log: u32,
    pad0: u32,
    centre: [f32; 2],
    radius_sq: f32,
    /// `k0`, `k1` and `k2`, each as a float32 pair.
    radial: [[f32; 2]; 3],
    translation: [f32; 2],
    pad1: f32,
}
/// `v` as a float32 pair, `hi + lo`.
fn pair(v: f64) -> [f32; 2] {
    let hi = v as f32;
    [hi, (v - f64::from(hi)) as f32]
}

impl WarpParams {
    fn new(
        size: Size,
        rect: Rect,
        area: Rect,
        native_log: bool,
        model: &Model,
        channel: usize,
    ) -> Self {
        let k = model.coeff[channel];
        let corners = |r: Rect| [r.x, r.y, r.width, r.height].map(|v| v as u32);
        Self {
            size: [size.width as u32, size.height as u32],
            rect: corners(rect),
            area: corners(area),
            native_log: native_log.into(),
            pad0: 0,
            centre: model.centre,
            radius_sq: model.radius * model.radius,
            radial: [pair(k[0]), pair(k[1]), pair(k[2])],
            translation: [k[3] as f32, k[4] as f32],
            pad1: 0.,
        }
    }
}

pub(crate) struct Pipelines {
    analysis_layout: wgpu::BindGroupLayout,
    downsample: wgpu::ComputePipeline,
    warp_layout: wgpu::BindGroupLayout,
    /// The low band's rows and columns, then the warp.
    warp: [wgpu::ComputePipeline; 3],
}
/// `wgsl` with the shared arithmetic, the log curve and the model.
fn source(wgsl: &str) -> String {
    crate::shader::source(wgsl)
        .replace("// LOG_TRANSFER", &crate::transfer::log_functions())
        .replace("// LATERAL_CA_MODEL", include_str!("lateral_ca_model.wgsl"))
}

impl Pipelines {
    pub fn new(device: &wgpu::Device) -> Self {
        use gpu::Binding::{Read, Uniform, Write};
        let analysis_layout = gpu::layout(
            device,
            "lateral CA analysis",
            &[Read, Read, Read, Write, Uniform],
        );
        let [downsample] = gpu::pipelines(
            device,
            &analysis_layout,
            "lateral CA analysis",
            &source(include_str!("lateral_ca_analysis.wgsl")),
            ["downsample"],
        );
        let warp_layout = gpu::layout(device, "lateral CA warp", &[Read, Write, Read, Uniform]);
        let warp = gpu::pipelines(
            device,
            &warp_layout,
            "lateral CA warp",
            &source(include_str!("lateral_ca_warp.wgsl")),
            ["rows_pass", "cols_pass", "warp_pass"],
        );
        Self {
            analysis_layout,
            downsample,
            warp_layout,
            warp,
        }
    }
}

impl super::VulkanBackend {
    /// Record the correction of `planes` in place, with the post-filter's
    /// lowpass before it and its sharpen term after it. A measurement needs
    /// the downsample on the host, so without a known solve recording is
    /// submitted and waited for midway and continues in the returned
    /// encoder.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn correct_lateral_ca(
        &self,
        state: &crate::State,
        mut encoder: wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        bytes: u64,
        post: Option<PostFilter>,
        lateral: Lateral,
    ) -> Result<wgpu::CommandEncoder> {
        let (lowpass, sharpen) = match post.map(PostFilter::split) {
            Some((lowpass, sharpen)) => (Some(lowpass), sharpen),
            None => (None, None),
        };
        let scratch = self.workspace_buffer(
            state,
            "lateral CA scratch",
            bytes,
            wgpu::BufferUsages::STORAGE,
        );
        if let Some(lowpass) = lowpass {
            let taps = lowpass.taps();
            self.dispatch_taps(
                state,
                &mut encoder,
                planes,
                size,
                &taps,
                &scratch,
                "post-filter/lowpass",
            );
        }
        if let Some(rect) = lateral.rect {
            let pipelines = self.lateral_ca.get_or_init(|| Pipelines::new(&self.device));
            let low = self.workspace_buffer(
                state,
                "lateral CA low band",
                bytes,
                wgpu::BufferUsages::STORAGE,
            );
            // A known solve needs no measurement, and no submission midway.
            let model = match lateral.correction.known_model(rect) {
                Some(model) => model,
                None => {
                    let model =
                        self.measure(state, encoder, pipelines, planes, size, rect, &lateral)?;
                    encoder = self
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("lateral CA warp"),
                        });
                    model
                }
            };
            self.warp(
                state,
                &mut encoder,
                pipelines,
                [planes[0], planes[2]],
                [&scratch, &low],
                size,
                rect,
                lateral,
                &model,
            );
        }
        if let Some(taps) = sharpen {
            self.dispatch_taps(
                state,
                &mut encoder,
                planes,
                size,
                &taps,
                &scratch,
                "post-filter/sharpen",
            );
        }
        Ok(encoder)
    }

    /// Submit `encoder` with the analysis downsample, download it and fit
    /// the model on the host.
    #[allow(clippy::too_many_arguments)]
    fn measure(
        &self,
        state: &crate::State,
        mut encoder: wgpu::CommandEncoder,
        pipelines: &Pipelines,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        rect: Rect,
        lateral: &Lateral,
    ) -> Result<Model> {
        let (w, h) = (rect.width / 2, rect.height / 2);
        let sites = w * h;
        // Sized by the frame, not the rectangle, so a workspace reused for
        // another crop of the same frame size still fits.
        let capacity = (size.width / 2 * (size.height / 2) * 12) as u64;
        let analysis = self.workspace_buffer(
            state,
            "lateral CA analysis",
            capacity,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let download = self.workspace_buffer(
            state,
            "lateral CA analysis readback",
            capacity,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let tent = lateral_ca::tent(lateral_ca::ANALYSIS_SCALE);
        let params = AnalysisParams {
            size: [size.width as u32, size.height as u32],
            rect: [rect.x, rect.y, rect.width, rect.height].map(|v| v as u32),
            out: [w as u32, h as u32],
            native_log: lateral.native_log.into(),
            pad: [0; 3],
            taps: std::array::from_fn(|i| tent[i]),
        };
        let uniform = self.workspace_upload(
            state,
            "lateral CA analysis parameters",
            bytemuck::bytes_of(&params),
            wgpu::BufferUsages::UNIFORM,
        );
        let bindings = gpu::group(
            self,
            state,
            &pipelines.analysis_layout,
            "lateral CA analysis",
            &[planes[0], planes[1], planes[2], &analysis, &uniform],
        );
        let stage =
            self.profile_stage_started(state, &mut encoder, || "lateral-ca/analysis".into());
        gpu::dispatch(
            &mut encoder,
            "lateral CA analysis",
            &pipelines.downsample,
            &bindings,
            &[],
            gpu::tiles(w, h),
        );
        self.profile_stage_finished(state, &mut encoder, stage);
        let used = (sites * 12) as u64;
        encoder.copy_buffer_to_buffer(&analysis, 0, &download, 0, used);
        let submission = self.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        download
            .slice(..used)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(60)),
        })?;
        rx.recv_timeout(Duration::from_secs(1))??;
        let mapped = download.slice(..used).get_mapped_range();
        let planes: [Vec<f32>; 3] = self.host(|| {
            std::array::from_fn(|c| {
                readback::copy_plane(&mapped[c * sites * 4..(c + 1) * sites * 4]).0
            })
        });
        drop(mapped);
        download.unmap();
        let correction = &lateral.correction;
        Ok(self.host(|| {
            correction.resolve(rect, |centre, radius| {
                lateral_ca::estimate_from_downsampled(
                    planes,
                    rect,
                    correction.settings,
                    centre,
                    radius,
                )
            })
        }))
    }

    /// Record the warp of `[red, blue]` through `[scratch, low]`, planes at
    /// least as large as the rectangle.
    #[allow(clippy::too_many_arguments)]
    fn warp(
        &self,
        state: &crate::State,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &Pipelines,
        planes: [&wgpu::Buffer; 2],
        [scratch, low]: [&wgpu::Buffer; 2],
        size: Size,
        rect: Rect,
        lateral: Lateral,
        model: &Model,
    ) {
        let allocation = self.profile_allocation_started(state);
        let table: Vec<f32> = lateral_ca::lanczos_table().into_iter().flatten().collect();
        let table = self.workspace_upload(
            state,
            "Lanczos taps",
            bytemuck::cast_slice(&table),
            wgpu::BufferUsages::STORAGE,
        );
        let area = lateral.correction.area;
        let passes: Vec<_> = planes
            .into_iter()
            .enumerate()
            .map(|(channel, plane)| {
                let params = WarpParams::new(size, rect, area, lateral.native_log, model, channel);
                let uniform = self.workspace_upload(
                    state,
                    "lateral CA warp parameters",
                    bytemuck::bytes_of(&params),
                    wgpu::BufferUsages::UNIFORM,
                );
                let group = |buffers: [&wgpu::Buffer; 2]| {
                    gpu::group(
                        self,
                        state,
                        &pipelines.warp_layout,
                        "lateral CA warp",
                        &[buffers[0], buffers[1], &table, &uniform],
                    )
                };
                [
                    group([plane, scratch]),
                    group([scratch, low]),
                    group([low, plane]),
                ]
            })
            .collect();
        self.record_profile_allocation(state, allocation);
        let stage = self.profile_stage_started(state, encoder, || "lateral-ca/warp".into());
        for groups in &passes {
            let extents = [rect, rect, area];
            for ((pipeline, bindings), extent) in pipelines.warp.iter().zip(groups).zip(extents) {
                let tiles = gpu::tiles(extent.width, extent.height);
                gpu::dispatch(encoder, "lateral CA warp", pipeline, bindings, &[], tiles);
            }
        }
        self.profile_stage_finished(state, encoder, stage);
    }
}

/// One channel of [`MosaicParams`]: its lattice and coefficients.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MosaicChannel {
    lattice: [u32; 4],
    /// `k0`, `k1` and `k2`, each as a float32 pair.
    radial: [[f32; 2]; 3],
    translation: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MosaicParams {
    size: [u32; 2],
    pad0: [u32; 2],
    centre: [f32; 2],
    radius_sq: f32,
    pad1: f32,
    channels: [MosaicChannel; 2],
}

/// A Bayer mosaic's correction as the device runs it: the uniforms, from
/// [`MosaicCorrection::model`] and [`MosaicCorrection::lattices`] so the
/// numbers are the host's, and the mirror's folds.
pub(crate) struct MosaicWarp {
    params: MosaicParams,
    folds: Vec<u32>,
}

impl MosaicWarp {
    pub fn new(correction: &MosaicCorrection, mosaic: &CfaImage<Linear>) -> Result<Self> {
        let pattern = mosaic
            .pattern
            .bayer()
            .context("the mosaic lateral CA correction needs a Bayer mosaic")?;
        let size = mosaic.size();
        correction.area.validate(size)?;
        let model = correction.model();
        let lattices = correction.lattices(pattern);
        let channels = std::array::from_fn(|channel| {
            let (lattice, k) = (lattices[channel], model.coeff[channel]);
            MosaicChannel {
                lattice: [lattice.x0, lattice.y0, lattice.w, lattice.h].map(|v| v as u32),
                radial: [pair(k[0]), pair(k[1]), pair(k[2])],
                translation: [k[3] as f32, k[4] as f32],
            }
        });
        let [columns, rows] = correction.folds(mosaic);
        Ok(Self {
            params: MosaicParams {
                size: [size.width as u32, size.height as u32],
                pad0: [0; 2],
                centre: model.centre,
                radius_sq: model.radius * model.radius,
                pad1: 0.,
                channels,
            },
            folds: columns.into_iter().chain(rows).map(|v| v as u32).collect(),
        })
    }
}

/// Device bytes of the mosaic correction beyond the demosaic's own: the
/// encoded mosaic, the Lanczos taps, the folds and the parameters.
pub(crate) fn mosaic_device_bytes(size: Size) -> Option<usize> {
    size.pixels()
        .checked_mul(4)?
        .checked_add(4 * (size.width + size.height))?
        .checked_add(TABLE_BYTES + 256)
}

pub(crate) struct MosaicPipelines {
    layout: wgpu::BindGroupLayout,
    /// The encode, then the warp.
    passes: [wgpu::ComputePipeline; 2],
}
impl MosaicPipelines {
    pub fn new(device: &wgpu::Device) -> Self {
        use gpu::Binding::{Read, Uniform, Write};
        let layout = gpu::layout(
            device,
            "lateral CA mosaic",
            &[Write, Write, Read, Read, Uniform],
        );
        let passes = gpu::pipelines(
            device,
            &layout,
            "lateral CA mosaic",
            &source(include_str!("lateral_ca_mosaic.wgsl")),
            ["encode_pass", "warp_pass"],
        );
        Self { layout, passes }
    }
}

impl super::VulkanBackend {
    /// Record the correction of the linear Bayer `mosaic` in place, when
    /// `warp` is given; the demosaic routes call it before their forward
    /// transfer.
    pub(crate) fn correct_mosaic(
        &self,
        state: &crate::State,
        encoder: &mut wgpu::CommandEncoder,
        mosaic: &wgpu::Buffer,
        size: Size,
        warp: Option<&MosaicWarp>,
    ) -> Result<()> {
        let Some(warp) = warp else {
            return Ok(());
        };
        ensure!(
            warp.params.size == [size.width as u32, size.height as u32],
            "lateral CA mosaic correction prepared for another frame size"
        );
        let pipelines = self
            .lateral_ca_mosaic
            .get_or_init(|| MosaicPipelines::new(&self.device));
        let allocation = self.profile_allocation_started(state);
        let encoded = self.workspace_buffer(
            state,
            "lateral CA encoded mosaic",
            (size.pixels() * 4) as u64,
            wgpu::BufferUsages::STORAGE,
        );
        let table: Vec<f32> = lateral_ca::lanczos_table().into_iter().flatten().collect();
        let table = self.workspace_upload(
            state,
            "Lanczos taps",
            bytemuck::cast_slice(&table),
            wgpu::BufferUsages::STORAGE,
        );
        let folds = self.workspace_upload(
            state,
            "lateral CA mosaic folds",
            bytemuck::cast_slice(&warp.folds),
            wgpu::BufferUsages::STORAGE,
        );
        let uniform = self.workspace_upload(
            state,
            "lateral CA mosaic parameters",
            bytemuck::bytes_of(&warp.params),
            wgpu::BufferUsages::UNIFORM,
        );
        let bindings = gpu::group(
            self,
            state,
            &pipelines.layout,
            "lateral CA mosaic",
            &[mosaic, &encoded, &table, &folds, &uniform],
        );
        self.record_profile_allocation(state, allocation);
        let stage = self.profile_stage_started(state, encoder, || "lateral-ca/mosaic".into());
        for pipeline in &pipelines.passes {
            let tiles = gpu::tiles(size.width, size.height);
            gpu::dispatch(
                encoder,
                "lateral CA mosaic",
                pipeline,
                &bindings,
                &[],
                tiles,
            );
        }
        self.profile_stage_finished(state, encoder, stage);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VulkanBackend;
    use vkraw_core::{
        backend::{Algorithm, CpuBackend},
        develop::{DevelopOptions, DevelopedPixels, develop},
        image::{BayerPattern, CfaImage, Interpolation, Linear, Plane, RgbImage},
        transfer::{DemosaicTransfer, LINEAR, LOG},
    };

    const W: usize = 640;
    const H: usize = 480;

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

    /// Soft edges in two directions plus texture, as in the core tests.
    fn scene(x: f32, y: f32) -> f32 {
        let texture = (x / 7.3).sin() * (y / 5.1).sin();
        let e1 = ((x / 23. + y / 31.).sin() * 6.).tanh();
        let e2 = ((x / 29. - y / 19.).sin() * 6.).tanh();
        0.42 + 0.06 * texture + 0.12 * e1 + 0.12 * e2
    }

    /// Green shows the scene; red and blue show it scaled about the centre.
    fn aberrated(scales: [f32; 3]) -> [Plane; 3] {
        let (cx, cy) = ((W - 1) as f32 / 2., (H - 1) as f32 / 2.);
        scales.map(|scale| {
            Plane::from_fn(Size::new(W, H).unwrap(), |x, y| {
                scene(cx + (x as f32 - cx) * scale, cy + (y as f32 - cy) * scale)
            })
        })
    }

    fn download(gpu: &VulkanBackend, buffers: [&wgpu::Buffer; 2], bytes: u64) -> [Vec<f32>; 2] {
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lateral CA comparison download"),
            size: 2 * bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        for (i, buffer) in buffers.into_iter().enumerate() {
            encoder.copy_buffer_to_buffer(buffer, 0, &readback, i as u64 * bytes, bytes);
        }
        let submission = gpu.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
        gpu.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .unwrap();
        rx.recv().unwrap().unwrap();
        let mapped = readback.slice(..).get_mapped_range();
        let samples: &[f32] = bytemuck::cast_slice(&mapped);
        let n = (bytes / 4) as usize;
        [samples[..n].to_vec(), samples[n..].to_vec()]
    }

    #[test]
    fn the_device_warp_matches_the_host_resampling() {
        let Some(gpu) = gpu() else { return };
        let size = Size::new(W, H).unwrap();
        let area = Rect {
            x: 24,
            y: 20,
            width: W - 56,
            height: H - 44,
        };
        let rect = lateral_ca::analysis(area, size).unwrap().unwrap();
        let centre = [(rect.width - 1) as f32 / 2., (rect.height - 1) as f32 / 2.];
        let model = Model {
            centre,
            radius: (rect.width as f32 / 2.).hypot(rect.height as f32 / 2.),
            coeff: [
                [-1.5e-3, 4e-4, -1e-4, 0.31, -0.17],
                [1.2e-3, -3e-4, 2e-4, -0.23, 0.11],
            ],
        };
        let pipelines = Pipelines::new(&gpu.device);
        for curve in [&LOG as &dyn DemosaicTransfer, &LINEAR] {
            let native_log = curve.builtin() == Some(vkraw_core::transfer::BuiltinTransfer::Log);
            let planes = aberrated([1.0015, 1., 0.9985]).map(|mut plane| {
                curve.forward(plane.data_mut());
                plane
            });
            let rgb: RgbImage<Interpolation> = RgbImage::from_planes(planes).unwrap();
            let guard = gpu.lock_state("test");
            let state: &crate::State = &guard;
            state.borrow_mut().open_test_frame();
            let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
            let upload = |plane: &Plane| {
                gpu.workspace_upload(state, "plane", bytemuck::cast_slice(plane.data()), usage)
            };
            let [red, blue] = [upload(&rgb.planes()[0]), upload(&rgb.planes()[2])];
            let bytes = (size.pixels() * 4) as u64;
            let scratch =
                || gpu.workspace_buffer(state, "scratch", bytes, wgpu::BufferUsages::STORAGE);
            let (scratch, low) = (scratch(), scratch());
            let lateral = Lateral {
                correction: Correction {
                    area,
                    centre: [(W - 1) as f32 / 2., (H - 1) as f32 / 2.],
                    radius: (W as f32 / 2.).hypot(H as f32 / 2.),
                    settings: Default::default(),
                    source: Default::default(),
                },
                rect: Some(rect),
                native_log,
            };
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            gpu.warp(
                state,
                &mut encoder,
                &pipelines,
                [&red, &blue],
                [&scratch, &low],
                size,
                rect,
                lateral,
                &model,
            );
            gpu.queue.submit([encoder.finish()]);
            let device = download(&gpu, [&red, &blue], bytes);
            drop(guard);
            let host = lateral_ca::resample(rgb.clone(), curve, area, &model).unwrap();
            for (device, (host, before)) in device.iter().zip(
                [&host.planes()[0], &host.planes()[2]]
                    .into_iter()
                    .zip([&rgb.planes()[0], &rgb.planes()[2]]),
            ) {
                let mut worst = 0f32;
                for (i, ((&a, &b), &v)) in device
                    .iter()
                    .zip(host.data())
                    .zip(before.data())
                    .enumerate()
                {
                    let (x, y) = (i % W, i / W);
                    let inside = (area.x..area.x + area.width).contains(&x)
                        && (area.y..area.y + area.height).contains(&y);
                    if !inside {
                        assert_eq!(a.to_bits(), v.to_bits(), "({x}, {y}) is outside the area");
                    }
                    // Compare in the warp's log domain.
                    let log = |v: f32| {
                        let mut v = [v];
                        if !native_log {
                            LOG.forward(&mut v);
                        }
                        v[0]
                    };
                    worst = worst.max((log(a) - log(b)).abs());
                }
                assert!(worst < 1e-4, "{}: worst {worst}", curve.name());
                eprintln!("{} warp: worst {worst}", curve.name());
            }
        }
    }

    /// An RGGB mosaic of the aberrated scene, red and blue scaled by gains.
    fn aberrated_mosaic() -> CfaImage<Linear> {
        let planes = aberrated([1.002, 1., 0.998]);
        let pattern = BayerPattern::Rggb;
        let mosaic = Plane::from_fn(Size::new(W, H).unwrap(), |x, y| {
            let channel = pattern.channel(x, y);
            planes[channel].get(x, y) * [0.6, 1., 0.8][channel]
        });
        CfaImage::new(mosaic, pattern).unwrap()
    }

    #[test]
    fn the_device_mosaic_warp_matches_the_host() {
        let Some(gpu) = gpu() else { return };
        let size = Size::new(W, H).unwrap();
        // About a pixel and a half of shift in the corners, and a translation.
        let solve = lateral_ca::Solve::from_numbers(&[
            -2.1e-3, 1.4e-3, -6e-4, 1.1e-3, -7e-4, 1.8e-3, -9e-4, 5e-4, -8e-4, 6e-4,
        ])
        .unwrap();
        let original = aberrated_mosaic();
        let bytes = (size.pixels() * 4) as u64;
        for (area, mirrored) in [
            (Rect::full(size), false),
            (
                Rect {
                    x: 13,
                    y: 10,
                    width: W - 30,
                    height: H - 23,
                },
                false,
            ),
            (
                Rect {
                    x: 13,
                    y: 10,
                    width: W - 30,
                    height: H - 23,
                },
                true,
            ),
        ] {
            let correction = MosaicCorrection {
                area,
                solve: solve.clone(),
                mirrored,
            };
            // The mosaic as the highlight stage leaves it for the device:
            // the border mirrored, uncorrected.
            let [columns, rows] = correction.folds(&original);
            let input = CfaImage::<Linear>::new(
                Plane::from_fn(size, |x, y| original.samples()[rows[y] * W + columns[x]]),
                original.pattern,
            )
            .unwrap();
            let mut host = input.clone();
            correction.apply(&mut host).unwrap();
            let warp = MosaicWarp::new(&correction, &input).unwrap();
            let guard = gpu.lock_state("test");
            let state: &crate::State = &guard;
            state.borrow_mut().open_test_frame();
            let buffer = gpu.workspace_upload(
                state,
                "mosaic",
                bytemuck::cast_slice(input.samples()),
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            );
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            gpu.correct_mosaic(state, &mut encoder, &buffer, size, Some(&warp))
                .unwrap();
            gpu.queue.submit([encoder.finish()]);
            let [device, _] = download(&gpu, [&buffer, &buffer], bytes);
            drop(guard);
            let log = |v: f32| {
                let mut v = [v];
                LOG.forward(&mut v);
                v[0]
            };
            let (mut worst, mut changed) = (0f32, 0usize);
            for (i, ((&a, &b), &v)) in device
                .iter()
                .zip(host.samples())
                .zip(input.samples())
                .enumerate()
            {
                let (x, y) = (i % W, i / W);
                let inside = (area.x..area.x + area.width).contains(&x)
                    && (area.y..area.y + area.height).contains(&y);
                if input.pattern.channel(x, y) == 1 || !(inside || mirrored) {
                    assert_eq!(a.to_bits(), v.to_bits(), "({x}, {y}) changed");
                }
                changed += usize::from(a.to_bits() != v.to_bits());
                worst = worst.max((log(a) - log(b)).abs());
            }
            eprintln!("mosaic warp of {area:?}, mirrored {mirrored}: worst {worst}");
            assert!(changed > size.pixels() / 3, "{changed} sites corrected");
            assert!(worst < 1e-4, "{area:?}, mirrored {mirrored}: worst {worst}");
        }
    }

    /// The device backend, recording the mosaic each mosaic correction
    /// receives, so a test can see that the host left it uncorrected.
    struct Observed<'a> {
        gpu: &'a VulkanBackend,
        mosaics: std::sync::Mutex<Vec<Vec<f32>>>,
    }
    impl vkraw_core::backend::ComputeBackend for Observed<'_> {
        fn supports_transfer(
            &self,
            algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm,
            curve: &dyn DemosaicTransfer,
        ) -> bool {
            self.gpu.supports_transfer(algorithm, curve)
        }
        fn try_develop(
            &self,
            algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm,
            input: &CfaImage<Linear>,
            curve: &dyn DemosaicTransfer,
            color: &vkraw_core::color::processing::PixelColor,
            sample_type: vkraw_core::encoding::ExrSampleType,
        ) -> Result<Option<vkraw_core::backend::Developed>> {
            self.gpu
                .try_develop(algorithm, input, curve, color, sample_type)
        }
        fn try_develop_lateral_ca(
            &self,
            algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm,
            input: &CfaImage<Linear>,
            curve: &dyn DemosaicTransfer,
            color: &vkraw_core::color::processing::PixelColor,
            sample_type: vkraw_core::encoding::ExrSampleType,
            correction: Correction,
            route: &mut vkraw_core::trace::Route,
        ) -> Result<Option<vkraw_core::backend::Developed>> {
            self.gpu.try_develop_lateral_ca(
                algorithm,
                input,
                curve,
                color,
                sample_type,
                correction,
                route,
            )
        }
        fn lateral_ca_bytes(
            &self,
            size: Size,
            algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm,
            curve: &dyn DemosaicTransfer,
        ) -> Option<usize> {
            self.gpu.lateral_ca_bytes(size, algorithm, curve)
        }
        fn try_develop_mosaic_lateral_ca(
            &self,
            algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm,
            input: &CfaImage<Linear>,
            curve: &dyn DemosaicTransfer,
            color: &vkraw_core::color::processing::PixelColor,
            sample_type: vkraw_core::encoding::ExrSampleType,
            correction: &MosaicCorrection,
            route: &mut vkraw_core::trace::Route,
        ) -> Result<Option<vkraw_core::backend::Developed>> {
            self.mosaics.lock().unwrap().push(input.samples().to_vec());
            self.gpu.try_develop_mosaic_lateral_ca(
                algorithm,
                input,
                curve,
                color,
                sample_type,
                correction,
                route,
            )
        }
        fn mosaic_lateral_ca_bytes(
            &self,
            size: Size,
            algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm,
            curve: &dyn DemosaicTransfer,
        ) -> Option<usize> {
            self.gpu.mosaic_lateral_ca_bytes(size, algorithm, curve)
        }
        fn name(&self) -> &'static str {
            self.gpu.name()
        }
        fn supports(&self, algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm) -> bool {
            self.gpu.supports(algorithm)
        }
        fn working_bytes(
            &self,
            size: Size,
            algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm,
        ) -> Result<usize> {
            self.gpu.working_bytes(size, algorithm)
        }
        fn validate_frame(
            &self,
            size: Size,
            algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm,
        ) -> Result<()> {
            self.gpu.validate_frame(size, algorithm)
        }
        fn demosaic(
            &self,
            algorithm: &dyn vkraw_core::backend::DemosaicAlgorithm,
            input: &CfaImage<vkraw_core::image::Interpolation>,
        ) -> Result<RgbImage<vkraw_core::image::Interpolation>> {
            self.gpu.demosaic(algorithm, input)
        }
    }

    /// A mosaic of the aberrated scene in `pattern`.
    fn frame(pattern: vkraw_core::image::CfaPattern, active: Rect) -> vkraw_core::raw::RawFrame {
        let planes = aberrated([1.002, 1., 0.998]);
        let size = Size::new(W, H).unwrap();
        let mosaic = Plane::from_fn(size, |x, y| {
            let channel = pattern.channel(x, y);
            planes[channel].get(x, y) * [0.6, 1., 0.8][channel]
        });
        vkraw_core::raw::RawFrame {
            mosaic: CfaImage::<Linear>::new(mosaic, pattern).unwrap(),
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
        }
    }

    #[test]
    fn developing_with_lateral_ca_on_the_device_matches_the_cpu() {
        let Some(gpu) = gpu() else { return };
        let gdwi: Algorithm =
            vkraw_core::algorithms::configure(&vkraw_core::algorithms::GDWI, &[]).unwrap();
        // Bayer frames are corrected on the mosaic at the front of the
        // demosaic submit, X-Trans frames on the device after demosaicing;
        // both must match the CPU backend, which corrects Bayer mosaics in
        // the highlight stage.
        let bayer = vkraw_core::image::CfaPattern::Bayer(BayerPattern::Rggb);
        const XTRANS: [[usize; 6]; 6] = [
            [1, 2, 1, 1, 0, 1],
            [0, 1, 0, 2, 1, 2],
            [1, 2, 1, 1, 0, 1],
            [1, 0, 1, 1, 2, 1],
            [2, 1, 2, 0, 1, 0],
            [1, 0, 1, 1, 2, 1],
        ];
        let xtrans = vkraw_core::image::CfaPattern::XTrans(
            vkraw_core::image::XTransPattern::new(|x, y| XTRANS[y % 6][x % 6]).unwrap(),
        );
        let full = Rect::full(Size::new(W, H).unwrap());
        // A cropped output mirrors the border about the active area.
        let inset = Rect {
            x: 9,
            y: 6,
            width: W - 20,
            height: H - 15,
        };
        let mlri: Algorithm =
            vkraw_core::algorithms::configure(&vkraw_core::algorithms::MLRI, &[]).unwrap();
        let ri: Algorithm =
            vkraw_core::algorithms::configure(&vkraw_core::algorithms::RI, &[]).unwrap();
        for (pattern, active, algorithm, curve) in [
            (
                bayer,
                full,
                vkraw_core::algorithms::default_bayer(),
                &LOG as &'static dyn DemosaicTransfer,
            ),
            (
                bayer,
                full,
                vkraw_core::algorithms::default_bayer(),
                &LINEAR,
            ),
            (bayer, full, gdwi, &LOG),
            (bayer, inset, mlri, &LOG),
            (bayer, full, ri, &LINEAR),
            (bayer, inset, vkraw_core::algorithms::default_bayer(), &LOG),
            (xtrans, full, vkraw_core::algorithms::default_bayer(), &LOG),
        ] {
            let options = DevelopOptions {
                white_balance: vkraw_core::color::camera::WhiteBalance::None,
                highlight: std::sync::Arc::new(vkraw_core::highlight::OFF),
                lateral_ca: Some(Default::default()),
                algorithm,
                demosaic_transfer: curve,
                ..Default::default()
            };
            let observed = Observed {
                gpu: &gpu,
                mosaics: Default::default(),
            };
            let device = develop(frame(pattern, active), &options, &observed).unwrap();
            let host = develop(frame(pattern, active), &options, &CpuBackend).unwrap();
            // The device received the mosaic uncorrected: the host only
            // resolved the solve.
            let mosaics = observed.mosaics.into_inner().unwrap();
            match pattern.kind() {
                vkraw_core::image::CfaKind::Bayer => {
                    let [mosaic] = &mosaics[..] else {
                        panic!("{} mosaic corrections on the device", mosaics.len())
                    };
                    let original = frame(pattern, active).mosaic;
                    for y in active.y..active.y + active.height {
                        for x in active.x..active.x + active.width {
                            assert_eq!(
                                mosaic[y * W + x].to_bits(),
                                original.samples()[y * W + x].to_bits(),
                                "({x}, {y}) was corrected on the host"
                            );
                        }
                    }
                }
                vkraw_core::image::CfaKind::XTrans => assert!(mosaics.is_empty()),
            }
            // The device route colours in its readback.
            assert_eq!(device.color_time, std::time::Duration::ZERO);
            assert_eq!(
                device.metadata.get("lateral-ca"),
                host.metadata.get("lateral-ca")
            );
            let stage = match pattern.kind() {
                vkraw_core::image::CfaKind::Bayer => "mosaic",
                vkraw_core::image::CfaKind::XTrans => "demosaiced",
            };
            assert!(
                device.metadata["lateral-ca"].starts_with(stage),
                "{:?}",
                device.metadata.get("lateral-ca")
            );
            let (DevelopedPixels::Rgb(a), DevelopedPixels::Rgb(b)) = (&device.pixels, &host.pixels)
            else {
                panic!("float output")
            };
            let worst = a
                .planes()
                .iter()
                .zip(b.planes())
                .flat_map(|(a, b)| a.data().iter().zip(b.data()).map(|(a, b)| (a - b).abs()))
                .fold(0f32, f32::max);
            eprintln!(
                "{} {} through {} in {active:?}: worst {worst}",
                pattern.kind().name(),
                options.algorithm.name(),
                curve.name()
            );
            assert!(
                worst < 1e-4,
                "{} {}: worst {worst}",
                pattern.kind().name(),
                curve.name()
            );
        }
    }
}
