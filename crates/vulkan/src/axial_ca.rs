//! Axial CA correction of a Bayer mosaic on the GPU
//! ([`vkraw_core::axial_ca::correct_mosaic`]).
//!
//! A standalone call, as the Laplacian solve is: the mosaic is uploaded, each
//! of the red and blue photosite planes is corrected on its half-resolution
//! grid by a recorded sequence of passes, and the mosaic comes back. The
//! passes are the host's primitives (window mean, erosion and dilation,
//! gradient) and its element-wise steps, in the host's order; scalars the
//! host measures stay host scalars, uploaded in the passes' parameters.
//!
//! The planes live in two arenas, scalar planes and planes of four lanes, in
//! buffers each call leases from the GPU's [`crate::arena`]. One bind group
//! and one dynamic-offset parameter buffer serve every pass.
use crate::{
    arena::{self, Footprint, Lease, Request},
    gpu,
};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use std::time::Duration;
use vkraw_core::{
    axial_ca::{self, Settings},
    backend::Resident,
    image::{BayerPattern, CfaImage, Linear, Plane, Size},
};

/// Largest window radius the workgroup tiles hold: the tile is 16 + 2·radius.
pub(crate) const MAX_RADIUS: usize = 16;
/// Parameter slots of a call: its passes.
const SLOTS: u64 = 512;

/// The thresholds of the host's passes, as WGSL constants, so that the
/// numbers are the host's.
fn constants() -> String {
    use axial_ca::*;
    [
        ("EDGE_LO", EDGE_LO),
        ("EDGE_HI", EDGE_HI),
        ("FIT_LO", FIT_LO),
        ("FIT_HI", FIT_HI),
        ("OUTLIER_LO", OUTLIER_LO),
        ("OUTLIER_HI", OUTLIER_HI),
        ("ROBUST", ROBUST),
        ("VALID_LO", VALID_LO),
        ("VALID_HI", VALID_HI),
        ("SPILL_EDGE_LO", SPILL_EDGE_LO),
        ("SPILL_EDGE_HI", SPILL_EDGE_HI),
        ("SPILL_SNR_LO", SPILL_SNR_LO),
        ("SPILL_SNR_HI", SPILL_SNR_HI),
        ("TOE", TOE),
        ("EPS", EPS),
    ]
    .map(|(name, value)| format!("const {name}:f32={value:?};"))
    .join("\n")
}
fn source() -> String {
    crate::shader::source(
        &[
            include_str!("axial_ca.wgsl"),
            include_str!("axial_ca_ops.wgsl"),
        ]
        .concat(),
    )
    .replace("// AXIAL_CONSTANTS", &constants())
}

macro_rules! kernels {
    ($($kernel:ident => $entry:literal,)*) => {
        #[derive(Clone, Copy)]
        enum Kernel { $($kernel,)* }
        const ENTRIES: [&str; [$($entry,)*].len()] = [$($entry,)*];
    };
}
kernels! {
    BoxRows => "box_rows",
    BoxCols => "box_cols",
    Extract => "extract",
    Scatter => "scatter",
    Gather => "gather",
    Pack2 => "pack2",
    UnpackLog => "unpack_log",
    Log1 => "log1",
    Gradient => "gradient",
    SharpFill => "sharp_fill",
    SharpValue => "sharp_value",
    SharpGate => "sharp_gate",
    ClipGate => "clip_gate",
    StatsFill => "stats_fill",
    Fit => "fit",
    Coef => "coef",
    Resid => "resid",
    CoarseResidual => "coarse_residual",
    Reweight => "reweight",
    Delta => "delta",
    Apply => "apply",
    SpillRatio => "spill_ratio",
    SpillEdge => "spill_edge",
    SpillApply => "spill_apply",
}

/// A plane of an arena, by index.
trait Arena: Copy {
    fn index(self) -> u32;
}
/// Scalar planes. `Abar`, `Bbar` and `Wsum` are the coefficient planes the
/// passes address by their first.
#[derive(Clone, Copy)]
#[repr(u32)]
enum S {
    /// The colour's samples, corrected in place.
    Ck,
    Green,
    /// 1 where neither the sample nor its green is clipped.
    Valid,
    /// Toe-log of green.
    Lg,
    /// Toe-log of the samples.
    Lk,
    Lkc,
    Lgc,
    /// The robust weight.
    Weight,
    /// The sharpness and clipped-share gates.
    Gate,
    Abar,
    #[allow(dead_code)] // addressed as the plane after `Abar`
    Bbar,
    Wsum,
    Rc,
    Delta,
}
const SCALARS: u64 = 14;
impl Arena for S {
    fn index(self) -> u32 {
        self as u32
    }
}
/// Planes of four lanes: window sums in place in `A0..A2`, through `T0..T2`.
#[derive(Clone, Copy)]
#[repr(u32)]
enum L {
    A0,
    A1,
    #[allow(dead_code)] // addressed as the plane after `A1`
    A2,
    T0,
    T1,
    #[allow(dead_code)] // addressed as the plane after `T1`
    T2,
}
const LANES: u64 = 6;
impl Arena for L {
    fn index(self) -> u32 {
        self as u32
    }
}

/// How a window combines its samples.
#[derive(Clone, Copy)]
enum Window {
    Mean,
    /// Compensated sums of the (x, y) and (z, w) pairs, left unscaled.
    Pairs,
    Min,
    Max,
}

/// The parameters of one pass, as the shaders read them.
#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct Params {
    size: [u32; 2],
    radius: u32,
    planes: u32,
    p: [u32; 12],
    mode: u32,
    stride: u32,
    pad: [u32; 2],
    f0: [f32; 4],
    m: [u32; 4],
}
const PARAMS_BYTES: wgpu::BufferSize =
    wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64).unwrap();

#[derive(Clone, Copy)]
pub(crate) struct Grid {
    pub w: usize,
    pub h: usize,
}
impl Grid {
    /// The grid of the photosites at (`ox`, `oy`) of a mosaic.
    pub fn of(size: Size, ox: usize, oy: usize) -> Self {
        Self {
            w: (size.width - ox).div_ceil(2),
            h: (size.height - oy).div_ceil(2),
        }
    }
    /// The grid of a 4× subsample.
    fn subsample(self) -> Self {
        Self {
            w: self.w.div_ceil(4),
            h: self.h.div_ceil(4),
        }
    }
}

struct Pass {
    kernel: Kernel,
    tiles: [u32; 3],
    params: Params,
}
/// A recorded sequence of passes over one pool's planes.
pub(crate) struct Program {
    stride: u32,
    passes: Vec<Pass>,
    /// The widest window any pass uses.
    widest: usize,
}
/// The operands of a pass, as plane indices.
macro_rules! planes {
    ($($plane:expr),* $(,)?) => {{
        let mut p = [0u32; 12];
        for (slot, index) in p.iter_mut().zip([$(Arena::index($plane)),*]) {
            *slot = index;
        }
        p
    }};
}

impl Program {
    /// A program over planes `stride` elements apart.
    pub fn new(stride: usize) -> Self {
        Self {
            stride: stride as u32,
            passes: Vec::new(),
            widest: 0,
        }
    }
    pub fn len(&self) -> usize {
        self.passes.len()
    }
    fn pass(
        &mut self,
        kernel: Kernel,
        g: Grid,
        tiles: Grid,
        p: [u32; 12],
        set: impl FnOnce(&mut Params),
    ) {
        let mut params = Params {
            size: [g.w as u32, g.h as u32],
            stride: self.stride,
            p,
            ..Params::zeroed()
        };
        set(&mut params);
        let [x, y] = gpu::tiles(tiles.w, tiles.h);
        self.passes.push(Pass {
            kernel,
            tiles: [x, y, params.planes.max(1)],
            params,
        });
    }
    /// An element-wise pass over the grid.
    fn each(&mut self, kernel: Kernel, g: Grid, p: [u32; 12], set: impl FnOnce(&mut Params)) {
        self.pass(kernel, g, g, p, set);
    }

    /// Window pass over `planes` lane planes from `src` to `dst`, on rows
    /// then columns.
    fn window(&mut self, g: Grid, [src, dst]: [L; 2], planes: u32, radius: usize, window: Window) {
        self.widest = self.widest.max(radius);
        let mode = match window {
            Window::Mean => 0,
            Window::Pairs => 1,
            Window::Min => 2,
            Window::Max => 3,
        };
        let inverse = 1. / (2 * radius + 1) as f32;
        for kernel in [Kernel::BoxRows, Kernel::BoxCols] {
            let (src, dst) = match kernel {
                Kernel::BoxRows => (src, dst),
                _ => (dst, src),
            };
            self.each(kernel, g, planes!(src, dst), |p| {
                p.radius = radius as u32;
                p.planes = planes;
                p.mode = mode;
                p.f0[0] = inverse;
            });
        }
    }
    /// [`Self::window`] of one plane `a` through `scratch`, in place.
    fn blur_box(&mut self, g: Grid, a: L, scratch: L, radius: usize, window: Window) {
        self.window(g, [a, scratch], 1, radius, window);
    }

    /// The mosaic's sites of the colour at (`ox`, `oy`), its green and
    /// validity (clip levels `clip`: the colour's and green's) into the
    /// sample, green, valid and toe-log green planes.
    pub fn extract(&mut self, g: Grid, size: Size, [ox, oy]: [usize; 2], clip: [f32; 2]) {
        self.each(
            Kernel::Extract,
            g,
            planes!(S::Ck, S::Green, S::Valid, S::Lg),
            |p| {
                p.m = mosaic_dims(size, ox, oy);
                p.f0[..2].copy_from_slice(&clip);
            },
        );
    }
    /// The sample plane back into the mosaic.
    pub fn scatter(&mut self, g: Grid, size: Size, [ox, oy]: [usize; 2]) {
        self.each(Kernel::Scatter, g, planes!(S::Ck), |p| {
            p.m = mosaic_dims(size, ox, oy);
        });
    }
    /// Every 4th sample of every 4th row of `src` into `dst`.
    fn gather(&mut self, g: Grid, src: S, dst: S) {
        self.pass(Kernel::Gather, g, g.subsample(), planes!(src, dst), |_| {});
    }
    fn pack2(&mut self, g: Grid, dst: L, x: S, y: S) {
        self.each(Kernel::Pack2, g, planes!(dst, x, y), |_| {});
    }
    fn unpack_log(&mut self, g: Grid, src: L, x: S, y: S) {
        self.each(Kernel::UnpackLog, g, planes!(src, x, y), |_| {});
    }
    fn log1(&mut self, g: Grid, src: S, dst: S) {
        self.each(Kernel::Log1, g, planes!(src, dst), |_| {});
    }
    fn gradient(&mut self, g: Grid, src: S, dst: S) {
        self.each(Kernel::Gradient, g, planes!(src, dst), |_| {});
    }
}

/// The sequences below follow the host's functions pass for pass
/// (crates/core/src/axial_ca.rs), so a reader can line the two up.
impl Program {
    /// Three window means of `radius`: the host's approximate Gaussian blur of
    /// lane plane `A0`.
    fn blur(&mut self, g: Grid, radius: usize) {
        for _ in 0..3 {
            self.blur_box(g, L::A0, L::T0, radius, Window::Mean);
        }
    }
    /// The sharpness sums of plane `level` over the `rw` window, in `A0`, `A1`.
    fn sharpness(&mut self, g: Grid, level: S, rw: usize) {
        self.gradient(g, level, S::Delta);
        self.each(
            Kernel::SharpFill,
            g,
            planes!(level, S::Delta, L::A0),
            |_| {},
        );
        self.window(g, [L::A0, L::T0], 2, rw, Window::Pairs);
    }

    /// One stage of the host's `transfer` of the sample plane against green:
    /// `radius` in grid pixels, `noise_g` green's log-domain noise.
    pub fn transfer(&mut self, g: Grid, radius: f32, noise_g: f32, sharp_gate: bool) {
        let rw = ((2. * radius).round() as usize).max(1);
        let ts = radius * axial_ca::TEST_SCALE;
        let noise_c = noise_g * axial_ca::coarse_noise_factor(radius, rw);
        let noise_t = noise_g * axial_ca::coarse_noise_factor(ts, rw);
        self.log1(g, S::Ck, S::Lk);
        self.pack2(g, L::A0, S::Ck, S::Green);
        self.blur(g, axial_ca::box_radius(radius));
        self.unpack_log(g, L::A0, S::Lkc, S::Lgc);
        // The gates: sharpness against the reference, and the unclipped share
        // of the window.
        if sharp_gate {
            self.sharpness(g, S::Lg, rw);
            self.each(Kernel::SharpValue, g, planes!(L::A0, S::Rc), |p| {
                p.radius = rw as u32;
            });
            self.sharpness(g, S::Lk, rw);
            self.each(Kernel::SharpGate, g, planes!(L::A0, S::Rc, S::Gate), |p| {
                p.radius = rw as u32;
            });
        }
        self.pack2(g, L::A0, S::Valid, S::Valid);
        self.blur_box(g, L::A0, L::T0, rw, Window::Mean);
        self.each(Kernel::ClipGate, g, planes!(L::A0, S::Gate), |p| {
            p.mode = u32::from(sharp_gate);
        });
        for round in 0..2 {
            let weight = if round == 0 { S::Valid } else { S::Weight };
            self.each(
                Kernel::StatsFill,
                g,
                planes!(weight, S::Lkc, S::Lgc, L::A0),
                |_| {},
            );
            self.window(g, [L::A0, L::T0], 3, rw, Window::Pairs);
            self.each(Kernel::Fit, g, planes!(L::A0, S::Gate, L::A0), |p| {
                p.radius = rw as u32;
                p.f0[0] = noise_c;
            });
            self.blur_box(g, L::A0, L::T0, rw, Window::Mean);
            self.each(Kernel::Coef, g, planes!(L::A0, S::Abar), |_| {});
            if round == 0 {
                // One-signedness of the linear residual over the test scale,
                // and the per-window robust reweighting.
                self.each(
                    Kernel::Resid,
                    g,
                    planes!(S::Ck, S::Lg, S::Abar, S::Valid, L::A0),
                    |_| {},
                );
                self.blur(g, axial_ca::box_radius(ts));
                self.each(
                    Kernel::CoarseResidual,
                    g,
                    planes!(S::Lkc, S::Lgc, S::Abar, S::Rc, L::A1),
                    |_| {},
                );
                self.blur_box(g, L::A1, L::T1, rw, Window::Mean);
                self.each(
                    Kernel::Reweight,
                    g,
                    planes!(L::A0, L::A1, S::Rc, S::Valid, S::Weight),
                    |p| p.f0[..2].copy_from_slice(&[noise_c, noise_t]),
                );
            }
        }
        // The change, less its component at the test scale.
        self.each(
            Kernel::Delta,
            g,
            planes!(
                S::Ck,
                S::Lk,
                S::Lg,
                S::Abar,
                S::Weight,
                S::Valid,
                S::Delta,
                L::A0
            ),
            |_| {},
        );
        self.blur(g, axial_ca::box_radius(ts));
        self.each(Kernel::Apply, g, planes!(S::Ck, S::Delta, L::A0), |_| {});
    }

    /// The host's `spill` of the sample plane: `radius` in grid pixels,
    /// `noise_k` the noise of the plane as it enters.
    pub fn spill(&mut self, g: Grid, radius: f32, noise_k: f32) {
        let rad = (radius.round() as usize).max(1);
        let rw = ((2. * radius).round() as usize).max(1);
        // The log ratio's plane is `Lkc` and the edge weight's `Lgc`: the
        // transfer's coarse planes are free by now.
        let (ratio, edge) = (S::Lkc, S::Lgc);
        self.log1(g, S::Ck, S::Lk);
        self.each(
            Kernel::SpillRatio,
            g,
            planes!(S::Lk, S::Lg, ratio, L::A0),
            |_| {},
        );
        self.blur_box(g, L::A0, L::T0, 1, Window::Mean);
        self.blur_box(g, L::A0, L::T0, rad, Window::Min);
        self.blur_box(g, L::A0, L::T0, rad, Window::Max);
        self.blur_box(g, L::A0, L::T0, (rad / 2).max(1), Window::Mean);
        self.gradient(g, S::Lg, S::Delta);
        self.pack2(g, L::A1, S::Delta, S::Delta);
        self.blur_box(g, L::A1, L::T1, rw, Window::Mean);
        self.each(Kernel::SpillEdge, g, planes!(L::A1, edge), |_| {});
        self.each(
            Kernel::SpillApply,
            g,
            planes!(S::Ck, S::Lk, ratio, L::A0, edge, S::Valid),
            |p| p.f0[0] = noise_k,
        );
    }
}

/// The mosaic's width and height and the offset of the colour's first site.
fn mosaic_dims(size: Size, ox: usize, oy: usize) -> [u32; 4] {
    [size.width, size.height, ox, oy].map(|v| v as u32)
}

/// The red and blue photosites' offsets in a Bayer pattern's first 2×2 block.
pub(crate) fn site_offset(pattern: BayerPattern, colour: usize) -> Result<[usize; 2]> {
    (0..2)
        .flat_map(|y| (0..2).map(move |x| [x, y]))
        .find(|&[x, y]| pattern.channel(x, y) == colour)
        .context("Bayer pattern has every colour")
}

pub(crate) struct Pipelines {
    layout: wgpu::BindGroupLayout,
    kernels: [wgpu::ComputePipeline; ENTRIES.len()],
}
impl Pipelines {
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        use gpu::Binding::{Dynamic, Write};
        let layout = gpu::layout(
            device,
            "axial CA",
            &[Write, Write, Write, Dynamic(PARAMS_BYTES)],
        );
        let kernels = gpu::pipelines(device, &layout, "axial CA", &source(), ENTRIES);
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("axial CA shader validation: {error}");
        }
        Ok(Self { layout, kernels })
    }
}

/// The planes' dimensions in a pool.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Sizes {
    /// Mosaic samples.
    pixels: u64,
    /// Elements of one plane: the larger half-resolution grid.
    plane: u64,
    /// Samples of the noise subsample.
    subsample: u64,
    /// Bytes between parameter slots.
    stride: u64,
}
impl Sizes {
    pub fn new(size: Size, stride: u64) -> Self {
        let grid = Grid::of(size, 0, 0);
        Self {
            pixels: size.pixels() as u64,
            plane: (grid.w * grid.h) as u64,
            subsample: (grid.subsample().w * grid.subsample().h) as u64,
            stride,
        }
    }
    fn mosaic(self) -> u64 {
        self.pixels * 4
    }
    pub fn scalars(self) -> u64 {
        SCALARS * self.plane * 4
    }
    pub fn lanes(self) -> u64 {
        LANES * self.plane * 16
    }
    fn params(self) -> u64 {
        SLOTS * self.stride
    }
}

/// What a call takes for a frame of `size`, its parameter slots `stride`
/// bytes apart: the mosaic, the planes, the parameters, the mosaic's download,
/// the noise subsample and the mosaic's staging, in [`Pool`]'s order.
pub(crate) fn footprint(size: Size, stride: u64) -> Footprint<7> {
    use wgpu::BufferUsages as U;
    let sizes = Sizes::new(size, stride);
    let working = U::STORAGE | U::COPY_SRC | U::COPY_DST;
    let download = U::COPY_DST | U::MAP_READ;
    let request = |label, bytes, usage| Request {
        label,
        bytes,
        usage,
    };
    Footprint::new([
        request("axial CA mosaic", sizes.mosaic(), working),
        request("axial CA scalar planes", sizes.scalars(), working),
        request("axial CA lane planes", sizes.lanes(), working),
        request("axial CA passes", sizes.params(), U::UNIFORM | U::COPY_DST),
        request("axial CA download", sizes.mosaic(), download),
        request(
            "axial CA noise subsample",
            (sizes.subsample * 4).max(4),
            download,
        ),
        request("axial CA staging", sizes.mosaic(), crate::staging::USAGE),
    ])
}

/// The owner of the pass's leases.
const OWNER: &str = "axial CA";
/// Timestamps of a timed pass: two for each of at most five submissions.
const QUERIES: u32 = 10;

/// The buffers of one call, taken through its lease.
pub(crate) struct Pool {
    pub sizes: Sizes,
    pub mosaic: wgpu::Buffer,
    pub scalars: wgpu::Buffer,
    /// Read by tests; the bind group keeps the buffer alive.
    #[cfg_attr(not(test), allow(dead_code))]
    pub lanes: wgpu::Buffer,
    params: wgpu::Buffer,
    pub download: wgpu::Buffer,
    pub subsample: wgpu::Buffer,
    staging: wgpu::Buffer,
    bindings: wgpu::BindGroup,
}
impl Pool {
    /// The buffers of a frame of `size` through `lease`, and their bind group.
    pub fn take(
        arena: &mut arena::Arena<wgpu::Device>,
        lease: &mut Lease<wgpu::Buffer>,
        device: &wgpu::Device,
        pipelines: &Pipelines,
        size: Size,
        stride: u64,
    ) -> Self {
        let [mosaic, scalars, lanes, params, download, subsample, staging] =
            footprint(size, stride)
                .requests
                .map(|request| arena.buffer(lease, request.label, request.bytes, request.usage));
        let bindings = lease.group(
            device,
            &pipelines.layout,
            "axial CA",
            &[
                mosaic.as_entire_buffer_binding(),
                scalars.as_entire_buffer_binding(),
                lanes.as_entire_buffer_binding(),
                wgpu::BufferBinding {
                    buffer: &params,
                    offset: 0,
                    size: Some(PARAMS_BYTES),
                },
            ],
        );
        Self {
            sizes: Sizes::new(size, stride),
            mosaic,
            scalars,
            lanes,
            params,
            download,
            subsample,
            staging,
            bindings,
        }
    }
    /// The byte offset of scalar plane `plane`.
    pub fn scalar_offset(&self, plane: u32) -> u64 {
        u64::from(plane) * self.sizes.plane * 4
    }
}

impl super::VulkanBackend {
    /// Record `program` into one compute pass after parameter slot `slot`,
    /// timed by `timestamps` when given, run `after` on the encoder, and
    /// submit. Returns the submission and the slot after the program's.
    pub(crate) fn submit_axial_ca(
        &self,
        pool: &Pool,
        pipelines: &Pipelines,
        program: &Program,
        slot: u64,
        timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
        after: impl FnOnce(&mut wgpu::CommandEncoder),
    ) -> Result<(wgpu::SubmissionIndex, u64)> {
        ensure!(
            program.widest <= MAX_RADIUS,
            "axial CA window radius {} exceeds {MAX_RADIUS}",
            program.widest
        );
        let next = slot + program.len() as u64;
        ensure!(next <= SLOTS, "axial CA needs more than {SLOTS} passes");
        let stride = pool.sizes.stride;
        let mut bytes = vec![0u8; program.len() * stride as usize];
        for (k, pass) in program.passes.iter().enumerate() {
            let at = k * stride as usize;
            bytes[at..at + std::mem::size_of::<Params>()]
                .copy_from_slice(bytemuck::bytes_of(&pass.params));
        }
        if !bytes.is_empty() {
            self.queue.write_buffer(&pool.params, slot * stride, &bytes);
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("axial CA"),
            });
        {
            let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("axial CA"),
                timestamp_writes: timestamps,
            });
            for (k, pass) in program.passes.iter().enumerate() {
                compute.set_pipeline(&pipelines.kernels[pass.kernel as usize]);
                compute.set_bind_group(0, &pool.bindings, &[((slot + k as u64) * stride) as u32]);
                let [x, y, z] = pass.tiles;
                compute.dispatch_workgroups(x, y, z);
            }
        }
        after(&mut encoder);
        Ok((self.queue.submit([encoder.finish()]), next))
    }

    /// Wait for `submission`, then the samples of `buffer`'s first `bytes`,
    /// which `submission` filled. The wait and the copy go in `frame`.
    pub(crate) fn read_axial_ca(
        &self,
        buffer: &wgpu::Buffer,
        bytes: u64,
        submission: wgpu::SubmissionIndex,
        frame: &mut crate::profile::Frame,
    ) -> Result<Vec<f32>> {
        let waiting = std::time::Instant::now();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        buffer
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(60)),
        })?;
        rx.recv_timeout(Duration::from_secs(1))
            .context("axial CA download timeout")??;
        let copying = std::time::Instant::now();
        frame.profile.mapping_wait_ms += (copying - waiting).as_secs_f64() * 1000.;
        let mapped = buffer.slice(..bytes).get_mapped_range();
        let (samples, finite) = self.host(|| crate::readback::copy_plane(&mapped));
        drop(mapped);
        buffer.unmap();
        frame.profile.host_copy_ms += copying.elapsed().as_secs_f64() * 1000.;
        if !finite {
            return Err(crate::FrameError("nonfinite Vulkan axial CA result".into()).into());
        }
        Ok(samples)
    }
}

/// The timestamps of the next pass of a timed `frame`, which has written
/// `stamps` so far.
fn timed<'a>(
    frame: &'a crate::profile::Frame,
    stamps: &mut u32,
) -> Option<wgpu::ComputePassTimestampWrites<'a>> {
    let pass = frame.timestamps.as_ref().map(|t| t.pass(*stamps));
    *stamps += 2;
    pass
}

/// The adapter's limits the planes must fit: one binding of each storage
/// buffer, and the dispatch of the grid.
fn within_limits(footprint: &Footprint<7>, size: Size, limits: &wgpu::Limits) -> bool {
    let binding = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
    let tiles = u64::from(limits.max_compute_workgroups_per_dimension);
    footprint
        .requests
        .iter()
        .filter(|request| request.usage.contains(wgpu::BufferUsages::STORAGE))
        .all(|request| request.bytes <= binding)
        && (size.width.div_ceil(32) as u64) <= tiles
        && (size.height.div_ceil(32) as u64) <= tiles
}

impl super::VulkanBackend {
    /// Bytes between parameter slots.
    fn axial_ca_stride(&self) -> u64 {
        (std::mem::size_of::<Params>() as u64)
            .next_multiple_of(u64::from(self.limits.min_uniform_buffer_offset_alignment))
    }

    /// Bytes [`Self::gpu_axial_ca_mosaic`] leases for a frame of `size`, or
    /// None when it would decline the frame: settings or a mosaic the host
    /// pass rejects, planes beyond the adapter's limits, or a footprint that
    /// does not fit its memory.
    pub(crate) fn gpu_axial_ca_bytes(&self, size: Size, settings: &Settings) -> Option<usize> {
        settings.validate().ok()?;
        if size.width < 16 || size.height < 16 {
            return None;
        }
        let footprint = footprint(size, self.axial_ca_stride());
        if !within_limits(&footprint, size, &self.limits) {
            return None;
        }
        let bytes = usize::try_from(footprint.bytes).ok()?;
        let limit = self
            .memory
            .limit(self.memory_policy, self.retained_bytes(), false);
        (bytes <= limit).then_some(bytes)
    }

    /// [`axial_ca::correct_mosaic`] on the GPU: the corrected mosaic and the
    /// token of its copy parked on the GPU, or None when the frame is not
    /// one it takes (not Bayer, or declined by
    /// [`Self::gpu_axial_ca_bytes`]), which the host pass then handles.
    ///
    /// The pass's measures go in `route`'s GPU detail when it returns a
    /// mosaic, with its GPU time when `route` asks for timing.
    pub(crate) fn gpu_axial_ca_mosaic(
        &self,
        mosaic: &CfaImage<Linear>,
        clipping: [f32; 3],
        settings: &Settings,
        route: &mut vkraw_core::trace::Route,
    ) -> Result<Option<(Plane, Option<Resident>)>> {
        let size = mosaic.size();
        let Some(pattern) = mosaic.pattern.bayer() else {
            return Ok(None);
        };
        if self.gpu_axial_ca_bytes(size, settings).is_none() {
            return Ok(None);
        }
        let guard = self.lock_state(OWNER);
        let state: &crate::State = &guard;
        let mut frame = crate::profile::Frame::new(self, route.timing, QUERIES);
        frame.lock_wait(guard.wait());
        if self.axial_ca.get().is_none() {
            let _ = self.axial_ca.set(Pipelines::new(&self.device)?);
        }
        let pipelines = self.axial_ca.get().context("axial CA pipelines")?;
        let stride = self.axial_ca_stride();
        let budget = footprint(size, stride).bytes;
        let mut lease = self.open_lease(state, OWNER, budget)?;
        // Admission cannot prevent another process consuming VRAM between the
        // check and the allocation: balance both scopes on every return path
        // so the caller receives an error instead of a panic.
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pool = Pool::take(
            &mut state.borrow_mut().arena,
            &mut lease,
            &self.device,
            pipelines,
            size,
            stride,
        );
        let execution = self.run_axial_ca(
            &pool, pipelines, mosaic, pattern, clipping, settings, &mut frame,
        );
        let validation = pollster::block_on(self.device.pop_error_scope());
        let allocation = pollster::block_on(self.device.pop_error_scope());
        let corrected = pool.mosaic.clone();
        drop(pool);
        let frame_id = crate::resident::next_frame();
        // A failed run may leave a download buffer mapped or map-pending: its
        // lease is dropped rather than restored, unless the frame's data failed.
        let parked =
            if allocation.is_none() && validation.is_none() && crate::keeps_buffers(&execution) {
                // A complete run leaves the corrected mosaic in its block,
                // which the frame's demosaic may claim.
                let tag = crate::resident::tag(frame_id, size.pixels() as u64 * 4);
                let park = execution.is_ok().then_some((&corrected, tag));
                self.restore_lease(state, lease, park)
            } else {
                drop(lease);
                false
            };
        self.publish(state);
        if let Some(error) = allocation {
            return Err(error.into());
        }
        if let Some(error) = validation {
            return Err(error.into());
        }
        let resident = parked.then(|| Resident::new(frame_id));
        let plane = execution?;
        route.gpu = Some(frame.detail());
        Ok(Some((plane, resident)))
    }

    /// Upload the mosaic, correct red and blue each in at most two
    /// submissions, and download it. The spill pass needs the noise of the
    /// transfer's result, which the host measures from a small download, so a
    /// channel with both passes is submitted in two parts. A timed `frame`
    /// gets the GPU time of the submissions' passes.
    #[allow(clippy::too_many_arguments)]
    fn run_axial_ca(
        &self,
        pool: &Pool,
        pipelines: &Pipelines,
        mosaic: &CfaImage<Linear>,
        pattern: BayerPattern,
        clipping: [f32; 3],
        settings: &Settings,
        frame: &mut crate::profile::Frame,
    ) -> Result<Plane> {
        let size = mosaic.size();
        let start = std::time::Instant::now();
        self.upload(
            &mut crate::staging::Block::new(pool.staging.clone()),
            &[crate::staging::Write {
                buffer: &pool.mosaic,
                offset: 0,
                data: bytemuck::cast_slice(mosaic.samples()),
            }],
        )?;
        frame.uploaded(start, size.pixels() * 4);
        // Timestamps of the passes submitted so far, two each.
        let mut stamps = 0;
        let program = || Program::new(pool.sizes.plane as usize);
        let radius = settings.radius / 2.;
        let mut slot = 0;
        for colour in [0, 2] {
            let offset = site_offset(pattern, colour)?;
            let g = Grid::of(size, offset[0], offset[1]);
            let noise_g =
                self.host(|| axial_ca::green_noise(mosaic.samples(), size, offset[0], offset[1]));
            let clip = [clipping[colour], clipping[1]].map(|level| level * axial_ca::CLIP_FRACTION);
            let mut first = program();
            first.extract(g, size, offset, clip);
            if settings.mode.transfer() {
                for &stage in settings.stages() {
                    first.transfer(g, radius * stage, noise_g, settings.sharp_gate);
                }
            }
            if !settings.mode.spill() {
                first.scatter(g, size, offset);
                slot = self
                    .submit_axial_ca(
                        pool,
                        pipelines,
                        &first,
                        slot,
                        timed(frame, &mut stamps),
                        |_| {},
                    )?
                    .1;
                continue;
            }
            first.gather(g, S::Ck, S::Wsum);
            let sub = g.subsample();
            let bytes = (sub.w * sub.h * 4) as u64;
            let (submission, next) = self.submit_axial_ca(
                pool,
                pipelines,
                &first,
                slot,
                timed(frame, &mut stamps),
                |encoder| {
                    encoder.copy_buffer_to_buffer(
                        &pool.scalars,
                        pool.scalar_offset(S::Wsum.index()),
                        &pool.subsample,
                        0,
                        bytes,
                    );
                },
            )?;
            let subsample = self.read_axial_ca(&pool.subsample, bytes, submission, frame)?;
            let noise_k = self.host(|| axial_ca::noise_of_subsample(subsample, g.w, g.h))?;
            let mut second = program();
            second.spill(g, radius, noise_k);
            second.scatter(g, size, offset);
            slot = self
                .submit_axial_ca(
                    pool,
                    pipelines,
                    &second,
                    next,
                    timed(frame, &mut stamps),
                    |_| {},
                )?
                .1;
        }
        let bytes = (size.pixels() * 4) as u64;
        let last = timed(frame, &mut stamps);
        let (submission, _) =
            self.submit_axial_ca(pool, pipelines, &program(), slot, last, |encoder| {
                encoder.copy_buffer_to_buffer(&pool.mosaic, 0, &pool.download, 0, bytes);
                if let Some(timestamps) = &frame.timestamps {
                    timestamps.resolve(encoder, stamps);
                }
            })?;
        let ticks = frame.timestamps.as_ref().map(|t| t.map());
        let samples = self.read_axial_ca(&pool.download, bytes, submission, frame)?;
        if let (Some(rx), Some(timestamps)) = (ticks, &frame.timestamps) {
            rx.recv_timeout(Duration::from_secs(1))
                .context("axial CA timestamp timeout")??;
            let ticks = timestamps.read(&self.queue);
            let passes = (0..stamps as usize / 2).map(|pass| ticks.span(2 * pass, 2 * pass + 1));
            frame.profile.gpu_execution_ms = Some(passes.sum());
        }
        Plane::new(size, samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VulkanBackend;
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

    /// Deterministic samples in [0, 1).
    fn noise(seed: u32) -> impl FnMut() -> f32 {
        let mut state = seed.wrapping_mul(0x9E37_79B1) | 1;
        move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / (1 << 24) as f32
        }
    }

    /// A pool for a frame of `size`, and what a test needs to drive passes.
    struct Rig<'a> {
        gpu: &'a VulkanBackend,
        pipelines: Pipelines,
        pool: Pool,
        size: Size,
    }
    impl<'a> Rig<'a> {
        fn new(gpu: &'a VulkanBackend, size: Size) -> Self {
            let stride = (std::mem::size_of::<Params>() as u64)
                .next_multiple_of(u64::from(gpu.limits.min_uniform_buffer_offset_alignment));
            let pipelines = Pipelines::new(&gpu.device).unwrap();
            let mut arena = crate::arena::Arena::new(gpu.device.clone());
            let mut lease = arena.open("axial CA test", 0, usize::MAX).unwrap();
            let pool = Pool::take(
                &mut arena,
                &mut lease,
                &gpu.device,
                &pipelines,
                size,
                stride,
            );
            Self {
                gpu,
                pipelines,
                pool,
                size,
            }
        }
        fn program(&self) -> Program {
            Program::new(self.pool.sizes.plane as usize)
        }
        fn upload(&self, buffer: &wgpu::Buffer, byte_offset: u64, samples: &[f32]) {
            self.gpu
                .queue
                .write_buffer(buffer, byte_offset, bytemuck::cast_slice(samples));
        }
        fn upload_scalar(&self, plane: S, samples: &[f32]) {
            self.upload(
                &self.pool.scalars,
                self.pool.scalar_offset(plane.index()),
                samples,
            );
        }
        fn upload_lanes(&self, plane: L, samples: &[[f32; 4]]) {
            let offset = u64::from(plane.index()) * self.pool.sizes.plane * 16;
            self.upload(&self.pool.lanes, offset, samples.as_flattened());
        }
        fn run(&self, program: &Program) {
            let (submission, _) = self
                .gpu
                .submit_axial_ca(&self.pool, &self.pipelines, program, 0, None, |_| {})
                .unwrap();
            self.gpu
                .device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: None,
                })
                .unwrap();
        }
        fn download(&self, source: &wgpu::Buffer, offset: u64, samples: usize) -> Vec<f32> {
            let bytes = (samples * 4) as u64;
            let readback = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("axial CA test download"),
                size: bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = self
                .gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            encoder.copy_buffer_to_buffer(source, offset, &readback, 0, bytes);
            let submission = self.gpu.queue.submit([encoder.finish()]);
            let frame = &mut crate::profile::Frame::new(self.gpu, false, 0);
            self.gpu
                .read_axial_ca(&readback, bytes, submission, frame)
                .unwrap()
        }
        fn scalar(&self, plane: S, n: usize) -> Vec<f32> {
            self.download(
                &self.pool.scalars,
                self.pool.scalar_offset(plane.index()),
                n,
            )
        }
        fn lanes(&self, plane: L, n: usize) -> Vec<[f32; 4]> {
            let offset = u64::from(plane.index()) * self.pool.sizes.plane * 16;
            let samples = self.download(&self.pool.lanes, offset, 4 * n);
            samples.as_chunks().0.to_vec()
        }
        fn mosaic(&self) -> Vec<f32> {
            self.download(&self.pool.mosaic, 0, self.size.pixels())
        }
    }

    /// Frames of the grid sizes the passes see: tile multiples and not.
    fn frame(w: usize, h: usize) -> (Size, Grid) {
        let size = Size::new(w, h).unwrap();
        (size, Grid::of(size, 0, 0))
    }

    /// Mean over (2r+1)² windows with replicated edges, summed in f64.
    fn naive_window(
        plane: &[f32],
        g: Grid,
        r: usize,
        pick: impl Fn(f64, f64) -> f64,
        scale: f64,
    ) -> Vec<f64> {
        let at = |x: isize, y: isize| {
            f64::from(
                plane[y.clamp(0, g.h as isize - 1) as usize * g.w
                    + x.clamp(0, g.w as isize - 1) as usize],
            )
        };
        let r = r as isize;
        let mut out = Vec::with_capacity(g.w * g.h);
        for y in 0..g.h as isize {
            for x in 0..g.w as isize {
                let mut acc = at(x - r, y - r);
                let mut first = true;
                for dy in -r..=r {
                    for dx in -r..=r {
                        if !std::mem::take(&mut first) {
                            acc = pick(acc, at(x + dx, y + dy));
                        }
                    }
                }
                out.push(acc * scale);
            }
        }
        out
    }

    // ------------------------------------------------------------ parity

    /// Soft edges in two directions plus texture, as in the lateral CA tests;
    /// `sharp` scales the edges' steepness, so a channel with a smaller one
    /// is blurrier.
    fn scene(x: f32, y: f32, sharp: f32) -> f32 {
        let texture = (x / 7.3).sin() * (y / 5.1).sin();
        let e1 = ((x / 23. + y / 31.).sin() * sharp).tanh();
        let e2 = ((x / 29. - y / 19.).sin() * sharp).tanh();
        0.42 + 0.06 * texture + 0.12 * e1 + 0.12 * e2
    }

    /// An RGGB mosaic in which green is the sharpest channel, red and blue
    /// are softer, a bright blob clips every channel and noise of about half
    /// a percent rides on all of it.
    fn blurred_mosaic(w: usize, h: usize, pattern: BayerPattern) -> CfaImage<Linear> {
        let plane = Plane::from_fn(Size::new(w, h).unwrap(), |x, y| {
            let sharp = [2.5, 9., 4.][pattern.channel(x, y)];
            let (dx, dy) = (x as f32 - 0.35 * w as f32, y as f32 - 0.3 * h as f32);
            let blob = 0.9 * (-(dx * dx + dy * dy) / (2. * 25. * 25.)).exp();
            let v = scene(x as f32, y as f32, sharp) + blob;
            let h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
            let h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
            let n = (h >> 8) as f32 / (1 << 24) as f32 - 0.5;
            (v * (1. + 0.01 * n)).min(1.)
        });
        CfaImage::new(plane, pattern).unwrap()
    }

    /// Mean and maximum absolute difference in toe-log stops.
    fn stops(a: &[f32], b: &[f32]) -> (f32, f32) {
        let log = |x: f32| x.signum() * (1. + x.abs() * 1024.).log2();
        let (mut sum, mut max) = (0f64, 0f32);
        for (&a, &b) in a.iter().zip(b) {
            let d = (log(a) - log(b)).abs();
            sum += f64::from(d);
            max = max.max(d);
        }
        ((sum / a.len() as f64) as f32, max)
    }

    /// Vertical stripes of green, bright then dark, with red and blue at
    /// half of it and a spill on each stripe's dark side: red three times and
    /// blue twice as bright over eight pixels before the edge, and a deficit
    /// over the eight after it.
    fn fringed_mosaic(w: usize, h: usize) -> CfaImage<Linear> {
        let pattern = BayerPattern::Rggb;
        let plane = Plane::from_fn(Size::new(w, h).unwrap(), |x, y| {
            let colour = pattern.channel(x, y);
            let stripe = (x / 64) % 2 == 1;
            let green = if stripe { 0.8 } else { 0.05 };
            let into = x % 64;
            let mut v = [0.5, 1., 0.5][colour] * green * (1. + 0.1 * (y as f32 / 17.).sin());
            if colour != 1 {
                if !stripe && into >= 56 {
                    v *= [3., 1., 2.][colour];
                }
                if stripe && into < 8 {
                    v *= 0.5;
                }
            }
            let h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
            let h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
            v * (1. + 0.04 * ((h >> 8) as f32 / (1 << 24) as f32 - 0.5))
        });
        CfaImage::new(plane, pattern).unwrap()
    }

    /// GPU against host in toe-log stops over the whole mosaic, and how far the
    /// host pass moves the mosaic: (mean, maximum, moved).
    fn against_host(
        gpu: &VulkanBackend,
        mosaic: &CfaImage<Linear>,
        clipping: [f32; 3],
        settings: &Settings,
    ) -> (f32, f32, f32) {
        let host = axial_ca::correct_mosaic(mosaic, clipping, settings).unwrap();
        let device = gpu
            .gpu_axial_ca_mosaic(mosaic, clipping, settings, &mut Default::default())
            .unwrap()
            .unwrap()
            .0;
        let (mean, max) = stops(device.data(), host.data());
        let (moved, _) = stops(host.data(), mosaic.samples());
        eprintln!(
            "{} radius {} sharp gate {}: GPU against host mean {mean:e} max {max:e} stops \
             (the host pass moves the mosaic by {moved:e} on average)",
            settings.mode.id(),
            settings.radius,
            settings.sharp_gate
        );
        (mean, max, moved)
    }

    /// Mean and maximum difference in stops that the GPU may show against the
    /// host, set from the first measurements: on the blurred scene the
    /// largest were 3.4e-6 and 5.5e-4, ten to a hundred times below.
    ///
    /// The fringed scene is stripes of flat levels with noise, where the
    /// fit's windows sit at the edge of what the host's f32 variances resolve:
    /// the host pass moves by up to 0.13 stops (0.3 at 1 % noise) when its
    /// input changes by 2e-7, and the GPU, whose variances are compensated,
    /// differs from the host by as much as that and no more (up to 0.25;
    /// mean 3.3e-4). Only the mean can be tight there.
    /// The develop comparison's bound in linear output values: the pass moved
    /// the worst sample by 2.4e-4 against the host, the demosaic alone by 1.5e-5.
    const DEVELOP_BOUND: f32 = 1e-3;
    const BLURRED: [f32; 2] = [1e-4, 5e-3];
    const FRINGED: [f32; 2] = [1e-3, 0.5];

    #[test]
    fn the_gpu_axial_pass_matches_the_host() {
        let Some(gpu) = gpu() else { return };
        let blurred = blurred_mosaic(640, 480, BayerPattern::Rggb);
        let fringed = fringed_mosaic(640, 480);
        let clipping = [1., 1., 0.9];
        for mode in [
            axial_ca::Mode::Both,
            axial_ca::Mode::Transfer,
            axial_ca::Mode::Spill,
        ] {
            for radius in [4., 12.] {
                for sharp_gate in [false, true] {
                    let settings = Settings {
                        radius,
                        mode,
                        sharp_gate,
                    };
                    for (name, mosaic, clipping, [mean_bound, max_bound]) in [
                        ("blurred", &blurred, clipping, BLURRED),
                        ("fringed", &fringed, [1.; 3], FRINGED),
                    ] {
                        let (mean, max, moved) = against_host(&gpu, mosaic, clipping, &settings);
                        assert!(
                            mean < mean_bound && max < max_bound,
                            "{name} {settings:?}: mean {mean} max {max}"
                        );
                        // The comparison must not be of two unchanged mosaics.
                        let moves = match (name, mode) {
                            ("blurred", axial_ca::Mode::Spill) => 0.,
                            ("blurred", _) => 0.005,
                            (_, axial_ca::Mode::Transfer) => 0.,
                            _ => 0.002,
                        };
                        assert!(moved >= moves, "{name} {settings:?}: moved {moved}");
                    }
                }
            }
        }
    }

    /// All four patterns, odd sizes: grids of unequal size and every offset.
    #[test]
    fn the_gpu_pass_handles_every_pattern_and_odd_sizes() {
        let Some(gpu) = gpu() else { return };
        let settings = Settings {
            radius: 6.,
            mode: axial_ca::Mode::Both,
            sharp_gate: true,
        };
        for pattern in BayerPattern::ALL {
            let mosaic = blurred_mosaic(301, 227, pattern);
            let (mean, max, moved) = against_host(&gpu, &mosaic, [1.; 3], &settings);
            assert!(
                mean < BLURRED[0] && max < BLURRED[1] && moved > 0.005,
                "{pattern:?}: mean {mean} max {max} moved {moved}"
            );
        }
    }

    /// The 128x128 fixture of the core's `axial_ca_reference` test, from the
    /// numpy prototype, through the GPU route, with the prototype's bound.
    #[test]
    fn the_numpy_fixture_holds_on_the_gpu() {
        let Some(gpu) = gpu() else { return };
        let plane = |text: &str| {
            let samples = text
                .lines()
                .filter(|line| !line.trim().is_empty())
                .flat_map(|line| line.split(',').map(|v| v.trim().parse::<f32>().unwrap()))
                .collect();
            Plane::new(Size::new(128, 128).unwrap(), samples).unwrap()
        };
        let input = plane(include_str!(
            "../../core/tests/reference/axial_ca_mosaic_in.csv"
        ));
        let want = plane(include_str!(
            "../../core/tests/reference/axial_ca_mosaic_out.csv"
        ));
        let mosaic = CfaImage::<Linear>::new(input.clone(), BayerPattern::Rggb).unwrap();
        // The prototype has the edge transfer only.
        let settings = Settings {
            mode: axial_ca::Mode::Transfer,
            ..Settings::default()
        };
        let got = gpu
            .gpu_axial_ca_mosaic(&mosaic, [1.; 3], &settings, &mut Default::default())
            .unwrap()
            .unwrap()
            .0;
        let host = axial_ca::correct_mosaic(&mosaic, [1.; 3], &settings).unwrap();
        let (mean, max) = stops(got.data(), want.data());
        let (host_mean, host_max) = stops(host.data(), want.data());
        let (before, _) = stops(input.data(), want.data());
        eprintln!(
            "numpy fixture: GPU mean {mean:e} max {max:e} stops, host mean {host_mean:e} \
             max {host_max:e}, uncorrected {before:e}"
        );
        assert!(mean < 0.01 && max < 0.2, "mean {mean} max {max}");
        // Green sites are untouched.
        for y in 0..128 {
            for x in 0..128 {
                if (x + y) % 2 == 1 {
                    assert_eq!(got.get(x, y), input.get(x, y));
                }
            }
        }
    }

    /// The pool's blocks are retained between frames, serve smaller ones
    /// that need at least half of each, are replaced by a larger one and are
    /// counted and released with the other storage. The larger frame is one
    /// none of whose buffers an old block can serve.
    #[test]
    fn the_pool_is_kept_resized_and_released() {
        let Some(gpu) = gpu() else { return };
        let settings = Settings::default();
        assert_eq!(gpu.cached_workspace_bytes(), 0);
        let mut kept = 0;
        for (w, h) in [(320, 240), (256, 192), (800, 600)] {
            let mosaic = blurred_mosaic(w, h, BayerPattern::Rggb);
            let (mean, max, _) = against_host(&gpu, &mosaic, [1.; 3], &settings);
            assert!(mean < BLURRED[0] && max < BLURRED[1], "{w}x{h}");
            let bytes = gpu.cached_workspace_bytes();
            let needed = gpu
                .gpu_axial_ca_bytes(Size::new(w, h).unwrap(), &settings)
                .unwrap();
            // A larger frame replaces the pool, a smaller one keeps it.
            assert_eq!(bytes, needed.max(kept), "{w}x{h}");
            kept = bytes;
        }
        gpu.release_workspace();
        assert_eq!(gpu.cached_workspace_bytes(), 0);
    }

    #[test]
    fn frames_the_gpu_does_not_take_are_left_to_the_host() {
        let Some(gpu) = gpu() else { return };
        let mosaic = blurred_mosaic(640, 480, BayerPattern::Rggb);
        let radius = |radius| Settings {
            radius,
            ..Settings::default()
        };
        // Settings the host rejects, and a mosaic too small for the pass.
        for settings in [radius(0.5), radius(17.), radius(f32::NAN)] {
            assert!(
                gpu.gpu_axial_ca_mosaic(&mosaic, [1.; 3], &settings, &mut Default::default())
                    .unwrap()
                    .is_none()
            );
            assert!(axial_ca::correct_mosaic(&mosaic, [1.; 3], &settings).is_err());
        }
        let small = blurred_mosaic(15, 40, BayerPattern::Rggb);
        let settings = Settings::default();
        assert!(
            gpu.gpu_axial_ca_mosaic(&small, [1.; 3], &settings, &mut Default::default())
                .unwrap()
                .is_none()
        );
        assert!(axial_ca::correct_mosaic(&small, [1.; 3], &settings).is_err());
    }

    /// The widest settings still record within the pool's parameter slots and
    /// the tiles' window.
    #[test]
    fn the_longest_call_fits_the_pool() {
        let g = Grid { w: 100, h: 100 };
        let count = |record: &dyn Fn(&mut Program)| {
            let mut program = Program::new(1);
            record(&mut program);
            assert!(program.widest <= MAX_RADIUS);
            program.len()
        };
        let stage = count(&|p| p.transfer(g, 8., 0.01, false));
        let sharp = count(&|p| p.transfer(g, 8., 0.01, true));
        let spill = count(&|p| p.spill(g, 8., 0.01));
        eprintln!("passes: transfer stage {stage}, with sharp gate {sharp}, spill {spill}");
        // Three stages and a spill for each of two channels, with the extract,
        // the gather and the scatter.
        let call = 2 * (3 * sharp + spill + 3);
        assert!(call <= SLOTS as usize, "{call} passes");
    }

    /// A raw frame around `mosaic`, its active area `active`.
    fn raw_frame(
        mosaic: CfaImage<Linear>,
        active: vkraw_core::image::Rect,
    ) -> vkraw_core::raw::RawFrame {
        vkraw_core::raw::RawFrame {
            mosaic,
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

    /// Developing with the pass on through the GPU backend matches the host
    /// backend, with and without highlight reconstruction, whole and inset.
    #[test]
    fn developing_with_axial_ca_on_the_gpu_matches_the_cpu() {
        use vkraw_core::{
            backend::CpuBackend,
            develop::{DevelopOptions, DevelopedPixels, develop},
            highlight,
            image::Rect,
        };
        let Some(gpu) = gpu() else { return };
        let size = Size::new(640, 480).unwrap();
        let inset = Rect {
            x: 9,
            y: 6,
            width: 620,
            height: 465,
        };
        let mosaic = blurred_mosaic(640, 480, BayerPattern::Rggb);
        let rhi: std::sync::Arc<dyn highlight::HighlightReconstruction> =
            std::sync::Arc::new(highlight::RHI);
        let off: std::sync::Arc<dyn highlight::HighlightReconstruction> =
            std::sync::Arc::new(highlight::OFF);
        for (active, highlight, sharp_gate) in [
            (Rect::full(size), off.clone(), false),
            (Rect::full(size), off.clone(), true),
            (inset, off, false),
            (Rect::full(size), rhi.clone(), false),
            (inset, rhi, true),
        ] {
            let options = DevelopOptions {
                white_balance: vkraw_core::color::camera::WhiteBalance::None,
                highlight,
                axial_ca: Some(Settings {
                    sharp_gate,
                    ..Settings::default()
                }),
                ..Default::default()
            };
            let on_gpu = develop(raw_frame(mosaic.clone(), active), &options, &gpu).unwrap();
            // The pass ran on the GPU: its pool is held.
            assert!(gpu.cached_workspace_bytes() > 0);
            let on_cpu = develop(raw_frame(mosaic.clone(), active), &options, &CpuBackend).unwrap();
            assert_eq!(
                on_gpu.metadata.get("axial-ca"),
                on_cpu.metadata.get("axial-ca")
            );
            assert!(on_gpu.metadata["axial-ca"].starts_with("mosaic"));
            assert_eq!(
                on_gpu.metadata.get("highlight"),
                on_cpu.metadata.get("highlight")
            );
            let (DevelopedPixels::Rgb(a), DevelopedPixels::Rgb(b)) =
                (&on_gpu.pixels, &on_cpu.pixels)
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
                "develop with axial CA, {} highlights, {active:?}, sharp gate {sharp_gate}: worst {worst:e}",
                options.highlight.name()
            );
            assert!(worst < DEVELOP_BOUND, "worst {worst}");
        }
    }

    /// The pass's declines: a frame beyond the adapter's bindings is not
    /// taken, so the host runs it; a lease beyond the memory limit is
    /// memory, raised as the pass opens it.
    #[test]
    fn axial_declines_classify_as_memory_or_leave_the_frame_to_the_host() {
        let narrow = match pollster::block_on(VulkanBackend::initialize(Some(1 << 16))) {
            Ok(g) => g,
            Err(error) => {
                assert!(
                    std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
                    "{error:#}"
                );
                return;
            }
        };
        let mosaic = blurred_mosaic(640, 480, BayerPattern::Rggb);
        let settings = Settings::default();
        assert!(
            narrow
                .gpu_axial_ca_mosaic(&mosaic, [1.; 3], &settings, &mut Default::default())
                .unwrap()
                .is_none()
        );
        let Some(gpu) = gpu() else { return };
        let small = gpu.with_memory_limit(1024).unwrap();
        let budget = footprint(mosaic.size(), small.axial_ca_stride()).bytes;
        let guard = small.lock_state("test");
        let Err(error) = small.open_lease(&guard, OWNER, budget) else {
            panic!("a lease beyond the memory limit was admitted");
        };
        assert_eq!(crate::classify(&error), crate::Failure::Memory, "{error:#}");
    }

    #[test]
    fn the_shaders_build() {
        let Some(gpu) = gpu() else { return };
        Pipelines::new(&gpu.device).unwrap();
    }

    #[test]
    fn window_means_match_f64_sums_on_every_lane() {
        let Some(gpu) = gpu() else { return };
        let mut next = noise(1);
        for (w, h, radius) in [
            (37, 29, 0),
            (37, 29, 1),
            (64, 48, 3),
            (53, 61, 8),
            (45, 41, 16),
            (20, 18, 16),
            (150, 100, 7),
        ] {
            let (size, g) = frame(w, h);
            let rig = Rig::new(&gpu, size);
            let samples: Vec<[f32; 4]> = (0..g.w * g.h)
                .map(|_| std::array::from_fn(|_| 2. * next()))
                .collect();
            rig.upload_lanes(L::A0, &samples);
            let mut program = rig.program();
            program.blur_box(g, L::A0, L::T0, radius, Window::Mean);
            rig.run(&program);
            let got = rig.lanes(L::A0, g.w * g.h);
            let count = ((2 * radius + 1) * (2 * radius + 1)) as f64;
            let mut worst = 0f64;
            for lane in 0..4 {
                let plane: Vec<f32> = samples.iter().map(|v| v[lane]).collect();
                let want = naive_window(&plane, g, radius, |a, b| a + b, 1. / count);
                for (got, want) in got.iter().zip(&want) {
                    worst = worst.max((f64::from(got[lane]) - want).abs() / want.abs().max(1.));
                }
            }
            eprintln!("window mean {w}x{h} radius {radius}: worst {worst}");
            assert!(worst < 1e-5, "{w}x{h} radius {radius}: worst {worst}");
        }
    }

    #[test]
    fn paired_window_sums_keep_the_low_parts() {
        let Some(gpu) = gpu() else { return };
        let mut next = noise(2);
        let (size, g) = frame(53, 47);
        let rig = Rig::new(&gpu, size);
        // Values near 10 with a variation of a hundredth: the sums of squares
        // and the square of sums agree to more digits than f32 holds.
        let value: Vec<f32> = (0..g.w * g.h).map(|_| 10. + 0.02 * next()).collect();
        let square = |v: f32| {
            let hi = v * v;
            [hi, v.mul_add(v, -hi)]
        };
        let samples: Vec<[f32; 4]> = value
            .iter()
            .map(|&v| {
                let [hi, lo] = square(v);
                [v, 0., hi, lo]
            })
            .collect();
        rig.upload_lanes(L::A0, &samples);
        let radius = 6;
        let mut program = rig.program();
        program.blur_box(g, L::A0, L::T0, radius, Window::Pairs);
        rig.run(&program);
        let got = rig.lanes(L::A0, g.w * g.h);
        let count = ((2 * radius + 1) * (2 * radius + 1)) as f64;
        let squares: Vec<f32> = value.iter().map(|&v| v * v).collect();
        let sums = naive_window(&value, g, radius, |a, b| a + b, 1.);
        let exact_squares: Vec<f64> = {
            let wide: Vec<f64> = value.iter().map(|&v| f64::from(v) * f64::from(v)).collect();
            let at = |x: isize, y: isize| {
                wide[y.clamp(0, g.h as isize - 1) as usize * g.w
                    + x.clamp(0, g.w as isize - 1) as usize]
            };
            let r = radius as isize;
            (0..g.h as isize)
                .flat_map(|y| (0..g.w as isize).map(move |x| (x, y)))
                .map(|(x, y)| {
                    (-r..=r)
                        .flat_map(|dy| (-r..=r).map(move |dx| (dx, dy)))
                        .map(|(dx, dy)| at(x + dx, y + dy))
                        .sum()
                })
                .collect()
        };
        let (mut worst_sum, mut worst_square, mut worst_variance) = (0f64, 0f64, 0f64);
        for (i, v) in got.iter().enumerate() {
            let sum = f64::from(v[0]) + f64::from(v[1]);
            let squares_sum = f64::from(v[2]) + f64::from(v[3]);
            worst_sum = worst_sum.max((sum - sums[i]).abs() / sums[i]);
            worst_square =
                worst_square.max((squares_sum - exact_squares[i]).abs() / exact_squares[i]);
            // The variance the consumers form, against f64 and against a
            // window sum of f32 products.
            let variance = squares_sum / count - (sum / count) * (sum / count);
            let want = exact_squares[i] / count - (sums[i] / count) * (sums[i] / count);
            worst_variance = worst_variance.max((variance - want).abs());
        }
        let plain = naive_window(&squares, g, radius, |a, b| a + b, 1.);
        let plain_error = plain
            .iter()
            .zip(&exact_squares)
            .map(|(a, b)| (a - b).abs() / b)
            .fold(0f64, f64::max);
        eprintln!(
            "paired sums: sum {worst_sum}, squares {worst_square}, variance {worst_variance} \
             (f32 products summed in f64: {plain_error})"
        );
        assert!(worst_sum < 1e-6, "sum {worst_sum}");
        assert!(worst_square < 1e-6, "squares {worst_square}");
        assert!(worst_variance < 1e-6, "variance {worst_variance}");
    }

    #[test]
    fn erosion_and_dilation_are_exact() {
        let Some(gpu) = gpu() else { return };
        let mut next = noise(3);
        for (w, h, radius) in [(37, 29, 1), (64, 48, 5), (45, 41, 16)] {
            let (size, g) = frame(w, h);
            let rig = Rig::new(&gpu, size);
            let plane: Vec<f32> = (0..g.w * g.h).map(|_| next() - 0.5).collect();
            let lanes: Vec<[f32; 4]> = plane.iter().map(|&v| [v, -v, 2. * v, 0.]).collect();
            for (window, pick) in [
                (Window::Min, f64::min as fn(f64, f64) -> f64),
                (Window::Max, f64::max),
            ] {
                rig.upload_lanes(L::A0, &lanes);
                let mut program = rig.program();
                program.blur_box(g, L::A0, L::T0, radius, window);
                rig.run(&program);
                let got = rig.lanes(L::A0, g.w * g.h);
                let want = naive_window(&plane, g, radius, pick, 1.);
                for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(f64::from(got[0]), *want, "{w}x{h} radius {radius} at {i}");
                }
            }
        }
    }

    #[test]
    fn gradient_energy_matches_the_host_formula() {
        let Some(gpu) = gpu() else { return };
        let mut next = noise(4);
        for (w, h) in [(37, 29), (16, 16), (9, 40)] {
            let (size, g) = frame(w, h);
            let rig = Rig::new(&gpu, size);
            let plane: Vec<f32> = (0..g.w * g.h).map(|_| 6. * next()).collect();
            rig.upload_scalar(S::Lg, &plane);
            let mut program = rig.program();
            program.gradient(g, S::Lg, S::Delta);
            rig.run(&program);
            let got = rig.scalar(S::Delta, g.w * g.h);
            for y in 0..g.h {
                for x in 0..g.w {
                    let at = |x: usize, y: usize| plane[y * g.w + x];
                    let dx = if x == 0 {
                        at(1.min(g.w - 1), y) - at(0, y)
                    } else if x == g.w - 1 {
                        at(x, y) - at(x - 1, y)
                    } else {
                        (at(x + 1, y) - at(x - 1, y)) * 0.5
                    };
                    let (up, down) = (y.saturating_sub(1), (y + 1).min(g.h - 1));
                    let dy = if y == 0 || y == g.h - 1 {
                        at(x, down) - at(x, up)
                    } else {
                        (at(x, down) - at(x, up)) * 0.5
                    };
                    let want = dx * dx + dy * dy;
                    let got = got[y * g.w + x];
                    assert!(
                        (got - want).abs() <= 1e-6 * want.max(1.),
                        "{w}x{h} ({x}, {y}): {got} against {want}"
                    );
                }
            }
        }
    }

    /// The compensated variance of a plane near 10 stays within a digit or two
    /// of f64 where one from f32 window means would be off by tens of percent.
    #[test]
    fn sharpness_survives_a_large_offset() {
        let Some(gpu) = gpu() else { return };
        let mut next = noise(5);
        let (size, g) = frame(61, 43);
        let rig = Rig::new(&gpu, size);
        let level: Vec<f32> = (0..g.w * g.h).map(|_| 10. + 0.02 * next()).collect();
        let energy: Vec<f32> = (0..g.w * g.h).map(|_| 0.001 * next()).collect();
        rig.upload_scalar(S::Lg, &level);
        rig.upload_scalar(S::Delta, &energy);
        let radius = 5;
        let mut program = rig.program();
        program.each(
            Kernel::SharpFill,
            g,
            planes!(S::Lg, S::Delta, L::A0),
            |_| {},
        );
        program.window(g, [L::A0, L::T0], 2, radius, Window::Pairs);
        program.each(Kernel::SharpValue, g, planes!(L::A0, S::Rc), |p| {
            p.radius = radius as u32;
        });
        rig.run(&program);
        let got = rig.scalar(S::Rc, g.w * g.h);
        let count = ((2 * radius + 1) * (2 * radius + 1)) as f64;
        let mean = |plane: &[f32], square: bool| {
            naive_window(
                &plane
                    .iter()
                    .map(|&v| if square { v * v } else { v })
                    .collect::<Vec<f32>>(),
                g,
                radius,
                |a, b| a + b,
                1. / count,
            )
        };
        let (e, m) = (mean(&energy, false), mean(&level, false));
        // The squares of f32 values are not f32: the f64 mean of exact squares.
        let wide: Vec<f64> = level.iter().map(|&v| f64::from(v) * f64::from(v)).collect();
        let exact: Vec<f64> = {
            let at = |x: isize, y: isize| {
                wide[y.clamp(0, g.h as isize - 1) as usize * g.w
                    + x.clamp(0, g.w as isize - 1) as usize]
            };
            let r = radius as isize;
            (0..g.h as isize)
                .flat_map(|y| (0..g.w as isize).map(move |x| (x, y)))
                .map(|(x, y)| {
                    (-r..=r)
                        .flat_map(|dy| (-r..=r).map(move |dx| (dx, dy)))
                        .map(|(dx, dy)| at(x + dx, y + dy))
                        .sum::<f64>()
                        / count
                })
                .collect()
        };
        let mut worst = 0f64;
        for i in 0..g.w * g.h {
            let variance = (exact[i] - m[i] * m[i]).max(0.);
            let want = e[i] / (variance + 1e-4);
            worst = worst.max((f64::from(got[i]) - want).abs() / want);
        }
        eprintln!("sharpness at offset 10: worst relative error {worst}");
        assert!(worst < 1e-3, "worst {worst}");
    }

    #[test]
    fn extract_and_scatter_round_trip_the_mosaic() {
        let Some(gpu) = gpu() else { return };
        let mut next = noise(6);
        let size = Size::new(45, 38).unwrap();
        let mosaic: Vec<f32> = (0..size.pixels()).map(|_| next()).collect();
        let clip = [0.9, 0.8];
        for (ox, oy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let rig = Rig::new(&gpu, size);
            let g = Grid::of(size, ox, oy);
            rig.upload(&rig.pool.mosaic, 0, &mosaic);
            let mut program = rig.program();
            program.extract(g, size, [ox, oy], clip);
            rig.run(&program);
            let (sites, green, valid, lg) = (
                rig.scalar(S::Ck, g.w * g.h),
                rig.scalar(S::Green, g.w * g.h),
                rig.scalar(S::Valid, g.w * g.h),
                rig.scalar(S::Lg, g.w * g.h),
            );
            let reflect = |i: isize, n: usize| -> usize {
                if i < 0 {
                    (-i) as usize
                } else if i >= n as isize {
                    2 * n - 2 - i as usize
                } else {
                    i as usize
                }
            };
            for j in 0..g.h {
                for i in 0..g.w {
                    let (x, y) = (ox + 2 * i, oy + 2 * j);
                    let at = |x: usize, y: usize| mosaic[y * size.width + x];
                    let (l, r) = (
                        reflect(x as isize - 1, size.width),
                        reflect(x as isize + 1, size.width),
                    );
                    let (u, d) = (
                        reflect(y as isize - 1, size.height),
                        reflect(y as isize + 1, size.height),
                    );
                    let n = [at(l, y), at(r, y), at(x, u), at(x, d)];
                    let want_green = (n[0] + n[1] + n[2] + n[3]) * 0.25;
                    let peak = n[0].max(n[1]).max(n[2]).max(n[3]);
                    let want_valid = f32::from(u8::from(!(at(x, y) >= clip[0] || peak >= clip[1])));
                    let k = j * g.w + i;
                    assert_eq!(sites[k].to_bits(), at(x, y).to_bits());
                    assert_eq!(green[k].to_bits(), want_green.to_bits());
                    assert_eq!(valid[k], want_valid, "({x}, {y})");
                    let want_log = (1. + want_green * 1024.).log2();
                    assert!((lg[k] - want_log).abs() < 1e-5, "({x}, {y})");
                }
            }
            // Scattered into a mosaic of zeros, the sites return and nothing
            // else is written.
            rig.upload(&rig.pool.mosaic, 0, &vec![0.; size.pixels()]);
            let mut program = rig.program();
            program.scatter(g, size, [ox, oy]);
            rig.run(&program);
            let back = rig.mosaic();
            for y in 0..size.height {
                for x in 0..size.width {
                    let site = x >= ox && y >= oy && (x - ox) % 2 == 0 && (y - oy) % 2 == 0;
                    let want = if site { mosaic[y * size.width + x] } else { 0. };
                    assert_eq!(
                        back[y * size.width + x].to_bits(),
                        want.to_bits(),
                        "({x}, {y})"
                    );
                }
            }
        }
    }

    #[test]
    fn the_subsample_gather_reads_every_fourth_sample() {
        let Some(gpu) = gpu() else { return };
        let (size, g) = frame(77, 53);
        let rig = Rig::new(&gpu, size);
        let plane: Vec<f32> = (0..g.w * g.h).map(|i| i as f32).collect();
        rig.upload_scalar(S::Ck, &plane);
        let mut program = rig.program();
        program.gather(g, S::Ck, S::Wsum);
        rig.run(&program);
        let sub = g.subsample();
        let got = rig.scalar(S::Wsum, sub.w * sub.h);
        for y in 0..sub.h {
            for x in 0..sub.w {
                assert_eq!(got[y * sub.w + x], plane[4 * y * g.w + 4 * x]);
            }
        }
    }
}
