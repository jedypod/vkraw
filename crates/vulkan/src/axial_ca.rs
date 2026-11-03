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
//! a pool kept between frames. One bind group and one dynamic-offset
//! parameter buffer serve every pass.
// Passes and kernels are used by the sequences of the next commit.
#![allow(dead_code)]
use crate::gpu;
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use std::time::Duration;
use vkraw_core::{
    axial_ca,
    image::{BayerPattern, Size},
};

/// Largest window radius the workgroup tiles hold: the tile is 16 + 2·radius.
pub(crate) const MAX_RADIUS: usize = 16;
/// Parameter slots of a pool: the passes of one call.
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
trait Plane: Copy {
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
    Bbar,
    Wsum,
    Rc,
    Delta,
}
const SCALARS: u64 = 14;
impl Plane for S {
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
    A2,
    T0,
    T1,
    T2,
}
const LANES: u64 = 6;
impl Plane for L {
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
        for (slot, index) in p.iter_mut().zip([$(Plane::index($plane)),*]) {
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

/// Byte sizes of a pool.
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
    /// The mosaic and its download, the planes, the subsample and the
    /// parameters.
    pub fn total(self) -> u64 {
        2 * self.mosaic() + self.scalars() + self.lanes() + self.subsample * 4 + self.params()
    }
    pub fn fits(self, other: Self) -> bool {
        self.pixels <= other.pixels
            && self.plane <= other.plane
            && self.subsample <= other.subsample
            && self.stride == other.stride
    }
}

/// Reused storage of one call; replaced whenever a larger frame arrives.
pub(crate) struct Pool {
    pub sizes: Sizes,
    pub mosaic: wgpu::Buffer,
    pub scalars: wgpu::Buffer,
    pub lanes: wgpu::Buffer,
    params: wgpu::Buffer,
    pub download: wgpu::Buffer,
    pub subsample: wgpu::Buffer,
    bindings: wgpu::BindGroup,
}
impl Pool {
    pub fn bytes(&self) -> usize {
        self.sizes.total() as usize
    }
    pub fn new(device: &wgpu::Device, pipelines: &Pipelines, sizes: Sizes) -> Self {
        use wgpu::BufferUsages as U;
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let working = U::STORAGE | U::COPY_SRC | U::COPY_DST;
        let mosaic = buffer("axial CA mosaic", sizes.mosaic(), working);
        let scalars = buffer("axial CA scalar planes", sizes.scalars(), working);
        let lanes = buffer("axial CA lane planes", sizes.lanes(), working);
        let params = buffer("axial CA passes", sizes.params(), U::UNIFORM | U::COPY_DST);
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("axial CA"),
            layout: &pipelines.layout,
            entries: &[
                mosaic.as_entire_binding(),
                scalars.as_entire_binding(),
                lanes.as_entire_binding(),
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &params,
                    offset: 0,
                    size: Some(PARAMS_BYTES),
                }),
            ]
            .into_iter()
            .zip(0..)
            .map(|(resource, binding)| wgpu::BindGroupEntry { binding, resource })
            .collect::<Vec<_>>(),
        });
        Self {
            sizes,
            mosaic,
            scalars,
            lanes,
            params,
            download: buffer(
                "axial CA download",
                sizes.mosaic(),
                U::COPY_DST | U::MAP_READ,
            ),
            subsample: buffer(
                "axial CA noise subsample",
                (sizes.subsample * 4).max(4),
                U::COPY_DST | U::MAP_READ,
            ),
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
    /// run `after` on the encoder, and submit. Returns the submission and the
    /// slot after the program's.
    pub(crate) fn submit_axial_ca(
        &self,
        pool: &Pool,
        pipelines: &Pipelines,
        program: &Program,
        slot: u64,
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
                timestamp_writes: None,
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
    /// which `submission` filled.
    pub(crate) fn read_axial_ca(
        &self,
        buffer: &wgpu::Buffer,
        bytes: u64,
        submission: wgpu::SubmissionIndex,
    ) -> Result<Vec<f32>> {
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
        let mapped = buffer.slice(..bytes).get_mapped_range();
        let (samples, finite) = crate::readback::copy_plane(&mapped);
        drop(mapped);
        buffer.unmap();
        ensure!(finite, "nonfinite Vulkan axial CA result");
        Ok(samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VulkanBackend;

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
            let pool = Pool::new(&gpu.device, &pipelines, Sizes::new(size, stride));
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
                .submit_axial_ca(&self.pool, &self.pipelines, program, 0, |_| {})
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
            self.gpu
                .read_axial_ca(&readback, bytes, submission)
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
