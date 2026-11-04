//! Vulkan executes the core's prepared Laplacian hierarchy unchanged: its
//! structure-of-arrays vectors upload as they are. All capped PCG steps are
//! one compute pass in one submission; convergence flags and reductions stay
//! on the GPU, avoiding a queue fence/readback on each iteration. Buffers are
//! leased from the GPU's [`crate::arena`] and kept between solves.
//!
//! Directional (X-Trans) hierarchies add four diagonal neighbor slots: a
//! second pipeline set reads them from two more bindings. Structured (Bayer)
//! solves keep the original shader and bindings unchanged.
use crate::{
    arena::{self, Footprint, Lease, Request},
    gpu,
};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use std::time::Duration;
use vkraw_core::laplacian::{Budget, Hierarchy};
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Status {
    best_norm: f32,
    rho: f32,
    alpha: f32,
    beta: f32,
    tolerance: f32,
    initial: f32,
    done: u32,
    improved: u32,
    iterations: u32,
    /// 1: x was uploaded (per-row start); `init` keeps it instead of `initial`.
    seeded: u32,
    /// 1: stop when the residual exceeds eight times the best (Budget::guard).
    guard: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    base: u32,
    n: u32,
    groups_x: u32,
    partial_count: u32,
    total: u32,
    fine: u32,
    first_child: u32,
    inverse: u32,
}
const PARAMS_BYTES: wgpu::BufferSize =
    wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64).unwrap();
/// Per-row state fields: rhs, x, r, p, ap, best, mgx, mgrhs, tmp.
const FIELDS: u64 = 9;
const BEST: u64 = 5;
const WORKGROUP: usize = 256;
#[derive(Clone, Copy)]
enum Stage {
    Init,
    Residual,
    Seed,
    SeedSmooth,
    SmoothTmp,
    SmoothX,
    SmoothXRz,
    ReduceRz,
    Restrict,
    RestrictSmooth,
    Terminal,
    Prolong,
    Direction,
    MultiplyP,
    UpdateX,
    Best,
    Initial,
    FinishRz,
    FinishPap,
    FinishNorm,
}
const NAMES: [&str; 20] = [
    "init",
    "residual",
    "seed",
    "seed_smooth",
    "smooth_tmp",
    "smooth_x",
    "smooth_x_rz",
    "reduce_rz",
    "restrict_rhs",
    "restrict_smooth",
    "terminal",
    "prolong",
    "direction",
    "multiply_p",
    "update_x",
    "best",
    "initial",
    "finish_rz",
    "finish_pap",
    "finish_norm",
];
/// The structured row product, and its directional replacement.
const PRODUCT: &str = "fn product(i:u32,field:u32)->f32 {
 var v=scalars[i]*s[at(field,i)];let c=column[i];let w=weight[i];
 for(var k=0u;k<4u;k++){if(c[k]>=0){v-=w[k]*s[at(field,u32(c[k]))];}}
 return v;
}";
const DIAGONAL_PRODUCT: &str = "@group(0) @binding(8) var<storage,read> column_hi:array<vec4<i32>>;
@group(0) @binding(9) var<storage,read> weight_hi:array<vec4<f32>>;
fn product(i:u32,field:u32)->f32 {
 var v=scalars[i]*s[at(field,i)];let c=column[i];let w=weight[i];
 for(var k=0u;k<4u;k++){if(c[k]>=0){v-=w[k]*s[at(field,u32(c[k]))];}}
 let ch=column_hi[i];let wh=weight_hi[i];
 for(var k=0u;k<4u;k++){if(ch[k]>=0){v-=wh[k]*s[at(field,u32(ch[k]))];}}
 return v;
}";
pub(crate) struct Pipelines {
    layout: wgpu::BindGroupLayout,
    stages: [wgpu::ComputePipeline; NAMES.len()],
}
impl Pipelines {
    /// `diagonal`: the directional product, with column_hi/weight_hi at
    /// bindings 8 and 9.
    fn new(device: &wgpu::Device, diagonal: bool) -> Result<Self> {
        let source = include_str!("laplacian.wgsl");
        ensure!(source.contains(PRODUCT), "laplacian shader product changed");
        let source = if diagonal {
            source.replace(PRODUCT, DIAGONAL_PRODUCT)
        } else {
            source.to_owned()
        };
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        use gpu::Binding::{Dynamic, Read, Write};
        // Matrix and hierarchy inputs, the solver state, then the level's
        // parameters; diagonal slots follow at bindings 8 and 9.
        let params = Dynamic(PARAMS_BYTES);
        let bindings = [
            Read, Read, Read, Read, Write, Write, Write, params, Read, Read,
        ];
        let layout = gpu::layout(
            device,
            "laplacian",
            &bindings[..if diagonal { 10 } else { 8 }],
        );
        let stages = gpu::pipelines(device, &layout, "laplacian multigrid PCG", &source, NAMES);
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("laplacian shader validation: {error}");
        }
        Ok(Self { layout, stages })
    }
}

/// A [`Pool`] buffer a solve uploads into.
#[derive(Clone, Copy)]
enum Target {
    Scalars,
    Column,
    Weight,
    ColumnHi,
    WeightHi,
    Children,
    State,
}
/// Every array of `system` a solve uploads, with its destination: the
/// buffer and byte offset. The right-hand side is uploaded, and x when the
/// system has a per-row start; `init` seeds x (unless uploaded), best and p.
fn uploads(system: &Hierarchy) -> [(Target, u64, &[u8]); 9] {
    let row = system.rows() as u64 * 4;
    use Target::*;
    [
        (Scalars, 0, bytemuck::cast_slice(&system.diagonal)),
        (Scalars, row, bytemuck::cast_slice(&system.inverse)),
        (Column, 0, bytemuck::cast_slice(&system.column)),
        (Weight, 0, bytemuck::cast_slice(&system.weight)),
        (ColumnHi, 0, bytemuck::cast_slice(&system.column_hi)),
        (WeightHi, 0, bytemuck::cast_slice(&system.weight_hi)),
        (Children, 0, bytemuck::cast_slice(&system.children)),
        (State, 0, bytemuck::cast_slice(&system.rhs)),
        (State, row, bytemuck::cast_slice(&system.start)),
    ]
}
/// Every buffer one solve of `system` takes, in [`Pool`]'s order, with its
/// level parameters `params_stride` bytes apart.
fn footprint(system: &Hierarchy, params_stride: u64) -> Footprint<12> {
    use wgpu::BufferUsages as U;
    let rows = system.rows() as u64;
    let n = system.rhs.len() as u64;
    // Zero-length bindings are invalid; keep one placeholder element.
    let at_least = |bytes: u64, unit: u64| bytes.max(unit);
    let input = U::STORAGE | U::COPY_DST;
    let request = |label, bytes, usage| Request {
        label,
        bytes,
        usage,
    };
    Footprint::new([
        request(
            "laplacian diagonal/inverse",
            (rows + system.inverse.len() as u64) * 4,
            input,
        ),
        request("laplacian columns", rows * 16, input),
        request("laplacian weights", rows * 16, input),
        // Diagonal slots; one placeholder vec4 for structured systems.
        request(
            "laplacian diagonal columns",
            at_least(system.column_hi.len() as u64 * 16, 16),
            input,
        ),
        request(
            "laplacian diagonal weights",
            at_least(system.weight_hi.len() as u64 * 16, 16),
            input,
        ),
        request(
            "laplacian children",
            at_least(system.children.len() as u64 * 16, 16),
            input,
        ),
        request("laplacian state", FIELDS * rows * 4, input | U::COPY_SRC),
        request(
            "laplacian reductions",
            n.div_ceil(WORKGROUP as u64) * 4,
            U::STORAGE,
        ),
        request(
            "laplacian convergence",
            std::mem::size_of::<Status>() as u64,
            input,
        ),
        request(
            "laplacian levels",
            system.levels() as u64 * params_stride,
            U::UNIFORM | U::COPY_DST,
        ),
        request("laplacian download", n * 4, U::COPY_DST | U::MAP_READ),
        request(
            "laplacian staging",
            uploads(system)
                .iter()
                .map(|(_, _, data)| data.len() as u64)
                .sum(),
            crate::staging::USAGE,
        ),
    ])
}
/// The owner of the solve's leases.
const OWNER: &str = "laplacian";
/// The buffers of one solve, taken through its lease.
struct Pool {
    scalars: wgpu::Buffer,
    column: wgpu::Buffer,
    weight: wgpu::Buffer,
    column_hi: wgpu::Buffer,
    weight_hi: wgpu::Buffer,
    children: wgpu::Buffer,
    state: wgpu::Buffer,
    partial: wgpu::Buffer,
    status: wgpu::Buffer,
    params: wgpu::Buffer,
    readback: wgpu::Buffer,
    staging: wgpu::Buffer,
}
impl Pool {
    fn target(&self, target: Target) -> &wgpu::Buffer {
        match target {
            Target::Scalars => &self.scalars,
            Target::Column => &self.column,
            Target::Weight => &self.weight,
            Target::ColumnHi => &self.column_hi,
            Target::WeightHi => &self.weight_hi,
            Target::Children => &self.children,
            Target::State => &self.state,
        }
    }
    fn take(
        arena: &mut arena::Arena<wgpu::Device>,
        lease: &mut Lease<wgpu::Buffer>,
        footprint: &Footprint<12>,
    ) -> Self {
        let [
            scalars,
            column,
            weight,
            column_hi,
            weight_hi,
            children,
            state,
            partial,
            status,
            params,
            readback,
            staging,
        ] = footprint
            .requests
            .map(|request| arena.buffer(lease, request.label, request.bytes, request.usage));
        Self {
            scalars,
            column,
            weight,
            column_hi,
            weight_hi,
            children,
            state,
            partial,
            status,
            params,
            readback,
            staging,
        }
    }
}

impl super::VulkanBackend {
    /// Solve `system` on the GPU. Its measures go in `route`'s GPU detail
    /// when it succeeds, with its GPU time when `route` asks for timing.
    pub(crate) fn laplacian_solve(
        &self,
        system: &Hierarchy,
        budget: Budget,
        route: &mut vkraw_core::trace::Route,
    ) -> Result<Vec<f32>> {
        ensure!(
            budget.tolerance.is_finite() && budget.tolerance > 0.,
            "Laplacian tolerance must be finite and positive"
        );
        if system.rhs.is_empty() {
            return Ok(Vec::new());
        }
        let guard = self.lock_state(OWNER);
        let state: &crate::State = &guard;
        let mut frame = crate::profile::Frame::new(self, route.timing, 2);
        frame.lock_wait(guard.wait());
        let limits = &self.limits;
        let stride = (std::mem::size_of::<Params>() as u64)
            .next_multiple_of(u64::from(limits.min_uniform_buffer_offset_alignment));
        let footprint = footprint(system, stride);
        let binding_limit =
            u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        for request in &footprint.requests {
            if request.usage.contains(wgpu::BufferUsages::STORAGE) && request.bytes > binding_limit
            {
                return Err(crate::FrameError(format!(
                    "{} of {} bytes exceeds the Vulkan binding limit {binding_limit}",
                    request.label, request.bytes
                ))
                .into());
            }
        }
        let mut lease = self.open_lease(state, OWNER, footprint.bytes)?;
        let cache = if system.directional() {
            &self.laplacian_diagonal_pipelines
        } else {
            &self.laplacian_pipelines
        };
        if cache.get().is_none() {
            let pipelines = Pipelines::new(&self.device, system.directional())?;
            let _ = cache.set(pipelines);
        }
        // Device admission cannot prevent another process consuming VRAM
        // between the check and allocation. Balance both scopes on every
        // return path so auto fallback receives errors instead of a panic.
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pool = Pool::take(&mut state.borrow_mut().arena, &mut lease, &footprint);
        let execution = self.execute_laplacian(&pool, system, budget, stride, &mut frame);
        let validation = pollster::block_on(self.device.pop_error_scope());
        let allocation = pollster::block_on(self.device.pop_error_scope());
        drop(pool);
        // A failed solve may leave its download mapped or map-pending: its
        // lease is dropped rather than restored, unless the frame's data failed.
        if allocation.is_none() && validation.is_none() && crate::keeps_buffers(&execution) {
            self.restore_lease(state, lease, None);
        } else {
            drop(lease);
        }
        self.publish(state);
        if let Some(error) = allocation {
            return Err(error.into());
        }
        if let Some(error) = validation {
            return Err(error.into());
        }
        let solution = execution?;
        route.gpu = Some(frame.detail());
        Ok(solution)
    }

    fn execute_laplacian(
        &self,
        pool: &Pool,
        system: &Hierarchy,
        budget: Budget,
        stride: u64,
        frame: &mut crate::profile::Frame,
    ) -> Result<Vec<f32>> {
        let pipelines = if system.directional() {
            &self.laplacian_diagonal_pipelines
        } else {
            &self.laplacian_pipelines
        }
        .get()
        .unwrap();
        let limits = &self.limits;
        let total = system.rows();
        let n = system.rhs.len();
        let fine_groups = n.div_ceil(WORKGROUP);
        let levels = system.levels();
        let write = |buffer: &wgpu::Buffer, offset: u64, data: &[u8]| {
            if !data.is_empty() {
                self.queue.write_buffer(buffer, offset, data);
            }
        };
        let writes = uploads(system).map(|(target, offset, data)| crate::staging::Write {
            buffer: pool.target(target),
            offset,
            data,
        });
        let start = std::time::Instant::now();
        self.upload(
            &mut crate::staging::Block::new(pool.staging.clone()),
            &writes,
        )?;
        frame.uploaded(start, writes.iter().map(|write| write.data.len()).sum());
        let status = Status {
            tolerance: budget.tolerance * system.scale,
            initial: system.initial,
            seeded: u32::from(!system.start.is_empty()),
            guard: u32::from(budget.guard),
            ..Status::zeroed()
        };
        write(&pool.status, 0, bytemuck::bytes_of(&status));
        let mut grids = Vec::with_capacity(levels);
        let mut params = vec![0u8; (levels as u64 * stride) as usize];
        for k in 0..levels {
            let rows = system.offsets[k + 1] - system.offsets[k];
            let count = rows.div_ceil(WORKGROUP) as u32;
            let gx = count.min(limits.max_compute_workgroups_per_dimension);
            let gy = count.div_ceil(gx);
            ensure!(
                gy <= limits.max_compute_workgroups_per_dimension,
                "Laplacian dispatch exceeds device limit"
            );
            grids.push((gx, gy));
            let p = Params {
                base: system.offsets[k] as u32,
                n: rows as u32,
                groups_x: gx,
                partial_count: fine_groups as u32,
                total: total as u32,
                fine: n as u32,
                first_child: system.offsets.get(1).copied().unwrap_or(n) as u32,
                inverse: total as u32,
            };
            let at = (k as u64 * stride) as usize;
            params[at..at + std::mem::size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(&p));
        }
        write(&pool.params, 0, &params);
        let resources = [
            &pool.scalars,
            &pool.column,
            &pool.weight,
            &pool.children,
            &pool.state,
            &pool.partial,
            &pool.status,
        ];
        let mut entries = gpu::entries(&resources);
        if system.directional() {
            for (binding, buffer) in [(8, &pool.column_hi), (9, &pool.weight_hi)] {
                entries.push(wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                });
            }
        }
        entries.push(wgpu::BindGroupEntry {
            binding: 7,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &pool.params,
                offset: 0,
                size: Some(PARAMS_BYTES),
            }),
        });
        let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("laplacian"),
            layout: &pipelines.layout,
            entries: &entries,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("laplacian solve"),
            });
        {
            // wgpu orders and synchronizes successive dispatches in a pass.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("laplacian PCG"),
                timestamp_writes: frame.timestamps.as_ref().map(|t| t.pass(0)),
            });
            let mut dispatch = |stage: Stage, k: usize, finish: bool| {
                pass.set_pipeline(&pipelines.stages[stage as usize]);
                pass.set_bind_group(0, &bindings, &[(k as u64 * stride) as u32]);
                let (x, y) = if finish { (1, 1) } else { grids[k] };
                pass.dispatch_workgroups(x, y, 1);
            };
            let last = levels - 1;
            dispatch(Stage::Init, 0, false);
            dispatch(Stage::Residual, 0, false);
            dispatch(Stage::Initial, 0, true);
            for _ in 0..budget.max_iterations {
                if last == 0 {
                    dispatch(Stage::Seed, 0, false);
                    dispatch(Stage::Terminal, 0, false);
                    dispatch(Stage::ReduceRz, 0, false);
                } else {
                    dispatch(Stage::SeedSmooth, 0, false);
                    for k in 0..last {
                        dispatch(Stage::SmoothX, k, false);
                        if k + 1 < last {
                            dispatch(Stage::RestrictSmooth, k + 1, false);
                        } else {
                            dispatch(Stage::Restrict, k + 1, false);
                        }
                    }
                    dispatch(Stage::Terminal, last, false);
                    for k in (0..last).rev() {
                        dispatch(Stage::Prolong, k + 1, false);
                        dispatch(Stage::SmoothTmp, k, false);
                        dispatch(
                            if k == 0 {
                                Stage::SmoothXRz
                            } else {
                                Stage::SmoothX
                            },
                            k,
                            false,
                        );
                    }
                }
                for (stage, finish) in [
                    (Stage::FinishRz, true),
                    (Stage::Direction, false),
                    (Stage::MultiplyP, false),
                    (Stage::FinishPap, true),
                    (Stage::UpdateX, false),
                    (Stage::Residual, false),
                    (Stage::FinishNorm, true),
                    (Stage::Best, false),
                ] {
                    dispatch(stage, 0, finish);
                }
            }
        }
        let bytes = (n * 4) as u64;
        encoder.copy_buffer_to_buffer(
            &pool.state,
            BEST * total as u64 * 4,
            &pool.readback,
            0,
            bytes,
        );
        if let Some(timestamps) = &frame.timestamps {
            timestamps.resolve(&mut encoder, 2);
        }
        let submission = self.queue.submit([encoder.finish()]);
        let waiting = std::time::Instant::now();
        let ticks = frame.timestamps.as_ref().map(|t| t.map());
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        pool.readback
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(Duration::from_secs(60)),
        })?;
        rx.recv_timeout(Duration::from_secs(1))
            .context("Laplacian download timeout")??;
        if let (Some(rx), Some(timestamps)) = (ticks, &frame.timestamps) {
            rx.recv_timeout(Duration::from_secs(1))
                .context("Laplacian timestamp timeout")??;
            frame.profile.gpu_execution_ms = Some(timestamps.read(&self.queue).span(0, 1));
        }
        let copying = std::time::Instant::now();
        frame.profile.mapping_wait_ms += (copying - waiting).as_secs_f64() * 1000.;
        let mapped = pool.readback.slice(..bytes).get_mapped_range();
        let (out, finite) = self.host(|| super::readback::copy_plane(&mapped));
        drop(mapped);
        pool.readback.unmap();
        frame.profile.host_copy_ms += copying.elapsed().as_secs_f64() * 1000.;
        if !finite {
            return Err(crate::FrameError("nonfinite Vulkan Laplacian result".into()).into());
        }
        Ok(out)
    }
}
