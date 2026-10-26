//! Vulkan executes the core's prepared Laplacian hierarchy unchanged: its
//! structure-of-arrays vectors upload as they are. All capped PCG steps are
//! one compute pass in one submission; convergence flags and reductions stay
//! on the GPU, avoiding a queue fence/readback on each iteration. Buffers are
//! pooled across solves and counted as retained device storage.
//!
//! Directional (X-Trans) hierarchies add four diagonal neighbor slots: a
//! second pipeline set reads them from two more bindings. Structured (Bayer)
//! solves keep the original shader and bindings unchanged.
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
    stages: Vec<wgpu::ComputePipeline>,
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
        let entries: Vec<_> = (0..if diagonal { 10 } else { 8 })
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 7 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: !(4..8).contains(&binding),
                        }
                    },
                    has_dynamic_offset: binding == 7,
                    min_binding_size: (binding == 7)
                        .then(|| wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64))
                        .flatten(),
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("laplacian"),
            entries: &entries,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("laplacian"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("laplacian multigrid PCG"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let stages = NAMES
            .iter()
            .map(|name| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&pl),
                    module: &shader,
                    entry_point: Some(name),
                    // Every lane stores its reduction slot before the first
                    // barrier. Skip native zero initialisation that some
                    // MoltenVK versions cannot translate (`gl_WorkGroupSize`).
                    compilation_options: wgpu::PipelineCompilationOptions {
                        zero_initialize_workgroup_memory: false,
                        ..Default::default()
                    },
                    cache: None,
                })
            })
            .collect();
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("laplacian shader validation: {error}");
        }
        Ok(Self { layout, stages })
    }
}

/// Byte sizes of every device buffer one solve needs.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Sizes {
    scalars: u64,
    column: u64,
    weight: u64,
    /// Diagonal slots; one placeholder vec4 for structured systems.
    column_hi: u64,
    weight_hi: u64,
    children: u64,
    state: u64,
    partial: u64,
    params: u64,
    readback: u64,
}
impl Sizes {
    fn new(system: &Hierarchy, params_stride: u64) -> Self {
        let rows = system.rows() as u64;
        let n = system.rhs.len() as u64;
        // Zero-length bindings are invalid; keep one placeholder element.
        let at_least = |bytes: u64, unit: u64| bytes.max(unit);
        Self {
            scalars: (rows + system.inverse.len() as u64) * 4,
            column: rows * 16,
            weight: rows * 16,
            column_hi: at_least(system.column_hi.len() as u64 * 16, 16),
            weight_hi: at_least(system.weight_hi.len() as u64 * 16, 16),
            children: at_least(system.children.len() as u64 * 16, 16),
            state: FIELDS * rows * 4,
            partial: n.div_ceil(WORKGROUP as u64) * 4,
            params: system.levels() as u64 * params_stride,
            readback: n * 4,
        }
    }
    fn total(self) -> u64 {
        self.scalars
            + self.column
            + self.weight
            + self.column_hi
            + self.weight_hi
            + self.children
            + self.state
            + self.partial
            + self.params
            + self.readback
            + std::mem::size_of::<Status>() as u64
    }
    fn fits(self, other: Self) -> bool {
        self.scalars <= other.scalars
            && self.column <= other.column
            && self.weight <= other.weight
            && self.column_hi <= other.column_hi
            && self.weight_hi <= other.weight_hi
            && self.children <= other.children
            && self.state <= other.state
            && self.partial <= other.partial
            && self.params <= other.params
            && self.readback <= other.readback
    }
}
/// Reused solve storage; replaced whenever a larger solve arrives.
pub(crate) struct Pool {
    sizes: Sizes,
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
}
impl Pool {
    pub fn bytes(&self) -> usize {
        self.sizes.total() as usize
    }
    fn new(device: &wgpu::Device, sizes: Sizes) -> Self {
        use wgpu::BufferUsages as U;
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let input = U::STORAGE | U::COPY_DST;
        Self {
            sizes,
            scalars: buffer("laplacian diagonal/inverse", sizes.scalars, input),
            column: buffer("laplacian columns", sizes.column, input),
            weight: buffer("laplacian weights", sizes.weight, input),
            column_hi: buffer("laplacian diagonal columns", sizes.column_hi, input),
            weight_hi: buffer("laplacian diagonal weights", sizes.weight_hi, input),
            children: buffer("laplacian children", sizes.children, input),
            state: buffer("laplacian state", sizes.state, input | U::COPY_SRC),
            partial: buffer("laplacian reductions", sizes.partial, U::STORAGE),
            status: buffer(
                "laplacian convergence",
                std::mem::size_of::<Status>() as u64,
                input,
            ),
            params: buffer("laplacian levels", sizes.params, U::UNIFORM | U::COPY_DST),
            readback: buffer(
                "laplacian download",
                sizes.readback,
                U::COPY_DST | U::MAP_READ,
            ),
        }
    }
}

impl super::VulkanBackend {
    pub(crate) fn laplacian_solve(&self, system: &Hierarchy, budget: Budget) -> Result<Vec<f32>> {
        ensure!(
            budget.tolerance.is_finite() && budget.tolerance > 0.,
            "Laplacian tolerance must be finite and positive"
        );
        if system.rhs.is_empty() {
            return Ok(Vec::new());
        }
        let guard = self.lock_state();
        let state: &crate::State = &guard;
        let limits = self.device.limits();
        let stride = (std::mem::size_of::<Params>() as u64)
            .next_multiple_of(u64::from(limits.min_uniform_buffer_offset_alignment));
        let sizes = Sizes::new(system, stride);
        let binding_limit =
            u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        for allocation in [
            sizes.scalars,
            sizes.column,
            sizes.weight,
            sizes.column_hi,
            sizes.weight_hi,
            sizes.state,
        ] {
            if allocation > binding_limit {
                return Err(super::memory::AdmissionError(
                    allocation as usize,
                    binding_limit as usize,
                )
                .into());
            }
        }
        // Keep a retained demosaic workspace unless this solve needs its
        // storage: the frame's demosaic follows and would rebuild it.
        let (retained, bytes) = {
            let held = state.borrow();
            let reusable = held.laplacian.as_ref().filter(|p| sizes.fits(p.sizes));
            let bytes = reusable.map_or(sizes.total(), |p| p.sizes.total()) as usize;
            (held.retained(), bytes)
        };
        let limit = self
            .memory_limit
            .unwrap_or_else(|| self.memory.limit(self.memory_policy, retained, true));
        self.make_room(state, super::Retained::Laplacian, bytes, limit);
        // The pool leaves the device state while it is used.
        let mut pool = state.borrow_mut().laplacian.take();
        if bytes > limit {
            return Err(super::memory::AdmissionError(bytes, limit).into());
        }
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
        if !pool.as_ref().is_some_and(|p| sizes.fits(p.sizes)) {
            // Release the smaller pool before allocating its replacement.
            drop(pool.take());
            pool = Some(Pool::new(&self.device, sizes));
        }
        let execution = self.execute_laplacian(pool.as_ref().unwrap(), system, budget, stride);
        let validation = pollster::block_on(self.device.pop_error_scope());
        let allocation = pollster::block_on(self.device.pop_error_scope());
        if allocation.is_some() || validation.is_some() {
            pool = None;
        }
        state.borrow_mut().laplacian = pool;
        self.publish(state);
        if let Some(error) = allocation {
            return Err(error.into());
        }
        if let Some(error) = validation {
            return Err(error.into());
        }
        execution
    }

    fn execute_laplacian(
        &self,
        pool: &Pool,
        system: &Hierarchy,
        budget: Budget,
        stride: u64,
    ) -> Result<Vec<f32>> {
        let pipelines = if system.directional() {
            &self.laplacian_diagonal_pipelines
        } else {
            &self.laplacian_pipelines
        }
        .get()
        .unwrap();
        let limits = self.device.limits();
        let total = system.rows();
        let n = system.rhs.len();
        let fine_groups = n.div_ceil(WORKGROUP);
        let levels = system.levels();
        let write = |buffer: &wgpu::Buffer, offset: u64, data: &[u8]| {
            if !data.is_empty() {
                self.queue.write_buffer(buffer, offset, data);
            }
        };
        write(&pool.scalars, 0, bytemuck::cast_slice(&system.diagonal));
        write(
            &pool.scalars,
            total as u64 * 4,
            bytemuck::cast_slice(&system.inverse),
        );
        write(&pool.column, 0, bytemuck::cast_slice(&system.column));
        write(&pool.weight, 0, bytemuck::cast_slice(&system.weight));
        write(&pool.column_hi, 0, bytemuck::cast_slice(&system.column_hi));
        write(&pool.weight_hi, 0, bytemuck::cast_slice(&system.weight_hi));
        write(&pool.children, 0, bytemuck::cast_slice(&system.children));
        // The right-hand side is uploaded, and x when the system has a per-row
        // start; `init` seeds x (unless uploaded), best and p.
        write(&pool.state, 0, bytemuck::cast_slice(&system.rhs));
        write(
            &pool.state,
            total as u64 * 4,
            bytemuck::cast_slice(&system.start),
        );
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
        let mut entries: Vec<_> = resources
            .iter()
            .enumerate()
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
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
                size: wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64),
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
                timestamp_writes: None,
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
        let submission = self.queue.submit([encoder.finish()]);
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
        let mapped = pool.readback.slice(..bytes).get_mapped_range();
        let out = super::readback::copy_plane(&mapped);
        drop(mapped);
        pool.readback.unmap();
        ensure!(
            out.iter().all(|v| v.is_finite()),
            "nonfinite Vulkan Laplacian result"
        );
        Ok(out)
    }
}
