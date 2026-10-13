//! Vulkan executes the CPU-prepared compact hierarchy, not a padded RGB image.
//! All capped PCG steps are one submission. Convergence flags and reductions
//! stay on GPU, avoiding a queue fence/readback on each iteration.
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use std::time::Duration;
use vkdemosaic_core::highlight::minrest::{Settings, solver::System};
use wgpu::util::DeviceExt;
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Row {
    d: f32,
    col: [i32; 4],
    w: [f32; 4],
    parent: i32,
    children: [i32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct State {
    rhs: f32,
    x: f32,
    r: f32,
    p: f32,
    ap: f32,
    best: f32,
    mgx: f32,
    mgrhs: f32,
    tmp: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    base: u32,
    n: u32,
    groups_x: u32,
    partial_count: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Status {
    best_norm: f32,
    rho: f32,
    alpha: f32,
    beta: f32,
    tolerance: f32,
    done: u32,
    improved: u32,
    iterations: u32,
}
pub(crate) struct Pipelines {
    layout: wgpu::BindGroupLayout,
    stages: Vec<wgpu::ComputePipeline>,
}
#[derive(Clone, Copy)]
enum Stage {
    Residual,
    Seed,
    SmoothTmp,
    SmoothX,
    Restrict,
    Terminal,
    Prolong,
    Direction,
    MultiplyP,
    UpdateX,
    Best,
    Result,
    ReduceNorm,
    ReduceRz,
    ReducePap,
    Initial,
    FinishRz,
    FinishPap,
    FinishNorm,
}
const NAMES: [&str; 19] = [
    "residual",
    "seed",
    "smooth_tmp",
    "smooth_x",
    "restrict_rhs",
    "terminal",
    "prolong",
    "direction",
    "multiply_p",
    "update_x",
    "best",
    "result",
    "reduce_norm",
    "reduce_rz",
    "reduce_pap",
    "initial",
    "finish_rz",
    "finish_pap",
    "finish_norm",
];
impl Pipelines {
    fn new(device: &wgpu::Device) -> Result<Self> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let entries: Vec<_> = (0..7)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 5 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: binding == 0 || binding == 4,
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("minrest"),
            entries: &entries,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("minrest"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("minrest scalar PCG"),
            source: wgpu::ShaderSource::Wgsl(include_str!("minrest.wgsl").into()),
        });
        let stages = NAMES
            .iter()
            .map(|name| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&pl),
                    module: &shader,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("minrest shader validation: {error}");
        }
        Ok(Self { layout, stages })
    }
}
impl super::VulkanBackend {
    pub(crate) fn minrest_solve(&self, system: &System, settings: Settings) -> Result<Vec<f32>> {
        settings.validate()?;
        if system.rhs.is_empty() {
            return Ok(Vec::new());
        }
        let _serial = self
            .serial
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let total: usize = system.levels.iter().map(|l| l.rows.len()).sum();
        let n = system.rhs.len();
        let groups = n.div_ceil(256);
        // Do not compete with a retained demosaic workspace for the preceding RAW
        // stage. Its admission is separate; minrest buffers are scoped to this call.
        self.discard_workspace();
        let limits = self.device.limits();
        let terminal = system.levels.last().unwrap().inverse.len();
        let bytes = total * (std::mem::size_of::<Row>() + std::mem::size_of::<State>())
            + n * 8
            + groups * 4
            + terminal * 4
            + system.levels.len() * 16
            + std::mem::size_of::<Status>();
        let limit = self
            .memory_limit
            .unwrap_or_else(|| self.memory.limit(self.memory_policy, 0, true));
        if bytes > limit {
            return Err(super::memory::AdmissionError(bytes, limit).into());
        }
        for allocation in [
            total * std::mem::size_of::<Row>(),
            total * std::mem::size_of::<State>(),
            n * 4,
        ] {
            let binding_limit = (limits.max_storage_buffer_binding_size as u64)
                .min(limits.max_buffer_size) as usize;
            if allocation > binding_limit {
                return Err(super::memory::AdmissionError(allocation, binding_limit).into());
            }
        }
        if self.minrest.get().is_none() {
            let pipeline = Pipelines::new(&self.device)?;
            let _ = self.minrest.set(pipeline);
        }
        // Device admission cannot prevent another process consuming VRAM
        // between the check and allocation. Balance both scopes on every
        // return path so auto fallback receives errors instead of a panic.
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let execution = (|| -> Result<Vec<f32>> {
            let pipelines = self.minrest.get().unwrap();
            let mut rows = Vec::with_capacity(total);
            let mut states = vec![State::zeroed(); total];
            let mut bases = Vec::new();
            let mut base = 0usize;
            for level in &system.levels {
                bases.push(base);
                base += level.rows.len();
            }
            for (k, level) in system.levels.iter().enumerate() {
                let base = bases[k];
                for (i, row) in level.rows.iter().enumerate() {
                    rows.push(Row {
                        d: row.diagonal as f32,
                        col: row.column.map(|j| if j < 0 { -1 } else { j + base as i32 }),
                        w: row.weight.map(|v| v as f32),
                        parent: level
                            .parent
                            .get(i)
                            .map_or(-1, |&j| (bases[k + 1] + j) as i32),
                        children: level.children.get(i).map_or([-1; 4], |v| {
                            v.map(|j| if j < 0 { -1 } else { j + bases[k - 1] as i32 })
                        }),
                    });
                }
            }
            for (i, &rhs) in system.rhs.iter().enumerate() {
                states[i].rhs = rhs as f32;
                states[i].x = system.mean as f32;
                states[i].best = system.mean as f32;
            }
            let upload = |label, contents: &[u8], usage| {
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(label),
                        contents,
                        usage,
                    })
            };
            let row_buffer = upload(
                "minrest rows",
                bytemuck::cast_slice(&rows),
                wgpu::BufferUsages::STORAGE,
            );
            let state_buffer = upload(
                "minrest state",
                bytemuck::cast_slice(&states),
                wgpu::BufferUsages::STORAGE,
            );
            drop(rows);
            drop(states);
            let partial = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("minrest reductions"),
                size: (groups * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let convergence = Status {
                tolerance: settings.tolerance as f32 * system.scale as f32,
                ..Status::zeroed()
            };
            let status = upload(
                "minrest convergence",
                bytemuck::bytes_of(&convergence),
                wgpu::BufferUsages::STORAGE,
            );
            let inv: Vec<f32> = system
                .levels
                .last()
                .unwrap()
                .inverse
                .iter()
                .map(|v| *v as f32)
                .collect();
            let inverse = upload(
                "minrest coarse inverse",
                bytemuck::cast_slice(&inv),
                wgpu::BufferUsages::STORAGE,
            );
            let output = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("minrest ratios"),
                size: (n * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let mut bindings = Vec::new();
            let mut grids = Vec::new();
            for (k, level) in system.levels.iter().enumerate() {
                let count = level.rows.len().div_ceil(256) as u32;
                let gx = count.min(limits.max_compute_workgroups_per_dimension);
                let gy = count.div_ceil(gx);
                ensure!(
                    gy <= limits.max_compute_workgroups_per_dimension,
                    "minrest dispatch exceeds device limit"
                );
                grids.push((gx, gy));
                let params = Params {
                    base: bases[k] as u32,
                    n: level.rows.len() as u32,
                    groups_x: gx,
                    partial_count: groups as u32,
                };
                let uniform = upload(
                    "minrest level",
                    bytemuck::bytes_of(&params),
                    wgpu::BufferUsages::UNIFORM,
                );
                let entries: Vec<_> = [
                    &row_buffer,
                    &state_buffer,
                    &partial,
                    &status,
                    &inverse,
                    &uniform,
                    &output,
                ]
                .iter()
                .enumerate()
                .map(|(binding, b)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
                bindings.push(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("minrest level"),
                    layout: &pipelines.layout,
                    entries: &entries,
                }));
            }
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("minrest field"),
                });
            let dispatch =
                |encoder: &mut wgpu::CommandEncoder, stage: Stage, k: usize, finish: bool| {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(NAMES[stage as usize]),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&pipelines.stages[stage as usize]);
                    pass.set_bind_group(0, &bindings[k], &[]);
                    let (x, y) = if finish { (1, 1) } else { grids[k] };
                    pass.dispatch_workgroups(x, y, 1);
                };
            dispatch(&mut encoder, Stage::Residual, 0, false);
            dispatch(&mut encoder, Stage::ReduceNorm, 0, false);
            dispatch(&mut encoder, Stage::Initial, 0, true);
            for _ in 0..settings.max_iterations {
                dispatch(&mut encoder, Stage::Seed, 0, false);
                for k in 0..system.levels.len() - 1 {
                    dispatch(&mut encoder, Stage::SmoothTmp, k, false);
                    dispatch(&mut encoder, Stage::SmoothX, k, false);
                    dispatch(&mut encoder, Stage::Restrict, k + 1, false);
                }
                dispatch(
                    &mut encoder,
                    Stage::Terminal,
                    system.levels.len() - 1,
                    false,
                );
                for k in (0..system.levels.len() - 1).rev() {
                    dispatch(&mut encoder, Stage::Prolong, k, false);
                    dispatch(&mut encoder, Stage::SmoothTmp, k, false);
                    dispatch(&mut encoder, Stage::SmoothX, k, false);
                }
                for (stage, finish) in [
                    (Stage::ReduceRz, false),
                    (Stage::FinishRz, true),
                    (Stage::Direction, false),
                    (Stage::MultiplyP, false),
                    (Stage::ReducePap, false),
                    (Stage::FinishPap, true),
                    (Stage::UpdateX, false),
                    (Stage::Residual, false),
                    (Stage::ReduceNorm, false),
                    (Stage::FinishNorm, true),
                    (Stage::Best, false),
                ] {
                    dispatch(&mut encoder, stage, 0, finish);
                }
            }
            dispatch(&mut encoder, Stage::Result, 0, false);
            let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("minrest download"),
                size: (n * 4) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, (n * 4) as u64);
            let submission = self.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(Duration::from_secs(60)),
            })?;
            rx.recv_timeout(Duration::from_secs(1))
                .context("minrest download timeout")??;
            let mapped = readback.slice(..).get_mapped_range();
            let out = super::readback::copy_plane(&mapped);
            drop(mapped);
            readback.unmap();
            ensure!(
                out.iter().all(|v| v.is_finite()),
                "nonfinite Vulkan minrest result"
            );
            Ok(out)
        })();
        let validation = pollster::block_on(self.device.pop_error_scope());
        let allocation = pollster::block_on(self.device.pop_error_scope());
        if let Some(error) = allocation {
            return Err(error.into());
        }
        if let Some(error) = validation {
            return Err(error.into());
        }
        execution
    }
}
