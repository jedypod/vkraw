//! Extended ARI chroma, appended to the green command stream. All frame
//! intermediates reuse green scratch; no host image transfers between stages.
use crate::{
    VulkanBackend,
    ari::{group, layout, stage_layout},
};
use wgpu::{BindGroupLayout, Buffer, CommandEncoder, ComputePipeline, Device};

pub(crate) struct ChromaPipelines {
    layouts: [BindGroupLayout; 5],
    filter: [ComputePipeline; 2],
    evaluate: [ComputePipeline; 2],
    reduce_fit: ComputePipeline,
    finish: [ComputePipeline; 6],
    output: ComputePipeline,
}
pub(crate) struct Frame<'a> {
    pub raw: &'a Buffer,
    pub green: &'a Buffer,
    pub base: &'a Buffer,
    pub state: &'a Buffer,
    pub estimates: &'a Buffer,
    pub scratch: &'a [Buffer; 8],
    pub rows: &'a Buffer,
    pub laps: &'a Buffer,
    pub accumulation: &'a Buffer,
    pub red: &'a Buffer,
    pub blue: &'a Buffer,
}
impl ChromaPipelines {
    pub fn new(device: &Device, precision: crate::GpuPrecision) -> Self {
        let layouts = [
            stage_layout(device, &[true, true, false, false, false, false, false]),
            layout(device, 8),
            layout(device, 8),
            layout(device, 4),
            stage_layout(device, &[true, true, true, true, false, false, false]),
        ];
        let source = |body: &str| {
            super::precision::shader(
                &format!(
                    "{}\n{}\n{}\n{body}",
                    include_str!("ari2_shared.wgsl"),
                    if precision != crate::GpuPrecision::Float64 {
                        include_str!("paired.wgsl")
                    } else {
                        ""
                    },
                    if precision != crate::GpuPrecision::Float64 {
                        include_str!("statistics_float32.wgsl")
                    } else {
                        ""
                    }
                ),
                precision,
            )
        };
        let filter = super::mlri::pipelines(
            device,
            &layouts[0],
            &source(if precision == crate::GpuPrecision::Float64 {
                include_str!("ari2_fit.wgsl")
            } else {
                include_str!("ari2_fit_float32.wgsl")
            }),
            ["moments", "cache"],
        );
        let evaluate = super::mlri::pipelines(
            device,
            &layouts[1],
            &source(include_str!("ari2_evaluate.wgsl")),
            ["models", "evaluate"],
        );
        let [reduce_fit] = super::mlri::pipelines(
            device,
            &layouts[4],
            &source(if precision == crate::GpuPrecision::Float64 {
                include_str!("ari2_reduce_fit.wgsl")
            } else {
                include_str!("ari2_reduce_fit_float32.wgsl")
            }),
            ["fit"],
        );
        let finish = super::mlri::pipelines(
            device,
            &layouts[2],
            &source(include_str!("ari2_finish.wgsl")),
            [
                "initialize",
                "errors",
                "criterion_horizontal",
                "select_and_refine",
                "accumulate",
                "blend",
            ],
        );
        let [output] = super::mlri::pipelines(
            device,
            &layouts[3],
            &source(include_str!("ari2_output.wgsl")),
            ["output"],
        );
        Self {
            layouts,
            filter,
            evaluate,
            reduce_fit,
            finish,
            output,
        }
    }
    pub fn encode(
        &self,
        backend: &VulkanBackend,
        encoder: &mut CommandEncoder,
        frame: Frame<'_>,
        base: [u32; 12],
    ) {
        let allocating = backend.profile_allocation_started();
        let mut parameters = Vec::<[u32; 64]>::new();
        let mut add = |p: [u32; 12]| {
            let offset = parameters.len() as u32 * 256;
            let mut padded = [0; 64];
            padded[..12].copy_from_slice(&p);
            parameters.push(padded);
            offset
        };
        // kind: 0 fit, 1 evaluate, 2 iterative finish, 3 init/accumulate/blend,
        // 4 export. Separate layouts keep each stage below eight bindings.
        let mut stages = Vec::<(usize, usize, u32)>::new();
        let mut last = 0;
        for chroma in [2, 3] {
            for lap in 0..2 {
                for direction in 0..2 {
                    let mut p = base;
                    p[5] = chroma;
                    p[6] = direction;
                    p[11] = lap;
                    let common = add(p);
                    stages.push((3, 0, common));
                    for k in 0..2 {
                        let (a, b) = if lap == 0 { (2 + k, 2 + k) } else { (2 + k, k) };
                        (p[9], p[10]) = if direction == 0 { (a, b) } else { (b, a) };
                        let iteration = add(p);
                        if lap == 1 {
                            stages.push((0, 1, iteration));
                        }
                        for color in [0, 2] {
                            let mut fit = p;
                            fit[7] = color;
                            let offset = add(fit);
                            stages.push((0, 0, offset));
                            stages.push((5, 0, offset));
                        }
                        stages.push((1, 0, iteration));
                        stages.push((1, 1, iteration));
                        for pipeline in [1, 2, 3] {
                            stages.push((2, pipeline, common));
                        }
                    }
                    stages.push((3, 4, common));
                }
            }
            let mut p = base;
            p[5] = chroma;
            last = add(p);
            stages.push((3, 5, last));
        }
        stages.push((4, 0, last));
        let uniform = backend.workspace_upload(
            "ARI2 uniform arena",
            bytemuck::cast_slice(&parameters),
            wgpu::BufferUsages::UNIFORM,
        );
        let filter = group(
            backend,
            &self.layouts[0],
            &uniform,
            &[
                frame.green,
                frame.state,
                frame.laps,
                &frame.scratch[3],
                &frame.scratch[4],
                frame.estimates,
                frame.rows,
            ],
        );
        let fit = group(
            backend,
            &self.layouts[4],
            &uniform,
            &[
                &frame.scratch[3],
                &frame.scratch[4],
                frame.estimates,
                frame.rows,
                &frame.scratch[0],
                &frame.scratch[1],
                &frame.scratch[2],
            ],
        );
        let evaluation = group(
            backend,
            &self.layouts[1],
            &uniform,
            &[
                frame.green,
                &frame.scratch[0],
                &frame.scratch[1],
                &frame.scratch[2],
                frame.estimates,
                &frame.scratch[3],
                &frame.scratch[4],
                frame.rows,
            ],
        );
        let finishes = [
            group(
                backend,
                &self.layouts[2],
                &uniform,
                &[
                    frame.raw,
                    frame.green,
                    frame.base,
                    frame.state,
                    frame.estimates,
                    &frame.scratch[3],
                    &frame.scratch[4],
                    &frame.scratch[5],
                ],
            ),
            group(
                backend,
                &self.layouts[2],
                &uniform,
                &[
                    frame.raw,
                    frame.green,
                    frame.base,
                    frame.state,
                    frame.estimates,
                    &frame.scratch[5],
                    frame.accumulation,
                    &frame.scratch[6],
                ],
            ),
        ];
        let output = group(
            backend,
            &self.layouts[3],
            &uniform,
            &[frame.base, frame.raw, frame.red, frame.blue],
        );
        backend.record_profile_allocation(allocating);
        let mut iteration = 0;
        for (kind, pipeline, offset) in stages {
            let p = parameters[offset as usize / 256];
            if kind == 0 || kind == 5 {
                iteration = p[9].min(p[10]) - if p[11] == 0 { 2 } else { 0 };
            }
            let stamp = backend.profile_stage_started(encoder, || {
                let name = match kind {
                    0 => ["moments", "laplacians"][pipeline],
                    5 => "fit",
                    1 => ["models", "evaluate"][pipeline],
                    4 => "output",
                    _ => [
                        "initialize",
                        "errors",
                        "criterion_horizontal",
                        "select_refine",
                        "accumulate",
                        "blend",
                    ][pipeline],
                };
                format!(
                    "{}/{}/{}/k{iteration}/rb/{name}",
                    if p[5] == 2 { "diagonal" } else { "cardinal" },
                    if p[11] == 0 { "ri" } else { "mlri" },
                    p[6]
                )
            });
            let (shader, bindings) = match kind {
                0 => (&self.filter[pipeline], &filter),
                1 => (&self.evaluate[pipeline], &evaluation),
                5 => (&self.reduce_fit, &fit),
                2 => (&self.finish[pipeline], &finishes[0]),
                3 => (&self.finish[pipeline], &finishes[1]),
                _ => (&self.output, &output),
            };
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ARI2 chroma"),
                timestamp_writes: None,
            });
            pass.set_pipeline(shader);
            pass.set_bind_group(0, bindings, &[offset]);
            let extra = if (kind == 0 && pipeline == 0) || (kind == 1 && pipeline == 0) {
                6
            } else {
                0
            };
            pass.dispatch_workgroups(
                (base[0] + extra).div_ceil(16),
                (base[1] + extra).div_ceil(16),
                1,
            );
            drop(pass);
            backend.profile_stage_finished(encoder, stamp);
        }
    }
}
