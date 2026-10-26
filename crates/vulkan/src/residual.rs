//! Device-resident RI with reusable separable guided-filter scratch. A single
//! uniform arena and three filter/finish binding configurations serve every
//! guided filter.
use crate::{VulkanBackend, gpu};
use anyhow::Result;
use vkraw_core::image::CfaImage;

pub(crate) struct ResidualPipelines {
    layout: wgpu::BindGroupLayout,
    ri_filter: [wgpu::ComputePipeline; 4],
    finish: [wgpu::ComputePipeline; 5],
}
/// The bytes of one stage's parameters.
const UNIFORM_BYTES: wgpu::BufferSize = wgpu::BufferSize::new(48).unwrap();
#[derive(Clone, Copy)]
struct Stage {
    filter: bool,
    pipeline: usize,
    parameters: u32,
    output: usize,
}
impl ResidualPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let bindings = [
            &[gpu::Binding::Read][..],
            &[gpu::Binding::Write; 7],
            &[gpu::Binding::Dynamic(UNIFORM_BYTES)],
        ]
        .concat();
        let layout = gpu::layout(device, "RI buffers", &bindings);
        let ri_filter = gpu::pipelines(
            device,
            &layout,
            "RI filter",
            &super::shader::source(include_str!("ri_filter.wgsl")),
            [
                "moments_horizontal",
                "fit_models",
                "models_horizontal",
                "evaluate",
            ],
        );
        let source = super::shader::source(include_str!("residual_finish.wgsl"));
        let finish = gpu::pipelines(
            device,
            &layout,
            "RI finish",
            &source,
            [
                "differences",
                "gradients_horizontal",
                "gradients_vertical",
                "combine_ri",
                "chroma_finish",
            ],
        );
        Self {
            layout,
            ri_filter,
            finish,
        }
    }
    pub(crate) fn execute<D>(
        &self,
        state: &crate::State,
        backend: &VulkanBackend,
        input: &CfaImage<D>,
        bytes: u64,
        tail: super::Tail<'_>,
    ) -> Result<super::Readback> {
        let device = &backend.device;
        let size = input.size();
        let [red_x, red_y] = gpu::red_origin(input.pattern)?;
        let base = [
            size.width as u32,
            size.height as u32,
            red_x,
            red_y,
            0,
            0,
            0,
            0,
            0,
            5,
            5,
            0,
        ];
        let mut parameters = Vec::<[u32; 64]>::new();
        let mut stages = Vec::<Stage>::new();
        let mut add = |p: [u32; 12]| {
            let index = parameters.len() as u32;
            let mut padded = [0; 64];
            padded[..12].copy_from_slice(&p);
            parameters.push(padded);
            index * 256
        };
        let finish = |stages: &mut Vec<Stage>, pipeline, parameters, output| {
            stages.push(Stage {
                filter: false,
                pipeline,
                parameters,
                output,
            })
        };
        let filter = |stages: &mut Vec<Stage>, parameters| {
            for pipeline in 0..4 {
                stages.push(Stage {
                    filter: true,
                    pipeline,
                    parameters,
                    output: 0,
                });
            }
        };
        for direction in 0..2 {
            let mut p = base;
            p[6] = direction;
            p[9] = if direction == 0 { 5 } else { 0 };
            p[10] = if direction == 0 { 0 } else { 5 };
            let common = add(p);
            for color in [0, 2] {
                for target in [0, 1] {
                    p[7] = color;
                    p[8] = target;
                    filter(&mut stages, add(p));
                }
            }
            finish(&mut stages, 0, common, 1);
        }
        let common = add(base);
        for pipeline in [1, 2, 3] {
            finish(&mut stages, pipeline, common, 1);
        }
        for (output, color) in [(0, 0), (2, 2)] {
            let mut p = base;
            p[5] = 1;
            p[7] = color;
            let common = add(p);
            filter(&mut stages, common);
            finish(&mut stages, 4, common, output);
        }
        let uniform = backend.workspace_upload(
            state,
            "RI uniform arena",
            bytemuck::cast_slice(&parameters),
            wgpu::BufferUsages::UNIFORM,
        );
        let mosaic = backend.workspace_upload(
            state,
            "RI Bayer",
            bytemuck::cast_slice(input.samples()),
            wgpu::BufferUsages::STORAGE,
        );
        let buffer = |label, length| {
            backend.workspace_buffer(
                state,
                label,
                length,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            )
        };
        let state_buffer = buffer("RI state", bytes * 2);
        let estimates = buffer("RI estimates", bytes * 4);
        // The filter's row2/row3 bindings are unused by RI's four moments.
        let scratch: [wgpu::Buffer; 6] = std::array::from_fn(|i| {
            buffer(
                "RI reusable scratch",
                if i == 2 || i == 3 { 16 } else { bytes * 4 },
            )
        });
        let ri_differences = buffer("RI persistent differences", bytes * 4);
        let rgb: [wgpu::Buffer; 3] = std::array::from_fn(|_| buffer("RI RGB", bytes));
        let group = |buffers: [&wgpu::Buffer; 8]| {
            let mut entries = gpu::entries(&buffers);
            entries.push(wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform,
                    offset: 0,
                    size: Some(UNIFORM_BYTES),
                }),
            });
            backend.workspace_group(
                state,
                &wgpu::BindGroupDescriptor {
                    label: Some("RI frame"),
                    layout: &self.layout,
                    entries: &entries,
                },
            )
        };
        let filters = group([
            &mosaic,
            &state_buffer,
            &scratch[0],
            &scratch[1],
            &scratch[2],
            &scratch[3],
            &scratch[4],
            &scratch[5],
        ]);
        let evaluation = group([
            &mosaic,
            &state_buffer,
            &scratch[0],
            &scratch[1],
            &scratch[2],
            &scratch[3],
            &estimates,
            &scratch[5],
        ]);
        // Finishes leave bindings 5 and 6 unused; the placeholders fill them.
        let finishes: Vec<_> = rgb
            .iter()
            .map(|out| {
                group([
                    &mosaic,
                    &state_buffer,
                    &estimates,
                    &ri_differences,
                    &scratch[4],
                    &scratch[2],
                    &scratch[3],
                    out,
                ])
            })
            .collect();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("RI stages"),
        });
        backend.begin_profiled_encoder(&mut encoder);
        backend.forward_transfer(state, &mut encoder, &mosaic, size, tail.transfer);
        // Off-line estimates are read before every site has been evaluated.
        encoder.clear_buffer(&estimates, 0, Some(bytes * 4));
        for stage in stages {
            let p = parameters[stage.parameters as usize / 256];
            let stamp = backend.profile_stage_started(&mut encoder, || {
                let names = if stage.filter {
                    &["moments", "fit", "models", "evaluate"][..]
                } else {
                    &[
                        "differences",
                        "gradients_horizontal",
                        "gradients_vertical",
                        "combine_ri",
                        "chroma_finish",
                    ][..]
                };
                format!(
                    "{}/ri/{}/{}/{}",
                    if p[5] == 0 { "green" } else { "chroma" },
                    p[6],
                    p[7],
                    names[stage.pipeline]
                )
            });
            let (pipeline, bindings) = if stage.filter {
                (
                    &self.ri_filter[stage.pipeline],
                    if stage.pipeline == 3 {
                        &evaluation
                    } else {
                        &filters
                    },
                )
            } else {
                (&self.finish[stage.pipeline], &finishes[stage.output])
            };
            let (wx, wy) = if stage.filter {
                match stage.pipeline {
                    0 | 2 => (16, 4),
                    1 | 3 => (4, 16),
                    _ => (16, 16),
                }
            } else {
                (16, 16)
            };
            let groups = [
                (size.width as u32).div_ceil(wx),
                (size.height as u32).div_ceil(wy),
            ];
            gpu::dispatch(
                &mut encoder,
                "RI",
                pipeline,
                bindings,
                &[stage.parameters],
                groups,
            );
            backend.profile_stage_finished(&mut encoder, stamp);
        }
        backend.read_rgb(
            state,
            encoder,
            [&rgb[0], &rgb[1], &rgb[2]],
            size,
            bytes,
            tail,
        )
    }
}
