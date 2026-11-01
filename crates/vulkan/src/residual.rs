//! Device-resident RI with reusable separable guided-filter scratch. A single
//! uniform arena and three filter/finish binding configurations serve every
//! guided filter.
use crate::{VulkanBackend, gpu};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use vkraw_core::image::CfaImage;

pub(crate) struct ResidualPipelines {
    layout: wgpu::BindGroupLayout,
    ri_filter: [wgpu::ComputePipeline; 4],
    finish: [wgpu::ComputePipeline; 5],
}
/// One stage's parameters: `Params` in ri_filter.wgsl and residual_finish.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    width: u32,
    height: u32,
    red_x: u32,
    red_y: u32,
    pad0: u32,
    chroma: u32,
    direction: u32,
    color: u32,
    target_green: u32,
    rx: u32,
    ry: u32,
    pad1: u32,
}
const PARAMS_BYTES: wgpu::BufferSize =
    wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64).unwrap();
/// One dispatch, reading parameter block `block` of the uniform arena.
#[derive(Clone, Copy)]
enum Stage {
    /// Pass `pass` of the guided filter.
    Filter { pass: usize, block: usize },
    /// Finish pipeline `pipeline`, writing RGB plane `output`.
    Finish {
        pipeline: usize,
        block: usize,
        output: usize,
    },
}
impl ResidualPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let bindings = [
            &[gpu::Binding::Read][..],
            &[gpu::Binding::Write; 7],
            &[gpu::Binding::Dynamic(PARAMS_BYTES)],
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
        let base = Params {
            width: size.width as u32,
            height: size.height as u32,
            red_x,
            red_y,
            rx: 5,
            ry: 5,
            ..Params::zeroed()
        };
        let mut blocks = Vec::<Params>::new();
        let mut stages = Vec::<Stage>::new();
        let mut add = |p: Params| {
            blocks.push(p);
            blocks.len() - 1
        };
        let filter = |stages: &mut Vec<Stage>, block| {
            stages.extend((0..4).map(|pass| Stage::Filter { pass, block }));
        };
        for direction in 0..2 {
            let mut p = Params {
                direction,
                rx: if direction == 0 { 5 } else { 0 },
                ry: if direction == 0 { 0 } else { 5 },
                ..base
            };
            let common = add(p);
            for color in [0, 2] {
                for target in [0, 1] {
                    p.color = color;
                    p.target_green = target;
                    filter(&mut stages, add(p));
                }
            }
            stages.push(Stage::Finish {
                pipeline: 0,
                block: common,
                output: 1,
            });
        }
        let common = add(base);
        for pipeline in [1, 2, 3] {
            stages.push(Stage::Finish {
                pipeline,
                block: common,
                output: 1,
            });
        }
        for (output, color) in [(0, 0), (2, 2)] {
            let common = add(Params {
                chroma: 1,
                color,
                ..base
            });
            filter(&mut stages, common);
            stages.push(Stage::Finish {
                pipeline: 4,
                block: common,
                output,
            });
        }
        // Dynamic offsets must be multiples of the device's alignment.
        let stride = std::mem::size_of::<Params>()
            .next_multiple_of(backend.limits.min_uniform_buffer_offset_alignment as usize);
        let mut arena = vec![0u8; blocks.len() * stride];
        for (slot, block) in arena.chunks_exact_mut(stride).zip(&blocks) {
            slot[..std::mem::size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(block));
        }
        let uniform = backend.workspace_upload(
            state,
            "RI uniform arena",
            &arena,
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
                    size: Some(PARAMS_BYTES),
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
        backend.correct_mosaic(state, &mut encoder, &mosaic, size, tail.mosaic)?;
        backend.forward_transfer(state, &mut encoder, &mosaic, size, tail.transfer);
        // Off-line estimates are read before every site has been evaluated.
        encoder.clear_buffer(&estimates, 0, Some(bytes * 4));
        for stage in stages {
            let (pipeline, bindings, name, [wx, wy], block) = match stage {
                Stage::Filter { pass, block } => (
                    &self.ri_filter[pass],
                    if pass == 3 { &evaluation } else { &filters },
                    ["moments", "fit", "models", "evaluate"][pass],
                    // Rows pass along x, columns along y.
                    if pass % 2 == 0 { [16, 4] } else { [4, 16] },
                    block,
                ),
                Stage::Finish {
                    pipeline,
                    block,
                    output,
                } => (
                    &self.finish[pipeline],
                    &finishes[output],
                    [
                        "differences",
                        "gradients_horizontal",
                        "gradients_vertical",
                        "combine_ri",
                        "chroma_finish",
                    ][pipeline],
                    [16, 16],
                    block,
                ),
            };
            let p = blocks[block];
            let stamp = backend.profile_stage_started(&mut encoder, || {
                format!(
                    "{}/ri/{}/{}/{name}",
                    if p.chroma == 0 { "green" } else { "chroma" },
                    p.direction,
                    p.color,
                )
            });
            let groups = [
                (size.width as u32).div_ceil(wx),
                (size.height as u32).div_ceil(wy),
            ];
            gpu::dispatch(
                &mut encoder,
                "RI",
                pipeline,
                bindings,
                &[(block * stride) as u32],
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
