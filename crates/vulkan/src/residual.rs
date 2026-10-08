//! Device-resident RI and ARI with reusable separable guided-filter scratch.
//! A single uniform arena and three filter/finish binding configurations avoid
//! allocating resources for each of ARI's 176 iterative guided filters.
use crate::VulkanBackend;
use anyhow::Result;
use std::num::NonZeroU64;
use std::sync::OnceLock;
use vkdemosaic_core::image::{BayerImage, Interpolation, RgbImage};

pub(crate) struct ResidualPipelines {
    precision: crate::GpuPrecision,
    green: OnceLock<super::ari::GreenFilters>,
    chroma: OnceLock<super::ari2::ChromaPipelines>,
    layout: wgpu::BindGroupLayout,
    filter: [wgpu::ComputePipeline; 5],
    ri_filter: [wgpu::ComputePipeline; 4],
    finish: [wgpu::ComputePipeline; 12],
    finish_full: Option<[wgpu::ComputePipeline; 12]>,
}
#[derive(Clone, Copy)]
struct Stage {
    paired: bool,
    filter: bool,
    pipeline: usize,
    parameters: u32,
    output: usize,
}
impl ResidualPipelines {
    pub(crate) fn new(device: &wgpu::Device, precision: crate::GpuPrecision) -> Self {
        let entries: Vec<_> = (0..=8)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 8 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: binding == 0,
                        }
                    },
                    has_dynamic_offset: binding == 8,
                    min_binding_size: if binding == 8 {
                        NonZeroU64::new(48)
                    } else {
                        None
                    },
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("RI/ARI buffers"),
            entries: &entries,
        });
        let filter = super::mlri::pipelines(
            device,
            &layout,
            &super::precision::shader(
                if precision == crate::GpuPrecision::Float64 {
                    include_str!("residual_filter.wgsl")
                } else {
                    include_str!("residual_filter_float32.wgsl")
                },
                precision,
            ),
            [
                "moments_horizontal",
                "fit_models",
                "models_horizontal",
                "evaluate",
                "cache_laplacians",
            ],
        );
        let ri_filter = super::mlri::pipelines(
            device,
            &layout,
            &super::precision::shader(
                if precision == crate::GpuPrecision::Float64 {
                    include_str!("ri_filter.wgsl")
                } else {
                    include_str!("ri_filter_float32.wgsl")
                },
                precision,
            ),
            [
                "moments_horizontal",
                "fit_models",
                "models_horizontal",
                "evaluate",
            ],
        );
        let source = super::precision::shader(include_str!("residual_finish.wgsl"), precision);
        let finish = super::mlri::pipelines(
            device,
            &layout,
            &source,
            [
                "initialize",
                "errors",
                "criterion_horizontal",
                "select_and_refine",
                "accumulate",
                "combine_ari",
                "differences",
                "gradients_horizontal",
                "gradients_vertical",
                "combine_ri",
                "chroma_horizontal",
                "chroma_finish",
            ],
        );
        let finish_full = (precision == crate::GpuPrecision::Half).then(|| {
            super::mlri::pipelines(
                device,
                &layout,
                &super::precision::shader(
                    include_str!("residual_finish.wgsl"),
                    crate::GpuPrecision::Float32,
                ),
                [
                    "initialize",
                    "errors",
                    "criterion_horizontal",
                    "select_and_refine",
                    "accumulate",
                    "combine_ari",
                    "differences",
                    "gradients_horizontal",
                    "gradients_vertical",
                    "combine_ri",
                    "chroma_horizontal",
                    "chroma_finish",
                ],
            )
        });
        Self {
            precision,
            green: OnceLock::new(),
            chroma: OnceLock::new(),
            layout,
            filter,
            ri_filter,
            finish,
            finish_full,
        }
    }
    pub(crate) fn execute<D>(
        &self,
        backend: &VulkanBackend,
        input: &BayerImage<D>,
        bytes: u64,
        ari: bool,
        ari2: bool,
        transfer: Option<&super::transfer::Frame>,
    ) -> Result<RgbImage<Interpolation>> {
        let device = &backend.device;
        let size = input.size();
        let red_origin = (0..2)
            .flat_map(|y| (0..2).map(move |x| (x, y)))
            .find(|&(x, y)| input.pattern.channel(x, y) == 0)
            .unwrap();
        let base = [
            size.width as u32,
            size.height as u32,
            red_origin.0 as u32,
            red_origin.1 as u32,
            ari as u32,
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
                paired: false,
                filter: false,
                pipeline,
                parameters,
                output,
            })
        };
        let filter = |stages: &mut Vec<Stage>, parameters, lap| {
            if lap {
                stages.push(Stage {
                    paired: false,
                    filter: true,
                    pipeline: 4,
                    parameters,
                    output: 0,
                });
            }
            for pipeline in 0..4 {
                stages.push(Stage {
                    paired: false,
                    filter: true,
                    pipeline,
                    parameters,
                    output: 0,
                });
            }
        };
        if ari {
            for lap in 0..2 {
                for direction in 0..2 {
                    let mut p = base;
                    p[6] = direction;
                    p[11] = lap;
                    let common = add(p);
                    finish(&mut stages, 0, common, 1);
                    for k in 0..11 {
                        let (along, across) = if lap == 0 { (2 + k, 1 + k) } else { (4 + k, k) };
                        let (rx, ry) = if direction == 0 {
                            (along, across)
                        } else {
                            (across, along)
                        };
                        p[9] = rx;
                        p[10] = ry;
                        if lap == 1 {
                            stages.push(Stage {
                                paired: true,
                                filter: true,
                                pipeline: 4,
                                parameters: add(p),
                                output: 0,
                            });
                        }
                        for color in [0, 2] {
                            p[7] = color;
                            let parameters = add(p);
                            for pipeline in 0..4 {
                                stages.push(Stage {
                                    paired: true,
                                    filter: true,
                                    pipeline,
                                    parameters,
                                    output: 0,
                                });
                            }
                        }
                        for pipeline in [2, 3] {
                            finish(&mut stages, pipeline, common, 1);
                        }
                    }
                    finish(&mut stages, 4, common, 1);
                }
            }
            finish(&mut stages, 5, add(base), 1);
        } else {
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
                        filter(&mut stages, add(p), p[11] == 1);
                    }
                }
                finish(&mut stages, 6, common, 1);
            }
            let common = add(base);
            for pipeline in [7, 8, 9] {
                finish(&mut stages, pipeline, common, 1);
            }
        }
        for (output, color) in (if ari2 { &[][..] } else { &[(0, 0), (2, 2)][..] })
            .iter()
            .copied()
        {
            let mut p = base;
            p[5] = 1;
            p[7] = color;
            p[11] = ari as u32;
            let common = add(p);
            filter(&mut stages, common, ari);
            if ari {
                finish(&mut stages, 10, common, output);
            }
            finish(&mut stages, 11, common, output);
        }
        let uniform = backend.workspace_upload(
            "RI/ARI uniform arena",
            bytemuck::cast_slice(&parameters),
            wgpu::BufferUsages::UNIFORM,
        );
        let mosaic = backend.workspace_upload(
            "RI/ARI Bayer",
            bytemuck::cast_slice(input.samples()),
            wgpu::BufferUsages::STORAGE,
        );
        let buffer = |label, length| {
            backend.workspace_buffer(
                label,
                length,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            )
        };
        let state = buffer("RI/ARI state", bytes * 2);
        let padded = (size.width as u64 + 6) * (size.height as u64 + 6) * 16;
        let estimates = buffer("RI/ARI estimates", if ari2 { padded } else { bytes * 4 });
        let scratch: [wgpu::Buffer; 8] = std::array::from_fn(|i| {
            buffer(
                "RI/ARI reusable scratch",
                if !ari && (i == 2 || i == 3 || i >= 6) {
                    16
                } else {
                    if ari2 && (3..=4).contains(&i) {
                        (size.width as u64 + 6) * (size.height as u64 + 6) * 16
                    } else {
                        bytes * 4
                    }
                },
            )
        });
        let chroma_rows = ari2.then(|| buffer("ARI2 extended reduction rows", padded));
        let laps = ari.then(|| buffer("shared ARI Laplacians", bytes * if ari2 { 4 } else { 2 }));
        let ri_differences = (!ari).then(|| buffer("RI persistent differences", bytes * 4));
        let selected = buffer("ARI best iteration", if ari { bytes * 2 } else { 16 });
        let accumulation = buffer("ARI weighted green", if ari { bytes * 4 } else { 16 });
        let rgb: [wgpu::Buffer; 3] = std::array::from_fn(|_| buffer("RI/ARI RGB", bytes));
        let group = |buffers: [&wgpu::Buffer; 8]| {
            let mut entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(binding, b)| wgpu::BindGroupEntry {
                    binding: binding as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            entries.push(wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform,
                    offset: 0,
                    size: NonZeroU64::new(48),
                }),
            });
            backend.workspace_group(&wgpu::BindGroupDescriptor {
                label: Some("RI/ARI frame"),
                layout: &self.layout,
                entries: &entries,
            })
        };
        let filters = group([
            &mosaic,
            &state,
            &scratch[0],
            &scratch[1],
            &scratch[2],
            &scratch[3],
            &scratch[4],
            &scratch[5],
        ]);
        let evaluation = group([
            &mosaic,
            &state,
            &scratch[0],
            &scratch[1],
            &scratch[2],
            &scratch[3],
            &estimates,
            &scratch[5],
        ]);
        let finishes: Vec<_> = rgb
            .iter()
            .map(|out| {
                group([
                    &mosaic,
                    &state,
                    &estimates,
                    ri_differences.as_ref().unwrap_or(&scratch[2]),
                    if ari { &scratch[3] } else { &scratch[4] },
                    &selected,
                    &accumulation,
                    out,
                ])
            })
            .collect();
        // Evaluation reuses scratch[4] for errors after the second color. The
        // old chroma filters still use scratch[2], so their bindings stay distinct.
        let green_finishes: Vec<_> = if ari {
            rgb.iter()
                .map(|out| {
                    group([
                        &mosaic,
                        &state,
                        &estimates,
                        &scratch[4],
                        &scratch[3],
                        &selected,
                        &accumulation,
                        out,
                    ])
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("RI/ARI stages"),
        });
        let paired = ari.then(|| {
            self.green
                .get_or_init(|| super::ari::GreenFilters::new(device, self.precision))
        });
        let paired_groups = paired.map(|p| {
            p.groups(
                backend,
                &uniform,
                &state,
                laps.as_ref().unwrap(),
                &scratch,
                &estimates,
            )
        });
        backend.begin_profiled_encoder(&mut encoder);
        backend.forward_transfer(&mut encoder, &mosaic, size, transfer);
        if ari {
            encoder.clear_buffer(&accumulation, 0, Some(bytes * 4));
        }
        // Off-line estimates are read before every site has been evaluated.
        encoder.clear_buffer(&estimates, 0, Some(bytes * 4));
        let mut iteration = 0;
        for stage in stages {
            let p = parameters[stage.parameters as usize / 256];
            if stage.paired {
                iteration = p[9].min(p[10]) - u32::from(p[11] == 0);
            }
            let stamp = backend.profile_stage_started(&mut encoder, || {
                let names = if stage.filter {
                    &["moments", "fit", "models", "evaluate", "laplacians"][..]
                } else {
                    &[
                        "initialize",
                        "errors",
                        "criterion_horizontal",
                        "select_refine",
                        "accumulate",
                        "combine",
                        "differences",
                        "gradients_horizontal",
                        "gradients_vertical",
                        "combine_ri",
                        "chroma_horizontal",
                        "chroma_finish",
                    ][..]
                };
                format!(
                    "{}/{}/{}/k{iteration}/{}/{}",
                    if p[5] == 0 { "green" } else { "chroma" },
                    if p[11] == 0 { "ri" } else { "mlri" },
                    p[6],
                    p[7],
                    names[stage.pipeline]
                )
            });
            let (pipeline, bindings) = if stage.paired {
                (
                    &paired.unwrap().pipelines[p[11] as usize][stage.pipeline],
                    &paired_groups.as_ref().unwrap()[stage.pipeline],
                )
            } else if stage.filter {
                (
                    if ari {
                        &self.filter[stage.pipeline]
                    } else {
                        &self.ri_filter[stage.pipeline]
                    },
                    if stage.pipeline == 3 {
                        &evaluation
                    } else {
                        &filters
                    },
                )
            } else {
                (
                    &if !ari || p[5] != 0 {
                        self.finish_full.as_ref().unwrap_or(&self.finish)
                    } else {
                        &self.finish
                    }[stage.pipeline],
                    if ari && p[5] == 0 {
                        &green_finishes[stage.output]
                    } else {
                        &finishes[stage.output]
                    },
                )
            };
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("RI/ARI"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bindings, &[stage.parameters]);
            let (wx, wy) = if stage.paired {
                match stage.pipeline {
                    0 | 2 => (64, 2),
                    1 | 3 => (2, 64),
                    _ => (16, 16),
                }
            } else if stage.filter {
                match stage.pipeline {
                    0 | 2 => (16, 4),
                    1 | 3 => (4, 16),
                    _ => (16, 16),
                }
            } else {
                (16, 16)
            };
            pass.dispatch_workgroups(
                (size.width as u32).div_ceil(wx),
                (size.height as u32).div_ceil(wy),
                1,
            );
            drop(pass);
            backend.profile_stage_finished(&mut encoder, stamp);
        }
        if ari2 {
            let allocating = backend.profile_allocation_started();
            let chroma = self
                .chroma
                .get_or_init(|| super::ari2::ChromaPipelines::new(device, self.precision));
            backend.record_profile_allocation(allocating);
            chroma.encode(
                backend,
                &mut encoder,
                super::ari2::Frame {
                    raw: &mosaic,
                    green: &rgb[1],
                    base: &state,
                    state: &scratch[7],
                    estimates: &estimates,
                    scratch: &scratch,
                    rows: chroma_rows.as_ref().unwrap(),
                    laps: laps.as_ref().unwrap(),
                    accumulation: &accumulation,
                    red: &rgb[0],
                    blue: &rgb[2],
                },
                base,
            );
        }
        backend.read_rgb(encoder, [&rgb[0], &rgb[1], &rgb[2]], size, bytes, transfer)
    }
}
