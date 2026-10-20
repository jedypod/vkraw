//! The colour epilogue of develop: white balance and the output matrix,
//! fused into the readback. Half-float output also rounds to binary16 and
//! downloads 6 instead of 12 bytes per pixel; float output colours the f32
//! planes in place and downloads 12.
use bytemuck::{Pod, Zeroable};
use vkraw_core::{color::processing::PixelColor, image::Size};
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    n: u32,
    words: u32,
    groups_x: u32,
    pad: u32,
    gains: [f32; 4],
    matrix: [[f32; 4]; 3],
}
/// Packed bytes: one flags word, then each plane's samples two per word.
pub(crate) fn packed_bytes(size: Size) -> u64 {
    4 + 3 * words(size) * 4
}
fn words(size: Size) -> u64 {
    (size.pixels() as u64).div_ceil(2)
}
pub(crate) const NONFINITE: u32 = 1;
pub(crate) const OUT_OF_RANGE: u32 = 2;

/// A finite output sample beyond binary16. This is a property of the frame,
/// not a device failure: automatic backends report it instead of falling back.
#[derive(Debug)]
pub struct SampleRangeError;
impl std::fmt::Display for SampleRangeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "RGB sample is nonfinite or exceeds selected EXR sample range; use --sample-type float for values above 65504",
        )
    }
}
impl std::error::Error for SampleRangeError {}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ColorParams {
    n: u32,
    groups_x: u32,
    pad: [u32; 2],
    gains: [f32; 4],
    matrix: [[f32; 4]; 3],
}

pub(crate) struct Pipelines {
    layout: wgpu::BindGroupLayout,
    pack: wgpu::ComputePipeline,
    color_layout: wgpu::BindGroupLayout,
    color: wgpu::ComputePipeline,
}
impl Pipelines {
    pub fn new(device: &wgpu::Device) -> Self {
        let entries: Vec<_> = (0..5)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 4 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: binding < 3,
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("half output"),
            entries: &entries,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("half output"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("half output"),
            source: wgpu::ShaderSource::Wgsl(include_str!("output.wgsl").into()),
        });
        let pack = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("half output pack"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("pack"),
            compilation_options: Default::default(),
            cache: None,
        });
        let color_entries: Vec<_> = (0..4)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 3 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage { read_only: false }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let color_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("float output"),
            entries: &color_entries,
        });
        let color_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("float output"),
            bind_group_layouts: &[&color_layout],
            push_constant_ranges: &[],
        });
        let color_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("float output"),
            source: wgpu::ShaderSource::Wgsl(include_str!("color.wgsl").into()),
        });
        let color = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("float output colour"),
            layout: Some(&color_pl),
            module: &color_module,
            entry_point: Some("apply"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            layout,
            pack,
            color_layout,
            color,
        }
    }
}

impl super::VulkanBackend {
    /// Record the colour epilogue for float output, in place on the linear
    /// output planes.
    pub(crate) fn dispatch_color(
        &self,
        state: &crate::State,
        encoder: &mut wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        color: &PixelColor,
    ) -> anyhow::Result<()> {
        let pipelines = self.output.get_or_init(|| Pipelines::new(&self.device));
        let limits = self.device.limits();
        let count = (size.pixels() as u64).div_ceil(256) as u32;
        let gx = count.min(limits.max_compute_workgroups_per_dimension);
        let gy = count.div_ceil(gx);
        anyhow::ensure!(
            gy <= limits.max_compute_workgroups_per_dimension,
            "float output dispatch exceeds device limit"
        );
        let row = |r: [f32; 3]| [r[0], r[1], r[2], 0.];
        let params = ColorParams {
            n: size.pixels() as u32,
            groups_x: gx,
            pad: [0; 2],
            gains: row(color.gains),
            matrix: color.matrix.map(row),
        };
        let uniform = self.workspace_upload(
            state,
            "float output parameters",
            bytemuck::bytes_of(&params),
            wgpu::BufferUsages::UNIFORM,
        );
        let buffers = [planes[0], planes[1], planes[2], &uniform];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bindings = self.workspace_group(
            state,
            &wgpu::BindGroupDescriptor {
                label: Some("float output"),
                layout: &pipelines.color_layout,
                entries: &entries,
            },
        );
        let stage = self.profile_stage_started(encoder, || "output/float".into());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("float output"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipelines.color);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        self.profile_stage_finished(encoder, stage);
        Ok(())
    }
    /// Record the fused colour/pack stage over linear output planes. Returns
    /// the packed buffer; its first word must be zero before the dispatch.
    pub(crate) fn dispatch_half(
        &self,
        state: &crate::State,
        encoder: &mut wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        color: &PixelColor,
    ) -> anyhow::Result<wgpu::Buffer> {
        let pipelines = self.output.get_or_init(|| Pipelines::new(&self.device));
        let words = words(size);
        let limits = self.device.limits();
        let count = words.div_ceil(256) as u32;
        let gx = count.min(limits.max_compute_workgroups_per_dimension);
        let gy = count.div_ceil(gx);
        anyhow::ensure!(
            gy <= limits.max_compute_workgroups_per_dimension,
            "half output dispatch exceeds device limit"
        );
        let row = |r: [f32; 3]| [r[0], r[1], r[2], 0.];
        let params = Params {
            n: size.pixels() as u32,
            words: words as u32,
            groups_x: gx,
            pad: 0,
            gains: row(color.gains),
            matrix: color.matrix.map(row),
        };
        let uniform = self.workspace_upload(
            state,
            "half output parameters",
            bytemuck::bytes_of(&params),
            wgpu::BufferUsages::UNIFORM,
        );
        let packed = self.workspace_buffer(
            state,
            "half RGB",
            packed_bytes(size),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        );
        let buffers = [planes[0], planes[1], planes[2], &packed, &uniform];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bindings = self.workspace_group(
            state,
            &wgpu::BindGroupDescriptor {
                label: Some("half output"),
                layout: &pipelines.layout,
                entries: &entries,
            },
        );
        encoder.clear_buffer(&packed, 0, Some(4));
        let stage = self.profile_stage_started(encoder, || "output/half".into());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("half output"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipelines.pack);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        self.profile_stage_finished(encoder, stage);
        Ok(packed)
    }
}
