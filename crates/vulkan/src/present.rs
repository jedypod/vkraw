//! Developed frames kept on the GPU for a window that shares the device
//! ([`crate::SharedGpu`]). Instead of reading the coloured f32 planes back,
//! the develop packs them, turned to the output orientation, into an
//! Rgba16Float texture per pyramid level, which the window samples as it
//! would its own uploaded tiles: no readback, no host pyramid, no upload.
//!
//! The levels follow the host pyramid (`ViewImage` in vkraw-app): each the
//! mean of the up to four samples it covers, half the size rounded up,
//! down to one sample. A sample with a nonfinite channel is stored as
//! (0, 0, 0, 0) and marks every coarser sample covering it; finite samples
//! beyond binary16 are clamped to +-65504. Crop is left to the window.
use crate::{State, VulkanBackend};
use bytemuck::{Pod, Zeroable};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use vkraw_core::image::{Orientation, Size};

/// A developed frame on the GPU: one Rgba16Float texture per level, level 0
/// the whole frame in output orientation.
#[derive(Debug)]
pub struct ResidentImage {
    pub levels: Vec<wgpu::Texture>,
    /// The kept bytes of the backend that made it, which it leaves when
    /// dropped.
    charged: Option<Arc<AtomicUsize>>,
}
impl Drop for ResidentImage {
    fn drop(&mut self) {
        if let Some(charged) = &self.charged {
            charged.fetch_sub(self.bytes(), Ordering::Relaxed);
        }
    }
}
impl ResidentImage {
    /// A frame of `levels`, made elsewhere (in tests, by hand).
    pub fn new(levels: Vec<wgpu::Texture>) -> Self {
        Self {
            levels,
            charged: None,
        }
    }
    /// Count this frame in `kept` until it is dropped.
    pub(crate) fn charge(&mut self, kept: &Arc<AtomicUsize>) {
        kept.fetch_add(self.bytes(), Ordering::Relaxed);
        self.charged = Some(kept.clone());
    }
    /// Level 0's size.
    pub fn size(&self) -> Size {
        let size = self.levels[0].size();
        Size::new(size.width as usize, size.height as usize).expect("a level has pixels")
    }
    /// Device bytes of every level.
    pub fn bytes(&self) -> usize {
        self.levels
            .iter()
            .map(|t| t.size().width as usize * t.size().height as usize * TEXEL)
            .sum()
    }
}
/// Bytes of an Rgba16Float texel.
const TEXEL: usize = 8;
/// The sizes of the levels of a frame of `size`, as the host pyramid's.
pub(crate) fn level_sizes(size: Size) -> Vec<(u32, u32)> {
    let mut sizes = vec![(size.width as u32, size.height as u32)];
    while let Some(&(w, h)) = sizes.last().filter(|(w, h)| w.max(h) > &1) {
        sizes.push((w.div_ceil(2), h.div_ceil(2)));
    }
    sizes
}
/// Device bytes of the levels of a frame of `size`.
pub fn resident_bytes(size: Size) -> usize {
    level_sizes(size)
        .iter()
        .map(|&(w, h)| w as usize * h as usize * TEXEL)
        .sum()
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    /// The EXIF orientation of the output, then the planes' width and height.
    source: [u32; 4],
}
pub(crate) struct Pipelines {
    pack_layout: wgpu::BindGroupLayout,
    pack: wgpu::ComputePipeline,
    downsample_layout: wgpu::BindGroupLayout,
    downsample: wgpu::ComputePipeline,
}
fn storage_texture(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba16Float,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}
fn buffer(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
impl Pipelines {
    pub fn new(device: &wgpu::Device) -> Self {
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let pack_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("present pack"),
            entries: &[
                buffer(0, read),
                buffer(1, read),
                buffer(2, read),
                buffer(3, wgpu::BufferBindingType::Uniform),
                storage_texture(4),
            ],
        });
        let downsample_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("present downsample"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                storage_texture(6),
            ],
        });
        let source = include_str!("present.wgsl");
        let [pack] = crate::gpu::pipelines(device, &pack_layout, "present pack", source, ["pack"]);
        let [downsample] = crate::gpu::pipelines(
            device,
            &downsample_layout,
            "present downsample",
            source,
            ["downsample"],
        );
        Self {
            pack_layout,
            pack,
            downsample_layout,
            downsample,
        }
    }
}
fn workgroups((width, height): (u32, u32)) -> [u32; 2] {
    [width.div_ceil(16), height.div_ceil(16)]
}
impl VulkanBackend {
    /// Record packing the coloured f32 `planes` of `size` (stored
    /// orientation) into a [`ResidentImage`] in `orientation`. The textures
    /// are the image's own, not the frame's workspace: they outlive it.
    pub(crate) fn dispatch_present(
        &self,
        state: &State,
        encoder: &mut wgpu::CommandEncoder,
        planes: [&wgpu::Buffer; 3],
        size: Size,
        orientation: Orientation,
    ) -> anyhow::Result<ResidentImage> {
        let output = orientation.output_size(size);
        let largest = self.limits.max_texture_dimension_2d as usize;
        anyhow::ensure!(
            output.width.max(output.height) <= largest,
            "frame exceeds the device's texture size"
        );
        let pipelines = self.present.get_or_init(|| Pipelines::new(&self.device));
        let levels: Vec<wgpu::Texture> = level_sizes(output)
            .into_iter()
            .map(|(width, height)| {
                self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("resident level"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                })
            })
            .collect();
        let views: Vec<_> = levels
            .iter()
            .map(|t| t.create_view(&Default::default()))
            .collect();
        let params = Params {
            source: [
                orientation.0.into(),
                size.width as u32,
                size.height as u32,
                0,
            ],
        };
        let uniform = self.workspace_upload(
            state,
            "present parameters",
            bytemuck::bytes_of(&params),
            wgpu::BufferUsages::UNIFORM,
        );
        let stage = self.profile_stage_started(state, encoder, || "output/present".into());
        let pack = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present pack"),
            layout: &pipelines.pack_layout,
            entries: &[
                planes[0].as_entire_binding(),
                planes[1].as_entire_binding(),
                planes[2].as_entire_binding(),
                uniform.as_entire_binding(),
                wgpu::BindingResource::TextureView(&views[0]),
            ]
            .into_iter()
            .enumerate()
            .map(|(i, resource)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource,
            })
            .collect::<Vec<_>>(),
        });
        let level_size = |t: &wgpu::Texture| (t.size().width, t.size().height);
        crate::gpu::dispatch(
            encoder,
            "present pack",
            &pipelines.pack,
            &pack,
            &[],
            workgroups(level_size(&levels[0])),
        );
        for k in 1..levels.len() {
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("present downsample"),
                layout: &pipelines.downsample_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&views[k - 1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&views[k]),
                    },
                ],
            });
            crate::gpu::dispatch(
                encoder,
                "present downsample",
                &pipelines.downsample,
                &group,
                &[],
                workgroups(level_size(&levels[k])),
            );
        }
        self.profile_stage_finished(state, encoder, stage);
        Ok(ResidentImage::new(levels))
    }
}
