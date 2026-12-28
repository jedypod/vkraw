//! Float image rendering for the viewer: tiles of the linear pyramid in
//! Rgba16Float textures, drawn with the presentation formula in a shader.
//! Pixel inspection reads the f32 pyramid, not the textures.
//!
//! egui's ordinary image path assumes sRGB colours, so the viewer does not
//! use it. The target format is inspected: on a Unorm target the shader
//! writes D; on an sRGB-encoding target it writes the sRGB EOTF of D, so the
//! encoded framebuffer value is still D. Surrounding widgets are unaffected.
//! Tiles are uploaded on demand into a cache with its own GPU byte budget,
//! separate from the processing budget; the rendering device may differ
//! from the compute device. A frame processing kept on the GPU (on a device
//! shared with the window) is drawn from its own levels: nothing is packed
//! or uploaded.
use eframe::egui;
use std::collections::HashMap;
use vkraw_app::{coordinator::ImageId, display::Display, live_color::Correction, view::ViewImage};
use vkraw_core::color::output::Transform;
use wgpu::util::DeviceExt;

/// Level pixels per tile edge, excluding the one-texel apron.
pub const TILE: usize = 512;
/// Default display texture budget.
pub const GPU_BUDGET: usize = 384 * 1024 * 1024;
/// Most tiles uploaded per frame; the rest are drawn from coarser levels.
const UPLOADS_PER_FRAME: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    scale: f32,
    inv_gamma: f32,
    channels: u32,
    flags: u32,
    lut_min: [f32; 4],
    lut_scale: [f32; 4],
    correction: [[f32; 4]; 3],
    lut_size: u32,
    _padding: [u32; 3],
}
/// A preview LUT as the viewer shows it: its shaper colorspace (gamut and
/// curve table) and the 3D LUT. `id` differs whenever either does.
pub struct ViewerLut {
    pub id: u64,
    pub colorspace: &'static vkraw_core::color::colorspace::Colorspace,
    pub transform: Transform,
}
impl ViewerLut {
    pub fn new(
        colorspace: &'static vkraw_core::color::colorspace::Colorspace,
        transform: Transform,
    ) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        assert!(transform.cube.is_some(), "a viewer LUT has a cube");
        Self {
            id: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            colorspace,
            transform,
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    ndc: [f32; 2],
    texel: [f32; 2],
    nearest: u32,
}
/// One tile region to draw: its level and position, the physical-pixel
/// rectangle it covers, and the level-pixel rectangle shown there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quad {
    pub level: usize,
    pub tx: usize,
    pub ty: usize,
    /// x0, y0, x1, y1 in framebuffer pixels.
    pub screen: [f32; 4],
    /// x0, y0, x1, y1 in level pixels.
    pub source: [f32; 4],
}
/// Where the image sits: `origin` is the framebuffer pixel of image
/// coordinate (0, 0), `zoom` is framebuffer pixels per image pixel down
/// and `zoom * aspect` across, `aspect` being the pixel aspect ratio the
/// image is shown at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    pub origin: [f32; 2],
    pub zoom: f32,
    pub aspect: f32,
}
impl Placement {
    /// Framebuffer pixels per image pixel across and down.
    pub fn scale(&self) -> [f32; 2] {
        [self.zoom * self.aspect, self.zoom]
    }
    /// The image coordinate, in stored pixels, at framebuffer point `p`.
    pub fn image_point(&self, p: [f32; 2]) -> [f32; 2] {
        let [x, y] = self.scale();
        [(p[0] - self.origin[0]) / x, (p[1] - self.origin[1]) / y]
    }
    /// The framebuffer point of image coordinate `p`, in stored pixels.
    pub fn screen_point(&self, p: [f32; 2]) -> [f32; 2] {
        let [x, y] = self.scale();
        [self.origin[0] + p[0] * x, self.origin[1] + p[1] * y]
    }
    /// The pyramid level drawn: full resolution once either axis reaches
    /// 100%, otherwise the finest level that is downsampled by at most 2
    /// along the more magnified axis.
    pub fn level(&self, levels: usize) -> usize {
        let zoom = self.zoom * self.aspect.max(1.);
        if zoom >= 1. {
            0
        } else {
            ((1. / zoom).log2().floor() as usize).min(levels - 1)
        }
    }
}
/// Tiles of `view` visible inside `clip` (framebuffer pixels).
pub fn layout(view: &ViewImage, placement: Placement, clip: [f32; 4]) -> Vec<Quad> {
    let level = placement.level(view.levels.len());
    let l = &view.levels[level];
    let [step_x, step] = placement.scale().map(|s| s * (1u32 << level) as f32);
    let to_level = |screen: f32, origin: f32, step: f32| (screen - origin) / step;
    let [ox, oy] = placement.origin;
    let x0 = to_level(clip[0], ox, step_x).floor().max(0.) as usize;
    let y0 = to_level(clip[1], oy, step).floor().max(0.) as usize;
    let x1 = (to_level(clip[2], ox, step_x).ceil().max(0.) as usize).min(l.width);
    let y1 = (to_level(clip[3], oy, step).ceil().max(0.) as usize).min(l.height);
    let mut quads = Vec::new();
    if x0 >= x1 || y0 >= y1 {
        return quads;
    }
    for ty in y0 / TILE..y1.div_ceil(TILE) {
        for tx in x0 / TILE..x1.div_ceil(TILE) {
            let sx0 = (tx * TILE) as f32;
            let sy0 = (ty * TILE) as f32;
            let sx1 = ((tx + 1) * TILE).min(l.width) as f32;
            let sy1 = ((ty + 1) * TILE).min(l.height) as f32;
            quads.push(Quad {
                level,
                tx,
                ty,
                screen: [
                    ox + sx0 * step_x,
                    oy + sy0 * step,
                    ox + sx1 * step_x,
                    oy + sy1 * step,
                ],
                source: [sx0, sy0, sx1, sy1],
            });
        }
    }
    quads
}
/// A tile's width and height with its apron, and its RGBA half-float
/// samples as bits.
type Texels = (u32, u32, Vec<u16>);
/// [`tile_texels`] for each of `keys`, in order, spread over the cores: a
/// new frame replaces every visible tile at once.
fn pack_tiles(view: &ViewImage, keys: &[TileKey]) -> Vec<Texels> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let chunk = keys.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        let packing: Vec<_> = keys
            .chunks(chunk)
            .map(|keys| {
                scope.spawn(move || {
                    keys.iter()
                        .map(|k| tile_texels(view, k.1, k.2, k.3))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        packing
            .into_iter()
            .flat_map(|p| p.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    })
}
/// Linear RGB for one tile with its apron, RGBA, alpha 0 for nonfinite.
/// Half floats halve the upload of every played frame; beyond the half
/// range (65504) samples are clamped.
fn tile_texels(view: &ViewImage, level: usize, tx: usize, ty: usize) -> Texels {
    let l = &view.levels[level];
    let (x0, y0) = (tx * TILE, ty * TILE);
    let w = ((tx + 1) * TILE).min(l.width) - x0 + 2;
    let h = ((ty + 1) * TILE).min(l.height) - y0 + 2;
    const ONE: u16 = half::f16::ONE.to_bits();
    let half = |v: f32| half::f16::from_f32(v.clamp(-65504., 65504.)).to_bits();
    let mut texels = Vec::with_capacity(w * h * 4);
    for j in 0..h {
        let y = (y0 + j).saturating_sub(1).min(l.height - 1);
        for i in 0..w {
            let x = (x0 + i).saturating_sub(1).min(l.width - 1);
            let v = l.get(x, y);
            if v.iter().all(|c| c.is_finite()) {
                texels.extend_from_slice(&[half(v[0]), half(v[1]), half(v[2]), ONE]);
            } else {
                texels.extend_from_slice(&[0; 4]);
            }
        }
    }
    (w as u32, h as u32, texels)
}

/// A tile of an image: its level and column and row there.
type TileKey = (ImageId, usize, usize, usize);
/// What a draw samples: an uploaded tile, or a level of an image kept on
/// the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Tile(TileKey),
    Level(ImageId, usize),
}
/// The curve table buffer and the LUT texture.
type LutResources = (wgpu::Buffer, wgpu::Texture);
/// One-entry placeholders, bound while no LUT is shown.
fn lut_placeholder(device: &wgpu::Device) -> LutResources {
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vkraw display curve placeholder"),
        contents: bytemuck::cast_slice(&[0f32; 2]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let texture = device.create_texture(&lut_texture(1));
    (buffer, texture)
}
fn lut_texture(size: u32) -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: Some("vkraw display LUT"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: size,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        // Half floats: within a quarter of a 10-bit code below 1, and half the
        // memory of f32 (128 MiB instead of 256 MiB for a 256³ LUT).
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    }
}
fn lut_resources(device: &wgpu::Device, queue: &wgpu::Queue, lut: &ViewerLut) -> LutResources {
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vkraw display curve"),
        contents: bytemuck::cast_slice(lut.transform.curve.as_slice()),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let cube = lut
        .transform
        .cube
        .as_ref()
        .expect("a viewer LUT has a cube");
    // Saturated to the finite half range: an infinite corner times a zero weight
    // would make the interpolation NaN.
    let half = |v: f32| half::f16::from_f32(v.clamp(-65504., 65504.)).to_bits();
    let texels: Vec<[u16; 4]> = cube
        .table()
        .iter()
        .map(|&[r, g, b]| [half(r), half(g), half(b), half(1.)])
        .collect();
    let texture = device.create_texture_with_data(
        queue,
        &lut_texture(cube.size() as u32),
        wgpu::util::TextureDataOrder::LayerMajor,
        bytemuck::cast_slice(&texels),
    );
    (buffer, texture)
}
fn lut_group(
    device: &wgpu::Device,
    (buffer, texture): LutResources,
    layout: &wgpu::BindGroupLayout,
) -> wgpu::BindGroup {
    let view = texture.create_view(&Default::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("vkraw display LUT"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&view),
            },
        ],
    })
}

struct Tile {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    bytes: usize,
    used: u64,
}
/// One frame's drawing: the framebuffer size in pixels, the image and its
/// identity, the tiles to draw and the display controls.
pub struct Frame<'a> {
    pub screen: [u32; 2],
    pub view: &'a ViewImage,
    pub image_id: ImageId,
    /// Other comparison preview to retain. Comparison source switches present
    /// complete visible tiles, even if the other preview was evicted.
    pub comparison_image: Option<ImageId>,
    pub quads: &'a [Quad],
    pub display: Display,
    pub lut: Option<&'a ViewerLut>,
    /// Applied to `view`'s samples while a colour edit develops.
    pub correction: Option<Correction>,
}
/// Pipeline, uniforms and the tile cache; lives in egui's callback resources.
pub struct ImageRenderer {
    pipeline: wgpu::RenderPipeline,
    tile_layout: wgpu::BindGroupLayout,
    uniforms: wgpu::Buffer,
    /// The display settings and LUT `uniforms` holds.
    uniforms_for: Option<(Display, Option<u64>, Option<Correction>)>,
    uniform_group: wgpu::BindGroup,
    lut_layout: wgpu::BindGroupLayout,
    /// The curve table and LUT, or placeholders without a LUT.
    lut_group: wgpu::BindGroup,
    lut_for: Option<u64>,
    vertices: Option<wgpu::Buffer>,
    srgb_target: bool,
    image: Option<ImageId>,
    tiles: HashMap<TileKey, Tile>,
    /// Textures of a replaced image by size, for the new image's tiles to
    /// write into; emptied at the end of each `prepare`.
    spare: HashMap<(u32, u32), Vec<Tile>>,
    /// Tile textures created so far.
    #[cfg(test)]
    created: usize,
    /// Bind groups over each level of the images kept on the GPU.
    resident: HashMap<ImageId, Vec<wgpu::BindGroup>>,
    draws: Vec<(Source, u32)>,
    frame: u64,
    budget: usize,
    /// Visible tiles still waiting for upload; draw again soon.
    pub pending: bool,
}
impl ImageRenderer {
    pub fn new(device: &wgpu::Device, target: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vkraw image"),
            source: wgpu::ShaderSource::Wgsl(
                [
                    include_str!("image.wgsl"),
                    vkraw_core::color::CURVE_LUT_WGSL,
                ]
                .concat()
                .into(),
            ),
        });
        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vkraw display uniforms"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let tile_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vkraw image tile"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let lut_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vkraw display LUT"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vkraw image"),
            bind_group_layouts: &[&uniform_layout, &tile_layout, &lut_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("vkraw image"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Uint32],
                }],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vkraw display uniforms"),
            contents: bytemuck::bytes_of(&Uniforms {
                scale: 1.,
                inv_gamma: 1.,
                channels: 0,
                flags: 0,
                lut_min: [0.; 4],
                lut_scale: [1.; 4],
                correction: [[0.; 4]; 3],
                lut_size: 2,
                _padding: [0; 3],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let uniform_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vkraw display uniforms"),
            layout: &uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            }],
        });
        let lut_group = lut_group(device, lut_placeholder(device), &lut_layout);
        Self {
            pipeline,
            tile_layout,
            uniforms,
            uniforms_for: None,
            uniform_group,
            lut_layout,
            lut_group,
            lut_for: None,
            vertices: None,
            srgb_target: target.is_srgb(),
            image: None,
            tiles: HashMap::new(),
            spare: HashMap::new(),
            #[cfg(test)]
            created: 0,
            resident: HashMap::new(),
            draws: Vec::new(),
            frame: 0,
            budget: GPU_BUDGET,
            pending: false,
        }
    }
    pub fn srgb_target(&self) -> bool {
        self.srgb_target
    }
    /// The image prepared last.
    #[cfg(test)]
    pub fn shown(&self) -> Option<ImageId> {
        self.image
    }
    /// Tiles drawn in the last prepared frame.
    #[cfg(test)]
    pub fn draw_count(&self) -> usize {
        self.draws.len()
    }
    /// Bytes of resident display textures.
    pub fn resident_bytes(&self) -> usize {
        self.tiles.values().map(|t| t.bytes).sum()
    }
    /// Release every texture.
    #[cfg(test)]
    fn clear(&mut self) {
        self.tiles.clear();
        self.resident.clear();
        self.draws.clear();
        self.image = None;
        self.pending = false;
    }
    /// Write `texels` into a spare texture of their size, or a new one.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        key: TileKey,
        (width, height, texels): Texels,
    ) {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let spare = self.spare.get_mut(&(width, height)).and_then(Vec::pop);
        let mut tile = spare.unwrap_or_else(|| {
            #[cfg(test)]
            {
                self.created += 1;
            }
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("vkraw image tile"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vkraw image tile"),
                layout: &self.tile_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                }],
            });
            Tile {
                texture,
                bind_group,
                bytes: texels.len() * 2,
                used: 0,
            }
        });
        queue.write_texture(
            tile.texture.as_image_copy(),
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 8),
                rows_per_image: Some(height),
            },
            size,
        );
        tile.used = self.frame;
        self.tiles.insert(key, tile);
    }
    /// Upload what `frame.quads` need (within the per-frame limit), choose
    /// coarser resident tiles for the rest, and record this frame's draws.
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: Frame<'_>) {
        let Frame {
            screen,
            view,
            image_id,
            comparison_image,
            quads,
            display,
            lut,
            correction,
        } = frame;
        self.frame += 1;
        // Replacing a shown image: a clip's next frame, a new develop or a
        // snapshot comparison.
        let replaced = self.image.is_some_and(|shown| shown != image_id);
        self.image = Some(image_id);
        // A replaced image's textures are rewritten with the new one's tiles:
        // creating a texture per tile per played frame cost more than the
        // copy itself.
        for (_, tile) in self
            .tiles
            .extract_if(|key, _| key.0 != image_id && Some(key.0) != comparison_image)
        {
            let size = tile.texture.size();
            self.spare
                .entry((size.width, size.height))
                .or_default()
                .push(tile);
        }
        self.resident
            .retain(|id, _| *id == image_id || Some(*id) == comparison_image);
        // Progressive loading is useful for panning and a first preview, but
        // revealing a replacement tile by tile flashes coarse blocks over the
        // image, so a replacement uploads every visible tile at once.
        let upload_limit = if replaced {
            usize::MAX
        } else {
            UPLOADS_PER_FRAME
        };
        let lut_id = lut.map(|l| l.id);
        if self.lut_for != lut_id {
            let resources = match lut {
                Some(lut) => lut_resources(device, queue, lut),
                None => lut_placeholder(device),
            };
            self.lut_group = lut_group(device, resources, &self.lut_layout);
            self.lut_for = lut_id;
        }
        if self.uniforms_for != Some((display, lut_id, correction)) {
            let cube = lut.and_then(|l| l.transform.cube.as_ref());
            let (lut_min, lut_scale, lut_size) = cube.map_or(([0.; 3], [1.; 3], 2), |c| {
                (c.domain().0, c.scale(), c.size() as u32)
            });
            // A LUT replaces tonescale; post-LUT gamma (default 1.0) applies after the LUT.
            let (flags, inv_gamma) = if cube.is_some() {
                (4, 1. / display.lut_gamma)
            } else {
                (u32::from(display.tonescale) << 1, 1. / display.gamma)
            };
            queue.write_buffer(
                &self.uniforms,
                0,
                bytemuck::bytes_of(&Uniforms {
                    scale: display.scale(),
                    inv_gamma,
                    channels: display.channels.index(),
                    flags: u32::from(self.srgb_target)
                        | flags
                        | u32::from(correction.is_some()) << 3,
                    lut_min: [lut_min[0], lut_min[1], lut_min[2], 0.],
                    lut_scale: [lut_scale[0], lut_scale[1], lut_scale[2], 0.],
                    correction: correction
                        .map_or([[0.; 3]; 3], |c| c.0)
                        .map(|[r, g, b]| [r, g, b, 0.]),
                    lut_size,
                    _padding: [0; 3],
                }),
            );
            self.uniforms_for = Some((display, lut_id, correction));
        }
        if view.gpu.is_some() {
            self.prepare_resident(device, queue, screen, view, image_id, quads);
            return;
        }
        // The coarsest level is a single tile; keep it resident as fallback.
        let top = (image_id, view.levels.len() - 1, 0, 0);
        // Missing visible tiles within the upload limit, packed at once.
        let mut missing: Vec<TileKey> = Vec::new();
        if !self.tiles.contains_key(&top) {
            missing.push(top);
        }
        let mut uploads = 0;
        for quad in quads {
            let key = (image_id, quad.level, quad.tx, quad.ty);
            if uploads < upload_limit && !self.tiles.contains_key(&key) && !missing.contains(&key) {
                missing.push(key);
                uploads += 1;
            }
        }
        let packed = pack_tiles(view, &missing);
        for (key, texels) in missing.into_iter().zip(packed) {
            self.upload(device, queue, key, texels);
        }
        self.spare.clear();
        self.pending = false;
        let mut vertices = Vec::with_capacity(quads.len() * 6);
        self.draws.clear();
        let ndc = |x: f32, y: f32| {
            [
                x / screen[0] as f32 * 2. - 1.,
                1. - y / screen[1] as f32 * 2.,
            ]
        };
        for quad in quads {
            let mut key = (image_id, quad.level, quad.tx, quad.ty);
            if !self.tiles.contains_key(&key) {
                self.pending = true;
                // The same region from the finest resident coarser level.
                key = (quad.level + 1..view.levels.len())
                    .map(|l| {
                        let shift = l - quad.level;
                        (image_id, l, quad.tx >> shift, quad.ty >> shift)
                    })
                    .find(|k| self.tiles.contains_key(k))
                    .unwrap_or(top);
            }
            let tile = self.tiles.get_mut(&key).expect("resident tile");
            tile.used = self.frame;
            let factor = (1u32 << (key.1 - quad.level)) as f32;
            let origin = [(key.2 * TILE) as f32, (key.3 * TILE) as f32];
            let texel = |x: f32, y: f32| [x / factor - origin[0] + 1., y / factor - origin[1] + 1.];
            let nearest = u32::from(key.1 == 0 && self.nearest_level0(quad));
            let [sx0, sy0, sx1, sy1] = quad.source;
            let [x0, y0, x1, y1] = quad.screen;
            let corners = [
                (ndc(x0, y0), texel(sx0, sy0)),
                (ndc(x1, y0), texel(sx1, sy0)),
                (ndc(x0, y1), texel(sx0, sy1)),
                (ndc(x1, y1), texel(sx1, sy1)),
            ];
            for i in [0, 1, 2, 2, 1, 3] {
                vertices.push(Vertex {
                    ndc: corners[i].0,
                    texel: corners[i].1,
                    nearest,
                });
            }
            self.draws.push((Source::Tile(key), 6));
        }
        self.write_vertices(device, queue, &vertices);
        self.evict(top);
    }
    /// Record the draws of `view`, kept on the GPU, from its own levels:
    /// every visible quad at once, with nothing to upload.
    fn prepare_resident(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen: [u32; 2],
        view: &ViewImage,
        image_id: ImageId,
        quads: &[Quad],
    ) {
        self.pending = false;
        self.draws.clear();
        if !self.resident.contains_key(&image_id) {
            let Some(groups) = self.level_groups(device, view) else {
                // Another device's image: nothing this window can sample.
                return;
            };
            self.resident.insert(image_id, groups);
        }
        let ndc = |x: f32, y: f32| {
            [
                x / screen[0] as f32 * 2. - 1.,
                1. - y / screen[1] as f32 * 2.,
            ]
        };
        let [ox, oy] = view.gpu_origin();
        let mut vertices = Vec::with_capacity(quads.len() * 6);
        for quad in quads {
            // The levels hold the whole frame; the view starts at the crop.
            let scale = (1u32 << quad.level) as f32;
            let texel = |x: f32, y: f32| [x + ox as f32 / scale, y + oy as f32 / scale];
            let nearest = u32::from(self.nearest_level0(quad));
            let [sx0, sy0, sx1, sy1] = quad.source;
            let [x0, y0, x1, y1] = quad.screen;
            let corners = [
                (ndc(x0, y0), texel(sx0, sy0)),
                (ndc(x1, y0), texel(sx1, sy0)),
                (ndc(x0, y1), texel(sx0, sy1)),
                (ndc(x1, y1), texel(sx1, sy1)),
            ];
            for i in [0, 1, 2, 2, 1, 3] {
                vertices.push(Vertex {
                    ndc: corners[i].0,
                    texel: corners[i].1,
                    nearest,
                });
            }
            self.draws.push((Source::Level(image_id, quad.level), 6));
        }
        self.write_vertices(device, queue, &vertices);
    }
    /// A bind group per level of `view`'s GPU image. Frames stay on the GPU
    /// only when the window shares the processing device, so its textures
    /// are this device's.
    fn level_groups(
        &self,
        device: &wgpu::Device,
        view: &ViewImage,
    ) -> Option<Vec<wgpu::BindGroup>> {
        #[cfg(feature = "vulkan")]
        {
            let image = view
                .gpu
                .as_ref()?
                .image
                .downcast_ref::<vkraw_app::backend::ResidentImage>()?;
            Some(
                image
                    .levels
                    .iter()
                    .map(|texture| {
                        let view = texture.create_view(&Default::default());
                        device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("vkraw resident level"),
                            layout: &self.tile_layout,
                            entries: &[wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&view),
                            }],
                        })
                    })
                    .collect(),
            )
        }
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (device, view);
            None
        }
    }
    fn write_vertices(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, vertices: &[Vertex]) {
        if !vertices.is_empty() {
            let bytes: &[u8] = bytemuck::cast_slice(vertices);
            let reuse = self
                .vertices
                .as_ref()
                .is_some_and(|b| b.size() >= bytes.len() as u64);
            if !reuse {
                self.vertices = Some(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("vkraw image quads"),
                    size: (bytes.len() as u64).next_power_of_two(),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            queue.write_buffer(self.vertices.as_ref().unwrap(), 0, bytes);
        }
    }
    /// Evict least recently used tiles beyond the budget, keeping `top`.
    fn evict(&mut self, top: TileKey) {
        let mut resident = self.resident_bytes();
        if resident > self.budget {
            let mut by_age: Vec<_> = self
                .tiles
                .iter()
                .filter(|(k, t)| t.used != self.frame && **k != top)
                .map(|(k, t)| (t.used, *k, t.bytes))
                .collect();
            by_age.sort();
            for (_, key, bytes) in by_age {
                if resident <= self.budget {
                    break;
                }
                self.tiles.remove(&key);
                resident -= bytes;
            }
        }
    }
    fn nearest_level0(&self, quad: &Quad) -> bool {
        // Level 0 is drawn only from 100% up, where nearest is the default.
        let screen_width = quad.screen[2] - quad.screen[0];
        let source_width = quad.source[2] - quad.source[0];
        quad.level == 0 && screen_width >= source_width * 0.999
    }
    pub fn paint(&self, pass: &mut wgpu::RenderPass<'_>, screen: [u32; 2]) {
        let Some(vertices) = &self.vertices else {
            return;
        };
        if self.draws.is_empty() {
            return;
        }
        pass.set_viewport(0., 0., screen[0] as f32, screen[1] as f32, 0., 1.);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.uniform_group, &[]);
        pass.set_bind_group(2, &self.lut_group, &[]);
        pass.set_vertex_buffer(0, vertices.slice(..));
        let mut first = 0;
        for (source, count) in &self.draws {
            let group = match source {
                Source::Tile(key) => self.tiles.get(key).map(|tile| &tile.bind_group),
                Source::Level(id, level) => self.resident.get(id).and_then(|g| g.get(*level)),
            };
            if let Some(group) = group {
                pass.set_bind_group(1, group, &[]);
                pass.draw(first..first + count, 0..1);
            }
            first += count;
        }
    }
}

/// The viewer's paint callback.
pub struct ImageCallback {
    pub image: std::sync::Arc<vkraw_app::coordinator::PreviewImage>,
    pub comparison_image: Option<ImageId>,
    pub quads: Vec<Quad>,
    pub display: Display,
    pub lut: Option<std::sync::Arc<ViewerLut>>,
    pub correction: Option<Correction>,
}
impl egui_wgpu::CallbackTrait for ImageCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen: &egui_wgpu::ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(renderer) = resources.get_mut::<ImageRenderer>() {
            renderer.prepare(
                device,
                queue,
                Frame {
                    screen: screen.size_in_pixels,
                    view: &self.image.view,
                    image_id: self.image.id(),
                    comparison_image: self.comparison_image,
                    quads: &self.quads,
                    display: self.display,
                    lut: self.lut.as_deref(),
                    correction: self.correction,
                },
            );
        }
        Vec::new()
    }
    fn paint(
        &self,
        info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(renderer) = resources.get::<ImageRenderer>() {
            renderer.paint(pass, info.screen_size_px);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vkraw_core::{
        develop::{DevelopedFrame, DevelopedPixels},
        encoding::Metadata,
        image::{Orientation, Plane, Rect, RgbImage, Size},
    };
    fn view(width: usize, height: usize, sample: impl Fn(usize, usize) -> f32 + Sync) -> ViewImage {
        let size = Size::new(width, height).unwrap();
        let planes = [0, 1, 2].map(|_| Plane::from_fn(size, &sample));
        ViewImage::from_developed(DevelopedFrame {
            pixels: DevelopedPixels::Rgb(RgbImage::from_planes(planes).unwrap()),
            crop: Rect::full(size),
            applied_orientation: Orientation(1),
            pixel_aspect: None,
            metadata: Metadata::new(),
            output_gamut: None,
            demosaic_time: Default::default(),
            color_time: Default::default(),
            highlight_time: None,
            warnings: Vec::new(),
            trace: Default::default(),
        })
        .unwrap()
    }
    #[test]
    fn layout_picks_levels_and_only_visible_tiles() {
        let v = view(1500, 700, |_, _| 0.5);
        let full = Placement {
            origin: [0., 0.],
            zoom: 1.,
            aspect: 1.,
        };
        let quads = layout(&v, full, [0., 0., 600., 400.]);
        assert_eq!(quads.len(), 2, "two 512 tiles across 600 px, one row");
        assert!(quads.iter().all(|q| q.level == 0));
        assert_eq!(quads[1].screen, [512., 0., 1024., 512.]);
        // Fit at 0.3: level 1 (downsampled by 0.6 from it).
        let fit = Placement {
            origin: [10., 10.],
            zoom: 0.3,
            aspect: 1.,
        };
        assert_eq!(fit.level(v.levels.len()), 1);
        let quads = layout(&v, fit, [0., 0., 2000., 2000.]);
        assert_eq!(quads.len(), 2);
        assert_eq!(quads[0].source, [0., 0., 512., 350.]);
        // 200%: level 0 and the screen rect doubles.
        let zoomed = Placement {
            origin: [-100., 0.],
            zoom: 2.,
            aspect: 1.,
        };
        let quads = layout(&v, zoomed, [0., 0., 100., 100.]);
        assert_eq!(quads.len(), 1);
        assert_eq!(quads[0].screen, [-100., 0., 924., 1024.]);
        assert!(layout(&v, full, [2000., 0., 2100., 10.]).is_empty());
    }
    #[test]
    fn layout_stretches_tiles_across_by_the_pixel_aspect() {
        let v = view(1500, 700, |_, _| 0.5);
        // A 2x squeeze at 100% down: each stored pixel is two framebuffer
        // pixels wide, so 600 px across show 300 stored columns.
        let squeezed = Placement {
            origin: [0., 0.],
            zoom: 1.,
            aspect: 2.,
        };
        assert_eq!(squeezed.scale(), [2., 1.]);
        // Framebuffer points map back to stored pixels.
        assert_eq!(squeezed.image_point([601., 40.]), [300.5, 40.]);
        let quads = layout(&v, squeezed, [0., 0., 600., 400.]);
        assert_eq!(quads.len(), 1);
        assert_eq!(quads[0].screen, [0., 0., 1024., 512.]);
        assert_eq!(quads[0].source, [0., 0., 512., 512.]);
        // The level follows the magnified axis: 0.4 down is 0.8 across,
        // still level 0, where a square view at 0.4 drops to level 1.
        let fit = Placement {
            origin: [0., 0.],
            zoom: 0.4,
            aspect: 2.,
        };
        assert_eq!(fit.level(v.levels.len()), 0);
        assert_eq!(Placement { aspect: 1., ..fit }.level(v.levels.len()), 1);
        // A ratio below 1 narrows the columns instead.
        let narrow = Placement {
            origin: [10., 0.],
            zoom: 1.,
            aspect: 0.5,
        };
        let quads = layout(&v, narrow, [0., 0., 2000., 100.]);
        assert_eq!(quads.last().unwrap().screen[2], 10. + 1500. * 0.5);
    }
    /// A device for presentation tests, or None when no adapter exists
    /// (VKRAW_REQUIRE_VULKAN=1 turns that into a failure).
    fn device() -> Option<(wgpu::Device, wgpu::Queue, String)> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok();
        let Some(adapter) = adapter else {
            assert!(
                std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
                "no GPU adapter for the presentation readback test"
            );
            eprintln!("skipping presentation readback: no GPU adapter");
            return None;
        };
        let name = format!("{:?}", adapter.get_info());
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        Some((device, queue, name))
    }
    /// Render `view` at 100% into a `format` target and read the RGBA bytes.
    fn readback(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        view: &ViewImage,
        display: Display,
        placement: Placement,
        size: [u32; 2],
    ) -> Vec<[u8; 4]> {
        readback_lut(device, queue, format, view, display, None, placement, size)
    }
    /// [`readback`] through a LUT.
    #[allow(clippy::too_many_arguments)]
    fn readback_lut(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        view: &ViewImage,
        display: Display,
        lut: Option<&ViewerLut>,
        placement: Placement,
        size: [u32; 2],
    ) -> Vec<[u8; 4]> {
        let mut renderer = ImageRenderer::new(device, format);
        assert_eq!(renderer.srgb_target(), format.is_srgb());
        let quads = layout(view, placement, [0., 0., size[0] as f32, size[1] as f32]);
        renderer.prepare(
            device,
            queue,
            Frame {
                screen: size,
                view,
                image_id: (1, 0),
                comparison_image: None,
                quads: &quads,
                display,
                lut,
                correction: None,
            },
        );
        read_prepared(device, queue, format, &renderer, size)
    }
    /// The correction reaches the pixels before the channel view and exposure,
    /// and is dropped once the develop arrives.
    #[test]
    fn a_colour_correction_applies_to_the_linear_samples() {
        let Some((device, queue, _)) = device() else {
            return;
        };
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let view = view(2, 2, |_, _| 0.25);
        let size = [2, 2];
        let placement = Placement {
            origin: [0., 0.],
            zoom: 1.,
            aspect: 1.,
        };
        let display = Display {
            exposure: 1.,
            gamma: 1.,
            tonescale: false,
            ..Default::default()
        };
        let quads = layout(&view, placement, [0., 0., 2., 2.]);
        let mut renderer = ImageRenderer::new(&device, format);
        let mut draw = |correction| {
            renderer.prepare(
                &device,
                &queue,
                Frame {
                    screen: size,
                    view: &view,
                    image_id: (1, 0),
                    comparison_image: None,
                    quads: &quads,
                    display,
                    lut: None,
                    correction,
                },
            );
            read_prepared(&device, &queue, format, &renderer, size)[0]
        };
        let close = |pixel: [u8; 4], expected: [f32; 3]| {
            for c in 0..3 {
                let target = expected[c] * 255.;
                assert!(
                    (f32::from(pixel[c]) - target).abs() <= 1.,
                    "{pixel:?} {expected:?}"
                );
            }
        };
        // 0.25 one stop up is 0.5.
        let plain = draw(None);
        close(plain, [0.5; 3]);
        let corrected = draw(Some(Correction([
            [1.5, 0., 0.],
            [0., 0.5, 0.],
            [0.25, 0., 0.25],
        ])));
        close(corrected, [0.75, 0.25, 0.25]);
        assert_eq!(draw(None)[..3], plain[..3]);
    }
    /// Read the currently prepared renderer without creating a new tile cache.
    fn read_prepared(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        renderer: &ImageRenderer,
        size: [u32; 2],
    ) -> Vec<[u8; 4]> {
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target.create_view(&Default::default());
        let row = (size[0] * 4).next_multiple_of(256);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * size[1]) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            renderer.paint(&mut pass, size);
        }
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            target.size(),
        );
        queue.submit([encoder.finish()]);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = buffer.slice(..).get_mapped_range();
        let mut pixels = Vec::new();
        for y in 0..size[1] {
            for x in 0..size[0] {
                let i = (y * row + x * 4) as usize;
                pixels.push([data[i], data[i + 1], data[i + 2], data[i + 3]]);
            }
        }
        pixels
    }
    #[test]
    fn snapshot_switch_first_frame_matches_fully_prepared_pixels() {
        let Some((device, queue, _)) = device() else {
            return;
        };
        // 20 visible full-resolution tiles exceed one upload pass. A one-pixel
        // checker makes a coarse fallback visibly different from the image.
        let (width, height) = (TILE * 5, TILE * 4);
        let a = view(
            width,
            height,
            |x, y| if (x + y) % 2 == 0 { 0.125 } else { 0.875 },
        );
        let b = view(
            width,
            height,
            |x, y| if (x + y) % 2 == 0 { 0.25 } else { 0.75 },
        );
        let size = [width as u32, height as u32];
        let placement = Placement {
            origin: [0., 0.],
            zoom: 1.,
            aspect: 1.,
        };
        let quads = layout(&a, placement, [0., 0., width as f32, height as f32]);
        let display = Display {
            gamma: 1.,
            tonescale: false,
            ..Default::default()
        };
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let mut renderer = ImageRenderer::new(&device, format);
        let prepare = |renderer: &mut ImageRenderer, view, image_id| {
            renderer.prepare(
                &device,
                &queue,
                Frame {
                    screen: size,
                    view,
                    image_id,
                    comparison_image: Some(if image_id == (1, 0) { (2, 0) } else { (1, 0) }),
                    quads: &quads,
                    display,
                    lut: None,
                    correction: None,
                },
            );
        };
        for (view, id) in [(&a, (1, 0)), (&b, (2, 0))] {
            for _ in 0..3 {
                prepare(&mut renderer, view, id);
                if !renderer.pending {
                    break;
                }
            }
            assert!(
                !renderer.pending,
                "fixture must finish loading before comparing"
            );
            if id == (1, 0) {
                // Establish a GPU reference, not just expected cache bookkeeping.
                let pixels = read_prepared(&device, &queue, format, &renderer, size);
                assert!(pixels.iter().all(|p| p[0] == 32 || p[0] == 223));
            }
        }
        // Switching back to the previously displayed image must be complete
        // on the first presentation, rather than revealing coarse tile blocks.
        prepare(&mut renderer, &a, (1, 0));
        let pixels = read_prepared(&device, &queue, format, &renderer, size);
        let coarse_pixels = pixels.iter().filter(|p| p[0] != 32 && p[0] != 223).count();
        assert_eq!(
            coarse_pixels, 0,
            "first snapshot frame exposes coarse blocks; pending={}",
            renderer.pending
        );
        // Force room for only one complete preview. Comparisons must still
        // draw complete first frames after the inactive tiles are evicted.
        renderer.budget = renderer.resident_bytes() / 2;
        prepare(&mut renderer, &a, (1, 0));
        assert!(renderer.resident_bytes() <= renderer.budget);
        for (view, id, low, high) in [(&b, (2, 0), 64, 191), (&a, (1, 0), 32, 223)] {
            prepare(&mut renderer, view, id);
            assert!(
                !renderer.pending,
                "cold comparison must finish before presentation"
            );
            assert!(renderer.resident_bytes() <= renderer.budget);
            let pixels = read_prepared(&device, &queue, format, &renderer, size);
            let incorrect = pixels
                .iter()
                .filter(|p| p[0] != low && p[0] != high)
                .count();
            assert_eq!(
                incorrect, 0,
                "cold comparison {id:?} exposes partial or wrong-image tiles"
            );
        }
        // Ordinary first previews keep the bounded progressive upload path.
        renderer.clear();
        renderer.prepare(
            &device,
            &queue,
            Frame {
                screen: size,
                view: &a,
                image_id: (3, 0),
                comparison_image: None,
                quads: &quads,
                display,
                lut: None,
                correction: None,
            },
        );
        assert!(renderer.pending);
    }
    #[test]
    fn a_new_frame_replaces_the_shown_one_without_coarse_blocks() {
        let Some((device, queue, _)) = device() else {
            return;
        };
        // 20 visible full-resolution tiles exceed one upload pass; a one-pixel
        // checker makes a coarse fallback visibly different from the image.
        let (width, height) = (TILE * 5, TILE * 4);
        let checker = |low, high| {
            view(
                width,
                height,
                move |x, y| {
                    if (x + y) % 2 == 0 { low } else { high }
                },
            )
        };
        let (a, b) = (checker(0.125, 0.875), checker(0.25, 0.75));
        let size = [width as u32, height as u32];
        let placement = Placement {
            origin: [0., 0.],
            zoom: 1.,
            aspect: 1.,
        };
        let quads = layout(&a, placement, [0., 0., width as f32, height as f32]);
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let mut renderer = ImageRenderer::new(&device, format);
        let mut prepare = |view, image_id| {
            renderer.prepare(
                &device,
                &queue,
                Frame {
                    screen: size,
                    view,
                    image_id,
                    comparison_image: None,
                    quads: &quads,
                    display: Display {
                        gamma: 1.,
                        tonescale: false,
                        ..Default::default()
                    },
                    lut: None,
                    correction: None,
                },
            );
            (
                renderer.pending,
                read_prepared(&device, &queue, format, &renderer, size),
                renderer.created,
            )
        };
        // The first frame loads progressively.
        assert!(prepare(&a, (1, 0)).0);
        let created = loop {
            let (pending, _, created) = prepare(&a, (1, 0));
            if !pending {
                break created;
            }
        };
        // The clip's next frame is complete on its first presentation, and
        // written into the previous frame's textures.
        let (pending, pixels, now) = prepare(&b, (1, 1));
        let wrong = pixels.iter().filter(|p| p[0] != 64 && p[0] != 191).count();
        assert!(!pending);
        assert_eq!(wrong, 0, "the next frame exposes coarse or stale tiles");
        assert_eq!(now, created, "textures were not reused");
    }
    #[test]
    fn presented_framebuffer_values_follow_the_display_formula() {
        let Some((device, queue, adapter)) = device() else {
            return;
        };
        eprintln!("presentation readback on {adapter}");
        // Negative, zero, dark (distinguishes 2.2 from sRGB), mid, HDR, NaN.
        let samples = [-0.5f32, 0., 0.001, 0.01, 0.18, 0.5, 0.9, 1., 4., f32::NAN];
        let view = view(samples.len(), 1, |x, _| samples[x]);
        let at_100 = Placement {
            origin: [0., 0.],
            zoom: 1.,
            aspect: 1.,
        };
        for format in [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ] {
            for gamma in [0.2f32, 1., 2.2, 4.] {
                for exposure in [0f32, -2., 1.] {
                    for tonescale in [false, true] {
                        let display = Display {
                            exposure,
                            gamma,
                            channels: vkraw_app::display::Channels::Rgb,
                            tonescale,
                            ..Default::default()
                        };
                        let pixels = readback(
                            &device,
                            &queue,
                            format,
                            &view,
                            display,
                            at_100,
                            [samples.len() as u32, 1],
                        );
                        for (x, &l) in samples.iter().enumerate() {
                            let p = pixels[x];
                            if !l.is_finite() {
                                assert!(p[0] == p[2] && p[1] == 0, "marker for NaN at {x}: {p:?}");
                                continue;
                            }
                            let d = display.encode(l).unwrap();
                            let expected = (d * 255.).round() as i32;
                            for &v in &p[..3] {
                                assert!(
                                    (v as i32 - expected).abs() <= 1,
                                    "{format:?} tonescale={tonescale} G={gamma} E={exposure} L={l}: got {v} want {expected}"
                                );
                            }
                            assert_eq!(p[3], 255, "opaque");
                        }
                    }
                }
            }
        }
        // 0.001 at gamma 2.2 is 11 codes from the piecewise sRGB value.
        let pixels = readback(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            &view,
            Display::default(),
            at_100,
            [samples.len() as u32, 1],
        );
        let srgb = (vkraw_app::display::linear_to_srgb(0.001) * 255.).round() as i32;
        assert!((pixels[2][0] as i32 - srgb).abs() > 5);
    }
    #[test]
    fn presented_lut_values_follow_the_lut_formula() {
        use vkraw_core::color::{
            cube::Cube,
            curve::{Curve, CurveTable},
        };
        let Some((device, queue, adapter)) = device() else {
            return;
        };
        eprintln!("LUT readback on {adapter}");
        // A smooth, channel-mixing 9-point LUT over a domain wider than [0, 1].
        let n = 9;
        let mut text =
            format!("DOMAIN_MIN -0.1 -0.1 -0.1\nDOMAIN_MAX 1.1 1.1 1.1\nLUT_3D_SIZE {n}\n");
        for i in 0..n * n * n {
            let [r, g, b] =
                [i % n, i / n % n, i / (n * n)].map(|v| -0.1 + 1.2 * v as f32 / (n - 1) as f32);
            let out = [
                (0.8 * r + 0.2 * g * g).clamp(0., 1.),
                (g * g * 0.9 + 0.1 * b).clamp(0., 1.),
                (b.max(0.).sqrt() * 0.7 + 0.3 * r * g).clamp(0., 1.),
            ];
            text += &format!("{} {} {}\n", out[0], out[1], out[2]);
        }
        let lut = ViewerLut::new(
            vkraw_core::color::colorspace::Colorspace::by_id("awg3-logc3").unwrap(),
            Transform {
                curve: CurveTable::new(Curve::LogC3),
                cube: Some(Cube::parse(&text).unwrap()),
            },
        );
        // Colourful samples spanning shadows to HDR, and a NaN.
        let samples: Vec<[f32; 3]> = vec![
            [0., 0., 0.],
            [0.001, 0.02, 0.4],
            [0.18, 0.18, 0.18],
            [0.9, 0.05, 0.3],
            [3., 8., 0.6],
            [-0.2, 0.5, 40.],
            [f32::NAN, 0., 0.],
        ];
        let size = Size::new(samples.len(), 1).unwrap();
        let planes = [0, 1, 2].map(|c| Plane::from_fn(size, |x, _| samples[x][c]));
        let view = ViewImage::from_developed(DevelopedFrame {
            pixels: DevelopedPixels::Rgb(RgbImage::from_planes(planes).unwrap()),
            crop: Rect::full(size),
            applied_orientation: Orientation(1),
            pixel_aspect: None,
            metadata: Metadata::new(),
            output_gamut: None,
            demosaic_time: Default::default(),
            color_time: Default::default(),
            highlight_time: None,
            warnings: Vec::new(),
            trace: Default::default(),
        })
        .unwrap();
        let at_100 = Placement {
            origin: [0., 0.],
            zoom: 1.,
            aspect: 1.,
        };
        for format in [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ] {
            for (exposure, gamma, lut_gamma, tonescale) in [
                (0., 2.2, 1., true),
                (1.5, 2.2, 1.6, false),
                (-2., 1., 0.7, false),
            ] {
                let display = Display {
                    exposure,
                    gamma,
                    lut_gamma,
                    tonescale,
                    ..Default::default()
                };
                let pixels = readback_lut(
                    &device,
                    &queue,
                    format,
                    &view,
                    display,
                    Some(&lut),
                    at_100,
                    [samples.len() as u32, 1],
                );
                for (x, &rgb) in samples.iter().enumerate() {
                    let p = pixels[x];
                    let Some(d) = display.encode_lut(rgb, &lut.transform) else {
                        assert!(p[0] == p[2] && p[1] == 0, "marker for NaN at {x}: {p:?}");
                        continue;
                    };
                    for c in 0..3 {
                        let expected = (d[c] * 255.).round() as i32;
                        assert!(
                            (p[c] as i32 - expected).abs() <= 1,
                            "{format:?} E={exposure} G={gamma} sample {x} channel {c}: got {} want {expected}",
                            p[c]
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn presented_channels_and_downsampling_use_linear_data() {
        let Some((device, queue, _)) = device() else {
            return;
        };
        let size = Size::new(4, 2).unwrap();
        // Alternating 0 and 1 columns: a 50% downsample averages to 0.5
        // in linear light before encoding.
        let planes = [0.25f32, 1., 0.5]
            .map(|scale| Plane::from_fn(size, move |x, _| if x % 2 == 0 { 0. } else { scale }));
        let view = ViewImage::from_developed(DevelopedFrame {
            pixels: DevelopedPixels::Rgb(RgbImage::from_planes(planes).unwrap()),
            crop: Rect::full(size),
            applied_orientation: Orientation(1),
            pixel_aspect: None,
            metadata: Metadata::new(),
            output_gamut: None,
            demosaic_time: Default::default(),
            color_time: Default::default(),
            highlight_time: None,
            warnings: Vec::new(),
            trace: Default::default(),
        })
        .unwrap();
        let display = Display {
            gamma: 1.,
            tonescale: false,
            channels: vkraw_app::display::Channels::Green,
            ..Default::default()
        };
        let pixels = readback(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            &view,
            display,
            Placement {
                origin: [0., 0.],
                zoom: 0.5,
                aspect: 1.,
            },
            [2, 1],
        );
        for p in pixels {
            // Green (1 at odd columns) replicated to grey, averaged to 0.5.
            for &v in &p[..3] {
                assert!((v as i32 - 128).abs() <= 1, "{p:?}");
            }
        }
    }
    /// `view`'s levels as a frame kept on the GPU, as the shared device's
    /// develop leaves it: Rgba16Float, the whole uncropped frame.
    #[cfg(feature = "vulkan")]
    fn resident(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        whole: &ViewImage,
    ) -> vkraw_core::backend::GpuImage {
        let levels: Vec<wgpu::Texture> = whole
            .levels
            .iter()
            .map(|level| {
                let size = wgpu::Extent3d {
                    width: level.width as u32,
                    height: level.height as u32,
                    depth_or_array_layers: 1,
                };
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                let texels: Vec<u16> = level
                    .rgb
                    .iter()
                    .flat_map(|&[r, g, b]| [r, g, b, 1.].map(|v| half::f16::from_f32(v).to_bits()))
                    .collect();
                queue.write_texture(
                    texture.as_image_copy(),
                    bytemuck::cast_slice(&texels),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(size.width * 8),
                        rows_per_image: None,
                    },
                    size,
                );
                texture
            })
            .collect();
        let image = vkraw_app::backend::ResidentImage::new(levels);
        vkraw_core::backend::GpuImage {
            size: image.size(),
            bytes: image.bytes(),
            image: std::sync::Arc::new(image),
        }
    }
    /// A frame kept on the GPU draws from its own levels, offset by the crop,
    /// as the host-tiled frame draws: at 100%, zoomed out and cropped.
    #[cfg(feature = "vulkan")]
    #[test]
    fn a_frame_kept_on_the_gpu_draws_as_its_tiles() {
        let Some((device, queue, _)) = device() else {
            return;
        };
        let sample = |x: usize, y: usize| ((x * 7 + y * 13) % 29) as f32 / 29.;
        let whole = view(700, 300, sample);
        let size = Size::new(700, 300).unwrap();
        let cropped = |crop: Rect| {
            let planes = [0, 1, 2].map(|_| Plane::from_fn(size, sample));
            ViewImage::from_developed(DevelopedFrame {
                pixels: DevelopedPixels::Rgb(RgbImage::from_planes(planes).unwrap()),
                crop,
                applied_orientation: Orientation(1),
                pixel_aspect: None,
                metadata: Metadata::new(),
                output_gamut: None,
                demosaic_time: Default::default(),
                color_time: Default::default(),
                highlight_time: None,
                warnings: Vec::new(),
                trace: Default::default(),
            })
            .unwrap()
        };
        let display = Display {
            gamma: 1.,
            tonescale: false,
            ..Default::default()
        };
        let crop = Rect {
            x: 37,
            y: 11,
            width: 600,
            height: 250,
        };
        for (crop, zoom, screen) in [
            (Rect::full(size), 1., [700, 300]),
            (Rect::full(size), 0.5, [350, 150]),
            (crop, 1., [600, 250]),
        ] {
            let host = cropped(crop);
            let mut kept = cropped(crop);
            for level in &mut kept.levels {
                level.rgb = Vec::new();
            }
            kept.gpu = Some(resident(&device, &queue, &whole));
            let placement = Placement {
                origin: [0., 0.],
                zoom,
                aspect: 1.,
            };
            let format = wgpu::TextureFormat::Rgba8Unorm;
            let expected = readback(&device, &queue, format, &host, display, placement, screen);
            let drawn = readback(&device, &queue, format, &kept, display, placement, screen);
            for (i, (a, b)) in expected.iter().zip(&drawn).enumerate() {
                for c in 0..3 {
                    assert!(
                        (a[c] as i32 - b[c] as i32).abs() <= 1,
                        "{crop:?} at {zoom}: pixel {i} {a:?} vs {b:?}"
                    );
                }
            }
        }
    }
    #[test]
    fn tiles_carry_an_apron_and_mark_nonfinite_samples() {
        let v = view(600, 3, |x, y| match (x, y) {
            (2, 1) => f32::NAN,
            (3, 1) => 1e6,
            _ => x as f32,
        });
        let (w, h, texels) = tile_texels(&v, 0, 1, 0);
        let texels: Vec<f32> = texels
            .into_iter()
            .map(|t| half::f16::from_bits(t).to_f32())
            .collect();
        assert_eq!((w, h), (600 - 512 + 2, 5));
        // Left apron repeats column 511; right apron clamps at the edge.
        assert_eq!(texels[4 + 4 * w as usize], 512.);
        assert_eq!(texels[4 * w as usize], 511.);
        let (w, _, texels) = tile_texels(&v, 0, 0, 0);
        let texels: Vec<f32> = texels
            .into_iter()
            .map(|t| half::f16::from_bits(t).to_f32())
            .collect();
        let marker = (2 * w as usize + 3) * 4;
        assert_eq!(texels[marker + 3], 0., "alpha marks NaN");
        assert_eq!(texels[marker + 4], 65504., "beyond half range clamps");
    }
}
