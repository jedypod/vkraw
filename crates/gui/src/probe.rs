//! The pixel inspector's value for a frame kept on the GPU: one texel of its
//! Rgba16Float level 0, read back without blocking the UI. The value arrives
//! a frame or so after the pointer reaches the pixel (after the GPU work
//! queued before it), in half precision.
use std::sync::{Arc, Mutex};
use vkraw_app::{coordinator::ImageId, view::ViewImage};

/// What a read back value belongs to: an image and its level-0 texel.
type Key = (ImageId, [usize; 2]);
/// The latest value read back, with the texel it belongs to.
type Read = Arc<Mutex<Option<(Key, [f32; 3])>>>;

#[derive(Default)]
pub struct TexelProbe {
    /// The texel last asked for.
    asked: Option<Key>,
    read: Read,
}
impl TexelProbe {
    /// The value at level-0 `texel` of `view`'s GPU image, once read back;
    /// asks for it otherwise. A marked (nonfinite) texel reads as NaN.
    pub fn sample(
        &mut self,
        render: &egui_wgpu::RenderState,
        image: ImageId,
        view: &ViewImage,
        texel: [usize; 2],
    ) -> Option<[f32; 3]> {
        let key = (image, texel);
        if let Some((read, rgb)) = *self.read.lock().unwrap()
            && read == key
        {
            return Some(rgb);
        }
        if self.asked != Some(key) {
            self.asked = Some(key);
            request(render, view, key, self.read.clone());
        }
        // Run the callback of a finished copy; never waits.
        let _ = render.device.poll(wgpu::PollType::Poll);
        None
    }
}

/// Copy `key`'s texel into a small buffer and map it; the callback stores
/// the value in `read`.
fn request(render: &egui_wgpu::RenderState, view: &ViewImage, key: Key, read: Read) {
    #[cfg(feature = "vulkan")]
    {
        let Some(image) = view
            .gpu
            .as_ref()
            .and_then(|g| g.image.downcast_ref::<vkraw_app::backend::ResidentImage>())
        else {
            return;
        };
        let device = &render.device;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vkraw inspector texel"),
            size: 8,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let [x, y] = key.1;
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &image.levels[0],
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: x as u32,
                    y: y as u32,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: None,
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        render.queue.submit([encoder.finish()]);
        let mapped = buffer.clone();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                if result.is_err() {
                    return;
                }
                let bytes = mapped.slice(..).get_mapped_range();
                let [r, g, b, a] = std::array::from_fn(|i| {
                    half::f16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]).to_f32()
                });
                drop(bytes);
                mapped.unmap();
                let rgb = if a == 0. { [f32::NAN; 3] } else { [r, g, b] };
                *read.lock().unwrap() = Some((key, rgb));
            });
    }
    #[cfg(not(feature = "vulkan"))]
    let _ = (render, view, key, read);
}
