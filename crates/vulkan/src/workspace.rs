//! One ordered frame workspace. A larger or incompatible frame drops the old
//! allocations before replacement; compatible frames update uniforms in place.
use wgpu::{Buffer, BufferUsages};
#[derive(Default)]
pub(crate) struct Workspace {
    pub algorithm: String,
    pub pixels: usize,
    pub extended_pixels: usize,
    pub reserved: usize,
    pub buffers: Vec<Buffer>,
    pub groups: Vec<wgpu::BindGroup>,
    pub next_buffer: usize,
    pub next_group: usize,
    pub allocations: usize,
    pub reuses: usize,
}
impl Workspace {
    pub fn begin(
        &mut self,
        algorithm: &str,
        pixels: usize,
        extended_pixels: usize,
        reserved: usize,
    ) -> bool {
        // ARI2's extended row arrays depend on aspect ratio too. A smaller
        // frame can have larger padded rows despite a lower total reservation.
        let reuse = self.algorithm == algorithm
            && self.pixels >= pixels
            && self.extended_pixels >= extended_pixels
            && self.reserved >= reserved;
        if !reuse {
            *self = Self {
                algorithm: algorithm.to_owned(),
                pixels,
                extended_pixels,
                reserved,
                ..Default::default()
            };
        }
        self.next_buffer = 0;
        self.next_group = 0;
        self.allocations = 0;
        self.reuses = 0;
        reuse
    }
    pub fn buffer(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        size: u64,
        usage: BufferUsages,
    ) -> Buffer {
        let slot = self.next_buffer;
        self.next_buffer += 1;
        if let Some(buffer) = self.buffers.get(slot) {
            assert!(
                buffer.size() >= size && buffer.usage() == usage,
                "incompatible workspace slot {label}"
            );
            self.reuses += 1;
            return buffer.clone();
        }
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        });
        self.buffers.push(buffer.clone());
        self.allocations += 1;
        buffer
    }
    pub fn group(
        &mut self,
        device: &wgpu::Device,
        descriptor: &wgpu::BindGroupDescriptor<'_>,
    ) -> wgpu::BindGroup {
        let slot = self.next_group;
        self.next_group += 1;
        if let Some(group) = self.groups.get(slot) {
            self.reuses += 1;
            return group.clone();
        }
        let group = device.create_bind_group(descriptor);
        self.groups.push(group.clone());
        self.allocations += 1;
        group
    }
}
