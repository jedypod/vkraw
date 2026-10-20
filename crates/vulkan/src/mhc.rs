//! One retained MHC frame; replace or drop it before incompatible work/fallback.
use crate::VulkanBackend;
use anyhow::Result;
use vkraw_core::image::{BayerImage, Size};

pub(crate) struct Frame {
    pub size: Size,
    mosaic: wgpu::Buffer,
    uniform: wgpu::Buffer,
    planes: [wgpu::Buffer; 5],
    bindings: wgpu::BindGroup,
    readback: wgpu::Buffer,
}
impl Frame {
    /// Device bytes this frame holds.
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> u64 {
        [&self.mosaic, &self.uniform, &self.readback]
            .into_iter()
            .chain(&self.planes)
            .map(wgpu::Buffer::size)
            .sum()
    }
    fn new(backend: &VulkanBackend, size: Size, bytes: u64) -> Self {
        let buffer = |label, length, usage| {
            backend.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: length,
                usage,
                mapped_at_creation: false,
            })
        };
        let mosaic = buffer(
            "retained MHC Bayer",
            bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let uniform = buffer(
            "retained MHC parameters",
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let planes = std::array::from_fn(|i| {
            buffer(
                "retained MHC planes",
                if i == 1 || i == 2 { 4 } else { bytes },
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            )
        });
        let readback = buffer(
            "retained MHC readback",
            bytes * 3,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let buffers = [
            &mosaic, &planes[0], &planes[1], &planes[2], &planes[3], &planes[4], &uniform,
        ];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bindings = backend
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("retained MHC frame"),
                layout: &backend.layout,
                entries: &entries,
            });
        Self {
            size,
            mosaic,
            uniform,
            planes,
            bindings,
            readback,
        }
    }
}
impl VulkanBackend {
    pub(crate) fn execute_mhc<D>(
        &self,
        state: &crate::State,
        input: &BayerImage<D>,
        bytes: u64,
        tail: super::Tail<'_>,
    ) -> Result<super::Readback> {
        let size = input.size();
        // Take the retained frame out of the device state while it is used;
        // it is retained again only if this execution succeeds.
        let cached = state
            .borrow_mut()
            .mhc
            .take()
            .filter(|f| f.size.pixels() >= size.pixels());
        let reused = cached.is_some();
        {
            // Eight buffers and one binding group form the retained MHC frame.
            let workspace = &mut state.borrow_mut().workspace;
            workspace.allocations += if reused { 0 } else { 9 };
            workspace.reuses += if reused { 9 } else { 0 };
        }
        let frame = cached.unwrap_or_else(|| Frame::new(self, size, bytes));
        self.queue
            .write_buffer(&frame.mosaic, 0, bytemuck::cast_slice(input.samples()));
        let (rx, ry) = (0..2)
            .flat_map(|y| (0..2).map(move |x| (x, y)))
            .find(|&(x, y)| input.pattern.channel(x, y) == 0)
            .unwrap();
        self.queue.write_buffer(
            &frame.uniform,
            0,
            bytemuck::cast_slice(&[size.width as u32, size.height as u32, rx as u32, ry as u32]),
        );
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("MHC") });
        self.begin_profiled_encoder(&mut encoder);
        self.forward_transfer(state, &mut encoder, &frame.mosaic, size, tail.transfer);
        let stage = self.profile_stage_started(&mut encoder, || "mhc/stencil".into());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("MHC"),
                timestamp_writes: None,
            });
            let basic = self
                .basic
                .get_or_init(|| super::shader::BasicPipelines::new(&self.device, &self.layout));
            pass.set_pipeline(&basic.mhc);
            pass.set_bind_group(0, &frame.bindings, &[]);
            pass.dispatch_workgroups(
                (size.width as u32).div_ceil(16),
                (size.height as u32).div_ceil(16),
                1,
            );
        }
        self.profile_stage_finished(&mut encoder, stage);
        let readback = self.read_rgb_buffer(
            state,
            encoder,
            [&frame.planes[3], &frame.planes[0], &frame.planes[4]],
            size,
            bytes,
            Some(&frame.readback),
            tail,
        )?;
        state.borrow_mut().mhc = Some(frame);
        Ok(readback)
    }
}
