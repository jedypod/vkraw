//! Device DMOD for X-Trans: the CPU port's passes, tables and borders on the
//! padded domain, with the six Δ planes recomputed inside the blend.
use crate::{Readback, Tail, VulkanBackend, mlri};
use anyhow::{Result, ensure};
use vkraw_core::{
    algorithms::DeviceTables,
    image::{CfaImage, CfaPattern, Size, XTransPattern},
};

pub(crate) struct Pipelines {
    layout: wgpu::BindGroupLayout,
    pad: wgpu::ComputePipeline,
    blend: wgpu::ComputePipeline,
    chroma: wgpu::ComputePipeline,
    assemble: wgpu::ComputePipeline,
}
/// `module` with the table layout and the shared declarations before it.
fn source(module: &str) -> String {
    let constants: String = DeviceTables::LAYOUT
        .iter()
        .map(|(name, value)| format!("const {name}:u32 = {value}u;\n"))
        .collect();
    format!("{constants}{}\n{module}", include_str!("dmodx_common.wgsl"))
}
/// The canonical phase of `pattern` (the least of its 36 shifts by name) and
/// the origin of `pattern` in it, so tiles of one frame share their tables.
pub(crate) fn canonical(pattern: XTransPattern) -> (XTransPattern, [u32; 2]) {
    let shifts = (0..36).map(|i| (i % 6, i / 6));
    let (x, y) = shifts
        .min_by_key(|&(x, y)| pattern.shifted(x, y).name())
        .unwrap_or_default();
    (
        pattern.shifted(x, y),
        [((6 - x) % 6) as u32, ((6 - y) % 6) as u32],
    )
}
impl Pipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        // The tables (read only), the frame, six planes and the parameters.
        let layout = mlri::layout(device, 8);
        let [pad, blend, chroma, assemble] = mlri::pipelines(
            device,
            &layout,
            &source(include_str!("dmodx.wgsl")),
            ["pad", "blend", "chroma", "assemble"],
        );
        Self {
            layout,
            pad,
            blend,
            chroma,
            assemble,
        }
    }
    /// The padded plane's bytes for a frame of `size`.
    pub(crate) fn plane_bytes(size: Size) -> Option<u64> {
        let border = 2 * DeviceTables::PAD;
        let pixels = (size.width.checked_add(border)? as u64)
            .checked_mul(size.height.checked_add(border)? as u64)?;
        pixels.checked_mul(4)
    }
    pub(crate) fn execute<D>(
        &self,
        state: &crate::State,
        backend: &VulkanBackend,
        input: &CfaImage<D>,
        bytes: u64,
        tail: Tail<'_>,
    ) -> Result<Readback> {
        let size = input.size();
        let CfaPattern::XTrans(pattern) = input.pattern else {
            anyhow::bail!("DMOD's X-Trans form needs an X-Trans sensor");
        };
        let period = XTransPattern::PERIOD;
        ensure!(
            size.width >= period && size.height >= period,
            "DMODX needs at least {period}x{period} pixels"
        );
        let (base, [ox, oy]) = canonical(pattern);
        let tables = DeviceTables::new(base)?;
        let border = 2 * DeviceTables::PAD;
        let (pw, ph) = ((size.width + border) as u32, (size.height + border) as u32);
        let plane = Self::plane_bytes(size).ok_or_else(|| anyhow::anyhow!("GPU size overflow"))?;
        let allocating = backend.profile_allocation_started();
        let raw = backend.workspace_upload(
            state,
            "X-Trans",
            bytemuck::cast_slice(input.samples()),
            // Blue is read back from it.
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let table = backend.workspace_upload(
            state,
            "DMODX tables",
            bytemuck::cast_slice(&tables.data),
            wgpu::BufferUsages::STORAGE,
        );
        // The padded mosaic and five planes: x[0] green, x[1] and x[3] the
        // sides' R − G and B − G, x[2] red, x[4] the share and then green.
        let buffers: Vec<wgpu::Buffer> = (0..6)
            .map(|_| {
                backend.workspace_buffer(
                    state,
                    "DMODX plane",
                    plane,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                )
            })
            .collect();
        let (mosaic, x) = (&buffers[0], &buffers[1..]);
        let uniform = backend.workspace_upload(
            state,
            "DMODX parameters",
            bytemuck::cast_slice(&[size.width as u32, size.height as u32, pw, ph, ox, oy]),
            wgpu::BufferUsages::UNIFORM,
        );
        let frame = mlri::group(
            backend,
            state,
            &self.layout,
            &[
                &table, &raw, mosaic, &x[0], &x[1], &x[2], &x[3], &x[4], &uniform,
            ],
        );
        backend.record_profile_allocation(allocating);
        let mut encoder = backend
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("DMODX stages"),
            });
        backend.begin_profiled_encoder(&mut encoder);
        backend.forward_transfer(state, &mut encoder, &raw, size, tail.transfer);
        let encoder_ref = &mut encoder;
        let mut run = |name: &str, pipeline, group, groups| {
            let stage = backend.profile_stage_started(encoder_ref, || name.to_owned());
            dispatch(encoder_ref, pipeline, group, groups);
            backend.profile_stage_finished(encoder_ref, stage);
        };
        let padded = [pw.div_ceil(16), ph.div_ceil(16)];
        run("pad", &self.pad, &frame, padded);
        run("blend", &self.blend, &frame, padded);
        run("chroma", &self.chroma, &frame, padded);
        let output = [size.width, size.height].map(|n| (n as u32).div_ceil(16));
        run("assemble", &self.assemble, &frame, output);
        backend.read_rgb(state, encoder, [&x[2], &x[4], &raw], size, bytes, tail)
    }
}

fn dispatch(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    bindings: &wgpu::BindGroup,
    [x, y]: [u32; 2],
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("DMODX"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bindings, &[]);
    pass.dispatch_workgroups(x, y, 1);
}
