//! Device DMOD-X: the CPU port's passes, tables and borders on the padded
//! domain, with the six Δ planes recomputed inside the blend and the FDC-X
//! carriers accumulated one at a time rather than kept.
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
    vertical: wgpu::ComputePipeline,
    energy: wgpu::ComputePipeline,
    accumulate: wgpu::ComputePipeline,
    difference: wgpu::ComputePipeline,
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
/// The workspace identity beyond the algorithm: the buffers and bind groups
/// follow from `hq` and the canonical layout's carrier count.
pub(crate) fn workspace_key(pattern: CfaPattern, hq: bool) -> String {
    match pattern {
        CfaPattern::XTrans(pattern) => format!("hq={hq}:{}", canonical(pattern).0.name()),
        CfaPattern::Bayer(_) => String::new(),
    }
}
impl Pipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        // The tables (read only), seven planes and the parameters.
        let layout = mlri::layout(device, 8);
        let [pad, blend, chroma, assemble] = mlri::pipelines(
            device,
            &layout,
            &source(include_str!("dmodx.wgsl")),
            ["pad", "blend", "chroma", "assemble"],
        );
        let [vertical] = mlri::pipelines(
            device,
            &layout,
            &source(include_str!("dmodx_vertical.wgsl")),
            ["vertical"],
        );
        let [energy, accumulate, difference] = mlri::pipelines(
            device,
            &layout,
            &source(include_str!("dmodx_fdc.wgsl")),
            ["energy", "accumulate", "difference"],
        );
        Self {
            layout,
            pad,
            blend,
            chroma,
            assemble,
            vertical,
            energy,
            accumulate,
            difference,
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
        hq: bool,
        tail: Tail<'_>,
    ) -> Result<Readback> {
        let size = input.size();
        let CfaPattern::XTrans(pattern) = input.pattern else {
            anyhow::bail!("dmodx needs an X-Trans sensor");
        };
        let period = XTransPattern::PERIOD;
        ensure!(
            size.width >= period && size.height >= period,
            "DMOD-X needs at least {period}x{period} pixels"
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
            "DMOD-X tables",
            bytemuck::cast_slice(&tables.data),
            wgpu::BufferUsages::STORAGE,
        );
        // The padded mosaic and seven planes (five without FDC-X): x[0..2]
        // the demodulated rows then green and the sides' R − G, x[2] the
        // energy then the FDC-X difference and red, x[3] B − G, x[4] the
        // share and green, x[3..7] the accumulators.
        let planes = if hq { 8 } else { 6 };
        let buffers: Vec<wgpu::Buffer> = (0..planes)
            .map(|_| {
                backend.workspace_buffer(
                    state,
                    "DMOD-X plane",
                    plane,
                    wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                )
            })
            .collect();
        let (mosaic, x) = (&buffers[0], &buffers[1..]);
        // One parameter block per carrier (the passes over all carriers use
        // the first); `carriers` 0 leaves FDC-X out of the blend.
        let carriers = if hq { tables.carriers } else { 0 };
        let uniforms: Vec<wgpu::Buffer> = (0..carriers.max(1))
            .map(|carrier| {
                backend.workspace_upload(
                    state,
                    "DMOD-X parameters",
                    bytemuck::cast_slice(&[
                        size.width as u32,
                        size.height as u32,
                        pw,
                        ph,
                        ox,
                        oy,
                        carrier as u32,
                        carriers as u32,
                    ]),
                    wgpu::BufferUsages::UNIFORM,
                )
            })
            .collect();
        let main = |uniform: &wgpu::Buffer| {
            mlri::group(
                backend,
                state,
                &self.layout,
                &[
                    &table, &raw, mosaic, &x[0], &x[1], &x[2], &x[3], &x[4], uniform,
                ],
            )
        };
        let frame = main(&uniforms[0]);
        let bands: Vec<_> = (0..carriers)
            .map(|k| {
                let fdc = mlri::group(
                    backend,
                    state,
                    &self.layout,
                    &[
                        &table,
                        &x[0],
                        &x[1],
                        &x[2],
                        &x[3],
                        &x[4],
                        &x[5],
                        &x[6],
                        &uniforms[k],
                    ],
                );
                (main(&uniforms[k]), fdc)
            })
            .collect();
        backend.record_profile_allocation(allocating);
        let mut encoder = backend
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("DMOD-X stages"),
            });
        backend.begin_profiled_encoder(&mut encoder);
        backend.forward_transfer(state, &mut encoder, &raw, size, tail.transfer);
        if hq {
            for accumulator in &x[3..7] {
                encoder.clear_buffer(accumulator, 0, None);
            }
        }
        let encoder_ref = &mut encoder;
        let mut run = |name: &str, pipeline, group, groups| {
            let stage = backend.profile_stage_started(encoder_ref, || name.to_owned());
            dispatch(encoder_ref, pipeline, group, groups);
            backend.profile_stage_finished(encoder_ref, stage);
        };
        let padded = [pw.div_ceil(16), ph.div_ceil(16)];
        run("pad", &self.pad, &frame, padded);
        if hq {
            let ky = |k: usize| tables.data[DeviceTables::carrier(k)].to_bits();
            for (k, (main, fdc)) in bands.iter().enumerate() {
                if k == 0 || ky(k) != ky(k - 1) {
                    run("FDC-X columns", &self.vertical, main, padded);
                }
                run("FDC-X energy", &self.energy, fdc, [pw.div_ceil(256), ph]);
                run("FDC-X accumulate", &self.accumulate, fdc, padded);
            }
            run("FDC-X difference", &self.difference, &bands[0].1, padded);
        }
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
        label: Some("DMOD-X"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bindings, &[]);
    pass.dispatch_workgroups(x, y, 1);
}
