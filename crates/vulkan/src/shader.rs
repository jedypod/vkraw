//! Fixed float32 pipelines and shared compensated arithmetic.
/// `source` with the shared WGSL at its markers: the compensated arithmetic
/// of `paired.wgsl` at `// PAIRED_ARITHMETIC` (the including shader's
/// parameters start with `width`), the statistics built on it at
/// `// CENTERED_STATISTICS`, and the Bayer border and channel helpers at
/// `// BAYER_COMMON`.
pub(crate) fn source(source: &str) -> String {
    let paired = format!(
        "{}\nfn compensating_one()->f32 {{return bitcast<f32>(0x3f800000u | (params.width>>31));}}",
        include_str!("paired.wgsl")
    );
    source
        .replace("// PAIRED_ARITHMETIC", &paired)
        .replace("// CENTERED_STATISTICS", include_str!("statistics.wgsl"))
        .replace("// BAYER_COMMON", include_str!("bayer_common.wgsl"))
}
pub(crate) struct BasicPipelines {
    pub gdwi: [wgpu::ComputePipeline; 3],
    pub dwi: [wgpu::ComputePipeline; 3],
    pub mhc: [wgpu::ComputePipeline; 1],
    pub half: [wgpu::ComputePipeline; 1],
    pub halfcd: [wgpu::ComputePipeline; 1],
}
impl BasicPipelines {
    pub fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> Self {
        let [green, diagonal, axial, dwi_green, mhc] = super::gpu::pipelines(
            device,
            layout,
            "GDWI",
            &source(include_str!("gdwi.wgsl")),
            [
                "green_pass",
                "diagonal_pass",
                "axial_pass",
                "dwi_green_pass",
                "mhc_pass",
            ],
        );
        Self {
            gdwi: [green, diagonal.clone(), axial.clone()],
            dwi: [dwi_green, diagonal, axial],
            mhc: [mhc],
            half: super::gpu::pipelines(
                device,
                layout,
                "Half",
                include_str!("half.wgsl"),
                ["half_pass"],
            ),
            halfcd: super::gpu::pipelines(
                device,
                layout,
                "HalfCD",
                &source(include_str!("halfcd.wgsl")),
                ["halfcd_pass"],
            ),
        }
    }
}
