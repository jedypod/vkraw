//! Fixed float32 pipelines and shared compensated arithmetic.
pub(crate) fn source(source: &str) -> String {
    let paired = format!(
        "{}\nfn compensating_one()->f32 {{return bitcast<f32>(0x3f800000u | (params.width>>31));}}",
        include_str!("paired.wgsl")
    );
    source
        .replace("// PAIRED_ARITHMETIC", &paired)
        .replace("// PAIRED_FP32", include_str!("paired.wgsl"))
}
pub(crate) struct BasicPipelines {
    pub gdwi: [wgpu::ComputePipeline; 3],
    pub dwi: [wgpu::ComputePipeline; 3],
}
impl BasicPipelines {
    pub fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> Self {
        let [green, diagonal, axial, dwi_green] = super::gpu::pipelines(
            device,
            layout,
            "GDWI",
            include_str!("gdwi.wgsl"),
            [
                "green_pass",
                "diagonal_pass",
                "axial_pass",
                "dwi_green_pass",
            ],
        );
        Self {
            gdwi: [green, diagonal.clone(), axial.clone()],
            dwi: [dwi_green, diagonal, axial],
        }
    }
}
