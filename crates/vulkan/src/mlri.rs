//! Device-resident MLRI2: ten guided filters, reusable scratch, one RGB readback.
use crate::{
    VulkanBackend,
    gpu::{dispatch, frame_layout, group, pipelines, red_origin, tiles},
};
use anyhow::{Context, Result, ensure};
use vkraw_core::image::CfaImage;
pub(crate) struct MlriPipelines {
    filter_layout: wgpu::BindGroupLayout,
    finish_layout: wgpu::BindGroupLayout,
    filter: [wgpu::ComputePipeline; 8],
    finish: [wgpu::ComputePipeline; 4],
}
impl MlriPipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let filter_layout = frame_layout(device, "MLRI filter", 7);
        let finish_layout = frame_layout(device, "MLRI finish", 5);
        let filter = pipelines(
            device,
            &filter_layout,
            "MLRI filter",
            &crate::shader::source(include_str!("mlri_filter.wgsl")),
            [
                "prepare",
                "laplacians",
                "laplacian_products",
                "moments_horizontal",
                "fit_models",
                "models_horizontal",
                "evaluate",
                "finalize",
            ],
        );

        let finish = pipelines(
            device,
            &finish_layout,
            "MLRI finish",
            &crate::shader::source(include_str!("mlri_finish.wgsl")),
            ["differences", "gradient_sums", "green_pass", "chroma_pass"],
        );
        Self {
            filter_layout,
            finish_layout,
            filter,
            finish,
        }
    }
    pub(crate) fn validate_size(limits: &wgpu::Limits, bytes: u64) -> Result<()> {
        let packed = bytes
            .checked_mul(4)
            .context("guided-filter packed buffer overflow")?;
        ensure!(
            packed <= u64::from(limits.max_storage_buffer_binding_size)
                && packed <= limits.max_buffer_size,
            "guided-filter frame exceeds Vulkan packed storage limit"
        );
        Ok(())
    }
    pub(crate) fn execute<D>(
        &self,
        state: &crate::State,
        backend: &VulkanBackend,
        input: &CfaImage<D>,
        bytes: u64,
        tail: super::Tail<'_>,
    ) -> Result<super::Readback> {
        let size = input.size();
        let width = size.width as u32;
        let height = size.height as u32;
        let mosaic = backend.input_plane(
            state,
            "MLRI Bayer",
            input.samples(),
            wgpu::BufferUsages::STORAGE,
            tail.resident,
        )?;
        let buffer = |multiple| {
            backend.workspace_buffer(
                state,
                "MLRI scratch",
                bytes * multiple,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            )
        };
        // 128 B/pixel of device buffers, plus 12 B/pixel readback. Reused for all
        // ten filters; largest binding is 16 B/pixel (including Sigma fp frames).
        let green = buffer(1);
        let red = buffer(1);
        let blue = buffer(1);
        let scratch = [buffer(4), buffer(4), buffer(4), buffer(4), buffer(4)];
        let tentative = [buffer(1), buffer(1), buffer(1), buffer(1)];
        let differences = [buffer(1), buffer(1)];
        let gradients = [buffer(1), buffer(1)];
        let [red_x, red_y] = red_origin(input.pattern)?;
        let groups = tiles(size.width, size.height);
        let uniform = |direction, color, sample_green, radius| {
            backend.workspace_upload(
                state,
                "MLRI parameters",
                bytemuck::cast_slice(&[
                    width,
                    height,
                    red_x,
                    red_y,
                    direction,
                    color,
                    sample_green,
                    radius,
                ]),
                wgpu::BufferUsages::UNIFORM,
            )
        };
        let mut encoder = backend
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("MLRI stages"),
            });
        backend.begin_profiled_encoder(state, &mut encoder);
        backend.correct_mosaic(state, &mut encoder, &mosaic, size, tail.mosaic)?;
        backend.forward_transfer(state, &mut encoder, &mosaic, size, tail.transfer);
        let filter = |encoder: &mut wgpu::CommandEncoder,
                      direction,
                      color,
                      sample_green,
                      radius,
                      output: &wgpu::Buffer| {
            let allocating = backend.profile_allocation_started(state);
            let uniform = uniform(direction, color, sample_green, radius);
            let bindings = group(
                backend,
                state,
                &self.filter_layout,
                "MLRI filter",
                &[
                    &mosaic,
                    &green,
                    &scratch[0],
                    &scratch[1],
                    &scratch[2],
                    &scratch[3],
                    &scratch[4],
                    output,
                    &uniform,
                ],
            );
            backend.record_profile_allocation(state, allocating);
            for pipeline in &self.filter {
                dispatch(encoder, "MLRI", pipeline, &bindings, &[], groups);
            }
        };
        for direction in 0..2 {
            for (slot, (color, sample_green)) in
                [(0, 0), (0, 1), (2, 0), (2, 1)].into_iter().enumerate()
            {
                filter(
                    &mut encoder,
                    direction,
                    color,
                    sample_green,
                    3,
                    &tentative[slot],
                );
            }
            let allocating = backend.profile_allocation_started(state);
            let uniform = uniform(direction, 0, 0, 3);
            let bindings = group(
                backend,
                state,
                &self.finish_layout,
                "MLRI finish",
                &[
                    &mosaic,
                    &tentative[0],
                    &tentative[1],
                    &tentative[2],
                    &tentative[3],
                    &differences[direction as usize],
                    &uniform,
                ],
            );
            backend.record_profile_allocation(state, allocating);
            dispatch(
                &mut encoder,
                "MLRI",
                &self.finish[0],
                &bindings,
                &[],
                groups,
            );
        }
        let allocating = backend.profile_allocation_started(state);
        let parameters = uniform(0, 0, 0, 3);
        let bindings = group(
            backend,
            state,
            &self.finish_layout,
            "MLRI finish",
            &[
                &mosaic,
                &differences[0],
                &differences[1],
                &gradients[0],
                &gradients[1],
                &green,
                &parameters,
            ],
        );
        backend.record_profile_allocation(state, allocating);
        dispatch(
            &mut encoder,
            "MLRI",
            &self.finish[1],
            &bindings,
            &[],
            groups,
        );
        dispatch(
            &mut encoder,
            "MLRI",
            &self.finish[2],
            &bindings,
            &[],
            groups,
        );
        for (color, output) in [(0, &red), (2, &blue)] {
            filter(&mut encoder, 2, color, 0, 5, &tentative[0]);
            let allocating = backend.profile_allocation_started(state);
            let uniform = uniform(2, color, 0, 5);
            let bindings = group(
                backend,
                state,
                &self.finish_layout,
                "MLRI finish",
                &[
                    &mosaic,
                    &tentative[0],
                    &tentative[1],
                    &tentative[2],
                    &tentative[3],
                    output,
                    &uniform,
                ],
            );
            backend.record_profile_allocation(state, allocating);
            dispatch(
                &mut encoder,
                "MLRI",
                &self.finish[3],
                &bindings,
                &[],
                groups,
            );
        }
        backend.read_rgb(state, encoder, [&red, &green, &blue], size, bytes, tail)
    }
}
