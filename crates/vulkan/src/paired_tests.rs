//! Hardware regression for cancellation in a constant regression guide.
use super::*;

#[test]
fn paired_flat_guide_statistics() {
    // This path must work on devices with no shader-f64 support.
    let gpu = match pollster::block_on(VulkanBackend::initialize(None)) {
        Ok(gpu) => gpu,
        Err(error) => {
            assert!(
                std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(),
                "{error:#}"
            );
            return;
        }
    };
    // Only the timestamp features are requested, never shader f64.
    assert!(
        (gpu.device.features()
            - (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS))
            .is_empty()
    );
    let guides = [0.03_f32, 0.3, -0.13, 0.5, 4.0];
    let mut expected = Vec::new();
    let mut values = Vec::new();
    for guide in guides {
        let g = f64::from(guide);
        let targets = [g, g, g, g, f64::from(guide + 0.27)];
        let sp: f64 = targets.iter().sum();
        let spp: f64 = targets.iter().map(|v| v * v).sum();
        let mp = sp / 5.;
        expected.push([g, mp, 0., 0., spp / 5. - mp * mp]);
        for moment in [g * 5., sp, g * g * 5., g * sp, spp] {
            let hi = moment as f32;
            values.extend([hi, (moment - f64::from(hi)) as f32]);
        }
    }
    let guard = gpu.lock_state("test");
    let state: &crate::State = &guard;
    state.borrow_mut().open_test_frame();
    let input = gpu.workspace_upload(
        state,
        "paired moments",
        bytemuck::cast_slice(&values),
        wgpu::BufferUsages::STORAGE,
    );
    let bytes = (expected.len() * 5 * 8) as u64;
    let output = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("paired statistics"),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let parameters = gpu.workspace_upload(
        state,
        "paired parameters",
        bytemuck::cast_slice(&[128_u32, 0, 0, 0]),
        wgpu::BufferUsages::UNIFORM,
    );
    let source = format!(
        "{}\n{}\n{}",
        include_str!("paired.wgsl"),
        include_str!("statistics.wgsl"),
        r#"
struct Params {width:u32}
@group(0) @binding(0) var<storage,read> input:array<vec2<f32>>;
@group(0) @binding(1) var<storage,read_write> output:array<vec2<f32>>;
@group(0) @binding(2) var<uniform> params:Params;
fn compensating_one()->f32 {return bitcast<f32>(0x3f800000u | (params.width>>31));}
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
    let j=id.x*5;
    let stats=centered_statistics(input[j],input[j+1],input[j+2],input[j+3],input[j+4],5.0);
    for(var k=0u;k<5;k+=1) {output[j+k]=stats[k];}
}
"#
    );
    let module = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("paired regression"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let pipeline = gpu
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: parameters.as_entire_binding(),
            },
        ],
    });
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(expected.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
    gpu.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    rx.recv().unwrap().unwrap();
    let mapped = readback.slice(..).get_mapped_range();
    let actual: &[f32] = bytemuck::cast_slice(&mapped);
    for (case, expected) in expected.into_iter().enumerate() {
        for (field, reference) in expected.into_iter().enumerate() {
            let k = (case * 5 + field) * 2;
            let value = f64::from(actual[k]) + f64::from(actual[k + 1]);
            // Paired arithmetic should retain about 48 bits, even when variance
            // and covariance cancel. Scalar FP32 misses this by several orders.
            let tolerance = 3e-14 * f64::from(guides[case]).powi(2).max(1.);
            assert!(
                (value - reference).abs() < tolerance,
                "guide {} field {field}: {value} vs {reference}",
                guides[case]
            );
        }
    }
}
