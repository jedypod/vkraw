// A decoder's RGB plane normalized in place as the host normalizes it:
// (v - black) / range.
struct Params {
    count: u32,
    // Invocations per row of workgroups.
    row: u32,
    black: f32,
    range: f32,
}
@group(0) @binding(0) var<storage, read_write> plane: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;

@compute @workgroup_size(256)
fn normalize(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.y * params.row + id.x;
    if (i >= params.count) {
        return;
    }
    plane[i] = (plane[i] - params.black) / params.range;
}
