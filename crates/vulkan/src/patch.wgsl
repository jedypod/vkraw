// Scatter a patch into a resident mosaic: sample sites[i] becomes values[i].
// Samples move as bit patterns, so the copy is exact for every f32.
struct Params {
    count: u32,
    // Invocations per row of workgroups.
    row: u32,
    _pad0: u32,
    _pad1: u32,
}
@group(0) @binding(0) var<storage, read_write> mosaic: array<u32>;
@group(0) @binding(1) var<storage, read> sites: array<u32>;
@group(0) @binding(2) var<storage, read> values: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn scatter(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.y * params.row + id.x;
    if (i >= params.count) {
        return;
    }
    let site = sites[i];
    if (site < arrayLength(&mosaic)) {
        mosaic[site] = values[i];
    }
}
