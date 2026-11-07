// A reduced decode's red, green and blue code planes (two 16-bit codes per
// word, even column low, rows of `stride` codes, `plane_codes` codes per
// plane) to normalized f32 planes of `width` x `height`, as stored: each
// code indexes a table of the host's linearization and normalization, so
// the samples are the host's bit for bit.
struct Params {
    width: u32,
    height: u32,
    stride: u32,
    plane_codes: u32,
    // Invocations per row of workgroups.
    row: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(0) var<storage, read> codes: array<u32>;
@group(0) @binding(1) var<storage, read> table: array<f32>;
@group(0) @binding(2) var<storage, read_write> red: array<f32>;
@group(0) @binding(3) var<storage, read_write> green: array<f32>;
@group(0) @binding(4) var<storage, read_write> blue: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

fn code(c: u32, i: u32) -> u32 {
    let j = c * params.plane_codes + i;
    return (codes[j / 2u] >> (16u * (j & 1u))) & 0xffffu;
}

@compute @workgroup_size(256)
fn levels(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = id.y * params.row + id.x;
    if (p >= params.width * params.height) {
        return;
    }
    let i = (p / params.width) * params.stride + p % params.width;
    red[p] = table[code(0u, i)];
    green[p] = table[code(1u, i)];
    blue[p] = table[code(2u, i)];
}
