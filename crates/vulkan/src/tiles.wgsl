// The tiles of a parked mosaic a highlight method reads. `mark`: a bit per
// `tile`-square tile holding a sample above its 2x2 phase's threshold
// (mask cleared beforehand). `gather`: the samples of the listed tiles,
// tile after tile, rows of `tile` (0 past the mosaic's edge).
struct Params {
    width: u32,
    height: u32,
    tile: u32,
    // Tiles along x.
    tiles_x: u32,
    // Listed tiles (gather).
    listed: u32,
    // Invocations per row of workgroups.
    row: u32,
    _pad0: u32,
    _pad1: u32,
    thresholds: vec4<f32>,
}
@group(0) @binding(0) var<storage, read> mosaic: array<f32>;
@group(0) @binding(1) var<storage, read_write> mask: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> list: array<u32>;
@group(0) @binding(3) var<storage, read_write> gathered: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(256)
fn mark(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = id.y * params.row + id.x;
    if (p >= params.width * params.height) {
        return;
    }
    let x = p % params.width;
    let y = p / params.width;
    if (mosaic[p] > params.thresholds[(y & 1u) * 2u + (x & 1u)]) {
        let t = (y / params.tile) * params.tiles_x + x / params.tile;
        atomicOr(&mask[t / 32u], 1u << (t % 32u));
    }
}

@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = id.y * params.row + id.x;
    let area = params.tile * params.tile;
    if (k >= params.listed * area) {
        return;
    }
    let t = list[k / area];
    let i = k % area;
    let x = (t % params.tiles_x) * params.tile + i % params.tile;
    let y = (t / params.tiles_x) * params.tile + i / params.tile;
    var v = 0.0;
    if (x < params.width && y < params.height) {
        v = mosaic[y * params.width + x];
    }
    gathered[k] = v;
}
