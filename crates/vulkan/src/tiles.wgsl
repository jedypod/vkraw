// The tiles of a parked mosaic, or of parked RGB planes, a highlight method
// reads. `mark`: a bit per `tile`-square tile holding a sample above its
// threshold (mask cleared beforehand): a mosaic's 2x2 phase's, or each RGB
// plane's own, a tile marked by any plane. `gather`: the samples of the
// listed tiles, tile after tile, rows of `tile` (0 past the frame's edge),
// plane after plane. The planes start `offset` words into the buffer.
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
    // 1 for a mosaic, 3 for RGB.
    planes: u32,
    offset: u32,
    thresholds: vec4<f32>,
}
@group(0) @binding(0) var<storage, read> mosaic: array<f32>;
@group(0) @binding(1) var<storage, read_write> mask: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> list: array<u32>;
@group(0) @binding(3) var<storage, read_write> gathered: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(256)
fn mark(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = id.y * params.row + id.x;
    let n = params.width * params.height;
    if (k >= n * params.planes) {
        return;
    }
    let c = k / n;
    let p = k % n;
    let x = p % params.width;
    let y = p / params.width;
    var threshold = params.thresholds[c];
    if (params.planes == 1u) {
        threshold = params.thresholds[(y & 1u) * 2u + (x & 1u)];
    }
    if (mosaic[params.offset + k] > threshold) {
        let t = (y / params.tile) * params.tiles_x + x / params.tile;
        atomicOr(&mask[t / 32u], 1u << (t % 32u));
    }
}

@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = id.y * params.row + id.x;
    let area = params.tile * params.tile;
    let per_plane = params.listed * area;
    if (k >= per_plane * params.planes) {
        return;
    }
    let c = k / per_plane;
    let j = k % per_plane;
    let t = list[j / area];
    let i = j % area;
    let x = (t % params.tiles_x) * params.tile + i % params.tile;
    let y = (t / params.tiles_x) * params.tile + i / params.tile;
    var v = 0.0;
    if (x < params.width && y < params.height) {
        v = mosaic[params.offset + c * params.width * params.height + y * params.width + x];
    }
    gathered[k] = v;
}
