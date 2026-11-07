// The CFA clip estimator's samples of a normalized mosaic
// (vkraw_core::highlight::clipping::sample): four per 2x2 block on a stride-8
// grid, in its order (block rows outer, then blocks, then dy, then dx), each
// value with a bit telling whether its 3x3 same-phase patch (+-2) is flat:
// range at most `ranges[channels[phase]]`. Values go to words 0..n as f32
// bits; flags to words n.. (cleared beforehand), bit i % 32 of word i / 32.
struct Params {
    width: u32,
    // Blocks along x and y, and the first block's corner.
    bx: u32,
    by: u32,
    x0: u32,
    y0: u32,
    // Values, so flags start at word n.
    n: u32,
    // Invocations per row of workgroups.
    row: u32,
    _pad: u32,
    ranges: vec4<f32>,
    channels: vec4<u32>,
}
@group(0) @binding(0) var<storage, read> mosaic: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn sample(@builtin(global_invocation_id) id: vec3<u32>) {
    let b = id.y * params.row + id.x;
    if (b >= params.bx * params.by) {
        return;
    }
    let x0 = params.x0 + 8u * (b % params.bx);
    let y0 = params.y0 + 8u * (b / params.bx);
    for (var dy = 0u; dy < 2u; dy++) {
        for (var dx = 0u; dx < 2u; dx++) {
            let x = x0 + dx;
            let y = y0 + dy;
            let value = mosaic[y * params.width + x];
            var low = value;
            var high = value;
            for (var j = 0u; j < 3u; j++) {
                for (var i = 0u; i < 3u; i++) {
                    let v = mosaic[(y + 2u * j - 2u) * params.width + x + 2u * i - 2u];
                    low = min(low, v);
                    high = max(high, v);
                }
            }
            let k = b * 4u + dy * 2u + dx;
            atomicStore(&out[k], bitcast<u32>(value));
            let channel = params.channels[(y & 1u) * 2u + (x & 1u)];
            if (high - low <= params.ranges[channel]) {
                atomicOr(&out[params.n + k / 32u], 1u << (k % 32u));
            }
        }
    }
}
