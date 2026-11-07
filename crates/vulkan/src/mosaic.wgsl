// A decoder's code values to a normalized mosaic in its orientation: each
// output sensel shows the visible-picture sensel Orientation::source_pixel
// names, whose code (two 16-bit codes per word, even column low, rows of
// `stride` codes) indexes a table of the host's linearization and
// normalization, so the samples are the host's bit for bit.
struct Params {
    count: u32,
    // Invocations per row of workgroups.
    row: u32,
    orientation: u32,
    // The visible picture, as stored.
    width: u32,
    height: u32,
    stride: u32,
    _pad0: u32,
    _pad1: u32,
}
@group(0) @binding(0) var<storage, read> codes: array<u32>;
@group(0) @binding(1) var<storage, read> table: array<f32>;
@group(0) @binding(2) var<storage, read_write> plane: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn mosaic(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = id.y * params.row + id.x;
    if (p >= params.count) {
        return;
    }
    let w = params.width;
    let h = params.height;
    let o = params.orientation;
    var width = w;
    if (o >= 5u) {
        width = h;
    }
    let x = p % width;
    let y = p / width;
    var s = vec2<u32>(x, y);
    switch o {
        case 2u: { s = vec2<u32>(w - 1u - x, y); }
        case 3u: { s = vec2<u32>(w - 1u - x, h - 1u - y); }
        case 4u: { s = vec2<u32>(x, h - 1u - y); }
        case 5u: { s = vec2<u32>(y, x); }
        case 6u: { s = vec2<u32>(y, h - 1u - x); }
        case 7u: { s = vec2<u32>(w - 1u - y, h - 1u - x); }
        case 8u: { s = vec2<u32>(w - 1u - y, x); }
        default: {}
    }
    let i = s.y * params.stride + s.x;
    let code = (codes[i / 2u] >> (16u * (i & 1u))) & 0xffffu;
    plane[p] = table[code];
}
