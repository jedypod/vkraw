// HotPixelFilter_v4: fixed guided R/B and quincunx green, sensor-linear CFA.
struct Params { width: u32, height: u32, green_phase: u32, threshold: f32 }
@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;
const LATTICE = array<vec2<i32>, 8>(
    vec2(-2,0), vec2(2,0), vec2(0,-2), vec2(0,2),
    vec2(-2,-2), vec2(2,-2), vec2(-2,2), vec2(2,2));
const QUINCUNX = array<vec2<i32>, 8>(
    vec2(-2,0), vec2(2,0), vec2(0,-2), vec2(0,2),
    vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));
fn at(p: vec2<i32>, d: vec2<i32>) -> f32 {
    let q = p + d;
    let size = vec2<i32>(i32(params.width), i32(params.height));
    let n = select(q, p - d, (q < vec2(0)) | (q >= size));
    return source[u32(n.y) * params.width + u32(n.x)];
}
fn green_at(p: vec2<i32>, d: vec2<i32>) -> f32 {
    return 0.25 * (at(p, d + vec2(0,-1)) + at(p, d + vec2(0,1))
        + at(p, d + vec2(-1,0)) + at(p, d + vec2(1,0)));
}
fn repair(v: f32, lo: f32, hi: f32) -> f32 {
    let up = sqrt(max(hi, 0.0)) + params.threshold;
    let down = sqrt(max(lo, 0.0)) - params.threshold;
    if v > up * up { return hi; }
    if down > 0.0 && v < down * down { return lo; }
    return v;
}
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= params.width || id.y >= params.height { return; }
    let index = id.y * params.width + id.x;
    let p = vec2<i32>(id.xy);
    let green = ((id.x + id.y + params.green_phase) & 1u) != 0u;
    let v = source[index];
    var values: array<f32,8>;
    var lo = 3.402823466e38;
    var hi = -3.402823466e38;
    for(var i=0u; i<8u; i++) {
        values[i] = at(p, select(LATTICE[i], QUINCUNX[i], green));
        lo = min(lo, values[i]);
        hi = max(hi, values[i]);
    }
    if green || repair(v,lo,hi) == v {
        output[index] = repair(v,lo,hi);
        return;
    }
    let gc = green_at(p, vec2(0));
    var gn: array<f32,8>;
    var sr = 0.0;
    var sg = 0.0;
    for(var i=0u; i<8u; i++) {
        gn[i] = green_at(p,LATTICE[i]);
        sr += values[i];
        sg += gn[i];
    }
    let k = clamp(sr / max(sg,1e-12),0.0,4.0);
    for(var i=0u; i<8u; i++) {
        let prediction = values[i] + k * (gc - gn[i]);
        lo = min(lo,prediction);
        hi = max(hi,prediction);
    }
    output[index] = repair(v,lo,hi);
}
