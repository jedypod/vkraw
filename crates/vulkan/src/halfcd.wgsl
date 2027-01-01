// Half-resolution Bayer colour differences, one thread per output pixel.
struct Params {
    width: u32, height: u32, red_x: u32, red_y: u32
}
@group(0) @binding(0) var<storage,read> mosaic: array<f32>;
@group(0) @binding(1) var<storage,read_write> green: array<f32>;
@group(0) @binding(4) var<storage,read_write> red: array<f32>;
@group(0) @binding(5) var<storage,read_write> blue: array<f32>;
@group(0) @binding(6) var<uniform> params: Params;

// BAYER_COMMON

const GREEN_DETAIL: f32 = 0.5;

fn sample(p: vec2<i32>) -> f32 {
    return mosaic[index(p)];
}

fn difference(p: vec2<i32>) -> f32 {
    let axial = sample(p - vec2(1, 0)) + sample(p + vec2(1, 0))
              + sample(p - vec2(0, 1)) + sample(p + vec2(0, 1));
    return sample(p) - GREEN_DETAIL * 0.25 * axial;
}

fn chroma(block: vec2<i32>, offset: vec2<i32>, g: f32) -> f32 {
    let p = block + offset;
    // Next sites of the same colour on the far side of the block centre.
    let step = vec2(2) - 4 * offset;
    let x = p + vec2(step.x, 0);
    let y = p + vec2(0, step.y);
    let d = (9.0 * difference(p) + 3.0 * (difference(x) + difference(y))
             + difference(p + step)) / 16.0;
    return d + GREEN_DETAIL * g;
}

@compute @workgroup_size(16, 16)
fn halfcd_pass(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2(params.width, params.height);
    let output = (size + vec2(1u)) / 2u;
    if any(id.xy >= output) { return; }
    // An odd final row or column starts one photosite back and flips phase.
    let origin = min(2u * id.xy, size - vec2(2u));
    let block = vec2<i32>(origin);
    let red_offset = vec2<i32>(vec2(params.red_x, params.red_y) ^ (origin & vec2(1u)));
    let blue_offset = vec2(1) - red_offset;
    let g = 0.5 * sample(block + vec2(red_offset.x, blue_offset.y))
          + 0.5 * sample(block + vec2(blue_offset.x, red_offset.y));
    let o = id.y * output.x + id.x;
    green[o] = g;
    red[o] = chroma(block, red_offset, g);
    blue[o] = chroma(block, blue_offset, g);
}
