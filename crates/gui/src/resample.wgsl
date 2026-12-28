// Separable 2-pass output framing resampler and box-pyramid generator for the
// viewer, matching vkraw_core::framing::Filter (Lanczos2 and Blackman-Harris)
// and OpenImageIO's (i + 0.5) / scale - 0.5 coordinate convention.
//
// Input and output textures are Rgba16Float where alpha < 0.5 marks a nonfinite
// sample; finite channels are clamped to the binary16 range +-65504.

const PI: f32 = 3.14159265358979323846;
const TAU: f32 = 6.28318530717958647692;
const HALF_MAX: f32 = 65504.0;

struct Params {
    src_x0: u32,
    src_y0: u32,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    // 0 = Lanczos2, 1 = Blackman-Harris.
    kernel: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;

fn sinc(x: f32) -> f32 {
    if (abs(x) < 1e-6) {
        return 1.0;
    }
    let px = PI * x;
    return sin(px) / px;
}

fn kernel_weight(kernel: u32, x: f32) -> f32 {
    let r = select(2.0, 1.5, kernel == 1u);
    if (abs(x) >= r) {
        return 0.0;
    }
    if (kernel == 0u) {
        return sinc(x) * sinc(x / r);
    }
    let t = TAU * (x / r + 1.0) * 0.5;
    return 0.35875 - 0.48829 * cos(t) + 0.14128 * cos(2.0 * t) - 0.01168 * cos(3.0 * t);
}

@compute @workgroup_size(16, 16)
fn resample_x(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.dst_w || id.y >= params.dst_h) {
        return;
    }
    let scale = f32(params.dst_w) / f32(params.src_w);
    let stretch = max(1.0 / scale, 1.0);
    let radius = select(2.0, 1.5, params.kernel == 1u);
    let support = radius * stretch;
    let centre = (f32(id.x) + 0.5) / scale - 0.5;
    let start = i32(ceil(centre - support));
    let end = i32(floor(centre + support));
    let sy = i32(params.src_y0 + id.y);
    let max_x = i32(params.src_w) - 1;

    var sum_rgb = vec3<f32>(0.0);
    var sum_w = 0.0;
    var bad = false;
    for (var i = start; i <= end; i = i + 1) {
        let w = kernel_weight(params.kernel, (f32(i) - centre) / stretch);
        if (w == 0.0) {
            continue;
        }
        let sx = i32(params.src_x0) + clamp(i, 0, max_x);
        let sample = textureLoad(src, vec2<i32>(sx, sy), 0);
        if (sample.a < 0.5) {
            bad = true;
        }
        sum_rgb = sum_rgb + w * sample.rgb;
        sum_w = sum_w + w;
    }
    var out = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (!bad && sum_w != 0.0) {
        out = vec4<f32>(clamp(sum_rgb / sum_w, vec3<f32>(-HALF_MAX), vec3<f32>(HALF_MAX)), 1.0);
    }
    textureStore(dst, vec2<i32>(id.xy), out);
}

@compute @workgroup_size(16, 16)
fn resample_y(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.dst_w || id.y >= params.dst_h) {
        return;
    }
    let scale = f32(params.dst_h) / f32(params.src_h);
    let stretch = max(1.0 / scale, 1.0);
    let radius = select(2.0, 1.5, params.kernel == 1u);
    let support = radius * stretch;
    let centre = (f32(id.y) + 0.5) / scale - 0.5;
    let start = i32(ceil(centre - support));
    let end = i32(floor(centre + support));
    let sx = i32(params.src_x0 + id.x);
    let max_y = i32(params.src_h) - 1;

    var sum_rgb = vec3<f32>(0.0);
    var sum_w = 0.0;
    var bad = false;
    for (var i = start; i <= end; i = i + 1) {
        let w = kernel_weight(params.kernel, (f32(i) - centre) / stretch);
        if (w == 0.0) {
            continue;
        }
        let sy = i32(params.src_y0) + clamp(i, 0, max_y);
        let sample = textureLoad(src, vec2<i32>(sx, sy), 0);
        if (sample.a < 0.5) {
            bad = true;
        }
        sum_rgb = sum_rgb + w * sample.rgb;
        sum_w = sum_w + w;
    }
    var out = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (!bad && sum_w != 0.0) {
        out = vec4<f32>(clamp(sum_rgb / sum_w, vec3<f32>(-HALF_MAX), vec3<f32>(HALF_MAX)), 1.0);
    }
    textureStore(dst, vec2<i32>(id.xy), out);
}

@compute @workgroup_size(16, 16)
fn downsample(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.dst_w || id.y >= params.dst_h) {
        return;
    }
    let x0 = id.x * 2u;
    let y0 = id.y * 2u;
    var sum = vec3<f32>(0.0);
    var n = 0.0;
    var bad = false;
    for (var dy = 0u; dy < 2u; dy = dy + 1u) {
        let sy = y0 + dy;
        if (sy >= params.src_h) {
            continue;
        }
        for (var dx = 0u; dx < 2u; dx = dx + 1u) {
            let sx = x0 + dx;
            if (sx >= params.src_w) {
                continue;
            }
            let sample = textureLoad(src, vec2<i32>(i32(sx), i32(sy)), 0);
            if (sample.a < 0.5) {
                bad = true;
            }
            sum = sum + sample.rgb;
            n = n + 1.0;
        }
    }
    var out = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (!bad && n > 0.0) {
        out = vec4<f32>(clamp(sum / n, vec3<f32>(-HALF_MAX), vec3<f32>(HALF_MAX)), 1.0);
    }
    textureStore(dst, vec2<i32>(id.xy), out);
}
