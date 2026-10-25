// Float image presentation: exposure, optional tonescale, clamp, gamma per channel.
// Tiles hold scene-linear RGB with a one-texel apron; alpha 0 marks a
// nonfinite source sample. Samples are read with textureLoad: nearest at
// 100% and above, manual bilinear on the box pyramid below 100%.

struct Display {
    scale: f32,
    inv_gamma: f32,
    // 0 RGB, 1 R, 2 G, 3 B (replicated to grey).
    channels: u32,
    // Bit 0: the target sRGB-encodes on write, so emit the sRGB EOTF of D.
    // Bit 1: enable the preview tonescale.
    flags: u32,
};
const TONESCALE_T0: f32 = 0.18;
const TONESCALE_A: f32 = (TONESCALE_T0 - 1.0) * (TONESCALE_T0 - 1.0);
const TONESCALE_B: f32 = 2.0 * TONESCALE_T0 - 1.0;

@group(0) @binding(0) var<uniform> display: Display;
@group(1) @binding(0) var tile: texture_2d<f32>;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) texel: vec2<f32>,
    @location(1) @interpolate(flat) nearest: u32,
};

@vertex
fn vs_main(
    @location(0) ndc: vec2<f32>,
    @location(1) texel: vec2<f32>,
    @location(2) nearest: u32,
) -> VertexOut {
    var out: VertexOut;
    out.position = vec4<f32>(ndc, 0.0, 1.0);
    out.texel = texel;
    out.nearest = nearest;
    return out;
}

fn load(p: vec2<i32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(tile));
    return textureLoad(tile, clamp(p, vec2<i32>(0, 0), size - vec2<i32>(1, 1)), 0);
}

fn tonescale(x: f32) -> f32 {
    if (x < TONESCALE_T0) {
        return x;
    }
    return TONESCALE_A / (TONESCALE_B - x) + 1.0;
}

fn power(x: f32) -> f32 {
    // pow is undefined at 0 in WGSL; the formula's value there is 0.
    return select(pow(x, display.inv_gamma), 0.0, x <= 0.0);
}

fn srgb_eotf(d: f32) -> f32 {
    return select(pow((d + 0.055) / 1.055, 2.4), d / 12.92, d <= 0.04045);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    var s: vec4<f32>;
    if (in.nearest == 1u) {
        s = load(vec2<i32>(floor(in.texel)));
    } else {
        let t = in.texel - vec2<f32>(0.5, 0.5);
        let i = floor(t);
        let f = t - i;
        let p = vec2<i32>(i);
        let top = mix(load(p), load(p + vec2<i32>(1, 0)), f.x);
        let bottom = mix(load(p + vec2<i32>(0, 1)), load(p + vec2<i32>(1, 1)), f.x);
        s = mix(top, bottom, f.y);
    }
    var rgb = s.rgb;
    if (s.a < 0.5) {
        // Diagnostic marker for NaN/infinity: a magenta/black checker.
        let cell = (u32(in.position.x / 4.0) + u32(in.position.y / 4.0)) % 2u;
        rgb = select(vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 1.0), cell == 0u);
        return vec4<f32>(rgb, 1.0);
    }
    if (display.channels == 1u) {
        rgb = vec3<f32>(rgb.r);
    } else if (display.channels == 2u) {
        rgb = vec3<f32>(rgb.g);
    } else if (display.channels == 3u) {
        rgb = vec3<f32>(rgb.b);
    }
    var x = rgb * display.scale;
    if ((display.flags & 2u) != 0u) {
        x = vec3<f32>(tonescale(x.r), tonescale(x.g), tonescale(x.b));
    }
    x = clamp(x, vec3<f32>(0.0), vec3<f32>(1.0));
    var d = vec3<f32>(power(x.r), power(x.g), power(x.b));
    if ((display.flags & 1u) != 0u) {
        d = vec3<f32>(srgb_eotf(d.r), srgb_eotf(d.g), srgb_eotf(d.b));
    }
    return vec4<f32>(d, 1.0);
}
