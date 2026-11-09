// The colorspace curve and 3D LUT of vkraw_core::color, shared by every shader
// that colours output (the viewer and the video encoder) so they cannot drift.
//
// The including shader declares
//     curve_table: array<f32>   (65537 entries, storage; entry i is the curve
//                                at the f32 with bits i << 16)
//     fn lut_at(p: vec3<u32>) -> vec3<f32>   (one LUT grid point)
// WGSL cannot pass a storage array or a texture to a function portably, so
// these two are named rather than passed.

// vkraw_core::color::curve::CurveTable::apply.
fn curve(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    let i = bits >> 16u;
    let t = f32(bits & 0xffffu) * (1.0 / 65536.0);
    let a = curve_table[i];
    let b = curve_table[i + 1u];
    return clamp(a + (b - a) * t, 0.0, 1.0);
}

// vkraw_core::color::cube::Cube::apply: branch-free tetrahedral interpolation,
// each corner of the cell weighted by a min/max of the fractions. `lut_min` and
// `lut_scale` are Cube::domain().0 and Cube::scale(), `size` is Cube::size().
fn apply_lut(rgb: vec3<f32>, lut_min: vec3<f32>, lut_scale: vec3<f32>, size: u32) -> vec3<f32> {
    let top = f32(size - 1u);
    let x = min(max((rgb - lut_min) * lut_scale, vec3<f32>(0.0)), vec3<f32>(top));
    let i = min(vec3<u32>(x), vec3<u32>(size - 2u));
    let f = x - vec3<f32>(i);
    let r = f.x;
    let g = f.y;
    let b = f.z;
    var out = lut_at(i) * (1.0 - max(max(r, g), b));
    out += lut_at(i + vec3<u32>(1u, 0u, 0u)) * max(r - max(g, b), 0.0);
    out += lut_at(i + vec3<u32>(0u, 1u, 0u)) * max(g - max(r, b), 0.0);
    out += lut_at(i + vec3<u32>(0u, 0u, 1u)) * max(b - max(r, g), 0.0);
    out += lut_at(i + vec3<u32>(0u, 1u, 1u)) * max(min(g, b) - r, 0.0);
    out += lut_at(i + vec3<u32>(1u, 0u, 1u)) * max(min(r, b) - g, 0.0);
    out += lut_at(i + vec3<u32>(1u, 1u, 0u)) * max(min(r, g) - b, 0.0);
    out += lut_at(i + vec3<u32>(1u, 1u, 1u)) * min(min(r, g), b);
    return out;
}
