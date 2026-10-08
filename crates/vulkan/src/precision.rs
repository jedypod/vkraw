//! Precision specialization keeps one set of shader equations and stage layouts.
use crate::GpuPrecision;

pub(crate) fn shader(source: &str, precision: GpuPrecision) -> String {
    // Refinement must keep low components too; scalar narrowing of the native
    // helpers loses the compensation used by criteria and inverse weights.
    let paired = if precision == GpuPrecision::Float64 {
        include_str!("paired_float64.wgsl").to_owned()
    } else {
        format!(
            "{}\nfn compensating_one()->f32 {{return bitcast<f32>(0x3f800000u | (params.width>>31));}}",
            include_str!("paired.wgsl")
        )
    };
    let source = source.replace("// PAIRED_ARITHMETIC", &paired);
    if precision == GpuPrecision::Float64 {
        return source;
    }
    let source = source.replace("// PAIRED_FP32", include_str!("paired.wgsl"));
    // WGSL has no generic scalar aliases for these shaders. The only double
    // literals use the `lf` suffix; identifiers do not contain that substring.
    let source = source
        .replace("f32(2.0lf*f64(v.x)-f64(l.x))", "fma(-1.0,l.x,2.0*v.x)")
        .replace("f32(2.0lf*f64(v.y)-f64(l.y))", "fma(-1.0,l.y,2.0*v.y)")
        .replace("f32(f64(h.x)-f64(r.x))", "fma(-compensating_one(),r.x,h.x)")
        .replace("f32(f64(h.y)-f64(r.y))", "fma(-compensating_one(),r.y,h.y)");
    let mut source = narrow_types_and_literals(&source);
    // Scalar FP32 carries no meaningful low component in the paired storage
    // layout. Explicit zeros also avoid compiler-dependent residual expressions.
    for original in [
        "fn pack(v:f32)->vec2<f32> {let h=f32(v);return vec2(h,f32(v-f32(h)));}",
        "fn pack(v:f32)->vec2<f32> {let hi=f32(v);return vec2(hi,f32(v-f32(hi)));}",
        "fn pack(v:f32)->vec2<f32> { let hi=f32(v); return vec2(hi,f32(v-f32(hi))); }",
    ] {
        source = source.replace(original, "fn pack(v:f32)->vec2<f32> {return vec2(v,0.0);}");
    }
    if precision == GpuPrecision::Half {
        // Guides remain FP32: half guide rounding destabilizes nearly singular
        // fits. Quantize predicted image fields instead, while stats stay FP32.
        source = source.replace("let d=v-e.xy", "let d=v-estimates[j].xy");
        source = source
            .replace(
                "model_hi[i].x=estimate",
                "model_hi[i].x=half_image(estimate)",
            )
            .replace(
                "model_hi[i].y=estimate",
                "model_hi[i].y=half_image(estimate)",
            )
            .replace("model_hi[i].x=value", "model_hi[i].x=half_image(value)")
            .replace("model_hi[i].y=value", "model_hi[i].y=half_image(value)");
        source.push_str(
            "\nfn half_image(v:f32)->f32 {return unpack2x16float(pack2x16float(vec2(v,0.0))).x;}\n",
        );
        source = half_field(source, "estimates");
    }
    source
}

// Keep arithmetic in FP32. Only persistent image values use packed IEEE half;
// moments, fitted models, inverse weights, criteria and measured raw stay FP32.
// Both vector widths share the existing binding slots and access permissions.
fn half_field(mut source: String, name: &str) -> String {
    let Some(declaration) = source.find(&format!(" {name}:array<vec")) else {
        return source;
    };
    let start = source[..declaration].rfind('@').unwrap();
    let end = declaration + source[declaration..].find(';').unwrap() + 1;
    let original = &source[start..end];
    let writable = original.contains("read_write");
    let four = original.contains("vec4<f32>");
    let width = if four { 4 } else { 2 };
    let storage = if four { "vec2<u32>" } else { "u32" };
    let replacement = original.replace(&format!("vec{width}<f32>"), storage);
    source.replace_range(start..end, &replacement);
    let token = format!("{name}[");
    let mut position = 0;
    while let Some(found) = source[position..].find(&token) {
        let start = position + found;
        let index_start = start + token.len();
        let mut depth = 1;
        let mut end = index_start;
        while depth != 0 {
            match source.as_bytes()[end] {
                b'[' => depth += 1,
                b']' => depth -= 1,
                _ => {}
            }
            end += 1;
        }
        let index = source[index_start..end - 1].to_owned();
        let tail = source[end..].trim_start();
        let replacement = if tail.starts_with('=') && !tail.starts_with("==") {
            let assignment = end + source[end..].find('=').unwrap() + 1;
            let finish = assignment + source[assignment..].find(';').unwrap();
            let value = source[assignment..finish].trim();
            let replacement = format!("store_{name}({index},{value})");
            end = finish;
            replacement
        } else {
            format!("load_{name}({index})")
        };
        source.replace_range(start..end, &replacement);
        position = start + replacement.len();
    }
    let value = if four {
        format!("vec4(unpack2x16float({name}[j].x),unpack2x16float({name}[j].y))")
    } else {
        format!("unpack2x16float({name}[j])")
    };
    source.push_str(&format!(
        "\nfn load_{name}(j:u32)->vec{width}<f32> {{return {value};}}\n"
    ));
    if writable {
        let store = if four {
            format!("{name}[j]=vec2(pack2x16float(v.xy),pack2x16float(v.zw));")
        } else {
            format!("{name}[j]=pack2x16float(v);")
        };
        source.push_str(&format!(
            "fn store_{name}(j:u32,v:vec{width}<f32>) {{{store}}}\n"
        ));
    }
    source
}

pub(crate) struct BasicPipelines {
    pub gdwi: [wgpu::ComputePipeline; 3],
    pub dwi: [wgpu::ComputePipeline; 3],
    pub mhc: wgpu::ComputePipeline,
}
impl BasicPipelines {
    pub fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        precision: GpuPrecision,
    ) -> Self {
        let source = basic_shader(include_str!("gdwi.wgsl"), precision);
        let [green, diagonal, axial, dwi_green, mhc] = super::mlri::pipelines(
            device,
            layout,
            &source,
            [
                "green_pass",
                "diagonal_pass",
                "axial_pass",
                "dwi_green_pass",
                "mhc_pass",
            ],
        );
        Self {
            gdwi: [green, diagonal.clone(), axial.clone()],
            dwi: [dwi_green, diagonal, axial],
            mhc,
        }
    }
}

pub(crate) fn mlri_shader(source: &str, precision: GpuPrecision, half_guide: bool) -> String {
    match precision {
        GpuPrecision::Float64 => wide_image_shader(source),
        GpuPrecision::Float32 => source.to_owned(),
        GpuPrecision::Half => {
            if half_guide {
                half_field(source.to_owned(), "data")
            } else {
                source.replace(
                    "sum.x*source(p).x",
                    "sum.x*unpack2x16float(pack2x16float(source(p).xy)).x",
                )
            }
        }
    }
}
fn basic_shader(source: &str, precision: GpuPrecision) -> String {
    match precision {
        GpuPrecision::Float64 => wide_image_shader(source),
        GpuPrecision::Float32 => source.to_owned(),
        GpuPrecision::Half => {
            let mut source = source.to_owned();
            source = image_access(source, "diagonal_r", "f32", "f16", "f32");
            source = image_access(source, "diagonal_b", "f32", "f16", "f32");
            // Final outputs remain FP32 to preserve measured samples and permit
            // the same readback. Interpolated green is rounded once to half.
            source = image_access(source, "green", "f32", "f32", "f32");
            source = source.replace("green[j]=f32(v);", "green[j]=select(unpack2x16float(pack2x16float(vec2(v,0.0))).x,mosaic[j],channel(vec2(j%params.width,j/params.width))==1);");
            source = source
                .replace(
                    "red[idx]=load_diagonal_r(idx);",
                    "red[idx]=select(load_diagonal_r(idx),mosaic[idx],channel(id.xy)==0);",
                )
                .replace(
                    "blue[idx]=load_diagonal_b(idx);",
                    "blue[idx]=select(load_diagonal_b(idx),mosaic[idx],channel(id.xy)==2);",
                );
            // MHC has no iterative fields: use half for its fixed stencil,
            // then restore each measured photosite from the FP32 raw buffer.
            let start = source
                .find("@compute @workgroup_size(16,16) fn mhc_pass")
                .unwrap();
            let end = start + source[start..].find("\n}\n").unwrap() + 2;
            let mut body = source[start..end].to_owned();
            body = replace_accesses(body, "mosaic", "half_raw", "unused_store");
            body = replace_accesses(body, "red", "unused_load", "half_red");
            body = replace_accesses(body, "blue", "unused_load", "half_blue");
            body = body.replace("store_green(i,", "half_green(i,");
            source.replace_range(start..end, &body);
            source.push_str("\nfn half_raw(j:u32)->f16 {return f16(mosaic[j]);}\n");
            for (name, c) in [("red", 0), ("green", 1), ("blue", 2)] {
                source.push_str(&format!("fn half_{name}(j:u32,v:f16) {{{name}[j]=select(f32(v),mosaic[j],channel(vec2(j%params.width,j/params.width))=={c});}}\n"));
            }
            format!("enable f16;\n{source}")
        }
    }
}

// Wide arithmetic with the original FP32 materialization boundaries. Storage
// formats stay unchanged, so switching modes keeps buffer limits/readback fixed.
fn wide_image_shader(source: &str) -> String {
    let fields: Vec<_> = source
        .lines()
        .filter(|line| line.contains("var<storage"))
        .map(|line| {
            let start = line.find("> ").unwrap() + 2;
            let colon = line[start..].find(':').unwrap() + start;
            let name = line[start..colon].trim().to_owned();
            let ty_start = line[colon..].find("array<").unwrap() + colon + 6;
            let ty_end = line.rfind('>').unwrap();
            (name, line[ty_start..ty_end].to_owned())
        })
        .collect();
    let mut result = wide_literals(&source.replace("f32", "f64"));
    // Inferred scalar/vector zero accumulators need an explicit wide scalar.
    result = result
        .replace("=vec4(0.0)", "=vec4<f64>(0.0)")
        .replace("=vec2(0.0)", "=vec2<f64>(0.0)");
    for (name, original) in fields {
        result = image_access(
            result,
            &name,
            &original.replace("f32", "f64"),
            &original,
            &original.replace("f32", "f64"),
        );
    }
    result
}

fn image_access(
    mut source: String,
    name: &str,
    original: &str,
    storage: &str,
    arithmetic: &str,
) -> String {
    let needle = format!(" {name}:array<{original}>");
    let Some(declaration) = source.find(&needle) else {
        return source;
    };
    let start = source[..declaration].rfind('@').unwrap();
    let end = declaration + source[declaration..].find(';').unwrap() + 1;
    let writable = source[start..end].contains("read_write");
    let replacement =
        source[start..end].replace(&format!("array<{original}>"), &format!("array<{storage}>"));
    source.replace_range(start..end, &replacement);
    source = replace_accesses(
        source,
        name,
        &format!("load_{name}"),
        &format!("store_{name}"),
    );
    source.push_str(&format!(
        "\nfn load_{name}(j:u32)->{arithmetic} {{return {arithmetic}({name}[j]);}}\n"
    ));
    if writable {
        source.push_str(&format!(
            "fn store_{name}(j:u32,v:{arithmetic}) {{{name}[j]={storage}(v);}}\n"
        ));
    }
    source
}
fn replace_accesses(mut source: String, name: &str, load: &str, store: &str) -> String {
    let token = format!("{name}[");
    let mut position = 0;
    while let Some(found) = source[position..].find(&token) {
        let start = position + found;
        let begin = start + token.len();
        let mut depth = 1;
        let mut end = begin;
        while depth != 0 {
            match source.as_bytes()[end] {
                b'[' => depth += 1,
                b']' => depth -= 1,
                _ => {}
            }
            end += 1;
        }
        let index = source[begin..end - 1].to_owned();
        let tail = source[end..].trim_start();
        let replacement = if tail.starts_with('=') && !tail.starts_with("==") {
            let assignment = end + source[end..].find('=').unwrap() + 1;
            let finish = assignment + source[assignment..].find(';').unwrap();
            let value = replace_accesses(
                source[assignment..finish].trim().to_owned(),
                name,
                load,
                store,
            );
            let replacement = format!("{store}({index},{value})");
            end = finish;
            replacement
        } else {
            format!("{load}({index})")
        };
        source.replace_range(start..end, &replacement);
        position = start + replacement.len();
    }
    source
}

// Abstract literals inside select/constructors otherwise default to FP32 before
// the surrounding expression can supply its double type.
pub(crate) fn wide_literals(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit()
            && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
        {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
            let mut float = false;
            if i < bytes.len() && bytes[i] == b'.' {
                float = true;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
            }
            if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                float = true;
                i += 1;
                if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
                    i += 1;
                }
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
            }
            out.push_str(&source[start..i]);
            if float {
                out.push_str("lf");
            }
        } else {
            let ch = source[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn narrow_types_and_literals(source: &str) -> String {
    let mut out = String::new();
    let mut start = 0;
    for (i, ch) in source.char_indices() {
        if !(ch.is_ascii_alphanumeric() || ch == '_' || ch == '.') {
            let token = &source[start..i];
            if token == "f64" {
                out.push_str("f32");
            } else if token.as_bytes().first().is_some_and(u8::is_ascii_digit)
                && token.ends_with("lf")
            {
                out.push_str(&token[..token.len() - 2]);
            } else {
                out.push_str(token);
            }
            out.push(ch);
            start = i + ch.len_utf8();
        }
    }
    out.push_str(&source[start..]);
    out
}
