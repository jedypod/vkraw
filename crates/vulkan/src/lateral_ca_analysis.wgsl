// The lateral CA analysis downsample (vkraw_core::lateral_ca): the analysis
// rectangle decoded to linear and tented 2x2 by 2x2, the four taps of each
// axis centred on its block and clamped to the rectangle. Rows are tented
// first, then the tented rows, in the host's summation order.
struct Params { width:u32, height:u32, rect_x:u32, rect_y:u32, rect_w:u32, rect_h:u32, out_w:u32, out_h:u32, native_log:u32, pad0:u32, pad1:u32, pad2:u32, taps:vec4<f32> }
@group(0) @binding(0) var<storage,read> red:array<f32>;
@group(0) @binding(1) var<storage,read> green:array<f32>;
@group(0) @binding(2) var<storage,read> blue:array<f32>;
@group(0) @binding(3) var<storage,read_write> analysis:array<f32>;
@group(0) @binding(4) var<uniform> params:Params;
// PAIRED_ARITHMETIC
// LOG_TRANSFER
fn linear(c:u32,i:u32)->f32 {
    var v:f32;
    switch c {
        case 0u {v=red[i];}
        case 1u {v=green[i];}
        default {v=blue[i];}
    }
    return select(v,decode(v),params.native_log!=0u);
}
// Source `k` of analysis site `p` along an axis of `n` samples.
fn source(p:u32,k:u32,n:u32)->u32 {return min(max(2u*p+k,1u)-1u,n-1u);}
@compute @workgroup_size(16,16)
fn downsample(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.out_w || id.y>=params.out_h {return;}
    let n=params.out_w*params.out_h;
    for(var c=0u;c<3u;c++) {
        var out=0.;
        for(var ky=0u;ky<4u;ky++) {
            let row=(params.rect_y+source(id.y,ky,params.rect_h))*params.width+params.rect_x;
            var tent=0.;
            for(var kx=0u;kx<4u;kx++) {
                tent=rounded(tent+rounded(params.taps[kx]*linear(c,row+source(id.x,kx,params.rect_w))));
            }
            out=rounded(out+rounded(params.taps[ky]*tent));
        }
        analysis[c*n+id.y*params.out_w+id.x]=out;
    }
}
