// The lateral CA warp (vkraw_core::lateral_ca) of one channel, in the signed
// log domain: the low band of the analysis rectangle (a sigma-1 binomial,
// rows then columns, edges repeated), then each site of the area keeps its
// high band and reads the low band at its position plus the model's shift
// with tabulated Lanczos-3 taps. Products round before each sum, as on the
// host, so the source positions and phases agree with it.
struct Params {
    width:u32, height:u32,
    rect_x:u32, rect_y:u32, rect_w:u32, rect_h:u32,
    area_x:u32, area_y:u32, area_w:u32, area_h:u32,
    native_log:u32, pad0:u32,
    centre_x:f32, centre_y:f32, radius_sq:f32,
    // k0, k1 and k2 as pairs, the host's float64 to within float32 pairs.
    k0_hi:f32, k0_lo:f32, k1_hi:f32, k1_lo:f32, k2_hi:f32, k2_lo:f32,
    tx:f32, ty:f32, pad1:f32,
}
@group(0) @binding(0) var<storage,read> src:array<f32>;
@group(0) @binding(1) var<storage,read_write> dst:array<f32>;
@group(0) @binding(2) var<storage,read> table:array<f32>;
@group(0) @binding(3) var<uniform> params:Params;
// PAIRED_ARITHMETIC
// LOG_TRANSFER
const PHASES=1024.;
const TAPS=6u;
fn to_log(v:f32)->f32 {return select(encode(v),v,params.native_log!=0u);}
fn from_log(v:f32)->f32 {return select(decode(v),v,params.native_log!=0u);}
// The plane's rows across the rectangle, log encoded and blurred, into `dst`
// in rectangle-local order.
@compute @workgroup_size(16,16)
fn rows_pass(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.rect_w || id.y>=params.rect_h {return;}
    let row=(params.rect_y+id.y)*params.width+params.rect_x;
    var binomial=array<f32,5>(0.0625,0.25,0.375,0.25,0.0625);
    var acc=0.;
    for(var k=0u;k<5u;k++) {
        let x=min(max(id.x+k,2u)-2u,params.rect_w-1u);
        acc=rounded(acc+rounded(binomial[k]*to_log(src[row+x])));
    }
    dst[id.y*params.rect_w+id.x]=acc;
}
@compute @workgroup_size(16,16)
fn cols_pass(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.rect_w || id.y>=params.rect_h {return;}
    var binomial=array<f32,5>(0.0625,0.25,0.375,0.25,0.0625);
    var acc=0.;
    for(var k=0u;k<5u;k++) {
        let y=min(max(id.y+k,2u)-2u,params.rect_h-1u);
        acc=rounded(acc+rounded(binomial[k]*src[y*params.rect_w+id.x]));
    }
    dst[id.y*params.rect_w+id.x]=acc;
}
// The nearest tabulated phase of `p`'s fraction, rounding halves up, and
// its integer part.
fn phase(p:f32)->vec2<u32> {
    let whole=floor(p);
    let v=(p-whole)*PHASES;
    let t=floor(v);
    return vec2(u32(whole),u32(select(t,t+1.,v-t>=0.5)));
}
fn sample(p:vec2<f32>)->f32 {
    let across=phase(p.x);
    let down=phase(p.y);
    var sum=0.;
    for(var i=0u;i<TAPS;i++) {
        let y=u32(clamp(i32(down.x+i)-2,0,i32(params.rect_h)-1));
        var line=0.;
        for(var j=0u;j<TAPS;j++) {
            let x=u32(clamp(i32(across.x+j)-2,0,i32(params.rect_w)-1));
            line=rounded(line+rounded(table[across.y*TAPS+j]*src[y*params.rect_w+x]));
        }
        sum=rounded(sum+rounded(table[down.y*TAPS+i]*line));
    }
    return sum;
}
// The model's shift at rectangle-local `p`: `(p − c)·g + t` with `g` the
// radial polynomial in `ρ² = |p − c|² / R²`, evaluated in pairs.
fn shift(p:vec2<f32>)->vec2<f32> {
    let d=vec2(rounded(p.x-params.centre_x),rounded(p.y-params.centre_y));
    let s=rounded(rounded(d.x*d.x)+rounded(d.y*d.y));
    // The quotient corrected by its remainder, so it rounds as the host's.
    let q=rounded(s/params.radius_sq);
    let rho2=rounded(q+fma(-q,params.radius_sq,s)/params.radius_sq);
    let r=vec2(rho2,0.);
    let inner=pair_add(vec2(params.k1_hi,params.k1_lo),pair_mul(r,vec2(params.k2_hi,params.k2_lo)));
    let g2=pair_add(vec2(params.k0_hi,params.k0_lo),pair_mul(r,inner));
    let g=rounded(g2.x+g2.y);
    return vec2(rounded(rounded(d.x*g)+params.tx),rounded(rounded(d.y*g)+params.ty));
}
// `dst` is the plane and `src` its low band.
@compute @workgroup_size(16,16)
fn warp_pass(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.area_w || id.y>=params.area_h {return;}
    let local=vec2(params.area_x-params.rect_x+id.x,params.area_y-params.rect_y+id.y);
    let p=vec2<f32>(local);
    let d=shift(p);
    let limit=vec2<f32>(vec2(params.rect_w-1u,params.rect_h-1u));
    let s=clamp(vec2(rounded(p.x+d.x),rounded(p.y+d.y)),vec2(0.),limit);
    let i=(params.area_y+id.y)*params.width+params.area_x+id.x;
    let low=sample(s)-src[local.y*params.rect_w+local.x];
    dst[i]=from_log(rounded(to_log(dst[i])+low));
}
