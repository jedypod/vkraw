// Axial CA correction of a Bayer mosaic (vkraw_core::axial_ca::correct_mosaic).
//
// Every pass works on the half-resolution grid of one colour's photosites,
// `params.width` x `params.height`, in two arenas: `scal` holds scalar planes
// and `lanes` planes of four lanes. A plane is named by its index, and
// `params.stride` is the element count between planes. The operands of each
// pass are plane indices in `params.p0` onwards, documented at the pass.
//
// Window sums run over rows then columns of workgroup tiles: direct sums of
// 2r+1 taps, replicated edges, no running sums to drift. Sums that feed a
// variance are compensated pairs (paired.wgsl): lanes (x, y) and (z, w) of a
// plane are two pairs, and the sums stay unscaled for the consumer to divide
// in pair arithmetic.
struct Params {
    width:u32, height:u32, radius:u32, planes:u32,
    p0:u32, p1:u32, p2:u32, p3:u32, p4:u32, p5:u32, p6:u32, p7:u32,
    p8:u32, p9:u32, p10:u32, p11:u32,
    // Window combine of the box passes, and the plane stride.
    mode:u32, stride:u32, pad0:u32, pad1:u32,
    f0:vec4<f32>,
    // The mosaic: width, height and the offset of the colour's first site.
    m:vec4<u32>,
}
@group(0) @binding(0) var<storage,read_write> mosaic:array<f32>;
@group(0) @binding(1) var<storage,read_write> scal:array<f32>;
@group(0) @binding(2) var<storage,read_write> lanes:array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params:Params;
// AXIAL_CONSTANTS
// PAIRED_ARITHMETIC

fn toe_log(x:f32)->f32 {
    return sign(x)*log2(1.0+abs(x)/TOE);
}
fn toe_exp(y:f32)->f32 {
    return sign(y)*(exp2(abs(y))-1.0)*TOE;
}
// The host's smoothstep, with its degenerate band decided: a band of no
// width is a step.
fn soft(x:f32,lo:f32,hi:f32)->f32 {
    let t=select(clamp((x-lo)/(hi-lo),0.0,1.0),select(0.0,1.0,x>=hi),hi<=lo);
    return t*t*(3.0-2.0*t);
}
fn unpack(v:vec2<f32>)->f32 {
    return v.x+v.y;
}
fn ld(plane:u32,i:u32)->f32 {
    return scal[plane*params.stride+i];
}
fn st(plane:u32,i:u32,v:f32) {
    scal[plane*params.stride+i]=v;
}
fn lane(plane:u32,i:u32)->vec4<f32> {
    return lanes[plane*params.stride+i];
}
fn put(plane:u32,i:u32,v:vec4<f32>) {
    lanes[plane*params.stride+i]=v;
}
// The pair `n` window sums of a pair `sum` divide by: the window's count.
fn window_mean(sum:vec2<f32>)->vec2<f32> {
    let n=f32((2u*params.radius+1u)*(2u*params.radius+1u));
    return pair_div(sum,vec2(n,0.0));
}

// Window passes: `planes` consecutive lane planes from p0 to p1, 16x16 outputs
// per workgroup and one plane per workgroup layer. mode 0: mean (f0.x is the
// reciprocal of the window), 1: compensated sum of (x, y) and (z, w) pairs,
// 2: minimum, 3: maximum.
const TILE_ROW:u32=48u;
var<workgroup> tile:array<vec4<f32>,768>;
fn combine(a:vec4<f32>,b:vec4<f32>)->vec4<f32> {
    switch params.mode {
        case 1u: {
            return vec4(pair_add(a.xy,b.xy),pair_add(a.zw,b.zw));
        }
        case 2u: {
            return min(a,b);
        }
        case 3u: {
            return max(a,b);
        }
        default: {
            return a+b;
        }
    }
}
fn finish(sum:vec4<f32>)->vec4<f32> {
    return select(sum,sum*params.f0.x,params.mode==0u);
}
@compute @workgroup_size(16,16)
fn box_rows(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) local:vec3<u32>) {
    let r=params.radius;
    let span=16u+2u*r;
    let src=(params.p0+group.z)*params.stride;
    let dst=(params.p1+group.z)*params.stride;
    let x0=i32(group.x*16u)-i32(r);
    let y0=group.y*16u;
    for(var k=local.y*16u+local.x;k<16u*span;k+=256u) {
        let row=k/span;
        let x=u32(clamp(x0+i32(k%span),0,i32(params.width)-1));
        tile[row*TILE_ROW+k%span]=lanes[src+min(y0+row,params.height-1u)*params.width+x];
    }
    workgroupBarrier();
    let x=group.x*16u+local.x;
    let y=y0+local.y;
    if x>=params.width || y>=params.height {return;}
    var sum=tile[local.y*TILE_ROW+local.x];
    for(var k=1u;k<=2u*r;k++) {
        sum=combine(sum,tile[local.y*TILE_ROW+local.x+k]);
    }
    lanes[dst+y*params.width+x]=finish(sum);
}
@compute @workgroup_size(16,16)
fn box_cols(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) local:vec3<u32>) {
    let r=params.radius;
    let span=16u+2u*r;
    let src=(params.p0+group.z)*params.stride;
    let dst=(params.p1+group.z)*params.stride;
    let x0=group.x*16u;
    let y0=i32(group.y*16u)-i32(r);
    for(var k=local.y*16u+local.x;k<16u*span;k+=256u) {
        let y=u32(clamp(y0+i32(k/16u),0,i32(params.height)-1));
        tile[k]=lanes[src+y*params.width+min(x0+k%16u,params.width-1u)];
    }
    workgroupBarrier();
    let x=x0+local.x;
    let y=group.y*16u+local.y;
    if x>=params.width || y>=params.height {return;}
    var sum=tile[local.y*16u+local.x];
    for(var k=1u;k<=2u*r;k++) {
        sum=combine(sum,tile[(local.y+k)*16u+local.x]);
    }
    lanes[dst+y*params.width+x]=finish(sum);
}
