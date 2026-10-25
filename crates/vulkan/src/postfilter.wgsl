// The lowpass/sharpen post-filter (vkraw_core::postfilter): one separable pass
// per entry point, taps shared with the CPU, reflected borders, the CPU's
// summation order.
struct Params { width:u32, height:u32, pad0:u32, pad1:u32, taps:array<vec4<f32>,3> }
@group(0) @binding(0) var<storage,read> src:array<f32>;
@group(0) @binding(1) var<storage,read_write> dst:array<f32>;
@group(0) @binding(2) var<uniform> params:Params;
fn reflect(i:i32,n:i32)->i32 {
    if n==1 {return 0;}
    let period=2*(n-1); let v=abs(i)%period;
    return select(period-v,v,v<n);
}
fn index(p:vec2<i32>)->u32 {
    return u32(reflect(p.y,i32(params.height)))*params.width+u32(reflect(p.x,i32(params.width)));
}
fn tap(k:u32)->f32 {return params.taps[k/4u][k%4u];}
@compute @workgroup_size(16,16)
fn rows_pass(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let p=vec2<i32>(id.xy);
    var acc=0.;
    for(var k=0u;k<9u;k++) {acc+=tap(k)*src[index(p+vec2(i32(k)-4,0))];}
    dst[index(p)]=acc;
}
@compute @workgroup_size(16,16)
fn cols_pass(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let p=vec2<i32>(id.xy);
    var acc=0.;
    for(var k=0u;k<9u;k++) {acc+=tap(k)*src[index(p+vec2(0,i32(k)-4))];}
    dst[index(p)]=acc;
}
