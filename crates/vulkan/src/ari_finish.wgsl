@group(0) @binding(0) var<storage,read_write> mosaic:array<f32>;
@group(0) @binding(1) var<storage,read_write> green:array<f32>;
@group(0) @binding(2) var<storage,read_write> base:array<vec2<f32>>;
@group(0) @binding(3) var<storage,read_write> state:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> estimates:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> auxiliary:array<vec4<f32>>;
@group(0) @binding(6) var<storage,read_write> rows:array<vec4<f32>>;
@group(0) @binding(7) var<storage,read_write> selected:array<vec4<f32>>;

const GAUSS:array<f32,5>=array<f32,5>(0.15246914402033734,0.22184129554377693,0.25137912087177144,0.22184129554377693,0.15246914402033734);
fn base_value(p:vec2<i32>)->vec2<f32> {
    let j=index(p);if(params.chroma==2) {let c=channel(p);let raw=mosaic[j];return vec2(select(0.0,raw,c==0),select(0.0,raw,c==2));}return base[j];
}
fn targets(p:vec2<i32>)->vec2<bool> {
    let c=channel(p);return select(vec2(c==1),vec2(c==2,c==0),params.chroma==2);
}
@compute @workgroup_size(16,16) fn initialize(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);let j=id.y*params.width+id.x;let d=chroma_step();let b=base_value(p);let l=base_value(p-d);let r=base_value(p+d);
    let along=vec2(f32(f32(l.x)+f32(r.x))*0.5,f32(f32(l.y)+f32(r.y))*0.5);let s=select(b,along,targets(p));state[j]=vec4(s,0.0,0.0);
    auxiliary[j]=vec4(s,3.402823e38,0.0);
    if(params.lap==0 && params.direction==0) {rows[j]=vec4(0.0);selected[j]=vec4(0.0);}
}
@compute @workgroup_size(16,16) fn errors(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);let j=id.y*params.width+id.x;let s=state[j];let q=estimates[j];
    let m=f32(value_mask(p));let d=vec2(f32(f32(s.x)-f32(q.x))*m,f32(f32(s.y)-f32(q.y))*m);
    auxiliary[j]=vec4(d,f32(f32(abs(d.x))+f32(abs(d.y))),0.0);
}
fn gradient(p:vec2<i32>)->f32 {
    let q=vec2(reflect(p.x,params.width),reflect(p.y,params.height));let d=chroma_step();let l=auxiliary[index(q-d)].xy;let r=auxiliary[index(q+d)].xy;
    return f32(f32(abs(f32(f32(r.x)-f32(l.x))))+f32(abs(f32(f32(r.y)-f32(l.y)))));
}
@compute @workgroup_size(16,16) fn criterion_horizontal(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);let j=id.y*params.width+id.x;var m=0.0;var d=0.0;
    for(var k=0u;k<5;k+=1) {let q=p+vec2(i32(k)-2,0);m+=GAUSS[k]*f32(auxiliary[index(q)].z);d+=GAUSS[k]*f32(gradient(q));}
    rows[j]=vec4(pack(m),pack(d));
}
fn residual(p:vec2<i32>)->vec2<f32> {
    let b=base_value(p);let e=estimates[index(p)].xy;let c=channel(p);
    let measured=select(vec2(c!=1),vec2(c==0,c==2),params.chroma==2);
    return select(vec2(0.0),vec2(f32(f32(b.x)-f32(e.x)),f32(f32(b.y)-f32(e.y))),measured);
}
@compute @workgroup_size(16,16) fn select_and_refine(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);let j=id.y*params.width+id.x;var m=0.0;var d=0.0;
    for(var k=0u;k<5;k+=1) {let q=rows[index(p+vec2(0,i32(k)-2))];m+=GAUSS[k]*unpack(q.xy);d+=GAUSS[k]*unpack(q.zw);}
    if(params.chroma==2) {
        // Reflection preserves Bayer phase. The 5x5 Gaussian mask sum at
        // R/B sites is constant; green sites are masked out after smoothing.
        let count=0.5063433010932233;
        m=m/max(count,1e-30)*value_mask(p);d=d/max(count,1e-30)*value_mask(p);
    }
    let criterion=f32(m*m*d);let s=chroma_step();let l=residual(p-s);let r=residual(p+s);let q=estimates[j].xy;
    let sum=vec2(f32(f32(l.x)+f32(r.x)),f32(f32(l.y)+f32(r.y)));
    let refined=vec2(f32(f32(q.x)+f32(sum.x)*0.5),f32(f32(q.y)+f32(sum.y)*0.5));
    let next=select(base_value(p),refined,targets(p));state[j]=vec4(next,0.0,0.0);
    if(criterion<selected[j].z) {selected[j]=vec4(next,criterion,0.0);}
}
@compute @workgroup_size(16,16) fn accumulate(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {return;}
    let j=id.y*params.width+id.x;let v=auxiliary[j];let guard=1e-10/(255.0*255.0*255.0);let w=guard/(f32(v.z)+guard);
    let a=rows[j];let b=selected[j];rows[j]=vec4(pack(unpack(a.xy)+w*f32(v.x)),pack(unpack(a.zw)+w*f32(v.y)));selected[j]=vec4(pack(unpack(b.xy)+w),0.0,0.0);
}
@compute @workgroup_size(16,16) fn blend(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);let j=id.y*params.width+id.x;let a=rows[j];let b=selected[j];
    let guard=(1e-10/(255.0*255.0*255.0))*(1e-32*255.0*255.0*255.0);
    let total=unpack(b.xy)+guard;let result=vec2(f32(unpack(a.xy)/total),f32(unpack(a.zw)/total));base[j]=select(base_value(p),result,targets(p));
}
