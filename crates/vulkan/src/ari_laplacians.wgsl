@group(0) @binding(0) var<storage,read_write> state:array<vec2<f32>>;
@group(0) @binding(1) var<storage,read_write> cached:array<vec2<f32>>;
@compute @workgroup_size(16,16) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);let j=id.y*params.width+id.x;let s=step()*2;
    let v=state[j];let l=state[index(p-s)];let r=state[index(p+s)];
    let h=vec2(f32(2.0lf*f64(v.x)-f64(l.x)),f32(2.0lf*f64(v.y)-f64(l.y)));
    cached[j]=vec2(f32(f64(h.x)-f64(r.x)),f32(f64(h.y)-f64(r.y)));
}
