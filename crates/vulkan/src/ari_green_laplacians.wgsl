@group(0) @binding(0) var<storage,read> state:array<vec2<f32>>;
@group(0) @binding(1) var<storage,read_write> cached:array<vec2<f32>>;
@compute @workgroup_size(16,16) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);let j=id.y*params.width+id.x;let s=step()*2;
    let v=state[j];let l=state[index(p-s)];let r=state[index(p+s)];
    let h=vec2(fma(-1.0,l.x,2.0*v.x),fma(-1.0,l.y,2.0*v.y));
    cached[j]=vec2(fma(-compensating_one(),r.x,h.x),fma(-compensating_one(),r.y,h.y));
}
