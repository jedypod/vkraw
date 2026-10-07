@group(0) @binding(0) var<storage,read_write> green:array<f32>;
@group(0) @binding(1) var<storage,read_write> model0:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> model1:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> model2:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> estimates:array<vec4<f32>>;

@compute @workgroup_size(16,16) fn evaluate(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);let j=id.y*params.width+id.x;var s:array<f64,6>;
    for(var v=-i32(params.ry);v<=i32(params.ry);v+=1) {for(var u=-i32(params.rx);u<=i32(params.rx);u+=1) {
        let k=index(p+window_offset(u,v));let a=model0[k];let b=model1[k];let c=model2[k];
        s[0]+=unpack(a.xy);s[1]+=unpack(a.zw);s[2]+=unpack(b.xy);s[3]+=unpack(b.zw);s[4]+=unpack(c.xy);s[5]+=unpack(c.zw);
    }}
    let g=f64(green[j])*value_mask(p);let guard=1e-4lf*255.0lf;
    estimates[j]=vec4(f32((s[1]/(s[0]+guard))*g+s[2]/(s[0]+guard)),f32((s[4]/(s[3]+guard))*g+s[5]/(s[3]+guard)),0.0,0.0);
}
