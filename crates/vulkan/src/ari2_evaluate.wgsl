@group(0) @binding(0) var<storage,read_write> green:array<f32>;
@group(0) @binding(1) var<storage,read_write> model0:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> model1:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> model2:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> row0:array<vec4<f32>>;
@group(0) @binding(6) var<storage,read_write> row1:array<vec4<f32>>;
@group(0) @binding(7) var<storage,read_write> row2:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> estimates:array<vec4<f32>>;

fn row_index(p:vec2<i32>)->u32 {return u32(p.y+3)*(params.width+6)+u32(p.x+3);}
@compute @workgroup_size(16,16) fn models(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width+6 || id.y>=params.height+6) {return;}
    let p=vec2<i32>(id.xy)-vec2(3);var s:array<f64,6>;
    for(var u=-i32(params.rx);u<=i32(params.rx);u+=1) {
        let k=index(p+window_offset(u,0));let a=model0[k];let b=model1[k];let c=model2[k];
        let t=array<f64,6>(unpack(a.xy),unpack(a.zw),unpack(b.xy),unpack(b.zw),unpack(c.xy),unpack(c.zw));
        for(var f=0u;f<6;f+=1) {s[f]+=t[f];}
    }
    let j=id.y*(params.width+6)+id.x;row0[j]=vec4(pack(s[0]),pack(s[1]));row1[j]=vec4(pack(s[2]),pack(s[3]));row2[j]=vec4(pack(s[4]),pack(s[5]));
}
@compute @workgroup_size(16,16) fn evaluate(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);let j=id.y*params.width+id.x;
    if(params.chroma==2 && channel(p)==1) {estimates[j]=vec4(0.0);return;}
    var s:array<f64,6>;
    for(var v=-i32(params.ry);v<=i32(params.ry);v+=1) {
        let k=row_index(p+window_offset(0,v));let a=row0[k];let b=row1[k];let c=row2[k];
        let t=array<f64,6>(unpack(a.xy),unpack(a.zw),unpack(b.xy),unpack(b.zw),unpack(c.xy),unpack(c.zw));
        for(var f=0u;f<6;f+=1) {s[f]+=t[f];}
    }
    let g=f64(green[j])*value_mask(p);let guard=1e-4lf*255.0lf;
    estimates[j]=vec4(f32((s[1]/(s[0]+guard))*g+s[2]/(s[0]+guard)),f32((s[4]/(s[3]+guard))*g+s[5]/(s[3]+guard)),0.0,0.0);
}
