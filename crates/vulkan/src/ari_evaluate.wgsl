@group(0) @binding(0) var<storage,read_write> row0:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read_write> row1:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> row2:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> state:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read_write> estimates:array<vec4<f32>>;
var<workgroup> tile:array<array<f64,6>,176>;
@compute @workgroup_size(4,16) fn main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(local_invocation_index) li:u32,@builtin(local_invocation_id) local:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>) {
    let origin=vec2<i32>(group.xy)*vec2(4,16)-vec2(0,i32(params.ry));
    for(var k=li;k<176;k+=64) {
        if(k/4>=16+2*params.ry) {continue;}
        let j=index(origin+vec2(i32(k%4),i32(k/4)));tile[k]=array<f64,6>(unpack(row0[j].xy),unpack(row0[j].zw),unpack(row1[j].xy),unpack(row1[j].zw),unpack(row2[j].xy),unpack(row2[j].zw));
    }
    workgroupBarrier();
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);if(!on_line(p)) {return;}
    let j=id.y*params.width+id.x;var s:array<f64,6>;
    for(var k=0u;k<=2*params.ry;k+=1) {let v=tile[(local.y+k)*4+local.x];for(var c=0u;c<6;c+=1) {s[c]+=v[c];}}
    let v=state[j];let guard=1e-4lf*255.0lf;
    estimates[j]=vec4(f32((s[1]/(s[0]+guard))*f64(v.y)+s[2]/(s[0]+guard)),f32((s[4]/(s[3]+guard))*f64(v.x)+s[5]/(s[3]+guard)),0.0,0.0);
}
