@group(0) @binding(0) var<storage,read_write> model0:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read_write> model1:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> model2:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> row0:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> row1:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> row2:array<vec4<f32>>;
var<workgroup> tile:array<array<f64,6>,176>;
@compute @workgroup_size(16,4) fn main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(local_invocation_index) li:u32,@builtin(local_invocation_id) local:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>) {
    let origin=vec2<i32>(group.xy)*vec2(16,4)-vec2(i32(params.rx),0);
    for(var k=li;k<176;k+=64) {
        if(k%44>=16+2*params.rx) {continue;}
        let j=index(origin+vec2(i32(k%44),i32(k/44)));tile[k]=array<f64,6>(unpack(model0[j].xy),unpack(model0[j].zw),unpack(model1[j].xy),unpack(model1[j].zw),unpack(model2[j].xy),unpack(model2[j].zw));
    }
    workgroupBarrier();
    if(id.x>=params.width || id.y>=params.height) {return;}
    let j=id.y*params.width+id.x;var s:array<f64,6>;
    for(var k=0u;k<=2*params.rx;k+=1) {let v=tile[local.y*44+local.x+k];for(var c=0u;c<6;c+=1) {s[c]+=v[c];}}
    row0[j]=vec4(pack(s[0]),pack(s[1]));
    row1[j]=vec4(pack(s[2]),pack(s[3]));
    row2[j]=vec4(pack(s[4]),pack(s[5]));
}
