@group(0) @binding(0) var<storage,read> row0:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> row1:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> row2:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read> state:array<vec2<f32>>;
@group(0) @binding(4) var<storage,read_write> estimates:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> auxiliary:array<vec4<f32>>;
const FIELDS:u32=6;
var<workgroup> tile:array<array<f64,FIELDS>,184>;
// Each invocation advances four adjacent box sums. Original reflected samples
// are loaded before the barrier; no intermediate sum is reflected here.
@compute @workgroup_size(2,16) fn main(@builtin(local_invocation_index) li:u32,@builtin(local_invocation_id) local:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>) {
    let origin=vec2<i32>(group.xy)*vec2(2,64)-vec2(0,i32(params.ry));
    for(var k=li;k<184;k+=32) {
        if(k/2>=64+2*params.ry) {continue;}
        let j=index(origin+vec2(i32(k%2),i32(k/2)));let loaded=array<f64,6>(unpack(row0[j].xy),unpack(row0[j].zw),unpack(row1[j].xy),unpack(row1[j].zw),unpack(row2[j].xy),unpack(row2[j].zw));for(var c=0u;c<FIELDS;c+=1) {tile[k][c]=loaded[c];}
    }
    workgroupBarrier();
    var s:array<f64,6>;
    let first=local.y*4*2+local.x;
    for(var k=0u;k<=2*params.ry;k+=1) {let v=tile[first+k*2];for(var c=0u;c<FIELDS;c+=1) {s[c]+=v[c];}}
    for(var t=0u;t<4;t+=1) {
        if(t>0) {for(var c=0u;c<FIELDS;c+=1) {s[c]+=-tile[first+(t-1)*2][c]+tile[first+(t+2*params.ry)*2][c];}}
        let id=group.xy*vec2(2u,64u)+vec2(local.x,local.y*4+t);
        if(id.x>=params.width || id.y>=params.height) {continue;}
        let j=id.y*params.width+id.x;
    let p=vec2<i32>(id);if(!on_line(p)) {
        if(params.color==2) {let d=state[j]-estimates[j].xy;auxiliary[j]=vec4(d,abs(d.x)+abs(d.y),0.0);}
        continue;
    }
    let v=state[j];let guard=1e-4lf*255.0lf;
    let e=vec4(f32((s[1]/(s[0]+guard))*f64(v.y)+s[2]/(s[0]+guard)),f32((s[4]/(s[3]+guard))*f64(v.x)+s[5]/(s[3]+guard)),0.0,0.0);
    estimates[j]=e;
    // The first color's moments would overwrite this shared auxiliary buffer.
    // Generate all errors only in the second color's evaluation, after both
    // estimate planes have reached their f32 materialization boundary.
    if(params.color==2) {let d=v-e.xy;auxiliary[j]=vec4(d,abs(d.x)+abs(d.y),0.0);}
    }
}
