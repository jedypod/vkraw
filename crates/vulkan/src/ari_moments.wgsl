@group(0) @binding(0) var<storage,read> state:array<vec2<f32>>;
@group(0) @binding(1) var<storage,read> cached:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read_write> row0:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> row1:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> row2:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> row3:array<vec4<f32>>;
@group(0) @binding(6) var<storage,read_write> row4:array<vec4<f32>>;
const FIELDS:u32=9;
var<workgroup> tile:array<array<f64,FIELDS>,184>;
// Each invocation advances four adjacent box sums. Original reflected samples
// are loaded before the barrier; no intermediate sum is reflected here.
@compute @workgroup_size(16,2) fn main(@builtin(local_invocation_index) li:u32,@builtin(local_invocation_id) local:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>) {
    let origin=vec2<i32>(group.xy)*vec2(64,2)-vec2(i32(params.rx),0);
    for(var k=li;k<184;k+=32) {
        if(k%92>=64+2*params.rx) {continue;}
        let p=origin+vec2(i32(k%92),i32(k/92));let j=index(p);let v=state[j];
        let m=select(0.0lf,1.0lf,on_line(p));let g=f64(v.x);let c=f64(v.y);
        var s=array<f64,9>(m*c,m*g,select(0.0lf,c*c,m==1.0lf),select(0.0lf,c*g,m==1.0lf),select(0.0lf,g*g,m==1.0lf),0.0lf,0.0lf,0.0lf,0.0lf);
        if(params.lap==1) {
            let d=cached[j];let lg=f64(d.x);let lc=f64(d.y);
            let fg=select(0.0lf,m,channel(p)==1);let fc=m-fg;
            s[5]=select(0.0lf,lc*lg,fg==1.0lf);s[6]=select(0.0lf,lc*lc,fg==1.0lf);s[7]=select(0.0lf,lg*lc,fc==1.0lf);s[8]=select(0.0lf,lg*lg,fc==1.0lf);
        }
        for(var c=0u;c<FIELDS;c+=1) {tile[k][c]=s[c];}
    }
    workgroupBarrier();
    var s:array<f64,9>;
    let first=local.y*92+local.x*4;
    for(var k=0u;k<=2*params.rx;k+=1) {let v=tile[first+k*1];for(var c=0u;c<FIELDS;c+=1) {s[c]+=v[c];}}
    for(var t=0u;t<4;t+=1) {
        if(t>0) {for(var c=0u;c<FIELDS;c+=1) {s[c]+=-tile[first+(t-1)*1][c]+tile[first+(t+2*params.rx)*1][c];}}
        let id=group.xy*vec2(64u,2u)+vec2(local.x*4+t,local.y);
        if(id.x>=params.width || id.y>=params.height) {continue;}
        let j=id.y*params.width+id.x;
    row0[j]=vec4(pack(s[0]),pack(s[1]));
    row1[j]=vec4(pack(s[2]),pack(s[3]));
    row2[j]=vec4(pack(s[4]),pack(s[5]));
    if(FIELDS==9) { row3[j]=vec4(pack(s[6]),pack(s[7]));
    row4[j]=vec4(pack(s[8]),0.0,0.0); }
    }
}
