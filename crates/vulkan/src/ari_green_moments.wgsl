@group(0) @binding(0) var<storage,read> state:array<vec2<f32>>;
@group(0) @binding(1) var<storage,read> cached:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read_write> row0:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> row1:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> row2:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> row3:array<vec4<f32>>;
@group(0) @binding(6) var<storage,read_write> row4:array<vec4<f32>>;
const FIELDS:u32=9;
var<workgroup> tile:array<array<vec2<f32>,FIELDS>,184>;
// Each invocation advances four adjacent box sums. Original reflected samples
// are loaded before the barrier; no intermediate sum is reflected here.
@compute @workgroup_size(16,2) fn main(@builtin(local_invocation_index) li:u32,@builtin(local_invocation_id) local:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>) {
    let origin=vec2<i32>(group.xy)*vec2(64,2)-vec2(i32(params.rx),0);
    for(var k=li;k<184;k+=32) {
        if(k%92>=64+2*params.rx) {continue;}
        let p=origin+vec2(i32(k%92),i32(k/92));let j=index(p);let v=state[j];
        let m=select(0.0,1.0,on_line(p));let g=v.x;let c=v.y;
        var s=array<vec2<f32>,9>(vec2(m*c,0.0),vec2(m*g,0.0),pair_product(m*c,c),pair_product(m*c,g),pair_product(m*g,g),vec2(0.0),vec2(0.0),vec2(0.0),vec2(0.0));
        if(params.lap==1) {
            let d=cached[j];let lg=d.x;let lc=d.y;
            let fg=select(0.0,m,channel(p)==1);let fc=m-fg;
            s[5]=pair_product(fg*lc,lg);s[6]=pair_product(fg*lc,lc);s[7]=pair_product(fc*lg,lc);s[8]=pair_product(fc*lg,lg);
        }
        for(var c=0u;c<FIELDS;c+=1) {tile[k][c]=s[c];}
    }
    workgroupBarrier();
    var s:array<vec2<f32>,9>;
    let first=local.y*92+local.x*4;
    for(var k=0u;k<=2*params.rx;k+=1) {let v=tile[first+k*1];for(var c=0u;c<FIELDS;c+=1) {s[c]=pair_add(s[c],v[c]);}}
    for(var t=0u;t<4;t+=1) {
        if(t>0) {for(var c=0u;c<FIELDS;c+=1) {s[c]=pair_add(s[c],pair_add(-tile[first+(t-1)*1][c],tile[first+(t+2*params.rx)*1][c]));}}
        let id=group.xy*vec2(64u,2u)+vec2(local.x*4+t,local.y);
        if(id.x>=params.width || id.y>=params.height) {continue;}
        let j=id.y*params.width+id.x;
    row0[j]=vec4(s[0],s[1]);
    row1[j]=vec4(s[2],s[3]);
    row2[j]=vec4(s[4],s[5]);
    if(FIELDS==9) { row3[j]=vec4(s[6],s[7]);
    row4[j]=vec4(s[8],0.0,0.0); }
    }
}
