@group(0) @binding(0) var<storage,read_write> state:array<vec2<f32>>;
@group(0) @binding(1) var<storage,read_write> cached:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read_write> row0:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> row1:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> row2:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> row3:array<vec4<f32>>;
@group(0) @binding(6) var<storage,read_write> row4:array<vec4<f32>>;
var<workgroup> tile:array<array<f64,9>,176>;
@compute @workgroup_size(16,4) fn main(@builtin(global_invocation_id) id:vec3<u32>,@builtin(local_invocation_index) li:u32,@builtin(local_invocation_id) local:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>) {
    let origin=vec2<i32>(group.xy)*vec2(16,4)-vec2(i32(params.rx),0);
    for(var k=li;k<176;k+=64) {
        if(k%44>=16+2*params.rx) {continue;}
        let p=origin+vec2(i32(k%44),i32(k/44));let j=index(p);let v=state[j];
        let m=select(0.0lf,1.0lf,on_line(p));let g=f64(v.x);let c=f64(v.y);
        var s=array<f64,9>(m*c,m*g,m*c*c,m*c*g,m*g*g,0.0lf,0.0lf,0.0lf,0.0lf);
        if(params.lap==1) {
            let d=cached[j];let lg=f64(d.x);let lc=f64(d.y);
            let fg=select(0.0lf,m,channel(p)==1);let fc=m-fg;
            s[5]=fg*lc*lg;s[6]=fg*lc*lc;s[7]=fc*lg*lc;s[8]=fc*lg*lg;
        }
        tile[k]=s;
    }
    workgroupBarrier();
    if(id.x>=params.width || id.y>=params.height) {return;}
    let j=id.y*params.width+id.x;var s:array<f64,9>;
    for(var k=0u;k<=2*params.rx;k+=1) {let v=tile[local.y*44+local.x+k];for(var c=0u;c<9;c+=1) {s[c]+=v[c];}}
    row0[j]=vec4(pack(s[0]),pack(s[1]));
    row1[j]=vec4(pack(s[2]),pack(s[3]));
    row2[j]=vec4(pack(s[4]),pack(s[5]));
    row3[j]=vec4(pack(s[6]),pack(s[7]));
    row4[j]=vec4(pack(s[8]),0.0,0.0);
}
