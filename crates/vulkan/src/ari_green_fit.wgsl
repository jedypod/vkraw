@group(0) @binding(0) var<storage,read> row0:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> row1:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> row2:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read> row3:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read> row4:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> model0:array<vec4<f32>>;
@group(0) @binding(6) var<storage,read_write> model1:array<vec4<f32>>;
@group(0) @binding(7) var<storage,read_write> model2:array<vec4<f32>>;
const FIELDS:u32=9;
var<workgroup> tile:array<array<vec2<f32>,FIELDS>,184>;
// Each invocation advances four adjacent box totals. Original reflected samples
// are loaded before the barrier; no intermediate sum is reflected here.
@compute @workgroup_size(2,16) fn main(@builtin(local_invocation_index) li:u32,@builtin(local_invocation_id) local:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>) {
    let origin=vec2<i32>(group.xy)*vec2(2,64)-vec2(0,i32(params.ry));
    for(var k=li;k<184;k+=32) {
        if(k/2>=64+2*params.ry) {continue;}
        let j=index(origin+vec2(i32(k%2),i32(k/2)));
        let loaded=array<vec2<f32>,9>(row0[j].xy,row0[j].zw,row1[j].xy,row1[j].zw,row2[j].xy,row2[j].zw,row3[j].xy,row3[j].zw,row4[j].xy);for(var c=0u;c<FIELDS;c+=1) {tile[k][c]=loaded[c];}
    }
    workgroupBarrier();
    var totals:array<vec2<f32>,9>;
    let first=local.y*4*2+local.x;
    for(var k=0u;k<=2*params.ry;k+=1) {let v=tile[first+k*2];for(var c=0u;c<FIELDS;c+=1) {totals[c]=pair_add(totals[c],v[c]);}}
    for(var t=0u;t<4;t+=1) {
        if(t>0) {for(var c=0u;c<FIELDS;c+=1) {totals[c]=pair_add(totals[c],pair_add(-tile[first+(t-1)*2][c],tile[first+(t+2*params.ry)*2][c]));}}
        let id=group.xy*vec2(2u,64u)+vec2(local.x,local.y*4+t);
        if(id.x>=params.width || id.y>=params.height) {continue;}
        let j=id.y*params.width+id.x;
    let p=vec2<i32>(id.xy)-vec2(i32(params.rx),i32(params.ry));var n=0.0;var ng=0.0;var nc=0.0;
    for(var y=0u;y<2;y+=1) {for(var x=0u;x<2;x+=1) {
        let q=p+vec2(i32(x),i32(y));
        let count=f32((params.rx+select(0u,1u,x==0))*(params.ry+select(0u,1u,y==0)));
        if(on_line(q)) {n+=count;if(channel(q)==1) {ng+=count;} else {nc+=count;}}
    }}
    n=max(n,1.0);ng=max(ng,1.0);nc=max(nc,1.0);
    let stats=centered_statistics(totals[0],totals[1],totals[2],totals[3],totals[4],n);
    let eps=1e-4/(255.0*255.0);
    var ag=pair_div(stats[3],pair_add(select(stats[2],vec2(0.0),stats[2].x+stats[2].y<0.0),vec2(eps,0.0)));
    var ac=pair_div(stats[3],pair_add(select(stats[4],vec2(0.0),stats[4].x+stats[4].y<0.0),vec2(eps,0.0)));
    if(params.lap==1) {ag=pair_div(totals[5],pair_add(totals[6],vec2(eps*ng,0.0)));ac=pair_div(totals[7],pair_add(totals[8],vec2(eps*nc,0.0)));}
    var s:array<vec2<f32>,6>;
    for(var orientation=0u;orientation<2;orientation+=1) {
        let slope=select(ag,ac,orientation==1);
        let mi=select(stats[0],stats[1],orientation==1);let mp=select(stats[1],stats[0],orientation==1);
        let vi=select(stats[2],stats[4],orientation==1);let vp=select(stats[4],stats[2],orientation==1);
        let fit=fit_centered(slope,mi,mp,vi,stats[3],vp);
        s[3*orientation]=fit[0];s[3*orientation+1]=fit[1];s[3*orientation+2]=fit[2];
    }
    model0[j]=vec4(s[0],s[1]);model1[j]=vec4(s[2],s[3]);model2[j]=vec4(s[4],s[5]);
    }
}
