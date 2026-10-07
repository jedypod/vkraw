@group(0) @binding(0) var<storage,read> row0:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> row1:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> row2:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read> row3:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read> row4:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> model0:array<vec4<f32>>;
@group(0) @binding(6) var<storage,read_write> model1:array<vec4<f32>>;
@group(0) @binding(7) var<storage,read_write> model2:array<vec4<f32>>;
const FIELDS:u32=9;
var<workgroup> tile:array<array<f64,FIELDS>,184>;
// Each invocation advances four adjacent box sums. Original reflected samples
// are loaded before the barrier; no intermediate sum is reflected here.
@compute @workgroup_size(2,16) fn main(@builtin(local_invocation_index) li:u32,@builtin(local_invocation_id) local:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>) {
    let origin=vec2<i32>(group.xy)*vec2(2,64)-vec2(0,i32(params.ry));
    for(var k=li;k<184;k+=32) {
        if(k/2>=64+2*params.ry) {continue;}
        let j=index(origin+vec2(i32(k%2),i32(k/2)));
        let loaded=array<f64,9>(unpack(row0[j].xy),unpack(row0[j].zw),unpack(row1[j].xy),unpack(row1[j].zw),unpack(row2[j].xy),unpack(row2[j].zw),unpack(row3[j].xy),unpack(row3[j].zw),unpack(row4[j].xy));for(var c=0u;c<FIELDS;c+=1) {tile[k][c]=loaded[c];}
    }
    workgroupBarrier();
    var sums:array<f64,9>;
    let first=local.y*4*2+local.x;
    for(var k=0u;k<=2*params.ry;k+=1) {let v=tile[first+k*2];for(var c=0u;c<FIELDS;c+=1) {sums[c]+=v[c];}}
    for(var t=0u;t<4;t+=1) {
        if(t>0) {for(var c=0u;c<FIELDS;c+=1) {sums[c]+=-tile[first+(t-1)*2][c]+tile[first+(t+2*params.ry)*2][c];}}
        let id=group.xy*vec2(2u,64u)+vec2(local.x,local.y*4+t);
        if(id.x>=params.width || id.y>=params.height) {continue;}
        let j=id.y*params.width+id.x;
    let p=vec2<i32>(id.xy)-vec2(i32(params.rx),i32(params.ry));var n=0.0lf;var ng=0.0lf;var nc=0.0lf;
    for(var y=0u;y<2;y+=1) {for(var x=0u;x<2;x+=1) {
        let q=p+vec2(i32(x),i32(y));
        let count=f64((params.rx+select(0u,1u,x==0))*(params.ry+select(0u,1u,y==0)));
        if(on_line(q)) {n+=count;if(channel(q)==1) {ng+=count;} else {nc+=count;}}
    }}
    n=max(n,1.0lf);ng=max(ng,1.0lf);nc=max(nc,1.0lf);
    let sc=sums[0];let sg=sums[1];let scc=sums[2];let scg=sums[3];let sgg=sums[4];
    let inv_n=1.0lf/n;let eps=1e-4lf/(255.0lf*255.0lf);let cov=scg*inv_n-(sc*inv_n)*(sg*inv_n);
    var ag=cov/(max(scc*inv_n-(sc*inv_n)*(sc*inv_n),0.0lf)+eps);
    var ac=cov/(max(sgg*inv_n-(sg*inv_n)*(sg*inv_n),0.0lf)+eps);
    if(params.lap==1) {ag=sums[5]/(sums[6]+eps*ng);ac=sums[7]/(sums[8]+eps*nc);}
    var s:array<f64,6>;
    for(var orientation=0u;orientation<2;orientation+=1) {
        let a=select(ag,ac,orientation==1);let si=select(sc,sg,orientation==1);let sp=select(sg,sc,orientation==1);
        let sii=select(scc,sgg,orientation==1);let spp=select(sgg,scc,orientation==1);let b=(sp-a*si)*inv_n;
        let cost=(sii*a*a+b*b*n+spp+2.0lf*a*b*si-2.0lf*b*sp-2.0lf*a*scg)*inv_n;
        let d=1.0lf/max(sqrt(max(cost,0.0lf)),1e-3lf/255.0lf);
        s[3*orientation]=d;s[3*orientation+1]=a*d;s[3*orientation+2]=b*d;
    }
    model0[j]=vec4(pack(s[0]),pack(s[1]));
    model1[j]=vec4(pack(s[2]),pack(s[3]));
    model2[j]=vec4(pack(s[4]),pack(s[5]));
    }
}
