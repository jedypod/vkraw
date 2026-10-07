@group(0) @binding(0) var<storage,read> row0:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> row1:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> row2:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read> row3:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> model0:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> model1:array<vec4<f32>>;
@group(0) @binding(6) var<storage,read_write> model2:array<vec4<f32>>;
fn row_index(p:vec2<i32>)->u32 {return u32(p.y+3)*(params.width+6)+u32(p.x+3);}
@compute @workgroup_size(16,16) fn fit(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);let j=id.y*params.width+id.x;
    if(params.chroma==2 && channel(p)==1) {return;}
    var s:array<f64,7>;
    for(var v=-i32(params.ry);v<=i32(params.ry);v+=1) {
        let k=row_index(p+window_offset(0,v));let a=row0[k];let b=row1[k];let c=row2[k];
        let t=array<f64,7>(unpack(a.xy),unpack(a.zw),unpack(b.xy),unpack(b.zw),unpack(c.xy),unpack(c.zw),unpack(row3[k].xy));
        for(var f=0u;f<7;f+=1) {s[f]+=t[f];}
    }
    let n=f64((2*params.rx+1)*(2*params.ry+1));let si=s[0];let sii=s[1];let sp=s[2];let sip=s[3];let spp=s[4];let inv_n=1.0lf/n;let eps=1e-4lf/(255.0lf*255.0lf);
    var a=(sip*inv_n-(si*inv_n)*(sp*inv_n))/(max(sii*inv_n-(si*inv_n)*(si*inv_n),0.0lf)+eps);
    if(params.lap==1) {
        var nf=0.0lf;let corner=p+window_offset(-i32(params.rx),-i32(params.ry));
        for(var y=0u;y<2;y+=1) {for(var x=0u;x<2;x+=1) {
            let c=channel(corner+window_offset(i32(x),i32(y)));
            if(select(c!=1,c==params.color,params.chroma==2)) {
                nf+=f64(params.rx+select(0u,1u,x==0))*f64(params.ry+select(0u,1u,y==0));
            }
        }}
        nf=max(nf,1.0lf);a=s[5]/(s[6]+eps*nf);
    }
    let b=(sp-a*si)*inv_n;let cost=(sii*a*a+b*b*n+spp+2.0lf*a*b*si-2.0lf*b*sp-2.0lf*a*sip)*inv_n;
    let w=1.0lf/max(sqrt(max(cost,0.0lf)),1e-3lf/255.0lf);
    if(params.color==0) {model0[j]=vec4(pack(w),pack(a*w));model1[j]=vec4(pack(b*w),model1[j].zw);}
    else {model1[j]=vec4(model1[j].xy,pack(w));model2[j]=vec4(pack(a*w),pack(b*w));}
}
