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
    var s:array<vec2<f32>,7>;
    for(var v=-i32(params.ry);v<=i32(params.ry);v+=1) {
        let k=row_index(p+window_offset(0,v));let a=row0[k];let b=row1[k];let c=row2[k];
        let t=array<vec2<f32>,7>(a.xy,a.zw,b.xy,b.zw,c.xy,c.zw,row3[k].xy);
        for(var f=0u;f<7;f+=1) {s[f]=pair_add(s[f],t[f]);}
    }
    let n=f32((2*params.rx+1)*(2*params.ry+1));let eps=1e-4/(255.0*255.0);
    let stats=centered_statistics(s[0],s[2],s[1],s[3],s[4],n);
    var a=pair_div(stats[3],pair_add(select(stats[2],vec2(0.0),stats[2].x+stats[2].y<0.0),vec2(eps,0.0)));
    if(params.lap==1) {
        var nf=0.0lf;let corner=p+window_offset(-i32(params.rx),-i32(params.ry));
        for(var y=0u;y<2;y+=1) {for(var x=0u;x<2;x+=1) {
            let c=channel(corner+window_offset(i32(x),i32(y)));
            if(select(c!=1,c==params.color,params.chroma==2)) {
                nf+=f64(params.rx+select(0u,1u,x==0))*f64(params.ry+select(0u,1u,y==0));
            }
        }}
        nf=max(nf,1.0lf);a=pair_div(s[5],pair_add(s[6],vec2(eps*f32(nf),0.0)));
    }
    let fit=fit_centered(a,stats[0],stats[1],stats[2],stats[3],stats[4]);let w=fit[0];let aw=fit[1];let bw=fit[2];
    if(params.color==0) {model0[j]=vec4(w,aw);model1[j]=vec4(bw,model1[j].zw);}
    else {model1[j]=vec4(model1[j].xy,w);model2[j]=vec4(aw,bw);}
}
