@group(0) @binding(0) var<storage,read_write> green:array<f32>;
@group(0) @binding(1) var<storage,read_write> state:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> laps:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> model0:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> model1:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> model2:array<vec4<f32>>;

@compute @workgroup_size(16,16) fn fit(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);let j=id.y*params.width+id.x;var s:array<f64,15>;
    for(var v=-i32(params.ry);v<=i32(params.ry);v+=1) {for(var u=-i32(params.rx);u<=i32(params.rx);u+=1) {
        let q=p+window_offset(u,v);let k=index(q);let m=value_mask(q);let g=f64(green[k])*m;let t=state[k].xy;
        s[0]+=m;s[1]+=m*g;s[2]+=m*g*g;
        let d=laps[k];let lg=f64(d.x);
        for(var c=0u;c<2;c+=1) {
            let b=3+6*c;let target_value=f64(t[c]);
            s[b]+=m*target_value;s[b+1]+=m*g*target_value;s[b+2]+=m*target_value*target_value;
            if(params.lap==1) {
                let mask=select(channel(q)!=1,channel(q)==2*c,params.chroma==2);let f=select(0.0lf,1.0lf,mask);
                s[b+3]+=f*lg*f64(d[c+1]);s[b+4]+=f*lg*lg;s[b+5]+=f;
            }
        }
    }}
    let n=max(s[0],1.0lf);let si=s[1];let sii=s[2];let eps=1e-4lf/(255.0lf*255.0lf);var coefficients:array<f64,6>;
    for(var c=0u;c<2;c+=1) {
        let k=3+6*c;let sp=s[k];let sip=s[k+1];let spp=s[k+2];
        var a=(sip/n-(si/n)*(sp/n))/(max(sii/n-(si/n)*(si/n),0.0lf)+eps);
        if(params.lap==1) {let nf=max(s[k+5],1.0lf);a=(s[k+3]/nf)/(s[k+4]/nf+eps);}
        let b=(sp-a*si)/n;let cost=(sii*a*a+b*b*n+spp+2.0lf*a*b*si-2.0lf*b*sp-2.0lf*a*sip)/n;
        let w=1.0lf/max(sqrt(max(cost,0.0lf)),1e-3lf/255.0lf);
        coefficients[3*c]=w;coefficients[3*c+1]=a*w;coefficients[3*c+2]=b*w;
    }
    model0[j]=vec4(pack(coefficients[0]),pack(coefficients[1]));model1[j]=vec4(pack(coefficients[2]),pack(coefficients[3]));model2[j]=vec4(pack(coefficients[4]),pack(coefficients[5]));
}
fn guide(p:vec2<i32>)->f32 {return green[index(p)]*f32(value_mask(p));}
@compute @workgroup_size(16,16) fn cache(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);let j=id.y*params.width+id.x;let d=2*chroma_step();
    let g=guide(p);let gr=guide(p+d);let gl=guide(p-d);let gh=f32(2.0lf*f64(g)-f64(gr));let lg=f32(f64(gh)-f64(gl));
    let c=state[j].xy;let r=state[index(p+d)].xy;let l=state[index(p-d)].xy;
    let h=vec2(f32(2.0lf*f64(c.x)-f64(r.x)),f32(2.0lf*f64(c.y)-f64(r.y)));
    laps[j]=vec4(lg,f32(f64(h.x)-f64(l.x)),f32(f64(h.y)-f64(l.y)),0.0);
}
