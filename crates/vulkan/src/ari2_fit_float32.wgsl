@group(0) @binding(0) var<storage,read> green:array<f32>;
@group(0) @binding(1) var<storage,read> state:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> laps:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> model0:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> model1:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> model2:array<vec4<f32>>;

@group(0) @binding(6) var<storage,read_write> row3:array<vec4<f32>>;
// Extend intermediate centers through the second-pass halo. Reflect only
// original image samples; reflecting row sums changes diagonal border results.
fn row_index(p:vec2<i32>)->u32 {return u32(p.y+3)*(params.width+6)+u32(p.x+3);}
@compute @workgroup_size(16,16) fn moments(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width+6 || id.y>=params.height+6) {return;}
    let p=vec2<i32>(id.xy)-vec2(3);var s:array<vec2<f32>,7>;
    for(var u=-i32(params.rx);u<=i32(params.rx);u+=1) {
        let q=p+window_offset(u,0);let k=index(q);let m=f32(value_mask(q));let g=green[k];let t=state[k][params.color/2];
        s[0]=pair_add(s[0],vec2(m*g,0.0));s[1]=pair_add(s[1],pair_product(m*g,g));s[2]=pair_add(s[2],vec2(m*t,0.0));s[3]=pair_add(s[3],pair_product(m*g,t));s[4]=pair_add(s[4],pair_product(m*t,t));
        if(params.lap==1) {
            let mask=select(channel(q)!=1,channel(q)==params.color,params.chroma==2);
            let f=select(0.0,1.0,mask);let d=laps[k];
            s[5]=pair_add(s[5],pair_product(f*d.x,d[params.color/2+1]));s[6]=pair_add(s[6],pair_product(f*d.x,d.x));
        }
    }
    let j=id.y*(params.width+6)+id.x;
    model0[j]=vec4(s[0],s[1]);model1[j]=vec4(s[2],s[3]);model2[j]=vec4(s[4],s[5]);row3[j]=vec4(s[6],0.0,0.0);
}

fn guide(p:vec2<i32>)->f32 {return green[index(p)]*f32(value_mask(p));}
@compute @workgroup_size(16,16) fn cache(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);let j=id.y*params.width+id.x;let d=2*chroma_step();
    if(params.chroma==2 && channel(p)==1) {laps[j]=vec4(0.0);return;}
    let g=guide(p);let gr=guide(p+d);let gl=guide(p-d);let gh=f32(2.0lf*f64(g)-f64(gr));let lg=f32(f64(gh)-f64(gl));
    let c=state[j].xy;let r=state[index(p+d)].xy;let l=state[index(p-d)].xy;
    let h=vec2(f32(2.0lf*f64(c.x)-f64(r.x)),f32(2.0lf*f64(c.y)-f64(r.y)));
    laps[j]=vec4(lg,f32(f64(h.x)-f64(l.x)),f32(f64(h.y)-f64(l.y)),0.0);
}
