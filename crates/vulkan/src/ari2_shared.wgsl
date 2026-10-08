// Shared native-f64 reciprocal ARI regression. Largest binding: 16 B/pixel.
struct Params { width:u32,height:u32,red_x:u32,red_y:u32,
    ari:u32,chroma:u32,direction:u32,color:u32,
    target_green:u32,rx:u32,ry:u32,lap:u32 }
@group(0) @binding(8) var<uniform> params:Params;
fn pack(v:f64)->vec2<f32> {let h=f32(v);return vec2(h,f32(v-f64(h)));}
fn unpack(v:vec2<f32>)->f64 {return f64(v.x)+f64(v.y);}
fn reflect(i:i32,n:u32)->i32 {let t=2*(i32(n)-1);let k=abs(i)%t;return select(t-k,k,k<i32(n));}
fn index(p:vec2<i32>)->u32 {return u32(reflect(p.y,params.height))*params.width+u32(reflect(p.x,params.width));}
fn channel(p:vec2<i32>)->u32 {
    let x=u32(p.x&1);let y=u32(p.y&1);
    if(x==params.red_x && y==params.red_y) {return 0;}
    if(x!=params.red_x && y!=params.red_y) {return 2;}
    return 1;
}
fn step()->vec2<i32> {return select(vec2(1,0),vec2(0,1),params.direction==1);}
fn on_line(p:vec2<i32>)->bool {let c=channel(p);return select(c==params.color,channel(p+step())==params.color,c==1);}

// chroma=2: diagonal R at B/B at R. chroma=3: chroma at G.
fn chroma_step()->vec2<i32> {
    if(params.chroma==2) {return select(vec2(1,1),vec2(1,-1),params.direction==1);}
    return step();
}
fn window_offset(u:i32,v:i32)->vec2<i32> {return select(vec2(u,v),vec2(u+v,u-v),params.chroma==2);}
fn value_mask(p:vec2<i32>)->f64 {return select(1.0lf,0.0lf,params.chroma==2 && channel(p)==1);}

fn compensating_one()->f32 {return bitcast<f32>(0x3f800000u | (params.width>>31));}
