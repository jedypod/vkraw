// Residual interpolation and GBTF combination, ported from demosaic-rs residual.rs.
struct Params {
    width:u32,height:u32,red_x:u32,red_y:u32,direction:u32,color:u32,sample_green:u32,radius:u32
}
@group(0) @binding(0) var<storage,read> mosaic:array<f32>;
@group(0) @binding(1) var<storage,read_write> q0:array<f32>;
@group(0) @binding(2) var<storage,read_write> q1:array<f32>;
@group(0) @binding(3) var<storage,read_write> q2:array<f32>;
@group(0) @binding(4) var<storage,read_write> q3:array<f32>;
@group(0) @binding(5) var<storage,read_write> output:array<f32>;
@group(0) @binding(6) var<uniform> params:Params;
fn reflect(i:i32,n:u32)->i32 {
    let period=2*(i32(n)-1);
    let k=abs(i)%period;
    return select(period-k,k,k<i32(n));
}
fn reflected_coord(p:vec2<i32>)->vec2<i32> {
    return vec2(reflect(p.x,params.width),reflect(p.y,params.height));
}
fn index(p:vec2<i32>)->u32 {
    let q=reflected_coord(p);
    return u32(q.y)*params.width+u32(q.x);
}
fn channel(p:vec2<i32>)->u32 {
    let q=vec2<u32>(reflected_coord(p));
    if(q.x%2==params.red_x && q.y%2==params.red_y) {
        return 0;
    }
    if(q.x%2!=params.red_x && q.y%2!=params.red_y) {
        return 2;
    }
    return 1;
}
fn step()->vec2<i32> {
    return select(vec2(1,0),vec2(0,1),params.direction==1);
}
fn line_color(p:vec2<i32>)->u32 {
    let c=channel(p);
    return select(c,channel(reflected_coord(p)+step()),c==1);
}
fn q(p:vec2<i32>,which:u32)->f32 {
    let i=index(p);
    switch which {
        case 0: {
            return q0[i];
        }
        case 1: {
            return q1[i];
        }
        case 2: {
            return q2[i];
        }
        default: {
            return q3[i];
        }
    }
}
fn directional_residual(p:vec2<i32>,color:u32,green_sample:bool)->f32 {
    let c=channel(p);
    let sampled=select(c==color,c==1 && line_color(p)==color,green_sample);
    let which=select(0u,2u,color==2)+select(0u,1u,green_sample);
    return select(0.0,mosaic[index(p)]-q(p,which),sampled);
}
@compute @workgroup_size(16,16) fn differences(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {
        return;
    }
    let p=vec2<i32>(id.xy);
    let i=index(p);
    let color=line_color(p);
    let missing_green=channel(p)!=1;
    let s=step();
    let which=select(0u,2u,color==2)+select(0u,1u,missing_green);
    let estimate=q(p,which)+(directional_residual(p-s,color,missing_green)+directional_residual(p+s,color,missing_green))/2.0;
    output[i]=select(mosaic[i]-estimate,estimate-mosaic[i],missing_green);
}
@compute @workgroup_size(16,16) fn gradient_sums(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {
        return;
    }
    let p=vec2<i32>(id.xy);
    let i=index(p);
    var h=0.0;
    var v=0.0;
    for(var dy=-1;dy<=1;dy+=1) {
        for(var dx=-1;dx<=1;dx+=1) {
            let center=reflected_coord(p+vec2(dx,dy));
            h+=abs(q0[index(center-vec2(1,0))]-q0[index(center+vec2(1,0))]);
            v+=abs(q1[index(center-vec2(0,1))]-q1[index(center+vec2(0,1))]);
        }
    }
    q2[i]=h;
    q3[i]=v;
}
const TAPS:array<f32,5>=array<f32,5>(0.57034966,0.34593456,0.07718843,0.0063360125,0.00019133099);
@compute @workgroup_size(16,16) fn green_pass(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {
        return;
    }
    let p=vec2<i32>(id.xy);
    let i=index(p);
    if(channel(p)==1) {
        output[i]=mosaic[i];
        return;
    }
    var sum=0.0;
    var weights=0.0;
    for(var d=0u;d<4;d+=1) {
        var s=vec2(0,1);
        if(d<2) {
            s=vec2(1,0);
        }
        if(d%2==0) {
            s=-s;
        }
        let j=index(p+s);
        var gradient=q3[j];
        if(d<2) {
            gradient=q2[j];
        }
        let weight=1.0/(gradient*gradient+1e-2/(255.0*255.0));
        var difference=0.0;
        for(var k=0u;k<5;k+=1) {
            let t=index(p+i32(k)*s);
            var value=q1[t];
            if(d<2) {
                value=q0[t];
            }
            difference+=TAPS[k]*value;
        }
        sum+=weight*difference;
        weights+=weight;
    }
    output[i]=mosaic[i]+sum/weights;
}
fn chroma_residual(p:vec2<i32>)->f32 {
    return select(0.0,mosaic[index(p)]-q0[index(p)],channel(p)==params.color);
}
@compute @workgroup_size(16,16) fn chroma_pass(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {
        return;
    }
    let p=vec2<i32>(id.xy);
    let i=index(p);
    if(channel(p)==params.color) {
        output[i]=mosaic[i];
        return;
    }
    let diagonal=(chroma_residual(p+vec2(-1,-1))+chroma_residual(p+vec2(1,-1))+chroma_residual(p+vec2(-1,1))+chroma_residual(p+vec2(1,1)))/4.0;
    let axial=(chroma_residual(p+vec2(-1,0))+chroma_residual(p+vec2(1,0))+chroma_residual(p+vec2(0,-1))+chroma_residual(p+vec2(0,1)))/2.0;
    output[i]=q0[i]+diagonal+axial;
}
