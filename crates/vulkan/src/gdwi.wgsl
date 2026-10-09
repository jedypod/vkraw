// Port of Jed Smith's GDWI (Wang & Jeon green, Lu & Tan chroma).
// Constants, stage ordering and CFA-preserving reflected borders match CPU.
struct Params {
    width:u32, height:u32, red_x:u32, red_y:u32
}
@group(0) @binding(0) var<storage,read> mosaic:array<f32>;
@group(0) @binding(1) var<storage,read_write> green:array<f32>;
@group(0) @binding(2) var<storage,read_write> diagonal_r:array<f32>;
@group(0) @binding(3) var<storage,read_write> diagonal_b:array<f32>;
@group(0) @binding(4) var<storage,read_write> red:array<f32>;
@group(0) @binding(5) var<storage,read_write> blue:array<f32>;
@group(0) @binding(6) var<uniform> params:Params;
fn reflect(i:i32,n:u32)->u32 {
    let period=2*(i32(n)-1);
    let k=abs(i)%period;
    return u32(select(period-k,k,k<i32(n)));
}
fn index(p:vec2<i32>)->u32 {
    return reflect(p.y,params.height)*params.width+reflect(p.x,params.width);
}
fn channel(p:vec2<u32>)->u32 {
    if (p.x%2==params.red_x && p.y%2==params.red_y){
        return 0;
    }
    if(p.x%2!=params.red_x && p.y%2!=params.red_y){
        return 2;
    }
    return 1;
}
fn offset(d:u32,i:i32,j:i32,diagonal:bool)->vec2<i32>{
    if(diagonal){
        return vec2<i32>(j*select(1,-1,d%2==1),i*select(1,-1,d>=2));
    }
    if(d<2){
        return vec2<i32>(j,i*select(1,-1,d==1));
    }
    return vec2<i32>(i*select(1,-1,d==3),j);
}
fn m(p:vec2<i32>,d:u32,i:i32,j:i32,diag:bool)->f32{
    return mosaic[index(p+offset(d,i,j,diag))];
}
fn g(p:vec2<i32>,d:u32,i:i32,j:i32,diag:bool)->f32{
    return green[index(p+offset(d,i,j,diag))];
}
fn chroma(p:vec2<i32>,c:u32,diag:bool)->f32 {
    var sum=0.0;
    var total=0.0;
    for(var d=0u;d<4;d+=1){
        var estimate:f32;
        var gradient:f32;
        if(diag){
            estimate=m(p,d,-1,-1,true)+(g(p,d,0,0,true)-g(p,d,-1,-1,true));
            gradient=abs(g(p,d,-2,-2,true)-g(p,d,-1,-1,true))+abs(g(p,d,-1,-1,true)-g(p,d,0,0,true))
            +abs(g(p,d,-1,-2,true)-g(p,d,0,-1,true))/2.0+abs(g(p,d,-2,-1,true)-g(p,d,-1,0,true))/2.0;
        }
        else{
            let neighbor=index(p+offset(d,-1,0,false));
            var sample:f32;
            if(c==0){
                sample=diagonal_r[neighbor];
            }
            else{
                sample=diagonal_b[neighbor];
            }
            estimate=sample+(g(p,d,0,0,false)-g(p,d,-1,0,false));
            gradient=abs(g(p,d,0,0,false)-g(p,d,-1,0,false))+abs(g(p,d,-1,0,false)-g(p,d,-2,0,false))
            +abs(g(p,d,0,-1,false)-g(p,d,-1,-1,false))/2.0+abs(g(p,d,-1,-1,false)-g(p,d,-2,-1,false))/2.0
            +abs(g(p,d,0,1,false)-g(p,d,-1,1,false))/2.0+abs(g(p,d,-1,1,false)-g(p,d,-2,1,false))/2.0;
        }
        let weight=1.0/(1.0+255.0*gradient);
        sum+=weight*estimate;
        total+=weight;
    }
    return sum/total;
}
const OFFSETS:array<vec2<i32>,8>=array<vec2<i32>,8>(vec2(-4,3),vec2(-3,2),vec2(-2,1),vec2(-1,0),vec2(0,-1),vec2(1,-2),vec2(2,-3),vec2(3,-4));
const TAPS:array<f32,8>=array<f32,8>(-1.0,4.0,-11.0,40.0,40.0,-11.0,4.0,-1.0);
@compute @workgroup_size(16,16) fn green_pass(@builtin(global_invocation_id) id:vec3<u32>){
    if(id.x>=params.width || id.y>=params.height){
        return;
    }
    let pos=vec2<i32>(id.xy);
    let idx=id.y*params.width+id.x;
    if(channel(id.xy)==1){
        green[idx]=mosaic[idx];
        return;
    }
    var sum=0.0;
    var total=0.0;
    for(var d=0u;d<4;d+=1){
        let estimate=m(pos,d,-1,0,false)+(m(pos,d,0,0,false)-m(pos,d,-2,0,false))/2.0;
        let gradient=abs(m(pos,d,-2,-1,false)-m(pos,d,0,-1,false))+abs(m(pos,d,-3,0,false)-m(pos,d,-1,0,false))
        +abs(m(pos,d,-2,1,false)-m(pos,d,0,1,false))+abs(m(pos,d,-3,-1,false)-m(pos,d,-1,-1,false))
        +abs(m(pos,d,-3,1,false)-m(pos,d,-1,1,false))+abs(m(pos,d,-2,0,false)-m(pos,d,0,0,false))+1e-6;
        let weight=1.0/gradient;
        sum+=weight*estimate;
        total+=weight;
    }
    for(var d=0u;d<4;d+=1){
        var estimate=0.0;
        for(var k=0u;k<8;k+=1){
            estimate+=TAPS[k]*m(pos,d,OFFSETS[k].x,OFFSETS[k].y,true);
        }
        estimate/=64.0;
        let gradient=abs(m(pos,d,-2,-1,true)-m(pos,d,-1,0,true))+abs(m(pos,d,-1,0,true)-m(pos,d,0,1,true))
        +abs(m(pos,d,-1,-2,true)-m(pos,d,0,-1,true))+abs(m(pos,d,0,-1,true)-m(pos,d,1,0,true))
        +abs(m(pos,d,-1,-1,true)-m(pos,d,1,1,true))+abs(m(pos,d,-2,-2,true)-m(pos,d,0,0,true))+1e-6;
        let weight=1.0/gradient;
        sum+=weight*estimate;
        total+=weight;
    }
    green[idx]=sum/total;
}
@compute @workgroup_size(16,16) fn diagonal_pass(@builtin(global_invocation_id) id:vec3<u32>){
    if(id.x>=params.width || id.y>=params.height){
        return;
    }
    let p=vec2<i32>(id.xy);
    let idx=id.y*params.width+id.x;
    let c=channel(id.xy);
    if(c==0){
        diagonal_r[idx]=mosaic[idx];
        diagonal_b[idx]=chroma(p,2,true);
    }
    else if(c==2){
        diagonal_r[idx]=chroma(p,0,true);
        diagonal_b[idx]=mosaic[idx];
    }
    else{
        diagonal_r[idx]=0.0;
        diagonal_b[idx]=0.0;
    }
}
@compute @workgroup_size(16,16) fn axial_pass(@builtin(global_invocation_id) id:vec3<u32>){
    if(id.x>=params.width || id.y>=params.height){
        return;
    }
    let p=vec2<i32>(id.xy);
    let idx=id.y*params.width+id.x;
    if(channel(id.xy)==1){
        red[idx]=chroma(p,0,false);
        blue[idx]=chroma(p,2,false);
    }
    else{
        red[idx]=diagonal_r[idx];
        blue[idx]=diagonal_b[idx];
    }
}

// Lu & Tan equations 2 and 7: four axial estimates (no median post-process).
@compute @workgroup_size(16,16) fn dwi_green_pass(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height){return;}
    let pos=vec2<i32>(id.xy);
    let idx=id.y*params.width+id.x;
    if(channel(id.xy)==1){green[idx]=mosaic[idx];return;}
    var sum=0.0; var total=0.0;
    for(var d=0u;d<4;d+=1) {
        let estimate=m(pos,d,-1,0,false)+(m(pos,d,0,0,false)-m(pos,d,-2,0,false))/2.0;
        let gradient=abs(m(pos,d,1,0,false)-m(pos,d,-1,0,false))+abs(m(pos,d,-1,0,false)-m(pos,d,-3,0,false))
            +abs(m(pos,d,0,0,false)-m(pos,d,-2,0,false))+abs(m(pos,d,0,-1,false)-m(pos,d,-2,-1,false))/2.0
            +abs(m(pos,d,0,1,false)-m(pos,d,-2,1,false))/2.0;
        let weight=1.0/(1.0+255.0*gradient);
        sum+=weight*estimate; total+=weight;
    }
    green[idx]=sum/total;
}
// Malvar, He & Cutler 2004, Fig. 2. Fused 5x5 fixed linear filters.
@compute @workgroup_size(16,16) fn mhc_pass(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) { return; }
    let p=vec2<i32>(id.xy); let i=index(p); let here=mosaic[i];
    let h=mosaic[index(p-vec2(1,0))]+mosaic[index(p+vec2(1,0))];
    let v=mosaic[index(p-vec2(0,1))]+mosaic[index(p+vec2(0,1))];
    let diagonal=mosaic[index(p-vec2(1,1))]+mosaic[index(p+vec2(1,-1))]+mosaic[index(p+vec2(-1,1))]+mosaic[index(p+vec2(1,1))];
    let fh=mosaic[index(p-vec2(2,0))]+mosaic[index(p+vec2(2,0))];
    let fv=mosaic[index(p-vec2(0,2))]+mosaic[index(p+vec2(0,2))];
    let c=channel(id.xy);
    if(c==1) {
        let green_sum=5.0*here-diagonal;
        let row=(green_sum-fh+0.5*fv+4.0*h)*0.125;
        let column=(green_sum-fv+0.5*fh+4.0*v)*0.125;
        let red_row=channel(id.xy+vec2(1u,0u))==0;
        red[i]=select(column,row,red_row); green[i]=here; blue[i]=select(row,column,red_row);
    } else {
        let delta=here-(fh+fv)*0.25;
        let g=(h+v)*0.25+0.5*delta; let other=diagonal*0.25+0.75*delta;
        red[i]=select(other,here,c==0); green[i]=g; blue[i]=select(here,other,c==0);
    }
}
