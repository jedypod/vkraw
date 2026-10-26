// Device-resident RI differences, green combination and chroma.
struct Params { width:u32,height:u32,red_x:u32,red_y:u32,
    pad0:u32,chroma:u32,direction:u32,color:u32,
    target_green:u32,rx:u32,ry:u32,pad1:u32 }
@group(0) @binding(0) var<storage,read> mosaic:array<f32>;
@group(0) @binding(1) var<storage,read_write> state:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read_write> estimates:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> auxiliary:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> scratch:array<vec4<f32>>;
@group(0) @binding(7) var<storage,read_write> output:array<f32>;
@group(0) @binding(8) var<uniform> params:Params;
// PAIRED_ARITHMETIC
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
fn step()->vec2<i32> { return select(vec2(1,0),vec2(0,1),params.direction==1); }
fn refined(p:vec2<i32>,green:bool)->f32 {
    let q=reflected_coord(p); let i=index(q);
    if((channel(q)==1)==green) { return mosaic[i]; }
    let c=select(1u,0u,green); let s=step();
    let left=index(q-s); let right=index(q+s);
    let l=mosaic[left]-estimates[left][c];
    let r=mosaic[right]-estimates[right][c];
    let sum=l+r;
    return fma(sum,0.5,estimates[i][c]);
}
@compute @workgroup_size(16,16) fn differences(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) { return; }
    let p=vec2<i32>(id.xy); let i=index(p);
    let d=select(refined(p,true)-mosaic[i],mosaic[i]-refined(p,false),channel(p)==1);
    auxiliary[i][params.direction]=d;
}
fn dif_gradient(p:vec2<i32>)->vec2<f32> {
    let q=reflected_coord(p);
    return abs(vec2(auxiliary[index(q-vec2(1,0))].x-auxiliary[index(q+vec2(1,0))].x,
        auxiliary[index(q-vec2(0,1))].y-auxiliary[index(q+vec2(0,1))].y));
}
@compute @workgroup_size(16,16) fn gradients_horizontal(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) { return; }
    let p=vec2<i32>(id.xy); let i=index(p);
    var sums=vec2(0.0);
    for(var dx=-2;dx<=2;dx+=1) { sums+=dif_gradient(p+vec2(dx,0)); }
    scratch[i]=vec4(sums,0.0,0.0);
}
@compute @workgroup_size(16,16) fn gradients_vertical(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) { return; }
    let p=vec2<i32>(id.xy); let i=index(p);
    var sums=vec2(0.0);
    for(var dy=-2;dy<=2;dy+=1) { sums+=scratch[index(p+vec2(0,dy))].xy; }
    estimates[i]=vec4(sums,0.0,0.0);
}
const TAPS:array<f32,5>=array<f32,5>(0.5703496647219384,0.3459345584106765,0.07718843341905061,0.006336012450983672,0.000191330997350938);
@compute @workgroup_size(16,16) fn combine_ri(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) { return; }
    let p=vec2<i32>(id.xy); let i=index(p);
    var g=mosaic[i];
    if(channel(p)!=1) {
        let sums=vec4(estimates[index(p-vec2(2,0))].x,estimates[index(p+vec2(2,0))].x,
            estimates[index(p-vec2(0,2))].y,estimates[index(p+vec2(0,2))].y);
        let denom=sums*sums+vec4(1e-32/(255.0*255.0));
        let weights=vec4(min(min(denom.x,denom.y),min(denom.z,denom.w)))/denom;
        var differences=vec4(0.0);
        for(var k=0u;k<5;k+=1) {
            let t=i32(k);
            differences+=TAPS[k]*vec4(auxiliary[index(p-vec2(t,0))].x,auxiliary[index(p+vec2(t,0))].x,
                auxiliary[index(p-vec2(0,t))].y,auxiliary[index(p+vec2(0,t))].y);
        }
        g+=dot(weights,differences)/dot(weights,vec4(1.0));
    }
    state[i]=vec2(g,0.0); output[i]=g;
}
fn residual(p:vec2<i32>)->f32 {
    let q=reflected_coord(p); let i=index(q);
    return select(0.0,mosaic[i]-estimates[i].y,channel(q)==params.color);
}
@compute @workgroup_size(16,16) fn chroma_finish(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) { return; }
    let p=vec2<i32>(id.xy); let i=index(p);
    var v=mosaic[i];
    if(channel(p)!=params.color) {
        var sum=vec2(0.0);

            let axial=residual(p-vec2(1,0))+residual(p+vec2(1,0))+residual(p-vec2(0,1))+residual(p+vec2(0,1));
            let diagonal=residual(p-vec2(1,1))+residual(p+vec2(1,-1))+residual(p+vec2(-1,1))+residual(p+vec2(1,1));
            sum=vec2(axial/2.0+diagonal/4.0,0.0);

        v=pair_add(vec2(estimates[i].y,0.0),sum).x;
    }
    output[i]=v;
}
