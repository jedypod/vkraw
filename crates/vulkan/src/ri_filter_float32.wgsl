// RI (ICIP 2013): specialized four-moment, unweighted guided filter.
// Separable compensated moments; 16 bytes/pixel maximum per binding.
struct Params { width:u32,height:u32,red_x:u32,red_y:u32,
    ari:u32,chroma:u32,direction:u32,color:u32,
    target_green:u32,rx:u32,ry:u32,lap:u32 }
@group(0) @binding(0) var<storage,read> mosaic:array<f32>;
@group(0) @binding(1) var<storage,read_write> state:array<vec2<f32>>;
@group(0) @binding(2) var<storage,read_write> row0:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> row1:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> row2:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> row3:array<vec4<f32>>;
@group(0) @binding(6) var<storage,read_write> model_hi:array<vec4<f32>>;
@group(0) @binding(7) var<storage,read_write> model_lo:array<vec4<f32>>;
@group(0) @binding(8) var<uniform> params:Params;
// Native f64 prevents cancellation in covariance and RMS-cost fitting.
// Pack statistics into two f32 components between passes (about 48 bits).
fn pack(v:f64)->vec2<f32> { let hi=f32(v); return vec2(hi,f32(v-f64(hi))); }
fn unpack(v:vec2<f32>)->f64 { return f64(v.x)+f64(v.y); }
// Compensated FP32 image reductions. Reductions and fitting use only FP32 instructions.
fn pair_product(a:f32,b:f32)->vec2<f32> {
    let hi=a*b;
    return vec2(hi,fma(a,b,-hi));
}
// The runtime unit prevents reassociation from collapsing error-free sums.
// Its exact value is one for every admitted frame (width < 2^31).
fn pair_add(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {
    let h=two_sum(a.x,b.x);return two_sum(h.x,h.y+a.y+b.y);
}
fn pair_mul(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {
    return pair_add(pair_product(a.x,b.x),vec2(a.x*b.y+a.y*b.x,0.0));
}
fn pair_div(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {
    let hi=a.x/b.x;
    let remainder=pair_add(a,-pair_mul(b,vec2(hi,0.0)));
    return pair_add(vec2(hi,0.0),vec2((remainder.x+remainder.y)/b.x,0.0));
}

fn two_sum(a:f32,b:f32)->vec2<f32> {
    let swap=abs(b)>abs(a);let x=select(a,b,swap);let y=select(b,a,swap);
    let s=x+y;let e=fma(-compensating_one(),s,x)+y;
    return vec2(s,e);
}

// Paired FP32 retains low components through covariance cancellation. No f64.
fn centered_statistics(si:vec2<f32>,sp:vec2<f32>,sii:vec2<f32>,sip:vec2<f32>,spp:vec2<f32>,n:f32)->array<vec2<f32>,5> {
    let count=vec2(n,0.0);let mi=pair_div(si,count);let mp=pair_div(sp,count);
    let vi=pair_add(pair_div(sii,count),-pair_mul(mi,mi));
    let cov=pair_add(pair_div(sip,count),-pair_mul(mi,mp));
    let vp=pair_add(pair_div(spp,count),-pair_mul(mp,mp));
    return array<vec2<f32>,5>(mi,mp,vi,cov,vp);
}
fn fit_centered(a:vec2<f32>,mi:vec2<f32>,mp:vec2<f32>,vi:vec2<f32>,cov:vec2<f32>,vp:vec2<f32>)->array<vec2<f32>,3> {
    let b=pair_add(mp,-pair_mul(a,mi));
    let cost=pair_add(pair_add(pair_mul(vi,pair_mul(a,a)),vp),-pair_mul(cov,a*2.0));
    let weight=1.0/max(sqrt(max(cost.x+cost.y,0.0)),1e-3/255.0);
    let w=vec2(weight,0.0);
    return array<vec2<f32>,3>(w,pair_mul(a,w),pair_mul(b,w));
}

fn compensating_one()->f32 {return bitcast<f32>(0x3f800000u | (params.width>>31));}
fn reflect(i:i32,n:u32)->i32 {
    let period=2*(i32(n)-1);
    let k=abs(i)%period;
    return select(period-k,k,k<i32(n));
}
fn coord(p:vec2<i32>)->vec2<i32> {
    return vec2(reflect(p.x,params.width),reflect(p.y,params.height));
}
fn index(p:vec2<i32>)->u32 {
    let q=coord(p);
    return u32(q.y)*params.width+u32(q.x);
}
fn channel(p:vec2<i32>)->u32 {
    let q=vec2<u32>(coord(p));
    if(q.x%2==params.red_x && q.y%2==params.red_y) {
        return 0;
    }
    if(q.x%2!=params.red_x && q.y%2!=params.red_y) {
        return 2;
    }
    return 1;
}
fn step()->vec2<i32> { return select(vec2(1,0),vec2(0,1),params.direction==1); }
fn on_line(p:vec2<i32>)->bool {
    let q=coord(p);
    let c=channel(q);
    return select(c==params.color,channel(q+step())==params.color,c==1);
}
fn sample_mask(p:vec2<i32>)->f32 {
    let q=coord(p);
    if(params.chroma==1 || params.target_green==0) { return select(0.0,1.0,channel(q)==params.color); }
    return select(0.0,1.0,channel(q)==1 && on_line(q));
}
fn source(p:vec2<i32>)->vec3<f32> {
    let q=coord(p);
    let j=index(q);
    let c=channel(q);
    let mask=sample_mask(q);
    if(params.chroma==1) { return vec3(state[j].x,mosaic[j]*mask,mask); }
    if(params.ari==1) {
        let v=state[j];
        return vec3(select(v.xy,v.yx,params.target_green==1),select(0.0,1.0,on_line(q)));
    }
    let s=step();
    let raw=mosaic[j];
    let along=(mosaic[index(q-s)]+mosaic[index(q+s)])/2.0;
    if(params.target_green==1) { return vec3(select(0.0,select(along,raw,c==params.color),on_line(q)),raw*mask,mask); }
    return vec3(select(along,raw,c==1),raw*mask,mask);
}

var<workgroup> horizontal_moments:array<array<vec2<f32>,4>,176>;
@compute @workgroup_size(16,4) fn moments_horizontal(@builtin(global_invocation_id) id:vec3<u32>,@builtin(local_invocation_index) local_index:u32,@builtin(local_invocation_id) local:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>) {
    let origin=vec2<i32>(group.xy)*vec2(16,4)-vec2(i32(params.rx),0);
    for(var k=local_index;k<176;k+=64) {
        if(k%44>=16+2*params.rx) {continue;}
        let q=origin+vec2(i32(k%44),i32(k/44));let v=source(q);let m=v.z;let g=v.x;let t=v.y;
        horizontal_moments[k]=array<vec2<f32>,4>(vec2(g*m,0.0),vec2(t*m,0.0),pair_product(g*m,g),pair_product(g*m,t));
    }
    workgroupBarrier();
    if(id.x>=params.width || id.y>=params.height) {return;}
    let i=id.y*params.width+id.x;var sums:array<vec2<f32>,4>;
    for(var k=0u;k<=2*params.rx;k+=1) {let v=horizontal_moments[local.y*44+local.x+k];for(var c=0u;c<4;c+=1) {sums[c]=pair_add(sums[c],v[c]);}}
    row0[i]=vec4(sums[0],sums[1]);row1[i]=vec4(sums[2],sums[3]);
}
var<workgroup> vertical_moments:array<array<vec2<f32>,4>,176>;
@compute @workgroup_size(4,16) fn fit_models(@builtin(global_invocation_id) id:vec3<u32>,@builtin(local_invocation_index) local_index:u32,@builtin(local_invocation_id) local:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>) {
    let origin=vec2<i32>(group.xy)*vec2(4,16)-vec2(0,i32(params.ry));
    for(var k=local_index;k<176;k+=64) {
        if(k/4>=16+2*params.ry) {continue;}let j=index(origin+vec2(i32(k%4),i32(k/4)));vertical_moments[k]=array<vec2<f32>,4>(row0[j].xy,row0[j].zw,row1[j].xy,row1[j].zw);}
    workgroupBarrier();
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);let i=index(p);var sums:array<vec2<f32>,4>;
    for(var k=0u;k<=2*params.ry;k+=1) {let v=vertical_moments[(local.y+k)*4+local.x];for(var c=0u;c<4;c+=1) {sums[c]=pair_add(sums[c],v[c]);}}
    var count=0.0;
    let tile=p-vec2(i32(params.rx),i32(params.ry));
    for(var y=0u;y<2;y+=1) {for(var x=0u;x<2;x+=1) {let n=f32(params.rx+select(0u,1u,x==0))*f32(params.ry+select(0u,1u,y==0));count+=source(tile+vec2(i32(x),i32(y))).z*n;}}
    let n=max(count,1.0);let stats=centered_statistics(sums[0],sums[1],sums[2],sums[3],vec2(0.0),n);
    let variance=select(stats[2],vec2(1e-5,0.0),stats[2].x+stats[2].y<1e-5);
    let pa=pair_div(stats[3],variance);let pb=pair_add(stats[1],-pair_mul(pa,stats[0]));
    model_hi[i]=vec4(pa.x,pb.x,0.0,0.0);model_lo[i]=vec4(pa.y,pb.y,0.0,0.0);

}
var<workgroup> horizontal_models:array<array<vec2<f32>,2>,176>;
@compute @workgroup_size(16,4) fn models_horizontal(@builtin(global_invocation_id) id:vec3<u32>,@builtin(local_invocation_index) local_index:u32,@builtin(local_invocation_id) local:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>) {
    let origin=vec2<i32>(group.xy)*vec2(16,4)-vec2(i32(params.rx),0);
    for(var k=local_index;k<176;k+=64) {
        if(k%44>=16+2*params.rx) {continue;}let j=index(origin+vec2(i32(k%44),i32(k/44)));let hi=model_hi[j];let lo=model_lo[j];horizontal_models[k]=array<vec2<f32>,2>(vec2(hi.x,lo.x),vec2(hi.y,lo.y));}
    workgroupBarrier();
    if(id.x>=params.width || id.y>=params.height) {return;}
    let i=id.y*params.width+id.x;var sums:array<vec2<f32>,2>;
    for(var k=0u;k<=2*params.rx;k+=1) {let v=horizontal_models[local.y*44+local.x+k];for(var c=0u;c<2;c+=1) {sums[c]=pair_add(sums[c],v[c]);}}
    let a=sums[0];let b=sums[1];row0[i]=vec4(a.x,b.x,0.0,0.0);row1[i]=vec4(a.y,b.y,0.0,0.0);
}
var<workgroup> vertical_models:array<array<vec2<f32>,2>,176>;
@compute @workgroup_size(4,16) fn evaluate(@builtin(global_invocation_id) id:vec3<u32>,@builtin(local_invocation_index) local_index:u32,@builtin(local_invocation_id) local:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>) {
    let origin=vec2<i32>(group.xy)*vec2(4,16)-vec2(0,i32(params.ry));
    for(var k=local_index;k<176;k+=64) {
        if(k/4>=16+2*params.ry) {continue;}let j=index(origin+vec2(i32(k%4),i32(k/4)));let hi=row0[j];let lo=row1[j];vertical_models[k]=array<vec2<f32>,2>(vec2(hi.x,lo.x),vec2(hi.y,lo.y));}
    workgroupBarrier();
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);let i=index(p);if(params.chroma==0 && !on_line(p)) {return;}
    var sums:array<vec2<f32>,2>;
    for(var k=0u;k<=2*params.ry;k+=1) {let v=vertical_models[(local.y+k)*4+local.x];for(var c=0u;c<2;c+=1) {sums[c]=pair_add(sums[c],v[c]);}}
    let area=vec2(f32((2*params.rx+1)*(2*params.ry+1)),0.0);
    let estimate=pair_add(pair_mul(pair_div(sums[0],area),vec2(source(p).x,0.0)),pair_div(sums[1],area)).x;
    if(params.target_green==1) {model_hi[i].x=estimate;} else {model_hi[i].y=estimate;}
}
