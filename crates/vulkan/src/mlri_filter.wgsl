// Kiku et al. TIP 2016 MLRI2; see core/mlri_filter.rs for the CPU guided-filter reference.
// Eight storage bindings; no buffer exceeds 16 bytes per pixel.
struct Params {
    width:u32,height:u32,red_x:u32,red_y:u32,direction:u32,color:u32,sample_green:u32,radius:u32
}
@group(0) @binding(0) var<storage,read> mosaic:array<f32>;
@group(0) @binding(1) var<storage,read_write> green:array<f32>;
@group(0) @binding(2) var<storage,read_write> data:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> energy:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> horizontal:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read_write> denominator:array<vec4<f32>>;
@group(0) @binding(6) var<storage,read_write> models:array<vec4<f32>>;
@group(0) @binding(7) var<storage,read_write> tentative:array<f32>;
@group(0) @binding(8) var<uniform> params:Params;
// Paired-f32 compensated statistics and model fitting. Products use explicit
// fused multiply-add for their rounding residual; sums carry a low component.
fn pair_product(a:f32,b:f32)->vec2<f32> {
    let hi=a*b;
    return vec2(hi,fma(a,b,-hi));
}
fn pair_add(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {
    let hi=a.x+b.x;
    let v=hi-a.x;
    let error=(a.x-(hi-v))+(b.x-v)+a.y+b.y;
    let rounded=hi+error;
    return vec2(rounded,error-(rounded-hi));
}
fn pair_mul(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {
    return pair_add(pair_product(a.x,b.x),vec2(a.x*b.y+a.y*b.x,0.0));
}
fn pair_div(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {
    let hi=a.x/b.x;
    let remainder=pair_add(a,-pair_mul(b,vec2(hi,0.0)));
    return pair_add(vec2(hi,0.0),vec2((remainder.x+remainder.y)/b.x,0.0));
}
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
// Fully interpolated guide, sparse sample, sparse mask. Reflect each stage's
// coordinates independently, matching materialized CPU guide planes at borders.
fn source(p:vec2<i32>)->vec3<f32> {
    let q=reflected_coord(p);
    let c=channel(q);
    let raw=mosaic[index(q)];
    if(params.direction==2) {
        return vec3(green[index(q)],select(0.0,raw,c==params.color),select(0.0,1.0,c==params.color));
    }
    let s=step();
    let along=(mosaic[index(q-s)]+mosaic[index(q+s)])/2.0;
    let own=c==params.color;
    let own_green=c==1 && channel(q+s)==params.color;
    if(params.sample_green==1) {
        let guide=select(0.0,select(along,raw,own),own || own_green);
        return vec3(guide,select(0.0,raw,own_green),select(0.0,1.0,own_green));
    }
    let guide=select(along,raw,c==1);
    return vec3(guide,select(0.0,raw,own),select(0.0,1.0,own));
}
fn masked(p:vec2<i32>)->vec2<f32> {
    let v=source(p);
    return v.xy*v.z;
}
@compute @workgroup_size(16,16) fn prepare(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {
        return;
    }
    let p=vec2<i32>(id.xy);
    data[index(p)]=vec4(source(p),0.0);
}
// Materialize guides before Laplacians, matching CPU f32 stage boundaries.
// Otherwise shader contraction of the interpolated guide can change rounding
// noise in nearly zero Laplacians and perturb the fitted slope despite epsilon.
fn sampled_data(p:vec2<i32>)->vec2<f32> {
    let v=data[index(p)];
    return v.xy*v.z;
}
@compute @workgroup_size(16,16) fn laplacians(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {
        return;
    }
    let p=vec2<i32>(id.xy);
    let i=index(p);
    let m=sampled_data(p);
    // Materialize the first subtraction so shader reassociation cannot turn
    // (2*m-left)-right into 2*m-(left+right) in near-zero Laplacians.
    energy[i]=vec4(2.0*m-sampled_data(p-vec2(2,0)),2.0*m-sampled_data(p-vec2(0,2)));
}
@compute @workgroup_size(16,16) fn laplacian_products(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {
        return;
    }
    let p=vec2<i32>(id.xy);
    let i=index(p);
    let e=energy[i];
    var lap=vec2(0.0);
    if(params.direction!=1) {
        lap=e.xy-sampled_data(p+vec2(2,0));
    }
    if(params.direction!=0) {
        lap+=e.zw-sampled_data(p+vec2(0,2));
    }
    energy[i]=vec4(pair_product(lap.x,lap.y),pair_product(lap.x,lap.x))*data[i].z;
}
@compute @workgroup_size(16,16) fn moments_horizontal(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {
        return;
    }
    let p=vec2<i32>(id.xy);
    let i=index(p);
    var sums:array<vec2<f32>,4>;
    for(var dx=-i32(params.radius);dx<=i32(params.radius);dx+=1) {
        let j=index(p+vec2(dx,0));
        let v=data[j];
        let e=energy[j];
        sums[0]=pair_add(sums[0],vec2(v.x*v.z,0.0));
        sums[1]=pair_add(sums[1],vec2(v.y*v.z,0.0));
        sums[2]=pair_add(sums[2],e.xy);
        sums[3]=pair_add(sums[3],e.zw);
    }
    horizontal[i]=vec4(sums[0].x,sums[1].x,sums[2].x,sums[3].x);
    denominator[i]=vec4(sums[0].y,sums[1].y,sums[2].y,sums[3].y);
}
// Direct squared residuals avoid cancellation of expanded f32 second moments.
// Cooperative guide/sample cache: 26x26 covers a 16x16 tile plus radius-five halo.
var<workgroup> neighborhood:array<vec4<f32>,676>;
@compute @workgroup_size(16,16) fn fit_models(@builtin(global_invocation_id) id:vec3<u32>,@builtin(local_invocation_index) local_index:u32,@builtin(local_invocation_id) local_id:vec3<u32>,@builtin(workgroup_id) group:vec3<u32>) {
    let origin=vec2<i32>(group.xy)*16-vec2(i32(params.radius));
    for(var t=local_index;t<676;t+=256) {
        neighborhood[t]=data[index(origin+vec2(i32(t%26),i32(t/26)))];
    }
    workgroupBarrier();
    if(id.x>=params.width || id.y>=params.height) {
        return;
    }
    let p=vec2<i32>(id.xy);
    let i=index(p);
    var sums:array<vec2<f32>,4>;
    for(var dy=-i32(params.radius);dy<=i32(params.radius);dy+=1) {
        let j=index(p+vec2(0,dy));
        let hi=horizontal[j];
        let lo=denominator[j];
        for(var k=0u;k<4;k+=1) {
            sums[k]=pair_add(sums[k],vec2(hi[k],lo[k]));
        }
    }
    // Reflections preserve Bayer parity; every mask has a repeating 2x2 tile.
    var n=0.0;
    for(var y=0u;y<2;y+=1) {
        for(var x=0u;x<2;x+=1) {
            n+=neighborhood[(local_id.y+y)*26+local_id.x+x].z *f32(params.radius+select(0u,1u,x==0))*f32(params.radius+select(0u,1u,y==0));
        }
    }
    if(n<=0.0) {
        models[i]=vec4(0.0);
        return;
    }
    let a=pair_div(sums[2],pair_add(sums[3],pair_product(n,1e-13)));
    let b=pair_div(pair_add(sums[1],-pair_mul(a,sums[0])),vec2(n,0.0));
    var cost=0.0;
    for(var y=0u;y<=2*params.radius;y+=1) {
        for(var x=0u;x<=2*params.radius;x+=1) {
            let v=neighborhood[(local_id.y+y)*26+local_id.x+x];
            let residual_pair=pair_add(vec2(v.y,0.0),-pair_add(pair_mul(a,vec2(v.x,0.0)),b));
            let residual=residual_pair.x+residual_pair.y;
            cost+=v.z*residual*residual;
        }
    }
    let weight=1.0/max(cost/n,0.01/(255.0*255.0));
    models[i]=vec4(a.x*weight,b.x*weight,weight,0.0);
}
// Reuse the guide/sample buffer once model fitting has finished.
@compute @workgroup_size(16,16) fn models_horizontal(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {
        return;
    }
    let p=vec2<i32>(id.xy);
    let i=index(p);
    var sum=vec4(0.0);
    for(var dx=-i32(params.radius);dx<=i32(params.radius);dx+=1) {
        let v=models[index(p+vec2(dx,0))];
        sum+=v;
    }
    data[i]=sum/f32(2*params.radius+1);
}
@compute @workgroup_size(16,16) fn evaluate(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {
        return;
    }
    let p=vec2<i32>(id.xy);
    let i=index(p);
    var sum=vec4(0.0);
    for(var dy=-i32(params.radius);dy<=i32(params.radius);dy+=1) {
        sum+=data[index(p+vec2(0,dy))];
    }
    let side=f32(2*params.radius+1);
    sum/=side;
    // Match CPU's materialized f32 multiplication before the final addition.
    // An FMA here changes near-singular models with large cancelling terms.
    tentative[i]=sum.x*source(p).x;
    models[i]=vec4(sum.y,max(sum.z,0.01*255.0*255.0/(side*side)),0.0,0.0);
}
@compute @workgroup_size(16,16) fn finalize(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {
        return;
    }
    let i=id.y*params.width+id.x;
    let v=models[i];
    tentative[i]=(tentative[i]+v.x)/v.y;
}
