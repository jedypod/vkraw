// Compact one-RHS Galerkin multigrid-PCG over the core's flat hierarchy. All
// iteration decisions stay on-device; one final readback per solve. Matrix
// and state are structure-of-arrays: each kernel reads only what it uses.
struct Status { best_norm:f32, rho:f32, alpha:f32, beta:f32, tolerance:f32, initial:f32, done:u32, improved:u32, iterations:u32, seeded:u32, guard:u32 }
// One record per level (dynamic offset). `fine` is the unknown count, `total`
// the hierarchy rows (state field stride), `first_child` the first coarse row.
struct Params { base:u32, n:u32, groups_x:u32, partial_count:u32, total:u32, fine:u32, first_child:u32, inverse:u32 }
// Diagonal for every row, then the coarsest level's dense inverse.
@group(0) @binding(0) var<storage,read> scalars:array<f32>;
@group(0) @binding(1) var<storage,read> column:array<vec4<i32>>;
@group(0) @binding(2) var<storage,read> weight:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read> children:array<vec4<i32>>;
@group(0) @binding(4) var<storage,read_write> s:array<f32>;
@group(0) @binding(5) var<storage,read_write> partial:array<f32>;
@group(0) @binding(6) var<storage,read_write> status:Status;
@group(0) @binding(7) var<uniform> u:Params;
const RHS=0u; const X=1u; const R=2u; const P=3u; const AP=4u; const BEST=5u; const MGX=6u; const MGRHS=7u; const TMP=8u;
const OMEGA=2./3.;
var<workgroup> reduction:array<f32,256>;
fn idx(g:vec3<u32>,lane:u32)->u32 {return (g.y*u.groups_x+g.x)*256u+lane;}
fn at(field:u32,i:u32)->u32 {return field*u.total+i;}
fn finite(v:f32)->bool {return abs(v)<=3.402823e38;}
fn product(i:u32,field:u32)->f32 {
 var v=scalars[i]*s[at(field,i)];let c=column[i];let w=weight[i];
 for(var k=0u;k<4u;k++){if(c[k]>=0){v-=w[k]*s[at(field,u32(c[k]))];}}
 return v;
}
fn live(j:u32)->bool {return j<u.n && status.done==0u;}
// Reductions always execute their barriers, including after convergence.
// Avoid divergent barrier control flow; lanes without work contribute 0.
fn reduce(g:vec3<u32>,lane:u32,value:f32,maximum:bool){
 reduction[lane]=value;workgroupBarrier();var step=128u;
 while(step>0u){if(lane<step){if(maximum){reduction[lane]=max(reduction[lane],reduction[lane+step]);}else{reduction[lane]+=reduction[lane+step];}}workgroupBarrier();step/=2u;}
 if(lane==0u){let group=g.y*u.groups_x+g.x;if(group<u.partial_count){partial[group]=reduction[0];}}
}

@compute @workgroup_size(256) fn init(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let i=idx(g,lane);if(i<u.n){if(status.seeded==0u){s[at(X,i)]=status.initial;}s[at(BEST,i)]=s[at(X,i)];s[at(P,i)]=0.;}}
// True residual and its normalized maximum.
@compute @workgroup_size(256) fn residual(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let i=idx(g,lane);var v=0.;
 if(live(i)){let r=s[at(RHS,i)]-product(i,X);s[at(R,i)]=r;v=abs(r)/scalars[i];if(!finite(v)){v=1e38;}}
 reduce(g,lane,v,true);
}
// Pre-smoothing starts from zero: its first sweep is w D^-1 rhs, no product.
@compute @workgroup_size(256) fn seed(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let i=idx(g,lane);if(live(i)){s[at(MGRHS,i)]=s[at(R,i)];}}
@compute @workgroup_size(256) fn seed_smooth(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let i=idx(g,lane);if(live(i)){let r=s[at(R,i)];s[at(MGRHS,i)]=r;s[at(TMP,i)]=OMEGA*r/scalars[i];}}
@compute @workgroup_size(256) fn smooth_tmp(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(live(j)){let i=u.base+j;s[at(TMP,i)]=s[at(MGX,i)]+OMEGA*(s[at(MGRHS,i)]-product(i,MGX))/scalars[i];}}
@compute @workgroup_size(256) fn smooth_x(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(live(j)){let i=u.base+j;s[at(MGX,i)]=s[at(TMP,i)]+OMEGA*(s[at(MGRHS,i)]-product(i,TMP))/scalars[i];}}
// Final fine sweep yields z; fuse the r.z partial sums.
@compute @workgroup_size(256) fn smooth_x_rz(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let i=idx(g,lane);var v=0.;
 if(live(i)){let z=s[at(TMP,i)]+OMEGA*(s[at(MGRHS,i)]-product(i,TMP))/scalars[i];s[at(MGX,i)]=z;v=s[at(R,i)]*z;}
 reduce(g,lane,v,false);
}
@compute @workgroup_size(256) fn reduce_rz(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let i=idx(g,lane);var v=0.;if(live(i)){v=s[at(R,i)]*s[at(MGX,i)];}reduce(g,lane,v,false);}
fn restricted(i:u32)->f32 {var v=0.;let c=children[i-u.first_child];for(var k=0u;k<4u;k++){if(c[k]>=0){let q=u32(c[k]);v+=s[at(MGRHS,q)]-product(q,MGX);}}return v;}
@compute @workgroup_size(256) fn restrict_rhs(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(live(j)){let i=u.base+j;s[at(MGRHS,i)]=restricted(i);}}
@compute @workgroup_size(256) fn restrict_smooth(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(live(j)){let i=u.base+j;let v=restricted(i);s[at(MGRHS,i)]=v;s[at(TMP,i)]=OMEGA*v/scalars[i];}}
@compute @workgroup_size(256) fn terminal(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(live(j)){var v=0.;for(var k=0u;k<u.n;k++){v+=scalars[u.inverse+j*u.n+k]*s[at(MGRHS,u.base+k)];}s[at(MGX,u.base+j)]=v;}}
// Coarse-side injection: every finer row has one parent, so no races.
@compute @workgroup_size(256) fn prolong(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(live(j)){let i=u.base+j;let e=s[at(MGX,i)];let c=children[i-u.first_child];for(var k=0u;k<4u;k++){if(c[k]>=0){let q=at(MGX,u32(c[k]));s[q]=s[q]+e;}}}}
@compute @workgroup_size(256) fn direction(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let i=idx(g,lane);if(live(i)){s[at(P,i)]=s[at(MGX,i)]+status.beta*s[at(P,i)];}}
@compute @workgroup_size(256) fn multiply_p(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let i=idx(g,lane);var v=0.;if(live(i)){let ap=product(i,P);s[at(AP,i)]=ap;v=s[at(P,i)]*ap;}reduce(g,lane,v,false);}
@compute @workgroup_size(256) fn update_x(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let i=idx(g,lane);if(live(i)){s[at(X,i)]+=status.alpha*s[at(P,i)];}}
@compute @workgroup_size(256) fn best(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let i=idx(g,lane);if(i<u.n && status.improved==1u){s[at(BEST,i)]=s[at(X,i)];}}

fn finish_value(lane:u32,maximum:bool)->f32 {var v=0.;for(var j=lane;j<u.partial_count;j+=256u){if(maximum){v=max(v,partial[j]);}else{v+=partial[j];}}reduction[lane]=v;workgroupBarrier();var step=128u;while(step>0u){if(lane<step){if(maximum){reduction[lane]=max(reduction[lane],reduction[lane+step]);}else{reduction[lane]+=reduction[lane+step];}}workgroupBarrier();step/=2u;}return reduction[0];}
@compute @workgroup_size(256) fn initial(@builtin(local_invocation_index) lane:u32){let v=finish_value(lane,true);if(lane==0u){status.best_norm=v;if(v<=status.tolerance){status.done=1u;}}}
@compute @workgroup_size(256) fn finish_rz(@builtin(local_invocation_index) lane:u32){let v=finish_value(lane,false);if(lane==0u && status.done==0u){if(!(v>0.) || !finite(v)){status.done=1u;}else{status.beta=0.;if(status.iterations>0u){status.beta=v/status.rho;}status.rho=v;}}}
@compute @workgroup_size(256) fn finish_pap(@builtin(local_invocation_index) lane:u32){let v=finish_value(lane,false);if(lane==0u && status.done==0u){if(!(v>0.) || !finite(v)){status.done=1u;}else{status.alpha=status.rho/v;}}}
@compute @workgroup_size(256) fn finish_norm(@builtin(local_invocation_index) lane:u32){let v=finish_value(lane,true);if(lane==0u && status.done==0u){status.iterations+=1u;status.improved=0u;if(finite(v) && v<status.best_norm){status.best_norm=v;status.improved=1u;}if(!finite(v) || (status.guard==1u && v>8.*max(status.best_norm,1e-14)) || v<=status.tolerance){status.done=1u;}}}
