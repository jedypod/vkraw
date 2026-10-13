// Compact one-RHS Galerkin-PCG. All iteration decisions stay on-device; one
// final readback per field. CPU-built f64 hierarchy is rounded once on upload.
struct Row { d:f32, col:array<i32,4>, w:array<f32,4>, parent:i32, children:array<i32,4> }
struct State { rhs:f32, x:f32, r:f32, p:f32, ap:f32, best:f32, mgx:f32, mgrhs:f32, tmp:f32 }
struct Status { best_norm:f32, rho:f32, alpha:f32, beta:f32, tolerance:f32, done:u32, improved:u32, iterations:u32 }
struct Params { base:u32, n:u32, groups_x:u32, partial_count:u32 }
@group(0) @binding(0) var<storage,read> rows:array<Row>;
@group(0) @binding(1) var<storage,read_write> s:array<State>;
@group(0) @binding(2) var<storage,read_write> partial:array<f32>;
@group(0) @binding(3) var<storage,read_write> status:Status;
@group(0) @binding(4) var<storage,read> inverse:array<f32>;
@group(0) @binding(5) var<uniform> u:Params;
@group(0) @binding(6) var<storage,read_write> output:array<f32>;
var<workgroup> reduction:array<f32,256>;
fn idx(g:vec3<u32>,lane:u32)->u32 {return (g.y*u.groups_x+g.x)*256u+lane;}
fn finite(v:f32)->bool {return abs(v)<=3.402823e38;}
fn value(i:u32, mode:u32)->f32 {switch mode {case 0u:{return s[i].x;}case 1u:{return s[i].p;}case 2u:{return s[i].mgx;}default:{return s[i].tmp;}}}
fn product(i:u32,mode:u32)->f32 {var v=rows[i].d*value(i,mode);for(var k=0u;k<4u;k++){let j=rows[i].col[k];if(j>=0){v-=rows[i].w[k]*value(u32(j),mode);}}return v;}
@compute @workgroup_size(256) fn residual(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(j<u.n && status.done==0u){let i=u.base+j;s[i].r=s[i].rhs-product(i,0u);}}
@compute @workgroup_size(256) fn seed(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(j<u.n && status.done==0u){let i=u.base+j;s[i].mgrhs=s[i].r;s[i].mgx=0.;}}
@compute @workgroup_size(256) fn smooth_tmp(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(j<u.n && status.done==0u){let i=u.base+j;s[i].tmp=s[i].mgx+(2./3.)*(s[i].mgrhs-product(i,2u))/rows[i].d;}}
@compute @workgroup_size(256) fn smooth_x(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(j<u.n && status.done==0u){let i=u.base+j;s[i].mgx=s[i].tmp+(2./3.)*(s[i].mgrhs-product(i,3u))/rows[i].d;}}
@compute @workgroup_size(256) fn restrict_rhs(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(j<u.n && status.done==0u){let i=u.base+j;var v=0.;for(var k=0u;k<4u;k++){let child=rows[i].children[k];if(child>=0){let q=u32(child);v+=s[q].mgrhs-product(q,2u);}}s[i].mgrhs=v;s[i].mgx=0.;}}
@compute @workgroup_size(256) fn terminal(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(j<u.n && status.done==0u){var v=0.;for(var k=0u;k<u.n;k++){v+=inverse[j*u.n+k]*s[u.base+k].mgrhs;}s[u.base+j].mgx=v;}}
@compute @workgroup_size(256) fn prolong(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(j<u.n && status.done==0u){let i=u.base+j;s[i].mgx+=s[u32(rows[i].parent)].mgx;}}
@compute @workgroup_size(256) fn direction(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(j<u.n && status.done==0u){let i=u.base+j;s[i].p=s[i].mgx+status.beta*s[i].p;}}
@compute @workgroup_size(256) fn multiply_p(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(j<u.n && status.done==0u){let i=u.base+j;s[i].ap=product(i,1u);}}
@compute @workgroup_size(256) fn update_x(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(j<u.n && status.done==0u){let i=u.base+j;s[i].x+=status.alpha*s[i].p;}}
@compute @workgroup_size(256) fn best(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(j<u.n && status.improved==1u){let i=u.base+j;s[i].best=s[i].x;}}
@compute @workgroup_size(256) fn result(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){let j=idx(g,lane);if(j<u.n){output[j]=s[u.base+j].best;}}

// Reductions always execute their barriers, including after convergence. Only
// vector kernels skip work when done. Avoid divergent barrier control flow.
fn reduce_values(g:vec3<u32>,lane:u32,mode:u32){
 let j=idx(g,lane);var v=0.;if(j<u.n){let i=u.base+j;if(mode==0u){v=abs(s[i].r)/rows[i].d;if(!finite(v)){v=1e38;}}else if(mode==1u){v=s[i].r*s[i].mgx;}else{v=s[i].p*s[i].ap;}}
 reduction[lane]=v;workgroupBarrier();var step=128u;while(step>0u){if(lane<step){if(mode==0u){reduction[lane]=max(reduction[lane],reduction[lane+step]);}else{reduction[lane]+=reduction[lane+step];}}workgroupBarrier();step/=2u;}
 if(lane==0u){let group=g.y*u.groups_x+g.x;if(group<u.partial_count){partial[group]=reduction[0];}}
}
@compute @workgroup_size(256) fn reduce_norm(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){reduce_values(g,lane,0u);}
@compute @workgroup_size(256) fn reduce_rz(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){reduce_values(g,lane,1u);}
@compute @workgroup_size(256) fn reduce_pap(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){reduce_values(g,lane,2u);}
fn finish_value(lane:u32,maximum:bool)->f32 {var v=0.;for(var j=lane;j<u.partial_count;j+=256u){if(maximum){v=max(v,partial[j]);}else{v+=partial[j];}}reduction[lane]=v;workgroupBarrier();var step=128u;while(step>0u){if(lane<step){if(maximum){reduction[lane]=max(reduction[lane],reduction[lane+step]);}else{reduction[lane]+=reduction[lane+step];}}workgroupBarrier();step/=2u;}return reduction[0];}
@compute @workgroup_size(256) fn initial(@builtin(local_invocation_index) lane:u32){let v=finish_value(lane,true);if(lane==0u){status.best_norm=v;if(v<=status.tolerance){status.done=1u;}}}
@compute @workgroup_size(256) fn finish_rz(@builtin(local_invocation_index) lane:u32){let v=finish_value(lane,false);if(lane==0u && status.done==0u){if(!(v>0.) || !finite(v)){status.done=1u;}else{status.beta=0.;if(status.iterations>0u){status.beta=v/status.rho;}status.rho=v;}}}
@compute @workgroup_size(256) fn finish_pap(@builtin(local_invocation_index) lane:u32){let v=finish_value(lane,false);if(lane==0u && status.done==0u){if(!(v>0.) || !finite(v)){status.done=1u;}else{status.alpha=status.rho/v;}}}
@compute @workgroup_size(256) fn finish_norm(@builtin(local_invocation_index) lane:u32){let v=finish_value(lane,true);if(lane==0u && status.done==0u){status.iterations+=1u;status.improved=0u;if(finite(v) && v<status.best_norm){status.best_norm=v;status.improved=1u;}if(!finite(v) || v>8.*max(status.best_norm,1e-14) || v<=status.tolerance){status.done=1u;}}}
