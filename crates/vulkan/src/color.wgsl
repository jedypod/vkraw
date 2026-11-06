// Fused output stage for float EXRs: white balance and the output matrix,
// in place on the three linear output planes. The same arithmetic as the
// half-float pack, and the host path's order: gains first, then each output
// row summed left to right; unfused (1), also each product and sum rounded as
// on the host (see output.wgsl). Finiteness is checked on the host after
// readback.
struct Params { n:u32, groups_x:u32, unfused:u32, pad1:u32, gains:vec4<f32>, m0:vec4<f32>, m1:vec4<f32>, m2:vec4<f32> }
@group(0) @binding(0) var<storage,read_write> red:array<f32>;
@group(0) @binding(1) var<storage,read_write> green:array<f32>;
@group(0) @binding(2) var<storage,read_write> blue:array<f32>;
@group(0) @binding(3) var<uniform> u:Params;

fn rounded(v:f32)->f32 { return bitcast<f32>(bitcast<u32>(v)|(u.unfused-1u)); }

@compute @workgroup_size(256) fn apply(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let p=(g.y*u.groups_x+g.x)*256u+lane;
 if(p>=u.n){return;}
 if(u.unfused!=0u){
  let r=rounded(red[p]*u.gains.x);let gg=rounded(green[p]*u.gains.y);let b=rounded(blue[p]*u.gains.z);
  red[p]=rounded(rounded(u.m0.x*r)+rounded(u.m0.y*gg))+rounded(u.m0.z*b);
  green[p]=rounded(rounded(u.m1.x*r)+rounded(u.m1.y*gg))+rounded(u.m1.z*b);
  blue[p]=rounded(rounded(u.m2.x*r)+rounded(u.m2.y*gg))+rounded(u.m2.z*b);
  return;
 }
 let r=red[p]*u.gains.x;let gg=green[p]*u.gains.y;let b=blue[p]*u.gains.z;
 red[p]=u.m0.x*r+u.m0.y*gg+u.m0.z*b;
 green[p]=u.m1.x*r+u.m1.y*gg+u.m1.z*b;
 blue[p]=u.m2.x*r+u.m2.y*gg+u.m2.z*b;
}
