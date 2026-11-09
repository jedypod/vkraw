// Fused output stage for half-float EXRs: white balance, the output matrix and
// IEEE binary16 rounding, packed two samples per word per plane in output
// orientation. WGSL leaves f32-to-f16 rounding implementation-defined (either
// neighbour), so convert with explicit round-to-nearest-even, matching EXR
// writers' f16::from_f32.
// source: the EXIF orientation applied, then the planes' width and height.
// unfused: 1 to round every product and sum as the host does.
struct Params { n:u32, words:u32, groups_x:u32, unfused:u32, gains:vec4<f32>, m0:vec4<f32>, m1:vec4<f32>, m2:vec4<f32>, source:vec4<u32> }
// Bit 0: a nonfinite sample. Bit 1: a finite sample beyond binary16's 65504.
struct Packed { flags:atomic<u32>, data:array<u32> }
@group(0) @binding(0) var<storage,read> red:array<f32>;
@group(0) @binding(1) var<storage,read> green:array<f32>;
@group(0) @binding(2) var<storage,read> blue:array<f32>;
@group(0) @binding(3) var<storage,read_write> packed:Packed;
@group(0) @binding(4) var<uniform> u:Params;

// OUTPUT_COMMON
@compute @workgroup_size(256) fn pack(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let i=(g.y*u.groups_x+g.x)*256u+lane;
 if(i>=u.words){return;}
 var word=vec3<u32>(0u);
 var flags=0u;
 for(var k=0u;k<2u;k++){
  let p=2u*i+k;
  if(p<u.n){
   let c=color(p);
   for(var ch=0u;ch<3u;ch++){
    let v=c[ch];
    let bits=bitcast<u32>(v);
    if((bits&0x7f800000u)==0x7f800000u){flags|=1u;}
    else if((bits&0x7fffffffu)>0x477fe000u){flags|=2u;}
    else{word[ch]|=f16_bits(v)<<(16u*k);}
   }
  }
 }
 for(var ch=0u;ch<3u;ch++){packed.data[ch*u.words+i]=word[ch];}
 if(flags!=0u){atomicOr(&packed.flags,flags);}
}
// Float output: the three planes turned to the output orientation, stored as
// f32 bits after the flags word (unused) in the buffer the pack writes.
@compute @workgroup_size(256) fn orient(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let p=(g.y*u.groups_x+g.x)*256u+lane;
 if(p>=u.n){return;}
 let q=source_index(p);
 packed.data[p]=bitcast<u32>(red[q]);
 packed.data[u.n+p]=bitcast<u32>(green[q]);
 packed.data[2u*u.n+p]=bitcast<u32>(blue[q]);
}
