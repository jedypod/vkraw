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

// Valid for every finite |v| <= 65504; larger inputs are flagged instead.
fn f16_bits(v:f32)->u32 {
 let x=bitcast<u32>(v);
 let sign=(x>>16u)&0x8000u;
 let a=x&0x7fffffffu;
 if(a>=0x38800000u){
  // Normal binary16: rebias the exponent by 112 and round 13 mantissa bits.
  let m=a-0x38000000u;
  return sign|((m+0x0fffu+((m>>13u)&1u))>>13u);
 }
 if(a<0x33000000u){return sign;}
 // Subnormal (units of 2^-24) from the 24-bit significand; a carry into
 // 0x400 correctly yields the smallest normal.
 let e=a>>23u;
 let mantissa=(a&0x7fffffu)|0x800000u;
 let shift=126u-e;
 let q=mantissa>>shift;
 let rest=mantissa&((1u<<shift)-1u);
 let half=1u<<(shift-1u);
 var r=q;
 if(rest>half || (rest==half && (q&1u)==1u)){r+=1u;}
 return sign|r;
}
// The plane index output pixel p shows: Orientation::source_pixel. Frames
// shown as stored keep the plain index.
fn source_index(p:u32)->u32 {
 let o=u.source.x;
 if(o==1u){return p;}
 let w=u.source.y;let h=u.source.z;
 var width=w;
 if(o>=5u){width=h;}
 let x=p%width;let y=p/width;
 var s=vec2<u32>(x,y);
 switch o {
  case 2u:{s=vec2<u32>(w-1u-x,y);}
  case 3u:{s=vec2<u32>(w-1u-x,h-1u-y);}
  case 4u:{s=vec2<u32>(x,h-1u-y);}
  case 5u:{s=vec2<u32>(y,x);}
  case 6u:{s=vec2<u32>(y,h-1u-x);}
  case 7u:{s=vec2<u32>(w-1u-y,h-1u-x);}
  case 8u:{s=vec2<u32>(w-1u-y,x);}
  default:{}
 }
 return s.y*w+s.x;
}
// v, as the device must round it: an integer operation with a uniform the
// compiler cannot prove zero (it is, whenever this runs) keeps it from
// contracting the multiply and the add around it into one FMA.
fn rounded(v:f32)->f32 { return bitcast<f32>(bitcast<u32>(v)|(u.unfused-1u)); }
// The host path's order: gains first, then each output row summed left to
// right; unfused, also each product and sum rounded as on the host.
fn color(p:u32)->vec3<f32> {
 let q=source_index(p);
 if(u.unfused!=0u){
  let r=rounded(red[q]*u.gains.x);let g=rounded(green[q]*u.gains.y);let b=rounded(blue[q]*u.gains.z);
  return vec3<f32>(rounded(rounded(u.m0.x*r)+rounded(u.m0.y*g))+rounded(u.m0.z*b), rounded(rounded(u.m1.x*r)+rounded(u.m1.y*g))+rounded(u.m1.z*b), rounded(rounded(u.m2.x*r)+rounded(u.m2.y*g))+rounded(u.m2.z*b));
 }
 let r=red[q]*u.gains.x;let g=green[q]*u.gains.y;let b=blue[q]*u.gains.z;
 return vec3<f32>(u.m0.x*r+u.m0.y*g+u.m0.z*b, u.m1.x*r+u.m1.y*g+u.m1.z*b, u.m2.x*r+u.m2.y*g+u.m2.z*b);
}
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
