// A movie frame's Y'CbCr codes (vkraw_core::prores::encode::convert) straight
// from the linear planes: colour (output.wgsl's), each sample rounded to
// binary16 as the half readback would have rounded it, the colorspace curve and
// optional 3D LUT, the tagged matrix with video range, 4:2:2 pair averaging,
// rounding and clamping, for the crop of the frame in output orientation.
//
// One invocation per output word of chroma: 4 pixels of a row for 4:2:2 (two Y
// words, one Cb and one Cr word), 2 pixels for 4:4:4. The planes are written
// back to back after a flags word, each row padded to a whole word: Y rows
// y_words long, then Cb and Cr rows c_words long. Flag bit 0: a nonfinite
// coloured sample, which every route refuses (output.wgsl's pack flags it too);
// finite samples beyond binary16 round to infinity, as exr's f16 does.
struct Params {
 units:u32, groups_x:u32, unfused:u32, exact:u32,
 gains:vec4<f32>, m0:vec4<f32>, m1:vec4<f32>, m2:vec4<f32>,
 // The EXIF orientation applied, then the planes' width and height.
 source:vec4<u32>,
 // The crop in the output: x, y, width, height.
 crop:vec4<u32>,
 // 1 for 4:4:4, Y words per row, chroma words per row, the output's width.
 shape:vec4<u32>,
 // Words before the Cb and the Cr plane; the LUT's size (0: none).
 offsets:vec4<u32>,
 lut_min:vec4<f32>, lut_scale:vec4<f32>,
 y_row:vec4<f32>, cb_row:vec4<f32>, cr_row:vec4<f32>,
 // Y low and high, chroma low and high.
 limits:vec4<f32>,
}
@group(0) @binding(0) var<storage,read> red:array<f32>;
@group(0) @binding(1) var<storage,read> green:array<f32>;
@group(0) @binding(2) var<storage,read> blue:array<f32>;
struct Codes { flags:atomic<u32>, data:array<u32> }
@group(0) @binding(3) var<storage,read_write> codes:Codes;
@group(0) @binding(4) var<uniform> u:Params;
@group(0) @binding(5) var<storage,read> curve_table:array<f32>;
// The cube's entries as RGB triples, red varying fastest.
@group(0) @binding(6) var<storage,read> lut_table:array<f32>;

// OUTPUT_COMMON

fn lut_at(p:vec3<u32>)->vec3<f32> {
 let n=u.offsets.z;
 let i=3u*(p.x+n*(p.y+n*p.z));
 return vec3<f32>(lut_table[i],lut_table[i+1u],lut_table[i+2u]);
}

// v as exr's f16::from_f32(v).to_f32() gives it: round to nearest even,
// beyond 65504 to infinity, NaN quieted with its payload's top bits.
fn as_half(v:f32)->f32 {
 let x=bitcast<u32>(v);
 let sign=x&0x80000000u;
 let a=x&0x7fffffffu;
 if(a>0x7f800000u){return bitcast<f32>(sign|0x7fc00000u|(a&0x7fe000u));}
 if(a>=0x477ff000u){return bitcast<f32>(sign|0x7f800000u);}
 let h=f16_bits(v);
 let e=(h>>10u)&0x1fu;
 let m=h&0x3ffu;
 if(e==0u){return bitcast<f32>(sign|bitcast<u32>(ldexp(f32(m),-24)));}
 return bitcast<f32>(sign|((e+112u)<<23u)|(m<<13u));
}
// v, rounded as the host rounds it: see output_common.wgsl's rounded(); exact
// is 1 whenever this runs.
fn kept(v:f32)->f32 { return bitcast<f32>(bitcast<u32>(v)|(u.exact-1u)); }
// The RGB codes of crop pixel (x, y): Transform::apply of the half sample.
fn rgb_codes(x:u32,y:u32)->vec3<f32> {
 let p=(u.crop.y+y)*u.shape.w+u.crop.x+x;
 let c=color(p);
 let bits=bitcast<vec3<u32>>(c)&vec3<u32>(0x7f800000u);
 if(any(bits==vec3<u32>(0x7f800000u))){atomicOr(&codes.flags,1u);}
 let codes=vec3<f32>(curve(as_half(c.x)),curve(as_half(c.y)),curve(as_half(c.z)));
 if(u.offsets.z==0u){return codes;}
 return apply_lut(codes,u.lut_min.xyz,u.lut_scale.xyz,u.offsets.z);
}
// encode.rs apply(): r*m[0] + g*m[1] + b*m[2] + m[3], left to right.
fn affine(m:vec4<f32>,c:vec3<f32>)->f32 {
 return kept(kept(kept(kept(c.x*m.x)+kept(c.y*m.y))+kept(c.z*m.z))+m.w);
}
// encode.rs code(): clamp, add a half and truncate.
fn code(v:f32,lo:f32,hi:f32)->u32 { return u32(clamp(v,lo,hi)+0.5); }
fn luma(c:vec3<f32>)->u32 { return code(affine(u.y_row,c),u.limits.x,u.limits.y); }
fn chroma(c:vec3<f32>)->vec2<u32> {
 return vec2<u32>(code(affine(u.cb_row,c),u.limits.z,u.limits.w),code(affine(u.cr_row,c),u.limits.z,u.limits.w));
}
fn store_chroma(row:u32,k:u32,lo:vec2<u32>,hi:vec2<u32>) {
 let i=row*u.shape.z+k;
 codes.data[u.offsets.x+i]=lo.x|(hi.x<<16u);
 codes.data[u.offsets.y+i]=lo.y|(hi.y<<16u);
}

@compute @workgroup_size(256) fn convert(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let unit=(g.y*u.groups_x+g.x)*256u+lane;
 if(unit>=u.units){return;}
 let row=unit/u.shape.z;
 let k=unit%u.shape.z;
 let w=u.crop.z;
 if(u.shape.x==1u){
  let x=2u*k;
  let a=rgb_codes(x,row);
  var y=luma(a);
  var c0=chroma(a);
  var c1=vec2<u32>(0u);
  if(x+1u<w){
   let b=rgb_codes(x+1u,row);
   y|=luma(b)<<16u;
   c1=chroma(b);
  }
  codes.data[row*u.shape.y+k]=y;
  store_chroma(row,k,c0,c1);
  return;
 }
 var c=array<vec2<u32>,2>(vec2<u32>(0u),vec2<u32>(0u));
 for(var j=0u;j<2u;j++){
  let x=4u*k+2u*j;
  if(x>=w){break;}
  let a=rgb_codes(x,row);
  var y=luma(a);
  var pair=a;
  if(x+1u<w){
   let b=rgb_codes(x+1u,row);
   y|=luma(b)<<16u;
   // encode_row: (p0 + p1) * 0.5 per component.
   pair=vec3<f32>(kept(a.x+b.x),kept(a.y+b.y),kept(a.z+b.z))*0.5;
  }
  codes.data[row*u.shape.y+2u*k+j]=y;
  c[j]=chroma(pair);
 }
 store_chroma(row,k,c[0],c[1]);
}
