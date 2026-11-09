// Developed frames kept on the GPU for the window: the coloured f32 planes in
// output orientation as Rgba16Float, then each pyramid level from the one
// before, with the host pyramid's rules (crates/app/src/view.rs). A sample
// with a nonfinite channel is (0, 0, 0, 0), which the window shows as its
// marker; finite samples beyond binary16 are clamped to +-65504.

// source: the EXIF orientation of the output, then the planes' width and
// height (stored orientation).
struct Params { source:vec4<u32> }
@group(0) @binding(0) var<storage,read> red:array<f32>;
@group(0) @binding(1) var<storage,read> green:array<f32>;
@group(0) @binding(2) var<storage,read> blue:array<f32>;
@group(0) @binding(3) var<uniform> u:Params;
@group(0) @binding(4) var level0:texture_storage_2d<rgba16float,write>;

// The plane index output pixel (x, y) shows: Orientation::source_pixel.
fn source_index(x:u32, y:u32)->u32 {
 let w=u.source.y;let h=u.source.z;
 var s=vec2<u32>(x,y);
 switch u.source.x {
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
fn finite(v:f32)->bool { return (bitcast<u32>(v)&0x7f800000u)!=0x7f800000u; }

@compute @workgroup_size(16,16) fn pack(@builtin(global_invocation_id) id:vec3<u32>){
 let size=textureDimensions(level0);
 if(id.x>=size.x || id.y>=size.y){return;}
 let q=source_index(id.x,id.y);
 let c=vec3<f32>(red[q],green[q],blue[q]);
 var texel=vec4<f32>(0.);
 if(finite(c.x) && finite(c.y) && finite(c.z)){
  texel=vec4<f32>(clamp(c,vec3<f32>(-65504.),vec3<f32>(65504.)),1.);
 }
 textureStore(level0,vec2<u32>(id.xy),texel);
}

@group(0) @binding(5) var finer:texture_2d<f32>;
@group(0) @binding(6) var coarser:texture_storage_2d<rgba16float,write>;

// Each sample the mean of the up to four it covers; a marked sample among
// them marks it, as a NaN spreads through the host's mean.
@compute @workgroup_size(16,16) fn downsample(@builtin(global_invocation_id) id:vec3<u32>){
 let size=textureDimensions(coarser);
 if(id.x>=size.x || id.y>=size.y){return;}
 let fine=textureDimensions(finer);
 var sum=vec3<f32>(0.);
 var n=0.;
 var marked=false;
 for(var j=0u;j<2u;j++){
  for(var i=0u;i<2u;i++){
   let p=2u*id.xy+vec2<u32>(i,j);
   if(p.x<fine.x && p.y<fine.y){
    let v=textureLoad(finer,p,0);
    marked=marked || v.w==0.;
    sum+=v.xyz;
    n+=1.;
   }
  }
 }
 var texel=vec4<f32>(sum/n,1.);
 if(marked){texel=vec4<f32>(0.);}
 textureStore(coarser,vec2<u32>(id.xy),texel);
}
