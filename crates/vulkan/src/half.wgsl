// Half-resolution Bayer demosaic: each 2x2 window becomes one RGB pixel, the
// mean of each colour's samples in it. An odd last row or column reads the
// window one site back, as the CPU does. One thread per output pixel; the
// output planes are bound where GDWI binds its green, red and blue.
struct Params {
    width:u32, height:u32, red_x:u32, red_y:u32
}
@group(0) @binding(0) var<storage,read> mosaic:array<f32>;
@group(0) @binding(1) var<storage,read_write> green:array<f32>;
@group(0) @binding(4) var<storage,read_write> red:array<f32>;
@group(0) @binding(5) var<storage,read_write> blue:array<f32>;
@group(0) @binding(6) var<uniform> params:Params;
@compute @workgroup_size(16,16)
fn half_pass(@builtin(global_invocation_id) id:vec3<u32>) {
    let out_width=(params.width+1u)/2u;
    let out_height=(params.height+1u)/2u;
    if(id.x>=out_width || id.y>=out_height) {return;}
    let x=min(2u*id.x,params.width-2u);
    let y=min(2u*id.y,params.height-2u);
    var sum=vec3<f32>(0.0);
    var count=vec3<f32>(0.0);
    for(var k=0u;k<4u;k+=1u){
        let sx=x+(k&1u);
        let sy=y+(k>>1u);
        var c=1u;
        if(sx%2u==params.red_x && sy%2u==params.red_y) {
            c=0u;
        } else if(sx%2u!=params.red_x && sy%2u!=params.red_y) {
            c=2u;
        }
        sum[c]+=mosaic[sy*params.width+sx];
        count[c]+=1.0;
    }
    let mean=sum/count;
    let o=id.y*out_width+id.x;
    red[o]=mean.x;
    green[o]=mean.y;
    blue[o]=mean.z;
}
