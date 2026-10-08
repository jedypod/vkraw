@group(0) @binding(0) var<storage,read_write> base:array<vec2<f32>>;
@group(0) @binding(1) var<storage,read_write> mosaic:array<f32>;
@group(0) @binding(2) var<storage,read_write> red:array<f32>;
@group(0) @binding(3) var<storage,read_write> blue:array<f32>;

@compute @workgroup_size(16,16) fn output(@builtin(global_invocation_id) id:vec3<u32>) {
    if(id.x>=params.width || id.y>=params.height) {return;}
    let p=vec2<i32>(id.xy);let j=id.y*params.width+id.x;let c=channel(p);let b=base[j];red[j]=select(b.x,mosaic[j],c==0);blue[j]=select(b.y,mosaic[j],c==2);
}
