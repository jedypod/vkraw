// The lateral CA correction of a linear Bayer mosaic
// (vkraw_core::lateral_ca::mosaic), in place before the demosaic transfer.
// Each red and blue site of the area reads its own colour's half lattice at
// its index plus half the model's shift, with tabulated Lanczos-3 taps in
// the signed log domain (lateral_ca_model.wgsl); green sites stay as they
// are. The first pass encodes the mosaic into `encoded`, which the second
// reads: a channel's writes are its own reads, so the warp cannot run on
// the mosaic alone.
//
// A site outside the area of a mirrored mosaic copies the site `folds`
// gives inside it, and takes that site's corrected value, as the host's
// mirror after its correction would leave it.
struct Channel {
    // The lattice: the first site and the sites along each axis.
    x0:u32, y0:u32, w:u32, h:u32,
    model:Radial,
}
struct Params {
    width:u32, height:u32, pad0:u32, pad1:u32,
    // In sensor pixels of the full mosaic.
    centre:vec2<f32>, radius_sq:f32, pad2:f32,
    // Red, then blue.
    channels:array<Channel,2>,
}
@group(0) @binding(0) var<storage,read_write> mosaic:array<f32>;
@group(0) @binding(1) var<storage,read_write> encoded:array<f32>;
@group(0) @binding(2) var<storage,read> table:array<f32>;
// The column each column copies, then the row each row copies.
@group(0) @binding(3) var<storage,read> folds:array<u32>;
@group(0) @binding(4) var<uniform> params:Params;
// PAIRED_ARITHMETIC
// LOG_TRANSFER
// LATERAL_CA_MODEL
@compute @workgroup_size(16,16)
fn encode_pass(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    encoded[i]=encode(mosaic[i]);
}
// Lattice position `s` of `c`'s half plane, its taps clamped to the
// lattice, summed rows of columns as on the host.
fn sample(c:Channel,s:vec2<f32>)->f32 {
    let across=phase(s.x);
    let down=phase(s.y);
    var sum=0.;
    for(var i=0u;i<TAPS;i++) {
        let j=u32(clamp(i32(down.x+i)-2,0,i32(c.h)-1));
        let row=(c.y0+2u*j)*params.width+c.x0;
        var line=0.;
        for(var k=0u;k<TAPS;k++) {
            let x=u32(clamp(i32(across.x+k)-2,0,i32(c.w)-1));
            line=rounded(line+rounded(table[across.y*TAPS+k]*encoded[row+2u*x]));
        }
        sum=rounded(sum+rounded(table[down.y*TAPS+i]*line));
    }
    return sum;
}
@compute @workgroup_size(16,16)
fn warp_pass(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let site=vec2(folds[id.x],folds[params.width+id.y]);
    for(var n=0u;n<2u;n++) {
        let c=params.channels[n];
        if site.x<c.x0 || site.y<c.y0 || ((site.x-c.x0)&1u)!=0u || ((site.y-c.y0)&1u)!=0u {
            continue;
        }
        let index=(site-vec2(c.x0,c.y0))/2u;
        if index.x>=c.w || index.y>=c.h {
            continue;
        }
        let d=model_shift(vec2<f32>(site),params.centre,params.radius_sq,c.model);
        let limit=vec2<f32>(vec2(c.w-1u,c.h-1u));
        let p=vec2<f32>(index);
        let s=clamp(vec2(rounded(p.x+d.x*0.5),rounded(p.y+d.y*0.5)),vec2(0.),limit);
        mosaic[id.y*params.width+id.x]=decode(sample(c,s));
        return;
    }
}
