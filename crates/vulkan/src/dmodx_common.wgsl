// DMOD-X (vkraw_core::algorithms::dmodx) on the device: declarations shared by
// its three shader modules. The table offsets and sizes (PAD, ROWS, ..) are
// prepended from vkraw_core's DeviceTables::LAYOUT.
//
// Every plane lives on the padded domain pw x ph, the frame padded by PAD on
// each side as on the CPU. The tables are those of a canonical phase of the
// tile; (ox, oy) is the frame's origin in it, so the tile phase of padded
// pixel (x, y) is ((x + ox) % 6, (y + oy) % 6) (PAD is a multiple of 6).
struct Params { width:u32, height:u32, pw:u32, ph:u32, ox:u32, oy:u32, carrier:u32, carriers:u32 }
@group(0) @binding(0) var<storage,read> tables:array<f32>;
@group(0) @binding(8) var<uniform> params:Params;
const RED:i32 = 0;
const GREEN:i32 = 1;
const BLUE:i32 = 2;
fn reflect(i:i32,n:i32)->i32 {
    if n==1 {return 0;}
    let period=2*(n-1); let v=abs(i)%period;
    return select(period-v,v,v<n);
}
// image::reflect_phase with period 6: mirror, then the nearest index inside
// with the same residue mod 6, the lower one on a tie. Residues of negative
// values are taken of their magnitude: NVIDIA's compiler was seen to test
// a negative i32 for divisibility as if it were unsigned.
fn reflect_phase(i:i32,n:i32)->i32 {
    let q=reflect(i,n);
    for(var k=0;k<6;k++) {
        let lo=q-k;
        if lo>=0 && lo<n && abs(lo-i)%6==0 {return lo;}
        let hi=q+k;
        if hi<n && abs(hi-i)%6==0 {return hi;}
    }
    return q;
}
// Tile phases of padded positions x, y ≥ −PAD (PAD is a multiple of 6).
fn phase_x(x:i32)->u32 {return (u32(x+i32(PAD))+params.ox)%6u;}
fn phase_y(y:i32)->u32 {return (u32(y+i32(PAD))+params.oy)%6u;}
fn channel(px:u32,py:u32)->i32 {return i32(tables[CHANNEL+py*6u+px]);}
fn inside(id:vec3<u32>)->bool {return id.x<params.pw && id.y<params.ph;}
fn at(x:i32,y:i32)->u32 {return u32(y)*params.pw+u32(x);}
fn carrier_base(k:u32)->u32 {return CARRIERS+k*CARRIER_STRIDE;}
