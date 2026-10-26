// DMOD-X FDC-X per carrier (CPU: `fdc_difference`): the rows' half of the
// demodulation, the band energy smoothed by the σ 3 Gaussian along the rows
// (energy) then down the columns, and the inverse-energy weighted chroma
// estimate added to the accumulators of the carrier's chroma (accumulate);
// after the last carrier, the chroma and the remodulated colour difference
// m − G (difference), written over the energy plane.
@group(0) @binding(1) var<storage,read_write> vre:array<f32>;
@group(0) @binding(2) var<storage,read_write> vim:array<f32>;
// The row-smoothed energy; after the last carrier, the FDC-X difference.
@group(0) @binding(3) var<storage,read_write> energy_rows:array<f32>;
// Σ weight·estimate and Σ weight for C1, then for C2.
@group(0) @binding(4) var<storage,read_write> sum1:array<f32>;
@group(0) @binding(5) var<storage,read_write> total1:array<f32>;
@group(0) @binding(6) var<storage,read_write> sum2:array<f32>;
@group(0) @binding(7) var<storage,read_write> total2:array<f32>;
const FDC_EPS:f32 = 1e-9;
const SPAN:u32 = 256u;
const LR:i32 = i32(LOWPASS_TAPS/2u);
const ER:i32 = i32(ENERGY_TAPS/2u);
// The demodulated row before the rows' lowpass, V e^{-i kx x}, at column x.
fn modulated(x:i32,y:i32,kx:u32)->vec2<f32> {
    let i=at(x,y); let a=vre[i]; let b=vim[i];
    let u=(kx*phase_x(x))%6u;
    let cos=tables[UNIT+u]; let sin=tables[UNIT+6u+u];
    return vec2(a*cos+b*sin,b*cos-a*sin);
}
var<workgroup> rows:array<vec2<f32>,SPAN+LOWPASS_TAPS+ENERGY_TAPS-2u>;
var<workgroup> band_energy:array<f32,SPAN+ENERGY_TAPS-1u>;
// One workgroup per SPAN columns of a row: the modulated row with the reach
// of both filters, the band and its energy with the energy filter's reach,
// then the smoothed energy. Positions beyond the padded domain mirror their
// inputs; no output pixel sees them (PAD ≥ HALO).
@compute @workgroup_size(256,1)
fn energy(@builtin(local_invocation_index) lid:u32,@builtin(workgroup_id) group:vec3<u32>) {
    let base=carrier_base(params.carrier);
    let kx=u32(tables[base+1u]);
    let y=i32(group.y); let x0=i32(group.x*SPAN);
    let w=i32(params.pw);
    for(var j=lid;j<SPAN+u32(2*(LR+ER));j+=SPAN) {
        rows[j]=modulated(reflect(x0-LR-ER+i32(j),w),y,kx);
    }
    workgroupBarrier();
    for(var j=lid;j<SPAN+u32(2*ER);j+=SPAN) {
        var b=vec2(0.);
        for(var k=0u;k<LOWPASS_TAPS;k++) {b+=tables[LOWPASS+k]*rows[j+k];}
        band_energy[j]=b.x*b.x+b.y*b.y;
    }
    workgroupBarrier();
    let x=x0+i32(lid);
    if x>=w {return;}
    var e=0.;
    for(var k=0u;k<ENERGY_TAPS;k++) {e+=tables[ENERGY+k]*band_energy[lid+k];}
    energy_rows[at(x,y)]=e;
}
// The accumulate pass's caches for a 16x16 tile: the row-smoothed energy
// with the energy filter's reach above and below, and the modulated rows
// with the lowpass reach left and right.
var<workgroup> energy_tile:array<f32,16u*(16u+ENERGY_TAPS-1u)>;
var<workgroup> band_tile:array<vec2<f32>,16u*(16u+LOWPASS_TAPS-1u)>;
@compute @workgroup_size(16,16)
fn accumulate(@builtin(global_invocation_id) id:vec3<u32>,
              @builtin(local_invocation_id) local_id:vec3<u32>,
              @builtin(local_invocation_index) local_index:u32,
              @builtin(workgroup_id) group:vec3<u32>) {
    let base=carrier_base(params.carrier);
    let kx=u32(tables[base+1u]);
    let w=i32(params.pw); let h=i32(params.ph);
    let corner=vec2<i32>(group.xy)*16;
    // Threads beyond the domain fill from its last row or column; unused.
    for(var k=i32(local_index);k<16*(16+2*ER);k+=256) {
        let x=min(corner.x+k%16,w-1);
        energy_tile[k]=energy_rows[at(x,reflect(corner.y+k/16-ER,h))];
    }
    let span=16+2*LR;
    for(var k=i32(local_index);k<16*span;k+=256) {
        let y=min(corner.y+k/span,h-1);
        band_tile[k]=modulated(reflect(corner.x+k%span-LR,w),y,kx);
    }
    workgroupBarrier();
    if !inside(id) {return;}
    let lx=i32(local_id.x); let ly=i32(local_id.y);
    var e=0.;
    for(var k=0;k<i32(ENERGY_TAPS);k++) {
        e+=tables[ENERGY+u32(k)]*energy_tile[(ly+k)*16+lx];
    }
    var b=vec2(0.);
    for(var k=0;k<i32(LOWPASS_TAPS);k++) {
        b+=tables[LOWPASS+u32(k)]*band_tile[ly*span+lx+k];
    }
    let weight=1./(e+FDC_EPS);
    let estimate=b.x*tables[base+3u]-b.y*tables[base+4u];
    let i=at(i32(id.x),i32(id.y));
    if tables[base+2u]==0. {
        sum1[i]+=weight*estimate; total1[i]+=weight;
    } else {
        sum2[i]+=weight*estimate; total2[i]+=weight;
    }
}
@compute @workgroup_size(16,16)
fn difference(@builtin(global_invocation_id) id:vec3<u32>) {
    if !inside(id) {return;}
    let x=i32(id.x); let y=i32(id.y); let i=at(x,y);
    let c1=select(0.,sum1[i]/total1[i],total1[i]>0.);
    let c2=select(0.,sum2[i]/total2[i],total2[i]>0.);
    let phase=phase_y(y)*6u+phase_x(x);
    var modulated=0.;
    for(var k=0u;k<params.carriers;k++) {
        let base=carrier_base(k);
        modulated+=tables[base+5u+phase]*select(c2,c1,tables[base+2u]==0.);
    }
    energy_rows[i]=modulated+2.*c1/9.;
}
