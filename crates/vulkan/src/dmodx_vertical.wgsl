// DMOD-X FDC-X, first half of the demodulation (CPU: `demodulated`): the
// mosaic times the carrier's row phase e^{-i ky y}, filtered down the columns
// by the σ 2 Gaussian. Run once per distinct ky; the rows' half follows per
// carrier in dmodx_fdc.wgsl.
@group(0) @binding(2) var<storage,read_write> mosaic:array<f32>;
@group(0) @binding(3) var<storage,read_write> vre:array<f32>;
@group(0) @binding(4) var<storage,read_write> vim:array<f32>;
const R:i32 = i32(LOWPASS_TAPS/2u);
// The tile's columns with the lowpass reach above and below.
var<workgroup> columns:array<f32,16u*(16u+LOWPASS_TAPS-1u)>;
@compute @workgroup_size(16,16)
fn vertical(@builtin(global_invocation_id) id:vec3<u32>,
            @builtin(local_invocation_id) local_id:vec3<u32>,
            @builtin(local_invocation_index) local_index:u32,
            @builtin(workgroup_id) group:vec3<u32>) {
    let w=i32(params.pw); let h=i32(params.ph);
    let corner=vec2<i32>(group.xy)*16;
    // Threads beyond the domain fill from its last column; unused.
    for(var k=i32(local_index);k<16*(16+2*R);k+=256) {
        let x=min(corner.x+k%16,w-1);
        columns[k]=mosaic[at(x,reflect(corner.y+k/16-R,h))];
    }
    workgroupBarrier();
    if !inside(id) {return;}
    let x=i32(id.x); let y=i32(id.y);
    let lx=i32(local_id.x); let ly=i32(local_id.y);
    let ky=u32(tables[carrier_base(params.carrier)]);
    var re=0.; var im=0.;
    for(var k=0;k<i32(LOWPASS_TAPS);k++) {
        let sy=reflect(y+k-R,h);
        let u=(ky*phase_y(sy))%6u;
        let g=tables[LOWPASS+u32(k)];
        let a=g*tables[UNIT+u]; let b=-g*tables[UNIT+6u+u];
        let s=columns[(ly+k)*16+lx];
        re+=a*s; im+=b*s;
    }
    vre[at(x,y)]=re; vim[at(x,y)]=im;
}
