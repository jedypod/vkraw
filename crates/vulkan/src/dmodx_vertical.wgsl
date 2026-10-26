// DMOD-X FDC-X, first half of the demodulation (CPU: `demodulated`): the
// mosaic times the carrier's row phase e^{-i ky y}, filtered down the columns
// by the σ 2 Gaussian. Run once per distinct ky; the rows' half follows per
// carrier in dmodx_fdc.wgsl.
@group(0) @binding(2) var<storage,read_write> mosaic:array<f32>;
@group(0) @binding(3) var<storage,read_write> vre:array<f32>;
@group(0) @binding(4) var<storage,read_write> vim:array<f32>;
@compute @workgroup_size(16,16)
fn vertical(@builtin(global_invocation_id) id:vec3<u32>) {
    if !inside(id) {return;}
    let x=i32(id.x); let y=i32(id.y);
    let ky=u32(tables[carrier_base(params.carrier)]);
    let r=i32(LOWPASS_TAPS/2u);
    var re=0.; var im=0.;
    for(var k=0;k<i32(LOWPASS_TAPS);k++) {
        let sy=reflect(y+k-r,i32(params.ph));
        let u=(ky*phase_y(sy))%6u;
        let g=tables[LOWPASS+u32(k)];
        let a=g*tables[UNIT+u]; let b=-g*tables[UNIT+6u+u];
        let s=mosaic[at(x,sy)];
        re+=a*s; im+=b*s;
    }
    vre[at(x,y)]=re; vim[at(x,y)]=im;
}
