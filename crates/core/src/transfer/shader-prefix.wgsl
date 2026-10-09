// Transfer formulas are generated from formula.rs. Storage remains FP32.
alias Calc = f32;
struct Params { width:u32, height:u32, reserved0:u32, reserved1:u32 }
@group(0) @binding(0) var<storage,read_write> samples:array<f32>;
@group(0) @binding(1) var<uniform> params:Params;
fn restore_sign(v:f32, x:f32)->f32 {
    return bitcast<f32>(bitcast<u32>(v) | (bitcast<u32>(x) & 0x80000000u));
}

fn transfer_pow(a:Calc, b:Calc)->Calc { return pow(a,b); }
