// Compensated FP32 image reductions. Reductions and fitting use only FP32 instructions.
fn pair_product(a:f32,b:f32)->vec2<f32> {
    let hi=rounded(a*b);
    return vec2(hi,fma(a,b,-hi));
}
// The runtime unit prevents reassociation from collapsing error-free sums.
// Its exact value is one for every admitted frame (width < 2^31).
fn pair_add(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {
    let h=two_sum(a.x,b.x);return two_sum(h.x,h.y+a.y+b.y);
}
fn pair_mul(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {
    return pair_add(pair_product(a.x,b.x),vec2(a.x*b.y+a.y*b.x,0.0));
}
fn pair_div(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {
    let hi=rounded(a.x/b.x);
    let remainder=pair_add(a,-pair_mul(b,vec2(hi,0.0)));
    return pair_add(vec2(hi,0.0),vec2((remainder.x+remainder.y)/b.x,0.0));
}

fn two_sum(a:f32,b:f32)->vec2<f32> {
    let swap=abs(b)>abs(a);let x=select(a,b,swap);let y=select(b,a,swap);
    let s=rounded(x+y);let e=fma(-compensating_one(),s,x)+y;
    return vec2(s,e);
}

// Admitted widths have bit 31 clear. The integer operation is therefore an
// exact identity, but forces the intermediate to round before a later FMA.
// Multiplication by a runtime one alone does not prevent driver contraction.
fn rounded(v:f32)->f32 {return bitcast<f32>(bitcast<u32>(v) | (params.width>>31));}
