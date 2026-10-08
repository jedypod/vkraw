// NVIDIA does not support the GLSL.std.450 Pow instruction for Float64.
// Positive-base power using only FP64 arithmetic. Range-reduce log with
// powers of two, then log(m)=2*atanh((m-1)/(m+1)), m in [1,2). The 24-term
// series remainder is below 2e-24. Evaluate exp on [-ln(2),ln(2)] with a
// 24-term Taylor series, then rescale. FP32 image storage is unchanged.
fn transfer_pow(a:Calc, b:Calc)->Calc {
    if (!(a > 0.0) || a > 1.0e300) { return a; }
    var m=a;
    var exponent=0i;
    loop { if (m < 2.0) { break; } m=m*0.5; exponent=exponent+1; }
    loop { if (m >= 1.0) { break; } m=m*2.0; exponent=exponent-1; }
    let z=(m-1.0)/(m+1.0);
    let z2=z*z;
    var term=z;
    var sum=z;
    for(var i=1i; i<24i; i=i+1i) {
        term=term*z2;
        sum=sum+term/Calc(2i*i+1i);
    }
    let ln2=0.693147180559945309417232121458176568;
    let t=b*(2.0*sum+Calc(exponent)*ln2);
    let scale=i32(t/ln2);
    let r=t-Calc(scale)*ln2;
    var value=1.0;
    var factor=1.0;
    for(var i=1i; i<=24i; i=i+1i) {
        factor=factor*r/Calc(i);
        value=value+factor;
    }
    if (scale >= 0i) {
        for(var i=0i; i<scale; i=i+1i) { value=value*2.0; }
    } else {
        for(var i=0i; i>scale; i=i-1i) { value=value*0.5; }
    }
    return value;
}
