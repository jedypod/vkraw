// Paired FP32 retains low components through covariance cancellation. Only float32 instructions.
fn centered_statistics(si:vec2<f32>,sp:vec2<f32>,sii:vec2<f32>,sip:vec2<f32>,spp:vec2<f32>,n:f32)->array<vec2<f32>,5> {
    let count=vec2(n,0.0);let mi=pair_div(si,count);let mp=pair_div(sp,count);
    let vi=pair_add(pair_div(sii,count),-pair_mul(mi,mi));
    let cov=pair_add(pair_div(sip,count),-pair_mul(mi,mp));
    let vp=pair_add(pair_div(spp,count),-pair_mul(mp,mp));
    return array<vec2<f32>,5>(mi,mp,vi,cov,vp);
}
fn fit_centered(a:vec2<f32>,mi:vec2<f32>,mp:vec2<f32>,vi:vec2<f32>,cov:vec2<f32>,vp:vec2<f32>)->array<vec2<f32>,3> {
    let b=pair_add(mp,-pair_mul(a,mi));
    let cost=pair_add(pair_add(pair_mul(vi,pair_mul(a,a)),vp),-pair_mul(cov,a*2.0));
    let weight=1.0/max(sqrt(max(cost.x+cost.y,0.0)),1e-3/255.0);
    let w=vec2(weight,0.0);
    return array<vec2<f32>,3>(w,pair_mul(a,w),pair_mul(b,w));
}
