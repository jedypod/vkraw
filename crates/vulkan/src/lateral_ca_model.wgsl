// The lateral CA model (vkraw_core::lateral_ca::Model) and its Lanczos-3
// phases, shared by the warp of demosaiced planes and that of the mosaic.
// Products round before each sum, as on the host, so the source positions
// and phases agree with it.
const PHASES=1024.;
const TAPS=6u;
// The nearest tabulated phase of `p`'s fraction, rounding halves up, and
// its integer part.
fn phase(p:f32)->vec2<u32> {
    let whole=floor(p);
    let v=(p-whole)*PHASES;
    let t=floor(v);
    return vec2(u32(whole),u32(select(t,t+1.,v-t>=0.5)));
}
// One channel's coefficients: k0, k1 and k2 as pairs, the host's float64 to
// within float32 pairs, and the translation.
struct Radial {k0:vec2<f32>, k1:vec2<f32>, k2:vec2<f32>, t:vec2<f32>}
// The shift at `p`: `(p − c)·g + t` with `g` the radial polynomial in
// `ρ² = |p − c|² / R²`, evaluated in pairs.
fn model_shift(p:vec2<f32>,centre:vec2<f32>,radius_sq:f32,m:Radial)->vec2<f32> {
    let d=vec2(rounded(p.x-centre.x),rounded(p.y-centre.y));
    let s=rounded(rounded(d.x*d.x)+rounded(d.y*d.y));
    // The quotient corrected by its remainder, so it rounds as the host's.
    let q=rounded(s/radius_sq);
    let rho2=rounded(q+fma(-q,radius_sq,s)/radius_sq);
    let r=vec2(rho2,0.);
    let inner=pair_add(m.k1,pair_mul(r,m.k2));
    let g2=pair_add(m.k0,pair_mul(r,inner));
    let g=rounded(g2.x+g2.y);
    return vec2(rounded(rounded(d.x*g)+m.t.x),rounded(rounded(d.y*g)+m.t.y));
}
