// The element-wise passes of the axial CA correction, one thread per site of
// the grid, in the order the host's `transfer` and `spill` run them
// (crates/core/src/axial_ca.rs). Operands are plane indices in params.p0...
// A "coef" base names three consecutive scalar planes: a, b and the weight.

// Mosaic to grid. p0: sites, p1: green, p2: valid, p3: toe-log of green.
// f0.xy: the clip levels of the colour and of green. Green at a site is the
// mean of its four axial neighbours, reflected at the edges; a site is valid
// when neither it nor the brightest of those neighbours is clipped.
fn reflect_edge(i:i32,n:u32)->u32 {
    if i<0 {return u32(-i);}
    if i>=i32(n) {return 2u*n-2u-u32(i);}
    return u32(i);
}
@compute @workgroup_size(16,16)
fn extract(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let w=params.m.x;
    let h=params.m.y;
    let x=params.m.z+2u*id.x;
    let y=params.m.w+2u*id.y;
    let left=reflect_edge(i32(x)-1,w);
    let right=reflect_edge(i32(x)+1,w);
    let up=reflect_edge(i32(y)-1,h);
    let down=reflect_edge(i32(y)+1,h);
    let site=mosaic[y*w+x];
    let n0=mosaic[y*w+left];
    let n1=mosaic[y*w+right];
    let n2=mosaic[up*w+x];
    let n3=mosaic[down*w+x];
    let green=(n0+n1+n2+n3)*0.25;
    let clipped=site>=params.f0.x || max(max(n0,n1),max(n2,n3))>=params.f0.y;
    let i=id.y*params.width+id.x;
    st(params.p0,i,site);
    st(params.p1,i,green);
    st(params.p2,i,select(1.0,0.0,clipped));
    st(params.p3,i,toe_log(green));
}
// Grid to mosaic. p0: the corrected plane.
@compute @workgroup_size(16,16)
fn scatter(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let x=params.m.z+2u*id.x;
    let y=params.m.w+2u*id.y;
    mosaic[y*params.m.x+x]=ld(params.p0,id.y*params.width+id.x);
}
// Every `4`th sample of every 4th row of plane p0, row by row, into p1: the
// samples the host's noise estimate reads.
@compute @workgroup_size(16,16)
fn gather(@builtin(global_invocation_id) id:vec3<u32>) {
    let w=(params.width+3u)/4u;
    let h=(params.height+3u)/4u;
    if id.x>=w || id.y>=h {return;}
    st(params.p1,id.y*w+id.x,ld(params.p0,4u*id.y*params.width+4u*id.x));
}

// Lane plane p0 from scalar planes p1 (x) and p2 (y).
@compute @workgroup_size(16,16)
fn pack2(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    put(params.p0,i,vec4(ld(params.p1,i),ld(params.p2,i),0.0,0.0));
}
// Toe-log of lanes x and y of plane p0 into scalar planes p1 and p2.
@compute @workgroup_size(16,16)
fn unpack_log(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    let v=lane(params.p0,i);
    st(params.p1,i,toe_log(v.x));
    st(params.p2,i,toe_log(v.y));
}
// Toe-log of plane p0 into p1.
@compute @workgroup_size(16,16)
fn log1(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    st(params.p1,i,toe_log(ld(params.p0,i)));
}
// Squared central-difference gradient of plane p0 into p1, one-sided at the
// edges.
@compute @workgroup_size(16,16)
fn gradient(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let w=params.width;
    let h=params.height;
    let at=id.y*w+id.x;
    let row=id.y*w;
    var dx:f32;
    if id.x==0u {
        dx=ld(params.p0,row+min(1u,w-1u))-ld(params.p0,row);
    } else if id.x==w-1u {
        dx=ld(params.p0,at)-ld(params.p0,at-1u);
    } else {
        dx=(ld(params.p0,at+1u)-ld(params.p0,at-1u))*0.5;
    }
    let up=ld(params.p0,max(id.y,1u)*w-w+id.x);
    let down=ld(params.p0,min(id.y+1u,h-1u)*w+id.x);
    var dy=down-up;
    if id.y!=0u && id.y!=h-1u {
        dy=dy*0.5;
    }
    st(params.p1,at,dx*dx+dy*dy);
}

// Sharpness inputs of plane p0 and its gradient energy p1 into lane planes
// p2 and p2+1, as pairs: (e, 0, v, 0) and the exact square of v.
@compute @workgroup_size(16,16)
fn sharp_fill(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    let v=ld(params.p0,i);
    put(params.p2,i,vec4(ld(params.p1,i),0.0,v,0.0));
    put(params.p2+1u,i,vec4(pair_product(v,v),0.0,0.0));
}
// Window sums of the two sharpness lane planes at p0: the gradient energy
// over the variance plus 1e-4, the variance in pair arithmetic.
fn sharpness_at(i:u32)->f32 {
    let a=lane(params.p0,i);
    let b=lane(params.p0+1u,i);
    let m=window_mean(a.zw);
    let variance=pair_add(window_mean(b.xy),-pair_mul(m,m));
    return unpack(window_mean(a.xy))/(max(unpack(variance),0.0)+1e-4);
}
// Sharpness of the lanes at p0 into plane p1.
@compute @workgroup_size(16,16)
fn sharp_value(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    st(params.p1,i,sharpness_at(i));
}
// The sharpness gate into p2: the reference's sharpness (p1) against that of
// the lanes at p0.
@compute @workgroup_size(16,16)
fn sharp_gate(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    st(params.p2,i,soft(ld(params.p1,i)/(sharpness_at(i)+EPS),0.8,1.2));
}
// The clipped-share gate: the window mean of valid (lane x of plane p0) into
// p1, times p1's sharpness gate when mode is 1.
@compute @workgroup_size(16,16)
fn clip_gate(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    let gate=soft(lane(params.p0,i).x,VALID_LO,VALID_HI);
    st(params.p1,i,select(gate,gate*ld(params.p1,i),params.mode==1u));
}

// The six weighted sums of the fit as pairs, into lane planes p3..p3+2, from
// the weight p0 and the coarse planes p1 (k) and p2 (g):
// s, s k | s g, s k k | s g g, s k g.
@compute @workgroup_size(16,16)
fn stats_fill(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    let s=ld(params.p0,i);
    let k=ld(params.p1,i);
    let g=ld(params.p2,i);
    let sk=pair_product(s,k);
    let sg=pair_product(s,g);
    put(params.p3,i,vec4(s,0.0,sk));
    put(params.p3+1u,i,vec4(sg,pair_mul(sk,vec2(k,0.0))));
    put(params.p3+2u,i,vec4(pair_mul(sg,vec2(g,0.0)),pair_mul(sk,vec2(g,0.0))));
}
// Each window's fit and confidence from the window sums of lane planes
// p0..p0+2, with the gate p1 and f0.x the coarse noise: [w, w a, w b] into
// lane plane p2.
@compute @workgroup_size(16,16)
fn fit(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    let a0=lane(params.p0,i);
    let a1=lane(params.p0+1u,i);
    let a2=lane(params.p0+2u,i);
    let n=pair_add(window_mean(a0.xy),vec2(EPS,0.0));
    let mk=pair_div(window_mean(a0.zw),n);
    let mg=pair_div(window_mean(a1.xy),n);
    let vk=max(unpack(pair_add(pair_div(window_mean(a1.zw),n),-pair_mul(mk,mk))),0.0);
    let vg=max(unpack(pair_add(pair_div(window_mean(a2.xy),n),-pair_mul(mg,mg))),0.0);
    let ckg=unpack(pair_add(pair_div(window_mean(a2.zw),n),-pair_mul(mk,mg)));
    let a=ckg/(vg+EPS);
    let b=unpack(mk)-a*unpack(mg);
    let r2=ckg*ckg/((vg+EPS)*(vk+EPS));
    let noise=params.f0.x;
    var w=soft(r2,FIT_LO,FIT_HI)*soft(sqrt(vg),EDGE_LO*noise,EDGE_HI*noise);
    w=w*ld(params.p1,i);
    put(params.p2,i,vec4(w,w*a,w*b,0.0));
}
// The averaged coefficients of lane plane p0's means into the coef planes at
// p1: a, b and the weight.
@compute @workgroup_size(16,16)
fn coef(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    let v=lane(params.p0,i);
    st(params.p1,i,v.y/(v.x+EPS));
    st(params.p1+1u,i,v.z/(v.x+EPS));
    st(params.p1+2u,i,v.x);
}
// The linear residual of the sample plane p0 against the model (p1: toe-log
// of the reference, coef at p2), zero where invalid (p3), as lane plane p4:
// (r, |r|).
@compute @workgroup_size(16,16)
fn resid(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    let r=ld(params.p3,i)*(ld(params.p0,i)-toe_exp(ld(params.p2,i)*ld(params.p1,i)+ld(params.p2+1u,i)));
    put(params.p4,i,vec4(r,abs(r),0.0,0.0));
}
// The coarse residual of the planes p0 (k) and p1 (g) against coef p2 into
// p3, and its magnitude as lane plane p4.
@compute @workgroup_size(16,16)
fn coarse_residual(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    let r=ld(params.p0,i)-ld(params.p2,i)*ld(params.p1,i)-ld(params.p2+1u,i);
    st(params.p3,i,r);
    put(params.p4,i,vec4(abs(r),0.0,0.0,0.0));
}
// The robust weight into p4: the one-signedness of the blurred residual
// (lane plane p0: sum, sum of magnitudes; f0.y the test scale's noise), the
// window's residual level (lane plane p1, f0.x the coarse noise), the coarse
// residual p2 and valid p3.
@compute @workgroup_size(16,16)
fn reweight(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    let nd=lane(params.p0,i);
    let q=abs(nd.x)/(nd.y+EPS)*soft(nd.y/(params.f0.y*4.0),0.0,1.0);
    let level=lane(params.p1,i).x+params.f0.x;
    let s=1.0-soft(q,OUTLIER_LO,OUTLIER_HI);
    let t=ld(params.p2,i)/(ROBUST*level);
    st(params.p4,i,ld(params.p3,i)*s/(1.0+t*t));
}
// The change of the sample plane p0 (toe-log p1, reference p2, coef p3,
// weight p4, valid p5) into p6, with the sample as lane plane p7: (d, k).
@compute @workgroup_size(16,16)
fn delta(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    let k=ld(params.p0,i);
    let l=ld(params.p1,i);
    let w=ld(params.p3+2u,i)*ld(params.p4,i)*ld(params.p5,i);
    let d=toe_exp(l+w*(ld(params.p3,i)*ld(params.p2,i)+ld(params.p3+1u,i)-l))-k;
    st(params.p6,i,d);
    put(params.p7,i,vec4(d,k,0.0,0.0));
}
// Remove the change's component at the test scale: sample plane p0 (in
// place), its change p1, the blurred (d, k) as lane plane p2.
@compute @workgroup_size(16,16)
fn apply(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    let k=ld(params.p0,i);
    let d=ld(params.p1,i);
    let b=lane(params.p2,i);
    st(params.p0,i,k+d-k*(b.x/(b.y+EPS)));
}

// Spill removal. The log ratio p2 of p0 (toe-log of the sample) and p1
// (toe-log of the reference), also as lane plane p3.
@compute @workgroup_size(16,16)
fn spill_ratio(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    let r=ld(params.p0,i)-ld(params.p1,i);
    st(params.p2,i,r);
    put(params.p3,i,vec4(r,0.0,0.0,0.0));
}
// The edge weight into p1 from the mean gradient energy (lane x of plane p0).
@compute @workgroup_size(16,16)
fn spill_edge(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    st(params.p1,i,soft(sqrt(max(lane(params.p0,i).x,0.0)),SPILL_EDGE_LO,SPILL_EDGE_HI));
}
// Lower the sample plane p0 (in place; toe-log p1, ratio p2, bound lane x of
// plane p3, edge weight p4, valid p5) by its gated excess; f0.x is the
// sample plane's noise.
@compute @workgroup_size(16,16)
fn spill_apply(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let i=id.y*params.width+id.x;
    if ld(params.p5,i)==0.0 {return;}
    let excess=max(ld(params.p2,i)-lane(params.p3,i).x,0.0);
    let light=ld(params.p0,i)*(1.0-exp2(-excess));
    let gate=soft(light/(params.f0.x+EPS),SPILL_SNR_LO,SPILL_SNR_HI);
    st(params.p0,i,toe_exp(ld(params.p1,i)-excess*gate*ld(params.p4,i)));
}
