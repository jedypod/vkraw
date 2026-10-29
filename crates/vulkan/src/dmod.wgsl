// DMOD: carrier demodulation of the colour difference (vkraw_core::algorithms::dmod).
// Three passes with the CPU's stage order, constants, summation order and
// phase-preserving reflected borders: texture row sums, green at chroma sites,
// chroma. ΔH/ΔV are recomputed where needed rather than stored.
struct Params { width:u32, height:u32, red_x:u32, red_y:u32, diag:u32, pad0:u32, pad1:u32, pad2:u32 }
@group(0) @binding(0) var<storage,read> mosaic:array<f32>;
@group(0) @binding(1) var<storage,read_write> green:array<f32>;
@group(0) @binding(2) var<storage,read_write> lap_rows:array<f32>;
@group(0) @binding(3) var<storage,read_write> lvl_rows:array<f32>;
// The two-pixel-step row sums live in the red plane, unwritten until chroma_pass.
@group(0) @binding(4) var<storage,read_write> red:array<f32>;
@group(0) @binding(5) var<storage,read_write> blue:array<f32>;
@group(0) @binding(6) var<uniform> params:Params;
// Demodulation low-pass [1 6 15 20 15 6 1]/32 with the carrier folded in.
const DEMOD = array<f32,7>(-1./32., 6./32., -15./32., 20./32., -15./32., 6./32., -1./32.);
const TRI = array<f32,5>(5./15., 4./15., 3./15., 2./15., 1./15.);
// Half-sample interpolator along a line of greens (6-tap Lagrange).
const HALF6 = array<f32,6>(3./256., -25./256., 150./256., 150./256., -25./256., 3./256.);
const EPS:f32 = 1e-6;
const DTEX:f32 = 0.02;
const DTEXR:i32 = 4;
const FINE_EPS:f32 = 1e-12;
const LEVEL_FLOOR:f32 = 1e-4*40.;
const DIAGS = array<vec2<i32>,4>(vec2(-1,-1),vec2(1,-1),vec2(-1,1),vec2(1,1));
// BAYER_COMMON
fn m(p:vec2<i32>)->f32 {return mosaic[index(p)];}
// Reflection keeps the Bayer phase, so parity of the unreflected coordinate decides.
fn is_green(p:vec2<i32>)->bool {return ((p.x+p.y)&1)!=i32((params.red_x+params.red_y)&1u);}
fn is_red_row(p:vec2<i32>)->bool {return (p.y&1)==i32(params.red_y);}
// Workgroup cache for the green pass: the 16x16 tile plus its 8-pixel halo
// (the strips' reach), 32x32 mosaic values loaded once per workgroup with the
// border reflected during the fill. Every site read is then a plain index.
const TILE:i32 = 32;
const HALO:i32 = 8;
var<workgroup> tile:array<f32,1024>;
// Mosaic value `o` from the site at tile position `l`.
fn t(l:vec2<i32>,o:vec2<i32>)->f32 {return tile[u32((l.y+o.y)*TILE+l.x+o.x)];}
// The 17 mosaic samples along a row or column through a chroma site, loaded
// once per site: every demodulated value a side needs is a window of them.
fn strip(l:vec2<i32>,vertical:bool)->array<f32,17> {
    var s:array<f32,17>;
    for(var i=0;i<17;i++) {
        if vertical {s[i]=t(l,vec2(0,i-8));} else {s[i]=t(l,vec2(i-8,0));}
    }
    return s;
}
// Demodulated colour difference `o` pixels from the site along the strip.
fn demod(s:ptr<function,array<f32,17>>,o:i32)->f32 {
    var d=0.;
    for(var k=0;k<7;k++) {d+=DEMOD[k]*(*s)[o+k+5];}
    return select(d,-d,(o&1)!=0);
}
fn lap_at(q:vec2<i32>)->f32 {
    if !is_green(q) {return 0.;}
    let d=(m(q+vec2(-1,-1))+m(q+vec2(1,-1))+m(q+vec2(-1,1))+m(q+vec2(1,1)))/4.;
    return abs(m(q)-d);
}
fn lvl_at(q:vec2<i32>)->f32 {
    if !is_green(q) {return 0.;}
    return abs(m(q));
}
// Two-pixel green steps /4: the fine ratio's denominator.
fn mid_at(q:vec2<i32>)->f32 {
    if !is_green(q) {return 0.;}
    return (abs(m(q+vec2(2,0))-m(q+vec2(-2,0)))+abs(m(q+vec2(0,2))-m(q+vec2(0,-2))))/4.;
}
// Δ of the diagonal run (two own-colour sites) seen from `o`, direction `s`.
fn diag_delta(l:vec2<i32>,o:vec2<i32>,s:vec2<i32>)->vec2<f32> {
    let d0=t(l,o)-(t(l,o+vec2(s.x,0))+t(l,o+vec2(0,s.y)))/2.;
    let q=o+2*s;
    let d1=t(l,q)-(t(l,q+vec2(s.x,0))+t(l,q+vec2(0,s.y)))/2.;
    return vec2(d0,d1);
}
@compute @workgroup_size(16,16)
fn texture_pass(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let p=vec2<i32>(id.xy);
    var ls=0.; var vs=0.; var ns=0.;
    for(var dx=-DTEXR;dx<=DTEXR;dx++) {
        ls+=lap_at(p+vec2(dx,0));
        vs+=lvl_at(p+vec2(dx,0));
        ns+=mid_at(p+vec2(dx,0));
    }
    let idx=index(p);
    lap_rows[idx]=ls; lvl_rows[idx]=vs; red[idx]=ns;
}
@compute @workgroup_size(16,16)
fn green_pass(@builtin(global_invocation_id) id:vec3<u32>,
              @builtin(local_invocation_id) local_id:vec3<u32>,
              @builtin(local_invocation_index) local_index:u32,
              @builtin(workgroup_id) group:vec3<u32>) {
    // Cooperative fill, four cells per thread, before any thread may leave:
    // the barrier needs uniform control flow.
    let origin=vec2<i32>(group.xy)*16-vec2(HALO);
    for(var k=i32(local_index);k<TILE*TILE;k+=256) {
        tile[k]=m(origin+vec2(k%TILE,k/TILE));
    }
    workgroupBarrier();
    if id.x>=params.width || id.y>=params.height {return;}
    let p=vec2<i32>(id.xy); let idx=index(p);
    if is_green(p) {green[idx]=mosaic[idx]; return;}
    let l=vec2<i32>(local_id.xy)+vec2(HALO);
    let c=t(l,vec2(0,0));
    var est:array<f32,8>; var rough:array<f32,8>;
    var column=strip(l,true);
    var row=strip(l,false);
    for(var d=0;d<4;d++) {
        let sign=select(1,-1,(d&1)==0);
        var here:f32;
        if d<2 {here=demod(&column,0);} else {here=demod(&row,0);}
        var e=0.; var z=0.;
        for(var j=0;j<5;j++) {
            var next:f32;
            if d<2 {next=demod(&column,sign*(j+1));} else {next=demod(&row,sign*(j+1));}
            e+=TRI[j]*here; z+=abs(next-here); here=next;
        }
        est[d]=c-e; rough[d]=z;
    }
    var count=4;
    var prior=1.;
    if params.diag!=0u {
        var ls=0.; var vs=0.; var ns=0.;
        for(var dy=-DTEXR;dy<=DTEXR;dy++) {
            let i=index(vec2(p.x,p.y+dy));
            ls+=lap_rows[i]; vs+=lvl_rows[i]; ns+=red[i];
        }
        let fine=ls/(ns+FINE_EPS);
        let density=ls/(vs+LEVEL_FLOOR)*fine*fine;
        prior=1./(1.+(density/DTEX)*(density/DTEX));
        // The 3x3 roughness mean reads real neighbours (the reference mirrors
        // that plane), so the neighbours' coordinates reflect.
        var nx:array<i32,3>; var ny:array<i32,3>;
        for(var k=0;k<3;k++) {
            nx[k]=reflect(p.x+k-1,params.width)-p.x;
            ny[k]=reflect(p.y+k-1,params.height)-p.y;
        }
        for(var d=0;d<4;d++) {
            let s=DIAGS[d];
            let dd=diag_delta(l,vec2(0,0),s);
            // t = 0 is (s.x, 0), t = 1 is (0, s.y): the line runs (s.x, 0) + t*(-s.x, s.y).
            var e=0.;
            for(var k=0;k<6;k++) {e+=HALF6[k]*t(l,vec2(s.x-(k-2)*s.x,(k-2)*s.y));}
            est[4+d]=e;
            var z=0.;
            for(var a=0;a<3;a++) {
                var column=0.;
                for(var b=0;b<3;b++) {
                    let q=diag_delta(l,vec2(nx[a],ny[b]),s);
                    column+=abs(q.y-q.x);
                }
                z+=column;
            }
            rough[4+d]=z/9.;
        }
        count=8;
    }
    var zmin=rough[0];
    for(var d=1;d<count;d++) {zmin=min(zmin,rough[d]);}
    var sum=0.; var total=0.;
    for(var d=0;d<count;d++) {
        let ratio=(zmin+EPS)/(rough[d]+EPS);
        var w=ratio*ratio;
        if d>=4 {w=prior*(ratio*ratio);}
        sum+=w*est[d]; total+=w;
    }
    green[idx]=sum/total;
}
fn diff(q:vec2<i32>)->f32 {let i=index(q); return mosaic[i]-green[i];}
@compute @workgroup_size(16,16)
fn chroma_pass(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let p=vec2<i32>(id.xy); let idx=index(p); let g=green[idx];
    var same_row:f32; var other_row:f32;
    if is_green(p) {
        same_row=g+(diff(p+vec2(-1,0))+diff(p+vec2(1,0)))/2.;
        other_row=g+(diff(p+vec2(0,-1))+diff(p+vec2(0,1)))/2.;
    } else {
        same_row=mosaic[idx];
        other_row=g+((diff(p+vec2(-1,-1))+diff(p+vec2(1,-1)))/2.+(diff(p+vec2(-1,1))+diff(p+vec2(1,1)))/2.)/2.;
    }
    if is_red_row(p) {red[idx]=same_row; blue[idx]=other_row;}
    else {red[idx]=other_row; blue[idx]=same_row;}
}
