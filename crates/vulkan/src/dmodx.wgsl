// DMOD-X (vkraw_core::algorithms::dmodx) on the padded domain, with the CPU's
// tables, constants, summation order and borders: the padded mosaic
// (phase-preserving reflection), the blend (the six Δ planes recomputed from
// a shared mosaic tile rather than stored), the chroma differences with the
// normalised fill, and the 3x3 smoothing and RGB, cropped.
@group(0) @binding(1) var<storage,read_write> raw:array<f32>;
@group(0) @binding(2) var<storage,read_write> mosaic:array<f32>;
@group(0) @binding(3) var<storage,read_write> green:array<f32>;
// The sides' R − G and B − G, then the chroma differences in place.
@group(0) @binding(4) var<storage,read_write> dr:array<f32>;
@group(0) @binding(6) var<storage,read_write> db:array<f32>;
// The FDC-X difference; the red output after the blend.
@group(0) @binding(5) var<storage,read_write> dfd:array<f32>;
// The sides' share of the blend; the green output after the chroma pass.
@group(0) @binding(7) var<storage,read_write> share:array<f32>;
const EPS:f32 = 1e-6;
const Z2D:f32 = 4.;
const ZFDC:f32 = 1.;
const SIDE = array<f32,5>(5./15., 4./15., 3./15., 2./15., 1./15.);
const WIN:i32 = 3;
const REACH:i32 = 5;

@compute @workgroup_size(16,16)
fn pad(@builtin(global_invocation_id) id:vec3<u32>) {
    if !inside(id) {return;}
    let pad=i32(PAD);
    let x=reflect_phase(i32(id.x)-pad,i32(params.width));
    let y=reflect_phase(i32(id.y)-pad,i32(params.height));
    mosaic[at(i32(id.x),i32(id.y))]=raw[u32(y)*params.width+u32(x)];
}

// The blend's mosaic cache: the 16x16 tile and the 8-pixel reach of the
// sides (5 + 3), mirrored into the padded domain during the fill.
const TILE:i32 = 32;
const HALO:i32 = 8;
var<workgroup> tile:array<f32,1024>;
fn t(l:vec2<i32>)->f32 {return tile[u32(l.y*TILE+l.x)];}
// A filter pair's tap: table `base` of phase (px, py), colour c, tap k.
fn tap(base:u32,stride:u32,px:u32,py:u32,c:u32,k:u32)->f32 {
    return tables[base+((py*6u+px)*2u+c)*stride+k];
}
// ΔR, ΔB along the row at `o` pixels from tile position l (CPU: dr_h, db_h).
fn along(l:vec2<i32>,x:i32,y:i32,o:i32)->vec2<f32> {
    let px=phase_x(x+o); let py=phase_y(y);
    var d=vec2(0.);
    for(var k=0;k<7;k++) {
        let s=t(l+vec2(o+k-WIN,0));
        d+=vec2(tap(ROWS,TAPS,px,py,0u,u32(k)),tap(ROWS,TAPS,px,py,1u,u32(k)))*s;
    }
    return d;
}
// ΔR, ΔB down the column at `o` pixels (CPU: dr_v, db_v).
fn down(l:vec2<i32>,x:i32,y:i32,o:i32)->vec2<f32> {
    let px=phase_x(x); let py=phase_y(y+o);
    var d=vec2(0.);
    for(var k=0;k<7;k++) {
        let s=t(l+vec2(0,o+k-WIN));
        d+=vec2(tap(COLUMNS,TAPS,px,py,0u,u32(k)),tap(COLUMNS,TAPS,px,py,1u,u32(k)))*s;
    }
    return d;
}
// ΔR, ΔB of the 7x7 window at offset o (CPU: demodulate_window), row by row.
fn window(l:vec2<i32>,x:i32,y:i32,o:vec2<i32>)->vec2<f32> {
    let px=phase_x(x+o.x); let py=phase_y(y+o.y);
    var d=vec2(0.);
    for(var j=0;j<7;j++) {
        var row=vec2(0.);
        for(var i=0;i<7;i++) {
            let s=t(l+o+vec2(i-WIN,j-WIN));
            let k=u32(j*7+i);
            row+=vec2(tap(WINDOW,AREA,px,py,0u,k),tap(WINDOW,AREA,px,py,1u,k))*s;
        }
        d+=row;
    }
    return d;
}
// Half the sum of |v − centre| over the 3x3 window, row by row.
fn variation(v:ptr<function,array<f32,9>>)->f32 {
    var total=0.;
    for(var k=0;k<9;k++) {total+=abs((*v)[k]-(*v)[4]);}
    return total/2.;
}
// A one-sided run (from DMOD) of one colour's Δ: the triangular mean over
// SPAN + 1 = 5 pixels outwards and the sum of |first differences|; `d` holds
// Δ at offsets −5..5.
fn one_sided(d:ptr<function,array<f32,11>>,sign:i32)->vec2<f32> {
    var estimate=0.; var rough=0.;
    for(var j=0;j<5;j++) {
        let o=sign*j+REACH;
        let here=(*d)[o];
        estimate+=SIDE[j]*here;
        rough+=abs((*d)[o+sign]-here);
    }
    return vec2(estimate,rough);
}
@compute @workgroup_size(16,16)
fn blend(@builtin(global_invocation_id) id:vec3<u32>,
         @builtin(local_invocation_id) local_id:vec3<u32>,
         @builtin(local_invocation_index) local_index:u32,
         @builtin(workgroup_id) group:vec3<u32>) {
    let w=i32(params.pw); let h=i32(params.ph);
    let origin=vec2<i32>(group.xy)*16-vec2(HALO);
    for(var k=i32(local_index);k<TILE*TILE;k+=256) {
        let p=origin+vec2(k%TILE,k/TILE);
        tile[k]=mosaic[at(reflect(p.x,w),reflect(p.y,h))];
    }
    workgroupBarrier();
    if !inside(id) {return;}
    let x=i32(id.x); let y=i32(id.y);
    let l=vec2<i32>(local_id.xy)+vec2(HALO);
    let px=phase_x(x); let py=phase_y(y);
    let ch=channel(px,py);
    let mv=t(l);
    // Per candidate: (R − G, B − G) and roughness. Sides N, S, W, E.
    var est:array<vec2<f32>,6>; var z:array<f32,6>;
    var hr:array<f32,11>; var hb:array<f32,11>; var vr:array<f32,11>; var vb:array<f32,11>;
    for(var o=-REACH;o<=REACH;o++) {
        let a=along(l,x,y,o); let d=down(l,x,y,o);
        hr[o+REACH]=a.x; hb[o+REACH]=a.y; vr[o+REACH]=d.x; vb[o+REACH]=d.y;
    }
    for(var d=0;d<4;d++) {
        let sign=select(1,-1,(d&1)==0);
        var r:vec2<f32>; var b:vec2<f32>;
        if d<2 {r=one_sided(&vr,sign); b=one_sided(&vb,sign);}
        else {r=one_sided(&hr,sign); b=one_sided(&hb,sign);}
        est[d]=vec2(r.x,b.x);
        z[d]=0.; z[d]+=r.y; z[d]+=b.y;
    }
    var wr:array<f32,9>; var wb:array<f32,9>;
    for(var k=0;k<9;k++) {
        let d=window(l,x,y,vec2(k%3-1,k/3-1));
        wr[k]=d.x; wb[k]=d.y;
    }
    est[4]=vec2(wr[4],wb[4]);
    z[4]=Z2D*(variation(&wr)+variation(&wb));
    var n=5;
    if params.carriers!=0u {
        var fd:array<f32,9>;
        for(var k=0;k<9;k++) {
            fd[k]=dfd[at(reflect(x+k%3-1,w),reflect(y+k/3-1,h))];
        }
        est[5]=vec2(fd[4]);
        z[5]=ZFDC*variation(&fd);
        n=6;
    }
    var zmin=z[0];
    for(var k=1;k<n;k++) {zmin=min(zmin,z[k]);}
    var weight:array<f32,6>;
    var total=0.;
    for(var k=0;k<n;k++) {
        let ratio=(zmin+EPS)/(z[k]+EPS);
        weight[k]=ratio*ratio;
        total+=weight[k];
    }
    let own=select(0,1,ch==BLUE);
    var g=0.; var r=0.; var b=0.; var s=0.;
    for(var k=0;k<n;k++) {
        let wk=weight[k]/total;
        g+=wk*(mv-est[k][own]);
        if k<4 {r+=wk*est[k].x; b+=wk*est[k].y; s+=wk;}
    }
    let i=at(x,y);
    green[i]=select(g,mv,ch==GREEN);
    dr[i]=r; db[i]=b; share[i]=s;
}

@compute @workgroup_size(16,16)
fn chroma(@builtin(global_invocation_id) id:vec3<u32>) {
    if !inside(id) {return;}
    let x=i32(id.x); let y=i32(id.y);
    let w=i32(params.pw); let h=i32(params.ph);
    let r=i32(FILL_TAPS/2u);
    // The masked exact differences summed down the columns, then along the row.
    var num=vec2(0.);
    for(var u=0;u<i32(FILL_TAPS);u++) {
        let sx=reflect(x+u-r,w);
        var column=vec2(0.);
        for(var v=0;v<i32(FILL_TAPS);v++) {
            let sy=reflect(y+v-r,h);
            let c=channel(phase_x(sx),phase_y(sy));
            let weight=tables[FILL+u32(v)];
            let j=at(sx,sy);
            if c==RED {column.x+=weight*(mosaic[j]-green[j]);}
            else if c==BLUE {column.y+=weight*(mosaic[j]-green[j]);}
        }
        num+=tables[FILL+u32(u)]*column;
    }
    let px=phase_x(x); let py=phase_y(y);
    let ch=channel(px,py);
    let i=at(x,y);
    let exact=mosaic[i]-green[i];
    let den=vec2(tables[FILL_DEN+py*6u+px],tables[FILL_DEN+36u+py*6u+px]);
    let fill=num/max(den,vec2(1e-12));
    let rest=1.-share[i];
    dr[i]=dr[i]+rest*select(fill.x,exact,ch==RED);
    db[i]=db[i]+rest*select(fill.y,exact,ch==BLUE);
}

// One thread per output pixel: R = G + the 3x3 triangle of R − G, likewise B,
// with the measured samples kept; red, green and blue go to the dfd, share
// and raw buffers, free by now, at the frame's own indices.
@compute @workgroup_size(16,16)
fn assemble(@builtin(global_invocation_id) id:vec3<u32>) {
    if id.x>=params.width || id.y>=params.height {return;}
    let pad=i32(PAD);
    let x=i32(id.x)+pad; let y=i32(id.y)+pad;
    var smoothed=vec2(0.);
    for(var u=0;u<3;u++) {
        var column=vec2(0.);
        for(var v=0;v<3;v++) {
            let j=at(x+u-1,reflect(y+v-1,i32(params.ph)));
            column+=tables[SMOOTH+u32(v)]*vec2(dr[j],db[j]);
        }
        smoothed+=tables[SMOOTH+u32(u)]*column;
    }
    let ch=channel(phase_x(x),phase_y(y));
    let i=at(x,y); let o=id.y*params.width+id.x;
    let g=green[i]; let m=mosaic[i];
    dfd[o]=select(g+smoothed.x,m,ch==RED);
    share[o]=g;
    raw[o]=select(g+smoothed.y,m,ch==BLUE);
}
