// Shared Bayer helpers: phase-preserving reflected borders and the CFA
// channel of a position. The including shader's parameters provide width,
// height, red_x and red_y.
fn reflect(i:i32,n:u32)->i32 {
    if n==1u {return 0;}
    let period=2*(i32(n)-1);
    let k=abs(i)%period;
    return select(period-k,k,k<i32(n));
}
fn reflected_coord(p:vec2<i32>)->vec2<i32> {
    return vec2(reflect(p.x,params.width),reflect(p.y,params.height));
}
fn index(p:vec2<i32>)->u32 {
    let q=reflected_coord(p);
    return u32(q.y)*params.width+u32(q.x);
}
fn channel(p:vec2<i32>)->u32 {
    let q=vec2<u32>(reflected_coord(p));
    if(q.x%2==params.red_x && q.y%2==params.red_y) {
        return 0;
    }
    if(q.x%2!=params.red_x && q.y%2!=params.red_y) {
        return 2;
    }
    return 1;
}
