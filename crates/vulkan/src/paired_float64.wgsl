// Native reference arithmetic with paired storage between passes.
fn pair_product(a:f32,b:f32)->vec2<f32> {return pack(f64(a)*f64(b));}
fn pair_add(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {return pack(unpack(a)+unpack(b));}
fn pair_mul(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {return pack(unpack(a)*unpack(b));}
fn pair_div(a:vec2<f32>,b:vec2<f32>)->vec2<f32> {return pack(unpack(a)/unpack(b));}
