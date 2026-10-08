//! One scalar formula for CPU evaluation and GPU source generation.
//! A future built-in curve adds its paired expressions here and a registry entry.
trait Scalar: Sized {
    fn constant(value: f32) -> Self;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn div(self, rhs: Self) -> Self;
    fn pow(self, rhs: Self) -> Self;
    fn piecewise(
        self,
        threshold: f32,
        low: impl FnOnce(Self) -> Self,
        high: impl FnOnce(Self) -> Self,
    ) -> Self;
}
impl Scalar for f32 {
    #[inline]
    fn constant(value: f32) -> Self {
        value
    }
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    #[inline]
    fn div(self, rhs: Self) -> Self {
        self / rhs
    }
    #[inline]
    fn pow(self, rhs: Self) -> Self {
        self.powf(rhs)
    }
    #[inline]
    fn piecewise(
        self,
        threshold: f32,
        low: impl FnOnce(Self) -> Self,
        high: impl FnOnce(Self) -> Self,
    ) -> Self {
        if self <= threshold {
            low(self)
        } else {
            high(self)
        }
    }
}
#[inline]
fn srgb_forward<S: Scalar>(a: S) -> S {
    a.piecewise(
        0.0031308,
        |a| S::constant(12.92).mul(a),
        |a| {
            S::constant(1.055)
                .mul(a.pow(S::constant(1.0).div(S::constant(2.4))))
                .sub(S::constant(0.055))
        },
    )
}
#[inline]
fn srgb_inverse<S: Scalar>(a: S) -> S {
    a.piecewise(
        0.04045,
        |a| a.div(S::constant(12.92)),
        |a| {
            a.add(S::constant(0.055))
                .div(S::constant(1.055))
                .pow(S::constant(2.4))
        },
    )
}
#[inline]
pub(super) fn encode(x: f32) -> f32 {
    srgb_forward(x.abs()).copysign(x)
}
#[inline]
pub(super) fn decode(x: f32) -> f32 {
    srgb_inverse(x.abs()).copysign(x)
}
struct Wgsl(String);
impl Scalar for Wgsl {
    fn constant(v: f32) -> Self {
        Self(format!("Calc({v:?})"))
    }
    fn add(self, rhs: Self) -> Self {
        Self(format!("({}+{})", self.0, rhs.0))
    }
    fn sub(self, rhs: Self) -> Self {
        Self(format!("({}-{})", self.0, rhs.0))
    }
    fn mul(self, rhs: Self) -> Self {
        Self(format!("({}*{})", self.0, rhs.0))
    }
    fn div(self, rhs: Self) -> Self {
        Self(format!("({}/{})", self.0, rhs.0))
    }
    fn pow(self, rhs: Self) -> Self {
        Self(format!("transfer_pow({},{})", self.0, rhs.0))
    }
    fn piecewise(
        self,
        threshold: f32,
        low: impl FnOnce(Self) -> Self,
        high: impl FnOnce(Self) -> Self,
    ) -> Self {
        let low = low(Self(self.0.clone()));
        let high = high(Self(self.0.clone()));
        Self(format!(
            "if ({} <= {threshold:?}) {{ return restore_sign(f32({}),x); }} return restore_sign(f32({}),x);",
            self.0, low.0, high.0
        ))
    }
}
pub(super) fn srgb_wgsl() -> String {
    let forward = srgb_forward(Wgsl("a".into()));
    let inverse = srgb_inverse(Wgsl("a".into()));
    format!(
        "{}\nfn encode(x:f32)->f32 {{ let a=Calc(abs(x)); {} }}\nfn decode(x:f32)->f32 {{ let a=Calc(abs(x)); {} }}\n{}",
        include_str!("shader-prefix.wgsl"),
        forward.0,
        inverse.0,
        include_str!("shader-entry.wgsl")
    )
}
