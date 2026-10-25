//! One scalar formula for CPU evaluation and GPU source generation.
//! A future built-in curve adds its paired expressions here and a registry entry.
//!
//! The signed log curve is f(x) = s0·ln(x + s) + o1 with s = 0.004, s0 = 1/ln(1/s + 1) and
//! o1 = 1 − s0·ln(1 + s), so f(0) = 0 and f(1) = 1. It is evaluated on log2/exp2 with
//! pre-multiplied constants in the forms encode = SLOPE·log2(1 + |x|·INVERSE_TOE) and
//! decode = TOE·(exp2(|y|·SCALE) − 1): one log2 or exp2 plus a multiply-add and a multiply,
//! and exactly zero at zero on any log2/exp2 implementation, so measured black photosites
//! survive bit-exactly on CPU and GPU. The toe s = 0.004 (16 DN of a 12-bit sensor) sits just
//! above the read-noise floor: about 514 codes per stop over 8 stops as 12-bit integers, a
//! quantisation step at clip under half the shot noise, and under 0.1 σ shadow bias from
//! averaging in the encoded domain.
trait Scalar: Sized {
    fn constant(value: f32) -> Self;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn log2(self) -> Self;
    fn exp2(self) -> Self;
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
    fn log2(self) -> Self {
        f32::log2(self)
    }
    #[inline]
    fn exp2(self) -> Self {
        f32::exp2(self)
    }
}
/// Toe offset s.
const TOE: f32 = 0.004;
/// 1 / s.
const INVERSE_TOE: f32 = 250.;
/// log2(1/s + 1) = log2(251): the decode exponent scale.
const SCALE: f32 = 7.971_544;
/// 1 / log2(251) = s0 / ln 2: the encode slope on log2.
const SLOPE: f32 = 0.125_446_22;
#[inline]
fn log_forward<S: Scalar>(a: S) -> S {
    S::constant(SLOPE).mul(a.mul(S::constant(INVERSE_TOE)).add(S::constant(1.)).log2())
}
#[inline]
fn log_inverse<S: Scalar>(a: S) -> S {
    S::constant(TOE).mul(a.mul(S::constant(SCALE)).exp2().sub(S::constant(1.)))
}
#[inline]
pub(super) fn encode(x: f32) -> f32 {
    log_forward(x.abs()).copysign(x)
}
#[inline]
pub(super) fn decode(x: f32) -> f32 {
    log_inverse(x.abs()).copysign(x)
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
    fn log2(self) -> Self {
        Self(format!("log2({})", self.0))
    }
    fn exp2(self) -> Self {
        Self(format!("exp2({})", self.0))
    }
}
pub(super) fn log_wgsl() -> String {
    let forward = log_forward(Wgsl("a".into()));
    let inverse = log_inverse(Wgsl("a".into()));
    format!(
        "{}\nfn encode(x:f32)->f32 {{ let a=Calc(abs(x)); return restore_sign(f32({}),x); }}\nfn decode(x:f32)->f32 {{ let a=Calc(abs(x)); return restore_sign(f32({}),x); }}\n{}",
        include_str!("shader-prefix.wgsl"),
        forward.0,
        inverse.0,
        include_str!("shader-entry.wgsl")
    )
}
