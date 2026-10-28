//! Scene-linear to camera log code values, for movie export.
//!
//! Ported from Jed Smith's mucolor (MIT; licenses/mucolor-MIT.txt) with its exact
//! constants and conventions. Most curves are y = gain·ln(x + offset) + bias above `toe`
//! and a line of `slope` below it, through the log segment's value at `toe`: whitepaper
//! linear intercepts are derived rather than copied. Canon curves divide scene-linear by
//! 0.9 first, matching Canon's CTL IDTs. Only encode is needed: exports never decode.
use anyhow::{Result, bail};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Curve {
    AcesCct,
    AcesCc,
    TLog,
    TLogE,
    DavinciIntermediate,
    LogC3,
    LogC4,
    SLog3,
    Log3G10,
    CLog2,
    CLog3,
    VLog,
    FLog,
    FLog2,
    NLog,
    DLog,
    BmdFilm5,
}

/// y = gain·ln(x + offset) + bias for x > toe; slope·(x − toe) + y(toe) otherwise.
/// `slope` None is the log segment's derivative at `toe`.
struct Log {
    gain: f64,
    offset: f64,
    bias: f64,
    toe: f64,
    slope: Option<f64>,
}
impl Log {
    /// From the whitepaper form gain·log_base(scale·x + offset) + bias.
    fn from_base(base: f64, gain: f64, scale: f64, offset: f64, bias: f64, toe: f64) -> Self {
        let gain = gain / base.ln();
        Self {
            gain,
            offset: offset / scale,
            bias: bias + gain * scale.ln(),
            toe,
            slope: None,
        }
    }
    fn slope(self, slope: f64) -> Self {
        Self {
            slope: Some(slope),
            ..self
        }
    }
    fn encode(&self, x: f64) -> f64 {
        let log = |x: f64| self.gain * (x + self.offset).ln() + self.bias;
        if x > self.toe {
            return log(x);
        }
        let slope = self.slope.unwrap_or(self.gain / (self.toe + self.offset));
        slope * (x - self.toe) + log(self.toe)
    }
}

/// FilmLight T-Log (Baselight FilmLight_TLog_EGamut.flspace): w = 128, or 512 for T-LogE.
fn tlog(w: f64) -> Log {
    let (g, o) = (16., 0.075);
    let b = 1. / (0.7107 + 1.2359 * (w * g).ln());
    let gs = g / (1. - o);
    let c = b / gs;
    let a = 1. - b * (w + c).ln();
    let y0 = a + b * c.ln();
    let s = (1. - o) / (1. - y0);
    Log {
        gain: b * s,
        offset: c,
        bias: 1. + (a - 1.) * s,
        toe: 0.,
        slope: None,
    }
}

fn log_curve(curve: Curve) -> Option<Log> {
    Some(match curve {
        // S-2016-001.
        Curve::AcesCct => {
            Log::from_base(2., 1. / 17.52, 1., 0., 9.72 / 17.52, 0.0078125).slope(10.5402377416545)
        }
        Curve::TLog => tlog(128.),
        Curve::TLogE => tlog(512.),
        // DaVinci Resolve 17 Wide Gamut Intermediate.
        Curve::DavinciIntermediate => {
            let (a, b, c, m, cut) = (0.0075, 7., 0.07329248, 10.44426855, 0.00262409);
            Log::from_base(2., c, 1., a, b * c, cut).slope(m)
        }
        // ARRI LogC3 EI 800.
        Curve::LogC3 => {
            let (cut, a, b, c, d, e) = (0.010591, 5.555556, 0.052272, 0.247190, 0.385537, 5.367655);
            Log::from_base(10., c, a, b, d, cut).slope(e)
        }
        // ARRI LogC4 specification (2022-05).
        Curve::LogC4 => {
            let a = (2f64.powi(18) - 16.) / 117.45;
            let b = (1023. - 95.) / 1023.;
            let c = 95. / 1023.;
            let s = (7. * 2f64.ln() * 2f64.powf(7. - 14. * c / b)) / (a * b);
            let t = (2f64.powf(14. * (-c / b) + 6.) - 64.) / a;
            Log::from_base(2., b / 14., a, 64., c - 6. * b / 14., t).slope(1. / s)
        }
        // Sony S-Log3.
        Curve::SLog3 => Log::from_base(
            10.,
            261.5 / 1023.,
            1. / (0.18 + 0.01),
            0.01 / (0.18 + 0.01),
            420. / 1023.,
            0.01125,
        )
        .slope((171.2102946929 - 95.) / 0.01125 / 1023.),
        // RED Log3G10 (915-0187 Rev-C).
        Curve::Log3G10 => {
            let (a, b, c, g) = (0.224282, 155.975327, 0.01, 15.1927);
            Log::from_base(10., a, b, c * b + 1., 0., -c).slope(g)
        }
        // Panasonic V-Log.
        Curve::VLog => Log::from_base(10., 0.241514, 1., 0.00873, 0.598206, 0.01).slope(5.6),
        // Fujifilm F-Log and F-Log2 data sheets.
        Curve::FLog => {
            Log::from_base(10., 0.344676, 0.555556, 0.009468, 0.790453, 0.00089).slope(8.735631)
        }
        Curve::FLog2 => {
            Log::from_base(10., 0.245281, 5.555556, 0.064829, 0.384316, 0.000889).slope(8.799461)
        }
        // DJI D-Log / D-Gamut.
        Curve::DLog => Log::from_base(10., 0.256663, 0.9892, 0.0108, 0.584555, 0.0078).slope(6.025),
        // Blackmagic Generation 5 Color Science.
        Curve::BmdFilm5 => Log {
            gain: 0.08692876065491224,
            offset: 0.005494072432257808,
            bias: 0.5300133392291939,
            toe: 0.005,
            slope: Some(8.283605932402494),
        },
        Curve::AcesCc | Curve::CLog2 | Curve::CLog3 | Curve::NLog => return None,
    })
}

impl Curve {
    pub const ALL: [Self; 17] = [
        Self::AcesCct,
        Self::AcesCc,
        Self::TLog,
        Self::TLogE,
        Self::DavinciIntermediate,
        Self::LogC3,
        Self::LogC4,
        Self::SLog3,
        Self::Log3G10,
        Self::CLog2,
        Self::CLog3,
        Self::VLog,
        Self::FLog,
        Self::FLog2,
        Self::NLog,
        Self::DLog,
        Self::BmdFilm5,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::AcesCct => "acescct",
            Self::AcesCc => "acescc",
            Self::TLog => "tlog",
            Self::TLogE => "tloge",
            Self::DavinciIntermediate => "davinci-intermediate",
            Self::LogC3 => "logc3",
            Self::LogC4 => "logc4",
            Self::SLog3 => "slog3",
            Self::Log3G10 => "log3g10",
            Self::CLog2 => "clog2",
            Self::CLog3 => "clog3",
            Self::VLog => "vlog",
            Self::FLog => "flog",
            Self::FLog2 => "flog2",
            Self::NLog => "nlog",
            Self::DLog => "dlog",
            Self::BmdFilm5 => "bmd-film-gen5",
        }
    }
    pub fn parse(name: &str) -> Result<Self> {
        match Self::ALL.into_iter().find(|c| c.name() == name) {
            Some(curve) => Ok(curve),
            None => bail!("unknown curve: {name}"),
        }
    }
    /// Scene-linear (0.18 mid grey) to code value, normalised so 1.0 is full code range.
    pub fn encode(self, x: f64) -> f64 {
        if let Some(log) = log_curve(self) {
            return log.encode(x);
        }
        match self {
            // S-2014-003.
            Self::AcesCc => {
                let (a, b) = (9.72, 17.52);
                if x <= 0. {
                    (-16. + a) / b
                } else if x < 2f64.powi(-15) {
                    ((2f64.powi(-16) + x / 2.).log2() + a) / b
                } else {
                    (x.log2() + a) / b
                }
            }
            // Canon Log 2 / 3 white paper; the negative side mirrors the log.
            Self::CLog2 => {
                let (c0, c1, c2) = (0.092864125, 0.24136077, 87.099375);
                let x = x / 0.9;
                if x < 0. {
                    -c1 * (1. - c2 * x).log10() + c0
                } else {
                    c1 * (c2 * x + 1.).log10() + c0
                }
            }
            Self::CLog3 => {
                let (sp0, c0, c1, c2, c3, c4, c5) = (
                    0.014, 0.36726845, 14.98325, 0.12783901, 1.9754798, 0.12512219, 0.12240537,
                );
                let x = x / 0.9;
                if x < -sp0 {
                    -c0 * (1. - c1 * x).log10() + c2
                } else if x <= sp0 {
                    c3 * x + c4
                } else {
                    c0 * (c1 * x + 1.).log10() + c5
                }
            }
            // Nikon N-Log specification; the cube root keeps its sign.
            Self::NLog => {
                let (a, b, c, d) = (619. / 1023., 150. / 1023., 650. / 1023., 0.0075);
                if x >= 0.328 {
                    b * x.ln() + a
                } else {
                    c * (x + d).cbrt()
                }
            }
            _ => unreachable!("parametric log curves return above"),
        }
    }
}

/// A curve baked for f32 input. Entry `i` is the curve at the f32 whose bit pattern is
/// `i << 16`; the low 16 bits interpolate linearly to entry `i + 1`. Within one entry the
/// input is linear in those bits, so the error is around 1e-6 of full scale. Outputs clamp
/// to [0, 1], the range integer video holds; the table is only bounded to keep ±Inf
/// finite. NaN encodes as linear 0. The viewer shader indexes the same table.
pub struct CurveTable {
    table: Box<[f32; Self::LEN]>,
}
impl CurveTable {
    pub const LEN: usize = (1 << 16) + 1;
    pub fn new(curve: Curve) -> Self {
        let table: Vec<f32> = (0..=1u32 << 16)
            .map(|i| {
                let x = f32::from_bits(i << 16);
                let x = if x.is_nan() {
                    0.
                } else {
                    x.clamp(f32::MIN, f32::MAX)
                };
                curve.encode(f64::from(x)).clamp(-1., 2.) as f32
            })
            .collect();
        Self {
            table: table.into_boxed_slice().try_into().expect("table length"),
        }
    }
    #[inline(always)]
    pub fn apply(&self, x: f32) -> f32 {
        let bits = x.to_bits();
        let i = (bits >> 16) as usize;
        let t = (bits & 0xffff) as f32 * (1. / 65536.);
        let (a, b) = (self.table[i], self.table[i + 1]);
        (a + (b - a) * t).clamp(0., 1.)
    }
    pub fn as_slice(&self) -> &[f32] {
        &self.table[..]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mid_grey_codes_match_published_values() {
        // Vendor-published 0.18 code values; tests/log_curves.rs checks mucolor parity.
        for (curve, code) in [
            (Curve::AcesCct, 0.4135884),
            (Curve::LogC3, 0.3910),
            (Curve::LogC4, 0.2784),
            (Curve::SLog3, 420. / 1023.),
            (Curve::Log3G10, 1. / 3.),
            (Curve::VLog, 0.4233),
            (Curve::DavinciIntermediate, 0.336043),
            (Curve::FLog, 0.4598),
            (Curve::FLog2, 0.3912),
        ] {
            let y = curve.encode(0.18);
            assert!((y - code).abs() < 5e-4, "{curve:?}: {y} vs {code}");
        }
    }
    #[test]
    fn curves_are_continuous_at_their_breaks() {
        for curve in Curve::ALL {
            let breaks = match (log_curve(curve), curve) {
                (Some(log), _) => vec![log.toe],
                (None, Curve::AcesCc) => vec![2f64.powi(-15)],
                (None, Curve::CLog2) => vec![0.],
                (None, Curve::CLog3) => vec![-0.014 * 0.9, 0.014 * 0.9],
                (None, Curve::NLog) => vec![0.328],
                (None, _) => unreachable!(),
            };
            // The N-Log specification's two segments miss each other by 1.27e-4.
            let gap = if curve == Curve::NLog { 2e-4 } else { 1e-7 };
            for x in breaks {
                let (below, above) = (curve.encode(x - 1e-12), curve.encode(x + 1e-12));
                assert!(
                    (above - below).abs() < gap,
                    "{curve:?} at {x}: {below} {above}"
                );
            }
        }
    }
    #[test]
    fn curves_increase() {
        for curve in Curve::ALL {
            let mut previous = curve.encode(0.);
            for i in 1..=10_000 {
                let x = f64::from(i) * 1e-3;
                let y = curve.encode(x);
                assert!(y.is_finite() && y > previous, "{curve:?} at {x}");
                previous = y;
            }
        }
    }
    #[test]
    fn table_matches_curve() {
        for curve in Curve::ALL {
            let table = CurveTable::new(curve);
            for i in 0..=4000 {
                let x = (f64::from(i) / 4000. * 20.).exp2() * 1e-5 - 2e-3;
                let exact = curve.encode(x).clamp(0., 1.);
                let baked = f64::from(table.apply(x as f32));
                // An entry spanning N-Log's segment gap interpolates across it.
                let tolerance = if curve == Curve::NLog { 2e-4 } else { 3e-5 };
                assert!(
                    (exact - baked).abs() < tolerance,
                    "{curve:?} at {x}: {baked} vs {exact}"
                );
            }
        }
    }
    #[test]
    fn table_special_values() {
        let table = CurveTable::new(Curve::LogC3);
        assert_eq!(table.apply(f32::NAN), table.apply(0.));
        assert_eq!(table.apply(f32::INFINITY), 1.);
        assert_eq!(table.apply(f32::NEG_INFINITY), 0.);
        assert_eq!(table.as_slice().len(), CurveTable::LEN);
    }
    #[test]
    fn names_round_trip() {
        for curve in Curve::ALL {
            assert_eq!(Curve::parse(curve.name()).unwrap(), curve);
        }
        assert!(Curve::parse("srgb").is_err());
    }
}
