//! Bit-depth quantization and `XLog Lin Ext` DNG `LinearizationTable` builders.
//!
//! The `XLog Lin Ext` curve maps linear sensor DN values in `[0, D]` onto
//! `0..=N` (`N = 2^dst_bps - 1`) in three strictly monotonic zones:
//!
//! 1. **Coarse dead-pixel floor** (`0..C`, `C = min(8, B_min - M)`): spans
//!    `0..(B_min - M)` so isolated cold/dead pixels stay distinct from clip
//!    without consuming shadow codes.
//! 2. **Unit-slope shadow & below-black noise band** (`C..=K`): maps
//!    `[B_min - M, B_max]` 1:1 (`1` output code = `1` input DN) so read noise
//!    around optical black survives bit-for-bit losslessly.
//! 3. **`C^1`-continuous log body** (`K..=N`): maps `[B_max, D]` via
//!    `y = ln(1 + x / s) / ln(1 + 1 / s)`, solving `s * ln(1 + 1 / s) = P / S`
//!    so the log derivative at `B_max` matches the `1:1` shadow slope exactly.

use anyhow::{Result, bail, ensure};
use rawler::{
    RawImage, RawImageData,
    formats::tiff::{Rational, SRational},
};

/// Validated `XLog Lin Ext` quantization plan shared across a sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct XLogPlan {
    pub src_ceiling: u16,
    pub black_min: u16,
    pub black_max: u16,
    pub dst_bps: u8,
    pub neg_margin: u16,
    pub coarse_codes: u16,
    pub black_code: u16,
    pub solved_toe: f64,
    /// Inverse `LinearizationTable` (`0..=N` -> linear DN in `[0, src_ceiling]`).
    pub inv_lut: Vec<u16>,
    /// Forward lookup (`0..=src_ceiling` -> stored code in `0..=N`).
    pub fwd_lut: Vec<u16>,
}

impl XLogPlan {
    /// Build a strictly monotonic, zero-duplicate `XLog Lin Ext` LUT for
    /// integer linear data in `0..=src_ceiling` with optical-black anchor
    /// `[black_min, black_max]`, targeting `dst_bps` (`8..=16`).
    ///
    /// Returns `Ok(None)` when `dst_bps` already has enough codes above
    /// `black_max` for exact `1:1` linear storage without log compression.
    pub fn build(
        black_min: u16,
        black_max: u16,
        src_ceiling: u16,
        dst_bps: u8,
    ) -> Result<Option<Self>> {
        ensure!(
            (8..=16).contains(&dst_bps),
            "target bit depth must be in 8..=16, got {dst_bps}"
        );
        ensure!(
            black_min <= black_max,
            "black_min ({black_min}) exceeds black_max ({black_max})"
        );
        ensure!(
            black_max < src_ceiling,
            "black level ({black_max}) must be strictly less than ceiling ({src_ceiling})"
        );

        let n_max = (1u32 << dst_bps) - 1;
        // Default below-black 1:1 noise margin: ~1/128 of source range (32 DN on
        // 12-bit, 128 DN on 14-bit), capped at 1/16 of target codes so 10-bit
        // reserves at most 63 codes below black.
        let raw_margin = ((u32::from(src_ceiling) + 1) / 128).max(32);
        let neg_margin = raw_margin.min(n_max / 16).min(u32::from(black_min));
        let floor_span = u32::from(black_min) - neg_margin;
        let coarse_codes = floor_span.min(8);

        let inter_black_span = u32::from(black_max - black_min);
        let linear_span = neg_margin + inter_black_span;
        let black_code = coarse_codes + linear_span;
        ensure!(
            black_code < n_max,
            "black band ({black_code} codes) exhausts {dst_bps}-bit target range (max {n_max})"
        );

        let pos_codes = n_max - black_code;
        let pos_span = u32::from(src_ceiling - black_max);
        if pos_codes >= pos_span {
            return Ok(None);
        }

        let target_g = f64::from(pos_codes) / f64::from(pos_span);
        let s = solve_toe(target_g)?;
        let ln_denom = (1.0 / s).ln_1p();

        let n_codes = (n_max + 1) as usize;
        let mut inv_lut = vec![0u16; n_codes];

        // Zone 1: coarse floor `0..coarse_codes` -> `0..floor_span`
        if coarse_codes > 0 {
            for c in 0..coarse_codes {
                let dn = (f64::from(c) * f64::from(floor_span) / f64::from(coarse_codes)).round();
                inv_lut[c as usize] = dn as u16;
            }
        }
        inv_lut[0] = 0;

        // Zone 2: exact 1:1 below-black & inter-black band `coarse_codes..=black_code`
        for i in 0..=linear_span {
            inv_lut[(coarse_codes + i) as usize] = (floor_span + i) as u16;
        }
        debug_assert_eq!(inv_lut[black_code as usize], black_max);

        // Zone 3: C1 log body `(black_code + 1)..=n_max` -> `(black_max + 1)..=src_ceiling`
        for c in (black_code + 1)..=n_max {
            let y = f64::from(c - black_code) / f64::from(pos_codes);
            let x = s * (y * ln_denom).exp_m1();
            let dn = (f64::from(black_max) + f64::from(pos_span) * x)
                .round()
                .clamp(f64::from(black_max), f64::from(src_ceiling));
            inv_lut[c as usize] = dn as u16;
        }
        inv_lut[n_max as usize] = src_ceiling;

        // Verify strict monotonicity (guaranteed by slope <= 1 and C <= floor_span).
        for c in 1..n_codes {
            ensure!(
                inv_lut[c] > inv_lut[c - 1],
                "XLog LUT is not strictly increasing at code {c}: {} <= {} (black=[{black_min},{black_max}], ceiling={src_ceiling}, dst_bps={dst_bps})",
                inv_lut[c],
                inv_lut[c - 1]
            );
        }

        let fwd_lut = build_forward_lut(&inv_lut, src_ceiling);

        Ok(Some(Self {
            src_ceiling,
            black_min,
            black_max,
            dst_bps,
            neg_margin: neg_margin as u16,
            coarse_codes: coarse_codes as u16,
            black_code: black_code as u16,
            solved_toe: s,
            inv_lut,
            fwd_lut,
        }))
    }

    /// Quantize `samples` in place, composing through an existing source
    /// `LinearizationTable` if one is present.
    pub fn apply_in_place(&self, samples: &mut [u16], src_table: Option<&[u16]>) {
        let last_fwd = self.fwd_lut.len() - 1;
        match src_table {
            Some(src) if !src.is_empty() => {
                let composed: Vec<u16> = src
                    .iter()
                    .map(|&lin| self.fwd_lut[usize::from(lin).min(last_fwd)])
                    .collect();
                let last_comp = composed.len() - 1;
                for v in samples.iter_mut() {
                    *v = composed[usize::from(*v).min(last_comp)];
                }
            }
            _ => {
                for v in samples.iter_mut() {
                    *v = self.fwd_lut[usize::from(*v).min(last_fwd)];
                }
            }
        }
    }

    /// Apply this plan to `rawimage` in place, updating `data`, `bps`, and
    /// `linearization_table` while keeping original linear calibration tags.
    pub fn apply_to_image(&self, rawimage: &mut RawImage) -> Result<()> {
        let src_table = rawimage.linearization_table.take();
        let RawImageData::Integer(ref mut samples) = rawimage.data else {
            rawimage.linearization_table = src_table;
            bail!("XLog quantization requires integer image data");
        };
        self.apply_in_place(samples, src_table.as_deref());
        rawimage.bps = usize::from(self.dst_bps);
        rawimage.linearization_table = Some(self.inv_lut.clone());
        Ok(())
    }
}

/// Endpoint-preserving uniform linear bit-depth reduction (`linearization = none`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearPlan {
    pub src_ceiling: u16,
    pub dst_bps: u8,
    pub dst_max: u16,
}

impl LinearPlan {
    pub fn build(src_ceiling: u16, dst_bps: u8) -> Result<Self> {
        ensure!(
            (8..=16).contains(&dst_bps),
            "target bit depth must be in 8..=16, got {dst_bps}"
        );
        ensure!(src_ceiling > 0, "source ceiling must be positive");
        let dst_max = ((1u32 << dst_bps) - 1) as u16;
        Ok(Self {
            src_ceiling,
            dst_bps,
            dst_max,
        })
    }

    /// Scale integer samples, `BlackLevel`, `BlackLevelDeltaH/V`, and
    /// `WhiteLevel` uniformly from `[0, src_ceiling]` to `[0, dst_max]`,
    /// composing through any source `LinearizationTable` first.
    pub fn apply_to_image(&self, rawimage: &mut RawImage) -> Result<()> {
        let src_table = rawimage.linearization_table.take();
        let RawImageData::Integer(ref mut samples) = rawimage.data else {
            rawimage.linearization_table = src_table;
            bail!("linear bit-depth scaling requires integer image data");
        };

        let d = u32::from(self.src_ceiling);
        let n = u32::from(self.dst_max);
        let scale_code = |v: u16| -> u16 {
            let clamped = u32::from(v).min(d);
            ((clamped * n + d / 2) / d) as u16
        };

        match src_table.as_deref() {
            Some(src) if !src.is_empty() => {
                let composed: Vec<u16> = src.iter().map(|&lin| scale_code(lin)).collect();
                let last = composed.len() - 1;
                for v in samples.iter_mut() {
                    *v = composed[usize::from(*v).min(last)];
                }
            }
            _ => {
                let lut: Vec<u16> = (0..=self.src_ceiling).map(scale_code).collect();
                let last = lut.len() - 1;
                for v in samples.iter_mut() {
                    *v = lut[usize::from(*v).min(last)];
                }
            }
        }

        // Scale calibration tags by the exact rational factor `dst_max / src_ceiling`.
        for level in &mut rawimage.blacklevel.levels {
            *level = scale_rational(*level, u64::from(n), u64::from(d));
        }
        for delta in rawimage
            .blacklevel
            .delta_h
            .iter_mut()
            .chain(&mut rawimage.blacklevel.delta_v)
        {
            *delta = scale_srational(*delta, i64::from(n), i64::from(d));
        }
        for white in &mut rawimage.whitelevel.0 {
            let scaled = (u64::from(*white) * u64::from(n) + u64::from(d) / 2) / u64::from(d);
            *white = scaled.min(u64::from(n)) as u32;
        }
        rawimage.bps = usize::from(self.dst_bps);
        Ok(())
    }
}

/// Extract the rounded `[black_min, black_max]` range and encoding ceiling `D`
/// from a decoded integer `RawImage`.
///
/// The encoding ceiling covers the maximum of:
/// - every declared `WhiteLevel`,
/// - the smallest power-of-two bit-depth range covering `WhiteLevel` (so
///   super-white pixels above a camera's declared `WhiteLevel`, e.g. `3900`
///   inside a 12-bit sensor, are never clipped, while a 12-bit sensor stored in
///   a 16-bit uncompressed container does not waste codes on `4096..=65535`),
/// - the maximum output of any existing `LinearizationTable`, and
/// - any actual decoded integer samples (when not a dummy metadata probe).
pub fn source_linear_bounds(rawimage: &RawImage) -> Result<(u16, u16, u16)> {
    let RawImageData::Integer(ref samples) = rawimage.data else {
        bail!("quantization requires integer image data");
    };
    ensure!(
        (1..=16).contains(&rawimage.bps),
        "unsupported integer bit depth {}",
        rawimage.bps
    );

    let max_white = rawimage.whitelevel.0.iter().copied().max().unwrap_or(0);
    let bps_max = (1u32 << rawimage.bps) - 1;
    let lut_max = rawimage
        .linearization_table
        .as_deref()
        .and_then(|t| t.iter().copied().max())
        .map(u32::from)
        .unwrap_or(0);
    // Smallest bit-depth ceiling `(1 << k) - 1` >= max_white (capped at container bps).
    let effective_max = if max_white > 0 {
        let bits = (32 - max_white.leading_zeros()).min(rawimage.bps as u32);
        (1u32 << bits) - 1
    } else {
        bps_max
    };
    let sample_max = if rawimage.linearization_table.is_none() {
        samples.iter().copied().max().map(u32::from).unwrap_or(0)
    } else {
        0
    };
    let ceiling_u32 = max_white.max(effective_max).max(lut_max).max(sample_max);
    ensure!(
        ceiling_u32 > 0 && ceiling_u32 <= u32::from(u16::MAX),
        "source linear ceiling {ceiling_u32} exceeds 16-bit integer range"
    );
    let ceiling = ceiling_u32 as u16;

    let (mut bmin, mut bmax) = (f64::INFINITY, f64::NEG_INFINITY);
    for level in &rawimage.blacklevel.levels {
        let v = f64::from(level.as_f32());
        ensure!(v.is_finite(), "non-finite BlackLevel in source image");
        bmin = bmin.min(v);
        bmax = bmax.max(v);
    }
    if !bmin.is_finite() {
        bmin = 0.0;
        bmax = 0.0;
    }
    let black_min = bmin.round().clamp(0.0, f64::from(ceiling)) as u16;
    let black_max = bmax.round().clamp(0.0, f64::from(ceiling)) as u16;

    Ok((black_min, black_max, ceiling))
}

/// Solve `s * ln(1 + 1/s) = target` on `(0, inf)` via bisection.
/// `g(s) = s * ln(1 + 1/s)` is strictly increasing from `0` to `1`.
fn solve_toe(target: f64) -> Result<f64> {
    ensure!(
        target.is_finite() && target > 0.0 && target < 1.0,
        "XLog target ratio must lie strictly in (0, 1), got {target}"
    );
    let mut lo = 1e-12_f64;
    let mut hi = 1e6_f64;
    // Widen upper bracket if target is very close to 1.
    while hi * (1.0 / hi).ln_1p() < target && hi < 1e15 {
        hi *= 10.0;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let g = mid * (1.0 / mid).ln_1p();
        if g < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let s = 0.5 * (lo + hi);
    ensure!(s.is_finite() && s > 0.0, "XLog toe solver diverged: {s}");
    Ok(s)
}

fn build_forward_lut(inv_lut: &[u16], src_ceiling: u16) -> Vec<u16> {
    let levels: Vec<f64> = inv_lut
        .windows(2)
        .map(|pair| 0.5 * (f64::from(pair[0]) + f64::from(pair[1])))
        .collect();
    (0..=src_ceiling)
        .map(|dn| levels.partition_point(|&lvl| lvl < f64::from(dn)) as u16)
        .collect()
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn scale_rational(r: Rational, num: u64, den: u64) -> Rational {
    if r.n == 0 || r.d == 0 {
        return r;
    }
    let n = u64::from(r.n) * num;
    let d = u64::from(r.d) * den;
    let g = gcd_u64(n, d);
    let (rn, rd) = (n / g, d / g);
    if rn <= u64::from(u32::MAX) && rd <= u64::from(u32::MAX) {
        Rational::new(rn as u32, rd as u32)
    } else {
        let val = (n as f64) / (d as f64);
        Rational::new(
            (val * 1024.0).round().clamp(0.0, u32::MAX as f64) as u32,
            1024,
        )
    }
}

fn scale_srational(r: SRational, num: i64, den: i64) -> SRational {
    if r.n == 0 || r.d == 0 {
        return r;
    }
    let n = i64::from(r.n) * num;
    let d = i64::from(r.d) * den;
    let g = gcd_u64(n.unsigned_abs(), d.unsigned_abs()) as i64;
    let (rn, rd) = (n / g, d / g);
    if (i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&rn)
        && (1..=i64::from(i32::MAX)).contains(&rd)
    {
        SRational::new(rn as i32, rd as i32)
    } else {
        let val = (n as f64) / (d as f64);
        SRational::new(
            (val * 1024.0)
                .round()
                .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32,
            1024,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xlog_standard_bit_depths_are_strictly_monotonic_and_exact_in_shadows() {
        for &(b, w, dst) in &[
            (256u16, 4095u16, 10u8),
            (1024, 16383, 12),
            (1024, 16383, 10),
            (4096, 65535, 14),
            (4096, 65535, 12),
            (4096, 65535, 10),
        ] {
            let plan = XLogPlan::build(b, b, w, dst)
                .unwrap()
                .expect("should require log");
            assert_eq!(plan.inv_lut.len(), 1 << dst);
            assert_eq!(plan.inv_lut[0], 0);
            assert_eq!(plan.inv_lut[plan.black_code as usize], b);
            assert_eq!(*plan.inv_lut.last().unwrap(), w);

            // Strictly increasing: zero duplicate entries anywhere.
            for pair in plan.inv_lut.windows(2) {
                assert!(pair[1] > pair[0], "{b}->{w}@{dst}: {:?}", pair);
            }

            // Every DN in [b - margin, b] round-trips bit-for-bit exactly.
            let start = b - plan.neg_margin;
            for dn in start..=b {
                let code = plan.fwd_lut[dn as usize];
                assert_eq!(
                    plan.inv_lut[code as usize], dn,
                    "shadow DN {dn} not exact for {b}->{w}@{dst}"
                );
            }
            // Endpoint exactness.
            assert_eq!(plan.inv_lut[plan.fwd_lut[0] as usize], 0);
            assert_eq!(plan.inv_lut[plan.fwd_lut[w as usize] as usize], w);
        }
    }

    #[test]
    fn xlog_edge_cases_small_black_zero_black_and_multichannel_black() {
        // B=0: no below-black codes at all.
        let p0 = XLogPlan::build(0, 0, 4095, 10).unwrap().unwrap();
        assert_eq!(p0.neg_margin, 0);
        assert_eq!(p0.coarse_codes, 0);
        assert_eq!(p0.black_code, 0);
        assert_eq!(p0.inv_lut[0], 0);
        assert_eq!(p0.inv_lut[1023], 4095);

        // B=33 with margin=32 => floor_span=1 => coarse_codes=1 (no duplicates!).
        let p33 = XLogPlan::build(33, 33, 4095, 10).unwrap().unwrap();
        assert_eq!(p33.coarse_codes, 1);
        for pair in p33.inv_lut.windows(2) {
            assert!(pair[1] > pair[0]);
        }

        // Multi-channel black [254, 258]: entire inter-black span is 1:1 exact.
        let pm = XLogPlan::build(254, 258, 4095, 10).unwrap().unwrap();
        for dn in (254 - pm.neg_margin)..=258 {
            assert_eq!(pm.inv_lut[pm.fwd_lut[dn as usize] as usize], dn);
        }

        // 12-bit into 12-bit needs no log compression.
        assert!(XLogPlan::build(256, 256, 4095, 12).unwrap().is_none());
    }

    #[test]
    fn xlog_composes_with_existing_source_lut() {
        let plan = XLogPlan::build(256, 256, 4095, 10).unwrap().unwrap();
        // Synthetic 8-bit source LUT spanning 0..=4095 (like Sigma fp 8-bit DNG).
        let src_lut: Vec<u16> = (0..256u32)
            .map(|i| ((i * 4095 + 127) / 255) as u16)
            .collect();
        let mut samples: Vec<u16> = (0..256u16).collect();
        plan.apply_in_place(&mut samples, Some(&src_lut));
        for (idx, &code) in samples.iter().enumerate() {
            let orig_lin = src_lut[idx];
            let expected = plan.fwd_lut[orig_lin as usize];
            assert_eq!(code, expected);
        }
    }

    #[test]
    fn linear_plan_scales_samples_and_calibration_consistently() {
        use rawler::{
            CFA,
            decoders::Camera,
            pixarray::PixU16,
            rawimage::{BlackLevel, CFAConfig, RawPhotometricInterpretation, WhiteLevel},
        };
        let mut cam = Camera::new();
        cam.cfa = CFA::new("RGGB");
        let mut img = RawImage::new(
            cam.clone(),
            PixU16::new_with(vec![0, 256, 2048, 4095], 2, 2),
            1,
            [1.0; 4],
            RawPhotometricInterpretation::Cfa(CFAConfig::new_from_camera(&cam)),
            Some(BlackLevel::new(&[256u32, 256, 256, 256], 2, 2, 1)),
            Some(WhiteLevel::new(vec![4095])),
            false,
        );
        img.bps = 12;
        let plan = LinearPlan::build(4095, 10).unwrap();
        plan.apply_to_image(&mut img).unwrap();
        assert_eq!(img.bps, 10);
        assert_eq!(img.whitelevel.0, vec![1023]);
        assert!(img.linearization_table.is_none());
        let RawImageData::Integer(pix) = &img.data else {
            panic!("integer");
        };
        assert_eq!(pix, &[0, 64, 512, 1023]);
        let bl = img.blacklevel.levels[0].as_f32();
        assert!((bl - (256.0 * 1023.0 / 4095.0)).abs() < 1e-4, "bl={bl}");
    }
}
