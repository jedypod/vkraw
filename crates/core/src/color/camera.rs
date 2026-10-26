//! DNG chapter 6: reciprocal-temperature interpolation and reference camera RGB.
use super::{gamut::Gamut, matrix::*, temperature};
use crate::raw::CameraMetadata;
use anyhow::{Context, Result, ensure};

#[derive(Debug, Clone, Default)]
pub enum WhiteBalance {
    #[default]
    AsShot,
    None,
    Gains([f64; 3]),
    Temperature {
        kelvin: f64,
        tint: f64,
    },
}
#[derive(Clone)]
struct Calibration {
    temperature: f64,
    color: Matrix,
    calibration: Matrix,
    forward: Option<Matrix>,
}
pub struct CameraProfile {
    calibrations: Vec<Calibration>,
    analog: [f64; 3],
}
fn matrix(tags: &std::collections::BTreeMap<u16, Vec<f64>>, tag: u16) -> Result<Option<Matrix>> {
    let Some(v) = tags.get(&tag) else {
        return Ok(None);
    };
    ensure!(
        v.len() == 9 && v.iter().all(|v| v.is_finite()),
        "invalid DNG matrix tag {tag}"
    );
    Ok(Some(std::array::from_fn(|i| {
        std::array::from_fn(|j| v[3 * i + j])
    })))
}
fn illuminant(code: u16) -> Result<f64> {
    Ok(match code {
        1 | 4 | 9 | 20 => 5500.,
        2 | 14 => 4000.,
        3 | 17 => 2856.,
        10 | 21 => 6500.,
        11 | 22 => 7500.,
        12 => 6430.,
        13 => 4600.,
        15 => 3520.,
        18 => 4874.,
        19 => 6774.,
        23 => 5000.,
        24 => 3200.,
        _ => anyhow::bail!("unsupported DNG calibration illuminant {code}"),
    })
}
impl CameraProfile {
    pub fn from_metadata(meta: &CameraMetadata) -> Result<Self> {
        let mut calibrations = Vec::new();
        for i in 0..2u16 {
            if let Some(color) = matrix(&meta.tags, 50721 + i)? {
                inverse(color)?;
                let code = meta
                    .tags
                    .get(&(50778 + i))
                    .and_then(|v| v.first())
                    .copied()
                    .unwrap_or(21.) as u16;
                let calibration = if meta.camera_signature == meta.profile_signature {
                    matrix(&meta.tags, 50723 + i)?.unwrap_or(IDENTITY)
                } else {
                    IDENTITY
                };
                inverse(calibration)?;
                let forward = matrix(&meta.tags, 50964 + i)?;
                if let Some(m) = forward {
                    inverse(m)?;
                    let white = vector(m, [1.; 3]);
                    let expected = xyz(D50)?;
                    ensure!(
                        white
                            .into_iter()
                            .zip(expected)
                            .all(|(a, b)| (a - b).abs() < 0.01),
                        "DNG forward matrix does not map neutral to D50"
                    );
                }
                calibrations.push(Calibration {
                    temperature: illuminant(code)?,
                    color,
                    calibration,
                    forward,
                });
            }
        }
        ensure!(
            !calibrations.is_empty(),
            "camera has no supported color calibration"
        );
        calibrations.sort_by(|a, b| a.temperature.total_cmp(&b.temperature));
        let analog = if let Some(v) = meta.tags.get(&50727) {
            ensure!(v.len() == 3, "invalid AnalogBalance");
            [v[0], v[1], v[2]]
        } else {
            [1.; 3]
        };
        ensure!(
            analog.iter().all(|v| v.is_finite() && *v > 0.),
            "invalid analog balance"
        );
        Ok(Self {
            calibrations,
            analog,
        })
    }
    fn interpolated(&self, kelvin: f64) -> Calibration {
        let a = &self.calibrations[0];
        let b = self.calibrations.last().unwrap();
        let weight = if a.temperature == b.temperature {
            0.
        } else {
            ((1. / kelvin - 1. / a.temperature) / (1. / b.temperature - 1. / a.temperature))
                .clamp(0., 1.)
        };
        let blend = |a: Matrix, b: Matrix| {
            std::array::from_fn(|i| {
                std::array::from_fn(|j| a[i][j] * (1. - weight) + b[i][j] * weight)
            })
        };
        Calibration {
            temperature: kelvin,
            color: blend(a.color, b.color),
            calibration: blend(a.calibration, b.calibration),
            forward: match (a.forward, b.forward) {
                (Some(a), Some(b)) => Some(blend(a, b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                _ => None,
            },
        }
    }
    fn xyz_to_camera(&self, kelvin: f64) -> Matrix {
        let c = self.interpolated(kelvin);
        multiply(diagonal(self.analog), multiply(c.calibration, c.color))
    }
    pub fn gains_for_white(&self, white: [f64; 2]) -> Result<[f64; 3]> {
        let neutral = vector(self.xyz_to_camera(temperature::cct(white)?), xyz(white)?);
        ensure!(
            neutral.iter().all(|v| v.is_finite() && *v > 0.),
            "white point produces nonpositive camera response"
        );
        normalize_gains(neutral.map(|v| 1. / v))
    }
    fn white_for_gains(&self, gains: [f64; 3]) -> Result<[f64; 2]> {
        let neutral = gains.map(|v| 1. / v);
        let mut white = D65;
        for _ in 0..100 {
            let next = xy(vector(
                inverse(self.xyz_to_camera(temperature::cct(white)?))?,
                neutral,
            ))?;
            if (next[0] - white[0]).abs() + (next[1] - white[1]).abs() < 1e-10 {
                return Ok(next);
            }
            white = [(white[0] + next[0]) * 0.5, (white[1] + next[1]) * 0.5];
        }
        anyhow::bail!("DNG neutral-to-white iteration did not converge")
    }
    pub fn camera_to_xyz_d50(&self, gains: [f64; 3], white: [f64; 2]) -> Result<Matrix> {
        let c = self.interpolated(temperature::cct(white)?);
        let actual_to_reference = inverse(multiply(diagonal(self.analog), c.calibration))?;
        let unbalance = diagonal(gains.map(|v| 1. / v));
        if let Some(forward) = c.forward {
            let neutral = vector(actual_to_reference, gains.map(|v| 1. / v));
            ensure!(
                neutral.iter().all(|v| v.is_finite() && *v > 0.),
                "invalid reference neutral"
            );
            Ok(multiply(
                forward,
                multiply(
                    diagonal(neutral.map(|v| 1. / v)),
                    multiply(actual_to_reference, unbalance),
                ),
            ))
        } else {
            let m = multiply(
                inverse(multiply(
                    diagonal(self.analog),
                    multiply(c.calibration, c.color),
                ))?,
                unbalance,
            );
            let white_xyz = vector(m, [1.; 3]);
            ensure!(white_xyz[1] > 0., "invalid camera white luminance");
            Ok(
                multiply(bradford(xy(white_xyz)?, D50)?, m)
                    .map(|row| row.map(|v| v / white_xyz[1])),
            )
        }
    }
}
pub fn normalize_gains(g: [f64; 3]) -> Result<[f64; 3]> {
    ensure!(
        g.iter().all(|v| v.is_finite() && *v > 0.),
        "RGB gains must be finite and positive"
    );
    let g = g.map(|v| v / g[1]);
    ensure!(
        g.iter().all(|v| v.is_finite() && *v <= f32::MAX as f64),
        "RGB gains overflow"
    );
    Ok(g)
}
/// Resolve once per frame. Native export needs no color profile unless Kelvin is
/// requested; it still receives the selected white balance.
pub struct ColorTransform {
    pub gains: [f32; 3],
    pub camera_to_output: Matrix,
    pub camera_gamut: Option<Gamut>,
}
pub fn compile(
    meta: &CameraMetadata,
    wb: &WhiteBalance,
    gamut: Option<&Gamut>,
) -> Result<([f32; 3], Matrix)> {
    let result = compile_with_camera(meta, wb, gamut)?;
    Ok((result.gains, result.camera_to_output))
}
pub fn compile_with_camera(
    meta: &CameraMetadata,
    wb: &WhiteBalance,
    gamut: Option<&Gamut>,
) -> Result<ColorTransform> {
    let shot_xy = matches!(wb, WhiteBalance::AsShot)
        && !meta.tags.contains_key(&50728)
        && meta.tags.contains_key(&50729);
    // A white chromaticity (temperature, AsShotWhiteXY) needs the profile
    // for its gains; returns the white, the profile and the gains.
    let for_white = |white: [f64; 2]| -> Result<_> {
        let profile = CameraProfile::from_metadata(meta)?;
        let gains = profile.gains_for_white(white)?;
        Ok((Some(white), Some(profile), gains))
    };
    let (requested, profile, gains) = match wb {
        WhiteBalance::Temperature { kelvin, tint } => {
            for_white(temperature::white(*kelvin, *tint)?)?
        }
        WhiteBalance::AsShot if shot_xy => {
            let v = &meta.tags[&50729];
            ensure!(v.len() == 2, "invalid AsShotWhiteXY");
            for_white([v[0], v[1]])?
        }
        WhiteBalance::AsShot => {
            let gains = if let Some(n) = meta.tags.get(&50728) {
                ensure!(n.len() == 3, "invalid AsShotNeutral");
                normalize_gains([1. / n[0], 1. / n[1], 1. / n[2]])?
            } else {
                normalize_gains(meta.as_shot_gains.context(
                    "missing as-shot white balance; select --white-balance none or explicit gains",
                )?)?
            };
            (None, None, gains)
        }
        WhiteBalance::None => (None, None, [1.; 3]),
        WhiteBalance::Gains(g) => (None, None, normalize_gains(*g)?),
    };
    // A requested gamut needs the profile too.
    let profile = match profile {
        None if gamut.is_some() => Some(CameraProfile::from_metadata(meta)?),
        profile => profile,
    };
    // Native output remains available when a camera has no usable calibration.
    // A requested conversion requires calibration and propagates its errors.
    let native_profile = match profile {
        Some(p) => Some(p),
        None => CameraProfile::from_metadata(meta).ok(),
    };
    let camera_gamut = native_profile
        .as_ref()
        .map(|p| -> Result<Gamut> {
            let white = match requested {
                Some(w) => w,
                None => p.white_for_gains(gains)?,
            };
            Gamut::from_matrix("native", p.camera_to_xyz_d50(gains, white)?)
        })
        .transpose();
    let camera_gamut = if gamut.is_some() {
        camera_gamut?
    } else {
        camera_gamut.ok().flatten()
    };
    let m = if let Some(gamut) = gamut {
        let native = camera_gamut
            .as_ref()
            .context("camera has no supported color calibration")?;
        multiply(
            inverse(gamut.rgb_to_xyz)?,
            multiply(bradford(D50, gamut.white_point)?, native.rgb_to_xyz),
        )
    } else {
        IDENTITY
    };
    Ok(ColorTransform {
        gains: gains.map(|v| v as f32),
        camera_to_output: m,
        camera_gamut,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn meta() -> CameraMetadata {
        let mut m = CameraMetadata {
            as_shot_gains: Some([2., 1., 1.5]),
            ..Default::default()
        };
        m.tags
            .insert(50721, vec![1., 0., 0., 0., 1., 0., 0., 0., 1.]);
        m.tags.insert(50778, vec![21.]);
        m
    }
    #[test]
    fn calibration_signatures_and_analog() {
        let mut m = meta();
        m.tags
            .insert(50723, vec![2., 0., 0., 0., 1., 0., 0., 0., 0.5]);
        m.tags.insert(50727, vec![1.5, 1., 2.]);
        m.camera_signature = "a".into();
        m.profile_signature = "b".into();
        let p = CameraProfile::from_metadata(&m).unwrap();
        assert_eq!(p.xyz_to_camera(6500.), diagonal([1.5, 1., 2.]));
        m.profile_signature = "a".into();
        assert_eq!(
            CameraProfile::from_metadata(&m)
                .unwrap()
                .xyz_to_camera(6500.),
            diagonal([3., 1., 1.])
        );
    }
    #[test]
    fn forward_reference_and_fallback_neutral() {
        let mut m = meta();
        m.tags.insert(
            50964,
            vec![
                0.5,
                0.3,
                0.1642119944211994,
                0.2,
                0.7,
                0.1,
                0.1,
                0.2,
                0.5251882845188288,
            ],
        );
        for forward in [true, false] {
            if !forward {
                m.tags.remove(&50964);
            }
            let p = CameraProfile::from_metadata(&m).unwrap();
            let g = [2., 1., 1.5];
            let white = p.white_for_gains(g).unwrap();
            let out = vector(p.camera_to_xyz_d50(g, white).unwrap(), [1.; 3]);
            for (a, b) in out.into_iter().zip(xyz(D50).unwrap()) {
                assert!((a - b).abs() < 1e-9);
            }
        }
    }
    #[test]
    fn reciprocal_interpolation() {
        let mut m = meta();
        m.tags
            .insert(50722, vec![2., 0., 0., 0., 2., 0., 0., 0., 2.]);
        m.tags.insert(50778, vec![17.]);
        m.tags.insert(50779, vec![21.]);
        let p = CameraProfile::from_metadata(&m).unwrap();
        let k = 2. / (1. / 2856. + 1. / 6500.);
        assert_eq!(p.interpolated(k).color, diagonal([1.5; 3]));
    }
}
