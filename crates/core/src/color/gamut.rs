use super::matrix::*;
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::path::Path;
#[derive(Debug, Clone)]
pub struct Gamut {
    pub name: String,
    pub white_point: [f64; 2],
    pub primaries: Option<[[f64; 2]; 3]>,
    pub rgb_to_xyz: Matrix,
    pub xyz: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Custom {
    name: String,
    white_point: [f64; 2],
    primaries: Option<[[f64; 2]; 3]>,
    rgb_to_xyz: Option<[f64; 9]>,
}
impl Gamut {
    pub const BUILTIN_NAMES: &'static [&'static str] =
        &["egamut2", "acescg", "rec2020", "awg3", "awg4", "xyz-d65"];
    pub fn from_primaries(
        name: &str,
        white_point: [f64; 2],
        primaries: [[f64; 2]; 3],
    ) -> Result<Self> {
        let cols = primaries.map(xyz);
        let cols = [
            cols[0]
                .as_ref()
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .to_owned(),
            cols[1]
                .as_ref()
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .to_owned(),
            cols[2]
                .as_ref()
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .to_owned(),
        ];
        let p = std::array::from_fn(|i| std::array::from_fn(|j| cols[j][i]));
        let scale = vector(inverse(p)?, xyz(white_point)?);
        Ok(Self {
            name: name.into(),
            white_point,
            primaries: Some(primaries),
            rgb_to_xyz: multiply(p, diagonal(scale)),
            xyz: false,
        })
    }
    pub fn builtin(name: &str) -> Result<Self> {
        let (white, p) = match name {
            "egamut2" => (D65, [[0.83, 0.31], [0.15, 0.95], [0.065, -0.0805]]),
            "acescg" => (
                [0.32168, 0.33767],
                [[0.713, 0.293], [0.165, 0.830], [0.128, 0.044]],
            ),
            "rec2020" => (D65, [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]]),
            "awg3" => (D65, [[0.684, 0.313], [0.221, 0.848], [0.0861, -0.1020]]),
            "awg4" => (D65, [[0.7347, 0.2653], [0.1424, 0.8576], [0.0991, -0.0308]]),
            "xyz-d65" => {
                return Ok(Self {
                    name: name.into(),
                    white_point: D65,
                    primaries: None,
                    rgb_to_xyz: IDENTITY,
                    xyz: true,
                });
            }
            _ => bail!("unknown gamut: {name}"),
        };
        Self::from_primaries(name, white, p)
    }
    pub fn load(path: &Path) -> Result<Self> {
        let c: Custom =
            toml::from_str(&std::fs::read_to_string(path)?).context("invalid custom gamut TOML")?;
        ensure!(!c.name.trim().is_empty(), "custom gamut needs a name");
        ensure!(
            c.white_point[0] > 0.
                && c.white_point[1] > 0.
                && c.white_point.iter().sum::<f64>() < 1.,
            "invalid white point"
        );
        match (c.primaries, c.rgb_to_xyz) {
            (Some(p), None) => Self::from_primaries(&c.name, c.white_point, p),
            (None, Some(m)) => {
                let m = std::array::from_fn(|i| std::array::from_fn(|j| m[3 * i + j]));
                inverse(m)?;
                let white = vector(m, [1.; 3]);
                let expected = xyz(c.white_point)?;
                ensure!(
                    white
                        .into_iter()
                        .zip(expected)
                        .all(|(a, b)| (a - b).abs() < 1e-4),
                    "matrix must map RGB white to declared XYZ white with Y=1"
                );
                let chromaticities: Option<Vec<_>> = (0..3)
                    .map(|j| {
                        let sum = (0..3).map(|i| m[i][j]).sum::<f64>();
                        (sum.abs() > 1e-12).then_some([m[0][j] / sum, m[1][j] / sum])
                    })
                    .collect();
                Ok(Self {
                    name: c.name,
                    white_point: c.white_point,
                    primaries: chromaticities.map(|v| v.try_into().expect("three primaries")),
                    rgb_to_xyz: m,
                    xyz: false,
                })
            }
            _ => bail!("specify exactly one of primaries or row-major rgb_to_xyz"),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn published_matrices_and_neutrals() {
        let rec = Gamut::builtin("rec2020").unwrap();
        assert!((rec.rgb_to_xyz[0][0] - 0.6369580483).abs() < 1e-9);
        for name in ["acescg", "egamut2", "rec2020", "awg3", "awg4"] {
            let g = Gamut::builtin(name).unwrap();
            for (a, b) in vector(g.rgb_to_xyz, [1.; 3])
                .into_iter()
                .zip(xyz(g.white_point).unwrap())
            {
                assert!((a - b).abs() < 1e-12);
            }
        }
    }
}
