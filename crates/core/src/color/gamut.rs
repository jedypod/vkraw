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
    pub const BUILTIN_NAMES: &'static [&'static str] = &[
        "egamut2",
        "acescg",
        "rec2020",
        "awg3",
        "awg4",
        "dwg",
        "xyz-d65",
        "ap0",
        "egamut",
        "sgamut3",
        "sgamut3cine",
        "rwg",
        "cgamut",
        "vgamut",
        "dgamut",
        "bmdwg5",
    ];
    /// Presentation name of a built-in gamut, or its identifier.
    pub fn builtin_label(name: &str) -> &str {
        match name {
            "egamut2" => "FilmLight E-Gamut 2",
            "acescg" => "ACEScg (AP1)",
            "rec2020" => "Rec.2020",
            "awg3" => "ARRI Wide Gamut 3",
            "awg4" => "ARRI Wide Gamut 4",
            "dwg" => "DaVinci Wide Gamut",
            "xyz-d65" => "CIE XYZ (D65), stored in RGB",
            "ap0" => "ACES 2065-1 (AP0)",
            "egamut" => "FilmLight E-Gamut",
            "sgamut3" => "Sony S-Gamut3",
            "sgamut3cine" => "Sony S-Gamut3.Cine",
            "rwg" => "RED Wide Gamut RGB",
            "cgamut" => "Canon Cinema Gamut",
            "vgamut" => "Panasonic V-Gamut",
            "dgamut" => "DJI D-Gamut",
            "bmdwg5" => "Blackmagic Wide Gamut (Gen 5)",
            other => other,
        }
    }
    /// A built-in name, eight xy values, or nine row-major RGB-to-XYZ values.
    pub fn parse(spec: &str) -> Result<Self> {
        let spec = spec.trim();
        if Self::BUILTIN_NAMES.contains(&spec) {
            return Self::builtin(spec);
        }
        let values: Vec<f64> = spec
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .map(str::parse)
            .collect::<std::result::Result<_, _>>()
            .context(
                "gamut must be a built-in name, 8 xy values, or 9 row-major RGB-to-XYZ values",
            )?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite gamut value"
        );
        match values.as_slice() {
            &[rx, ry, gx, gy, bx, by, wx, wy] => {
                Self::from_primaries("custom", [wx, wy], [[rx, ry], [gx, gy], [bx, by]])
            }
            values if values.len() == 9 => {
                let matrix = std::array::from_fn(|i| std::array::from_fn(|j| values[3 * i + j]));
                let gamut = Self::from_matrix("custom", matrix)?;
                ensure!(
                    (vector(matrix, [1.; 3])[1] - 1.).abs() < 1e-4,
                    "matrix must map RGB white to XYZ with Y=1"
                );
                Ok(gamut)
            }
            _ => bail!(
                "custom gamut requires 8 xy values (rx ry gx gy bx by wx wy) or 9 row-major RGB-to-XYZ values"
            ),
        }
    }
    /// Extract primaries from columns and white from the sum of columns.
    /// Imaginary primaries and negative primary scales are valid for camera RGB.
    pub fn from_matrix(name: &str, matrix: Matrix) -> Result<Self> {
        inverse(matrix)?;
        let white_point = xy(vector(matrix, [1.; 3]))?;
        validate_white(white_point)?;
        let primaries: Option<Vec<_>> = (0..3)
            .map(|j| {
                let sum = (0..3).map(|i| matrix[i][j]).sum::<f64>();
                (sum.abs() > 1e-12).then_some([matrix[0][j] / sum, matrix[1][j] / sum])
            })
            .collect();
        Ok(Self {
            name: name.into(),
            white_point,
            primaries: primaries.map(|v| v.try_into().expect("three primaries")),
            rgb_to_xyz: matrix,
            xyz: false,
        })
    }
    pub fn chromaticities(&self) -> Option<[f64; 8]> {
        self.primaries.map(|[r, g, b]| {
            [
                r[0],
                r[1],
                g[0],
                g[1],
                b[0],
                b[1],
                self.white_point[0],
                self.white_point[1],
            ]
        })
    }
    pub fn from_primaries(
        name: &str,
        white_point: [f64; 2],
        primaries: [[f64; 2]; 3],
    ) -> Result<Self> {
        validate_white(white_point)?;
        let [r, g, b] = primaries;
        let cols = [xyz(r)?, xyz(g)?, xyz(b)?];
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
            // Blackmagic Design, DaVinci Wide Gamut / Intermediate specification.
            "dwg" => (D65, [[0.8000, 0.3130], [0.1682, 0.9877], [0.0790, -0.1155]]),
            // Primaries below follow mucolor and the vendor documents it cites.
            "ap0" => (
                [0.32168, 0.33767],
                [[0.7347, 0.2653], [0.0, 1.0], [0.0001, -0.077]],
            ),
            "egamut" => (D65, [[0.8, 0.3177], [0.18, 0.9], [0.065, -0.0805]]),
            "sgamut3" => (D65, [[0.73, 0.28], [0.14, 0.855], [0.1, -0.05]]),
            "sgamut3cine" => (D65, [[0.766, 0.275], [0.225, 0.8], [0.089, -0.087]]),
            "rwg" => (
                D65,
                [
                    [0.780308, 0.304253],
                    [0.121595, 1.493994],
                    [0.095612, -0.084589],
                ],
            ),
            // Canon's D55 daylight IDT gamut.
            "cgamut" => (D65, [[0.74, 0.27], [0.17, 1.14], [0.08, -0.1]]),
            "vgamut" => (D65, [[0.73, 0.28], [0.165, 0.84], [0.1, -0.03]]),
            "dgamut" => (D65, [[0.71, 0.31], [0.21, 0.88], [0.09, -0.08]]),
            // Blackmagic Generation 5 Color Science: its white is not exactly D65.
            "bmdwg5" => (
                [0.3127170, 0.3290312],
                [
                    [0.7177215, 0.3171181],
                    [0.228041, 0.861569],
                    [0.1005841, -0.0820452],
                ],
            ),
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
        validate_white(c.white_point)?;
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
                Self::from_matrix(&c.name, m)
            }
            _ => bail!("specify exactly one of primaries or row-major rgb_to_xyz"),
        }
    }
}
fn validate_white(white: [f64; 2]) -> Result<()> {
    ensure!(
        white.iter().all(|v| v.is_finite())
            && white[0] > 0.
            && white[1] > 0.
            && white.iter().sum::<f64>() < 1.,
        "invalid white point"
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn numeric_gamuts_match_primaries_and_recover_matrix_chromaticities() {
        let values = "0.64 0.33 0.3 0.6 0.15 0.06 0.3127 0.329";
        let p = Gamut::parse(values).unwrap();
        let commas = Gamut::parse(&values.replace(' ', ",")).unwrap();
        assert_eq!(p.rgb_to_xyz, commas.rgb_to_xyz);
        assert!((p.rgb_to_xyz[0][0] - 0.4123907993).abs() < 1e-9);
        let matrix = p
            .rgb_to_xyz
            .iter()
            .flatten()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let m = Gamut::parse(&matrix).unwrap();
        for (a, b) in m
            .chromaticities()
            .unwrap()
            .into_iter()
            .zip(p.chromaticities().unwrap())
        {
            assert!((a - b).abs() < 1e-12);
        }
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("gamut.toml");
        let common = "name = 'Rec.709'\nwhite_point = [0.3127, 0.329]\n";
        let primaries = "primaries = [[0.64, 0.33], [0.3, 0.6], [0.15, 0.06]]\n";
        let matrix = format!("rgb_to_xyz = [{matrix}]\n");
        for definition in [format!("{common}{primaries}"), format!("{common}{matrix}")] {
            std::fs::write(&file, definition).unwrap();
            let loaded = Gamut::load(&file).unwrap();
            assert_eq!(loaded.name, "Rec.709");
            for (a, b) in loaded
                .chromaticities()
                .unwrap()
                .into_iter()
                .zip(p.chromaticities().unwrap())
            {
                assert!((a - b).abs() < 1e-12);
            }
        }
        for definition in [
            common.to_owned(),
            format!("{common}{primaries}{matrix}"),
            format!("{}{matrix}", common.replace("0.3127", "0.34")),
            format!("{common}{primaries}unsupported = true\n"),
        ] {
            std::fs::write(&file, definition).unwrap();
            assert!(Gamut::load(&file).is_err());
        }
        for spec in [
            "unknown",
            "1 2 3",
            "NaN 1 1 1 1 1 1 1",
            "1 1 1 1 1 1 1 1 1",
            "0.64 0.33 0.3 0.6 0.15 0.06 0.7 0.7",
            "2 0 0 0 2 0 0 0 2",
        ] {
            assert!(Gamut::parse(spec).is_err(), "{spec}");
        }
    }
    #[test]
    fn published_matrices_and_neutrals() {
        let rec = Gamut::builtin("rec2020").unwrap();
        assert!((rec.rgb_to_xyz[0][0] - 0.6369580483).abs() < 1e-9);
        for name in Gamut::BUILTIN_NAMES
            .iter()
            .filter(|&&name| name != "xyz-d65")
        {
            let g = Gamut::builtin(name).unwrap();
            for (a, b) in vector(g.rgb_to_xyz, [1.; 3])
                .into_iter()
                .zip(xyz(g.white_point).unwrap())
            {
                assert!((a - b).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn davinci_wide_gamut_matches_blackmagic_published_matrix() {
        // Independent coefficients printed in Blackmagic's information note:
        // https://documents.blackmagicdesign.com/InformationNotes/DaVinci_Resolve_17_Wide_Gamut_Intermediate.pdf
        let expected = [
            [0.70062239, 0.14877482, 0.10105872],
            [0.27411851, 0.87363190, -0.14775041],
            [-0.09896291, -0.13789533, 1.32591599],
        ];
        let gamut = Gamut::parse("dwg").unwrap();
        assert_eq!(gamut.white_point, D65);
        for (a, b) in gamut
            .rgb_to_xyz
            .iter()
            .flatten()
            .zip(expected.iter().flatten())
        {
            assert!((a - b).abs() < 1e-8, "computed {a}, published {b}");
        }
        let inverse_expected = [
            [1.51667204, -0.28147805, -0.14696363],
            [-0.46491710, 1.25142378, 0.17488461],
            [0.06484905, 0.10913934, 0.76141462],
        ];
        for (a, b) in inverse(gamut.rgb_to_xyz)
            .unwrap()
            .iter()
            .flatten()
            .zip(inverse_expected.iter().flatten())
        {
            assert!((a - b).abs() < 1e-8, "computed {a}, published {b}");
        }
    }
}
