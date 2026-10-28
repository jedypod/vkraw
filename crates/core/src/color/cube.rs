//! 3D `.cube` LUTs (Adobe/Resolve format) with tetrahedral interpolation.
//!
//! Ported from Jed Smith's proresenc. Only 3D tables are read; 1D tables and unknown
//! keywords are rejected rather than ignored.
use anyhow::{Context, Result, bail, ensure};
use std::path::Path;

/// A 3D LUT: `n`³ RGB entries, red varying fastest, over the input domain
/// `min..=max` per channel.
pub struct Cube {
    n: usize,
    min: [f32; 3],
    scale: [f32; 3],
    table: Vec<[f32; 3]>,
}

impl Cube {
    pub fn read(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("parsing {}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let (mut n, mut min, mut max, mut table) = (0, [0.0; 3], [1.0; 3], Vec::new());
        for (number, line) in text.lines().enumerate() {
            let triple = |words: &[&str]| -> Result<[f32; 3]> {
                let v: Vec<f32> = words.iter().map(|w| w.parse()).collect::<Result<_, _>>()?;
                // f32 parsing accepts inf and NaN, and values past f32::MAX become inf.
                ensure!(v.iter().all(|x| x.is_finite()), "values must be finite");
                v.try_into()
                    .map_err(|_| anyhow::anyhow!("expected 3 values"))
            };
            let words: Vec<&str> = line.split_whitespace().collect();
            let line = || format!("line {}: {line:?}", number + 1);
            match words.as_slice() {
                [] => {}
                [w, ..] if w.starts_with('#') => {}
                ["TITLE", ..] => {}
                ["LUT_3D_SIZE", size] => n = size.parse().with_context(line)?,
                ["DOMAIN_MIN", v @ ..] => min = triple(v).with_context(line)?,
                ["DOMAIN_MAX", v @ ..] => max = triple(v).with_context(line)?,
                ["LUT_1D_SIZE", ..] => bail!("1D LUTs are not supported"),
                v => table.push(triple(v).with_context(line)?),
            }
        }
        ensure!((2..=256).contains(&n), "LUT_3D_SIZE must be 2..=256");
        ensure!(
            table.len() == n * n * n,
            "expected {} entries, found {}",
            n * n * n,
            table.len()
        );
        ensure!(
            (0..3).all(|c| max[c] > min[c]),
            "DOMAIN_MAX must exceed DOMAIN_MIN"
        );
        let scale = std::array::from_fn(|c| (n - 1) as f32 / (max[c] - min[c]));
        Ok(Self {
            n,
            min,
            scale,
            table,
        })
    }

    /// Entries per axis.
    pub fn size(&self) -> usize {
        self.n
    }
    /// The input domain per channel: (DOMAIN_MIN, DOMAIN_MAX).
    pub fn domain(&self) -> ([f32; 3], [f32; 3]) {
        let max = std::array::from_fn(|c| self.min[c] + (self.n - 1) as f32 / self.scale[c]);
        (self.min, max)
    }
    /// Table steps per input unit, (size − 1) / (max − min), as the lookup uses it.
    pub fn scale(&self) -> [f32; 3] {
        self.scale
    }
    /// `size()`³ RGB entries, red varying fastest.
    pub fn table(&self) -> &[[f32; 3]] {
        &self.table
    }

    /// Look up `rgb`, clamped to the domain. Tetrahedral interpolation
    /// walks from the cell's origin along the axes in order of decreasing
    /// fraction; equivalently, each of the cell's 8 corners is weighted by
    /// a min/max of the fractions, which is zero for the 4 corners off the
    /// walk. Weighting all 8 needs no branches, which on grain and noise
    /// mispredict often (choosing among the six tetrahedra by branching, as
    /// OpenColorIO's Lut3DOpCPU does, was 8% slower on a real plate).
    #[inline(always)]
    pub fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        let n = self.n;
        let stride = [1, n, n * n];
        let (mut index, mut f) = (0, [0f32; 3]);
        for c in 0..3 {
            let x = ((rgb[c] - self.min[c]) * self.scale[c])
                .max(0.0)
                .min((n - 1) as f32);
            let i = (x as u32).min(n as u32 - 2);
            index += i as usize * stride[c];
            f[c] = x - i as f32;
        }
        let ([r, g, b], [sr, sg, sb]) = (f, stride);
        let w = |x: f32| x.max(0.0);
        let corners = [
            (0, 1.0 - r.max(g).max(b)),
            (sr, w(r - g.max(b))),
            (sg, w(g - r.max(b))),
            (sb, w(b - r.max(g))),
            (sg + sb, w(g.min(b) - r)),
            (sr + sb, w(r.min(b) - g)),
            (sr + sg, w(r.min(g) - b)),
            (sr + sg + sb, r.min(g).min(b)),
        ];
        let cell = &self.table[index..=index + sr + sg + sb];
        let mut out = [0f32; 3];
        for (offset, weight) in corners {
            let v = cell[offset];
            for c in 0..3 {
                out[c] += weight * v[c];
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A cube file of size `n` sampling `f` over 0..=1.
    fn cube(n: usize, f: impl Fn([f32; 3]) -> [f32; 3]) -> String {
        let mut s = format!("# test\nTITLE \"t\"\nLUT_3D_SIZE {n}\n");
        for i in 0..n * n * n {
            let rgb = [i % n, i / n % n, i / (n * n)].map(|v| v as f32 / (n - 1) as f32);
            let [r, g, b] = f(rgb);
            s += &format!("{r} {g} {b}\n");
        }
        s
    }
    #[test]
    fn affine_functions_are_exact() {
        let f = |[r, g, b]: [f32; 3]| [g, b * 0.5 + 0.25, 1.0 - r];
        let lut = Cube::parse(&cube(5, f)).unwrap();
        for rgb in [
            [0.0, 0.0, 0.0],
            [0.13, 0.71, 0.42],
            [0.9, 0.2, 0.55],
            [1.0; 3],
        ] {
            let (a, b) = (lut.apply(rgb), f(rgb));
            assert!((0..3).all(|c| (a[c] - b[c]).abs() < 1e-6), "{rgb:?} {a:?}");
        }
        // Outside the domain clamps to the edge.
        assert_eq!(lut.apply([2.0, -1.0, 0.0]), f([1.0, 0.0, 0.0]));
    }
    #[test]
    fn interpolation_is_tetrahedral() {
        // r*g on a 2-cube: trilinear gives 0.125 at (0.5, 0.25, 0); the
        // tetrahedron through (0,0,0), (1,0,0), (1,1,0) gives 0.25.
        let lut = Cube::parse(&cube(2, |[r, g, _]| [r * g; 3])).unwrap();
        assert_eq!(lut.apply([0.5, 0.25, 0.0])[0], 0.25);
    }
    #[test]
    fn matches_walk_in_every_tetrahedron() {
        let f = |[r, g, b]: [f32; 3]| [r * g + b * b, (r + 2.0 * b).sin(), g * g * r];
        let lut = Cube::parse(&cube(4, f)).unwrap();
        // The definition: from the cell origin, step along the axes in
        // order of decreasing fraction.
        let walk = |rgb: [f32; 3]| {
            let x = rgb.map(|v| v * 3.0);
            let i = x.map(|v| (v as usize).min(2));
            let frac: [f32; 3] = std::array::from_fn(|c| x[c] - i[c] as f32);
            let mut axes = [0, 1, 2];
            axes.sort_by(|&a, &b| frac[b].total_cmp(&frac[a]));
            let mut corner = i;
            let at = |p: [usize; 3]| f(p.map(|v| v as f32 / 3.0));
            let mut out = at(corner);
            for a in axes {
                let prev = at(corner);
                corner[a] += 1;
                let next = at(corner);
                for c in 0..3 {
                    out[c] += frac[a] * (next[c] - prev[c]);
                }
            }
            out
        };
        let fractions = [0.0, 0.1, 0.4, 0.4, 0.9];
        for &r in &fractions {
            for &g in &fractions {
                for &b in &fractions {
                    let rgb = [r, g, b].map(|v| (1.0 + v) / 3.0);
                    let (a, e) = (lut.apply(rgb), walk(rgb));
                    assert!((0..3).all(|c| (a[c] - e[c]).abs() < 1e-5), "{rgb:?}");
                }
            }
        }
    }
    #[test]
    fn domain_and_errors() {
        let text = "DOMAIN_MIN -1 -1 -1\nDOMAIN_MAX 1 1 1\n".to_owned() + &cube(2, |v| v);
        let lut = Cube::parse(&text).unwrap();
        assert_eq!(lut.apply([0.0; 3]), [0.5; 3]);
        assert!(Cube::parse("LUT_3D_SIZE 2\n0 0 0\n").is_err());
        assert!(Cube::parse("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n").is_err());
        assert!(Cube::parse(&cube(2, |v| v).replace("1 1 1", "1 x 1")).is_err());
        assert!(Cube::parse(&format!("LUT_3D_INPUT_RANGE 0 1\n{}", cube(2, |v| v))).is_err());
        let error = format!(
            "{:#}",
            Cube::parse(&cube(2, |v| v).replace("1 1 1", "1 x 1"))
                .err()
                .unwrap()
        );
        assert!(error.contains("line 11"), "{error}");
        for bad in ["inf", "-inf", "NaN", "1e39"] {
            let entry = Cube::parse(&cube(2, |v| v).replace("1 1 1", &format!("1 {bad} 1")));
            let error = format!("{:#}", entry.err().unwrap());
            assert!(
                error.contains("line 11") && error.contains("finite"),
                "{error}"
            );
            let domain = format!("DOMAIN_MAX 1 {bad} 1\n{}", cube(2, |v| v));
            assert!(Cube::parse(&domain).is_err(), "{bad}");
        }
    }
    #[test]
    fn accessors_describe_the_table() {
        let text = "DOMAIN_MIN -1 0 0\nDOMAIN_MAX 1 2 4\n".to_owned() + &cube(3, |v| v);
        let lut = Cube::parse(&text).unwrap();
        assert_eq!(lut.size(), 3);
        assert_eq!(lut.domain(), ([-1., 0., 0.], [1., 2., 4.]));
        assert_eq!(lut.table().len(), 27);
        assert_eq!(lut.table()[1], [0.5, 0., 0.]);
    }
}
