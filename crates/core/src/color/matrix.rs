use anyhow::{Result, ensure};
pub type Matrix = [[f64; 3]; 3];
pub const IDENTITY: Matrix = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
pub const D50: [f64; 2] = [0.34567, 0.35850];
pub const D65: [f64; 2] = [0.3127, 0.3290];
pub fn vector(m: Matrix, v: [f64; 3]) -> [f64; 3] {
    m.map(|row| row.into_iter().zip(v).map(|(a, b)| a * b).sum())
}
pub fn multiply(a: Matrix, b: Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}
pub fn diagonal(v: [f64; 3]) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { v[i] } else { 0. }))
}
pub fn inverse(m: Matrix) -> Result<Matrix> {
    ensure!(
        m.iter().flatten().all(|v| v.is_finite()),
        "nonfinite matrix"
    );
    let [[a, b, c], [d, e, f], [g, h, i]] = m;
    let adj = [
        [e * i - f * h, c * h - b * i, b * f - c * e],
        [f * g - d * i, a * i - c * g, c * d - a * f],
        [d * h - e * g, b * g - a * h, a * e - b * d],
    ];
    let det = a * adj[0][0] + b * adj[1][0] + c * adj[2][0];
    ensure!(
        det.is_finite() && det.abs() > 1e-12,
        "singular color matrix"
    );
    Ok(adj.map(|row| row.map(|v| v / det)))
}
pub fn xyz(xy: [f64; 2]) -> Result<[f64; 3]> {
    let [x, y] = xy;
    ensure!(
        x.is_finite() && y.is_finite() && y.abs() > 1e-12,
        "invalid chromaticity"
    );
    Ok([x / y, 1., (1. - x - y) / y])
}
pub fn xy(v: [f64; 3]) -> Result<[f64; 2]> {
    let sum = v.iter().sum::<f64>();
    ensure!(sum > 0. && sum.is_finite(), "invalid white XYZ");
    Ok([v[0] / sum, v[1] / sum])
}
pub fn bradford(from: [f64; 2], to: [f64; 2]) -> Result<Matrix> {
    const B: Matrix = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    let a = vector(B, xyz(from)?);
    let b = vector(B, xyz(to)?);
    ensure!(
        a.iter().all(|x| x.abs() > 1e-12),
        "degenerate adaptation white"
    );
    Ok(multiply(
        inverse(B)?,
        multiply(diagonal(std::array::from_fn(|i| b[i] / a[i])), B),
    ))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bradford_white_and_inverse() {
        let m = bradford(D65, D50).unwrap();
        for (a, b) in vector(m, xyz(D65).unwrap())
            .into_iter()
            .zip(xyz(D50).unwrap())
        {
            assert!((a - b).abs() < 1e-12);
        }
        let unit = multiply(m, inverse(m).unwrap());
        for (a, b) in unit
            .into_iter()
            .flatten()
            .zip(IDENTITY.into_iter().flatten())
        {
            assert!((a - b).abs() < 1e-12);
        }
        assert!(inverse([[0.; 3]; 3]).is_err());
    }
}
