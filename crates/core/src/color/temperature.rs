//! Robertson (1968) isotemperature data. Wyszecki & Stiles, table 1(3.11).
//! Data cross-checked against Colour (BSD-3-Clause); see THIRD_PARTY.md.
use anyhow::{Result, ensure};
const LINES: [[f64; 4]; 31] = [
    [0., 0.18006, 0.26352, -0.24341],
    [10., 0.18066, 0.26589, -0.25479],
    [20., 0.18133, 0.26846, -0.26876],
    [30., 0.18208, 0.27119, -0.28539],
    [40., 0.18293, 0.27407, -0.30470],
    [50., 0.18388, 0.27709, -0.32675],
    [60., 0.18494, 0.28021, -0.35156],
    [70., 0.18611, 0.28342, -0.37915],
    [80., 0.18740, 0.28668, -0.40955],
    [90., 0.18880, 0.28997, -0.44278],
    [100., 0.19032, 0.29326, -0.47888],
    [125., 0.19462, 0.30141, -0.58204],
    [150., 0.19962, 0.30921, -0.70471],
    [175., 0.20525, 0.31647, -0.84901],
    [200., 0.21142, 0.32312, -1.0182],
    [225., 0.21807, 0.32909, -1.2168],
    [250., 0.22511, 0.33439, -1.4512],
    [275., 0.23247, 0.33904, -1.7298],
    [300., 0.24010, 0.34308, -2.0637],
    [325., 0.24792, 0.34655, -2.4681],
    [350., 0.25591, 0.34951, -2.9641],
    [375., 0.26400, 0.35200, -3.5814],
    [400., 0.27218, 0.35407, -4.3633],
    [425., 0.28039, 0.35577, -5.3762],
    [450., 0.28863, 0.35714, -6.7262],
    [475., 0.29685, 0.35823, -8.5955],
    [500., 0.30505, 0.35907, -11.324],
    [525., 0.31320, 0.35968, -15.628],
    [550., 0.32129, 0.36011, -23.325],
    [575., 0.32931, 0.36038, -40.770],
    [600., 0.33724, 0.36051, -116.45],
];
pub fn uv([x, y]: [f64; 2]) -> [f64; 2] {
    let d = -2. * x + 12. * y + 3.;
    [4. * x / d, 6. * y / d]
}
fn direction(s: f64) -> [f64; 2] {
    let length = (1. + s * s).sqrt();
    [1. / length, s / length]
}
pub fn white(kelvin: f64, tint: f64) -> Result<[f64; 2]> {
    ensure!(
        (2000.0..=50000.0).contains(&kelvin) && tint.is_finite(),
        "temperature must be 2000–50000 K and tint finite"
    );
    let r = 1e6 / kelvin;
    let pair = LINES
        .windows(2)
        .find(|p| r >= p[0][0] && r <= p[1][0])
        .expect("bounded temperature");
    let f = (r - pair[0][0]) / (pair[1][0] - pair[0][0]);
    let a = direction(pair[0][3]);
    let b = direction(pair[1][3]);
    let d = [a[0] * (1. - f) + b[0] * f, a[1] * (1. - f) + b[1] * f];
    let length = d[0].hypot(d[1]);
    let u = pair[0][1] * (1. - f) + pair[1][1] * f - tint * d[0] / length;
    let v = pair[0][2] * (1. - f) + pair[1][2] * f - tint * d[1] / length;
    let denom = 2. * u - 8. * v + 4.;
    let xy = [3. * u / denom, 2. * v / denom];
    ensure!(
        xy[0] > 0. && xy[1] > 0. && xy[0] + xy[1] < 1.,
        "tint places white outside physical chromaticity range"
    );
    Ok(xy)
}
pub fn cct(xy: [f64; 2]) -> Result<f64> {
    let [u, v] = uv(xy);
    ensure!(
        u.is_finite() && v.is_finite(),
        "invalid temperature chromaticity"
    );
    let mut previous = 0.;
    for (index, line) in LINES.iter().enumerate().skip(1) {
        let d = direction(line[3]);
        let distance = -(u - line[1]) * d[1] + (v - line[2]) * d[0];
        if distance <= 0. || index == 30 {
            let next = -distance.min(0.);
            let f = if index == 1 {
                0.
            } else {
                next / (previous + next)
            };
            let r = LINES[index - 1][0] * f + line[0] * (1. - f);
            ensure!(
                r > 0. && r.is_finite(),
                "could not determine color temperature"
            );
            return Ok(1e6 / r);
        }
        previous = distance;
    }
    unreachable!()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_robertson_reference() {
        let v = uv(white(6500., 0.008333333).unwrap());
        assert!((v[0] - 0.193741375998230).abs() < 1e-7);
        assert!((v[1] - 0.315221043940594).abs() < 1e-7);
    }
    #[test]
    fn temperature_and_tint_roundtrip() {
        for k in [2000., 2856., 5000., 6500., 50000.] {
            for tint in [-0.01, 0., 0.01] {
                assert!((cct(white(k, tint).unwrap()).unwrap() / k - 1.).abs() < 0.0005);
            }
        }
        let a = uv(white(6500., 0.).unwrap());
        let b = uv(white(6500., 0.01).unwrap());
        assert!(b[1] > a[1] && b[0] < a[0]);
        assert!(white(1999., 0.).is_err());
    }
}
