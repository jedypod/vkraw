//! Output log curves against mucolor, the Python reference they were ported from.
//! Regenerate the data with tests/reference/generate_log_curves.py.
use vkraw_core::color::curve::Curve;
#[test]
fn log_curves_match_mucolor() {
    let data = include_str!("data/log-curves.csv");
    let mut rows = 0;
    for line in data.lines().skip(1) {
        let [name, x, code]: [&str; 3] = line
            .split(',')
            .collect::<Vec<_>>()
            .try_into()
            .expect("three columns");
        let curve = Curve::parse(name).unwrap();
        let (x, code): (f64, f64) = (x.parse().unwrap(), code.parse().unwrap());
        let y = curve.encode(x);
        assert!(
            (y - code).abs() <= 1e-12 * code.abs().max(1.),
            "{name} at {x}: {y} vs {code}"
        );
        rows += 1;
    }
    assert_eq!(rows, Curve::ALL.len() * 31);
}
