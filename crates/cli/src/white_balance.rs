//! CLI syntax for camera white balance, explicit gains and temperature.
use anyhow::{Context, Result, bail, ensure};
use vkdemosaic_core::color::{
    camera::{WhiteBalance, normalize_gains},
    temperature,
};

pub fn parse(spec: &str) -> Result<WhiteBalance> {
    let spec = spec.trim();
    match spec {
        "camera" => return Ok(WhiteBalance::AsShot),
        "none" => return Ok(WhiteBalance::None),
        _ => {}
    }
    ensure!(
        !spec.split(',').any(|part| part.trim().is_empty()),
        "white balance contains an empty value"
    );
    let values: Vec<_> = spec
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|v| !v.is_empty())
        .collect();
    match values.as_slice() {
        [value] => {
            let kelvin: f64 = value
                .strip_suffix(['k', 'K']).unwrap_or(value)
                .parse()
                .context("white balance must be camera, none, three RGB gains, or a Kelvin number (e.g. 5600k)")?;
            ensure!(
                kelvin.is_finite() && (2000.0..=50000.0).contains(&kelvin),
                "white-balance temperature must be 2000–50000 K"
            );
            Ok(WhiteBalance::Temperature { kelvin, tint: 0. })
        }
        [r, g, b] => {
            let gains = [r, g, b].map(|v| v.parse::<f64>());
            let [r, g, b] = gains;
            let gains = [r?, g?, b?];
            ensure!(
                gains.iter().all(|v| v.is_finite() && *v > 0.),
                "white-balance gains must be finite and positive"
            );
            normalize_gains(gains)?;
            Ok(WhiteBalance::Gains(gains))
        }
        _ => bail!("white balance requires one Kelvin number or exactly three RGB gains"),
    }
}

pub fn with_tint(white_balance: WhiteBalance, tint: f64) -> Result<WhiteBalance> {
    ensure!(tint.is_finite(), "--tint must be finite");
    if let WhiteBalance::Temperature { kelvin, .. } = white_balance {
        temperature::white(kelvin, tint)?;
        Ok(WhiteBalance::Temperature { kelvin, tint })
    } else {
        ensure!(
            tint == 0.,
            "--tint requires a Kelvin white balance, e.g. -w 5600k -t 0.005"
        );
        Ok(white_balance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_none_and_both_gain_forms_resolve() {
        assert!(matches!(parse("camera").unwrap(), WhiteBalance::AsShot));
        assert!(matches!(parse("none").unwrap(), WhiteBalance::None));
        for spec in ["2 1 1.5", "2,1,1.5", " 2, 1, 1.5 ", "4 2 3"] {
            let WhiteBalance::Gains(gains) = parse(spec).unwrap() else {
                panic!("expected gains for {spec}")
            };
            assert_eq!(normalize_gains(gains).unwrap(), [2., 1., 1.5]);
        }
    }

    #[test]
    fn a_single_number_always_means_kelvin() {
        for spec in ["5600", "5600.0", "5600k", "5600.0K", "5.6e3"] {
            let WhiteBalance::Temperature { kelvin, tint } = parse(spec).unwrap() else {
                panic!("expected temperature for {spec}")
            };
            assert_eq!((kelvin, tint), (5600., 0.));
        }
        for spec in ["2000", "50000K"] {
            assert!(parse(spec).is_ok());
        }
        for spec in [
            "as-shot",
            "gains",
            "kelvin",
            "1",
            "1999k",
            "50001",
            "-5600",
            "NaN",
            "inf",
            "5600kk",
            "5600 k",
            "",
            "2 1",
            "2 1 1 1",
            "2,,1",
            "2,1,",
            "0 1 1",
            "2 -1 1",
            "2 NaN 1",
            "2 inf 1",
            "1e300 1 1",
            "1 1e-300 1",
        ] {
            assert!(parse(spec).is_err(), "accepted {spec}");
        }
    }

    #[test]
    fn tint_only_adjusts_temperature_and_rejects_nonfinite_values() {
        for tint in [-0.005, 0., 0.005] {
            let WhiteBalance::Temperature {
                kelvin,
                tint: resolved,
            } = with_tint(parse("5600k").unwrap(), tint).unwrap()
            else {
                panic!("expected temperature")
            };
            assert_eq!((kelvin, resolved), (5600., tint));
        }
        for spec in ["camera", "none", "2 1 1"] {
            assert!(with_tint(parse(spec).unwrap(), 0.).is_ok());
            assert!(with_tint(parse(spec).unwrap(), 0.005).is_err());
        }
        for spec in ["camera", "5600k"] {
            for tint in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(with_tint(parse(spec).unwrap(), tint).is_err());
            }
        }
        assert!(with_tint(parse("5600k").unwrap(), 100.).is_err());
    }
}
