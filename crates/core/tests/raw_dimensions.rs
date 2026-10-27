//! Optional real-camera audit. Synthetic metadata regressions run in the library
//! suite; camera samples are deliberately kept outside Git.
use std::path::Path;
use vkraw_core::{image::OrientOptions, raw};

/// Decoded in sensor orientation, as probes report it.
fn decode(path: &Path) -> anyhow::Result<raw::Decoded> {
    raw::decode(
        path,
        raw::Normalize::Yes,
        OrientOptions {
            ignore_metadata: true,
        },
    )
}

#[test]
fn camera_dataset_probes_match_decoded_sensor_dimensions() {
    let Some(root) = std::env::var_os("VKRAW_RAW_DATASET") else {
        eprintln!("Set VKRAW_RAW_DATASET to audit CR3/CR2/NEF/ARW/DNG/RAF sensor probes");
        return;
    };
    let (mut checked, mut rejected) = (0, 0);
    for entry in std::fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path();
        if !path.is_file()
            || !path.extension().is_some_and(|extension| {
                ["cr3", "cr2", "nef", "arw", "dng", "raf"]
                    .iter()
                    .any(|format| extension.eq_ignore_ascii_case(format))
            })
        {
            continue;
        }
        let probed = match raw::probe(&path) {
            // Sensors the loader rejects (X-Trans RAF) must be rejected by
            // both, before admission and at decode.
            Err(_)
                if path
                    .extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("raf")) =>
            {
                assert!(decode(&path).is_err(), "{}", path.display());
                rejected += 1;
                continue;
            }
            probed => probed.unwrap_or_else(|error| panic!("{}: {error:#}", path.display())),
        };
        // A probed file may still fail decode validation (e.g. nonfinite
        // samples); record it and keep auditing the rest.
        let decoded = match decode(&path) {
            Ok(decoded) => decoded,
            Err(error) => {
                eprintln!("rejected {}: {error:#}", path.display());
                rejected += 1;
                continue;
            }
        };
        assert_eq!(probed, Some(decoded.size()), "{}", path.display());
        checked += 1;
    }
    assert!(checked > 0, "dataset contains no camera files to audit");
    eprintln!("{checked} camera probes match decoded sensor dimensions; {rejected} rejected");
}

#[test]
fn raf_dataset_cfa_probes_match_decoded_patterns() {
    let Some(root) = std::env::var_os("VKRAW_RAW_DATASET") else {
        eprintln!("Set VKRAW_RAW_DATASET to audit RAF sensor kind probes");
        return;
    };
    let mut checked = 0;
    for entry in std::fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path();
        if !path.is_file()
            || !path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("raf"))
        {
            continue;
        }
        let probed = raw::probe_frame(&path)
            .unwrap_or_else(|error| panic!("{}: {error:#}", path.display()))
            .cfa;
        let decoded =
            raw::load(&path).unwrap_or_else(|error| panic!("{}: {error:#}", path.display()));
        assert_eq!(probed, decoded.mosaic.pattern.kind(), "{}", path.display());
        checked += 1;
    }
    if checked == 0 {
        eprintln!("dataset contains no RAF files to audit");
    } else {
        eprintln!("{checked} RAF sensor kind probes match decoded patterns");
    }
}
