//! Optional real-camera audit. Synthetic metadata regressions run in the library
//! suite; camera samples are deliberately kept outside Git.
use vkdemosaic_core::raw;

#[test]
fn camera_dataset_probes_match_decoded_sensor_dimensions() {
    let Some(root) = std::env::var_os("VKDEMOSAIC_RAW_DATASET") else {
        eprintln!("Set VKDEMOSAIC_RAW_DATASET to audit CR3/CR2/NEF/ARW/DNG sensor probes");
        return;
    };
    let mut checked = 0;
    for entry in std::fs::read_dir(root).unwrap() {
        let path = entry.unwrap().path();
        if !path.is_file()
            || !path.extension().is_some_and(|extension| {
                ["cr3", "cr2", "nef", "arw", "dng"]
                    .iter()
                    .any(|format| extension.eq_ignore_ascii_case(format))
            })
        {
            continue;
        }
        let probed =
            raw::probe(&path).unwrap_or_else(|error| panic!("{}: {error:#}", path.display()));
        let decoded =
            raw::load(&path).unwrap_or_else(|error| panic!("{}: {error:#}", path.display()));
        assert_eq!(probed, Some(decoded.mosaic.size()), "{}", path.display());
        checked += 1;
    }
    assert!(checked > 0, "dataset contains no camera files to audit");
    eprintln!("{checked} camera probes match decoded sensor dimensions");
}
