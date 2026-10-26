//! Execute the actual binary: no external camera dataset is needed.
#[path = "../../../tests/support/dng.rs"]
mod dng;
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};
fn run(args: &[&std::ffi::OsStr]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_vkraw"))
        .args(args)
        .output()
        .unwrap()
}
fn raw(root: &Path, name: &str) {
    let path = root.join(name);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, dng::fixture()).unwrap();
}
#[test]
fn memory_constrained_ri_batch_tiles_and_matches_the_full_frame_exr() {
    let root = tempfile::tempdir().unwrap();
    let input = root.path().join("frame.DNG");
    fs::write(&input, dng::fixture_with_size(201, 199)).unwrap();
    let baseline = root.path().join("full.exr");
    let tiled = root.path().join("tiled.exr");
    for (output, budget) in [(&baseline, "4GiB"), (&tiled, "16MiB")] {
        let result = run(&[
            input.as_os_str(),
            "-o".as_ref(),
            output.as_os_str(),
            "--backend".as_ref(),
            "cpu".as_ref(),
            "--algorithm".as_ref(),
            "ri".as_ref(),
            "--memory-limit".as_ref(),
            budget.as_ref(),
            "--compression".as_ref(),
            "piz".as_ref(),
            "--sample-type".as_ref(),
            "float".as_ref(),
            "--demosaic-transfer".as_ref(),
            "linear".as_ref(),
            "--white-balance".as_ref(),
            "none".as_ref(),
            "--highlight".as_ref(),
            "off".as_ref(),
            "--threads".as_ref(),
            "2".as_ref(),
        ]);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let log = String::from_utf8_lossy(&result.stderr);
        assert!(!log.contains("tiling:"), "{log}");
    }
    let read = |path: &Path| {
        exr::prelude::read_first_rgba_layer_from_file(
            path,
            |size, _| (size.width(), vec![[0f32; 4]; size.width() * size.height()]),
            |pixels, position, rgb: (f32, f32, f32, f32)| {
                pixels.1[position.y() * pixels.0 + position.x()] = [rgb.0, rgb.1, rgb.2, rgb.3]
            },
        )
        .unwrap()
        .layer_data
        .channel_data
        .pixels
        .1
    };
    for (a, b) in read(&baseline).iter().zip(read(&tiled)) {
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() < 1e-5);
        }
    }
    let impossible = run(&[
        input.as_os_str(),
        "-o".as_ref(),
        root.path().join("impossible.exr").as_os_str(),
        "--backend".as_ref(),
        "cpu".as_ref(),
        "--algorithm".as_ref(),
        "ri".as_ref(),
        "--memory-limit".as_ref(),
        "1MiB".as_ref(),
    ]);
    assert!(!impossible.status.success());
    assert!(!root.path().join("impossible.exr").exists());
}
#[test]
fn default_invocation_converts_a_recursive_tree_to_readable_half_exr() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("2026");
    raw(&root, "sept/frame.DnG");
    raw(&root, "oct/frame.DNG");
    let out = d.path().join("renders");
    let result = run(&[
        root.as_os_str(),
        "-o".as_ref(),
        out.as_os_str(),
        "--backend".as_ref(),
        "cpu".as_ref(),
        "--compression".as_ref(),
        "piz".as_ref(),
    ]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    for relative in ["2026/sept/frame.exr", "2026/oct/frame.exr"] {
        let image = exr::prelude::read_first_rgba_layer_from_file(
            out.join(relative),
            |resolution, _| vec![[0f32; 4]; resolution.width() * resolution.height()],
            |pixels, position, rgba: (f32, f32, f32, f32)| {
                pixels[position.y() * 4 + position.x()] = [rgba.0, rgba.1, rgba.2, rgba.3];
            },
        )
        .unwrap();
        assert_eq!(
            (
                image.layer_data.size.width(),
                image.layer_data.size.height()
            ),
            (4, 4)
        );
        assert!(
            image
                .layer_data
                .channel_data
                .pixels
                .iter()
                .all(|p| p.iter().all(|v| v.is_finite()))
        );
    }
    let again = run(&[
        root.as_os_str(),
        "-o".as_ref(),
        out.as_os_str(),
        "--backend".as_ref(),
        "cpu".as_ref(),
    ]);
    assert!(again.status.success());
    assert!(String::from_utf8_lossy(&again.stderr).contains("2 skipped"));
}
#[test]
fn quoted_glob_and_single_filename_outputs_work_without_subcommands() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("2026");
    raw(&root, "sept/frame.DNG");
    let pattern = root.join("**/*.DNG");
    let out = d.path().join("renders");
    let result = run(&[
        pattern.as_os_str(),
        "--output".as_ref(),
        out.as_os_str(),
        "--backend".as_ref(),
        "cpu".as_ref(),
    ]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(out.join("2026/sept/frame.exr").is_file());
    let filename = d.path().join("named/custom.output");
    let source = root.join("sept/frame.DNG");
    let result = run(&[
        source.as_os_str(),
        "-o".as_ref(),
        filename.as_os_str(),
        "--backend".as_ref(),
        "cpu".as_ref(),
    ]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(&fs::read(filename).unwrap()[..4], &[0x76, 0x2f, 0x31, 0x01]);
}
#[test]
fn no_inputs_show_help_and_removed_options_fail() {
    let help = run(&[]);
    assert!(String::from_utf8_lossy(&help.stderr).contains("Usage:"));
    let only_options = run(&["--threads".as_ref(), "2".as_ref()]);
    assert!(only_options.status.success());
    assert!(String::from_utf8_lossy(&only_options.stdout).contains("--compression"));
    for option in [
        "--glob",
        "--out-dir",
        "--files-from",
        "--gpu-precision",
        "--crop-active-area",
        "--max-inflight",
        "--raw-bayer",
        "--bayer",
        "--skip-existing",
        "--keep-existing",
        "--gains",
        "--kelvin",
        "--gamut-file",
        "--fail-fast",
    ] {
        assert!(!run(&[option.as_ref(), "raw".as_ref()]).status.success());
    }
}

#[test]
fn prefixless_globs_keep_relative_subdirectories_without_a_root_name() {
    let d = tempfile::tempdir().unwrap();
    raw(d.path(), "frame1.DNG");
    raw(d.path(), "nested/frame2.DNG");
    let result = Command::new(env!("CARGO_BIN_EXE_vkraw"))
        .current_dir(d.path())
        .args(["**/*.DNG", "-o", "renders", "--backend", "cpu"])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(d.path().join("renders/frame1.exr").is_file());
    assert!(d.path().join("renders/nested/frame2.exr").is_file());
}

#[test]
fn bayer_defaults_to_half_and_accepts_an_explicit_float_override() {
    let d = tempfile::tempdir().unwrap();
    raw(d.path(), "frame.DNG");
    for precision in ["half", "float"] {
        let output = d.path().join(format!("normalized-{precision}.exr"));
        let source = d.path().join("frame.DNG");
        let mut args: Vec<&std::ffi::OsStr> = vec!["--cfa=2".as_ref()];
        args.extend([
            source.as_os_str(),
            "-o".as_ref(),
            output.as_os_str(),
            "--backend".as_ref(),
            "gpu".as_ref(),
        ]);
        if precision == "float" {
            args.push("--sample-type".as_ref());
            args.push("float".as_ref());
        }
        let result = run(&args);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let log = String::from_utf8_lossy(&result.stderr);
        assert!(log.contains("4 in flight") && log.contains("demosaic: 0.000ms"));
        assert!(!log.contains("Vulkan adapter"));
        let decoded = exr::prelude::read_first_flat_layer_from_file(output).unwrap();
        assert_eq!(decoded.layer_data.channel_data.list.len(), 3);
        assert!(match &decoded.layer_data.channel_data.list[0].sample_data {
            exr::prelude::FlatSamples::F16(_) => precision == "half",
            exr::prelude::FlatSamples::F32(_) => precision == "float",
            _ => false,
        });
        let attributes = &decoded.layer_data.attributes.other;
        assert_eq!(
            attributes[&exr::prelude::Text::from("vkraw/white-balance")],
            exr::meta::attribute::AttributeValue::Text(exr::prelude::Text::from("bypass"))
        );
    }
    let source = d.path().join("frame.DNG");
    let output = d.path().join("balanced.exr");
    let result = run(&[
        "--cfa=3".as_ref(),
        "-w".as_ref(),
        "2 1 1.5".as_ref(),
        source.as_os_str(),
        "-o".as_ref(),
        output.as_os_str(),
    ]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let decoded = exr::prelude::read_first_flat_layer_from_file(output).unwrap();
    let attributes = &decoded.layer_data.attributes.other;
    assert_eq!(
        attributes[&exr::prelude::Text::from("vkraw/white-balance")],
        exr::meta::attribute::AttributeValue::Text(exr::prelude::Text::from(
            "Gains([2.0, 1.0, 1.5])"
        ))
    );
}

#[test]
fn every_algorithm_converts_a_dng_and_records_its_name() {
    let d = tempfile::tempdir().unwrap();
    raw(d.path(), "frame.DNG");
    let source = d.path().join("frame.DNG");
    for algorithm in ["dwi", "gdwi", "mlri", "ri"] {
        let output = d.path().join(format!("{algorithm}.exr"));
        let result = run(&[
            source.as_os_str(),
            "-o".as_ref(),
            output.as_os_str(),
            "--algorithm".as_ref(),
            algorithm.as_ref(),
            "--backend".as_ref(),
            "cpu".as_ref(),
            "--compression".as_ref(),
            "piz".as_ref(),
        ]);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let image = exr::prelude::read_first_flat_layer_from_file(output).unwrap();
        assert_eq!(image.layer_data.channel_data.list.len(), 3);
        assert!(format!("{:?}", image.layer_data.attributes).contains(algorithm));
        for channel in &image.layer_data.channel_data.list {
            assert!(channel.sample_data.values_as_f32().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn numeric_gamuts_and_all_crop_modes_reach_the_saved_exr() {
    let d = tempfile::tempdir().unwrap();
    let source = d.path().join("crop.DNG");
    fs::write(&source, dng::fixture_with_crop(9, 7, [1, 1], [6, 4])).unwrap();
    for (index, (spec, crop, expected)) in [
        (vec!["0.64 0.33 0.3 0.6 0.15 0.06 0.3127 0.329"], "none", (7,9)),
        (vec!["0.64,0.33,0.3,0.6,0.15,0.06,0.3127,0.329"], "active", (6,8)),
        (vec!["0.64","0.33","0.3","0.6","0.15","0.06","0.3127","0.329"], "default", (4,6)),
        (vec!["0.4123907993 0.3575843394 0.1804807884 0.2126390059 0.7151686788 0.0721923154 0.0193308187 0.1191947798 0.9505321522"], "active", (6,8)),
    ].into_iter().enumerate() {
        let output = d.path().join(format!("custom-{index}.exr"));
        let mut args = vec![source.as_os_str(), "--backend".as_ref(), "cpu".as_ref(), "-o".as_ref(), output.as_os_str(), "--crop".as_ref(), crop.as_ref(), "--gamut".as_ref()];
        args.extend(spec.iter().map(std::ffi::OsStr::new));
        let result = run(&args);
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        let image = exr::prelude::read_first_flat_layer_from_file(output).unwrap();
        assert_eq!((image.layer_data.size.width(), image.layer_data.size.height()), expected);
        assert!(image.attributes.chromaticities.is_some());
        let text = format!("{:?}", image.layer_data.attributes);
        assert!(text.contains("output-gamut_primaries") && text.contains("camera-gamut_primaries"));
    }
}

#[test]
fn individual_file_mode_skips_by_default_and_overwrites_with_short_option() {
    let d = tempfile::tempdir().unwrap();
    raw(d.path(), "frame.DNG");
    let source = d.path().join("frame.DNG");
    let output = d.path().join("frame.exr");
    fs::write(&output, b"existing").unwrap();
    let common = [
        source.as_os_str(),
        "-o".as_ref(),
        output.as_os_str(),
        "--backend".as_ref(),
        "cpu".as_ref(),
    ];
    let skipped = run(&common);
    assert!(
        skipped.status.success(),
        "{}",
        String::from_utf8_lossy(&skipped.stderr)
    );
    assert_eq!(fs::read(&output).unwrap(), b"existing");
    assert!(String::from_utf8_lossy(&skipped.stderr).contains("1 skipped"));
    let mut args = common.to_vec();
    args.push("-O".as_ref());
    let overwritten = run(&args);
    assert!(
        overwritten.status.success(),
        "{}",
        String::from_utf8_lossy(&overwritten.stderr)
    );
    exr::prelude::read_first_flat_layer_from_file(&output).unwrap();
    let log = String::from_utf8_lossy(&overwritten.stderr);
    assert!(
        log.contains(".exr\n\tdecode: ")
            && log.contains(" | demosaic: ")
            && log.contains(" | color: ")
            && log.contains(" | encode: ")
            && log.contains(" | total: ")
    );
}

#[cfg(unix)]
#[test]
fn atomic_exr_creation_respects_umask_for_new_and_overwritten_files() {
    use std::os::unix::fs::PermissionsExt;
    let d = tempfile::tempdir().unwrap();
    raw(d.path(), "frame.DNG");
    let source = d.path().join("frame.DNG");
    for (mask, expected) in [("022", 0o644), ("027", 0o640)] {
        let output = d.path().join(format!("{mask}.exr"));
        for overwrite in [false, true] {
            let mut command = Command::new("sh");
            command
                .arg("-c")
                .arg(format!("umask {mask}\nexec \"$@\""))
                .arg("vkraw")
                .arg(env!("CARGO_BIN_EXE_vkraw"))
                .arg(&source)
                .arg("-o")
                .arg(&output)
                .args(["--backend", "cpu", "--compression", "piz"]);
            if overwrite {
                command.arg("--overwrite");
            }
            let result = command.output().unwrap();
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            assert_eq!(
                fs::metadata(&output).unwrap().permissions().mode() & 0o777,
                expected
            );
        }
    }
}

#[test]
fn algorithms_guide_documents_every_registered_algorithm() {
    let guide =
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/ALGORITHMS.md"))
            .unwrap();
    for algorithm in vkraw_core::algorithms::REGISTRY {
        assert!(
            guide.contains(&format!("## {} —", algorithm.name())),
            "missing {}",
            algorithm.name()
        );
    }
}

#[test]
fn compression_defaults_to_zips_for_rgb_and_bayer_with_explicit_overrides() {
    let d = tempfile::tempdir().unwrap();
    raw(d.path(), "frame.DNG");
    let source = d.path().join("frame.DNG");
    for bayer in [false, true] {
        for (compression, expected) in [
            (None, exr::prelude::Compression::ZIP1),
            (Some("piz"), exr::prelude::Compression::PIZ),
            (Some("zip"), exr::prelude::Compression::ZIP16),
        ] {
            let output = d
                .path()
                .join(format!("{bayer}-{}.exr", compression.unwrap_or("default")));
            let mut args = vec![
                source.as_os_str(),
                "-o".as_ref(),
                output.as_os_str(),
                "--backend".as_ref(),
                "cpu".as_ref(),
                "--threads".as_ref(),
                "2".as_ref(),
            ];
            if bayer {
                args.push("--cfa".as_ref());
            }
            if let Some(compression) = compression {
                args.extend(["--compression", compression].map(std::ffi::OsStr::new));
            }
            let result = run(&args);
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            let image = exr::prelude::read_first_flat_layer_from_file(output).unwrap();
            assert_eq!(image.layer_data.encoding.compression, expected);
        }
    }
}

fn rgb_channels(path: &Path) -> Vec<(String, Vec<f32>)> {
    let image = exr::prelude::read_first_flat_layer_from_file(path).unwrap();
    image
        .layer_data
        .channel_data
        .list
        .iter()
        .map(|channel| {
            (
                channel.name.to_string(),
                channel.sample_data.values_as_f32().collect(),
            )
        })
        .collect()
}

#[test]
fn bayer_highlight_cli_reconstructs_before_demosaic_and_saves_stage_metadata() {
    use exr::{meta::attribute::AttributeValue, prelude::Text};
    use vkraw_core::{
        algorithms,
        backend::DemosaicAlgorithm,
        highlight::{GAINMATCH, HighlightReconstruction},
        raw, transfer,
    };
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("highlights.DNG");
    let (w, h) = (31u32, 29u32);
    let mut file = dng::fixture_with_size(w, h);
    let start = file.len() - (w * h * 2) as usize;
    for y in 0..h {
        for x in 0..w {
            let sample = if x % 2 == 0 && y % 2 == 0 {
                4100u16
            } else {
                5800u16
            };
            let i = start + ((y * w + x) * 2) as usize;
            file[i..i + 2].copy_from_slice(&sample.to_le_bytes());
        }
    }
    fs::write(&source, file).unwrap();
    let mut frame = raw::load(&source).unwrap();
    // Frames are oriented at decode, as the CLI writes them.
    let size = frame.mosaic.size();
    let before = frame.mosaic.samples().to_vec();
    let gains = [2., 1., 1.5];
    GAINMATCH
        .apply_cfa(
            &mut frame.mosaic,
            vkraw_core::image::Rect::full(size),
            frame.clipping,
            gains,
            &vkraw_core::backend::CpuBackend,
        )
        .unwrap()
        .unwrap();
    assert_ne!(before, frame.mosaic.samples());
    // Explicit stages establish the CLI contract independently of develop().
    let encoded = transfer::encode_bayer(frame.mosaic, &transfer::LOG);
    let rgb = algorithms::DWI.run_cpu(&encoded).unwrap();
    let mut expected = transfer::decode_rgb(rgb, &transfer::LOG);
    vkraw_core::color::processing::PixelColor::new(gains, vkraw_core::color::matrix::IDENTITY)
        .apply(&mut expected)
        .unwrap();
    let gainmatch = root.path().join("gainmatch.exr");
    let off = root.path().join("off.exr");
    for (method, path) in [("gainmatch", &gainmatch), ("off", &off)] {
        let result = run(&[
            source.as_os_str(),
            "-o".as_ref(),
            path.as_os_str(),
            "--backend".as_ref(),
            "cpu".as_ref(),
            "-c".as_ref(),
            "none".as_ref(),
            "-w".as_ref(),
            "2,1,1.5".as_ref(),
            "--highlight".as_ref(),
            method.as_ref(),
            "-a".as_ref(),
            "dwi".as_ref(),
            "--lowpass".as_ref(),
            "off".as_ref(),
            "--sample-type".as_ref(),
            "float".as_ref(),
            "--compression".as_ref(),
            "piz".as_ref(),
            "--threads".as_ref(),
            "2".as_ref(),
        ]);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    let actual = rgb_channels(&gainmatch);
    assert_ne!(actual, rgb_channels(&off));
    for (channel, pixels) in actual {
        let c = match channel.as_str() {
            "R" => 0,
            "G" => 1,
            "B" => 2,
            _ => panic!("RGB channel expected"),
        };
        for (i, a) in pixels.into_iter().enumerate() {
            let b = expected.get(i % size.width, i / size.width)[c];
            assert_eq!(a, b);
        }
    }
    let image = exr::prelude::read_first_flat_layer_from_file(gainmatch).unwrap();
    let attributes = image.layer_data.attributes.other;
    for (key, value) in [
        ("highlight", "gainmatch"),
        ("highlight-stage", "linear-bayer"),
    ] {
        assert_eq!(
            attributes[&Text::from(format!("vkraw/{key}").as_str())],
            AttributeValue::Text(Text::from(value))
        );
    }
}

#[test]
fn white_balance_forms_apply_equivalent_gains_and_temperature_to_saved_pixels() {
    let d = tempfile::tempdir().unwrap();
    raw(d.path(), "frame.DNG");
    let source = d.path().join("frame.DNG");
    let convert = |index: usize, wb: Option<&str>, tint: Option<&str>| {
        let output = d.path().join(format!("wb-{index}.exr"));
        let mut args = vec![
            source.as_os_str(),
            "-o".as_ref(),
            output.as_os_str(),
            "--backend".as_ref(),
            "cpu".as_ref(),
            "-a".as_ref(),
            "dwi".as_ref(),
            "-c".as_ref(),
            "none".as_ref(),
            "-g".as_ref(),
            "native".as_ref(),
            "--highlight".as_ref(),
            "off".as_ref(),
            "--sample-type".as_ref(),
            "float".as_ref(),
            "--threads".as_ref(),
            "2".as_ref(),
        ];
        if let Some(wb) = wb {
            args.extend(["-w", wb].map(std::ffi::OsStr::new));
        }
        if let Some(tint) = tint {
            args.extend(["-t", tint].map(std::ffi::OsStr::new));
        }
        let result = run(&args);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        rgb_channels(&output)
    };
    assert_eq!(convert(0, None, None), convert(1, Some("camera"), None));
    let none = convert(2, Some("none"), None);
    let gains = convert(3, Some("2 1 1.5"), None);
    assert_eq!(gains, convert(4, Some("2,1,1.5"), None));
    assert_eq!(gains, convert(5, Some("4,2,3"), None));
    for ((name, baseline), (gain_name, applied)) in none.iter().zip(&gains) {
        assert_eq!(name, gain_name);
        let gain = match name.as_str() {
            "R" => 2.,
            "G" => 1.,
            "B" => 1.5,
            _ => panic!("unexpected channel {name}"),
        };
        for (&a, &b) in baseline.iter().zip(applied) {
            assert!((b - a * gain).abs() <= 1e-6 * b.abs().max(1.));
        }
    }
    let temperature = convert(6, Some("5600k"), Some("-0.005"));
    for (index, spec) in [(7, "5600"), (8, "5600.0"), (9, "5600.0K")] {
        assert_eq!(temperature, convert(index, Some(spec), Some("-0.005")));
    }
    assert_ne!(temperature, convert(10, Some("5600k"), Some("0.005")));

    for (wb, tint, expected) in [
        ("as-shot", "0", "white balance must be"),
        ("1999k", "0", "2000–50000"),
        ("2,NaN,1", "0", "finite and positive"),
        ("camera", "0.005", "--tint requires"),
        ("5600k", "NaN", "--tint must be finite"),
    ] {
        let result = run(&[
            source.as_os_str(),
            "-w".as_ref(),
            wb.as_ref(),
            "-t".as_ref(),
            tint.as_ref(),
        ]);
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains(expected));
    }
}

#[test]
fn failed_frames_warn_and_a_serial_batch_continues_to_later_valid_frames() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("raw");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("frame1.DNG"), b"invalid raw data").unwrap();
    raw(&root, "frame2.DNG");
    raw(&root, "frame3.DNG");
    let output = d.path().join("renders");
    let result = run(&[
        root.as_os_str(),
        "-o".as_ref(),
        output.as_os_str(),
        "--backend".as_ref(),
        "cpu".as_ref(),
        "-p".as_ref(),
        "1".as_ref(),
        "--threads".as_ref(),
        "2".as_ref(),
    ]);
    assert!(!result.status.success());
    let log = String::from_utf8_lossy(&result.stderr);
    assert!(
        log.contains("warning:") && log.contains("frame1.DNG") && log.contains("1 frame errors"),
        "{log}"
    );
    assert!(!output.join("raw/frame1.exr").exists());
    for frame in ["frame2.exr", "frame3.exr"] {
        exr::prelude::read_first_flat_layer_from_file(output.join("raw").join(frame)).unwrap();
    }
}

#[test]
fn davinci_wide_gamut_matches_custom_primaries_and_records_metadata() {
    use exr::{meta::attribute::AttributeValue, prelude::Text};
    let d = tempfile::tempdir().unwrap();
    raw(d.path(), "frame.DNG");
    let source = d.path().join("frame.DNG");
    let mut reference = None;
    for (index, gamut) in [
        "dwg",
        "0.8000 0.3130 0.1682 0.9877 0.0790 -0.1155 0.3127 0.3290",
    ]
    .into_iter()
    .enumerate()
    {
        let output = d.path().join(format!("dwg-{index}.exr"));
        let result = run(&[
            source.as_os_str(),
            "-o".as_ref(),
            output.as_os_str(),
            "-g".as_ref(),
            gamut.as_ref(),
            "--backend".as_ref(),
            "cpu".as_ref(),
            "--sample-type".as_ref(),
            "float".as_ref(),
            "--threads".as_ref(),
            "2".as_ref(),
        ]);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let pixels = rgb_channels(&output);
        if let Some(reference) = &reference {
            assert_eq!(&pixels, reference);
        } else {
            reference = Some(pixels);
        }
        let image = exr::prelude::read_first_flat_layer_from_file(&output).unwrap();
        let attributes = &image.layer_data.attributes.other;
        assert_eq!(
            attributes[&Text::from("vkraw/output-gamut_name")],
            AttributeValue::Text(Text::from(if index == 0 { "dwg" } else { "custom" }))
        );
        let AttributeValue::Text(primaries) =
            &attributes[&Text::from("vkraw/output-gamut_primaries")]
        else {
            panic!("missing output primaries")
        };
        let primaries: Vec<f64> = primaries
            .to_string()
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        assert_eq!(
            primaries,
            [0.8, 0.313, 0.1682, 0.9877, 0.079, -0.1155, 0.3127, 0.329]
        );
        let chromaticities = image.attributes.chromaticities.unwrap();
        for (actual, expected) in [
            chromaticities.red,
            chromaticities.green,
            chromaticities.blue,
            chromaticities.white,
        ]
        .iter()
        .zip(primaries.as_chunks::<2>().0)
        {
            assert!((actual.0 as f64 - expected[0]).abs() < 1e-7);
            assert!((actual.1 as f64 - expected[1]).abs() < 1e-7);
        }
        assert!(attributes.contains_key(&Text::from("vkraw/camera-to-output")));
        if let Some(python) = std::env::var_os("VKRAW_OPENEXR_PYTHON") {
            let result = Command::new(python)
                .args([
                    "-c",
                    r#"
import sys, OpenEXR, numpy as np
h = OpenEXR.File(sys.argv[1]).header()
assert h['vkraw/output-gamut_name'] in ('dwg', 'custom')
assert h['vkraw/output-transfer'] == 'linear'
assert h['compression'] == OpenEXR.ZIPS_COMPRESSION
np.testing.assert_allclose(np.asarray(h['chromaticities']).reshape(-1),
    [0.8, 0.313, 0.1682, 0.9877, 0.079, -0.1155, 0.3127, 0.329], rtol=0, atol=1e-7)
"#,
                ])
                .arg(&output)
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
    }
}

#[test]
fn gpu_runs_do_not_print_moltenvk_device_reports() {
    let d = tempfile::tempdir().unwrap();
    raw(d.path(), "frame.DNG");
    let result = Command::new(env!("CARGO_BIN_EXE_vkraw"))
        .env_remove("MVK_CONFIG_LOG_LEVEL")
        .args([
            d.path().join("frame.DNG").as_os_str(),
            "-o".as_ref(),
            d.path().join("out.exr").as_os_str(),
            "--backend".as_ref(),
            "gpu".as_ref(),
        ])
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&result.stderr);
    if cfg!(feature = "vulkan") {
        if std::env::var_os("VKRAW_REQUIRE_VULKAN").is_some() {
            assert!(result.status.success(), "{log}");
            assert!(d.path().join("out.exr").is_file());
            assert!(log.contains("Vulkan adapter:"), "{log}");
        } else if !result.status.success() {
            assert!(log.contains("no Vulkan adapter"), "{log}");
        }
    } else {
        assert!(log.contains("built without Vulkan support"), "{log}");
    }
    assert!(
        !log.contains("[mvk-info]") && !log.contains("VK_KHR_"),
        "{log}"
    );
}
#[test]
fn ignore_orientation_writes_the_sensor_layout_for_every_recorded_orientation() {
    let root = tempfile::tempdir().unwrap();
    let mut ignored = Vec::new();
    for recorded in 1..=8u16 {
        let source = root.path().join(format!("o{recorded}.DNG"));
        fs::write(
            &source,
            dng::fixture_with_orientation(7, 5, [0, 0], [6, 4], recorded),
        )
        .unwrap();
        for ignore in [false, true] {
            let output = root.path().join(format!("o{recorded}-{ignore}.exr"));
            let mut args = vec![
                source.as_os_str(),
                "-o".as_ref(),
                output.as_os_str(),
                "--backend".as_ref(),
                "cpu".as_ref(),
                "--sample-type".as_ref(),
                "float".as_ref(),
            ];
            if ignore {
                args.push("--ignore-orientation".as_ref());
            }
            let result = run(&args);
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            let image = exr::prelude::read_first_flat_layer_from_file(&output).unwrap();
            let size = image.layer_data.size;
            let attribute = |key: &str| {
                image.layer_data.attributes.other[&exr::prelude::Text::from(key)].clone()
            };
            let text = |v: &str| exr::prelude::AttributeValue::Text(exr::prelude::Text::from(v));
            assert_eq!(
                attribute("vkraw/source-orientation"),
                text(&recorded.to_string())
            );
            let applied = if ignore { 1 } else { recorded };
            assert_eq!(
                attribute("vkraw/applied-orientation"),
                text(&applied.to_string())
            );
            // The active area is 6x4 photosites; quarter turns swap it.
            let rotated = !ignore && recorded >= 5;
            assert_eq!(
                (size.x(), size.y()),
                if rotated { (4, 6) } else { (6, 4) },
                "orientation {recorded}, ignore {ignore}"
            );
            if ignore {
                ignored.push(rgb_channels(&output));
            }
        }
    }
    // Ignoring the metadata gives the same pixels for every recorded value.
    assert!(ignored.windows(2).all(|w| w[0] == w[1]));
}
#[test]
fn half_size_demosaic_writes_half_resolution_linear_output() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("half.DNG");
    // 9x7 sensor, active area 8x6 from (1, 1), recorded orientation 6.
    fs::write(&source, dng::fixture_with_crop(9, 7, [1, 1], [6, 4])).unwrap();
    // In the oriented 7x9 frame the active area is (0, 1, 6, 8) and the
    // default crop (1, 2, 4, 6); both round outward to whole blocks.
    for (crop, size) in [("none", (4, 5)), ("active", (3, 5)), ("default", (3, 3))] {
        let output = root.path().join(format!("half-{crop}.exr"));
        let result = run(&[
            source.as_os_str(),
            "-o".as_ref(),
            output.as_os_str(),
            "-a".as_ref(),
            "half".as_ref(),
            "-c".as_ref(),
            crop.as_ref(),
            "--sample-type".as_ref(),
            "float".as_ref(),
        ]);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let image = exr::prelude::read_first_flat_layer_from_file(&output).unwrap();
        // Oriented 7x9 frame; crops round outward to whole 2x2 blocks.
        assert_eq!(
            (image.layer_data.size.x(), image.layer_data.size.y()),
            size,
            "{crop}"
        );
        let attribute =
            |key: &str| image.layer_data.attributes.other[&exr::prelude::Text::from(key)].clone();
        let text = |v: &str| exr::prelude::AttributeValue::Text(exr::prelude::Text::from(v));
        assert_eq!(attribute("vkraw/output-scale"), text("1/2"));
        assert_eq!(attribute("vkraw/demosaic-transfer"), text("linear"));
        assert_eq!(attribute("vkraw/backend"), text("cpu"));
    }
}
#[test]
fn explicit_gpu_reports_device_failures_while_auto_falls_back() {
    if !cfg!(feature = "vulkan") {
        return;
    }
    let d = tempfile::tempdir().unwrap();
    raw(d.path(), "frame.DNG");
    let develop = |backend: &str| {
        let output = d.path().join(format!("{backend}.exr"));
        let result = run(&[
            d.path().join("frame.DNG").as_os_str(),
            "-o".as_ref(),
            output.as_os_str(),
            "--backend".as_ref(),
            backend.as_ref(),
            "--gpu-memory-limit".as_ref(),
            "100".as_ref(),
        ]);
        let log = String::from_utf8_lossy(&result.stderr).into_owned()
            + &String::from_utf8_lossy(&result.stdout);
        (result.status.success(), output.is_file(), log)
    };
    let (ok, written, log) = develop("gpu");
    if log.contains("no Vulkan adapter") {
        assert!(std::env::var_os("VKRAW_REQUIRE_VULKAN").is_none(), "{log}");
        return;
    }
    // No CPU fallback: the frame fails with the device's memory error.
    assert!(!ok && !written, "{log}");
    assert!(log.contains("warning:") && log.contains("GPU"), "{log}");
    assert!(log.contains("1 frame errors"), "{log}");
    // Auto develops the same frame on the CPU.
    let (ok, written, log) = develop("auto");
    assert!(ok && written, "{log}");
}
