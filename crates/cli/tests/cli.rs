//! Execute the actual binary: no external camera dataset is needed.
#[path = "../../../tests/support/dng.rs"]
mod dng;
#[path = "../../../tests/support/mlv.rs"]
mod mlv;
use std::{
    ffi::OsStr,
    fs,
    path::Path,
    process::{Command, Output},
};
fn run(args: &[impl AsRef<OsStr>]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_vkraw"))
        .args(args)
        .output()
        .unwrap()
}
/// Run and require success, showing the log otherwise.
fn run_ok(args: &[impl AsRef<OsStr>]) -> Output {
    succeeded(run(args))
}
fn succeeded(result: Output) -> Output {
    assert!(result.status.success(), "{}", stderr(&result));
    result
}
fn stderr(result: &Output) -> String {
    String::from_utf8_lossy(&result.stderr).into_owned()
}
/// A temporary path as an argument; they are UTF-8.
fn arg(path: &Path) -> &str {
    path.to_str().unwrap()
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
        let result = run_ok(&[
            arg(&input),
            "-o",
            arg(output),
            "--backend",
            "cpu",
            "--algorithm",
            "ri",
            "--memory-limit",
            budget,
            "--compression",
            "piz",
            "--sample-type",
            "float",
            "--demosaic-transfer",
            "linear",
            "--white-balance",
            "none",
            "--highlight",
            "off",
            "--threads",
            "2",
        ]);
        let log = stderr(&result);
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
        arg(&input),
        "-o",
        arg(&root.path().join("impossible.exr")),
        "--backend",
        "cpu",
        "--algorithm",
        "ri",
        "--memory-limit",
        "1MiB",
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
    run_ok(&[
        arg(&root),
        "-o",
        arg(&out),
        "--backend",
        "cpu",
        "--compression",
        "piz",
    ]);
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
    let again = run_ok(&[arg(&root), "-o", arg(&out), "--backend", "cpu"]);
    assert!(stderr(&again).contains("2 skipped"));
}
#[test]
fn quoted_glob_and_single_filename_outputs_work_without_subcommands() {
    let d = tempfile::tempdir().unwrap();
    let root = d.path().join("2026");
    raw(&root, "sept/frame.DNG");
    let pattern = root.join("**/*.DNG");
    let out = d.path().join("renders");
    run_ok(&[arg(&pattern), "--output", arg(&out), "--backend", "cpu"]);
    assert!(out.join("2026/sept/frame.exr").is_file());
    let filename = d.path().join("named/custom.output");
    let source = root.join("sept/frame.DNG");
    run_ok(&[arg(&source), "-o", arg(&filename), "--backend", "cpu"]);
    assert_eq!(&fs::read(filename).unwrap()[..4], &[0x76, 0x2f, 0x31, 0x01]);
}
#[test]
fn only_options_show_help() {
    let only_options = run_ok(&["--threads", "2"]);
    assert!(String::from_utf8_lossy(&only_options.stdout).contains("--compression"));
}

#[test]
fn prefixless_globs_keep_relative_subdirectories_without_a_root_name() {
    let d = tempfile::tempdir().unwrap();
    raw(d.path(), "frame1.DNG");
    raw(d.path(), "nested/frame2.DNG");
    succeeded(
        Command::new(env!("CARGO_BIN_EXE_vkraw"))
            .current_dir(d.path())
            .args(["**/*.DNG", "-o", "renders", "--backend", "cpu"])
            .output()
            .unwrap(),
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
        let mut args: Vec<&str> = vec!["--cfa=2"];
        args.extend([arg(&source), "-o", arg(&output), "--backend", "gpu"]);
        if precision == "float" {
            args.push("--sample-type");
            args.push("float");
        }
        let result = run_ok(&args);
        let log = stderr(&result);
        assert!(log.contains("4 in flight") && log.contains("demosaic: 0.000ms"));
        assert!(!log.contains("adapter:"));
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
    run_ok(&["--cfa=3", "-w", "2 1 1.5", arg(&source), "-o", arg(&output)]);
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
    for algorithm in ["dwi", "gdwi", "mhc", "mlri", "ri"] {
        let output = d.path().join(format!("{algorithm}.exr"));
        run_ok(&[
            arg(&source),
            "-o",
            arg(&output),
            "--algorithm",
            algorithm,
            "--backend",
            "cpu",
            "--compression",
            "piz",
        ]);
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
        let mut args = vec![arg(&source), "--backend", "cpu", "-o", arg(&output), "--crop", crop, "--gamut"];
        args.extend(&spec);
        run_ok(&args);
        let image = exr::prelude::read_first_flat_layer_from_file(output).unwrap();
        assert_eq!((image.layer_data.size.width(), image.layer_data.size.height()), expected);
        assert!(image.attributes.chromaticities.is_some());
        let text = format!("{:?}", image.layer_data.attributes);
        assert!(text.contains("output-gamut_primaries") && text.contains("camera-gamut_primaries"));
    }
}

#[test]
fn pixel_aspect_reaches_the_exr_header() {
    let d = tempfile::tempdir().unwrap();
    let source = d.path().join("frame.DNG");
    // Upright, so the custom ratio is written as given.
    fs::write(
        &source,
        dng::fixture_with_orientation(9, 7, [0, 0], [8, 6], 1),
    )
    .unwrap();
    for (option, expected) in [(None, 1.), (Some("auto"), 1.), (Some("1.5"), 1.5)] {
        let output = d
            .path()
            .join(format!("{}.exr", option.unwrap_or("default")));
        let mut args = vec![arg(&source), "--backend", "cpu", "-o", arg(&output)];
        if let Some(option) = option {
            args.extend(["--pixel-aspect", option]);
        }
        run_ok(&args);
        let image = exr::prelude::read_first_flat_layer_from_file(output).unwrap();
        assert_eq!(image.attributes.pixel_aspect, expected, "{option:?}");
    }
}

#[test]
fn exposure_scales_the_developed_output_and_is_recorded() {
    let d = tempfile::tempdir().unwrap();
    let source = d.path().join("frame.DNG");
    fs::write(
        &source,
        dng::fixture_with_orientation(9, 7, [0, 0], [8, 6], 1),
    )
    .unwrap();
    let read = |option: &str| {
        let output = d.path().join(format!("{option}.exr"));
        let args = vec![
            arg(&source),
            "--backend",
            "cpu",
            "--highlight",
            "off",
            "--exposure",
            option,
            "-o",
            arg(&output),
        ];
        run_ok(&args);
        let image = exr::prelude::read_first_flat_layer_from_file(&output).unwrap();
        let attributes = format!("{:?}", image.layer_data.attributes);
        let pixels: Vec<f32> = image
            .layer_data
            .channel_data
            .list
            .iter()
            .flat_map(|c| c.sample_data.values_as_f32().collect::<Vec<_>>())
            .collect();
        (pixels, attributes)
    };
    let (base, off) = read("off");
    let (up, attributes) = read("2");
    assert!(base.iter().any(|v| *v > 0.));
    assert!(base.iter().zip(&up).all(|(a, b)| *b == 4. * a), "two stops");
    assert!(
        off.contains("clip-exposure-source") && off.contains("off"),
        "{off}"
    );
    assert!(attributes.contains("clip-exposure-ev") && attributes.contains("custom"));
}

#[test]
fn individual_file_mode_skips_by_default_and_overwrites_with_short_option() {
    let d = tempfile::tempdir().unwrap();
    raw(d.path(), "frame.DNG");
    let source = d.path().join("frame.DNG");
    let output = d.path().join("frame.exr");
    fs::write(&output, b"existing").unwrap();
    let common = [arg(&source), "-o", arg(&output), "--backend", "cpu"];
    let skipped = run_ok(&common);
    assert_eq!(fs::read(&output).unwrap(), b"existing");
    assert!(stderr(&skipped).contains("1 skipped"));
    let mut args = common.to_vec();
    args.push("-O");
    let overwritten = run_ok(&args);
    exr::prelude::read_first_flat_layer_from_file(&output).unwrap();
    let log = stderr(&overwritten);
    assert!(
        log.contains(".exr\n\tdecode: ")
            && log.contains(" | demosaic: ")
            && !log.contains("color: ")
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
            succeeded(command.output().unwrap());
            assert_eq!(
                fs::metadata(&output).unwrap().permissions().mode() & 0o777,
                expected
            );
        }
    }
}

#[test]
fn algorithms_guide_documents_every_registered_algorithm() {
    let guide = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/src/processing/demosaic.md"),
    )
    .unwrap();
    for algorithm in vkraw_core::algorithms::REGISTRY {
        let heading = format!("## {}", algorithm.name());
        assert!(
            guide.lines().any(|line| line.trim() == heading),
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
                arg(&source),
                "-o",
                arg(&output),
                "--backend",
                "cpu",
                "--threads",
                "2",
            ];
            if bayer {
                args.push("--cfa");
            }
            if let Some(compression) = compression {
                args.extend(["--compression", compression]);
            }
            run_ok(&args);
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
            &vkraw_core::highlight::Solver::new(&vkraw_core::backend::CpuBackend),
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
        run_ok(&[
            arg(&source),
            "-o",
            arg(path),
            "--backend",
            "cpu",
            "-c",
            "none",
            "-w",
            "2,1,1.5",
            "--highlight",
            method,
            "-a",
            "dwi",
            "--lowpass",
            "off",
            "--sample-type",
            "float",
            "--compression",
            "piz",
            "--threads",
            "2",
        ]);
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
            arg(&source),
            "-o",
            arg(&output),
            "--backend",
            "cpu",
            "-a",
            "dwi",
            "-c",
            "none",
            "-g",
            "native",
            "--highlight",
            "off",
            "--sample-type",
            "float",
            "--threads",
            "2",
        ];
        if let Some(wb) = wb {
            args.extend(["-w", wb]);
        }
        if let Some(tint) = tint {
            args.extend(["-t", tint]);
        }
        run_ok(&args);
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
        let result = run(&[arg(&source), "-w", wb, "-t", tint]);
        assert!(!result.status.success());
        assert!(stderr(&result).contains(expected));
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
        arg(&root),
        "-o",
        arg(&output),
        "--backend",
        "cpu",
        "-p",
        "1",
        "--threads",
        "2",
    ]);
    assert!(!result.status.success());
    let log = stderr(&result);
    assert!(
        log.contains("warning:") && log.contains("frame1.DNG") && log.contains("1 frame errors"),
        "{log}"
    );
    // The frames form a sequence, which takes raw/'s place as frame/, starting at 1001.
    assert!(!output.join("frame/frame.01001.exr").exists());
    for frame in ["frame.01002.exr", "frame.01003.exr"] {
        exr::prelude::read_first_flat_layer_from_file(output.join("frame").join(frame)).unwrap();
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
        run_ok(&[
            arg(&source),
            "-o",
            arg(&output),
            "-g",
            gamut,
            "--backend",
            "cpu",
            "--sample-type",
            "float",
            "--threads",
            "2",
        ]);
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
            succeeded(
                Command::new(python)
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
                    .unwrap(),
            );
        }
    }
}

/// The API GPU processing uses by default.
const API: &str = if cfg!(target_os = "macos") {
    "Metal"
} else {
    "Vulkan"
};
#[test]
fn gpu_runs_do_not_print_moltenvk_device_reports() {
    let d = tempfile::tempdir().unwrap();
    raw(d.path(), "frame.DNG");
    let result = Command::new(env!("CARGO_BIN_EXE_vkraw"))
        .env_remove("MVK_CONFIG_LOG_LEVEL")
        .args([
            arg(&d.path().join("frame.DNG")),
            "-o",
            arg(&d.path().join("out.exr")),
            "--backend",
            "gpu",
        ])
        .output()
        .unwrap();
    let log = stderr(&result);
    if cfg!(feature = "vulkan") {
        if std::env::var_os("VKRAW_REQUIRE_VULKAN").is_some() {
            assert!(result.status.success(), "{log}");
            assert!(d.path().join("out.exr").is_file());
            assert!(log.contains(&format!("{API} adapter:")), "{log}");
        } else if !result.status.success() {
            assert!(log.contains(&format!("no {API} adapter")), "{log}");
        }
    } else {
        assert!(log.contains("built without GPU support"), "{log}");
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
                arg(&source),
                "-o",
                arg(&output),
                "--backend",
                "cpu",
                "--sample-type",
                "float",
            ];
            if ignore {
                args.push("--ignore-orientation");
            }
            run_ok(&args);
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
        run_ok(&[
            arg(&source),
            "-o",
            arg(&output),
            "-a",
            "half",
            "-c",
            crop,
            "--sample-type",
            "float",
            // Bayer half size also runs on the GPU; name the backend the
            // metadata below reports, whatever this machine has.
            "--backend",
            "cpu",
        ]);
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
            arg(&d.path().join("frame.DNG")),
            "-o",
            arg(&output),
            "--backend",
            backend,
            "--gpu-memory-limit",
            "100",
        ]);
        let log = stderr(&result) + &String::from_utf8_lossy(&result.stdout);
        (result.status.success(), output.is_file(), log)
    };
    let (ok, written, log) = develop("gpu");
    if log.contains(&format!("no {API} adapter")) {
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

#[test]
fn prores_makes_one_movie_per_sequence_through_a_lut() {
    let d = tempfile::tempdir().unwrap();
    let raw = d.path().join("raw");
    fs::create_dir(&raw).unwrap();
    for name in [
        "A001_0001.DNG",
        "A001_0002.DNG",
        "A001_0003.DNG",
        "still.DNG",
    ] {
        fs::write(raw.join(name), dng::fixture_with_size(32, 24)).unwrap();
    }
    let lut = d.path().join("look.cube");
    let mut text = "LUT_3D_SIZE 2\n".to_string();
    for i in 0..8 {
        text += &format!("{} {} {}\n", i & 1, i >> 1 & 1, i >> 2 & 1);
    }
    fs::write(&lut, text).unwrap();
    let out = d.path().join("out");
    let result = run_ok(&[
        arg(&raw),
        "-o",
        arg(&out),
        "--format",
        "prores",
        "--fps",
        "24000/1001",
        "--colorspace",
        "awg3-logc3",
        "--lut",
        arg(&lut),
        "--lut-output",
        "srgb",
        "--backend",
        "cpu",
    ]);
    let log = stderr(&result);
    assert!(
        log.contains("Skipping 1 input(s) outside any image sequence"),
        "{log}"
    );
    let movie = out.join("A001.mov");
    assert!(movie.is_file(), "{log}");
    assert_eq!(fs::read_dir(&out).unwrap().count(), 1);
    if let Ok(probe) = Command::new("ffprobe")
        .args(["-v", "error", "-show_entries"])
        .arg("stream=codec_tag_string,r_frame_rate,nb_frames,color_primaries,color_transfer")
        .args(["-of", "compact"])
        .arg(&movie)
        .output()
    {
        let text = String::from_utf8_lossy(&probe.stdout);
        for expected in [
            "codec_tag_string=apch",
            "r_frame_rate=24000/1001",
            "nb_frames=3",
            "color_primaries=bt709",
            "color_transfer=iec61966-2-1",
        ] {
            assert!(text.contains(expected), "missing {expected} in {text}");
        }
    }
    // A second run keeps the existing movie.
    let again = stderr(&run_ok(&[
        arg(&raw),
        "-o",
        arg(&out),
        "--format",
        "prores",
        "--backend",
        "cpu",
    ]));
    assert!(again.contains("Skipping existing"), "{again}");
}

#[test]
fn movie_options_are_rejected_where_they_do_not_apply() {
    let d = tempfile::tempdir().unwrap();
    let input = d.path().join("frame.DNG");
    fs::write(&input, dng::fixture()).unwrap();
    for (args, message) in [
        (vec!["--fps", "25"], "--fps requires --format prores"),
        (
            vec!["--ignore-clip-fps"],
            "--ignore-clip-fps requires --format prores",
        ),
        (
            vec!["--jpeg-quality", "90"],
            "--jpeg-quality requires --format jpeg",
        ),
        (
            vec!["--jpeg-subsampling", "420"],
            "--jpeg-subsampling requires --format jpeg",
        ),
        (
            vec!["--jpeg-progressive"],
            "--jpeg-progressive requires --format jpeg",
        ),
        (
            vec!["--jpeg-optimize-huffman"],
            "--jpeg-optimize-huffman requires --format jpeg",
        ),
        (
            vec!["--format", "prores", "--jpeg-quality", "90"],
            "--jpeg-quality requires --format jpeg",
        ),
        (
            vec!["--colorspace", "awg4-logc4"],
            "--colorspace requires --format prores or jpeg",
        ),
        (
            vec!["--lut", "look.cube"],
            "--lut requires --format prores or jpeg",
        ),
        (
            vec!["--format", "jpeg", "-g", "awg4"],
            "--gamut does not apply to display-referred output",
        ),
        (
            vec!["--format", "jpeg", "--fps", "25"],
            "--fps requires --format prores",
        ),
        (
            vec!["--format", "jpeg", "--lut-output", "srgb"],
            "--lut-output requires --format prores and --lut",
        ),
        (
            vec!["--format", "jpeg", "--jpeg-quality", "0"],
            "0 is not in 1..=100",
        ),
        (vec!["--format", "jpeg", "--jpeg-subsampling", "411"], "411"),
        (
            vec!["--format", "prores", "--lut-output", "srgb"],
            "--lut-output requires --format prores and --lut",
        ),
        (
            vec!["--format", "prores", "-g", "awg4"],
            "--gamut does not apply to display-referred output",
        ),
        (
            vec!["--format", "prores", "--no-sequences"],
            "cannot be used with --no-sequences",
        ),
        (
            vec!["--format", "prores"],
            "none of the 1 input(s) belongs to one",
        ),
        (
            vec!["--format", "prores", "--fps", "0"],
            "frame rate must be",
        ),
    ] {
        let mut full = vec![arg(&input), "-o", arg(d.path())];
        full.extend(args);
        let result = run(&full);
        assert!(!result.status.success());
        assert!(
            stderr(&result).contains(message),
            "{full:?}: {}",
            stderr(&result)
        );
    }
    let help = String::from_utf8_lossy(&run(&["--help"]).stdout).into_owned();
    for option in [
        "--format",
        "--colorspace",
        "--lut",
        "--lut-output",
        "--fps",
        "--prores-profile",
        "awg3-logc3",
    ] {
        assert!(help.contains(option), "help lacks {option}");
    }
}
#[test]
fn a_clip_converts_every_frame_to_numbered_exrs() {
    let d = tempfile::tempdir().unwrap();
    let shoot = d.path().join("shoot");
    fs::create_dir(&shoot).unwrap();
    mlv::write_clip(&shoot.join("A001.MLV"), 3);
    let out = d.path().join("renders");
    let result = run_ok(&[arg(&shoot), "-o", arg(&out), "--backend", "cpu"]);
    for n in 1001..=1003 {
        assert!(
            out.join(format!("shoot/A001/A001.{n:05}.exr")).is_file(),
            "{}",
            stderr(&result)
        );
    }
}
#[test]
fn a_clip_converts_every_frame_to_numbered_jpegs() {
    let d = tempfile::tempdir().unwrap();
    let shoot = d.path().join("shoot");
    fs::create_dir(&shoot).unwrap();
    mlv::write_clip(&shoot.join("A001.MLV"), 2);
    let out = d.path().join("renders");
    let result = run_ok(&[
        arg(&shoot),
        "-o",
        arg(&out),
        "--format",
        "jpeg",
        "--jpeg-quality",
        "80",
        "--jpeg-subsampling",
        "420",
        "--jpeg-progressive",
        "--jpeg-optimize-huffman",
        "--backend",
        "cpu",
    ]);
    for n in 1001..=1002 {
        let frame = out.join(format!("shoot/A001/A001.{n:05}.jpg"));
        assert!(frame.is_file(), "{}", stderr(&result));
        assert_eq!(fs::read(&frame).unwrap()[..3], [0xFF, 0xD8, 0xFF]);
    }
    assert!(!out.join("shoot/A001/A001.01001.exr").exists());
}
#[test]
fn sequence_names_and_clip_movies_follow_their_settings() {
    let d = tempfile::tempdir().unwrap();
    let shoot = d.path().join("shoot");
    fs::create_dir(&shoot).unwrap();
    mlv::write_clip(&shoot.join("A001.MLV"), 2);
    let out = d.path().join("renders");
    let result = run_ok(&[
        arg(&shoot),
        "-o",
        arg(&out),
        "--sequence-name",
        "{width}x{height}/{name}_####.exr",
        "--start-frame",
        "1",
        "--backend",
        "cpu",
    ]);
    for n in 1..=2 {
        let frame = out.join(format!("shoot/16x12/A001_{n:04}.exr"));
        assert!(frame.is_file(), "{}", stderr(&result));
    }
    let invalid = run(&[arg(&shoot), "--sequence-name", "{name}.exr"]);
    assert!(!invalid.status.success());
    assert!(
        stderr(&invalid).contains("frame number"),
        "{}",
        stderr(&invalid)
    );
    // A clip's movie takes the clip's place at the clip's own rate.
    let movies = d.path().join("movies");
    let log = stderr(&run_ok(&[
        arg(&shoot),
        "-o",
        arg(&movies),
        "--format",
        "prores",
        "--fps",
        "24",
        "--backend",
        "cpu",
    ]));
    assert!(movies.join("shoot/A001.mov").is_file(), "{log}");
    assert!(log.contains("at 25/1 fps"), "{log}");
}
#[test]
fn sequence_lateral_ca_shares_a_solve_unless_sequences_are_off() {
    let d = tempfile::tempdir().unwrap();
    let shoot = d.path().join("shoot");
    fs::create_dir(&shoot).unwrap();
    for (i, name) in ["a_0001.dng", "a_0002.dng", "lone.dng"].iter().enumerate() {
        let k = (i + 1) as f64;
        fs::write(
            shoot.join(name),
            dng::fixture_with_magnification(800, 600, 1. + 0.001 * k, 1. - 0.0007 * k),
        )
        .unwrap();
    }
    let models = |out: &Path, extra: &[&str]| {
        let mut args = vec![arg(&shoot), "-o", arg(out), "--backend", "cpu"];
        args.extend(["--lateral-ca", "sequence"]);
        args.extend(extra);
        let result = run_ok(&args);
        let mut found: Vec<_> = walk(out)
            .into_iter()
            .map(|path| {
                let image = exr::prelude::read_first_flat_layer_from_file(&path).unwrap();
                let text = |key: &str| match &image.layer_data.attributes.other
                    [&exr::prelude::Text::from(key)]
                {
                    exr::meta::attribute::AttributeValue::Text(t) => t.to_string(),
                    other => panic!("{other:?}"),
                };
                assert_eq!(
                    text("vkraw/lateral-ca"),
                    "mosaic; sequence; radial; tile=100"
                );
                (path, text("vkraw/lateral-ca-model"))
            })
            .collect();
        found.sort();
        assert_eq!(found.len(), 3, "{}", stderr(&result));
        found.into_iter().map(|(_, m)| m).collect::<Vec<_>>()
    };
    // The sequence's frames (a/a.00000, a/a.00001) share one solve.
    let shared = models(&d.path().join("shared"), &[]);
    assert_eq!(shared[0], shared[1]);
    assert_ne!(shared[0], shared[2]);
    // Without sequences every frame is measured alone.
    let alone = models(&d.path().join("alone"), &["--no-sequences"]);
    assert_ne!(alone[0], alone[1]);
    assert_ne!(alone[0], alone[2]);
}

#[test]
fn recompress_subcommand_writes_dngs_with_baseline_exposure_and_sidecars() {
    let d = tempfile::tempdir().unwrap();
    let shoot = d.path().join("A001");
    fs::create_dir(&shoot).unwrap();
    for n in 1..=2 {
        fs::write(
            shoot.join(format!("A001_{n:04}.DNG")),
            dng::fixture_with_size(256, 256),
        )
        .unwrap();
    }
    fs::write(shoot.join("A001.wav"), b"RIFF0000WAVE").unwrap();
    fs::write(shoot.join("SPP_metadata.xmp"), b"<xmp/>").unwrap();
    fs::write(shoot.join(".DS_Store"), b"ignored").unwrap();

    let out = d.path().join("recompressed");
    let result = run_ok(&[
        "recompress",
        arg(&shoot),
        "-o",
        arg(&out),
        "-c",
        "lj92",
        "-b",
        "10",
        "--baseline-exposure",
        "-1.25",
        "-p",
        "2",
    ]);
    let log = stderr(&result);
    assert!(log.contains("2 ok"), "{log}");
    assert!(log.contains("sidecars: 2 copied"), "{log}");

    // Original DNG filenames (including uppercase .DNG) and recognized sidecars are preserved.
    let out1 = out.join("A001/A001_0001.DNG");
    let out2 = out.join("A001/A001_0002.DNG");
    assert!(out1.is_file(), "{log}");
    assert!(out2.is_file(), "{log}");
    assert!(out.join("A001/A001.wav").is_file());
    assert!(out.join("A001/SPP_metadata.xmp").is_file());
    assert!(!out.join("A001/.DS_Store").exists());

    // Output DNGs decode cleanly and carry the updated BaselineExposure.
    let decoded = vkraw_core::raw::load(&out1).unwrap();
    assert_eq!(
        (decoded.mosaic.size().width, decoded.mosaic.size().height),
        (256, 256)
    );
    assert!(
        (decoded.metadata.exposure_ev.unwrap() - (-1.25)).abs() < 1e-4,
        "{:?}",
        decoded.metadata.exposure_ev
    );

    // Sparse sibling on disk (`A001_0100.DNG` makes on-disk range sparse under MIN_FILL):
    // submitting only `0001` and `0002` must still be treated as partial and must NOT
    // copy unrelated directory-wide sidecars (`A001.wav`, `SPP_metadata.xmp`).
    fs::write(
        shoot.join("A001_0100.DNG"),
        dng::fixture_with_size(256, 256),
    )
    .unwrap();
    fs::write(shoot.join("A001_0001.xmp"), b"<frame1/>").unwrap();
    let sparse_out = d.path().join("sparse_partial");
    let sparse_res = run_ok(&[
        "recompress",
        arg(&shoot.join("A001_0001.DNG")),
        arg(&shoot.join("A001_0002.DNG")),
        "-o",
        arg(&sparse_out),
        "-c",
        "lj92",
        "-b",
        "10",
    ]);
    let sparse_log = stderr(&sparse_res);
    assert!(sparse_log.contains("2 ok"), "{sparse_log}");
    assert!(sparse_out.join("A001_0001.DNG").is_file(), "{sparse_log}");
    assert!(sparse_out.join("A001_0002.DNG").is_file(), "{sparse_log}");
    assert!(sparse_out.join("A001_0001.xmp").is_file(), "{sparse_log}");
    assert!(!sparse_out.join("A001.wav").exists(), "{sparse_log}");
    assert!(
        !sparse_out.join("SPP_metadata.xmp").exists(),
        "{sparse_log}"
    );

    // Recompressing an MLV clip writes numbered .dng frames.
    let clip_dir = d.path().join("clips");
    fs::create_dir(&clip_dir).unwrap();
    mlv::write_clip(&clip_dir.join("M001.MLV"), 2);
    let mlv_out = d.path().join("mlv_dngs");
    let mlv_res = run_ok(&[
        "recompress",
        arg(&clip_dir),
        "-o",
        arg(&mlv_out),
        "-c",
        "lj92",
        "-b",
        "12",
    ]);
    assert!(
        mlv_out.join("clips/M001/M001.01001.dng").is_file(),
        "{}",
        stderr(&mlv_res)
    );
    assert!(
        mlv_out.join("clips/M001/M001.01002.dng").is_file(),
        "{}",
        stderr(&mlv_res)
    );

    // `-- recompress` is not intercepted as the subcommand; it passes to develop.
    let escaped = run(&["--", "recompress"]);
    assert!(!escaped.status.success());
    let escaped_err = stderr(&escaped);
    assert!(
        !escaped_err.contains("vkraw recompress"),
        "expected develop error, got: {escaped_err}"
    );

    // Root develop `--format dng` is rejected (users must use `vkraw recompress`).
    let bad_fmt = run(&[
        arg(&out1),
        "--format",
        "dng",
        "-o",
        arg(&d.path().join("nope")),
    ]);
    assert!(!bad_fmt.status.success());
    assert!(!d.path().join("nope").exists());
}

#[test]
fn gui_subcommand_help_and_headless_fallback() {
    let cli_help = String::from_utf8_lossy(&run_ok(&["--help"]).stdout).into_owned();
    assert!(
        cli_help.contains("vkraw gui"),
        "CLI help should mention `vkraw gui`, got:\n{cli_help}"
    );

    #[cfg(feature = "gui")]
    {
        let gui_help = Command::new(env!("CARGO_BIN_EXE_vkraw"))
            .args(["gui", "--help"])
            .env_remove("DISPLAY")
            .env_remove("WAYLAND_DISPLAY")
            .output()
            .unwrap();
        assert!(gui_help.status.success(), "{}", stderr(&gui_help));
        let out = String::from_utf8_lossy(&gui_help.stdout);
        assert!(
            out.contains("vkraw gui [--output DIR]"),
            "unexpected gui --help output:\n{out}"
        );
    }

    #[cfg(target_os = "linux")]
    {
        let headless = Command::new(env!("CARGO_BIN_EXE_vkraw"))
            .env_remove("DISPLAY")
            .env_remove("WAYLAND_DISPLAY")
            .output()
            .unwrap();
        assert!(headless.status.success(), "{}", stderr(&headless));
        let out = String::from_utf8_lossy(&headless.stdout);
        assert!(
            out.contains("Develop camera RAW files"),
            "expected CLI help without DISPLAY/WAYLAND_DISPLAY, got:\n{out}"
        );
    }
}

fn walk(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).unwrap().flatten() {
        if entry.path().is_dir() {
            out.extend(walk(&entry.path()));
        } else {
            out.push(entry.path());
        }
    }
    out
}

#[test]
fn manual_lists_public_options_for_each_command() {
    let manual = include_str!("../../../docs/src/reference/cli.md");
    let (intro, reference) = manual.split_once("## Output and naming").unwrap();
    let (develop, recompress) = reference.split_once("## Recompress subcommand").unwrap();
    for (args, section) in [
        (&["--help"][..], develop),
        (&["recompress", "--help"][..], recompress),
        #[cfg(feature = "gui")]
        (&["gui", "--help"][..], intro),
    ] {
        let help = String::from_utf8(run_ok(args).stdout).unwrap();
        for line in help.lines() {
            let mut words = line.split_whitespace();
            let Some(first) = words.next() else { continue };
            let flag = if first.ends_with(',') && first.starts_with('-') {
                words.next().unwrap_or_default()
            } else {
                first
            };
            if flag.starts_with("--") && !matches!(flag, "--help" | "--version") {
                assert!(
                    section.split([' ', '`', '\n']).any(|word| word == flag),
                    "missing {flag} in reference for {args:?}"
                );
            }
        }
    }
}
