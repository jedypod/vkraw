//! The command line and the GUI's application service export the same
//! pixels and metadata for equivalent settings.
#[path = "../../../tests/support/dng.rs"]
#[allow(dead_code)]
mod dng;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};
use vkraw_app::{
    coordinator::{Coordinator, Event, ExportEvent, RunKind, RunSpec},
    queue::{Added, Candidate, Queue},
    registry::Registries,
    settings::{BackendChoice, Existing, GamutMode, Mode, SampleType, Settings, WhiteBalanceMode},
};

type Pixels = Vec<(f32, f32, f32)>;
fn read(path: &Path) -> (Pixels, BTreeMap<String, String>) {
    let image = exr::prelude::read_first_rgba_layer_from_file(
        path,
        |size, _| (vec![(0f32, 0f32, 0f32); size.0 * size.1], size.0),
        |(pixels, width), p, (r, g, b, _): (f32, f32, f32, f32)| {
            pixels[p.1 * *width + p.0] = (r, g, b);
        },
    )
    .unwrap();
    let metadata = image
        .layer_data
        .attributes
        .other
        .iter()
        .filter_map(|(k, v)| match v {
            exr::prelude::AttributeValue::Text(t) => Some((k.to_string(), t.to_string())),
            _ => None,
        })
        .collect();
    (image.layer_data.channel_data.pixels.0, metadata)
}
/// Export `input` into the folder `output`; returns the written file.
fn gui_export(input: &Path, output: &Path, settings: &Settings) -> PathBuf {
    let mut queue = Queue::new();
    let path = input.canonicalize().unwrap();
    let Added::New(id) = queue.add(Candidate {
        source: path.clone().into(),
        located: path,
    }) else {
        panic!()
    };
    let coordinator = Coordinator::new(|| {});
    coordinator
        .submit(RunSpec {
            id: 1,
            kind: RunKind::Selection,
            frames: vec![(id, queue.input(id).unwrap())],
            sequences: queue.sequences().to_vec(),
            sequence_anchors: Vec::new(),
            directory: output.to_owned(),
            effective: settings.resolve(&Registries::BUILTIN).unwrap(),
            lateral_ca_source: None,
        })
        .ok()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        match coordinator.try_event() {
            Some(Event::Export(ExportEvent::Finished { summary, .. })) => {
                assert_eq!(summary.succeeded, 1, "{summary:?}");
                return output.join("frame.exr");
            }
            Some(Event::Export(ExportEvent::Rejected { message, .. })) => panic!("{message}"),
            Some(_) => {}
            None => {
                assert!(Instant::now() < deadline, "timed out");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

#[test]
fn command_line_and_gui_exports_decode_identically() {
    let d = tempfile::tempdir().unwrap();
    let input = d.path().join("frame.dng");
    std::fs::write(&input, dng::fixture_with_size(40, 30)).unwrap();
    let base = Settings {
        backend: BackendChoice::Cpu,
        threads: Some(2),
        existing: Existing::Replace,
        sample_type: SampleType::Float,
        compression: "piz".into(),
        ..Default::default()
    };
    let mut developed = base.clone();
    developed.algorithm = "gdwi".into();
    developed.white_balance.mode = WhiteBalanceMode::Kelvin;
    developed.white_balance.kelvin = 5600.;
    developed.white_balance.tint = 0.002;
    developed.gamut.mode = GamutMode::Builtin;
    developed.gamut.builtin = "rec2020".into();
    developed.set_highlight_value("rhi", "extrapolate", 2.);
    developed.hot_pixels = true;
    developed.hot_pixel_threshold = 0.03;
    developed.hot_pixel_color_difference = false;
    let mut cfa = base.clone();
    cfa.mode = Mode::Cfa;
    cfa.cfa_level = 3;
    cfa.white_balance.mode = WhiteBalanceMode::Kelvin;
    cfa.white_balance.kelvin = 4300.;
    cfa.cfa_layout = Some("GBRG".into());
    let cases: [(&str, &[&str], &Settings); 2] = [
        (
            "developed",
            &[
                "-a",
                "gdwi",
                "-w",
                "5600k",
                "-t",
                "0.002",
                "-g",
                "rec2020",
                "--rhi-extrapolate",
                "2",
                "--hot-pixels",
                "--hot-pixel-color-difference",
                "false",
                "--hot-pixel-threshold",
                "0.03",
            ],
            &developed,
        ),
        (
            "cfa",
            &["--cfa=3", "-w", "4300k", "--cfa-layout", "GBRG"],
            &cfa,
        ),
    ];
    for (name, args, settings) in cases {
        let cli_out = d.path().join(format!("{name}-cli.exr"));
        let gui_out = d.path().join(format!("{name}-gui"));
        let result = Command::new(env!("CARGO_BIN_EXE_vkraw"))
            .arg(&input)
            .args(["-o"])
            .arg(&cli_out)
            .args([
                "--backend",
                "cpu",
                "--threads",
                "2",
                "--sample-type",
                "float",
                "--compression",
                "piz",
                "-O",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let gui_out = gui_export(&input, &gui_out, settings);
        let (cli_pixels, cli_meta) = read(&cli_out);
        let (gui_pixels, gui_meta) = read(&gui_out);
        assert_eq!(cli_pixels, gui_pixels, "{name} pixels");
        assert_eq!(cli_meta, gui_meta, "{name} metadata");
    }
}

#[test]
fn sequence_detection_renames_frames_and_bypass_keeps_names_with_identical_pixels() {
    let d = tempfile::tempdir().unwrap();
    let source = d.path().join("take");
    std::fs::create_dir(&source).unwrap();
    let names = ["clip_000001", "clip_2", "clip_000003"];
    // The default sequence name (starting at 1001) with sequences detected.
    let renamed = ["clip.01001", "clip.01002", "clip.01003"];
    for name in names {
        std::fs::write(
            source.join(format!("{name}.DNG")),
            dng::fixture_with_size(40, 30),
        )
        .unwrap();
    }
    for enabled in [true, false] {
        let output = d.path().join(if enabled { "enabled" } else { "disabled" });
        let mut command = Command::new(env!("CARGO_BIN_EXE_vkraw"));
        command.arg(&source).arg("-o").arg(&output).args([
            "--backend",
            "cpu",
            "--threads",
            "2",
            "--cfa=2",
            "--sample-type",
            "float",
            "--compression",
            "piz",
        ]);
        if !enabled {
            command.arg("--no-sequences");
        }
        let result = command.output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{stderr}");
        assert_eq!(
            stderr.contains("Detected 1 image sequence(s), 3 frames"),
            enabled,
            "{stderr}"
        );
        // A detected sequence takes its folder's place, named after it.
        let folder = if enabled { "clip" } else { "take" };
        for name in if enabled { renamed } else { names } {
            assert!(output.join(folder).join(format!("{name}.exr")).is_file());
        }
    }
    for (name, renamed) in names.iter().zip(renamed) {
        assert_eq!(
            read(&d.path().join(format!("enabled/clip/{renamed}.exr"))),
            read(&d.path().join(format!("disabled/take/{name}.exr")))
        );
    }
}
