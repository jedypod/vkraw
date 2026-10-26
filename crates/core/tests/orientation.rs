//! Orientation applied at normalize against the former encode-time gather.
//! Rotating the mosaic first changes tie-breaks and summation order in
//! directional algorithms, so pixels match within a scene-linear tolerance;
//! geometry (size, crop, CFA pattern) matches exactly, and orientation 1,
//! which involves no transform, matches bit for bit.
#[path = "../../../tests/support/dng.rs"]
#[allow(dead_code)]
mod dng;
use vkraw_core::{
    algorithms,
    develop::{self, CfaMode, CropMode, DevelopOptions, DevelopedFrame, DevelopedPixels},
    image::{CfaKind, OrientOptions, Orientation, Size},
    raw,
};

const FUJI: &str = "GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG";

const IGNORE: OrientOptions = OrientOptions {
    ignore_metadata: true,
};

fn load(path: &std::path::Path, orient: OrientOptions) -> raw::RawFrame {
    match raw::decode(path, true, orient).unwrap() {
        raw::Decoded::Cfa(frame) => frame,
        raw::Decoded::Rgb(_) => panic!("Bayer fixture"),
    }
}
fn rgb(frame: &DevelopedFrame) -> &vkraw_core::image::RgbImage<vkraw_core::image::Linear> {
    match &frame.pixels {
        DevelopedPixels::Rgb(rgb) => rgb,
        _ => panic!("f32 RGB expected"),
    }
}
/// Output sample (x, y) of `frame` as the old encoder wrote it: the crop of
/// the sensor-layout development, gathered through `o`.
fn rotated_after(frame: &DevelopedFrame, o: Orientation, x: usize, y: usize) -> [f32; 3] {
    let crop = frame.crop;
    let (sx, sy) = o.source_pixel(x, y, Size::new(crop.width, crop.height).unwrap());
    rgb(frame).get(crop.x + sx, crop.y + sy)
}

/// A fixture with smooth, coloured scene content: soft gradients, a blurred
/// diagonal edge and different levels per CFA colour, in sensor code values.
fn scene(w: u32, h: u32, orientation: u16) -> Vec<u8> {
    let file = dng::fixture_with_orientation(w, h, [2, 1], [w - 4, h - 3], orientation);
    paint(file, w, h)
}
/// The same scene on an X-Trans sensor. The active area starts on a tile
/// boundary: rawler shifts a DNG's CFA by the active-area offset in the
/// wrong direction, which only a multiple of the period hides.
fn xtrans_scene(w: u32, h: u32, orientation: u16) -> Vec<u8> {
    let tile: Vec<u8> = FUJI
        .bytes()
        .map(|c| match c {
            b'R' => 0,
            b'G' => 1,
            _ => 2,
        })
        .collect();
    let file = dng::fixture_with_cfa(w, h, [6, 6], [w - 12, h - 9], orientation, &tile);
    paint(file, w, h)
}
fn paint(mut file: Vec<u8>, w: u32, h: u32) -> Vec<u8> {
    let start = file.len() - (w * h * 2) as usize;
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32, y as f32);
            let edge = 1. / (1. + (-(fx - 0.7 * fy - 12.) / 2.5).exp());
            let shade = 0.5 + 0.25 * (fx / 9.).sin() * (fy / 11.).cos();
            // BGGR at the active origin (1, 1): colour by sensor site parity.
            let gain = [1.0, 0.7, 0.7, 0.45][((y as usize + 1) % 2) * 2 + (x as usize + 1) % 2];
            let code = 400. + 4800. * gain * (0.3 * shade + 0.7 * edge * shade);
            let i = start + ((y * w + x) * 2) as usize;
            file[i..i + 2].copy_from_slice(&(code as u16).to_le_bytes());
        }
    }
    file
}

#[test]
fn rotate_first_matches_rotate_after_for_every_orientation_and_algorithm() {
    let dir = tempfile::tempdir().unwrap();
    let (w, h) = (61u32, 46u32);
    let mut worst = Vec::new();
    for recorded in 1..=8u16 {
        let path = dir.path().join(format!("o{recorded}.DNG"));
        std::fs::write(&path, scene(w, h, recorded)).unwrap();
        let o = Orientation(recorded as u8);
        // Half-size output is checked on even frames below: on odd frames
        // its 2x2 blocks do not map onto blocks under rotation.
        for algorithm in algorithms::REGISTRY
            .into_iter()
            .filter(|a| a.descriptor().downsample == 1 && a.descriptor().cfa == CfaKind::Bayer)
        {
            for crop in [CropMode::Full, CropMode::ActiveArea, CropMode::Default] {
                let options = DevelopOptions {
                    algorithm: algorithms::configure(algorithm, &algorithm.setting_values())
                        .unwrap(),
                    crop,
                    ..Default::default()
                };
                let after = develop::develop_cpu(load(&path, IGNORE), &options).unwrap();
                let first =
                    develop::develop_cpu(load(&path, OrientOptions::default()), &options).unwrap();
                let size = Size::new(after.crop.width, after.crop.height).unwrap();
                let out = o.output_size(size);
                assert_eq!(
                    (first.crop.width, first.crop.height),
                    (out.width, out.height)
                );
                for key in ["source-crop", "source-active-area", "output-crop"] {
                    assert_eq!(first.metadata[key], after.metadata[key], "{key}");
                }
                assert_eq!(first.metadata["source-orientation"], recorded.to_string());
                assert_eq!(first.metadata["applied-orientation"], recorded.to_string());
                assert_eq!(after.metadata["applied-orientation"], "1");
                let (mut max, mut sum, mut n) = (0f64, 0f64, 0usize);
                for y in 0..out.height {
                    for x in 0..out.width {
                        let a = rgb(&first).get(first.crop.x + x, first.crop.y + y);
                        let b = rotated_after(&after, o, x, y);
                        for c in 0..3 {
                            let d = (f64::from(a[c]) - f64::from(b[c])).abs()
                                / f64::from(b[c]).abs().max(1.);
                            max = max.max(d);
                            sum += d * d;
                            n += 1;
                        }
                    }
                }
                if recorded == 1 {
                    assert_eq!(max, 0., "{} orientation 1 is untouched", algorithm.name());
                }
                worst.push((
                    max,
                    (sum / n as f64).sqrt(),
                    algorithm.name(),
                    recorded,
                    crop.name(),
                ));
            }
        }
    }
    for name in algorithms::REGISTRY
        .into_iter()
        .filter(|a| a.descriptor().downsample == 1 && a.descriptor().cfa == CfaKind::Bayer)
        .map(|a| a.name())
    {
        let max = worst
            .iter()
            .filter(|w| w.2 == name)
            .map(|w| w.0)
            .fold(0., f64::max);
        let rms = worst
            .iter()
            .filter(|w| w.2 == name)
            .map(|w| w.1)
            .fold(0., f64::max);
        // Every algorithm's stencils are symmetric under the rectangle's
        // symmetries, so only float summation order differs.
        let (max_bound, rms_bound) = (1e-5, 1e-6);
        assert!(
            max <= max_bound && rms <= rms_bound,
            "{name}: max {max:.3e} rms {rms:.3e}"
        );
    }
}

/// The X-Trans algorithm's stencils are symmetric under the rectangle's
/// symmetries too, and the tile is re-anchored by the orientation.
#[test]
fn xtrans_rotate_first_matches_rotate_after_for_every_orientation() {
    let dir = tempfile::tempdir().unwrap();
    let (w, h) = (67u32, 52u32);
    // The default (DMOD-X through the Bayer default's fallback) and hq off.
    let variants = [
        ("hq", DevelopOptions::default()),
        (
            "fast",
            DevelopOptions {
                algorithm: algorithms::configure(&algorithms::DMODX, &[0.]).unwrap(),
                ..Default::default()
            },
        ),
    ];
    for recorded in 1..=8u16 {
        let path = dir.path().join(format!("x{recorded}.DNG"));
        std::fs::write(&path, xtrans_scene(w, h, recorded)).unwrap();
        let o = Orientation(recorded as u8);
        let runs = variants
            .iter()
            .flat_map(|v| [CropMode::Full, CropMode::ActiveArea].map(|crop| (v, crop)));
        for ((variant, options), crop) in runs {
            let options = DevelopOptions {
                crop,
                ..options.clone()
            };
            let after = develop::develop_cpu(load(&path, IGNORE), &options).unwrap();
            let first =
                develop::develop_cpu(load(&path, OrientOptions::default()), &options).unwrap();
            assert_eq!(first.metadata["algorithm"], "dmodx");
            let size = Size::new(after.crop.width, after.crop.height).unwrap();
            let out = o.output_size(size);
            assert_eq!(
                (first.crop.width, first.crop.height),
                (out.width, out.height)
            );
            let (mut max, mut sum, mut n) = (0f64, 0f64, 0usize);
            for y in 0..out.height {
                for x in 0..out.width {
                    let a = rgb(&first).get(first.crop.x + x, first.crop.y + y);
                    let b = rotated_after(&after, o, x, y);
                    for c in 0..3 {
                        let d = (f64::from(a[c]) - f64::from(b[c])).abs()
                            / f64::from(b[c]).abs().max(1.);
                        max = max.max(d);
                        sum += d * d;
                        n += 1;
                    }
                }
            }
            let rms = (sum / n as f64).sqrt();
            if recorded == 1 {
                assert_eq!(max, 0., "orientation 1 is untouched");
            }
            assert!(
                max <= 1e-5 && rms <= 1e-6,
                "{variant} orientation {recorded} {}: max {max:.3e} rms {rms:.3e}",
                crop.name()
            );
        }
    }
}

/// On even frames every 2x2 block maps onto a block under all eight
/// orientations, so half-size output rotated first is exact.
#[test]
fn half_size_output_is_exact_under_every_orientation_on_even_frames() {
    let dir = tempfile::tempdir().unwrap();
    let options = DevelopOptions {
        algorithm: algorithms::configure(&algorithms::HALF, &[]).unwrap(),
        crop: CropMode::Full,
        ..Default::default()
    };
    for recorded in 1..=8u16 {
        let path = dir.path().join(format!("o{recorded}.DNG"));
        std::fs::write(&path, scene(60, 46, recorded)).unwrap();
        let o = Orientation(recorded as u8);
        let after = develop::develop_cpu(load(&path, IGNORE), &options).unwrap();
        let first = develop::develop_cpu(load(&path, OrientOptions::default()), &options).unwrap();
        assert_eq!((after.crop.width, after.crop.height), (30, 23));
        let out = o.output_size(Size::new(30, 23).unwrap());
        assert_eq!(
            (first.crop.width, first.crop.height),
            (out.width, out.height)
        );
        assert_eq!(first.metadata["output-scale"], "1/2");
        for y in 0..out.height {
            for x in 0..out.width {
                assert_eq!(
                    rgb(&first).get(x, y),
                    rotated_after(&after, o, x, y),
                    "o{recorded} ({x},{y})"
                );
            }
        }
    }
}

#[test]
fn cfa_exports_keep_their_layout_and_pattern() {
    let dir = tempfile::tempdir().unwrap();
    for recorded in 1..=8u16 {
        let path = dir.path().join(format!("o{recorded}.DNG"));
        std::fs::write(
            &path,
            dng::fixture_with_orientation(9, 7, [0, 0], [8, 6], recorded),
        )
        .unwrap();
        let o = Orientation(recorded as u8);
        for layout in [None]
            .into_iter()
            .chain(vkraw_core::image::BayerPattern::ALL.map(Some))
        {
            for crop in [CropMode::Full, CropMode::ActiveArea] {
                let options = DevelopOptions {
                    cfa: Some(CfaMode::Normalized),
                    cfa_layout: layout,
                    white_balance: vkraw_core::color::camera::WhiteBalance::None,
                    crop,
                    ..Default::default()
                };
                let first =
                    develop::develop_cpu(load(&path, OrientOptions::default()), &options).unwrap();
                if let Some(layout) = layout {
                    // Conformed in output orientation: the export starts with
                    // `layout`, trimming at most one photosite per edge.
                    let plain = develop::develop_cpu(
                        load(&path, OrientOptions::default()),
                        &DevelopOptions {
                            cfa_layout: None,
                            ..options.clone()
                        },
                    )
                    .unwrap();
                    assert_eq!(first.metadata["cfa-pattern"], layout.name());
                    let (a, b) = (first.crop, plain.crop);
                    assert!(a.x >= b.x && a.x <= b.x + 1 && a.y >= b.y && a.y <= b.y + 1);
                    assert!(a.x + a.width <= b.x + b.width && a.x + a.width + 1 >= b.x + b.width);
                    assert!(
                        a.y + a.height <= b.y + b.height && a.y + a.height + 1 >= b.y + b.height
                    );
                    continue;
                }
                let after = develop::develop_cpu(load(&path, IGNORE), &options).unwrap();
                for key in ["source-crop", "output-crop"] {
                    assert_eq!(
                        first.metadata[key], after.metadata[key],
                        "{key} o{recorded}"
                    );
                }
                let (DevelopedPixels::Cfa { plane: a, .. }, DevelopedPixels::Cfa { plane: b, .. }) =
                    (&first.pixels, &after.pixels)
                else {
                    panic!("CFA exports")
                };
                let size = Size::new(after.crop.width, after.crop.height).unwrap();
                let out = o.output_size(size);
                assert_eq!(
                    (first.crop.width, first.crop.height),
                    (out.width, out.height)
                );
                for y in 0..out.height {
                    for x in 0..out.width {
                        let (sx, sy) = o.source_pixel(x, y, size);
                        assert_eq!(
                            a.get(first.crop.x + x, first.crop.y + y),
                            b.get(after.crop.x + sx, after.crop.y + sy)
                        );
                    }
                }
            }
        }
    }
}
