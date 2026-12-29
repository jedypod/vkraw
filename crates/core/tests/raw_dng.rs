//! A hand-written uncompressed DNG fixture, independent of rawler's writer.
//! Exercises linearization, odd sensor size, active-area CFA origin, repeating
//! black levels, black deltas, as-shot neutral, crop and EXIF orientation.
use vkraw_core::{
    image::{BayerPattern, CfaPattern, OrientOptions, Orientation, Rect, Size, XTransPattern},
    raw,
};
#[path = "../../../tests/support/dng.rs"]
mod dng;
use dng::{fixture, fixture_with_cfa, fixture_with_orientation};
fn sensor_layout(path: &std::path::Path) -> raw::RawFrame {
    let ignore = OrientOptions {
        ignore_metadata: true,
    };
    match raw::decode(path, raw::Normalize::Yes, ignore).unwrap() {
        raw::Decoded::Cfa(frame) => frame,
        _ => panic!("Bayer fixture"),
    }
}
#[test]
fn dimension_probe_uses_dng_contents_without_decoding_samples() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("metadata-only.NEF");
    let mut bytes = fixture();
    // Keep every metadata tag but omit the entire sample strip. The filename
    // deliberately claims another format; decoder selection follows contents.
    bytes.truncate(bytes.len() - 5 * 5 * 2);
    std::fs::write(&path, bytes).unwrap();
    assert_eq!(
        raw::probe(&path).unwrap(),
        Some(raw::Probed {
            size: vkraw_core::image::Size::new(5, 5).unwrap(),
            layout: raw::Layout::Mosaic,
        })
    );
    assert!(raw::load(&path).is_err());
}
#[test]
fn decode_dng_preserves_linear_samples_and_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("synthetic.DNG");
    std::fs::write(&path, fixture()).unwrap();
    let size = raw::probe(&path).unwrap().unwrap().size;
    assert_eq!((size.width, size.height), (5, 5));
    // Sensor layout: the recorded orientation is ignored.
    let frame = sensor_layout(&path);
    assert_eq!(frame.mosaic.pattern, BayerPattern::Bggr);
    assert_eq!(frame.source_orientation.0, 6);
    assert_eq!(frame.applied_orientation, Orientation::IDENTITY);
    assert_eq!(
        (
            frame.crop.x,
            frame.crop.y,
            frame.crop.width,
            frame.crop.height
        ),
        (1, 1, 4, 4)
    );
    let delta_h = [0., 0.25, -0.25, 0.5];
    let delta_v = [0., 1., 0., 2.];
    let scale = 8191. - 69.5;
    for y in 1..5 {
        for x in 1..5 {
            let black = [64., 65., 66., 67.][((y - 1) % 2) * 2 + (x - 1) % 2]
                + delta_h[x - 1]
                + delta_v[y - 1];
            let decoded = ((16 + (y * 5 + x) * 211) / 100 * 200) as f32;
            let expected = (decoded - black) / scale;
            assert!(
                (frame.mosaic.samples()[y * 5 + x] - expected).abs() < 1e-7,
                "({x},{y}): {} vs {expected}",
                frame.mosaic.samples()[y * 5 + x]
            );
        }
    }
    assert!(frame.mosaic.samples()[0] < 0.);
    assert!(frame.mosaic.samples()[24] > 1.);
    assert_eq!(frame.metadata.tags[&50728], [0.5, 1., 2. / 3.]);
    // By default normalize writes the recorded orientation in the same pass:
    // samples, pattern and rectangles all move together.
    let oriented = raw::load(&path).unwrap();
    let o = Orientation(6);
    let size = Size::new(5, 5).unwrap();
    assert_eq!(oriented.applied_orientation, o);
    assert_eq!(
        oriented.mosaic.pattern,
        frame.mosaic.pattern.oriented(o, size)
    );
    assert_eq!(oriented.crop, o.rect(frame.crop, size));
    assert_eq!(oriented.active_area, o.rect(frame.active_area, size));
    for y in 0..5 {
        for x in 0..5 {
            let (sx, sy) = o.source_pixel(x, y, size);
            assert_eq!(
                oriented.mosaic.samples()[y * 5 + x],
                frame.mosaic.samples()[sy * 5 + sx]
            );
        }
    }
}

#[test]
fn every_recorded_orientation_is_applied_at_decode_or_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let size = Size::new(7, 5).unwrap();
    let mut reference = None;
    for recorded in 1..=8 {
        let path = dir.path().join(format!("o{recorded}.DNG"));
        std::fs::write(
            &path,
            fixture_with_orientation(7, 5, [0, 0], [6, 4], recorded),
        )
        .unwrap();
        let sensor = sensor_layout(&path);
        // Ignoring the metadata gives the same frame for every recorded value.
        let reference = reference.get_or_insert_with(|| {
            (
                sensor.mosaic.samples().to_vec(),
                sensor.mosaic.pattern,
                sensor.crop,
                sensor.active_area,
            )
        });
        assert_eq!(sensor.mosaic.samples(), reference.0.as_slice());
        assert_eq!(
            (sensor.mosaic.pattern, sensor.crop, sensor.active_area),
            (reference.1, reference.2, reference.3)
        );
        let o = Orientation(recorded as u8);
        let frame = raw::load(&path).unwrap();
        assert_eq!(frame.source_orientation, o);
        assert_eq!(frame.mosaic.size(), o.output_size(size));
        assert_eq!(
            frame.mosaic.pattern,
            sensor.mosaic.pattern.oriented(o, size)
        );
        assert_eq!(frame.crop, o.rect(sensor.crop, size));
        assert_eq!(frame.active_area, o.rect(sensor.active_area, size));
        assert_eq!(frame.clipping, sensor.clipping);
        let out = o.output_size(size);
        for y in 0..out.height {
            for x in 0..out.width {
                let (sx, sy) = o.source_pixel(x, y, size);
                assert_eq!(
                    frame.mosaic.samples()[y * out.width + x],
                    sensor.mosaic.samples()[sy * size.width + sx]
                );
            }
        }
    }
}

#[test]
fn export_coverage_supports_full_and_active_area_after_demosaic() {
    use vkraw_core::{
        develop::{self, CropMode, DevelopOptions},
        encoding::{self, ExrCompression, ExrSettings},
    };
    let dir = tempfile::tempdir().unwrap();
    for orientation in 1..=8 {
        let path = dir.path().join(format!("synthetic-{orientation}.DNG"));
        std::fs::write(
            &path,
            fixture_with_orientation(5, 5, [0, 0], [4, 4], orientation),
        )
        .unwrap();
        let o = Orientation(orientation as u8);
        let mut options = DevelopOptions {
            crop: CropMode::Full,
            ..Default::default()
        };
        let full_frame = raw::load(&path).unwrap();
        let full = develop::develop_cpu(full_frame, &options).unwrap();
        assert_eq!(full.crop, Rect::full(Size::new(5, 5).unwrap()));
        options.crop = CropMode::ActiveArea;
        let active_frame = raw::load(&path).unwrap();
        let active = develop::develop_cpu(active_frame, &options).unwrap();
        let sensor_active = Rect {
            x: 1,
            y: 1,
            width: 4,
            height: 4,
        };
        assert_eq!(active.crop, o.rect(sensor_active, Size::new(5, 5).unwrap()));
        // Both modes develop the whole mosaic; only the crop differs. The
        // samples do not match: cropped modes mirror the active area into
        // the masked border before interpolating, while Full keeps the
        // border as decoded (see metadata.rs).
        assert_eq!(rgb(&full).size(), rgb(&active).size());
        for (name, frame, width) in [("full", full, 5), ("active", active, 4)] {
            let output = dir.path().join(format!("{name}-{orientation}.exr"));
            encoding::write(
                &output,
                rgb(&frame),
                frame.crop,
                &ExrSettings {
                    compression: ExrCompression::Zip,
                    ..Default::default()
                },
                &frame.metadata,
                None,
            )
            .unwrap();
            let decoded = exr::prelude::read_first_rgba_layer_from_file(
                &output,
                move |size, _| {
                    assert_eq!(size, exr::prelude::Vec2(width, width));
                },
                |_, _, _: (f32, f32, f32, f32)| {},
            )
            .unwrap();
            assert_eq!(
                decoded.layer_data.attributes.other
                    [&exr::prelude::Text::from("vkraw/output-crop-mode")],
                exr::prelude::AttributeValue::Text(exr::prelude::Text::from(if name == "full" {
                    "none"
                } else {
                    "active"
                }))
            );
        }
    }
}

fn rgb(
    frame: &vkraw_core::develop::DevelopedFrame,
) -> &vkraw_core::image::RgbImage<vkraw_core::image::Linear> {
    match &frame.pixels {
        vkraw_core::develop::DevelopedPixels::Rgb(rgb) => rgb,
        _ => panic!("expected RGB"),
    }
}

#[test]
fn xtrans_dng_loads_its_6x6_pattern_normalized_and_oriented() {
    const FUJI: &str = "GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG";
    let tile: Vec<u8> = FUJI
        .bytes()
        .map(|b| match b {
            b'R' => 0,
            b'G' => 1,
            _ => 2,
        })
        .collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("xtrans.DNG");
    std::fs::write(&path, fixture_with_cfa(13, 11, [0, 0], [12, 10], 6, &tile)).unwrap();
    let sensor = sensor_layout(&path);
    // The DNG pattern is relative to the active-area origin, (1, 1); rawler
    // re-anchors it at the sensor origin, so the tile is seen at (1, 1).
    let fuji = CfaPattern::XTrans(XTransPattern::from_name(FUJI).unwrap());
    assert_eq!(sensor.mosaic.pattern.shifted(1, 1), fuji);
    // Repeating 2x2 black levels, relative to the active area in the file and
    // re-anchored at the sensor origin by rawler; no deltas.
    let black = |x: usize, y: usize| [64., 65., 66., 67.][((y - 1) % 2) * 2 + (x - 1) % 2];
    let scale = 8191. - 67.;
    let mut clipping = [f32::INFINITY; 3];
    for y in 1..11 {
        for x in 1..13 {
            let decoded = ((16 + ((y * 13 + x) % 25) * 211) / 100 * 200) as f32;
            let expected = (decoded - black(x, y)) / scale;
            let sample = sensor.mosaic.samples()[y * 13 + x];
            assert!(
                (sample - expected).abs() < 1e-7,
                "({x},{y}): {sample} vs {expected}"
            );
            let c = sensor.mosaic.pattern.channel(x, y);
            clipping[c] = clipping[c].min((8191. - black(x, y)) / scale);
        }
    }
    assert_eq!(sensor.clipping, clipping);
    let frame = raw::load(&path).unwrap();
    let (o, size) = (Orientation(6), Size::new(13, 11).unwrap());
    assert_eq!(
        frame.mosaic.pattern,
        sensor.mosaic.pattern.oriented(o, size)
    );
    let out = o.output_size(size);
    for y in 0..out.height {
        for x in 0..out.width {
            let (sx, sy) = o.source_pixel(x, y, size);
            assert_eq!(
                frame.mosaic.samples()[y * out.width + x],
                sensor.mosaic.samples()[sy * 13 + sx]
            );
            assert_eq!(
                frame.mosaic.pattern.channel(x, y),
                sensor.mosaic.pattern.channel(sx, sy)
            );
        }
    }
}

#[test]
fn linearization_table_uses_exact_lookup_without_dither_bias() {
    use rawler::{
        CFA, RawImage,
        dng::{
            CompressionParams, CropMode, DNG_VERSION_V1_4, DngCompression,
            DngPhotometricConversion, writer::DngWriter,
        },
        pixarray::PixU16,
        rawimage::{BlackLevel, CFAConfig, RawPhotometricInterpretation, WhiteLevel},
    };
    use std::io::Cursor;

    let (w, h) = (64, 4);
    let mut cam = rawler::decoders::Camera::new();
    cam.cfa = CFA::new("RGGB");
    // 10-bit stored codes with an identity unit-step region around black=256
    // (table[39..=41] = [255, 256, 257]), where rawler's dither shifts ~75% of
    // code-40 pixels down to 255.
    let mut table: Vec<u16> = (0..1024u16).map(|c| 216 + c).collect();
    table[1023] = 4095;
    let pixels = vec![40u16; w * h];
    let mut img = RawImage::new(
        cam.clone(),
        PixU16::new_with(pixels, w, h),
        1,
        [1.0, 1.0, 1.0, f32::NAN],
        RawPhotometricInterpretation::Cfa(CFAConfig::new_from_camera(&cam)),
        Some(BlackLevel::new(&[256u32, 256, 256, 256], 2, 2, 1)),
        Some(WhiteLevel::new(vec![4095])),
        false,
    );
    img.bps = 10;
    img.linearization_table = Some(table);

    let mut buf = Cursor::new(Vec::new());
    let mut writer = DngWriter::new(&mut buf, DNG_VERSION_V1_4).unwrap();
    writer.load_base_tags(&img).unwrap();
    let mut frame = writer.subframe_on_root(0);
    frame
        .raw_image(
            &img,
            CropMode::None,
            DngCompression::Lossless,
            DngPhotometricConversion::Original,
            &CompressionParams::default(),
        )
        .unwrap();
    frame.finalize().unwrap();
    writer.close().unwrap();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unit-step-lut.DNG");
    std::fs::write(&path, buf.into_inner()).unwrap();

    let decoded = sensor_layout(&path);
    assert!(
        decoded.mosaic.samples().iter().all(|&s| s == 0.0),
        "every code-40 pixel must decode to exact 0.0 (256 - 256), got range [{}, {}]",
        decoded
            .mosaic
            .samples()
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min),
        decoded
            .mosaic
            .samples()
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max),
    );
}
