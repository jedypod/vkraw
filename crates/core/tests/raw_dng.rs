//! A hand-written uncompressed DNG fixture, independent of rawler's writer.
//! Exercises linearization, odd sensor size, active-area CFA origin, repeating
//! black levels, black deltas, as-shot neutral, crop and EXIF orientation.
use vkdemosaic_core::{image::BayerPattern, raw};
fn words(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn longs(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn rationals(values: &[(i32, i32)]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|(n, d)| n.to_le_bytes().into_iter().chain(d.to_le_bytes()))
        .collect()
}
fn fixture() -> Vec<u8> {
    let mut tags = vec![
        (254, 4, 1, longs(&[0])),
        (256, 4, 1, longs(&[5])),
        (257, 4, 1, longs(&[5])),
        (258, 3, 1, words(&[16])),
        (259, 3, 1, words(&[1])),
        (262, 3, 1, words(&[32803])),
        (271, 2, 10, b"Synthetic\0".to_vec()),
        (272, 2, 6, b"Bayer\0".to_vec()),
        (273, 4, 1, longs(&[0])),
        (274, 3, 1, words(&[6])),
        (277, 3, 1, words(&[1])),
        (278, 4, 1, longs(&[5])),
        (279, 4, 1, longs(&[50])),
        (33421, 3, 2, words(&[2, 2])),
        (33422, 1, 4, vec![0, 1, 1, 2]),
        (50706, 1, 4, vec![1, 4, 0, 0]),
        (50707, 1, 4, vec![1, 3, 0, 0]),
        (
            50712,
            3,
            6000,
            // Flat steps keep fixture inputs away from lookup derivatives, so
            // rawler's dither is zero and normalization can be checked exactly.
            words(&(0..6000u16).map(|v| (v / 100) * 200).collect::<Vec<_>>()),
        ),
        (50713, 3, 2, words(&[2, 2])),
        (
            50714,
            5,
            4,
            rationals(&[(64, 1), (65, 1), (66, 1), (67, 1)]),
        ),
        (50715, 10, 4, rationals(&[(0, 4), (1, 4), (-1, 4), (2, 4)])),
        (50716, 10, 4, rationals(&[(0, 1), (1, 1), (0, 1), (2, 1)])),
        (50717, 4, 1, longs(&[8191])),
        (50719, 4, 2, longs(&[0, 0])),
        (50720, 4, 2, longs(&[4, 4])),
        (
            50721,
            10,
            9,
            rationals(&[
                (1, 1),
                (0, 1),
                (0, 1),
                (0, 1),
                (1, 1),
                (0, 1),
                (0, 1),
                (0, 1),
                (1, 1),
            ]),
        ),
        (50728, 5, 3, rationals(&[(1, 2), (1, 1), (2, 3)])),
        (50778, 3, 1, words(&[21])),
        (50829, 4, 4, longs(&[1, 1, 5, 5])),
    ];
    tags.sort_by_key(|t| t.0);
    let count = tags.len();
    let mut file = vec![0u8; 8 + 2 + 12 * count + 4];
    file[..8].copy_from_slice(&[73, 73, 42, 0, 8, 0, 0, 0]);
    file[8..10].copy_from_slice(&(count as u16).to_le_bytes());
    let mut strip_slot = 0;
    for (i, (tag, kind, count, data)) in tags.into_iter().enumerate() {
        let slot = 10 + i * 12;
        file[slot..slot + 2].copy_from_slice(&(tag as u16).to_le_bytes());
        file[slot + 2..slot + 4].copy_from_slice(&(kind as u16).to_le_bytes());
        file[slot + 4..slot + 8].copy_from_slice(&(count as u32).to_le_bytes());
        if tag == 273 {
            strip_slot = slot + 8;
        }
        if data.len() <= 4 {
            file[slot + 8..slot + 8 + data.len()].copy_from_slice(&data);
        } else {
            let offset = file.len() as u32;
            file[slot + 8..slot + 12].copy_from_slice(&offset.to_le_bytes());
            file.extend(data);
            if !file.len().is_multiple_of(2) {
                file.push(0);
            }
        }
    }
    let strip_offset = file.len() as u32;
    file[strip_slot..strip_slot + 4].copy_from_slice(&strip_offset.to_le_bytes());
    file.extend(words(&(0..25u16).map(|i| 16 + i * 211).collect::<Vec<_>>()));
    file
}
#[test]
fn decode_dng_preserves_linear_samples_and_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("synthetic.DNG");
    std::fs::write(&path, fixture()).unwrap();
    let size = raw::probe(&path).unwrap().unwrap();
    assert_eq!((size.width, size.height), (5, 5));
    let frame = raw::load(&path).unwrap();
    assert_eq!(frame.mosaic.pattern, BayerPattern::Bggr);
    assert_eq!(frame.orientation.0, 6);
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
}

#[test]
fn export_coverage_is_full_by_default_and_active_area_is_optional() {
    use vkdemosaic_core::{
        develop::{self, CropMode, DevelopOptions},
        encoding::{self, ExrCompression, ExrSettings},
        image::{Orientation, Size},
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("synthetic.DNG");
    std::fs::write(&path, fixture()).unwrap();
    for orientation in 1..=8 {
        let mut options = DevelopOptions::default();
        let mut full_frame = raw::load(&path).unwrap();
        full_frame.orientation = Orientation(orientation);
        let full = develop::develop_cpu(full_frame, &options).unwrap();
        assert_eq!(
            full.crop,
            vkdemosaic_core::image::Rect::full(Size::new(5, 5).unwrap())
        );
        options.crop = CropMode::ActiveArea;
        let mut active_frame = raw::load(&path).unwrap();
        active_frame.orientation = Orientation(orientation);
        let active = develop::develop_cpu(active_frame, &options).unwrap();
        assert_eq!(
            (
                active.crop.x,
                active.crop.y,
                active.crop.width,
                active.crop.height
            ),
            (1, 1, 4, 4)
        );
        for c in 0..3 {
            assert_eq!(full.rgb.planes()[c].data(), active.rgb.planes()[c].data());
        }
        for (name, frame, width) in [("full", full, 5), ("active", active, 4)] {
            let output = dir.path().join(format!("{name}-{orientation}.exr"));
            encoding::write(
                &output,
                &frame.rgb,
                frame.crop,
                frame.orientation,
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
                    [&exr::prelude::Text::from("vkdemosaic/output-crop-mode")],
                exr::prelude::AttributeValue::Text(exr::prelude::Text::from(if name == "full" {
                    "full"
                } else {
                    "active-area"
                }))
            );
        }
    }
}
