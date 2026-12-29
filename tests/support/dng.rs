//! Hand-written synthetic DNG, shared by raw-loader and CLI integration tests.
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
pub fn fixture() -> Vec<u8> {
    fixture_with_size(5, 5)
}
pub fn fixture_with_size(width: u32, height: u32) -> Vec<u8> {
    fixture_with_crop(width, height, [0, 0], [width - 1, height - 1])
}
pub fn fixture_with_crop(
    width: u32,
    height: u32,
    origin: [u32; 2],
    crop_size: [u32; 2],
) -> Vec<u8> {
    fixture_with_orientation(width, height, origin, crop_size, 6)
}
/// A `width` x `height` RGGB frame of edges and texture with lateral CA:
/// red and blue are the scene magnified by `red` and `blue` about the centre.
/// Measuring it takes several tiles of 200 sites a side.
#[allow(dead_code)]
pub fn fixture_with_magnification(width: u32, height: u32, red: f64, blue: f64) -> Vec<u8> {
    let scene = |x: f64, y: f64| {
        let texture = (x / 7.3).sin() * (y / 5.1).sin();
        let e1 = ((x / 23. + y / 31.).sin() * 6.).tanh();
        let e2 = ((x / 29. - y / 19.).sin() * 6.).tanh();
        0.42 + 0.06 * texture + 0.12 * e1 + 0.12 * e2
    };
    let mut file = fixture_with_size(width, height);
    let (width, height) = (width as usize, height as usize);
    let strip = file.len() - 2 * width * height;
    let centre = [(width - 1) as f64 / 2., (height - 1) as f64 / 2.];
    for (site, sample) in file[strip..].as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let (x, y) = (site % width, site / width);
        let scale = match (x % 2, y % 2) {
            (0, 0) => red,
            (1, 1) => blue,
            _ => 1.,
        };
        let [x, y] = [x, y].map(|p| p as f64);
        // Below the linearization table's 6000 entries.
        let value = 5000.
            * scene(
                centre[0] + (x - centre[0]) * scale,
                centre[1] + (y - centre[1]) * scale,
            );
        *sample = (value as u16).to_le_bytes();
    }
    file
}
/// [`fixture_with_size`] with a uniform `BlackLevel` across all 4 Bayer phases.
#[allow(dead_code)]
pub fn fixture_with_black(width: u32, height: u32, black: i32) -> Vec<u8> {
    build(
        width,
        height,
        [0, 0],
        [width - 1, height - 1],
        6,
        &[0, 1, 1, 2],
        false,
        vec![(
            50714,
            5,
            4,
            rationals(&[(black, 1), (black, 1), (black, 1), (black, 1)]),
        )],
    )
}
/// [`fixture_with_crop`] recording EXIF `orientation` (1–8) instead of 6.
pub fn fixture_with_orientation(
    width: u32,
    height: u32,
    origin: [u32; 2],
    crop_size: [u32; 2],
    orientation: u16,
) -> Vec<u8> {
    fixture_with_cfa(width, height, origin, crop_size, orientation, &[0, 1, 1, 2])
}
/// [`fixture_with_orientation`] with a square CFA `pattern` (channel indices
/// row by row, relative to the active-area origin): 2x2 Bayer or 6x6 X-Trans.
pub fn fixture_with_cfa(
    width: u32,
    height: u32,
    origin: [u32; 2],
    crop_size: [u32; 2],
    orientation: u16,
    pattern: &[u8],
) -> Vec<u8> {
    build(
        width,
        height,
        origin,
        crop_size,
        orientation,
        pattern,
        false,
        Vec::new(),
    )
}
/// A `width` x `height` LinearRaw DNG: three 16-bit samples per pixel, stored
/// demosaiced, so it develops as an RGB source.
#[allow(dead_code)]
pub fn fixture_linear(width: u32, height: u32) -> Vec<u8> {
    let pattern = [0, 1, 1, 2];
    build(
        width,
        height,
        [0, 0],
        [width - 1, height - 1],
        6,
        &pattern,
        true,
        Vec::new(),
    )
}
/// A `width` x `height` RGGB frame recording EXIF `orientation` and the
/// DNG DefaultScale (50718) `[horizontal, vertical]` as rationals.
#[allow(dead_code)]
pub fn fixture_with_default_scale(
    width: u32,
    height: u32,
    orientation: u16,
    scale: [(i32, i32); 2],
) -> Vec<u8> {
    build(
        width,
        height,
        [0, 0],
        [width - 1, height - 1],
        orientation,
        &[0, 1, 1, 2],
        false,
        vec![(50718, 5, 2, rationals(&scale))],
    )
}
type Tag = (u32, u32, u32, Vec<u8>);
/// A DNG: `linear` stores three samples per pixel (LinearRaw); `extra`
/// tags are added to the IFD.
#[allow(clippy::too_many_arguments)]
fn build(
    width: u32,
    height: u32,
    origin: [u32; 2],
    crop_size: [u32; 2],
    orientation: u16,
    pattern: &[u8],
    linear: bool,
    extra: Vec<Tag>,
) -> Vec<u8> {
    assert!(width > 1 && height > 1);
    let dim = (1..=6)
        .find(|d| d * d == pattern.len())
        .expect("square CFA") as u16;
    let delta_h = if width == 5 {
        rationals(&[(0, 4), (1, 4), (-1, 4), (2, 4)])
    } else {
        rationals(&vec![(0, 1); width as usize - 1])
    };
    let delta_v = if height == 5 {
        rationals(&[(0, 1), (1, 1), (0, 1), (2, 1)])
    } else {
        rationals(&vec![(0, 1); height as usize - 1])
    };
    let mut tags: Vec<Tag> = vec![
        (254, 4, 1, longs(&[0])),
        (256, 4, 1, longs(&[width])),
        (257, 4, 1, longs(&[height])),
        (258, 3, 1, words(&[16])),
        (259, 3, 1, words(&[1])),
        (262, 3, 1, words(&[32803])),
        (271, 2, 10, b"Synthetic\0".to_vec()),
        (272, 2, 6, b"Bayer\0".to_vec()),
        (273, 4, 1, longs(&[0])),
        (274, 3, 1, words(&[orientation])),
        (315, 2, 12, b"Test Artist\0".to_vec()),
        (277, 3, 1, words(&[1])),
        (278, 4, 1, longs(&[height])),
        (279, 4, 1, longs(&[2 * width * height])),
        (33421, 3, 2, words(&[dim, dim])),
        (33422, 1, pattern.len() as u32, pattern.to_vec()),
        (33434, 5, 1, rationals(&[(1, 200)])),
        (33437, 5, 1, rationals(&[(28, 10)])),
        (34855, 3, 1, words(&[400])),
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
        (50715, 10, width - 1, delta_h),
        (50716, 10, height - 1, delta_v),
        (50717, 4, 1, longs(&[8191])),
        (50719, 4, 2, longs(&origin)),
        (50720, 4, 2, longs(&crop_size)),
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
        (50829, 4, 4, longs(&[1, 1, height, width])),
    ];
    if linear {
        tags.retain(|t| ![33421, 33422, 50713, 50714].contains(&t.0));
        for tag in &mut tags {
            match tag.0 {
                258 => *tag = (258, 3, 3, words(&[16, 16, 16])),
                262 => *tag = (262, 3, 1, words(&[34892])),
                277 => *tag = (277, 3, 1, words(&[3])),
                279 => *tag = (279, 4, 1, longs(&[6 * width * height])),
                _ => {}
            }
        }
    }
    for ext in extra {
        tags.retain(|t| t.0 != ext.0);
        tags.push(ext);
    }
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
        file[slot + 4..slot + 8].copy_from_slice(&count.to_le_bytes());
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
    file.extend(words(
        &(0..width * height * if linear { 3 } else { 1 })
            .map(|i| 16 + (i % 25) as u16 * 211)
            .collect::<Vec<_>>(),
    ));
    file
}
