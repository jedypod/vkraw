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
