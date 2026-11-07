//! Synthetic ProRes RAW clips for tests: packets from `proresraw_rs`'s frame
//! generator in a QuickTime movie written by vkraw's own writer. No camera
//! footage is needed.
#![allow(dead_code)]
use proresraw_rs::synth::{Rng, Spec, random_frame};
use std::path::Path;
use vkraw_core::prores::{
    ColorTags, FrameRate,
    mov::{MovWriter, VideoFormat},
};

/// Write `frames` frames of `spec` at `fps` to `path` with the `aprn`
/// sample description, returning each frame's packet in frame order.
pub fn write_clip(path: &Path, spec: &Spec, frames: usize, fps: (u32, u32)) -> Vec<Vec<u8>> {
    write_movie(path, b"aprn", spec, frames, fps)
}
/// Like [`write_clip`] with any sample description, such as `apch` for a
/// movie that is not ProRes RAW.
pub fn write_movie(
    path: &Path,
    fourcc: &[u8; 4],
    spec: &Spec,
    frames: usize,
    fps: (u32, u32),
) -> Vec<Vec<u8>> {
    let format = VideoFormat {
        fourcc: *fourcc,
        compressor: "Apple ProRes RAW",
        width: spec.width,
        height: spec.height,
        rate: FrameRate::new(fps.0, fps.1).unwrap(),
        color: ColorTags::UNSPECIFIED,
        pixel_aspect: (1, 1),
    };
    let mut writer = MovWriter::create(path, format, frames, true).unwrap();
    let mut rng = Rng::new(7);
    let packets: Vec<Vec<u8>> = (0..frames).map(|_| random_frame(spec, &mut rng)).collect();
    // Written out of order: the sample table puts them back in frame order.
    for index in (0..frames).rev() {
        writer.write(index, &packets[index]).unwrap();
    }
    writer.finish().unwrap().finish().unwrap();
    packets
}
/// Set the display matrix of the movie at `path`, written by [`write_movie`],
/// to `[a b; c d]` (16.16), the way a recorder marks frames it stored turned.
pub fn set_display_matrix(path: &Path, [a, b, c, d]: [i32; 4]) {
    let mut movie = std::fs::read(path).unwrap();
    let tkhd = movie.windows(4).position(|w| w == b"tkhd").unwrap();
    // The fourcc, version and flags, then 36 bytes before the matrix.
    let at = tkhd + 4 + 40;
    for (i, v) in [a, b, 0, c, d].iter().enumerate() {
        movie[at + 4 * i..][..4].copy_from_slice(&v.to_be_bytes());
    }
    std::fs::write(path, movie).unwrap();
}
/// The display matrix [`set_display_matrix`] takes for EXIF orientation
/// `exif`, 1 to 8.
pub fn display_matrix(exif: u8) -> [i32; 4] {
    const ONE: i32 = 0x1_0000;
    match exif {
        1 => [ONE, 0, 0, ONE],
        2 => [-ONE, 0, 0, ONE],
        3 => [-ONE, 0, 0, -ONE],
        4 => [ONE, 0, 0, -ONE],
        5 => [0, ONE, ONE, 0],
        6 => [0, ONE, -ONE, 0],
        7 => [0, -ONE, -ONE, 0],
        8 => [0, -ONE, ONE, 0],
        _ => panic!("EXIF orientation {exif} is not 1 to 8"),
    }
}
/// A 48x32 RGGB spec with every tile valid.
pub fn spec() -> Spec {
    Spec {
        valid_tiles: true,
        ..Spec::new(48, 32, proresraw_rs::BayerPattern::Rggb)
    }
}
