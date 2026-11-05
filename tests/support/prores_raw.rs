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
/// A 48x32 RGGB spec with every tile valid.
pub fn spec() -> Spec {
    Spec {
        valid_tiles: true,
        ..Spec::new(48, 32, proresraw_rs::BayerPattern::Rggb)
    }
}
