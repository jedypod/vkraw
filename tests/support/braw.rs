//! Blackmagic RAW clips for tests: fixture samples (`BRAW_FIXTURES/<name>.frame`,
//! described by `braw_rs::fixtures`) in a QuickTime movie written by vkraw's
//! own writer, with the source clip's metadata added as a `moov/meta` atom.
//! braw_rs has no frame generator, so every test using this needs the
//! fixtures and skips without them.
#![allow(dead_code)]
use braw_rs::fixtures::Fixture;
use std::path::{Path, PathBuf};
use vkraw_core::prores::{
    ColorTags, FrameRate,
    mov::{MovWriter, VideoFormat},
};

/// The fixture directory, or `None` (with a note saying the test skipped)
/// when `BRAW_FIXTURES` is not set.
pub fn fixtures(test: &str) -> Option<PathBuf> {
    let dir = braw_rs::fixtures::dir();
    if dir.is_none() {
        eprintln!("BRAW_FIXTURES not set; {test} skipped");
    }
    dir
}

/// The fixture called `name`.
pub fn fixture(name: &str) -> &'static Fixture {
    braw_rs::fixtures::find(name).unwrap_or_else(|| panic!("no fixture {name}"))
}

/// A clip-level metadata value, as a `data` atom of the `ilst`.
#[derive(Clone, Debug)]
pub enum Meta {
    Str(String),
    U32(u32),
    Point([f32; 2]),
}

/// The metadata a camera wrote for `fixture`'s clip.
pub fn clip_metadata(fixture: &Fixture) -> Vec<(&'static str, Meta)> {
    let mut entries = vec![
        ("manufacturer", Meta::Str(fixture.manufacturer.into())),
        ("camera_type", Meta::Str(fixture.camera_type.into())),
        ("crop_origin", Meta::Point(fixture.crop_origin)),
        ("crop_size", Meta::Point(fixture.crop_size)),
        ("viewing_bmdgen", Meta::U32(fixture.viewing_bmdgen)),
    ];
    if let Some(squeeze) = fixture.anamorphic {
        entries.push(("anamorphic", Meta::Str(squeeze.into())));
    }
    entries
}

/// Write a clip of `frames` copies of `fixture`'s sample at the source
/// clip's frame rate, with the source clip's metadata. Returns the sample.
pub fn write_clip(dir: &Path, path: &Path, fixture: &Fixture, frames: usize) -> Vec<u8> {
    let sample = fixture.read(dir).unwrap();
    let samples = vec![sample.clone(); frames];
    let fps = (fixture.timescale, fixture.frame_duration);
    write_movie(path, &samples, fps, &clip_metadata(fixture));
    sample
}

/// Write `samples` as a `brxq` movie at `fps` (timescale, duration) with
/// `metadata` in `moov/meta`. Frames are written out of order: the sample
/// table puts them back in frame order.
pub fn write_movie(path: &Path, samples: &[Vec<u8>], fps: (u32, u32), metadata: &[(&str, Meta)]) {
    let (width, height) = coded_size(&samples[0]);
    let format = VideoFormat {
        fourcc: *b"brxq",
        compressor: "Blackmagic RAW",
        width,
        height,
        rate: FrameRate::new(fps.0, fps.1).unwrap(),
        color: ColorTags::UNSPECIFIED,
        pixel_aspect: (1, 1),
    };
    let mut writer = MovWriter::create(path, format, samples.len(), true).unwrap();
    for index in (0..samples.len()).rev() {
        writer.write(index, &samples[index]).unwrap();
    }
    writer.finish().unwrap().finish().unwrap();
    if !metadata.is_empty() {
        add_metadata(path, metadata);
    }
}

/// The coded picture size of a sample.
pub fn coded_size(sample: &[u8]) -> (u16, u16) {
    let picture = braw_rs::header::split_sample(sample).unwrap().picture;
    let header = braw_rs::header::parse_header(picture).unwrap();
    (
        header.coded_width.try_into().unwrap(),
        header.coded_height.try_into().unwrap(),
    )
}

/// Append a `meta` atom (`hdlr` `mdta`, `keys`, `ilst`) to the movie's
/// `moov`, which [`MovWriter`] writes last, and grow `moov` to hold it.
fn add_metadata(path: &Path, entries: &[(&str, Meta)]) {
    let mut keys = Vec::new();
    keys.extend(0u32.to_be_bytes());
    keys.extend((entries.len() as u32).to_be_bytes());
    let mut ilst = Vec::new();
    for (i, (key, value)) in entries.iter().enumerate() {
        keys.extend(atom(b"mdta", key.as_bytes()));
        let (kind, bytes) = match value {
            Meta::Str(s) => (1u32, s.as_bytes().to_vec()),
            Meta::U32(v) => (22, v.to_be_bytes().to_vec()),
            Meta::Point([x, y]) => (71, [x.to_be_bytes(), y.to_be_bytes()].concat()),
        };
        let data = atom(
            b"data",
            &[&kind.to_be_bytes()[..], &[0; 4], &bytes].concat(),
        );
        ilst.extend(atom(&(i as u32 + 1).to_be_bytes(), &data));
    }
    let hdlr = atom(b"hdlr", &[&[0; 8][..], b"mdta", &[0; 13]].concat());
    let meta = atom(
        b"meta",
        &[
            &[0; 4][..],
            &hdlr,
            &atom(b"keys", &keys),
            &atom(b"ilst", &ilst),
        ]
        .concat(),
    );
    let mut movie = std::fs::read(path).unwrap();
    let moov = movie.windows(4).rposition(|w| w == b"moov").unwrap() - 4;
    let size = u32::from_be_bytes(movie[moov..moov + 4].try_into().unwrap());
    assert_eq!(
        moov + size as usize,
        movie.len(),
        "moov is not the last atom"
    );
    let size = size + meta.len() as u32;
    movie[moov..moov + 4].copy_from_slice(&size.to_be_bytes());
    movie.extend(meta);
    std::fs::write(path, movie).unwrap();
}

fn atom(kind: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut out = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
    out.extend(kind);
    out.extend(payload);
    out
}
