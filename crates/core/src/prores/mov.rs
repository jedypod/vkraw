//! A streaming QuickTime writer for one video track of intra-only frames.
//!
//! Frames are appended to a 64-bit `mdat` as they arrive, in any order, and the
//! sample table written by [`MovWriter::finish`] lists them in frame order: each
//! frame is its own chunk, so its chunk offset may point anywhere in `mdat`. Only the
//! sample table is held in memory. Layout and atoms follow the QuickTime File Format
//! specification: ftyp, mdat, then moov (mvhd, trak: tkhd, mdia: mdhd, hdlr, minf:
//! vmhd, hdlr, dinf, stbl: stsd with colr/fiel/pasp, stts, stsc, stsz, co64).
use super::{ColorTags, FrameRate};
use crate::encoding::{PendingFile, temporary_beside};
use anyhow::{Context, Result, bail, ensure};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoFormat {
    /// Sample description fourcc, such as `apch`.
    pub fourcc: [u8; 4],
    /// Shown by players as the codec name; at most 31 bytes.
    pub compressor: &'static str,
    pub width: u16,
    pub height: u16,
    pub rate: FrameRate,
    pub color: ColorTags,
    /// Horizontal and vertical spacing of a pixel (`pasp`): 1:1 for square
    /// pixels, 2:1 for a 2× anamorphic squeeze.
    pub pixel_aspect: (u32, u32),
}

/// Where a frame's bytes are in the file.
#[derive(Clone, Copy)]
struct Sample {
    offset: u64,
    size: u32,
}

pub struct MovWriter {
    file: BufWriter<tempfile::NamedTempFile>,
    path: PathBuf,
    overwrite: bool,
    format: VideoFormat,
    mdat: u64,
    position: u64,
    samples: Vec<Option<Sample>>,
}

impl MovWriter {
    /// Start a movie of `frames` frames, to be published at `path`.
    pub fn create(
        path: &Path,
        format: VideoFormat,
        frames: usize,
        overwrite: bool,
    ) -> Result<Self> {
        ensure!(frames > 0, "a movie needs at least one frame");
        ensure!(format.width > 0 && format.height > 0, "empty frame size");
        ensure!(format.compressor.len() < 32, "compressor name too long");
        let duration = frames as u64 * u64::from(format.rate.denominator());
        ensure!(
            u32::try_from(duration).is_ok(),
            "movie of {frames} frames is too long for 32-bit durations"
        );
        let temporary = temporary_beside(path)?;
        let mut file = BufWriter::with_capacity(4 << 20, temporary);
        let mut header = Vec::new();
        atom(&mut header, b"ftyp", |a| {
            a.extend(b"qt  ");
            a.extend(0x0000_0200u32.to_be_bytes());
            a.extend(b"qt  ");
        });
        let mdat = header.len() as u64;
        // A 64-bit mdat: size 1, then the real size, patched by finish.
        header.extend(1u32.to_be_bytes());
        header.extend(b"mdat");
        header.extend(0u64.to_be_bytes());
        file.write_all(&header)?;
        Ok(Self {
            file,
            path: path.to_path_buf(),
            overwrite,
            format,
            mdat,
            position: header.len() as u64,
            samples: vec![None; frames],
        })
    }
    /// Append frame `index`'s bytes.
    pub fn write(&mut self, index: usize, data: &[u8]) -> Result<()> {
        let Some(slot) = self.samples.get_mut(index) else {
            bail!("frame {index} is outside the movie");
        };
        ensure!(slot.is_none(), "frame {index} written twice");
        let size = u32::try_from(data.len()).context("frame larger than 4 GiB")?;
        self.file.write_all(data)?;
        *slot = Some(Sample {
            offset: self.position,
            size,
        });
        self.position += u64::from(size);
        Ok(())
    }
    /// Frame width and height.
    pub fn size(&self) -> (usize, usize) {
        (
            usize::from(self.format.width),
            usize::from(self.format.height),
        )
    }
    /// Frames not yet written, in order.
    pub fn missing(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.samples.len()).filter(|&i| self.samples[i].is_none())
    }
    /// Write the sample table; every frame must have been written. The movie is
    /// published when the returned file is finished, and discarded if it is dropped.
    pub fn finish(mut self) -> Result<PendingFile> {
        let samples: Vec<Sample> = match self.samples.iter().copied().collect::<Option<_>>() {
            Some(samples) => samples,
            None => bail!(
                "movie frames missing: {:?}",
                self.missing().collect::<Vec<_>>()
            ),
        };
        let moov = movie(&self.format, &samples);
        self.file.write_all(&moov)?;
        let mdat_size = self.position - self.mdat;
        let mut temporary = self.file.into_inner().map_err(|e| e.into_error())?;
        let file = temporary.as_file_mut();
        file.seek(SeekFrom::Start(self.mdat + 8))?;
        file.write_all(&mdat_size.to_be_bytes())?;
        Ok(PendingFile::new(temporary, &self.path, self.overwrite))
    }
}

/// Append a sized atom whose body `body` writes.
fn atom(out: &mut Vec<u8>, kind: &[u8; 4], body: impl FnOnce(&mut Vec<u8>)) {
    let start = out.len();
    out.extend([0; 4]);
    out.extend(kind);
    body(out);
    let size = u32::try_from(out.len() - start).expect("atoms stay under 4 GiB");
    out[start..start + 4].copy_from_slice(&size.to_be_bytes());
}
/// A full atom: version 0 and `flags`, then the body.
fn full_atom(out: &mut Vec<u8>, kind: &[u8; 4], flags: u32, body: impl FnOnce(&mut Vec<u8>)) {
    atom(out, kind, |a| {
        a.extend(flags.to_be_bytes());
        body(a);
    })
}
fn u16s(out: &mut Vec<u8>, values: &[u16]) {
    values.iter().for_each(|v| out.extend(v.to_be_bytes()));
}
fn u32s(out: &mut Vec<u8>, values: &[u32]) {
    values.iter().for_each(|v| out.extend(v.to_be_bytes()));
}
/// The identity display matrix, in 16.16 and 2.30 fixed point.
fn matrix(out: &mut Vec<u8>) {
    u32s(out, &[0x1_0000, 0, 0, 0, 0x1_0000, 0, 0, 0, 0x4000_0000]);
}
/// A QuickTime counted string of `width` bytes, or unpadded when `width` is 0.
fn pascal(out: &mut Vec<u8>, text: &str, width: usize) {
    out.push(text.len() as u8);
    out.extend(text.as_bytes());
    if width > 0 {
        out.resize(out.len() + width - 1 - text.len(), 0);
    }
}
fn handler(out: &mut Vec<u8>, component: &[u8; 4], subtype: &[u8; 4], name: &str) {
    full_atom(out, b"hdlr", 0, |a| {
        a.extend(component);
        a.extend(subtype);
        u32s(a, &[0, 0, 0]);
        pascal(a, name, 0);
    })
}

fn movie(format: &VideoFormat, samples: &[Sample]) -> Vec<u8> {
    let rate = format.rate;
    let count = samples.len() as u32;
    let duration = count * rate.denominator();
    let mut out = Vec::with_capacity(512 + samples.len() * 12);
    atom(&mut out, b"moov", |moov| {
        full_atom(moov, b"mvhd", 0, |a| {
            u32s(a, &[0, 0, rate.numerator(), duration, 0x1_0000]);
            u16s(a, &[0x100]);
            a.extend([0; 10]);
            matrix(a);
            // Preview, poster, selection and current times, then the next track id.
            u32s(a, &[0, 0, 0, 0, 0, 0, 2]);
        });
        atom(moov, b"trak", |trak| {
            // Enabled, in movie, in preview.
            full_atom(trak, b"tkhd", 0x7, |a| {
                u32s(a, &[0, 0, 1, 0, duration, 0, 0]);
                u16s(a, &[0, 0, 0, 0]);
                matrix(a);
                u32s(
                    a,
                    &[
                        u32::from(format.width) << 16,
                        u32::from(format.height) << 16,
                    ],
                );
            });
            atom(trak, b"mdia", |mdia| {
                full_atom(mdia, b"mdhd", 0, |a| {
                    u32s(a, &[0, 0, rate.numerator(), duration]);
                    u16s(a, &[0, 0]);
                });
                handler(mdia, b"mhlr", b"vide", "VideoHandler");
                atom(mdia, b"minf", |minf| {
                    // Graphics mode dither copy.
                    full_atom(minf, b"vmhd", 1, |a| {
                        u16s(a, &[0x40, 0x8000, 0x8000, 0x8000])
                    });
                    handler(minf, b"dhlr", b"alis", "DataHandler");
                    atom(minf, b"dinf", |dinf| {
                        full_atom(dinf, b"dref", 0, |a| {
                            u32s(a, &[1]);
                            // Self-contained: the media is in this file.
                            full_atom(a, b"alis", 1, |_| {});
                        })
                    });
                    sample_table(minf, format, samples);
                });
            });
        });
    });
    out
}

fn sample_table(out: &mut Vec<u8>, format: &VideoFormat, samples: &[Sample]) {
    let count = samples.len() as u32;
    atom(out, b"stbl", |stbl| {
        full_atom(stbl, b"stsd", 0, |a| {
            u32s(a, &[1]);
            atom(a, &format.fourcc, |d| {
                d.extend([0; 6]);
                // Data reference 1, version 0, revision 0, no vendor.
                u16s(d, &[1, 0, 0]);
                // Vendor, temporal and spatial quality.
                u32s(d, &[0, 0, 0x200]);
                u16s(d, &[format.width, format.height]);
                // 72 dpi; data size 0.
                u32s(d, &[0x48_0000, 0x48_0000, 0]);
                u16s(d, &[1]);
                pascal(d, format.compressor, 32);
                // Depth 24, no colour table.
                u16s(d, &[24, 0xffff]);
                atom(d, b"colr", |c| {
                    c.extend(b"nclc");
                    let tags = format.color;
                    u16s(
                        c,
                        &[tags.primaries, tags.transfer, tags.matrix].map(u16::from),
                    );
                });
                // Progressive.
                atom(d, b"fiel", |f| f.extend([1, 0]));
                atom(d, b"pasp", |p| {
                    u32s(p, &[format.pixel_aspect.0, format.pixel_aspect.1])
                });
            });
        });
        full_atom(stbl, b"stts", 0, |a| {
            u32s(a, &[1, count, format.rate.denominator()])
        });
        full_atom(stbl, b"stsc", 0, |a| u32s(a, &[1, 1, 1, 1]));
        full_atom(stbl, b"stsz", 0, |a| {
            u32s(a, &[0, count]);
            samples.iter().for_each(|s| a.extend(s.size.to_be_bytes()));
        });
        full_atom(stbl, b"co64", 0, |a| {
            u32s(a, &[count]);
            samples
                .iter()
                .for_each(|s| a.extend(s.offset.to_be_bytes()));
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use proresraw_rs::{
        is_prores_raw_fourcc,
        mov::{Orientation, read_video_track},
    };
    use std::{fs::File, process::Command};

    fn format() -> VideoFormat {
        VideoFormat {
            fourcc: *b"apch",
            compressor: "Apple ProRes 422 HQ",
            width: 64,
            height: 32,
            rate: FrameRate::new(24000, 1001).unwrap(),
            color: ColorTags {
                primaries: 1,
                transfer: 1,
                matrix: 1,
            },
            pixel_aspect: (2, 1),
        }
    }
    /// Child atoms of `data` as (kind, body).
    fn atoms(data: &[u8]) -> Vec<([u8; 4], &[u8])> {
        let mut out = Vec::new();
        let mut rest = data;
        while rest.len() >= 8 {
            let size = u32::from_be_bytes(rest[..4].try_into().unwrap()) as u64;
            let kind: [u8; 4] = rest[4..8].try_into().unwrap();
            let (header, size) = if size == 1 {
                (16, u64::from_be_bytes(rest[8..16].try_into().unwrap()))
            } else {
                (8, size)
            };
            out.push((kind, &rest[header..size as usize]));
            rest = &rest[size as usize..];
        }
        assert!(rest.is_empty(), "trailing bytes");
        out
    }
    fn child<'a>(data: &'a [u8], path: &[&[u8; 4]]) -> &'a [u8] {
        path.iter().fold(data, |data, kind| {
            atoms(data)
                .into_iter()
                .find(|(k, _)| k == *kind)
                .unwrap_or_else(|| panic!("no {}", String::from_utf8_lossy(*kind)))
                .1
        })
    }
    fn words(data: &[u8]) -> Vec<u32> {
        data.chunks(4)
            .map(|c| u32::from_be_bytes(c.try_into().unwrap()))
            .collect()
    }
    /// proresraw_rs's QuickTime reader, which vkraw reads ProRes RAW clips
    /// with, reads what the writer writes.
    #[test]
    fn the_crate_reader_finds_written_frames_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("clip.mov");
        let format = VideoFormat {
            fourcc: *b"aprn",
            compressor: "Apple ProRes RAW",
            width: 64,
            height: 32,
            rate: FrameRate::new(24000, 1001).unwrap(),
            color: ColorTags::UNSPECIFIED,
            pixel_aspect: (1, 1),
        };
        let frames: [&[u8]; 3] = [b"first frame", b"second", b"the third frame!"];
        let mut writer = MovWriter::create(&path, format, 3, false).unwrap();
        for i in [2, 0, 1] {
            writer.write(i, frames[i]).unwrap();
        }
        writer.finish().unwrap().finish().unwrap();
        let track = read_video_track(&File::open(&path).unwrap(), is_prores_raw_fourcc).unwrap();
        assert_eq!(track.fourcc, *b"aprn");
        assert_eq!(track.fps, (24000, 1001));
        assert!(!track.variable_durations);
        assert_eq!(track.creation_time, None);
        assert_eq!(track.orientation, Orientation::Identity);
        assert!(track.warnings.is_empty());
        // ftyp (20 bytes), then the 64-bit mdat header; frames in write order.
        let offsets: Vec<u64> = [2, 0, 1]
            .iter()
            .scan(36, |at, &i| {
                let offset = *at;
                *at += frames[i].len() as u64;
                Some((i, offset))
            })
            .fold(vec![0; 3], |mut offsets, (i, offset)| {
                offsets[i] = offset;
                offsets
            });
        let file = File::open(&path).unwrap();
        for (i, sample) in track.samples.iter().enumerate() {
            assert_eq!(sample.offset, offsets[i]);
            assert_eq!(sample.size as usize, frames[i].len());
            let mut data = vec![0; frames[i].len()];
            crate::source::read_at(&file, sample.offset, &mut data).unwrap();
            assert_eq!(data, frames[i]);
        }
    }

    /// Write frames 0..n in `order`, frame i being i+1 copies of byte i.
    fn movie_in_order(dir: &Path, order: &[usize]) -> PathBuf {
        let path = dir.join("clip.mov");
        let mut writer = MovWriter::create(&path, format(), order.len(), false).unwrap();
        for &i in order {
            writer.write(i, &vec![i as u8; i + 1]).unwrap();
        }
        writer.finish().unwrap().finish().unwrap();
        path
    }

    #[test]
    fn frames_written_out_of_order_play_in_frame_order() {
        let dir = tempfile::tempdir().unwrap();
        let path = movie_in_order(dir.path(), &[2, 0, 3, 1]);
        let data = std::fs::read(&path).unwrap();
        let top = atoms(&data);
        let kinds: Vec<_> = top.iter().map(|(k, _)| *k).collect();
        assert_eq!(kinds, [*b"ftyp", *b"mdat", *b"moov"]);
        let stbl = child(&data, &[b"moov", b"trak", b"mdia", b"minf", b"stbl"]);
        assert_eq!(words(child(stbl, &[b"stts"])), [0, 1, 4, 1001]);
        assert_eq!(words(child(stbl, &[b"stsz"])), [0, 0, 4, 1, 2, 3, 4]);
        let co64 = child(stbl, &[b"co64"]);
        assert_eq!(words(&co64[..8]), [0, 4]);
        for (i, offset) in co64[8..].chunks(8).enumerate() {
            let offset = u64::from_be_bytes(offset.try_into().unwrap()) as usize;
            assert_eq!(&data[offset..offset + i + 1], vec![i as u8; i + 1]);
        }
        let mdhd = words(child(&data, &[b"moov", b"trak", b"mdia", b"mdhd"]));
        assert_eq!(mdhd[3..5], [24000, 4 * 1001]);
        let stsd = child(stbl, &[b"stsd"]);
        let entry = atoms(&stsd[8..]);
        assert_eq!(entry[0].0, *b"apch");
        let extensions = atoms(&entry[0].1[78..]);
        assert_eq!(extensions[0].0, *b"colr");
        assert_eq!(extensions[0].1, b"nclc\0\x01\0\x01\0\x01");
        let pasp = extensions.iter().find(|(kind, _)| kind == b"pasp").unwrap();
        assert_eq!(words(pasp.1), [2, 1]);
    }
    #[test]
    fn ffprobe_reads_the_movie() {
        if Command::new("ffprobe").arg("-version").output().is_err() {
            eprintln!("skipped: ffprobe not installed");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = movie_in_order(dir.path(), &[1, 0, 2]);
        let output = Command::new("ffprobe")
            .args(["-v", "error", "-select_streams", "v:0", "-show_entries"])
            .arg("stream=codec_tag_string,width,height,sample_aspect_ratio,r_frame_rate,nb_frames,color_primaries,color_transfer,color_space:packet=pts,size")
            .args(["-of", "compact"])
            .arg(&path)
            .output()
            .unwrap();
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        for expected in [
            "codec_tag_string=apch",
            "width=64",
            "height=32",
            "sample_aspect_ratio=2:1",
            "r_frame_rate=24000/1001",
            "nb_frames=3",
            "color_space=bt709",
            "color_transfer=bt709",
            "color_primaries=bt709",
            "packet|pts=0|size=1",
            "packet|pts=1001|size=2",
            "packet|pts=2002|size=3",
        ] {
            assert!(text.contains(expected), "missing {expected} in\n{text}");
        }
    }
    #[test]
    fn misuse_is_rejected_and_nothing_is_published() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("clip.mov");
        let mut writer = MovWriter::create(&path, format(), 2, false).unwrap();
        writer.write(1, b"x").unwrap();
        assert!(writer.write(1, b"y").is_err());
        assert!(writer.write(2, b"z").is_err());
        assert_eq!(writer.missing().collect::<Vec<_>>(), [0]);
        assert!(writer.finish().is_err());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        assert!(MovWriter::create(&path, format(), 0, false).is_err());
        let long = FrameRate::new(1, u32::MAX).unwrap();
        assert!(
            MovWriter::create(
                &path,
                VideoFormat {
                    rate: long,
                    ..format()
                },
                2,
                false
            )
            .is_err()
        );
    }
    #[test]
    fn existing_files_are_kept_unless_overwriting() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("clip.mov");
        std::fs::write(&path, b"old").unwrap();
        let mut writer = MovWriter::create(&path, format(), 1, false).unwrap();
        writer.write(0, b"x").unwrap();
        assert!(writer.finish().unwrap().finish().is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"old");
        let mut writer = MovWriter::create(&path, format(), 1, true).unwrap();
        writer.write(0, b"x").unwrap();
        writer.finish().unwrap().finish().unwrap();
        assert_ne!(std::fs::read(&path).unwrap(), b"old");
    }
}
