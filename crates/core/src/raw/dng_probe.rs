//! Seek-based DNG metadata probing, without prefetching the pixel payload.
use super::{Layout, Probed};
use crate::image::Size;
use anyhow::{Result, ensure};
use rawler::{
    decoders::{Decoder, RawDecodeParams, WellKnownIFD, dng::DngDecoder},
    formats::tiff::{GenericTiffReader, IFD, reader::TiffReader},
    rawsource::RawSource,
    tags::DngTag,
};
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
    sync::Arc,
};

/// Bytes read up front: DNG writers place the IFDs and tag values before the
/// sample payload, well within this.
const HEAD: u64 = 256 * 1024;

/// A reader serving the first bytes of `inner` from memory, read in one call,
/// so the many small reads of a metadata parse do not each reach the file.
/// Anything beyond them is still read from `inner`, so results never depend
/// on where a writer placed its metadata.
pub(super) struct Head<R> {
    head: Vec<u8>,
    inner: R,
    position: u64,
}
impl<R: Read> Head<R> {
    fn new(mut inner: R, length: u64) -> io::Result<Self> {
        let mut head = Vec::new();
        inner.by_ref().take(length).read_to_end(&mut head)?;
        Ok(Self {
            head,
            inner,
            position: 0,
        })
    }
}
/// `path` opened for a metadata parse.
pub(super) fn open(path: &Path) -> io::Result<Head<File>> {
    Head::new(File::open(path)?, HEAD)
}
impl<R: Read + Seek> Read for Head<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let cached = usize::try_from(self.position)
            .ok()
            .and_then(|start| self.head.get(start..))
            .filter(|rest| !rest.is_empty());
        let count = match cached {
            Some(rest) => {
                let count = rest.len().min(out.len());
                out[..count].copy_from_slice(&rest[..count]);
                count
            }
            None => {
                self.inner.seek(SeekFrom::Start(self.position))?;
                self.inner.read(out)?
            }
        };
        self.position += count as u64;
        Ok(count)
    }
}
impl<R: Seek> Seek for Head<R> {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.position = match to {
            SeekFrom::Start(position) => position,
            SeekFrom::Current(offset) => self
                .position
                .checked_add_signed(offset)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek before start"))?,
            SeekFrom::End(_) => self.inner.seek(to)?,
        };
        Ok(self.position)
    }
}

/// The raw IFD rawler would select, read with seeks.
pub(super) fn raw_ifd(reader: &mut (impl Read + Seek)) -> Result<Option<Arc<IFD>>> {
    let tiff = GenericTiffReader::new(reader, 0, 0, None, &[])?;
    ensure!(tiff.has_entry(DngTag::DNGVersion), "not a DNG");
    // rawler 0.9's constructor and WellKnownIFD::Raw lookup only use the parsed
    // TIFF and loader; they do not access source bytes. Reuse its raw-IFD
    // selection without mapping the whole file with RawSource::new's
    // populate/WillNeed behaviour.
    let empty = RawSource::new_from_slice(&[]);
    let decoder = DngDecoder::new(&empty, tiff, rawler::global_loader())?;
    Ok(decoder.ifd(&empty, &RawDecodeParams::default(), WellKnownIFD::Raw)?)
}

pub(super) fn probe(reader: &mut (impl Read + Seek)) -> Result<Option<Probed>> {
    match raw_ifd(reader)? {
        Some(ifd) => ifd_probe(&ifd),
        None => Ok(None),
    }
}

/// A raw IFD's dimensions and layout: three samples per pixel with
/// LinearRaw photometry decode as RGB, as [`super::decode`] does.
pub(super) fn ifd_probe(ifd: &IFD) -> Result<Option<Probed>> {
    let tag = |id: u16| ifd.get_entry(id).filter(|e| e.count() > 0);
    let rgb = tag(277).is_some_and(|e| e.force_usize(0) == 3)
        && tag(262).is_some_and(|e| e.force_usize(0) == LINEAR_RAW);
    Ok(ifd_size(ifd)?.map(|size| Probed {
        size,
        layout: if rgb { Layout::Rgb } else { Layout::Mosaic },
    }))
}
const LINEAR_RAW: usize = 34892;

/// The ImageWidth and ImageLength of a raw IFD, when it has both.
fn ifd_size(ifd: &IFD) -> Result<Option<Size>> {
    match (ifd.get_entry(256u16), ifd.get_entry(257u16)) {
        (Some(w), Some(h)) if w.count() > 0 && h.count() > 0 => {
            Ok(Some(Size::new(w.force_usize(0), h.force_usize(0))?))
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, SeekFrom};

    // A reduced preview precedes the real raw IFD. Payloads need not exist for
    // metadata admission; strip offsets point beyond this small fixture.
    fn fixture() -> Vec<u8> {
        fixture_with_cfa(None)
    }
    /// `cfa`: the raw IFD's CFARepeatPatternDim (rows, columns), two SHORTs.
    fn fixture_with_cfa(cfa: Option<(u16, u16)>) -> Vec<u8> {
        let dim =
            cfa.map(|(rows, columns)| (33421, 3, 2, u32::from(rows) | u32::from(columns) << 16));
        fixture_with(dim.as_slice())
    }
    /// `extra`: further raw IFD entries (tag, type, count, value field).
    fn fixture_with(extra: &[(u16, u16, u32, u32)]) -> Vec<u8> {
        let mut bytes = b"II\x2a\0\x08\0\0\0".to_vec();
        // (tag, type, count, value field)
        let mut ifds = [
            vec![
                (254u16, 4u16, 1u32, 1u32),
                (256, 4, 1, 640),
                (257, 4, 1, 480),
                (259, 4, 1, 1),
                (50706, 4, 1, 0x00000401),
            ],
            vec![
                (254, 4, 1, 0),
                (256, 4, 1, 4096),
                (257, 4, 1, 2160),
                (259, 4, 1, 7),
                (273, 4, 1, 1_000_000),
            ],
        ];
        ifds[1].extend_from_slice(extra);
        ifds[1].sort_by_key(|entry| entry.0);
        for (index, entries) in ifds.iter().enumerate() {
            bytes.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            for (tag, kind, count, value) in entries {
                bytes.extend_from_slice(&tag.to_le_bytes());
                bytes.extend_from_slice(&kind.to_le_bytes());
                bytes.extend_from_slice(&count.to_le_bytes());
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            let next = if index == 0 {
                bytes.len() as u32 + 4
            } else {
                0
            };
            bytes.extend_from_slice(&next.to_le_bytes());
        }
        bytes
    }

    struct MetadataOnly {
        inner: Cursor<Vec<u8>>,
        read: usize,
    }
    impl Read for MetadataOnly {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            let count = self.inner.read(out)?;
            self.read += count;
            if count == 0 {
                return Err(std::io::Error::other("pixel payload must not be read"));
            }
            Ok(count)
        }
    }
    impl Seek for MetadataOnly {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(pos)
        }
    }
    #[test]
    fn three_linear_raw_samples_per_pixel_probe_as_rgb() {
        let probe = |extra: &[(u16, u16, u32, u32)]| {
            probe(&mut Cursor::new(fixture_with(extra)))
                .unwrap()
                .unwrap()
                .layout
        };
        let (samples, linear, cfa) = ((277, 3, 1, 3), (262, 3, 1, 34892), (262, 3, 1, 32803));
        assert_eq!(probe(&[samples, linear]), Layout::Rgb);
        assert_eq!(probe(&[samples, cfa]), Layout::Mosaic);
        assert_eq!(probe(&[(277, 3, 1, 1), linear]), Layout::Mosaic);
        assert_eq!(probe(&[]), Layout::Mosaic);
    }
    #[test]
    fn dng_metadata_probe_skips_payload_and_uses_rawler_raw_ifd() {
        let bytes = fixture();
        let source = RawSource::new_from_slice(&bytes);
        let legacy = rawler::get_decoder(&source)
            .unwrap()
            .ifd(&source, &RawDecodeParams::default(), WellKnownIFD::Raw)
            .unwrap()
            .unwrap();
        let mut reader = MetadataOnly {
            inner: Cursor::new(bytes),
            read: 0,
        };
        assert_eq!(
            probe(&mut reader).unwrap(),
            Some(Probed::mosaic(Size::new(4096, 2160).unwrap()))
        );
        assert_eq!(legacy.get_entry(256u16).unwrap().force_usize(0), 4096);
        assert!(reader.read < 4096);
    }
    #[test]
    fn metadata_past_the_head_is_read_from_the_file() {
        let bytes = fixture_with_cfa(Some((6, 6)));
        // Heads ending in the header, in the first IFD, mid-entry in the raw
        // IFD, and past the whole fixture.
        for length in [0, 4, 20, bytes.len() as u64 - 7, 1 << 20] {
            let mut reader = Head::new(Cursor::new(bytes.clone()), length).unwrap();
            let ifd = raw_ifd(&mut reader).unwrap().unwrap();
            assert_eq!(
                ifd_size(&ifd).unwrap(),
                Some(Size::new(4096, 2160).unwrap()),
                "{length}"
            );
        }
    }
    #[test]
    fn head_reads_match_the_underlying_reader() {
        let bytes: Vec<u8> = (0..=255).collect();
        let mut reader = Head::new(Cursor::new(bytes.clone()), 100).unwrap();
        let mut out = [0; 8];
        // Straddling the head, past it, then back inside it.
        reader.seek(SeekFrom::Start(96)).unwrap();
        reader.read_exact(&mut out).unwrap();
        assert_eq!(out, bytes[96..104]);
        reader.seek(SeekFrom::Current(100)).unwrap();
        reader.read_exact(&mut out).unwrap();
        assert_eq!(out, bytes[204..212]);
        assert_eq!(reader.seek(SeekFrom::End(-8)).unwrap(), 248);
        reader.read_exact(&mut out).unwrap();
        assert_eq!(out, bytes[248..]);
        assert_eq!(reader.read(&mut out).unwrap(), 0);
        reader.seek(SeekFrom::Start(3)).unwrap();
        reader.read_exact(&mut out).unwrap();
        assert_eq!(out, bytes[3..11]);
        assert!(reader.seek(SeekFrom::Current(-12)).is_err());
    }
    #[test]
    fn malformed_or_non_dng_metadata_does_not_use_fast_path() {
        assert!(probe(&mut Cursor::new(b"not a TIFF".to_vec())).is_err());
        let mut bytes = fixture();
        // Remove DNGVersion while leaving a valid TIFF structure.
        bytes[58..60].copy_from_slice(&65000u16.to_le_bytes());
        assert!(probe(&mut Cursor::new(bytes)).is_err());
    }
}
