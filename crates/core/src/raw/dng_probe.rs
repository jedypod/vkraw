//! Seek-based DNG metadata probing, without prefetching the pixel payload.
use crate::image::{CfaKind, Size};
use anyhow::{Result, ensure};
use rawler::{
    decoders::{Decoder, WellKnownIFD, dng::DngDecoder},
    formats::tiff::{GenericTiffReader, IFD, reader::TiffReader},
    rawsource::RawSource,
    tags::DngTag,
};
use std::{
    io::{Read, Seek},
    rc::Rc,
};

/// The raw IFD rawler would select, read with seeks.
fn raw_ifd(reader: &mut (impl Read + Seek)) -> Result<Option<Rc<IFD>>> {
    let tiff = GenericTiffReader::new(reader, 0, 0, None, &[])?;
    ensure!(tiff.has_entry(DngTag::DNGVersion), "not a DNG");
    // rawler 0.8's constructor only stores the parsed TIFF and loader; it does
    // not access source bytes. Reuse its raw-IFD selection without mapping the
    // whole file with RawSource::new's populate/WillNeed behaviour.
    let decoder = DngDecoder::new(
        &RawSource::new_from_slice(&[]),
        tiff,
        rawler::global_loader(),
    )?;
    Ok(decoder.ifd(WellKnownIFD::Raw)?)
}

pub(super) fn probe(reader: &mut (impl Read + Seek)) -> Result<Option<Size>> {
    match raw_ifd(reader)? {
        Some(ifd) => ifd_size(&ifd),
        None => Ok(None),
    }
}

/// The CFA kind of a DNG's raw IFD ([`ifd_cfa`]).
pub(super) fn probe_cfa(reader: &mut (impl Read + Seek)) -> Result<Option<CfaKind>> {
    Ok(raw_ifd(reader)?.map(|ifd| ifd_cfa(&ifd)))
}

/// The ImageWidth and ImageLength of a raw IFD, when it has both.
pub(super) fn ifd_size(ifd: &IFD) -> Result<Option<Size>> {
    match (ifd.get_entry(256u16), ifd.get_entry(257u16)) {
        (Some(w), Some(h)) if w.count() > 0 && h.count() > 0 => {
            Ok(Some(Size::new(w.force_usize(0), h.force_usize(0))?))
        }
        _ => Ok(None),
    }
}

/// The CFA kind from a raw IFD's CFARepeatPatternDim: 6x6 is X-Trans, anything
/// else (2x2, or none for linear sources) counts as Bayer.
pub(super) fn ifd_cfa(ifd: &IFD) -> CfaKind {
    let xtrans = ifd
        .get_entry(33421u16)
        .is_some_and(|dim| dim.count() == 2 && dim.force_usize(0) == 6 && dim.force_usize(1) == 6);
    if xtrans {
        CfaKind::XTrans
    } else {
        CfaKind::Bayer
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
        if let Some((rows, columns)) = cfa {
            ifds[1].push((33421, 3, 2, u32::from(rows) | u32::from(columns) << 16));
        }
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
    fn dng_metadata_probe_skips_payload_and_uses_rawler_raw_ifd() {
        let bytes = fixture();
        let legacy = rawler::get_decoder(&RawSource::new_from_slice(&bytes))
            .unwrap()
            .ifd(WellKnownIFD::Raw)
            .unwrap()
            .unwrap();
        let mut reader = MetadataOnly {
            inner: Cursor::new(bytes),
            read: 0,
        };
        assert_eq!(
            probe(&mut reader).unwrap(),
            Some(Size::new(4096, 2160).unwrap())
        );
        assert_eq!(legacy.get_entry(256u16).unwrap().force_usize(0), 4096);
        assert!(reader.read < 4096);
    }
    #[test]
    fn cfa_kind_comes_from_the_raw_ifd_pattern_dimensions() {
        for (dims, expected) in [
            (None, CfaKind::Bayer),
            (Some((2, 2)), CfaKind::Bayer),
            (Some((6, 6)), CfaKind::XTrans),
        ] {
            let mut reader = Cursor::new(fixture_with_cfa(dims));
            assert_eq!(probe_cfa(&mut reader).unwrap(), Some(expected), "{dims:?}");
        }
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
