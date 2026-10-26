//! Seek-based DNG metadata probing, without prefetching the pixel payload.
use crate::image::Size;
use anyhow::{Result, ensure};
use rawler::{
    decoders::{Decoder, WellKnownIFD, dng::DngDecoder},
    formats::tiff::{GenericTiffReader, reader::TiffReader},
    rawsource::RawSource,
    tags::DngTag,
};
use std::io::{Read, Seek};

pub(super) fn probe(reader: &mut (impl Read + Seek)) -> Result<Option<Size>> {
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
    let Some(ifd) = decoder.ifd(WellKnownIFD::Raw)? else {
        return Ok(None);
    };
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
        let mut bytes = b"II\x2a\0\x08\0\0\0".to_vec();
        let ifds = [
            vec![
                (254u16, 1u32),
                (256, 640),
                (257, 480),
                (259, 1),
                (50706, 0x00000401),
            ],
            vec![
                (254, 0),
                (256, 4096),
                (257, 2160),
                (259, 7),
                (273, 1_000_000),
            ],
        ];
        for (index, entries) in ifds.iter().enumerate() {
            bytes.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            for (tag, value) in entries {
                bytes.extend_from_slice(&tag.to_le_bytes());
                bytes.extend_from_slice(&4u16.to_le_bytes());
                bytes.extend_from_slice(&1u32.to_le_bytes());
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
    fn malformed_or_non_dng_metadata_does_not_use_fast_path() {
        assert!(probe(&mut Cursor::new(b"not a TIFF".to_vec())).is_err());
        let mut bytes = fixture();
        // Remove DNGVersion while leaving a valid TIFF structure.
        bytes[58..60].copy_from_slice(&65000u16.to_le_bytes());
        assert!(probe(&mut Cursor::new(bytes)).is_err());
    }
}
