//! Metadata-only sizing for rawler's CR3/CR2/NEF/ARW/RW2/ORF/RAF layouts.
//! Raw selection and sensor dimension corrections follow its corresponding
//! decoders. Preview sizes and dummy decode (which allocates sample storage)
//! must not be used for memory admission.
use super::{Layout, Probed};
use crate::image::Size;
use anyhow::{Context, Result};
use rawler::{
    decoders::{
        FormatHint,
        raf::{FujiIFD, RafTags, parse_raf_format},
    },
    decompressors::ljpeg::LjpegDecompressor,
    formats::{
        bmff::{Bmff, ext_cr3::ccdt::CcdtBox, trak::TrakBox},
        tiff::{GenericTiffReader, IFD, reader::TiffReader},
    },
    rawsource::RawSource,
    tags::{TiffCommonTag as Tag, TiffTag},
};

pub(super) fn probe(source: &RawSource, format: FormatHint) -> Result<Option<Probed>> {
    if format == FormatHint::CR2 {
        let tiff = GenericTiffReader::new(&mut source.reader(), 0, 0, None, &[])?;
        return cr2_probe(source, &tiff);
    }
    Ok(mosaic_size(source, format)?.map(Probed::mosaic))
}

fn mosaic_size(source: &RawSource, format: FormatHint) -> Result<Option<Size>> {
    match format {
        FormatHint::CR3 => {
            let bmff = Bmff::new(source.reader())?;
            let moov = &bmff.filebox.moov;
            // Match rawler's zero-based explicit track override and one-based
            // CCTP raw-track table. A preview or dual-pixel track is not a raw.
            let explicit = std::env::var("RAWLER_CRX_RAW_TRAK")
                .ok()
                .and_then(|v| v.parse().ok());
            let records = moov
                .cr3desc
                .as_ref()
                .map_or(&[][..], |desc| desc.cctp.ccdts.as_slice());
            cr3_size(&moov.traks, cr3_index(records, explicit))
        }
        FormatHint::NEF | FormatHint::ARW | FormatHint::RW2 | FormatHint::ORF => {
            let tiff = GenericTiffReader::new(&mut source.reader(), 0, 0, None, &[])?;
            match format {
                FormatHint::NEF => nef_size(&tiff),
                FormatHint::ARW => arw_size(&tiff),
                FormatHint::RW2 => rw2_size(&tiff),
                FormatHint::ORF => match tiff.find_first_ifd_with_tag(Tag::StripOffsets) {
                    Some(raw) => ifd_size(raw),
                    None => Ok(None),
                },
                _ => unreachable!(),
            }
        }
        FormatHint::RAF => raf_size(source),
        _ => Ok(None),
    }
}

fn integer(ifd: &IFD, tag: impl TiffTag) -> Option<usize> {
    ifd.get_entry(tag)?.value.get_usize(0).ok().flatten()
}

fn text(ifd: &IFD, tag: Tag) -> Option<&str> {
    Some(ifd.get_entry(tag)?.get_string().ok()?.trim_end())
}

fn camera(ifd: &IFD, mode: &str) -> Option<&'static rawler::decoders::Camera> {
    let make = text(ifd, Tag::Make)?;
    let model = text(ifd, Tag::Model)?;
    rawler::global_loader()
        .get_cameras()
        .get(&(make.into(), model.into(), mode.into()))
}

fn ifd_size(ifd: &IFD) -> Result<Option<Size>> {
    match (
        integer(ifd, Tag::ImageWidth),
        integer(ifd, Tag::ImageLength),
    ) {
        (Some(w), Some(h)) => Ok(Some(Size::new(w, h)?)),
        _ => Ok(None),
    }
}

fn cr3_index(records: &[CcdtBox], explicit: Option<usize>) -> Option<usize> {
    explicit.or_else(|| {
        records
            .iter()
            .find(|record| record.image_type == 0)?
            .trak_index
            .checked_sub(1)
            .map(|index| index as usize)
    })
}

fn cr3_size(tracks: &[TrakBox], index: Option<usize>) -> Result<Option<Size>> {
    let Some(cmp1) = index
        .and_then(|index| tracks.get(index))
        .and_then(|track| track.mdia.minf.stbl.stsd.craw.as_ref())
        .and_then(|craw| craw.cmp1.as_ref())
    else {
        return Ok(None);
    };
    Ok(Some(Size::new(
        cmp1.f_width as usize,
        cmp1.f_height as usize,
    )?))
}

fn nef_size(tiff: &GenericTiffReader) -> Result<Option<Size>> {
    let Some(raw) = tiff
        .find_first_ifd_with_tag(Tag::CFAPattern)
        .or_else(|| tiff.find_ifd_with_new_subfile_type(0))
    else {
        return Ok(None);
    };
    let Some(mut size) = ifd_size(raw)? else {
        return Ok(None);
    };
    // The D100 decoder forces its unpacked sensor row width.
    if text(tiff.root_ifd(), Tag::Model) == Some("NIKON D100") {
        size = Size::new(3040, size.height)?;
    }
    Ok(Some(size))
}

/// Panasonic's own sensor dimensions, from the IFD holding the raw offsets as
/// the decoder selects it; high-resolution multishot frames included.
fn rw2_size(tiff: &GenericTiffReader) -> Result<Option<Size>> {
    let Some(raw) = tiff
        .find_ifds_with_tag(Tag::PanaOffsets)
        .first()
        .copied()
        .or_else(|| tiff.find_first_ifd_with_tag(Tag::StripOffsets))
    else {
        return Ok(None);
    };
    match (integer(raw, Tag::PanaWidth), integer(raw, Tag::PanaLength)) {
        (Some(w), Some(h)) => Ok(Some(Size::new(w, h)?)),
        _ => Ok(None),
    }
}

fn arw_size(tiff: &GenericTiffReader) -> Result<Option<Size>> {
    let Some(raw) = tiff.find_first_ifd_with_tag(Tag::StripOffsets) else {
        // Legacy A100/SRF layouts have separate decoder rules.
        return Ok(None);
    };
    let Some(mut size) = ifd_size(raw)? else {
        return Ok(None);
    };
    if integer(raw, Tag::Compression) == Some(32767) {
        let (Some(bits), Some(count)) = (
            camera(tiff.root_ifd(), "")
                .and_then(|camera| camera.bps)
                .or_else(|| integer(raw, Tag::BitsPerSample)),
            integer(raw, Tag::StripByteCounts),
        ) else {
            return Ok(None);
        };
        // ARW1 stores eight more sensor rows than the TIFF height. ARW2
        // identifies itself by the packed bit count matching the strip size.
        let packed = size
            .pixels()
            .checked_mul(bits)
            .context("ARW size overflow")?;
        let stored = count.checked_mul(8).context("ARW strip size overflow")?;
        if packed != stored {
            size = Size::new(
                size.width,
                size.height.checked_add(8).context("ARW height overflow")?,
            )?;
        }
    }
    Ok(Some(size))
}

/// The decoder's raw dimensions: the FujiIFD full size, else the RAF tag
/// block's. The RAF header points to the EXIF JPEG (84), the tag block (92)
/// and the FujiIFD (100), which older files replace with the strip itself.
fn raf_size(source: &RawSource) -> Result<Option<Size>> {
    let pointer = |offset| -> Result<u32> {
        let bytes = source.subview(offset, 4)?;
        Ok(u32::from_be_bytes(bytes.try_into()?))
    };
    let exif = pointer(84)?
        .checked_add(12)
        .context("RAF EXIF offset overflow")?;
    let main = IFD::new_root(&mut source.reader(), exif)?;
    let Some(camera) = camera(&main, "") else {
        return Ok(None);
    };
    if camera.find_hint("fuji_rotation") || camera.find_hint("fuji_rotation_alt") {
        // Rotated SuperCCD output has another size, and `decode` rejects it.
        return Ok(None);
    }
    let fuji = IFD::new_root_with_correction(
        &mut source.reader(),
        0,
        pointer(100)?,
        0,
        10,
        &[FujiIFD::FujiIFD.into()],
    );
    let raw = main
        .find_first_ifd_with_tag(FujiIFD::StripOffsets)
        .or_else(|| {
            fuji.as_ref()
                .ok()?
                .find_first_ifd_with_tag(FujiIFD::StripOffsets)
        });
    let (width, height) = match raw {
        Some(raw) if raw.has_entry(FujiIFD::RawImageFullWidth) => (
            integer(raw, FujiIFD::RawImageFullWidth),
            integer(raw, FujiIFD::RawImageFullHeight),
        ),
        // A FujiIFD without strip offsets fails to decode.
        None if fuji.is_ok() => return Ok(None),
        _ => {
            // The decoder ignores an invalid block until it needs the size.
            let Ok(block) = parse_raf_format(source, pointer(92)?) else {
                return Ok(None);
            };
            let sizes = block.get_entry(RafTags::RawImageFullSize);
            let size = |index| sizes?.value.get_usize(index).ok().flatten();
            (size(1), size(0))
        }
    };
    match (width, height) {
        (Some(w), Some(h)) => Ok(Some(Size::new(w, h)?)),
        _ => Ok(None),
    }
}

fn cr2_probe(source: &RawSource, tiff: &GenericTiffReader) -> Result<Option<Probed>> {
    let Some(raw) = tiff
        .find_first_ifd_with_tag(Tag::Cr2Id)
        .or_else(|| tiff.find_first_ifd_with_tag(Tag::CFAPattern))
    else {
        // Legacy maker-note offsets cannot safely use the root preview size.
        return Ok(None);
    };
    let Some(offset) = integer(raw, Tag::StripOffsets) else {
        return Ok(None);
    };
    let jpeg = LjpegDecompressor::new(source.subview_until_eof(offset as u64)?)
        .map_err(anyhow::Error::msg)?;
    if jpeg.super_h() == 2 {
        // sRAW/mRAW: subsampled YCbCr that rawler converts to RGB, sized by
        // the raw IFD's ImageWidth and ImageLength when it records them, or
        // else by the JPEG rows of three samples per pixel, taken as
        // landscape.
        let size = match ifd_size(raw)? {
            Some(size) => size,
            None => {
                let (width, height) = (jpeg.width() / 3, jpeg.height());
                if width < height {
                    Size::new(height, width)?
                } else {
                    Size::new(width, height)?
                }
            }
        };
        return Ok(Some(Probed {
            size,
            layout: Layout::Rgb,
        }));
    }
    let Some(camera) = camera(tiff.root_ifd(), "") else {
        return Ok(None);
    };
    let (mut width, mut height) = (jpeg.width(), jpeg.height());
    if camera.find_hint("double_line") {
        width /= 2;
        height = height.checked_mul(2).context("CR2 height overflow")?;
    }
    Ok(Some(Probed::mosaic(Size::new(width, height)?)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawler::formats::bmff::{
        BoxHeader,
        ext_cr3::{cmp1::Cmp1Box, craw::CrawBox},
    };

    type Entry = (u16, u16, Vec<u8>);
    fn long(tag: u16, value: u32) -> Entry {
        (tag, 4, value.to_le_bytes().to_vec())
    }
    fn string(tag: u16, value: &str) -> Entry {
        (tag, 2, value.bytes().chain([0]).collect())
    }
    // Independent little-endian TIFF with separate preview and sensor IFDs.
    // No sample payload is needed for a metadata probe.
    /// Every fixture here is a mosaic: its probed size.
    fn probe(source: &RawSource, format: FormatHint) -> Result<Option<Size>> {
        let probed = super::probe(source, format)?;
        assert!(probed.is_none_or(|p| p.layout == Layout::Mosaic));
        Ok(probed.map(|p| p.size))
    }
    fn source(ifds: &[Vec<Entry>]) -> RawSource {
        let mut offsets = Vec::new();
        let mut end = 8;
        for entries in ifds {
            offsets.push(end);
            end += 2 + entries.len() * 12 + 4;
        }
        let mut data = vec![0; end];
        data[..8].copy_from_slice(&[73, 73, 42, 0, 8, 0, 0, 0]);
        for (index, entries) in ifds.iter().enumerate() {
            let offset = offsets[index];
            data[offset..offset + 2].copy_from_slice(&(entries.len() as u16).to_le_bytes());
            let mut entries = entries.clone();
            entries.sort_by_key(|entry| entry.0);
            for (i, (tag, kind, value)) in entries.iter().enumerate() {
                let slot = offset + 2 + 12 * i;
                data[slot..slot + 2].copy_from_slice(&tag.to_le_bytes());
                data[slot + 2..slot + 4].copy_from_slice(&kind.to_le_bytes());
                let count = value.len() / if *kind == 4 { 4 } else { 1 };
                data[slot + 4..slot + 8].copy_from_slice(&(count as u32).to_le_bytes());
                if value.len() <= 4 {
                    data[slot + 8..slot + 8 + value.len()].copy_from_slice(value);
                } else {
                    let next = data.len() as u32;
                    data[slot + 8..slot + 12].copy_from_slice(&next.to_le_bytes());
                    data.extend(value);
                    if data.len() % 2 != 0 {
                        data.push(0);
                    }
                }
            }
            let next = offsets.get(index + 1).copied().unwrap_or(0) as u32;
            let slot = offset + 2 + 12 * entries.len();
            data[slot..slot + 4].copy_from_slice(&next.to_le_bytes());
        }
        RawSource::new_from_slice(&data)
    }

    fn preview() -> Vec<Entry> {
        vec![long(254, 1), long(256, 640), long(257, 480)]
    }

    #[test]
    fn nef_uses_sensor_ifd_and_d100_row_correction_without_sample_data() {
        let sensor = vec![
            long(254, 0),
            long(256, 4992),
            long(257, 3280),
            (33422, 1, vec![0, 1, 1, 2]),
        ];
        let src = source(&[preview(), sensor.clone()]);
        assert_eq!(
            probe(&src, FormatHint::NEF).unwrap(),
            Some(Size::new(4992, 3280).unwrap())
        );
        let mut root = preview();
        root.push(string(272, "NIKON D100"));
        let src = source(&[root, sensor]);
        assert_eq!(
            probe(&src, FormatHint::NEF).unwrap(),
            Some(Size::new(3040, 3280).unwrap())
        );
        assert_eq!(probe(&source(&[preview()]), FormatHint::NEF).unwrap(), None);
    }

    #[test]
    fn rw2_uses_panasonic_sensor_tags_and_orf_its_strip_ifd() {
        // Panasonic's width/length tags override the TIFF image size.
        let raw = vec![
            long(2, 10368),
            long(3, 7776),
            long(256, 5184),
            long(280, 4096),
        ];
        assert_eq!(
            probe(&source(&[raw]), FormatHint::RW2).unwrap(),
            Some(Size::new(10368, 7776).unwrap())
        );
        let stripped = vec![long(2, 4592), long(3, 3448), long(273, 4096)];
        assert_eq!(
            probe(&source(&[preview(), stripped]), FormatHint::RW2).unwrap(),
            Some(Size::new(4592, 3448).unwrap())
        );
        assert_eq!(probe(&source(&[preview()]), FormatHint::RW2).unwrap(), None);
        let sensor = vec![long(256, 4640), long(257, 3472), long(273, 4096)];
        assert_eq!(
            probe(&source(&[preview(), sensor]), FormatHint::ORF).unwrap(),
            Some(Size::new(4640, 3472).unwrap())
        );
        assert_eq!(probe(&source(&[preview()]), FormatHint::ORF).unwrap(), None);
    }

    #[test]
    fn arw1_extra_rows_and_arw2_packed_dimensions_ignore_preview_size() {
        let mut sensor = vec![
            long(256, 80),
            long(257, 60),
            long(258, 12),
            long(259, 32767),
            long(273, 0),
            long(279, 7200),
        ];
        let src = source(&[preview(), sensor.clone()]);
        assert_eq!(
            probe(&src, FormatHint::ARW).unwrap(),
            Some(Size::new(80, 60).unwrap())
        );
        sensor.last_mut().unwrap().2 = 7201u32.to_le_bytes().to_vec();
        let src = source(&[preview(), sensor]);
        assert_eq!(
            probe(&src, FormatHint::ARW).unwrap(),
            Some(Size::new(80, 68).unwrap())
        );
        assert_eq!(probe(&source(&[preview()]), FormatHint::ARW).unwrap(), None);
    }

    #[test]
    fn arw_packed_dimensions_use_camera_bit_depth_override() {
        let mut root = preview();
        root.extend([string(271, "SONY"), string(272, "ILCE-7RM3")]);
        let sensor = vec![
            long(256, 80),
            long(257, 60),
            long(258, 14),
            long(259, 32767),
            long(273, 0),
            long(279, 4800),
        ];
        let src = source(&[root, sensor]);
        assert_eq!(
            probe(&src, FormatHint::ARW).unwrap(),
            Some(Size::new(80, 60).unwrap())
        );
    }

    #[test]
    fn cr2_reads_jpeg_header_and_double_line_hint_without_decoding_entropy() {
        let mut root = preview();
        root.extend([string(271, "Canon"), string(272, "Canon EOS 5D Mark IV")]);
        let mut sensor = vec![long(273, 0), long(0xc5d8, 1)];
        let offset = source(&[root.clone(), sensor.clone()]).buf().len() as u32;
        sensor[0].2 = offset.to_le_bytes().to_vec();
        let mut data = source(&[root, sensor]).buf().to_vec();
        let samples = vec![2000; 40 * 10];
        let jpeg = rawler::ljpeg92::LjpegCompressor::new(&samples, 40, 10, 1, 14, 1, 0, 0)
            .unwrap()
            .encode()
            .unwrap();
        let sos = jpeg
            .windows(2)
            .position(|marker| marker == [0xff, 0xda])
            .unwrap();
        let length = u16::from_be_bytes([jpeg[sos + 2], jpeg[sos + 3]]) as usize;
        data.extend_from_slice(&jpeg[..sos + 2 + length]);
        let src = RawSource::new_from_slice(&data);
        assert_eq!(
            probe(&src, FormatHint::CR2).unwrap(),
            Some(Size::new(20, 20).unwrap())
        );
        assert_eq!(probe(&source(&[preview()]), FormatHint::CR2).unwrap(), None);
    }

    /// RAF header, EXIF TIFF, FujiIFD and RAF tag block, without samples.
    fn raf(model: &str, fuji: Option<(u32, u32)>, block: (u16, u16)) -> RawSource {
        fn put(data: &mut Vec<u8>, pointer: usize, bytes: &[u8]) {
            let offset = data.len() as u32;
            data[pointer..pointer + 4].copy_from_slice(&offset.to_be_bytes());
            data.extend_from_slice(bytes);
        }
        let mut data = b"FUJIFILMCCD-RAW 0201".to_vec();
        data.resize(108, 0);
        // The EXIF TIFF follows a 12-byte JPEG/APP1 prefix.
        let exif = source(&[vec![string(271, "FUJIFILM"), string(272, model)]]);
        put(&mut data, 84, &[&[0; 12], exif.buf()].concat());
        match fuji {
            Some((w, h)) => {
                let tiff = source(&[vec![long(0xf001, w), long(0xf002, h), long(0xf007, 0)]]);
                put(&mut data, 100, tiff.buf());
            }
            // Older files point straight at the strip.
            None => put(&mut data, 100, &[0; 16]),
        }
        let mut tags = 1u32.to_be_bytes().to_vec();
        tags.extend([1, 0, 0, 4]);
        tags.extend(block.1.to_be_bytes());
        tags.extend(block.0.to_be_bytes());
        put(&mut data, 92, &tags);
        RawSource::new_from_slice(&data)
    }

    #[test]
    fn raf_uses_fuji_ifd_full_size_then_raf_tag_block() {
        let src = raf("X-T100", Some((6160, 4032)), (6016, 4014));
        assert_eq!(
            probe(&src, FormatHint::RAF).unwrap(),
            Some(Size::new(6160, 4032).unwrap())
        );
        let src = raf("X-T100", None, (6016, 4014));
        assert_eq!(
            probe(&src, FormatHint::RAF).unwrap(),
            Some(Size::new(6016, 4014).unwrap())
        );
        // Rotated SuperCCD and unknown cameras stay unsized.
        let src = raf("FinePix S5Pro", Some((6160, 4032)), (6016, 4014));
        assert_eq!(probe(&src, FormatHint::RAF).unwrap(), None);
        let src = raf("X-T0", Some((6160, 4032)), (6016, 4014));
        assert_eq!(probe(&src, FormatHint::RAF).unwrap(), None);
    }

    /// Bypasses the loader's X-Trans rejection: the probe must equal the
    /// decoder's raw size for every RAF sensor layout.
    #[test]
    fn raf_dataset_probes_match_decoded_raw_size() {
        let Some(root) = std::env::var_os("VKRAW_RAW_DATASET") else {
            eprintln!("Set VKRAW_RAW_DATASET to audit RAF sensor probes");
            return;
        };
        let mut checked = 0;
        for entry in std::fs::read_dir(root).unwrap() {
            let path = entry.unwrap().path();
            if !path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("raf"))
            {
                continue;
            }
            let src = RawSource::new(&path).unwrap();
            let decoder = rawler::get_decoder(&src).unwrap();
            let raw = decoder.raw_image(&src, &Default::default(), false).unwrap();
            assert_eq!(
                probe(&src, FormatHint::RAF).unwrap(),
                Some(Size::new(raw.width, raw.height).unwrap()),
                "{}",
                path.display()
            );
            checked += 1;
        }
        eprintln!("{checked} RAF probes match decoded raw dimensions");
    }

    #[test]
    fn cr3_uses_selected_raw_cmp1_dimensions_and_checks_track_indices() {
        let records = [
            CcdtBox {
                image_type: 2,
                trak_index: 1,
                ..Default::default()
            },
            CcdtBox {
                image_type: 0,
                trak_index: 2,
                ..Default::default()
            },
            CcdtBox {
                image_type: 4,
                trak_index: 3,
                ..Default::default()
            },
        ];
        let mut tracks = vec![TrakBox::default(); 3];
        tracks[1].mdia.minf.stbl.stsd.craw = Some(CrawBox {
            width: 640,
            height: 480,
            cmp1: Some(Cmp1Box {
                header: BoxHeader::default(),
                unknown1: 0,
                header_size: 0,
                version: 0,
                version_sub: 0,
                f_width: 7128,
                f_height: 4732,
                tile_width: 0,
                tile_height: 0,
                n_bits: 14,
                n_planes: 4,
                cfa_layout: 0,
                enc_type: 0,
                image_levels: 0,
                has_tile_cols: 0,
                has_tile_rows: 0,
                mdat_hdr_size: 0,
                ext_header: 0,
                median_bits: 0,
            }),
            ..Default::default()
        });
        assert_eq!(
            cr3_size(&tracks, cr3_index(&records, None)).unwrap(),
            Some(Size::new(7128, 4732).unwrap())
        );
        assert_eq!(
            cr3_size(&tracks, cr3_index(&records, Some(0))).unwrap(),
            None
        );
        assert_eq!(cr3_size(&tracks, Some(3)).unwrap(), None);
        assert_eq!(cr3_index(&[CcdtBox::default()], None), None);
        assert_eq!(cr3_index(&records[2..], None), None);
        assert_eq!(
            probe(&source(&[preview()]), FormatHint::Unknown).unwrap(),
            None
        );
        tracks[1]
            .mdia
            .minf
            .stbl
            .stsd
            .craw
            .as_mut()
            .unwrap()
            .cmp1
            .as_mut()
            .unwrap()
            .f_width = 0;
        assert!(cr3_size(&tracks, Some(1)).is_err());
    }
}
