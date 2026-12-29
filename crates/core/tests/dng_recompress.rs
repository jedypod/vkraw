//! Integration tests for DNG recompression, XLog quantization, metadata fidelity,
//! and corrupt-file handling.

#[path = "../../../tests/support/prores_raw.rs"]
mod prores_raw_support;

use rawler::{
    CFA, RawImage, RawImageData,
    decoders::{Camera, RawDecodeParams, WellKnownIFD},
    dng::{
        CompressionParams, CropMode, DNG_VERSION_V1_4, DngCompression, DngPhotometricConversion,
        opcodes::{FixBadPixelsConstant, Opcode, OpcodeList},
        writer::DngWriter,
    },
    formats::tiff::{Rational, SRational},
    imgop::{Dim2, Point, Rect},
    pixarray::PixU16,
    rawimage::{BlackLevel, CFAConfig, RawPhotometricInterpretation, WhiteLevel},
    rawsource::RawSource,
    tags::{DngTag, ExifTag, TiffCommonTag},
};
use std::{io::Cursor, path::Path, sync::atomic::AtomicBool};
use vkraw_core::{
    dng::{
        BaselineExposurePolicy, Compression, Quantization, RecompressOptions, SequenceEncoding,
        jxl_available, recompress_file, recompress_source,
    },
    raw,
    source::FrameSource,
};

const CINEMA_REEL_NAME: u16 = 0xC789;
const CINEMA_CAMERA_LABEL: u16 = 0xC7A1;

/// Build a synthetic 12-bit Sigma-fp-like DNG with fractional BlackLevel,
/// DefaultCrop, BaselineExposure, CinemaDNG tags, XMP, RawDataUniqueID, and
/// optional OpcodeList1 / OpcodeList3.
fn write_synthetic_12bit_dng(path: &Path, black_num: u32, with_op1: bool) -> Vec<u16> {
    let (w, h) = (256, 256);
    let mut cam = Camera::new();
    cam.cfa = CFA::new("RGGB");
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let v = match (x, y) {
                (0, 0) => 250,  // below black noise
                (1, 0) => 256,  // right at black
                (2, 0) => 260,  // deep shadow
                (3, 0) => 4095, // peak white
                // Actual 0-valued bad pixel when with_op1 is true so FixBadPixelsConstant(0)
                // is exercised and verified (surrounded by ~600 DN neighbours).
                (8, 8) if with_op1 => 0,
                _ => 256 + ((x * 8 + y * 7) % 3840),
            };
            pixels.push(v as u16);
        }
    }
    let mut img = RawImage::new(
        cam.clone(),
        PixU16::new_with(pixels.clone(), w, h),
        1,
        [2.0, 1.0, 1.5, f32::NAN],
        RawPhotometricInterpretation::Cfa(CFAConfig::new_from_camera(&cam)),
        Some(BlackLevel::new(
            &[
                Rational::new(black_num, 1024),
                Rational::new(black_num, 1024),
                Rational::new(black_num, 1024),
                Rational::new(black_num, 1024),
            ],
            2,
            2,
            1,
        )),
        Some(WhiteLevel::new(vec![4095])),
        false,
    );
    img.bps = 12;
    img.clean_make = "SIGMA".into();
    img.clean_model = "fp".into();
    img.active_area = Some(Rect::new(Point::new(0, 0), Dim2::new(w, h)));
    img.crop_area = Some(Rect::new(Point::new(4, 2), Dim2::new(w - 8, h - 4)));
    img.baseline_exposure = Some(SRational::new(3, 1));
    if with_op1 {
        img.dng_opcodes_1 = Some(OpcodeList::new(vec![Opcode::FixBadPixelsConstant(
            FixBadPixelsConstant {
                version: 0x0103_0000,
                flags: 0,
                constant: 0,
                bayer_phase: 0,
            },
        )]));
    }

    let mut buf = Cursor::new(Vec::new());
    let mut dng = DngWriter::new(&mut buf, DNG_VERSION_V1_4).unwrap();
    dng.load_base_tags(&img).unwrap();
    dng.root_ifd_mut()
        .add_tag(TiffCommonTag::TimeCodes, [1u8, 2, 3, 4, 5, 6, 7, 8]);
    dng.root_ifd_mut()
        .add_tag(TiffCommonTag::FrameFrate, SRational::new(24, 1));
    dng.root_ifd_mut()
        .add_tag(TiffCommonTag::TStop, Rational::new(4, 1));
    dng.root_ifd_mut().add_untyped_tag(CINEMA_REEL_NAME, "A002");
    dng.root_ifd_mut().add_untyped_tag(CINEMA_CAMERA_LABEL, "A");
    dng.root_ifd_mut()
        .add_tag(DngTag::RawDataUniqueID, [0x11u8; 16]);
    dng.xpacket(b"<x:xmpmeta>test-xmp</x:xmpmeta>").unwrap();

    let mut frame = dng.subframe_on_root(0);
    frame
        .raw_image(
            &img,
            CropMode::Best,
            DngCompression::Uncompressed,
            DngPhotometricConversion::Original,
            &CompressionParams::default(),
        )
        .unwrap();
    frame.finalize().unwrap();
    dng.close().unwrap();

    std::fs::write(path, buf.into_inner()).unwrap();
    pixels
}

#[test]
fn lj92_source_preserving_roundtrip_keeps_pixels_and_all_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let src_path = dir.path().join("src.DNG");
    let dst_path = dir.path().join("dst.DNG");
    let orig_pixels = write_synthetic_12bit_dng(&src_path, 262_118, false);

    let opts = RecompressOptions {
        compression: Compression::Lj92 { predictor: 7 },
        quantization: Quantization::Source { bits: None },
        baseline_exposure: BaselineExposurePolicy::Preserve,
        ..Default::default()
    };
    let cancel = AtomicBool::new(false);
    let report = recompress_file(&src_path, &dst_path, &opts, None, &cancel).unwrap();
    // Uncompressed DNG fixture is written at 16-bit container precision by DngWriter.
    assert_eq!(report.src_bps, 16);
    assert_eq!(report.dst_bps, 16);
    assert_eq!(report.stored_bps, 16);
    assert!(report.output_bytes < report.input_bytes);

    let src = RawSource::new(&dst_path).unwrap();
    let dec = rawler::get_decoder(&src).unwrap();
    let params = RawDecodeParams {
        image_index: 0,
        verify_digest: true,
    };
    let decoded = dec.raw_image(&src, &params, false).unwrap();
    assert_eq!(decoded.bps, 16);
    assert_eq!(
        decoded.crop_area,
        Some(Rect::new(Point::new(4, 2), Dim2::new(248, 252)))
    );
    assert_eq!(decoded.baseline_exposure, Some(SRational::new(3, 1)));
    assert_eq!(decoded.blacklevel.levels[0], Rational::new(262_118, 1024));
    let RawImageData::Integer(pix) = &decoded.data else {
        panic!("integer");
    };
    assert_eq!(pix, &orig_pixels);

    // Verify CinemaDNG tags, XMP (tag 700), and RawDataUniqueID survived.
    let root = dec.ifd(&src, &params, WellKnownIFD::Root).unwrap().unwrap();
    assert!(root.get_entry(TiffCommonTag::TimeCodes).is_some());
    assert!(root.get_entry(TiffCommonTag::FrameFrate).is_some());
    assert!(root.get_entry(TiffCommonTag::TStop).is_some());
    assert!(root.get_entry(CINEMA_REEL_NAME).is_some());
    assert!(root.get_entry(CINEMA_CAMERA_LABEL).is_some());
    assert!(root.get_entry(DngTag::RawDataUniqueID).is_some());
    let xmp_bytes = root
        .get_entry(ExifTag::ApplicationNotes)
        .unwrap()
        .value
        .get_data()
        .unwrap();
    assert_eq!(xmp_bytes, b"<x:xmpmeta>test-xmp</x:xmpmeta>");
}

#[test]
fn lj92_10bit_xlog_preserves_shadows_updates_baseline_exposure_and_applies_opcodelist1() {
    let dir = tempfile::tempdir().unwrap();
    let src_path = dir.path().join("src_op1.DNG");
    let dst_path = dir.path().join("dst_10b.DNG");
    let orig_pixels = write_synthetic_12bit_dng(&src_path, 262_118, true);

    let seq = SequenceEncoding::resolve_from_file(&src_path, Quantization::Log { bits: Some(10) })
        .unwrap();
    assert!(seq.solved_toe().is_some());

    let opts = RecompressOptions {
        compression: Compression::Lj92 { predictor: 7 },
        quantization: Quantization::Log { bits: Some(10) },
        baseline_exposure: BaselineExposurePolicy::Set(1.75),
        ..Default::default()
    };
    let cancel = AtomicBool::new(false);
    let report = recompress_file(&src_path, &dst_path, &opts, Some(&seq), &cancel).unwrap();
    assert_eq!(report.dst_bps, 10);
    assert_eq!(report.stored_bps, 10);

    let src = RawSource::new(&dst_path).unwrap();
    let dec = rawler::get_decoder(&src).unwrap();
    let params = RawDecodeParams::default();
    let decoded = dec.raw_image(&src, &params, false).unwrap();
    assert_eq!(decoded.bps, 10);
    assert_eq!(decoded.baseline_exposure, Some(SRational::new(1750, 1000)));
    // OpcodeList1 must have been applied and stripped.
    assert!(decoded.dng_opcodes_1.is_none());
    // Original RawDataUniqueID should NOT be reused for quantized pixel data.
    let root = dec.ifd(&src, &params, WellKnownIFD::Root).unwrap().unwrap();
    assert!(root.get_entry(DngTag::RawDataUniqueID).is_none());

    // Exact shadow reconstruction through vkraw's own reader, plus verify that
    // the actual 0-valued bad pixel at (8, 8) was repaired by OpcodeList1.
    let frame = raw::load(&dst_path).unwrap();
    let bl = 262_118.0_f32 / 1024.0;
    let scale = 4095.0 - bl;
    let bad_idx = 8 * 256 + 8;
    let repaired_dn = frame.mosaic.samples()[bad_idx] * scale + bl;
    assert!(
        repaired_dn > 300.0,
        "bad pixel at (8,8) was not repaired by OpcodeList1: got {repaired_dn}"
    );
    for (i, &orig) in orig_pixels.iter().enumerate() {
        if i == bad_idx {
            continue;
        }
        let got_dn = frame.mosaic.samples()[i] * scale + bl;
        if orig <= 260 {
            assert!(
                (got_dn - f32::from(orig)).abs() < 1e-3,
                "shadow pixel {i} (orig={orig}) drifted to {got_dn}"
            );
        } else {
            assert!(
                (got_dn - f32::from(orig)).abs() <= 6.0,
                "highlight pixel {i} (orig={orig}) error too high: {got_dn}"
            );
        }
    }
}

#[test]
fn sequence_encoding_stays_identical_across_half_dn_blacklevel_crossing() {
    let dir = tempfile::tempdir().unwrap();
    let f1 = dir.path().join("f1.DNG");
    let f2 = dir.path().join("f2.DNG");
    let out1 = dir.path().join("out1.DNG");
    let out2 = dir.path().join("out2.DNG");
    // Frame 1 has BL = 255.48 (< .5), Frame 2 has BL = 255.52 (> .5).
    write_synthetic_12bit_dng(&f1, 261_612, false);
    write_synthetic_12bit_dng(&f2, 261_652, false);

    let seq =
        SequenceEncoding::resolve_from_file(&f1, Quantization::Log { bits: Some(10) }).unwrap();
    let opts = RecompressOptions {
        compression: Compression::Lj92 { predictor: 7 },
        quantization: Quantization::Log { bits: Some(10) },
        ..Default::default()
    };
    let cancel = AtomicBool::new(false);
    recompress_file(&f1, &out1, &opts, Some(&seq), &cancel).unwrap();
    recompress_file(&f2, &out2, &opts, Some(&seq), &cancel).unwrap();

    let read_lut = |p: &Path| {
        let src = RawSource::new(p).unwrap();
        let dec = rawler::get_decoder(&src).unwrap();
        dec.raw_image(&src, &RawDecodeParams::default(), false)
            .unwrap()
            .linearization_table
            .unwrap()
    };
    assert_eq!(read_lut(&out1), read_lut(&out2));
}

#[test]
fn corrupt_all_zero_dng_fails_cleanly_without_leaving_output_or_temp_files() {
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("zeroed.DNG");
    let out_dir = dir.path().join("out");
    std::fs::create_dir(&out_dir).unwrap();
    let dst = out_dir.join("zeroed.DNG");
    std::fs::write(&bad, vec![0u8; 64 * 1024]).unwrap();

    let opts = RecompressOptions::default();
    let cancel = AtomicBool::new(false);
    assert!(recompress_file(&bad, &dst, &opts, None, &cancel).is_err());
    assert!(!dst.exists());
    assert_eq!(std::fs::read_dir(&out_dir).unwrap().count(), 0);
}

#[test]
fn jxl_lossless_and_lossy_roundtrip_when_libjxl_present() {
    if jxl_available().is_err() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let src_path = dir.path().join("src.DNG");
    let orig_pixels = write_synthetic_12bit_dng(&src_path, 262_118, false);
    let cancel = AtomicBool::new(false);

    // Lossless 10-bit XLog JXL (16-bit container).
    let dst_ll = dir.path().join("ll_10b.DNG");
    let opts_ll = RecompressOptions {
        compression: Compression::JxlLossless { effort: 3 },
        quantization: Quantization::Log { bits: Some(10) },
        ..Default::default()
    };
    let rep_ll = recompress_file(&src_path, &dst_ll, &opts_ll, None, &cancel).unwrap();
    assert_eq!(rep_ll.dst_bps, 10);
    assert_eq!(rep_ll.stored_bps, 16);
    let frame = raw::load(&dst_ll).unwrap();
    let bl = 262_118.0_f32 / 1024.0;
    let scale = 4095.0 - bl;
    for (i, &orig) in orig_pixels.iter().enumerate() {
        let got_dn = frame.mosaic.samples()[i] * scale + bl;
        if orig <= 260 {
            assert!((got_dn - f32::from(orig)).abs() < 1e-3);
        }
    }

    // Lossy JXL (16-bit XYB).
    let dst_lossy = dir.path().join("lossy.DNG");
    let opts_lossy = RecompressOptions {
        compression: Compression::JxlLossy {
            distance: 0.5,
            effort: 7,
            decode_speed: 4,
        },
        quantization: Quantization::Source { bits: None },
        ..Default::default()
    };
    recompress_file(&src_path, &dst_lossy, &opts_lossy, None, &cancel).unwrap();
    assert!(raw::load(&dst_lossy).is_ok());

    // Invalid: lossy JXL + quantization rejected.
    let bad_opts = RecompressOptions {
        compression: Compression::JxlLossy {
            distance: 0.5,
            effort: 7,
            decode_speed: 4,
        },
        quantization: Quantization::Log { bits: Some(10) },
        ..Default::default()
    };
    assert!(bad_opts.validate().is_err());
}

#[test]
fn source_linearization_preserves_existing_table_and_linear_expands_it() {
    let dir = tempfile::tempdir().unwrap();
    let src_12 = dir.path().join("src12.DNG");
    let src_10_log = dir.path().join("src10_log.DNG");
    write_synthetic_12bit_dng(&src_12, 262_118, false);

    let cancel = AtomicBool::new(false);
    // First create a 10-bit XLog DNG with a LinearizationTable.
    let opts_make_lut = RecompressOptions {
        compression: Compression::Lj92 { predictor: 7 },
        quantization: Quantization::Log { bits: Some(10) },
        ..Default::default()
    };
    recompress_file(&src_12, &src_10_log, &opts_make_lut, None, &cancel).unwrap();

    let read_lut = |p: &Path| {
        let s = RawSource::new(p).unwrap();
        let d = rawler::get_decoder(&s).unwrap();
        let img = d.raw_image(&s, &RawDecodeParams::default(), false).unwrap();
        (img.bps, img.linearization_table)
    };
    let (lut_bps, orig_lut) = read_lut(&src_10_log);
    assert_eq!(lut_bps, 10);
    let orig_lut = orig_lut.expect("source 10-bit log should have a LinearizationTable");

    // Source linearization at 12-bit keeps the source LUT verbatim.
    let dst_keep = dir.path().join("keep_lut.DNG");
    let opts_keep = RecompressOptions {
        compression: Compression::Lj92 { predictor: 7 },
        quantization: Quantization::Source { bits: Some(12) },
        ..Default::default()
    };
    recompress_file(&src_10_log, &dst_keep, &opts_keep, None, &cancel).unwrap();
    let (kept_bps, kept_lut) = read_lut(&dst_keep);
    assert_eq!(kept_bps, 12);
    assert_eq!(kept_lut.as_deref(), Some(orig_lut.as_slice()));

    // Linearization::Source rejects reducing 12-bit linear codes into 10-bit.
    assert!(
        SequenceEncoding::resolve_from_file(&src_12, Quantization::Source { bits: Some(10) })
            .is_err()
    );

    // Linear with Source bit depth expands the source LUT into linear samples with no table.
    let dst_lin = dir.path().join("expanded_lin.DNG");
    let opts_lin = RecompressOptions {
        compression: Compression::Lj92 { predictor: 7 },
        quantization: Quantization::Linear { bits: None },
        ..Default::default()
    };
    recompress_file(&src_10_log, &dst_lin, &opts_lin, None, &cancel).unwrap();
    let (lin_bps, lin_lut) = read_lut(&dst_lin);
    assert_eq!(lin_bps, 12);
    assert!(lin_lut.is_none());
}

#[test]
fn prores_raw_clip_transcodes_to_dng_matching_direct_decode() {
    let dir = tempfile::tempdir().unwrap();
    let clip_path = dir.path().join("clip.mov");
    let spec = prores_raw_support::spec();
    prores_raw_support::write_clip(&clip_path, &spec, 1, (24, 1));

    let source = FrameSource::clip_frame(&clip_path, 0);
    let direct = match vkraw_core::source::decode(
        &source,
        raw::DecodeRequest {
            normalize: raw::Normalize::Yes,
            orient: Default::default(),
            samples: raw::Samples::Mosaic,
        },
    )
    .unwrap()
    {
        raw::Decoded::Cfa(f) => f,
        _ => panic!("expected CFA"),
    };

    let dst = dir.path().join("clip_0000.DNG");
    let opts = RecompressOptions {
        compression: Compression::Lj92 { predictor: 7 },
        quantization: Quantization::Source { bits: None },
        ..Default::default()
    };
    let cancel = AtomicBool::new(false);
    recompress_source(&source, &dst, &opts, None, &cancel).unwrap();

    let via_dng = raw::load(&dst).unwrap();
    assert_eq!(via_dng.mosaic.size(), direct.mosaic.size());
    assert_eq!(via_dng.mosaic.pattern, direct.mosaic.pattern);
    assert_eq!(via_dng.crop, direct.crop);
    assert_eq!(
        via_dng.source_orientation, direct.source_orientation,
        "orientation"
    );
    assert_eq!(
        via_dng.metadata.exposure_ev.map(|v| (v * 100.0).round()),
        direct.metadata.exposure_ev.map(|v| (v * 100.0).round()),
        "baseline exposure"
    );
    let a = direct
        .metadata
        .as_shot_gains
        .expect("direct ProRes RAW decode must provide as_shot_gains");
    let b = via_dng
        .metadata
        .as_shot_gains
        .expect("transcoded DNG must provide as_shot_gains");
    for c in 0..3 {
        assert!(
            (a[c] - b[c]).abs() < 1e-3,
            "WB gain[{c}] mismatch: direct={a:?} via_dng={b:?}"
        );
    }
    let direct_cm = direct.metadata.tags.get(&50721).unwrap();
    let dng_cm = via_dng.metadata.tags.get(&50721).unwrap();
    assert_eq!(direct_cm.len(), dng_cm.len());
    for (i, (&a, &b)) in direct_cm.iter().zip(dng_cm).enumerate() {
        assert!((a - b).abs() < 1e-3, "CM[{i}] mismatch: {a} vs {b}");
    }
    for (i, (&a, &b)) in direct
        .mosaic
        .samples()
        .iter()
        .zip(via_dng.mosaic.samples())
        .enumerate()
    {
        assert!((a - b).abs() < 1e-5, "sample {i}: direct={a} vs dng={b}");
    }
}

#[test]
fn uncompressed_roundtrip_16bit_container_to_12bit_and_superwhite_xlog() {
    let dir = tempfile::tempdir().unwrap();
    let src_16 = dir.path().join("src16_wl4095.DNG");
    // Write a 16-bit uncompressed container holding 12-bit WhiteLevel=4095 and
    // a super-white pixel at 4150.
    let (w, h) = (64, 64);
    let mut cam = Camera::new();
    cam.cfa = CFA::new("RGGB");
    let mut pixels = vec![1024u16; w * h];
    pixels[0] = 250;
    pixels[1] = 256;
    pixels[2] = 4095;
    pixels[3] = 4150; // super-white above WhiteLevel
    let mut img = RawImage::new(
        cam.clone(),
        PixU16::new_with(pixels.clone(), w, h),
        1,
        [2.0, 1.0, 1.5, f32::NAN],
        RawPhotometricInterpretation::Cfa(CFAConfig::new_from_camera(&cam)),
        Some(BlackLevel::new(&[256u32, 256, 256, 256], 2, 2, 1)),
        Some(WhiteLevel::new(vec![4095])),
        false,
    );
    img.bps = 16;
    img.clean_make = "TEST".into();
    img.clean_model = "CAM".into();
    img.active_area = Some(Rect::new(Point::new(0, 0), Dim2::new(w, h)));
    let mut buf = Cursor::new(Vec::new());
    let mut dng = DngWriter::new(&mut buf, DNG_VERSION_V1_4).unwrap();
    dng.load_base_tags(&img).unwrap();
    let mut raw_sub = dng.subframe_on_root(0);
    raw_sub
        .raw_image(
            &img,
            CropMode::Best,
            DngCompression::Uncompressed,
            DngPhotometricConversion::Original,
            &CompressionParams::default(),
        )
        .unwrap();
    raw_sub.finalize().unwrap();
    dng.close().unwrap();
    std::fs::write(&src_16, buf.into_inner()).unwrap();

    let cancel = AtomicBool::new(false);

    // 1. Uncompressed round-trip preserves every pixel bit-for-bit.
    let dst_uncomp = dir.path().join("uncomp.DNG");
    let opts_uncomp = RecompressOptions {
        compression: Compression::Uncompressed,
        quantization: Quantization::Source { bits: None },
        ..Default::default()
    };
    recompress_file(&src_16, &dst_uncomp, &opts_uncomp, None, &cancel).unwrap();
    let src_u = RawSource::new(&dst_uncomp).unwrap();
    let dec_u = rawler::get_decoder(&src_u)
        .unwrap()
        .raw_image(&src_u, &RawDecodeParams::default(), false)
        .unwrap();
    let RawImageData::Integer(got_u) = dec_u.data else {
        panic!("expected int");
    };
    assert_eq!(got_u, pixels);

    // 2. Super-white 4150 survives 10-bit XLog without failing or clipping to 4095.
    let dst_sw = dir.path().join("superwhite_10b.DNG");
    let seq_sw =
        SequenceEncoding::resolve_from_file(&src_16, Quantization::Log { bits: Some(10) }).unwrap();
    let opts_sw = RecompressOptions {
        compression: Compression::Lj92 { predictor: 7 },
        quantization: Quantization::Log { bits: Some(10) },
        ..Default::default()
    };
    recompress_file(&src_16, &dst_sw, &opts_sw, Some(&seq_sw), &cancel).unwrap();
    let frame_sw = raw::load(&dst_sw).unwrap();
    let sw_dn = frame_sw.mosaic.samples()[3] * (4095.0 - 256.0) + 256.0;
    assert!(
        (sw_dn - 4150.0).abs() <= 6.0,
        "super-white pixel 4150 clipped or drifted: {sw_dn}"
    );

    // 3. 16-bit container holding <=4095 codes with `-b 12` writes actual 12-bit LJ92.
    let src_16_clean = dir.path().join("src16_clean.DNG");
    pixels[3] = 4095;
    let mut img2 = RawImage::new(
        cam.clone(),
        PixU16::new_with(pixels, w, h),
        1,
        [2.0, 1.0, 1.5, f32::NAN],
        RawPhotometricInterpretation::Cfa(CFAConfig::new_from_camera(&cam)),
        Some(BlackLevel::new(&[256u32, 256, 256, 256], 2, 2, 1)),
        Some(WhiteLevel::new(vec![4095])),
        false,
    );
    img2.bps = 16;
    img2.active_area = Some(Rect::new(Point::new(0, 0), Dim2::new(w, h)));
    let mut buf2 = Cursor::new(Vec::new());
    let mut dng2 = DngWriter::new(&mut buf2, DNG_VERSION_V1_4).unwrap();
    dng2.load_base_tags(&img2).unwrap();
    let mut raw_sub2 = dng2.subframe_on_root(0);
    raw_sub2
        .raw_image(
            &img2,
            CropMode::Best,
            DngCompression::Uncompressed,
            DngPhotometricConversion::Original,
            &CompressionParams::default(),
        )
        .unwrap();
    raw_sub2.finalize().unwrap();
    dng2.close().unwrap();
    std::fs::write(&src_16_clean, buf2.into_inner()).unwrap();

    let dst_12 = dir.path().join("out_12b.DNG");
    let opts_12 = RecompressOptions {
        compression: Compression::Lj92 { predictor: 7 },
        quantization: Quantization::Log { bits: Some(12) },
        ..Default::default()
    };
    let rep_12 = recompress_file(&src_16_clean, &dst_12, &opts_12, None, &cancel).unwrap();
    assert_eq!(rep_12.dst_bps, 12);
    assert_eq!(rep_12.stored_bps, 12);
    let src_12 = RawSource::new(&dst_12).unwrap();
    let dec_12 = rawler::get_decoder(&src_12)
        .unwrap()
        .raw_image(&src_12, &RawDecodeParams::default(), false)
        .unwrap();
    assert_eq!(dec_12.bps, 12);
}

#[test]
fn float_dng_rejected_for_lossless_jxl_and_cr3_unique_id_stripped_on_quantize() {
    use rawler::{decoders::RawMetadata, exif::Exif, rawimage::RawImageData};
    use vkraw_core::dng::{DngInput, EmbeddedPreviews, write_dng_pending};

    let dir = tempfile::tempdir().unwrap();
    let mut cam = Camera::new();
    cam.cfa = CFA::new("RGGB");
    let cancel = AtomicBool::new(false);

    // Float DNG rejected for lossless JXL (even without libjxl installed).
    let mut fimg = RawImage::new(
        cam.clone(),
        PixU16::new_with(vec![0u16; 16 * 16], 16, 16),
        1,
        [1.0; 4],
        RawPhotometricInterpretation::Cfa(CFAConfig::new_from_camera(&cam)),
        Some(BlackLevel::new(&[0u32], 1, 1, 1)),
        Some(WhiteLevel::new(vec![1])),
        false,
    );
    fimg.data = RawImageData::Float(vec![0.123_456_79_f32; 16 * 16]);
    fimg.bps = 32;
    let float_input = DngInput {
        rawimage: fimg,
        metadata: None,
        extra_root_tags: Vec::new(),
        extra_raw_tags: Vec::new(),
        xmp: None,
        drop_makernotes: false,
        raw_data_unique_id: None,
        capture_time: None,
        warnings: Vec::new(),
    };
    let opts_ll_jxl = RecompressOptions {
        compression: Compression::JxlLossless { effort: 3 },
        quantization: Quantization::Source { bits: None },
        ..Default::default()
    };
    let err = write_dng_pending(
        float_input,
        EmbeddedPreviews::default(),
        0,
        Default::default(),
        &dir.path().join("float.DNG"),
        &opts_ll_jxl,
        None,
        &cancel,
    )
    .err()
    .expect("lossless JXL must reject floating-point DNG sources");
    assert!(err.to_string().contains("floating-point"), "{err}");

    // Populated RawMetadata::unique_image_id (CR3 path) is stripped when samples change.
    let mut cr3_img = RawImage::new(
        cam.clone(),
        PixU16::new_with(vec![1000u16; 64 * 64], 64, 64),
        1,
        [2.0, 1.0, 1.5, f32::NAN],
        RawPhotometricInterpretation::Cfa(CFAConfig::new_from_camera(&cam)),
        Some(BlackLevel::new(&[256u32, 256, 256, 256], 2, 2, 1)),
        Some(WhiteLevel::new(vec![4095])),
        false,
    );
    cr3_img.bps = 12;
    let cr3_meta = RawMetadata {
        exif: Exif::default(),
        make: "Canon".into(),
        model: "EOS R5".into(),
        lens: None,
        unique_image_id: Some(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210),
        rating: None,
    };
    let cr3_input = DngInput {
        rawimage: cr3_img,
        metadata: Some(cr3_meta),
        extra_root_tags: Vec::new(),
        extra_raw_tags: Vec::new(),
        xmp: None,
        drop_makernotes: false,
        raw_data_unique_id: None,
        capture_time: None,
        warnings: Vec::new(),
    };
    let cr3_out = dir.path().join("cr3_quant.DNG");
    let opts_10b = RecompressOptions {
        compression: Compression::Lj92 { predictor: 7 },
        quantization: Quantization::Log { bits: Some(10) },
        ..Default::default()
    };
    let (pending, _) = write_dng_pending(
        cr3_input,
        EmbeddedPreviews::default(),
        0,
        Default::default(),
        &cr3_out,
        &opts_10b,
        None,
        &cancel,
    )
    .unwrap();
    pending.finish().unwrap();
    let src = RawSource::new(&cr3_out).unwrap();
    let dec = rawler::get_decoder(&src).unwrap();
    let root = dec
        .ifd(&src, &RawDecodeParams::default(), WellKnownIFD::Root)
        .unwrap()
        .unwrap();
    assert!(
        root.get_entry(DngTag::RawDataUniqueID).is_none(),
        "RawMetadata::unique_image_id must be stripped when samples are quantized"
    );
}

#[test]
fn jxl_lossy_shaper_respects_baseline_exposure_override_and_preserves_shadows() {
    if vkraw_core::dng::jxl_available().is_err() {
        eprintln!("skipping lossy JXL override test: libjxl not available");
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    let (w, h) = (128usize, 128usize);
    let mut pixels = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            if y < h / 2 {
                // Smooth shadow ramp from -5 EV (1035 DN) to -2 EV (1110 DN) at +3 EV.
                let t = x as f64 / (w - 1) as f64;
                pixels.push((1035.0 + t * 75.0).round() as u16);
            } else {
                // Zero-mean uniform read noise centered at B=1024 (±8 DN).
                let hash = ((x as u32).wrapping_mul(374761393)
                    ^ (y as u32).wrapping_mul(668265263))
                .wrapping_mul(1274126177);
                let u = ((hash >> 24) as i32) - 128;
                let delta = (u * 8) / 128;
                pixels.push((1024 + delta) as u16);
            }
        }
    }

    let write_fixture = |name: &str, ev: i32| -> std::path::PathBuf {
        let p = dir.path().join(name);
        let mut cam = Camera::new();
        cam.cfa = CFA::new("RGGB");
        let mut raw = RawImage::new(
            cam.clone(),
            PixU16::new_with(pixels.clone(), w, h),
            1,
            [1.0, 1.0, 1.0, f32::NAN],
            RawPhotometricInterpretation::Cfa(CFAConfig::new_from_camera(&cam)),
            Some(BlackLevel::new(&[1024u32], 1, 1, 1)),
            Some(WhiteLevel::new(vec![16383])),
            false,
        );
        raw.bps = 14;
        raw.baseline_exposure = Some(SRational::new(ev, 1));
        let mut f = std::fs::File::create(&p).unwrap();
        let mut writer =
            DngWriter::new_with_version(&mut f, DNG_VERSION_V1_4, DNG_VERSION_V1_4).unwrap();
        let mut sub = writer.subframe_on_root(0);
        sub.raw_image(
            &raw,
            CropMode::None,
            DngCompression::Uncompressed,
            DngPhotometricConversion::Original,
            &CompressionParams::default(),
        )
        .unwrap();
        sub.finalize().unwrap();
        writer.load_base_tags(&raw).unwrap();
        writer.close().unwrap();
        p
    };

    let src_0 = write_fixture("src_0ev.DNG", 0);
    let src_3 = write_fixture("src_3ev.DNG", 3);
    let out_0 = dir.path().join("out_0ev.DNG");
    let out_override = dir.path().join("out_override_3ev.DNG");
    let out_3 = dir.path().join("out_preserved_3ev.DNG");
    let cancel = AtomicBool::new(false);

    let base_opts = RecompressOptions {
        compression: Compression::JxlLossy {
            distance: 0.5,
            effort: 3,
            decode_speed: 4,
        },
        quantization: Quantization::Source { bits: None },
        ..Default::default()
    };

    recompress_file(
        &src_0,
        &out_0,
        &RecompressOptions {
            baseline_exposure: BaselineExposurePolicy::Preserve,
            ..base_opts.clone()
        },
        None,
        &cancel,
    )
    .unwrap();
    recompress_file(
        &src_0,
        &out_override,
        &RecompressOptions {
            baseline_exposure: BaselineExposurePolicy::Set(3.0),
            ..base_opts.clone()
        },
        None,
        &cancel,
    )
    .unwrap();
    recompress_file(
        &src_3,
        &out_3,
        &RecompressOptions {
            baseline_exposure: BaselineExposurePolicy::Preserve,
            ..base_opts
        },
        None,
        &cancel,
    )
    .unwrap();

    let decode_raw = |p: &std::path::Path| {
        let src = RawSource::new(p).unwrap();
        let dec = rawler::get_decoder(&src).unwrap();
        dec.raw_image(&src, &RawDecodeParams::default(), false)
            .unwrap()
    };
    let dec_0 = decode_raw(&out_0);
    let dec_ov = decode_raw(&out_override);
    let dec_3 = decode_raw(&out_3);

    let t0 = dec_0.linearization_table.as_ref().expect("t0");
    let tov = dec_ov.linearization_table.as_ref().expect("tov");
    let t3 = dec_3.linearization_table.as_ref().expect("t3");
    assert_eq!(
        tov, t3,
        "BaselineExposure::Set(3.0) must produce the same shaper LUT as preserved +3 EV"
    );
    assert_ne!(
        tov, t0,
        "BaselineExposure::Set(3.0) must differ from 0 EV shaper LUT"
    );

    let ov_ev = dec_ov
        .baseline_exposure
        .expect("override BaselineExposure tag")
        .as_f32();
    assert!(
        (ov_ev - 3.0).abs() < 1e-3,
        "unexpected override BaselineExposure: {ov_ev}"
    );

    // Verify shadow RMSE (< 0.06 EV) and two-sided dark-patch bias (< 1.0 DN)
    // via exact LinearizationTable lookup on the override output.
    let RawImageData::Integer(ref dec_px) = dec_ov.data else {
        panic!("expected integer data");
    };
    let dec_w = dec_ov.width;
    let mut sq_ev = 0.0_f64;
    let mut n_shadow = 0usize;
    for y in 4..(h / 2 - 4) {
        for x in 4..(w - 4) {
            let orig_dn = f64::from(pixels[y * w + x]) - 1024.0;
            let dec_dn = (f64::from(tov[dec_px[y * dec_w + x] as usize]) - 1024.0).max(0.5);
            let err = (dec_dn / orig_dn).log2();
            sq_ev += err * err;
            n_shadow += 1;
        }
    }
    let shadow_rmse = (sq_ev / n_shadow as f64).sqrt();
    assert!(
        shadow_rmse < 0.06,
        "shadow RMSE too high: {shadow_rmse:.4} EV"
    );

    let mut sum_diff = 0.0_f64;
    let mut n_dark = 0usize;
    for y in (h / 2 + 4)..(h - 4) {
        for x in 4..(w - 4) {
            let orig_dn = f64::from(pixels[y * w + x]);
            let dec_dn = f64::from(tov[dec_px[y * dec_w + x] as usize]);
            sum_diff += dec_dn - orig_dn;
            n_dark += 1;
        }
    }
    let signed_bias = sum_diff / n_dark as f64;
    assert!(
        signed_bias.abs() < 1.0,
        "dark bias too high: {signed_bias:+.4} DN"
    );
}
