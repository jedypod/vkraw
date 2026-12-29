//! Magic Lantern Video clips through `mlvio`: `NAME.MLV` plus split chunks
//! `NAME.M00`..`NAME.M99`, uncompressed or LJ92 Bayer frames.
use super::{Clip, ClipSummary, Format, Layouts};
use crate::{
    backend::{ComputeBackend, Route},
    image::{BayerPattern, CfaPattern, Orientation, Rect, Size},
    raw::{
        BlackPattern, CameraMetadata, DecodeRequest, Decoded, Normalization, Sensor, ShotInfo,
        White,
    },
};
use anyhow::{Context, Result, ensure};
use mlvio::{
    Block, Compression, FrameMeta, Tag,
    block::{FileHeader, parse_block},
    clip::sibling_chunks,
    scan::{BlockIter, MAX_META_PAYLOAD, read_header, read_payload},
};
use std::{
    fs::File,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

pub(super) const FORMAT: Format = Format {
    extensions: &["mlv"],
    accepts: |_| Ok(()),
    is_companion,
    open,
};
/// `.M00` to `.M99`, any case.
fn is_companion(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        let e = e.as_bytes();
        e.len() == 3 && e[0].eq_ignore_ascii_case(&b'm') && e[1..].iter().all(u8::is_ascii_digit)
    })
}
fn open(path: &Path) -> Result<Arc<dyn Clip>> {
    let (summary, index) = match outline(path) {
        Some(summary) => (summary, OnceLock::new()),
        None => {
            let mlv = Mlv::new(mlvio::Clip::open(path)?, None)?;
            (mlv.summary(), OnceLock::from(mlv))
        }
    };
    Ok(Arc::new(LazyMlv {
        path: path.to_owned(),
        summary,
        index,
        indexing: Mutex::new(()),
    }))
}
/// `file`'s `MLVI` header.
fn file_header(file: &File) -> Option<FileHeader> {
    let header = read_header(file, 0).ok()?;
    if header.tag != Tag::MLVI {
        return None;
    }
    let payload = read_payload(file, 0, &header, 4096).ok()?;
    Some(FileHeader::from_bytes(&header, &payload)).filter(|h| !h.truncated)
}
/// The summary of the clip at `path` from its file headers and the blocks
/// before its first frame. `None` when only indexing can tell, or can report
/// what is wrong: a chunk's count is 0 after an interrupted recording, or the
/// headers are damaged or unsupported.
fn outline(path: &Path) -> Option<ClipSummary> {
    let file = File::open(path).ok()?;
    let main = file_header(&file)?;
    if matches!(
        Compression::from_video_class(main.video_class),
        Compression::Unsupported(_)
    ) {
        return None;
    }
    let mut frames = main.video_frame_count;
    let mut interrupted = frames == 0;
    for chunk in sibling_chunks(path).ok()? {
        let count = file_header(&File::open(chunk).ok()?)?.video_frame_count;
        interrupted |= count == 0;
        frames = frames.checked_add(count)?;
    }
    if interrupted {
        return None;
    }
    let (offset, block) = BlockIter::new(&file)
        .map_while(Result::ok)
        .take_while(|(_, block)| block.tag != Tag::VIDF)
        .find(|(_, block)| block.tag == Tag::RAWI)?;
    let payload = read_payload(&file, offset, &block, MAX_META_PAYLOAD).ok()?;
    let Block::RawInfo(raw) = parse_block(&block, &payload) else {
        return None;
    };
    let size = Size::new(raw.x_res.into(), raw.y_res.into()).ok()?;
    (raw.bits_per_pixel <= 16).then_some(ClipSummary {
        frames,
        fps: (main.fps_num, main.fps_den),
        size,
        layouts: Layouts::Mosaic,
    })
}

/// A clip known by its headers until a frame is requested. Indexing reads
/// every block in the container, once, and only then does it hold files open.
struct LazyMlv {
    path: PathBuf,
    summary: ClipSummary,
    index: OnceLock<Mlv>,
    /// Held while indexing, so concurrent requests share one pass.
    indexing: Mutex<()>,
}
impl LazyMlv {
    fn index(&self) -> Result<&Mlv> {
        if let Some(mlv) = self.index.get() {
            return Ok(mlv);
        }
        let _indexing = self.indexing.lock().unwrap();
        if let Some(mlv) = self.index.get() {
            return Ok(mlv);
        }
        let clip = mlvio::Clip::open(&self.path)?;
        let mlv = Mlv::new(clip, Some(self.summary.frames))?;
        Ok(self.index.get_or_init(|| mlv))
    }
}
impl Clip for LazyMlv {
    fn summary(&self) -> &ClipSummary {
        &self.summary
    }
    /// MLV frames decode on the host: the backend is not asked.
    fn decode(
        &self,
        index: u32,
        request: DecodeRequest,
        _: &dyn ComputeBackend,
        _: &mut Route,
    ) -> Result<Decoded> {
        self.index()?.decode(index, request)
    }
    fn shot_info(&self, index: u32) -> Result<ShotInfo> {
        self.index()?.shot_info(index)
    }
    fn stored_bytes(&self, index: u32) -> Result<usize> {
        self.index()?.stored_bytes(index)
    }
    fn open_files(&self) -> usize {
        self.index
            .get()
            .map_or(0, |mlv| mlv.clip.info().chunk_count)
    }
    fn decode_dng_input(&self, index: u32) -> Result<crate::dng::DngInput> {
        self.index()?.decode_dng_input(index)
    }
}

struct Mlv {
    clip: mlvio::Clip,
    /// Conditions that apply to every frame; each developed frame repeats them.
    warnings: Vec<String>,
    size: Size,
    pattern: CfaPattern,
    active: Rect,
    crop: Rect,
    /// The pixel aspect ratio of the sensor readout ([`readout_aspect`]).
    pixel_aspect: Option<f64>,
}
/// The pixel aspect ratio of a RAWC sensor readout: the sensor columns over
/// the sensor rows each stored pixel spans, binned or skipped. Magic
/// Lantern's 1x3 modes read every column but one row in three, so their
/// pixels are a third as wide as they are tall. None for an incomplete
/// block.
fn readout_aspect(capture: &mlvio::block::RawCapture) -> Option<f64> {
    let columns = u32::from(capture.binning_x) + u32::from(capture.skipping_x);
    let rows = u32::from(capture.binning_y) + u32::from(capture.skipping_y);
    (columns > 0 && rows > 0).then(|| f64::from(columns) / f64::from(rows))
}
impl Mlv {
    /// `recorded` is the frame count the headers gave.
    fn new(clip: mlvio::Clip, recorded: Option<u32>) -> Result<Self> {
        let info = clip.info();
        if let Compression::Unsupported(kind) = info.compression {
            return Err(mlvio::Error::Unsupported(kind).into());
        }
        let size = Size::new(info.width as usize, info.height as usize)?;
        let channels = info
            .cfa
            .pattern()
            .with_context(|| format!("unsupported CFA {}", info.cfa))?;
        let pattern = BayerPattern::ALL
            .into_iter()
            .find(|p| (0..4).all(|i| p.channel(i % 2, i / 2) == usize::from(channels[i])))
            .context("invalid RGB Bayer pattern")?
            .into();
        let rect = |r: mlvio::Rect| Rect {
            x: r.x as usize,
            y: r.y as usize,
            width: r.width as usize,
            height: r.height as usize,
        };
        let active = rect(info.active_area).validate(size)?;
        let crop = rect(info.crop).validate(size)?;
        let frames = u32::try_from(clip.frame_count()).context("too many frames")?;
        ensure!(frames > 0, "the clip has no frames");
        ensure!(
            info.bits_per_pixel <= 16,
            "unsupported {}-bit samples",
            info.bits_per_pixel
        );
        let mut warnings = Vec::new();
        if info.dual_iso {
            warnings.push("dual ISO clip developed as a single-ISO mosaic".into());
        }
        if info.dropped_frames {
            warnings.push("the camera dropped frames while recording this clip".into());
        }
        if let Some(recorded) = recorded.filter(|&recorded| recorded != frames) {
            warnings.push(format!(
                "the clip's headers record {recorded} frames but it holds {frames}"
            ));
        }
        warnings.extend(clip.warnings().iter().map(|w| format!("{:?}", w.kind)));
        let pixel_aspect = info.raw_capture.as_ref().and_then(readout_aspect);
        Ok(Self {
            clip,
            warnings,
            size,
            pattern,
            active,
            crop,
            pixel_aspect,
        })
    }
    fn summary(&self) -> ClipSummary {
        ClipSummary {
            frames: self.clip.frame_count() as u32,
            fps: self.clip.info().fps_rational,
            size: self.size,
            layouts: Layouts::Mosaic,
        }
    }
    fn camera_metadata(&self, meta: &FrameMeta) -> CameraMetadata {
        let info = self.clip.info();
        let name = info.camera.name.trim();
        let (make, model) = name.split_once(' ').unwrap_or(("", name));
        let mut metadata = CameraMetadata {
            make: make.into(),
            model: model.into(),
            warnings: self.warnings.clone(),
            pixel_aspect: self.pixel_aspect,
            ..Default::default()
        };
        // WBAL records the camera's gains as 1024 over the multiplier.
        if let Some(wb) = &meta.white_balance
            && [wb.gain_r, wb.gain_g, wb.gain_b].iter().all(|&g| g > 0)
        {
            let green = f64::from(wb.gain_g);
            metadata.as_shot_gains = Some([
                green / f64::from(wb.gain_r),
                1.,
                green / f64::from(wb.gain_b),
            ]);
        }
        if let Some(matrix) = info.color_matrix {
            metadata.tags.insert(50721, matrix.to_vec());
            // One matrix needs no interpolation, so an unknown illuminant
            // only has to be one the profile accepts.
            let illuminant = match info.calibration_illuminant {
                0 => 21,
                code => code,
            };
            metadata.tags.insert(50778, vec![f64::from(illuminant)]);
        }
        let exif = &mut metadata.exif;
        let mut put = |key: &str, value: String| {
            exif.insert(format!("mlv/{key}"), value);
        };
        put("frame-number", meta.frame.frame_number.to_string());
        put("timestamp-us", meta.frame.timestamp.to_string());
        put(
            "fps",
            format!("{}/{}", info.fps_rational.0, info.fps_rational.1),
        );
        put("compression", format!("{:?}", info.compression));
        put("bits-per-pixel", info.bits_per_pixel.to_string());
        put("camera-serial", info.camera.serial.clone());
        put("dual-iso", info.dual_iso.to_string());
        if let Some(e) = &meta.exposure {
            put("iso", e.iso_value.to_string());
            put("shutter-us", e.shutter_us.to_string());
        }
        if let Some(l) = &meta.lens {
            put("lens", l.name_str().into());
            put("focal-length-mm", l.focal_length_mm.to_string());
            put(
                "aperture",
                format!("{:.2}", f64::from(l.aperture_x100) / 100.),
            );
        }
        metadata
    }
}
impl Mlv {
    fn decode(&self, index: u32, request: DecodeRequest) -> Result<Decoded> {
        let meta = self.clip.frame_meta(index as usize)?;
        let mut samples = vec![0u16; self.size.pixels()];
        self.clip.read_frame(index as usize, &mut samples)?;
        let info = self.clip.info();
        let sensor = Sensor {
            size: self.size,
            crop: self.crop,
            normalization: Normalization {
                active: self.active,
                pattern: self.pattern,
                black: BlackPattern::uniform(info.black_level as f32),
                white: White::Channel([info.white_level as f32; 3]),
                dh: None,
                dv: None,
            },
        };
        let recorded = Orientation::IDENTITY;
        sensor
            .frame(
                &samples,
                request.normalize,
                recorded,
                request.orient.resolve(recorded),
                self.camera_metadata(&meta),
            )
            .map(Decoded::Cfa)
    }
    fn shot_info(&self, index: u32) -> Result<ShotInfo> {
        let meta = self.clip.frame_meta(index as usize)?;
        let info = self.clip.info();
        let name = info.camera.name.trim();
        let (make, model) = name.split_once(' ').unwrap_or(("", name));
        let lens = meta.lens.as_ref();
        let exposure = meta.exposure.as_ref();
        Ok(ShotInfo {
            make: make.into(),
            model: model.into(),
            lens: lens
                .map(|l| l.name_str().trim().to_owned())
                .filter(|l| !l.is_empty()),
            exposure_time: exposure
                .filter(|e| e.shutter_us > 0)
                .map(|e| e.shutter_us as f64 / 1e6),
            f_number: lens
                .filter(|l| l.aperture_x100 > 0)
                .map(|l| f64::from(l.aperture_x100) / 100.),
            iso: exposure.map(|e| e.iso_value).filter(|&iso| iso > 0),
            focal_length: lens
                .filter(|l| l.focal_length_mm > 0)
                .map(|l| f64::from(l.focal_length_mm)),
            exposure_bias: None,
            captured: info.recorded_at.as_ref().map(|t| {
                format!(
                    "{:04}:{:02}:{:02} {:02}:{:02}:{:02}",
                    t.year, t.month, t.day, t.hour, t.minute, t.second
                )
            }),
            size: Some(self.size),
        })
    }
    fn stored_bytes(&self, index: u32) -> Result<usize> {
        let frame = self
            .clip
            .frames()
            .get(index as usize)
            .context("frame out of range")?;
        Ok(frame.data_len as usize)
    }
    fn decode_dng_input(&self, index: u32) -> Result<crate::dng::DngInput> {
        use rawler::{
            CFA, RawImage,
            camera_profile::CameraProfile,
            decoders::{Camera, DefaultScale, RawMetadata},
            exif::Exif,
            formats::tiff::{Rational, SRational, Value},
            imgop::{Dim2, Point, Rect as RRect, xyz::Illuminant},
            pixarray::PixU16,
            rawimage::{BlackLevel, CFAConfig, RawPhotometricInterpretation, WhiteLevel},
            tags::{DngTag, TiffCommonTag},
        };
        let meta = self.clip.frame_meta(index as usize)?;
        let mut samples = vec![0u16; self.size.pixels()];
        self.clip.read_frame(index as usize, &mut samples)?;
        let info = self.clip.info();

        let cfa_str = match self.pattern {
            CfaPattern::Bayer(BayerPattern::Rggb) => "RGGB",
            CfaPattern::Bayer(BayerPattern::Bggr) => "BGGR",
            CfaPattern::Bayer(BayerPattern::Grbg) => "GRBG",
            CfaPattern::Bayer(BayerPattern::Gbrg) => "GBRG",
            CfaPattern::XTrans(_) => anyhow::bail!("unexpected X-Trans pattern in MLV clip"),
        };
        let mut cam = Camera::new();
        cam.cfa = CFA::new(cfa_str);
        if let Some(aspect) = self.pixel_aspect
            && aspect.is_finite()
            && aspect > 0.0
        {
            cam.default_scale =
                DefaultScale([[((aspect * 1000.0).round() as u32).max(1), 1000], [1, 1]]);
        }
        let wb_coeffs = if let Some(wb) = &meta.white_balance
            && [wb.gain_r, wb.gain_g, wb.gain_b].iter().all(|&g| g > 0)
        {
            let g = wb.gain_g as f32;
            [g / wb.gain_r as f32, 1.0, g / wb.gain_b as f32, f32::NAN]
        } else {
            [1.0, 1.0, 1.0, f32::NAN]
        };

        let mut rawimage = RawImage::new(
            cam.clone(),
            PixU16::new_with(samples, self.size.width, self.size.height),
            1,
            wb_coeffs,
            RawPhotometricInterpretation::Cfa(CFAConfig::new_from_camera(&cam)),
            Some(BlackLevel::new(&[info.black_level], 1, 1, 1)),
            Some(WhiteLevel::new(vec![info.white_level])),
            false,
        );
        rawimage.bps = (info.bits_per_pixel as usize).clamp(8, 16);
        let name = info.camera.name.trim();
        let (make, model) = name.split_once(' ').unwrap_or(("", name));
        rawimage.clean_make = make.into();
        rawimage.clean_model = model.into();
        rawimage.make = make.into();
        rawimage.model = model.into();
        rawimage.active_area = Some(RRect::new(
            Point::new(self.active.x, self.active.y),
            Dim2::new(self.active.width, self.active.height),
        ));
        rawimage.crop_area = Some(RRect::new(
            Point::new(self.crop.x, self.crop.y),
            Dim2::new(self.crop.width, self.crop.height),
        ));
        rawimage.orientation = Some(rawler::Orientation::Normal);

        if let Some(matrix) = info.color_matrix {
            let illum = if info.calibration_illuminant == 0 {
                Illuminant::D65
            } else {
                u16::try_from(info.calibration_illuminant)
                    .ok()
                    .and_then(|code| Illuminant::try_from(code).ok())
                    .unwrap_or(Illuminant::D65)
            };
            let mut profile = CameraProfile::default();
            profile.calibration_illuminant[0] = Some(illum);
            profile.color_matrix[0] = Some(matrix.iter().map(|&v| v as f32).collect());
            rawimage.camera_profiles.push(profile);
        }

        let captured_str = info.recorded_at.as_ref().map(|t| {
            format!(
                "{:04}:{:02}:{:02} {:02}:{:02}:{:02}",
                t.year, t.month, t.day, t.hour, t.minute, t.second
            )
        });
        let capture_time = captured_str.as_deref().and_then(super::local_time);

        let mut exif = Exif {
            orientation: Some(1),
            date_time_original: captured_str.clone(),
            create_date: captured_str,
            ..Default::default()
        };
        if let Some(exp) = &meta.exposure {
            if exp.shutter_us > 0
                && let Ok(us) = u32::try_from(exp.shutter_us)
            {
                exif.exposure_time = Some(Rational::new(us, 1_000_000));
            }
            if exp.iso_value > 0 {
                exif.iso_speed = Some(exp.iso_value);
                if let Ok(iso16) = u16::try_from(exp.iso_value) {
                    exif.iso_speed_ratings = Some(iso16);
                }
            }
        }
        if let Some(lens) = &meta.lens {
            let lens_name = lens.name_str().trim();
            if !lens_name.is_empty() {
                exif.lens_model = Some(lens_name.to_owned());
            }
            if lens.aperture_x100 > 0 {
                exif.fnumber = Some(Rational::new(u32::from(lens.aperture_x100), 100));
            }
            if lens.focal_length_mm > 0 {
                exif.focal_length = Some(Rational::new(u32::from(lens.focal_length_mm), 1));
            }
        }
        if !info.camera.serial.is_empty() {
            exif.serial_number = Some(info.camera.serial.clone());
        }
        let metadata = RawMetadata {
            exif,
            make: make.into(),
            model: model.into(),
            lens: None,
            unique_image_id: None,
            rating: None,
        };

        let mut extra_root_tags = Vec::new();
        let (fps_n, fps_d) = info.fps_rational;
        if fps_n > 0 && fps_d > 0 {
            extra_root_tags.push((
                TiffCommonTag::FrameFrate as u16,
                Value::SRational(vec![SRational::new(fps_n as i32, fps_d as i32)]),
            ));
        }
        if !info.camera.serial.is_empty() {
            extra_root_tags.push((
                DngTag::CameraSerialNumber as u16,
                Value::from(info.camera.serial.as_str()),
            ));
        }

        Ok(crate::dng::DngInput {
            rawimage,
            metadata: Some(metadata),
            extra_root_tags,
            extra_raw_tags: Vec::new(),
            xmp: None,
            drop_makernotes: false,
            raw_data_unique_id: None,
            capture_time,
            warnings: self.warnings.clone(),
        })
    }
}
