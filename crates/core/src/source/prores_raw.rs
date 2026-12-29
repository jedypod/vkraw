//! Apple ProRes RAW clips through `proresraw_rs`: QuickTime movies whose
//! video track is `aprn` or `aprh`. The recorder stores white-balanced
//! sensel values; each frame's header carries the levels, the pattern, a
//! camera-to-XYZ (D65) matrix and a rendering gain.
use super::{Clip, ClipSummary, Format, FrameSource, Layouts, Levels, read_at};
use crate::{
    backend::{ComputeBackend, DecodeJob, MosaicJob, Route},
    color::matrix::inverse,
    image::{BayerPattern, Orientation, Rect, Size},
    raw::{
        BlackPattern, CameraMetadata, DecodeRequest, Decoded, DeferredFrame, Level, Normalization,
        Normalize, RawFrame, RgbFrame, RgbSensor, Samples, Sensor, ShotInfo, White,
    },
};
use anyhow::{Context, Result, ensure};
use proresraw_rs::{
    BLACK_LEVEL, FrameHeader, PREFIX_LEN, Scale, decode_frame_reduced, header_len,
    is_prores_raw_fourcc,
    mov::{self, Sample, Track},
    parse_header,
};
use std::{fs::File, path::Path, sync::Arc};

pub(super) const FORMAT: Format = Format {
    extensions: &["mov"],
    accepts,
    is_companion: |_| false,
    open,
};
/// Whether the movie's video track is ProRes RAW; the error says what it is.
fn accepts(path: &Path) -> Result<()> {
    track(&File::open(path)?).map(|_| ())
}
/// The movie's ProRes RAW video track.
fn track(file: &File) -> Result<Track> {
    mov::read_video_track(file, is_prores_raw_fourcc).context("not a ProRes RAW movie")
}
fn open(path: &Path) -> Result<Arc<dyn Clip>> {
    let file = File::open(path)?;
    let track = track(&file)?;
    let first = track.samples.first().context("the clip has no frames")?;
    let header = frame_header(&file, first)?;
    let size = Size::new(header.width.into(), header.height.into())?;
    let crop = crop(&header, size)?;
    let frames = u32::try_from(track.samples.len()).context("too many frames")?;
    // The levels that leave a picture.
    let levels = Levels::new(
        Level::ALL
            .iter()
            .map_while(|&l| Size::new(size.width / factor(l), size.height / factor(l)).ok()),
    );
    let summary = ClipSummary {
        frames,
        fps: track.fps,
        size,
        layouts: Layouts::Either { levels },
    };
    Ok(Arc::new(ProResRaw {
        file,
        warnings: track.warnings.clone(),
        track,
        pattern: pattern(&header),
        size,
        crop,
        levels,
        summary,
    }))
}
/// The normalized value of every 16-bit code of a frame with `header`, as
/// `sensor` normalizes the curve's output: the table a GPU decode looks codes
/// up in; None when the sensor's black level is not one value.
fn table(sensor: &Sensor<'_>, header: &FrameHeader) -> Result<Option<Vec<f32>>> {
    let Some((black, scale)) = sensor.uniform_levels()? else {
        return Ok(None);
    };
    Ok(Some(
        header
            .curve
            .lut()
            .iter()
            .map(|&v| (f32::from(v) - black) / scale)
            .collect(),
    ))
}
/// The reduced decode of `level`.
fn scale(level: Level) -> Scale {
    match level {
        Level::One => Scale::Half,
        Level::Two => Scale::Quarter,
        Level::Three => Scale::Eighth,
    }
}
/// Sensels per pixel along each axis of the decode at `level`: 2, 4 or 8.
fn factor(level: Level) -> usize {
    2 << level.index()
}
/// The frame header of `sample`, read without its tiles: the 10-byte
/// prefix (size, `prrf`, `header_size`), then the body.
fn frame_header(file: &File, sample: &Sample) -> Result<FrameHeader> {
    let mut packet = vec![0u8; PREFIX_LEN];
    ensure!(sample.size as usize >= PREFIX_LEN, "frame is too short");
    read_at(file, sample.offset, &mut packet)?;
    let len = header_len(&packet)?;
    ensure!(
        len <= sample.size as usize,
        "frame header of {len} bytes does not fit the frame"
    );
    packet.resize(len, 0);
    read_at(
        file,
        sample.offset + PREFIX_LEN as u64,
        &mut packet[PREFIX_LEN..],
    )?;
    Ok(parse_header(&packet)?)
}
fn pattern(header: &FrameHeader) -> BayerPattern {
    match header.bayer_pattern {
        proresraw_rs::BayerPattern::Rggb => BayerPattern::Rggb,
        proresraw_rs::BayerPattern::Grbg => BayerPattern::Grbg,
        proresraw_rs::BayerPattern::Gbrg => BayerPattern::Gbrg,
        proresraw_rs::BayerPattern::Bggr => BayerPattern::Bggr,
    }
}
/// The recommended crop as a rectangle of `size`.
fn crop(header: &FrameHeader, size: Size) -> Result<Rect> {
    let c = header.crop;
    let (horizontal, vertical) = (
        usize::from(c.left) + usize::from(c.right),
        usize::from(c.top) + usize::from(c.bottom),
    );
    ensure!(
        horizontal < size.width && vertical < size.height,
        "the recommended crop leaves no picture"
    );
    Rect {
        x: c.left.into(),
        y: c.top.into(),
        width: size.width - horizontal,
        height: size.height - vertical,
    }
    .validate(size)
}
/// The make a vendor tag stands for.
fn make(vendor: [u8; 4]) -> String {
    match &vendor {
        b"atm0" => "Atomos".into(),
        b"apl0" => "Apple".into(),
        b"peac" => "Panasonic".into(),
        tag => String::from_utf8_lossy(tag).trim().to_owned(),
    }
}
/// `seconds` since 1904-01-01 00:00:00 UTC as `YYYY:MM:DD HH:MM:SS`.
fn timestamp(seconds: u64) -> String {
    let (days, rest) = (seconds / 86_400, seconds % 86_400);
    // Days since 1970-01-01, then civil date (H. Hinnant's algorithm).
    let z = days as i64 - 24_107 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}:{month:02}:{day:02} {:02}:{:02}:{:02}",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

/// The warning that the decode of frame `index` skipped `skipped` invalid
/// tiles, if it skipped any.
fn skipped_warning(index: u32, skipped: usize) -> Option<String> {
    (skipped > 0)
        .then(|| format!("{skipped} tiles of frame {index} were invalid and decode as black"))
}
fn warn_skipped(metadata: &mut CameraMetadata, index: u32, skipped: usize) {
    metadata.warnings.extend(skipped_warning(index, skipped));
}

struct ProResRaw {
    file: File,
    track: Track,
    /// Conditions that apply to every frame; each developed frame repeats them.
    warnings: Vec<String>,
    pattern: BayerPattern,
    size: Size,
    crop: Rect,
    /// The sizes of the frames' reduced decodes.
    levels: Levels,
    summary: ClipSummary,
}
impl ProResRaw {
    fn sample(&self, index: u32) -> Result<&Sample> {
        self.track
            .samples
            .get(index as usize)
            .context("frame out of range")
    }
    /// The linearized mosaic of frame `index`.
    /// Frame `index`'s mosaic: decoded on `backend`'s GPU, which keeps a
    /// copy for the demosaic, when it takes the frame and normalized samples
    /// are asked for; otherwise on the host. Both give the same samples: the
    /// GPU looks each code value up in a table of the host's linearization
    /// and normalization.
    fn mosaic(
        &self,
        index: u32,
        packet: &[u8],
        normalize: Normalize,
        (recorded, applied): (Orientation, Orientation),
        backend: &dyn ComputeBackend,
        route: &mut Route,
    ) -> Result<RawFrame> {
        let header = parse_header(packet)?;
        let sensor = |white_level| self.sensor(white_level);
        if normalize == Normalize::Yes {
            self.check_frame(index, &header)?;
            let sensor = sensor(header.white_level);
            if let Some(table) = table(&sensor, &header)? {
                let job = MosaicJob::ProResRaw {
                    packet,
                    header: &header,
                    table: &table,
                    size: self.size,
                    orientation: applied,
                };
                if let Some(decoded) = backend.try_decode_mosaic(job, route)? {
                    let metadata = self.frame_metadata(index, &header, decoded.skipped_tiles)?;
                    let mut frame =
                        sensor.normalized_frame(decoded.plane, recorded, applied, metadata)?;
                    frame.gpu_resident = decoded.resident;
                    return Ok(frame);
                }
            }
        }
        let frame = proresraw_rs::decode_frame(packet)?;
        let metadata = self.frame_metadata(index, &frame.header, frame.skipped_tiles.len())?;
        let linear = frame.linearize();
        sensor(frame.header.white_level).frame(&linear, normalize, recorded, applied, metadata)
    }
    /// Frame `index` decoded at `level` straight from the bitstream, of
    /// `size`: linearized sensels with the full-resolution levels, one
    /// pixel per 2×2, 4×4 or 8×8 sensels, clipped at the white level.
    fn downscaled(
        &self,
        index: u32,
        packet: &[u8],
        (level, size): (Level, Size),
        (recorded, applied): (Orientation, Orientation),
    ) -> Result<RgbFrame> {
        let frame = decode_frame_reduced(packet, scale(level))?;
        let mut metadata = self.frame_metadata(index, &frame.header, frame.skipped_tiles.len())?;
        metadata
            .exif
            .insert("decoder-downscale".into(), level.number().to_string());
        self.level_sensor(&frame.header, (level, size))?.frame(
            &frame.samples,
            Normalize::Yes,
            recorded,
            applied,
            metadata,
        )
    }
    /// The sensor of a frame whose header says `white_level`.
    fn sensor(&self, white_level: u16) -> Sensor<'static> {
        Sensor {
            size: self.size,
            crop: self.crop,
            normalization: Normalization {
                active: Rect::full(self.size),
                pattern: self.pattern.into(),
                black: BlackPattern::uniform(f32::from(BLACK_LEVEL)),
                white: White::Channel([f32::from(white_level); 3]),
                dh: None,
                dv: None,
            },
        }
    }
    /// A frame at decoder downscale `level`, of `size`, deferred.
    fn deferred_level(
        &self,
        index: u32,
        source: &FrameSource,
        request: DecodeRequest,
        (level, size): (Level, Size),
    ) -> Result<Option<DeferredFrame>> {
        let sample = self.sample(index)?;
        let mut packet = vec![0u8; sample.size as usize];
        read_at(&self.file, sample.offset, &mut packet)?;
        let header = parse_header(&packet)?;
        let mut metadata = self.frame_metadata(index, &header, 0)?;
        metadata
            .exif
            .insert("decoder-downscale".into(), level.number().to_string());
        let sensor = self.level_sensor(&header, (level, size))?;
        let recorded = Orientation(self.track.orientation.exif());
        let applied = request.orient.resolve(recorded);
        let (crop, active_area) = sensor.geometry(applied)?;
        let scale_by = sensor.white - sensor.black;
        ensure!(scale_by > 0., "invalid normalization scale");
        let table: Vec<f32> = header
            .curve
            .lut()
            .iter()
            .map(|&v| (f32::from(v) - sensor.black) / scale_by)
            .collect();
        Ok(Some(DeferredFrame {
            job: DecodeJob::ProResRawLevel {
                packet: packet.into(),
                scale: scale(level),
                table: table.into(),
                size,
                stride: sensor.stride,
            },
            source: source.clone(),
            request,
            size,
            crop,
            active_area,
            source_orientation: recorded,
            applied_orientation: applied,
            white_level: sensor.white,
            clipping: sensor.clipping,
            demosaic: sensor.demosaic,
            metadata,
            trace: Default::default(),
        }))
    }
    /// A full-size frame's mosaic, deferred for a develop whose host stages
    /// read only its highlights; None when its levels cannot be tabled.
    fn deferred_mosaic(
        &self,
        index: u32,
        source: &FrameSource,
        request: DecodeRequest,
    ) -> Result<Option<DeferredFrame>> {
        let sample = self.sample(index)?;
        let mut packet = vec![0u8; sample.size as usize];
        read_at(&self.file, sample.offset, &mut packet)?;
        let header = parse_header(&packet)?;
        let metadata = self.frame_metadata(index, &header, 0)?;
        let sensor = self.sensor(header.white_level);
        let Some(table) = table(&sensor, &header)? else {
            return Ok(None);
        };
        let recorded = Orientation(self.track.orientation.exif());
        let applied = request.orient.resolve(recorded);
        let (crop, active_area, pattern) = sensor.geometry(applied)?;
        let margins = sensor.normalized_clipping()?;
        Ok(Some(DeferredFrame {
            job: DecodeJob::ProResRawMosaic {
                packet: packet.into(),
                table: table.into(),
                size: self.size,
                orientation: applied,
                pattern,
                margins,
            },
            source: source.clone(),
            request,
            size: self.size,
            crop,
            active_area,
            source_orientation: recorded,
            applied_orientation: applied,
            white_level: f32::from(header.white_level),
            clipping: Some(margins),
            demosaic: String::new(),
            metadata,
            trace: Default::default(),
        }))
    }
    /// The geometry and levels of frame `header`'s RGB at `level`, of
    /// `size`.
    fn level_sensor(
        &self,
        header: &FrameHeader,
        (level, size): (Level, Size),
    ) -> Result<RgbSensor> {
        let f = factor(level);
        let (x, y) = (self.crop.x / f, self.crop.y / f);
        let crop = Rect {
            x,
            y,
            width: (self.crop.x + self.crop.width) / f - x,
            height: (self.crop.y + self.crop.height) / f - y,
        };
        ensure!(
            crop.width > 0 && crop.height > 0,
            "the recommended crop leaves no picture at level {}",
            level.number()
        );
        Ok(RgbSensor {
            size,
            // Rows include the padding of the last tiles.
            stride: header.coded_width() / f,
            crop,
            active: Rect::full(size),
            black: f32::from(BLACK_LEVEL),
            white: f32::from(header.white_level),
            clipping: Some([1.; 3]),
            demosaic: format!(
                "proresraw_rs decoder downscale level {} (1 pixel per {f}×{f} sensels)",
                level.number()
            ),
        })
    }
    /// The metadata of frame `index`, whose decode read `header` and
    /// skipped `skipped` invalid tiles, after checking the frame matches
    /// the clip.
    fn frame_metadata(
        &self,
        index: u32,
        header: &FrameHeader,
        skipped: usize,
    ) -> Result<CameraMetadata> {
        self.check_frame(index, header)?;
        let mut metadata = self.camera_metadata(header, index)?;
        warn_skipped(&mut metadata, index, skipped);
        Ok(metadata)
    }
    /// Check frame `index`, whose header is `header`, matches the clip.
    fn check_frame(&self, index: u32, header: &FrameHeader) -> Result<()> {
        let (width, height) = (usize::from(header.width), usize::from(header.height));
        ensure!(
            width == self.size.width && height == self.size.height,
            "frame {index} is {width}x{height}, the clip {}x{}",
            self.size.width,
            self.size.height
        );
        ensure!(
            pattern(header) == self.pattern,
            "frame {index} has a different Bayer pattern from the clip"
        );
        Ok(())
    }
    fn camera_metadata(&self, header: &FrameHeader, index: u32) -> Result<CameraMetadata> {
        let gain_ev = f64::from(header.gain).log2();
        let mut metadata = CameraMetadata {
            make: make(header.vendor),
            exposure_ev: Some(gain_ev).filter(|ev| ev.is_finite()),
            warnings: self.warnings.clone(),
            ..Default::default()
        };
        let (r, b) = (f64::from(header.wb_red), f64::from(header.wb_blue));
        if r.is_finite() && b.is_finite() && r > 0. && b > 0. {
            metadata.as_shot_gains = Some([r, 1., b]);
        }
        // The header maps camera RGB to XYZ (D65): a DNG colour matrix for
        // the D65 illuminant is its inverse.
        let xyz_to_camera = inverse(header.color_matrix.map(|row| row.map(f64::from)))
            .context("the frame's colour matrix is singular")?;
        metadata
            .tags
            .insert(50721, xyz_to_camera.into_iter().flatten().collect());
        metadata.tags.insert(50778, vec![21.]);
        let exif = &mut metadata.exif;
        let mut put = |key: &str, value: String| {
            exif.insert(format!("prores-raw/{key}"), value);
        };
        put(
            "vendor",
            String::from_utf8_lossy(&header.vendor).into_owned(),
        );
        put("version", header.version.to_string());
        put("frame", index.to_string());
        put("fps", format!("{}/{}", self.track.fps.0, self.track.fps.1));
        put("white-level", header.white_level.to_string());
        put("crop-left", header.crop.left.to_string());
        put("crop-right", header.crop.right.to_string());
        put("crop-top", header.crop.top.to_string());
        put("crop-bottom", header.crop.bottom.to_string());
        put("wb-cct", header.wb_cct.to_string());
        put("gain", header.gain.to_string());
        put("baseline-exposure-ev", format!("{gain_ev:.4}"));
        Ok(metadata)
    }
}
impl Clip for ProResRaw {
    fn summary(&self) -> &ClipSummary {
        &self.summary
    }
    fn decode(
        &self,
        index: u32,
        request: DecodeRequest,
        backend: &dyn ComputeBackend,
        route: &mut Route,
    ) -> Result<Decoded> {
        let sample = self.sample(index)?;
        let mut packet = vec![0u8; sample.size as usize];
        read_at(&self.file, sample.offset, &mut packet)?;
        let recorded = Orientation(self.track.orientation.exif());
        let orientation = (recorded, request.orient.resolve(recorded));
        // Full size is the mosaic, which vkraw demosaics; so is a level of a
        // clip too small for any.
        match request.samples {
            Samples::Downscaled(l) if let Some(level) = self.levels.resolve(l) => {
                ensure!(
                    request.normalize == Normalize::Yes,
                    "raw codes are only available from the mosaic"
                );
                self.downscaled(index, &packet, level, orientation)
                    .map(Decoded::Rgb)
            }
            _ => self
                .mosaic(
                    index,
                    &packet,
                    request.normalize,
                    orientation,
                    backend,
                    route,
                )
                .map(Decoded::Cfa),
        }
    }
    /// A frame at a decoder downscale level, normalized; full size is the
    /// mosaic, which the develop needs on the host.
    fn deferred(
        &self,
        index: u32,
        source: &FrameSource,
        request: DecodeRequest,
        allow: super::Deferral,
    ) -> Result<Option<DeferredFrame>> {
        if request.normalize != Normalize::Yes {
            return Ok(None);
        }
        let level = match request.samples {
            Samples::Downscaled(l) => self.levels.resolve(l),
            Samples::Mosaic => None,
        };
        match level {
            Some(level) if allow.rgb => self.deferred_level(index, source, request, level),
            None if allow.mosaic => self.deferred_mosaic(index, source, request),
            _ => Ok(None),
        }
    }
    fn shot_info(&self, index: u32) -> Result<ShotInfo> {
        let header = frame_header(&self.file, self.sample(index)?)?;
        Ok(ShotInfo {
            make: make(header.vendor),
            model: String::new(),
            lens: None,
            exposure_time: None,
            f_number: None,
            iso: None,
            focal_length: None,
            exposure_bias: None,
            captured: self.track.creation_time.map(timestamp),
            size: Some(self.size),
        })
    }
    fn stored_bytes(&self, index: u32) -> Result<usize> {
        Ok(self.sample(index)?.size as usize)
    }
    fn open_files(&self) -> usize {
        1
    }
    fn decode_dng_input(&self, index: u32) -> Result<crate::dng::DngInput> {
        use rawler::{
            CFA, RawImage,
            camera_profile::CameraProfile,
            decoders::{Camera, RawMetadata},
            exif::Exif,
            formats::tiff::{SRational, Value},
            imgop::{Dim2, Point, Rect as RRect, xyz::Illuminant},
            pixarray::PixU16,
            rawimage::{BlackLevel, CFAConfig, RawPhotometricInterpretation, WhiteLevel},
            tags::TiffCommonTag,
        };
        let sample = self.sample(index)?;
        let mut packet = vec![0u8; sample.size as usize];
        read_at(&self.file, sample.offset, &mut packet)?;
        let frame = proresraw_rs::decode_frame(&packet)?;
        self.check_frame(index, &frame.header)?;
        let crop_rect = crop(&frame.header, self.size)?;
        let linear = frame.linearize();

        let cfa_str = match self.pattern {
            BayerPattern::Rggb => "RGGB",
            BayerPattern::Bggr => "BGGR",
            BayerPattern::Grbg => "GRBG",
            BayerPattern::Gbrg => "GBRG",
        };
        let mut cam = Camera::new();
        cam.cfa = CFA::new(cfa_str);

        let (r, b) = (frame.header.wb_red, frame.header.wb_blue);
        let wb_coeffs = if r.is_finite() && b.is_finite() && r > 0.0 && b > 0.0 {
            [r, 1.0, b, f32::NAN]
        } else {
            [1.0, 1.0, 1.0, f32::NAN]
        };

        let max_sample = linear.iter().copied().max().unwrap_or(0);
        let max_val = u32::from(frame.header.white_level.max(max_sample).max(1));
        let bps = (32 - max_val.leading_zeros()).clamp(10, 16) as usize;

        let mut rawimage = RawImage::new(
            cam.clone(),
            PixU16::new_with(linear, self.size.width, self.size.height),
            1,
            wb_coeffs,
            RawPhotometricInterpretation::Cfa(CFAConfig::new_from_camera(&cam)),
            Some(BlackLevel::new(&[u32::from(BLACK_LEVEL)], 1, 1, 1)),
            Some(WhiteLevel::new(vec![u32::from(frame.header.white_level)])),
            false,
        );
        rawimage.bps = bps;
        let vendor = make(frame.header.vendor);
        rawimage.clean_make = vendor.clone();
        rawimage.make = vendor.clone();
        rawimage.clean_model = "ProRes RAW".into();
        rawimage.model = "ProRes RAW".into();
        rawimage.active_area = Some(RRect::new(
            Point::new(0, 0),
            Dim2::new(self.size.width, self.size.height),
        ));
        rawimage.crop_area = Some(RRect::new(
            Point::new(crop_rect.x, crop_rect.y),
            Dim2::new(crop_rect.width, crop_rect.height),
        ));
        let orient_u16 = u16::from(self.track.orientation.exif());
        rawimage.orientation = rawler::Orientation::from_u16(orient_u16);

        let gain_ev = f64::from(frame.header.gain).log2();
        if gain_ev.is_finite() && (-16.0..=16.0).contains(&gain_ev) {
            rawimage.baseline_exposure =
                Some(SRational::new((gain_ev * 1000.0).round() as i32, 1000));
        }

        let xyz_to_camera = inverse(frame.header.color_matrix.map(|row| row.map(f64::from)))
            .context("the frame's colour matrix is singular")?;
        let mut profile = CameraProfile::default();
        profile.calibration_illuminant[0] = Some(Illuminant::D65);
        profile.color_matrix[0] = Some(
            xyz_to_camera
                .into_iter()
                .flatten()
                .map(|v| v as f32)
                .collect(),
        );
        rawimage.camera_profiles.push(profile);

        let captured_str = self.track.creation_time.map(timestamp);
        const MAC_TO_UNIX_EPOCH: u64 = 2_082_844_800;
        let capture_time = self.track.creation_time.and_then(|secs| {
            if secs >= MAC_TO_UNIX_EPOCH {
                std::time::UNIX_EPOCH
                    .checked_add(std::time::Duration::from_secs(secs - MAC_TO_UNIX_EPOCH))
            } else {
                std::time::UNIX_EPOCH
                    .checked_sub(std::time::Duration::from_secs(MAC_TO_UNIX_EPOCH - secs))
            }
        });
        let utc_offset = captured_str.as_ref().map(|_| "+00:00".to_owned());
        let metadata = RawMetadata {
            exif: Exif {
                orientation: Some(orient_u16),
                date_time_original: captured_str.clone(),
                create_date: captured_str,
                offset_time_original: utc_offset.clone(),
                offset_time_digitized: utc_offset,
                ..Default::default()
            },
            make: vendor,
            model: "ProRes RAW".into(),
            lens: None,
            unique_image_id: None,
            rating: None,
        };

        let mut extra_root_tags = Vec::new();
        let (fps_n, fps_d) = self.track.fps;
        if fps_n > 0 && fps_d > 0 {
            extra_root_tags.push((
                TiffCommonTag::FrameFrate as u16,
                Value::SRational(vec![SRational::new(fps_n as i32, fps_d as i32)]),
            ));
        }

        let mut warnings = self.warnings.clone();
        warnings.extend(skipped_warning(index, frame.skipped_tiles.len()));

        Ok(crate::dng::DngInput {
            rawimage,
            metadata: Some(metadata),
            extra_root_tags,
            extra_raw_tags: Vec::new(),
            xmp: None,
            drop_makernotes: false,
            raw_data_unique_id: None,
            capture_time,
            warnings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamps_count_from_1904() {
        assert_eq!(timestamp(0), "1904:01:01 00:00:00");
        // 2024-05-01 12:00:00 UTC.
        assert_eq!(
            timestamp(2_082_844_800 + 1_714_564_800),
            "2024:05:01 12:00:00"
        );
        assert_eq!(
            timestamp(2_082_844_800 + 951_782_400),
            "2000:02:29 00:00:00"
        );
    }

    #[test]
    fn vendors_name_their_makes() {
        assert_eq!(make(*b"atm0"), "Atomos");
        assert_eq!(make(*b"apl0"), "Apple");
        assert_eq!(make(*b"xyz "), "xyz");
    }
}
