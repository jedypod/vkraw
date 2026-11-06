//! Apple ProRes RAW clips through `proresraw_rs`: QuickTime movies whose
//! video track is `aprn` or `aprh`. The recorder stores white-balanced
//! sensel values; each frame's header carries the levels, the pattern, a
//! camera-to-XYZ (D65) matrix and a rendering gain.
use super::{Clip, ClipSummary, Format, Layouts, Levels, read_at};
use crate::{
    backend::{ComputeBackend, Route},
    color::matrix::inverse,
    image::{BayerPattern, Orientation, Rect, Size},
    raw::{
        BlackPattern, CameraMetadata, DecodeRequest, Decoded, Level, Normalization, Normalize,
        PacketFrame, RawFrame, RgbFrame, RgbSensor, Samples, Sensor, ShotInfo, White,
    },
};
use anyhow::{Context, Result, ensure};
use proresraw_rs::{
    BLACK_LEVEL, DemosaicParams, FrameHeader, PREFIX_LEN, Scale, Stage, decode_frame_reduced,
    develop_planar_into, header_len, is_prores_raw_fourcc,
    mov::{self, Sample, Track},
    parse_header,
};
use std::{fs::File, path::Path, sync::Arc};

/// How the frames' full-resolution RGB is demosaiced, for the metadata.
const DEMOSAIC: &str = "proresraw_rs Apple-compatible demosaic";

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
pub(crate) fn skipped_warning(index: u32, skipped: usize) -> Option<String> {
    (skipped > 0)
        .then(|| format!("{skipped} tiles of frame {index} were invalid and decode as black"))
}
fn warn_skipped(metadata: &mut CameraMetadata, index: u32, skipped: usize) {
    metadata.warnings.extend(skipped_warning(index, skipped));
}
/// The geometry and levels of a frame's decoder RGB: `size` and the
/// camera default `crop`, normalized and clipped at 1.
fn decoder_sensor(size: Size, crop: Rect, demosaic: String) -> RgbSensor {
    RgbSensor {
        size,
        stride: size.width,
        crop,
        active: Rect::full(size),
        black: 0.,
        white: 1.,
        clipping: Some([1.; 3]),
        demosaic,
    }
}
/// Decode frame `index` from `packet`, whose header is `header`, and run
/// Apple's conversion, on `backend`'s GPU when it takes the frame and on
/// the host otherwise: the frame of a clip of `size` with the camera
/// default `crop`, with `metadata` and the warning for skipped tiles.
#[allow(clippy::too_many_arguments)]
fn decoder_frame(
    packet: Vec<u8>,
    header: &FrameHeader,
    index: u32,
    (size, crop): (Size, Rect),
    (recorded, applied): (Orientation, Orientation),
    mut metadata: CameraMetadata,
    backend: &dyn ComputeBackend,
    route: &mut Route,
) -> Result<RgbFrame> {
    let developed = backend.try_develop_prores_raw(&packet, header, Stage::Demosaiced, route)?;
    let (planes, skipped, demosaic) = match developed {
        Some(gpu) => (
            gpu.planes,
            gpu.skipped_tiles,
            DEMOSAIC.to_owned() + " (GPU)",
        ),
        None => {
            let frame = proresraw_rs::decode_frame(&packet)?;
            let params = DemosaicParams::new(&frame.header, frame.quantizer());
            drop(packet);
            let mut planes: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.; size.pixels()]);
            let [r, g, b] = &mut planes;
            develop_planar_into(&frame, &params, Stage::Demosaiced, [r, g, b]);
            (planes, frame.skipped_tiles.len(), DEMOSAIC.to_owned())
        }
    };
    warn_skipped(&mut metadata, index, skipped);
    decoder_sensor(size, crop, demosaic).frame_planes(
        planes,
        Normalize::Yes,
        recorded,
        applied,
        metadata,
    )
}
impl PacketFrame {
    /// Decode the frame on `backend`'s GPU when it takes it, or on the host:
    /// the [`RgbFrame`] the clip delivers when not asked for a packet, with
    /// this frame's trace.
    pub fn materialize(self, backend: &dyn ComputeBackend, route: &mut Route) -> Result<RgbFrame> {
        let Self {
            packet,
            header,
            index,
            size,
            sensor_crop,
            source_orientation,
            applied_orientation,
            metadata,
            trace,
            ..
        } = self;
        let mut frame = decoder_frame(
            packet,
            &header,
            index,
            (size, sensor_crop),
            (source_orientation, applied_orientation),
            metadata,
            backend,
            route,
        )?;
        frame.trace = trace;
        Ok(frame)
    }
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
    fn mosaic(
        &self,
        index: u32,
        packet: &[u8],
        normalize: Normalize,
        (recorded, applied): (Orientation, Orientation),
    ) -> Result<RawFrame> {
        let frame = proresraw_rs::decode_frame(packet)?;
        let metadata = self.frame_metadata(index, &frame.header, frame.skipped_tiles.len())?;
        let linear = frame.linearize();
        let sensor = Sensor {
            size: self.size,
            crop: self.crop,
            normalization: Normalization {
                active: Rect::full(self.size),
                pattern: self.pattern.into(),
                black: BlackPattern::uniform(f32::from(BLACK_LEVEL)),
                white: White::Channel([f32::from(frame.header.white_level); 3]),
                dh: None,
                dv: None,
            },
        };
        sensor.frame(&linear, normalize, recorded, applied, metadata)
    }
    /// Frame `index` through Apple's conversion up to demosaiced camera RGB:
    /// normalized to (v − black) / (white − black), every channel clipped at
    /// 1, no white balance or gain. The frame's quantizer drives its noise
    /// model. `backend` decodes and converts it on its GPU when it takes the
    /// frame, with the same values; otherwise the host does.
    fn decoder_rgb(
        &self,
        index: u32,
        packet: Vec<u8>,
        orientation: (Orientation, Orientation),
        backend: &dyn ComputeBackend,
        route: &mut Route,
    ) -> Result<RgbFrame> {
        let header = parse_header(&packet)?;
        let metadata = self.frame_metadata(index, &header, 0)?;
        decoder_frame(
            packet,
            &header,
            index,
            (self.size, self.crop),
            orientation,
            metadata,
            backend,
            route,
        )
    }
    /// Frame `index` as [`Self::decoder_rgb`] would deliver it, but not yet
    /// decoded: its packet, checked header, geometry and metadata.
    fn packet_frame(
        &self,
        index: u32,
        packet: Vec<u8>,
        (recorded, applied): (Orientation, Orientation),
    ) -> Result<PacketFrame> {
        let header = parse_header(&packet)?;
        let metadata = self.frame_metadata(index, &header, 0)?;
        let sensor = decoder_sensor(self.size, self.crop, DEMOSAIC.into());
        let (crop, active_area) = sensor.geometry(applied)?;
        Ok(PacketFrame {
            packet,
            header,
            index,
            size: self.size,
            sensor_crop: self.crop,
            crop,
            active_area,
            source_orientation: recorded,
            applied_orientation: applied,
            white_level: sensor.white,
            clipping: sensor.clipping.unwrap_or([1.; 3]),
            demosaic: sensor.demosaic,
            metadata,
            trace: Default::default(),
        })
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
        let scale = match level {
            Level::One => Scale::Half,
            Level::Two => Scale::Quarter,
            Level::Three => Scale::Eighth,
        };
        let frame = decode_frame_reduced(packet, scale)?;
        let mut metadata = self.frame_metadata(index, &frame.header, frame.skipped_tiles.len())?;
        metadata
            .exif
            .insert("decoder-downscale".into(), level.number().to_string());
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
        RgbSensor {
            size,
            // Rows include the padding of the last tiles.
            stride: frame.stride(),
            crop,
            active: Rect::full(size),
            black: f32::from(BLACK_LEVEL),
            white: f32::from(frame.header.white_level),
            clipping: Some([1.; 3]),
            demosaic: format!(
                "proresraw_rs decoder downscale level {} (1 pixel per {f}×{f} sensels)",
                level.number()
            ),
        }
        .frame(&frame.samples, Normalize::Yes, recorded, applied, metadata)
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
        let mut metadata = CameraMetadata {
            make: make(header.vendor),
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
        put(
            "baseline-exposure-ev",
            format!("{:.4}", f64::from(header.gain).log2()),
        );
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
        if request.samples == Samples::Mosaic {
            return self
                .mosaic(index, &packet, request.normalize, orientation)
                .map(Decoded::Cfa);
        }
        ensure!(
            request.normalize == Normalize::Yes,
            "raw codes are only available from the mosaic"
        );
        match request.samples {
            Samples::Downscaled(l) if let Some(level) = self.levels.resolve(l) => {
                self.downscaled(index, &packet, level, orientation)
            }
            // Full size, also for a clip too small for any level.
            _ if request.resident => {
                return self
                    .packet_frame(index, packet, orientation)
                    .map(Decoded::Packet);
            }
            _ => self.decoder_rgb(index, packet, orientation, backend, route),
        }
        .map(Decoded::Rgb)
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
