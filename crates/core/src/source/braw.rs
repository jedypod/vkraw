//! Blackmagic RAW clips through `braw_rs`: QuickTime movies whose video
//! track is `brxq` or `brvn`. A sample is a `bmdf` frame-metadata atom then
//! a coded picture of 12-bit luma and two half-size colour-difference
//! planes. braw_rs rebuilds linear camera RGB from those planes, so a frame
//! is only ever delivered demosaiced: the clip's crop (the recorded picture
//! inside the macroblock-aligned coded area) as RGB on a 16-bit scale.
use super::{Clip, ClipSummary, Format, FrameSource, Layouts, Levels, read_at};
use crate::{
    backend::{ComputeBackend, DecodeJob, DecoderPlanes, Route},
    color::{
        gamut::Gamut,
        matrix::{D50, Matrix, bradford, inverse, multiply},
    },
    image::{Orientation, Rect, Size},
    raw::{
        CameraMetadata, DecodeRequest, Decoded, DeferredFrame, Level, Normalize, RgbFrame,
        RgbSensor, Samples, ShotInfo,
    },
};
use anyhow::{Context, Result, bail, ensure};
use braw_rs::{
    Camera, ClipMetadata, FrameMetadata, Mode, PipelineSettings, Scale,
    camera::SensorParams,
    camera_color::CameraColor,
    header::{FrameHeader, HEADER_LEN, parse_header, split_sample},
    reconstruct::{self, CameraParams, ChromaMethod},
};
use std::{collections::BTreeMap, fs::File, path::Path, sync::Arc};

/// Every Blackmagic sensor's samples top out at the 16-bit code range.
const WHITE: f32 = 65535.;

pub(super) const FORMAT: Format = Format {
    extensions: &["braw"],
    // The extension is Blackmagic RAW's alone, so its name is enough.
    accepts: |_| Ok(()),
    is_companion: |_| false,
    open,
};
fn open(path: &Path) -> Result<Arc<dyn Clip>> {
    let clip = braw_rs::Clip::open(path).context("not a Blackmagic RAW clip")?;
    let frames = clip.frame_count();
    ensure!(frames > 0, "the clip has no frames");
    let samples: Vec<(u64, usize)> = (0..frames)
        .map(|i| clip.sample_location(i).context("sample table"))
        .collect::<Result<_>>()?;
    let durations: Vec<u32> = (0..frames)
        .filter_map(|i| clip.sample_duration(i))
        .collect();
    let fps = frame_rate(clip.timescale(), &durations)?;
    let meta = clip.metadata().clone();
    // the camera and its calibration variant (from the sample description)
    let camera = Camera::from_clip(&clip);
    // braw_rs's clip owns a reader and is not shared between threads; the
    // frames are read by position from one file instead.
    drop(clip);
    let file = File::open(path)?;
    let header = picture_header(&read_prefix(&file, samples[0])?)?;
    let camera_type = camera.camera_type().to_owned();
    let sensor = camera.sensor().with_context(|| {
        format!("braw_rs has no sensor parameters for the camera \"{camera_type}\"")
    })?;
    let generation = generation(&meta);
    let calibration = camera
        .calibration(generation)
        .with_context(|| format!("braw_rs has no colour calibration for \"{camera_type}\""))?;
    let color_tags = color_tags(calibration)?;
    let mut warnings = clip_warnings(&meta);
    if calibration.generation != generation {
        warnings.push(format!(
            "braw_rs has no generation {generation} colour calibration for this camera; \
             its generation {} calibration is used",
            calibration.generation
        ));
    }
    let coded = (header.coded_width, header.coded_height);
    let crop = meta.crop_rect(header.mode, Scale::Full);
    let size = match crop {
        Some(c) => {
            ensure!(
                c.x + c.width <= coded.0 as usize && c.y + c.height <= coded.1 as usize,
                "the clip's crop {}x{} at {},{} lies outside its {}x{} pictures",
                c.width,
                c.height,
                c.x,
                c.y,
                coded.0,
                coded.1
            );
            Size::new(c.width, c.height)?
        }
        None => Size::new(coded.0 as usize, coded.1 as usize)?,
    };
    let levels = levels(&meta, &header);
    let summary = ClipSummary {
        frames: u32::try_from(frames).context("too many frames")?,
        fps,
        size,
        layouts: Layouts::Rgb { levels },
    };
    Ok(Arc::new(Braw {
        file,
        samples,
        warnings,
        meta,
        camera_type,
        sensor,
        calibration,
        color_tags,
        mode: header.mode,
        coded,
        size,
        levels,
        summary,
    }))
}
/// The sizes braw_rs decodes the clip's crop at, from the coefficients, by
/// level: the half, quarter and eighth scales, which are a half, a quarter
/// and an eighth of the picture in the classic layout; a half and a quarter
/// in the banded and four-colour layouts, whose eighth is the quarter; and
/// two thirds, a third and a sixth in the large-block layout.
fn levels(meta: &ClipMetadata, header: &braw_rs::header::FrameHeader) -> Levels {
    Levels::new(
        [Scale::Half, Scale::Quarter, Scale::Eighth]
            .into_iter()
            .filter(|s| s.effective(header.mode) == *s)
            .map_while(|scale| {
                let (width, height) = meta.crop_rect(header.mode, scale).map_or_else(
                    || braw_rs::Frame::plane_sizes(header, scale).luma,
                    |c| (c.width, c.height),
                );
                Size::new(width, height).ok()
            }),
    )
}
/// The scale braw_rs decodes `level` at, or the full picture.
fn scale(level: Option<Level>) -> Scale {
    match level {
        None => Scale::Full,
        Some(Level::One) => Scale::Half,
        Some(Level::Two) => Scale::Quarter,
        Some(Level::Three) => Scale::Eighth,
    }
}
/// Frames per second: the timescale over the most common sample duration,
/// reduced.
fn frame_rate(timescale: u32, durations: &[u32]) -> Result<(u32, u32)> {
    let mut sorted = durations.to_vec();
    sorted.sort_unstable();
    let duration = sorted
        .chunk_by(|a, b| a == b)
        .max_by_key(|run| run.len())
        .map(|run| run[0])
        .context("the clip has no sample durations")?;
    ensure!(
        timescale > 0 && duration > 0,
        "the clip's frame rate is not positive"
    );
    let divisor = gcd(timescale, duration);
    Ok((timescale / divisor, duration / divisor))
}
fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}
/// The colour science generation the clip asks for; 5 when it does not say.
fn generation(meta: &ClipMetadata) -> u8 {
    meta.viewing_bmdgen()
        .and_then(|g| u8::try_from(g).ok())
        .unwrap_or(5)
}
/// Conditions that hold for every frame of the clip.
fn clip_warnings(meta: &ClipMetadata) -> Vec<String> {
    let mut warnings = Vec::new();
    if meta.crop_size().is_none() {
        warnings.push(
            "the clip records no crop; frames include the coded picture's padding".to_owned(),
        );
    }
    // Frames keep the sensor's pixels, as for every source; the squeeze
    // becomes the pixel aspect ratio the viewer and the EXR declare.
    if let Some(value) = meta.anamorphic()
        && squeeze(value).is_none()
    {
        warnings.push(format!(
            "unrecognised anamorphic squeeze \"{value}\"; frames are taken as square pixels"
        ));
    }
    warnings
}
/// The pixel aspect ratio of a clip's `anamorphic` squeeze: "2x", "1.33x",
/// "1.6X", "2" or "2:1"; None for anything else.
fn squeeze(value: &str) -> Option<f64> {
    let value = value.trim();
    let value = value.strip_suffix(['x', 'X', '×']).unwrap_or(value).trim();
    let number = |s: &str| s.trim().parse::<f64>().ok();
    let ratio = match value.split_once(':') {
        Some((a, b)) => number(a)? / number(b)?,
        None => number(value)?,
    };
    (ratio.is_finite() && ratio > 0.).then_some(ratio)
}
/// The start of the sample at `(offset, size)`: its frame metadata and
/// picture header, enough for [`picture_header`] and
/// [`FrameMetadata::parse`] without reading the coded tiles.
fn read_prefix(file: &File, (offset, size): (u64, usize)) -> Result<Vec<u8>> {
    let mut head = [0u8; 8];
    ensure!(size >= head.len(), "frame is too short");
    read_at(file, offset, &mut head)?;
    let metadata = if &head[4..] == b"bmdf" {
        u32::from_be_bytes(head[..4].try_into()?) as usize
    } else {
        0
    };
    // braw_rs looks for the picture up to 4 KiB in when it does not follow
    // the metadata directly.
    let len = size.min(metadata.saturating_add(0x1000 + HEADER_LEN));
    let mut prefix = vec![0u8; len];
    read_at(file, offset, &mut prefix)?;
    Ok(prefix)
}
/// The coded-picture header of a sample or of its prefix.
fn picture_header(sample: &[u8]) -> Result<FrameHeader> {
    Ok(parse_header(split_sample(sample)?.picture)?)
}
/// The DNG illuminant code of a calibration temperature. Every braw_rs
/// record uses one of these five; another is an error, not a guess.
fn illuminant(kelvin: f32) -> Result<f64> {
    Ok(match kelvin {
        2856. => 17.,
        3200. => 24.,
        4000. => 14.,
        5500. => 20.,
        6500. => 21.,
        _ => bail!("braw_rs calibrates at {kelvin} K, which has no DNG illuminant code"),
    })
}
/// The DNG colour tags of a calibration: ColorMatrix1/2 (XYZ to camera),
/// the illuminants, and ForwardMatrix1/2 made from braw_rs's forward
/// matrices by [`forward_matrix`].
fn color_tags(cc: &CameraColor) -> Result<BTreeMap<u16, Vec<f64>>> {
    let flat = |m: Matrix| m.into_iter().flatten().collect::<Vec<f64>>();
    let wide = Gamut::builtin("bmdwg5")?;
    Ok(BTreeMap::from([
        (50721, flat(widen(cc.color_matrix1))),
        (50722, flat(widen(cc.color_matrix2))),
        (50778, vec![illuminant(cc.cct1)?]),
        (50779, vec![illuminant(cc.cct2)?]),
        (50964, flat(forward_matrix(cc.forward_matrix1, &wide)?)),
        (50965, flat(forward_matrix(cc.forward_matrix2, &wide)?)),
    ]))
}
fn widen(m: [[f32; 3]; 3]) -> Matrix {
    m.map(|row| row.map(f64::from))
}
/// A DNG ForwardMatrix (white-balanced camera RGB to XYZ, D50) from one of
/// braw_rs's forward matrices `f` (to XYZ with the D65 white, not
/// normalized), built so that vkraw's conversion to Blackmagic Wide Gamut
/// gives what braw_rs's `camera_to_gamut` does: into the gamut, the third
/// column of each row replaced by one minus the other two (so a neutral
/// maps to equal values), then back to XYZ and adapted from the gamut's
/// white to D50. A neutral therefore maps to D50, as DNG requires, and
/// vkraw's XYZ (D50) to the gamut undoes the last two steps. The
/// replacement is affine with weights summing to one, so blending two
/// such matrices equals the matrix of the blend, as in braw_rs.
fn forward_matrix(f: [[f32; 3]; 3], wide: &Gamut) -> Result<Matrix> {
    let mut m = multiply(inverse(wide.rgb_to_xyz)?, widen(f));
    for row in &mut m {
        row[2] = 1. - row[0] - row[1];
    }
    Ok(multiply(
        bradford(wide.white_point, D50)?,
        multiply(wide.rgb_to_xyz, m),
    ))
}
/// The DNG AnalogBalance of a frame from a camera that white balances its
/// data before recording it (braw_rs's `unity_wb_gains`, such as the EVA1):
/// the gains it applied, green 1. With them vkraw's calibration finds the
/// recorded white from the frame's unity as-shot gains, and so blends the
/// matrices at the recorded temperature as braw_rs does; without them it
/// would take the white of unbalanced sensor data. `None` for every other
/// camera.
fn analog_balance(cc: &CameraColor, settings: &PipelineSettings) -> Option<[f64; 3]> {
    if !cc.unity_wb_gains {
        return None;
    }
    let sensor = CameraColor {
        unity_wb_gains: false,
        ..*cc
    };
    let applied =
        braw_rs::color::white_balance_gains(&sensor, settings.kelvin as f32, settings.tint);
    Some(applied.map(|g| g / applied[1]))
}
/// The level every channel clips at, normalized, when the reconstruction
/// clamps RGB codes at `code_max` before linearising them (the luma-guided
/// and colour-ratio methods): the companding curve's value there. It is
/// just under 1 for most sensors (65504.9 of 65535 on the Pocket 4K and
/// Cinema Camera 6K) and well under it for others (0.78 on the URSA Mini
/// Pro 4.6K). The linear methods convert linearised planes, where no single
/// level was measured on clipped footage, so the estimate decides.
fn clipping(params: &CameraParams) -> Option<[f32; 3]> {
    match params.method {
        ChromaMethod::LumaGuided | ChromaMethod::Ratio => {
            let curve = &params.decompand;
            let top = if curve.clamp > 0. {
                curve.eval_clamped(params.code_max)
            } else {
                curve.eval(params.code_max)
            };
            let level = (top.min(WHITE) - params.black) / (WHITE - params.black);
            (level > 0.).then_some([level; 3])
        }
        ChromaMethod::RatioLinear | ChromaMethod::Lattice => None,
    }
}
/// The demosaic a frame's chroma method stands for, for the metadata.
fn demosaic(method: ChromaMethod) -> String {
    let name = match method {
        ChromaMethod::LumaGuided => "luma-guided",
        ChromaMethod::Ratio => "colour-ratio",
        ChromaMethod::RatioLinear => "linear colour-ratio",
        ChromaMethod::Lattice => "four-colour lattice",
    };
    format!("braw_rs {name} reconstruction")
}
fn mode_name(mode: Mode) -> &'static str {
    match mode {
        Mode::Classic => "classic",
        Mode::Banded => "banded",
        Mode::Large => "large",
        Mode::FourColor => "four-colour",
    }
}

struct Braw {
    file: File,
    /// Offset and size of every sample, in frame order.
    samples: Vec<(u64, usize)>,
    /// Conditions that apply to every frame; each developed frame repeats them.
    warnings: Vec<String>,
    meta: ClipMetadata,
    camera_type: String,
    /// The clip's sensor; [`Braw::params`] gives a frame's reconstruction
    /// parameters.
    sensor: &'static SensorParams,
    /// The colour calibration of the clip's camera and generation.
    calibration: &'static CameraColor,
    /// Its DNG colour tags.
    color_tags: BTreeMap<u16, Vec<f64>>,
    /// The codec mode of the first frame, which every frame must share.
    mode: Mode,
    /// Coded picture width and height.
    coded: (u32, u32),
    /// Delivered size: the crop, or the coded picture without one.
    size: Size,
    /// The sizes of the frames' reduced decodes.
    levels: Levels,
    summary: ClipSummary,
}
impl Braw {
    fn location(&self, index: u32) -> Result<(u64, usize)> {
        self.samples
            .get(index as usize)
            .copied()
            .context("frame out of range")
    }
    fn read(&self, index: u32) -> Result<Vec<u8>> {
        let (offset, size) = self.location(index)?;
        let mut sample = vec![0u8; size];
        read_at(&self.file, offset, &mut sample)?;
        Ok(sample)
    }
    /// Reconstruction parameters of a frame recorded at analog gain
    /// `analog_gain` and developed with white-balance gains
    /// `white_balance`: the gain selects the sensor's companding curve, and
    /// four-colour sensors fade their shadows towards the white the gains
    /// make neutral.
    fn params(&self, white_balance: [f64; 3], analog_gain: f32) -> CameraParams {
        self.sensor.params(self.mode, white_balance, analog_gain)
    }
    /// The analog gain frame `frame` was recorded at: its own, else the
    /// clip's, else 1.
    fn analog_gain(&self, frame: Option<&FrameMetadata>) -> f32 {
        frame
            .and_then(FrameMetadata::analog_gain)
            .or_else(|| self.meta.analog_gain())
            .filter(|g| g.is_finite() && *g > 0.)
            .unwrap_or(1.)
    }
    /// The frame metadata of `sample`, or of its prefix.
    fn frame_metadata(sample: &[u8]) -> Result<Option<FrameMetadata>> {
        Ok(FrameMetadata::parse(sample)?)
    }
    /// Check frame `index`, whose header is `header`, matches the clip.
    fn check_frame(&self, index: u32, header: &FrameHeader) -> Result<()> {
        ensure!(
            header.mode == self.mode,
            "frame {index} is coded in the {} layout, the clip in the {}",
            mode_name(header.mode),
            mode_name(self.mode)
        );
        let coded = (header.coded_width, header.coded_height);
        ensure!(
            coded == self.coded,
            "frame {index} is {}x{}, the clip {}x{}",
            coded.0,
            coded.1,
            self.coded.0,
            self.coded.1
        );
        Ok(())
    }
    /// Frame `index` reconstructed by braw_rs at full size or decoded at
    /// a level, of the given size: linear camera RGB of the crop, black at the sensor's
    /// black level, clamped at the 16-bit top, not white balanced. A
    /// full-size frame is decoded on `backend`'s GPU when it takes it.
    #[allow(clippy::too_many_arguments)]
    fn rgb(
        &self,
        index: u32,
        sample: Vec<u8>,
        level: Option<(Level, Size)>,
        request: &DecodeRequest,
        (recorded, applied): (Orientation, Orientation),
        backend: &dyn ComputeBackend,
        route: &mut Route,
    ) -> Result<RgbFrame> {
        let frame_meta = Self::frame_metadata(&sample)?;
        let mut metadata = self.camera_metadata(index, frame_meta.as_ref());
        // reconstructed for the frame's analog gain and as-shot white balance
        let params = self.params(
            metadata
                .as_shot_gains
                .context("frame without as-shot white balance gains")?,
            self.analog_gain(frame_meta.as_ref()),
        );
        let mut demosaic = demosaic(params.method);
        if let Some((l, size)) = level {
            metadata
                .exif
                .insert("decoder-downscale".into(), l.number().to_string());
            demosaic += &format!(
                " at decoder downscale level {} ({}x{})",
                l.number(),
                size.width,
                size.height
            );
        }
        let developed = match level {
            None => self.gpu_planes(index, &sample, &params, backend, route)?,
            Some(_) => None,
        };
        let (rgb, size, incomplete) = match developed {
            Some(gpu) => {
                demosaic += " (GPU)";
                (gpu.planes, self.size, gpu.skipped_tiles)
            }
            None => self.host_planes(index, &sample, level, &params)?,
        };
        drop(sample);
        if incomplete > 0 {
            metadata.warnings.push(format!(
                "{incomplete} tiles of frame {index} were incomplete and decode as far as their data goes"
            ));
        }
        RgbSensor {
            size,
            stride: size.width,
            crop: Rect::full(size),
            active: Rect::full(size),
            black: params.black,
            white: WHITE,
            clipping: clipping(&params),
            demosaic,
        }
        .frame_planes(rgb, request.normalize, recorded, applied, metadata)
    }
    /// The rectangle of frame `index`'s coded picture a decode at `scale`
    /// reconstructs, after checking the frame's header against the clip.
    fn crop_at(
        &self,
        index: u32,
        sample: &[u8],
        scale: Scale,
    ) -> Result<braw_rs::reconstruct::Rect> {
        let header = picture_header(sample)?;
        self.check_frame(index, &header)?;
        Ok(self.meta.crop_rect(self.mode, scale).unwrap_or_else(|| {
            let (width, height) = braw_rs::Frame::plane_sizes(&header, scale).luma;
            braw_rs::reconstruct::Rect {
                x: 0,
                y: 0,
                width,
                height,
            }
        }))
    }
    /// The planes of full-size frame `index` from `backend`'s GPU, or None
    /// when it does not take the frame.
    fn gpu_planes(
        &self,
        index: u32,
        sample: &[u8],
        params: &CameraParams,
        backend: &dyn ComputeBackend,
        route: &mut Route,
    ) -> Result<Option<DecoderPlanes>> {
        let crop = self.crop_at(index, sample, Scale::Full)?;
        let Some(gpu) = backend.try_develop_braw(sample, params, crop, route)? else {
            return Ok(None);
        };
        // The probe planned this size from the clip's.
        ensure!(
            (crop.width, crop.height) == (self.size.width, self.size.height)
                && gpu.planes.iter().all(|p| p.len() == self.size.pixels()),
            "frame {index} decodes to {}x{}, not the planned size",
            crop.width,
            crop.height
        );
        Ok(Some(gpu))
    }
    /// The planes of frame `index` decoded on the host at full size or at
    /// a level of the given size, their size and the count of incomplete
    /// tiles.
    fn host_planes(
        &self,
        index: u32,
        sample: &[u8],
        level: Option<(Level, Size)>,
        params: &CameraParams,
    ) -> Result<([Vec<f32>; 3], Size, usize)> {
        let frame = braw_rs::decode_frame_scaled(sample, scale(level.map(|(l, _)| l)))?;
        self.check_frame(index, &frame.header)?;
        let incomplete = frame.incomplete_tiles.len();
        let crop = self
            .meta
            .crop_rect(self.mode, frame.scale)
            .unwrap_or_else(|| frame.rect());
        let planes = reconstruct::interpolate(&frame, params)?;
        drop(frame);
        let size = Size::new(crop.width, crop.height)?;
        // The probe planned this size from the clip's.
        let planned = level.map_or(self.size, |(_, size)| size);
        ensure!(
            planned == size,
            "frame {index} decodes to {}x{}, not the planned size",
            size.width,
            size.height
        );
        let mut rgb: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.; size.pixels()]);
        let [r, g, b] = &mut rgb;
        reconstruct::convert_planar_into(&planes, params, crop, [r, g, b])?;
        Ok((rgb, size, incomplete))
    }
    /// The metadata of frame `index`, whose frame metadata is `frame`.
    fn camera_metadata(&self, index: u32, frame: Option<&FrameMetadata>) -> CameraMetadata {
        let cc = self.calibration;
        // braw_rs's defaults stand in for settings the frame lacks.
        let settings = frame.map_or_else(
            PipelineSettings::default,
            PipelineSettings::from_frame_metadata,
        );
        // Resolve's as-shot gains: the smallest is the calibration's gain
        // floor, where vkraw normalizes green to 1, a constant exposure
        // factor; unity for cameras that record white-balanced data.
        let gains = braw_rs::color::white_balance_gains(cc, settings.kelvin as f32, settings.tint);
        let mut tags = self.color_tags.clone();
        if let Some(balance) = analog_balance(cc, &settings) {
            tags.insert(50727, balance.to_vec());
        }
        let baseline = baseline_exposure(cc, self.sensor.black, settings.iso);
        let mut metadata = CameraMetadata {
            make: make(&self.meta),
            model: self.camera_type.clone(),
            as_shot_gains: Some(gains),
            tags,
            warnings: self.warnings.clone(),
            pixel_aspect: self.meta.anamorphic().and_then(squeeze),
            exposure_ev: Some(baseline).filter(|ev| ev.is_finite()),
            ..Default::default()
        };
        if frame.is_none() {
            metadata.warnings.push(format!(
                "frame {index} carries no frame metadata; white balance {} K, tint {}, ISO {} assumed",
                settings.kelvin, settings.tint, settings.iso
            ));
        }
        let exif = &mut metadata.exif;
        let mut put = |key: &str, value: String| {
            exif.insert(format!("braw/{key}"), value);
        };
        put("camera-type", self.camera_type.clone());
        put("frame", index.to_string());
        put(
            "fps",
            format!("{}/{}", self.summary.fps.0, self.summary.fps.1),
        );
        put("mode", mode_name(self.mode).into());
        put("chroma-method", demosaic(self.sensor.method(self.mode)));
        put("coded-size", format!("{}x{}", self.coded.0, self.coded.1));
        if let Some([x, y]) = self.meta.crop_origin() {
            put("crop-origin", format!("{x},{y}"));
        }
        if let Some([w, h]) = self.meta.crop_size() {
            put("crop-size", format!("{w}x{h}"));
        }
        let text = [
            ("camera-id", self.meta.camera_id()),
            ("firmware", self.meta.firmware_version()),
            ("clip-number", self.meta.clip_number()),
            ("anamorphic", self.meta.anamorphic()),
            ("date-recorded", self.meta.date_recorded()),
            ("lens-type", self.meta.lens_type()),
            ("viewing-gamma", self.meta.viewing_gamma()),
            ("viewing-gamut", self.meta.viewing_gamut()),
            ("compression-ratio", self.meta.braw_compression_ratio()),
        ];
        for (key, value) in text {
            if let Some(v) = value.filter(|v| !v.is_empty()) {
                put(key, v.to_owned());
            }
        }
        if let Some(g) = self.meta.viewing_bmdgen() {
            put("bmdgen", g.to_string());
        }
        if let Some(g) = self.meta.analog_gain() {
            put("analog-gain", g.to_string());
        }
        put(
            "wb-gains",
            format!("{:.6} {:.6} {:.6}", gains[0], gains[1], gains[2]),
        );
        put("base-iso", cc.base_iso.to_string());
        put("baseline-exposure-ev", format!("{baseline:.4}"));
        if let Some(f) = frame {
            if let Some(v) = f.iso() {
                put("iso", v.to_string());
            }
            if let Some(v) = f.white_balance_kelvin() {
                put("kelvin", v.to_string());
            }
            if let Some(v) = f.white_balance_tint() {
                put("tint", v.to_string());
            }
            if let Some(v) = f.exposure() {
                put("exposure", v.to_string());
            }
            if let Some(v) = f.nd_filter() {
                put("nd", v.to_string());
            }
            let text = [
                ("shutter", f.shutter()),
                ("aperture", f.aperture()),
                ("focal-length", f.focal_length()),
                ("focus-distance", f.focus_distance()),
            ];
            for (key, value) in text {
                if let Some(v) = value.filter(|v| !v.is_empty()) {
                    put(key, v);
                }
            }
        }
        metadata
    }
}
/// Stops from vkraw's normalized values (black 0, the 16-bit top 1) to
/// Resolve's scene-linear scale (18% grey at 0.18) at ISO `iso`, before
/// the exposure setting: `(65535 − black) × linear_scale / 2 × ISO /
/// base ISO`, braw_rs's `Pipeline::scale` over the code range. Recorded
/// and the clip's default exposure, as for ProRes RAW's gain.
fn baseline_exposure(cc: &CameraColor, black: f32, iso: u32) -> f64 {
    let per_code = cc.linear_scale.map_or(1. / 6305.6, |s| f64::from(s) * 0.5);
    (f64::from(WHITE - black) * per_code * f64::from(iso) / f64::from(cc.base_iso.max(1))).log2()
}
/// The camera's maker, as the clip records it.
fn make(meta: &ClipMetadata) -> String {
    meta.manufacturer()
        .filter(|m| !m.is_empty())
        .unwrap_or("Blackmagic Design")
        .to_owned()
}
/// Seconds of exposure from a shutter setting: a fraction of a second such
/// as `1/50`, or a shutter angle such as `180°` at `fps` frames per second.
fn exposure_time(shutter: &str, fps: f64) -> Option<f64> {
    let shutter = shutter.trim();
    let seconds = if let Some(angle) = shutter.strip_suffix('°') {
        angle.trim().parse::<f64>().ok()? / 360. / fps
    } else if let Some((n, d)) = shutter.split_once('/') {
        n.trim().parse::<f64>().ok()? / d.trim().parse::<f64>().ok()?
    } else {
        shutter.parse().ok()?
    };
    (seconds.is_finite() && seconds > 0.).then_some(seconds)
}
/// The f-number of an aperture setting such as `f2.8`, `F7.0`, `f/4` or
/// `2.8`. A T-stop is not an f-number and gives `None`.
fn f_number(aperture: &str) -> Option<f64> {
    let a = aperture.trim();
    let a = a.strip_prefix(['f', 'F']).unwrap_or(a);
    let a = a.strip_prefix('/').unwrap_or(a);
    positive(a.trim().parse().ok()?)
}
/// Millimetres from a focal length such as `18mm` or `40`.
fn focal_length(focal: &str) -> Option<f64> {
    let f = focal.trim();
    positive(f.strip_suffix("mm").unwrap_or(f).trim().parse().ok()?)
}
fn positive(v: f64) -> Option<f64> {
    (v.is_finite() && v > 0.).then_some(v)
}
impl Clip for Braw {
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
        let sample = self.read(index)?;
        // braw_rs does not read the track's display matrix.
        let recorded = Orientation::IDENTITY;
        let orientation = (recorded, request.orient.resolve(recorded));
        let level = match request.samples {
            Samples::Downscaled(l) => self.levels.resolve(l),
            _ => None,
        };
        self.rgb(index, sample, level, &request, orientation, backend, route)
            .map(Decoded::Rgb)
    }
    /// A normalized frame, at full size or at a decoder downscale level.
    fn deferred(
        &self,
        index: u32,
        source: &FrameSource,
        request: DecodeRequest,
        allow: super::Deferral,
    ) -> Result<Option<DeferredFrame>> {
        if !allow.rgb {
            return Ok(None);
        }
        let level = match request.samples {
            Samples::Downscaled(l) => self.levels.resolve(l),
            Samples::Mosaic => None,
        };
        if request.normalize != Normalize::Yes {
            return Ok(None);
        }
        let size = level.map_or(self.size, |(_, size)| size);
        let decode_scale = scale(level.map(|(l, _)| l));
        let sample = self.read(index)?;
        let crop = self.crop_at(index, &sample, decode_scale)?;
        // The probe planned this size from the clip's.
        ensure!(
            (crop.width, crop.height) == (size.width, size.height),
            "frame {index} decodes to {}x{}, not the planned size",
            crop.width,
            crop.height
        );
        let frame_meta = Self::frame_metadata(&sample)?;
        let mut metadata = self.camera_metadata(index, frame_meta.as_ref());
        let params = self.params(
            metadata
                .as_shot_gains
                .context("frame without as-shot white balance gains")?,
            self.analog_gain(frame_meta.as_ref()),
        );
        let coefficients = braw_rs::decoder::decode_coefficients_scaled(&sample, decode_scale)?;
        let mut demosaic = demosaic(params.method);
        // As the host decode at a level says.
        if let Some((l, size)) = level {
            metadata
                .exif
                .insert("decoder-downscale".into(), l.number().to_string());
            demosaic += &format!(
                " at decoder downscale level {} ({}x{})",
                l.number(),
                size.width,
                size.height
            );
        }
        let recorded = Orientation::IDENTITY;
        let applied = request.orient.resolve(recorded);
        let sensor = RgbSensor {
            size,
            stride: size.width,
            crop: Rect::full(size),
            active: Rect::full(size),
            black: params.black,
            white: WHITE,
            clipping: clipping(&params),
            demosaic,
        };
        let (crop_out, active_area) = sensor.geometry(applied)?;
        Ok(Some(DeferredFrame {
            job: DecodeJob::Braw {
                sample: sample.into(),
                coefficients: Arc::new(coefficients),
                scale: decode_scale,
                params,
                crop,
                black: sensor.black,
                white: sensor.white,
            },
            source: source.clone(),
            request,
            size,
            crop: crop_out,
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
    fn shot_info(&self, index: u32) -> Result<ShotInfo> {
        let prefix = read_prefix(&self.file, self.location(index)?)?;
        let frame = Self::frame_metadata(&prefix)?;
        let fps = f64::from(self.summary.fps.0) / f64::from(self.summary.fps.1);
        let text = |value: Option<String>| value.filter(|v| !v.is_empty());
        let frame = frame.as_ref();
        Ok(ShotInfo {
            make: make(&self.meta),
            model: self.camera_type.clone(),
            lens: self
                .meta
                .lens_type()
                .filter(|l| !l.is_empty())
                .map(str::to_owned),
            exposure_time: text(frame.and_then(FrameMetadata::shutter))
                .and_then(|s| exposure_time(&s, fps)),
            f_number: text(frame.and_then(FrameMetadata::aperture)).and_then(|a| f_number(&a)),
            iso: frame.and_then(FrameMetadata::iso),
            focal_length: text(frame.and_then(FrameMetadata::focal_length))
                .and_then(|f| focal_length(&f)),
            exposure_bias: frame
                .and_then(FrameMetadata::exposure)
                .map(f64::from)
                .filter(|e| e.is_finite()),
            captured: self.meta.date_recorded().map(str::to_owned),
            size: Some(self.size),
        })
    }
    fn stored_bytes(&self, index: u32) -> Result<usize> {
        Ok(self.location(index)?.1)
    }
    fn open_files(&self) -> usize {
        1
    }
    fn decode_dng_input(&self, _index: u32) -> Result<crate::dng::DngInput> {
        anyhow::bail!(
            "DNG export does not support Blackmagic RAW clips (stored demosaiced RGB, not Bayer CFA)"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn anamorphic_squeezes_are_pixel_aspect_ratios() {
        for (value, ratio) in [
            ("2x", Some(2.)),
            ("2.0x", Some(2.)),
            (" 1.33x ", Some(1.33)),
            ("1.6X", Some(1.6)),
            ("1.5", Some(1.5)),
            ("1.8 x", Some(1.8)),
            ("2×", Some(2.)),
            ("2:1", Some(2.)),
            ("4:3", Some(4. / 3.)),
            ("", None),
            ("x", None),
            ("none", None),
            ("0x", None),
            ("-2x", None),
            ("1:0", None),
            ("infx", None),
            ("NaN", None),
        ] {
            assert_eq!(squeeze(value), ratio, "{value:?}");
        }
    }
    use crate::color::camera::{WhiteBalance, compile_with_camera};

    #[test]
    fn calibration_temperatures_have_illuminant_codes() {
        assert_eq!(illuminant(2856.).unwrap(), 17.);
        assert_eq!(illuminant(6500.).unwrap(), 21.);
        let error = illuminant(5000.).unwrap_err();
        assert!(error.to_string().contains("5000 K"), "{error}");
    }

    /// For every calibration braw_rs has: the forward matrices map a
    /// neutral to D50, and vkraw's conversion to Blackmagic Wide Gamut at a
    /// temperature between the two illuminants is braw_rs's, to 2e-5: vkraw
    /// reaches the blend temperature through the white's chromaticity.
    #[test]
    fn forward_matrices_reproduce_braw_rs_wide_gamut() {
        let wide = Gamut::builtin("bmdwg5").unwrap();
        let d50 = crate::color::matrix::xyz(D50).unwrap();
        for cc in &braw_rs::camera_color::CAMERAS {
            let tags = color_tags(cc).unwrap();
            for tag in [50964, 50965] {
                let m: Matrix =
                    std::array::from_fn(|i| std::array::from_fn(|j| tags[&tag][3 * i + j]));
                let white = crate::color::matrix::vector(m, [1.; 3]);
                for (a, b) in white.iter().zip(d50) {
                    assert!((a - b).abs() < 1e-12, "{}: {white:?}", cc.camera_type);
                }
            }
            let metadata = CameraMetadata {
                tags,
                ..Default::default()
            };
            let (low, high) = (cc.cct1.min(cc.cct2), cc.cct1.max(cc.cct2));
            for kelvin in [low, (low + high) / 2., high] {
                let wb = WhiteBalance::Temperature {
                    kelvin: kelvin.into(),
                    tint: 0.,
                };
                let ours = compile_with_camera(&metadata, &wb, Some(&wide))
                    .unwrap()
                    .camera_to_output;
                let theirs = braw_rs::color::camera_to_gamut(
                    cc,
                    kelvin,
                    braw_rs::color::Gamut::BlackmagicWide,
                );
                for (a, b) in ours.iter().flatten().zip(theirs.iter().flatten()) {
                    assert!(
                        (a - b).abs() < 2e-5,
                        "{} at {kelvin} K: {ours:?} != {theirs:?}",
                        cc.camera_type
                    );
                }
            }
        }
    }

    /// A camera that records balanced data develops at the recorded
    /// temperature from its unity gains, as braw_rs's matrix does.
    #[test]
    fn balanced_recordings_keep_their_recorded_white() {
        let wide = Gamut::builtin("bmdwg5").unwrap();
        let cc = braw_rs::color::calibration("EVA1", 4).unwrap();
        assert!(cc.unity_wb_gains);
        for kelvin in [3600, 4500, 5200] {
            let settings = PipelineSettings {
                kelvin,
                tint: 4.,
                ..Default::default()
            };
            let mut tags = color_tags(cc).unwrap();
            tags.insert(50727, analog_balance(cc, &settings).unwrap().to_vec());
            let gains = braw_rs::color::white_balance_gains(cc, kelvin as f32, settings.tint);
            assert_eq!(gains, [1.; 3]);
            let metadata = CameraMetadata {
                tags,
                as_shot_gains: Some(gains),
                ..Default::default()
            };
            let ours = compile_with_camera(&metadata, &WhiteBalance::AsShot, Some(&wide))
                .unwrap()
                .camera_to_output;
            let theirs = braw_rs::color::camera_to_gamut(
                cc,
                kelvin as f32,
                braw_rs::color::Gamut::BlackmagicWide,
            );
            for (a, b) in ours.iter().flatten().zip(theirs.iter().flatten()) {
                assert!((a - b).abs() < 1e-6, "{kelvin} K: {ours:?} != {theirs:?}");
            }
        }
        let other = braw_rs::color::calibration("Blackmagic Pocket Cinema Camera 4K", 5).unwrap();
        assert_eq!(analog_balance(other, &PipelineSettings::default()), None);
    }

    #[test]
    fn baseline_exposure_is_braw_rs_scale_over_the_code_range() {
        let cc = braw_rs::color::calibration("Blackmagic Pocket Cinema Camera 4K", 5).unwrap();
        let black = 512.;
        for iso in [400, 1250] {
            let pipeline = braw_rs::color::Pipeline::from_calibration(
                cc,
                f64::from(black),
                5600,
                0.,
                iso,
                0.,
                braw_rs::color::Gamut::BlackmagicWide,
                braw_rs::color::Transfer::Linear,
                false,
            );
            let expected = ((65535. - f64::from(black)) * pipeline.scale).log2();
            assert!((baseline_exposure(cc, black, iso) - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn frame_rates_use_the_most_common_duration() {
        assert_eq!(frame_rate(24000, &[1001; 4]).unwrap(), (24000, 1001));
        assert_eq!(frame_rate(60, &[1, 1, 2, 1]).unwrap(), (60, 1));
        assert_eq!(frame_rate(48, &[2, 2]).unwrap(), (24, 1));
        assert!(frame_rate(24, &[]).is_err());
        assert!(frame_rate(0, &[1]).is_err());
    }

    #[test]
    fn shutters_give_seconds() {
        assert_eq!(exposure_time("1/50", 24.), Some(0.02));
        assert_eq!(exposure_time("180°", 25.), Some(0.02));
        assert_eq!(exposure_time("172.8°", 24.), Some(0.02));
        assert_eq!(exposure_time("", 24.), None);
        assert_eq!(exposure_time("auto", 24.), None);
        assert_eq!(exposure_time("1/0", 24.), None);
    }

    #[test]
    fn apertures_give_f_numbers_but_not_t_stops() {
        assert_eq!(f_number("f2.8"), Some(2.8));
        assert_eq!(f_number("F7.0"), Some(7.));
        assert_eq!(f_number("f/4"), Some(4.));
        assert_eq!(f_number("2.8"), Some(2.8));
        assert_eq!(f_number("T2.9"), None);
        assert_eq!(f_number("*"), None);
        assert_eq!(f_number(""), None);
    }

    #[test]
    fn focal_lengths_give_millimetres() {
        assert_eq!(focal_length("18mm"), Some(18.));
        assert_eq!(focal_length("40"), Some(40.));
        assert_eq!(focal_length(""), None);
    }
}
