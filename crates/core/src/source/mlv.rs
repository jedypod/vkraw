//! Magic Lantern Video clips through `mlvio`: `NAME.MLV` plus split chunks
//! `NAME.M00`..`NAME.M99`, uncompressed or LJ92 Bayer frames.
use super::{Clip, ClipSummary, Format};
use crate::{
    image::{BayerPattern, CfaPattern, OrientOptions, Orientation, Rect, Size},
    raw::{
        BlackPattern, CameraMetadata, Decoded, Normalization, Normalize, Probed, Sensor, ShotInfo,
        White,
    },
};
use anyhow::{Context, Result, ensure};
use mlvio::{Compression, FrameMeta};
use std::{path::Path, sync::Arc};

pub(super) const FORMAT: Format = Format {
    extensions: &["mlv"],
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
    let clip = mlvio::Clip::open(path)?;
    Ok(Arc::new(Mlv::new(clip)?))
}

struct Mlv {
    clip: mlvio::Clip,
    summary: ClipSummary,
    size: Size,
    pattern: CfaPattern,
    active: Rect,
    crop: Rect,
}
impl Mlv {
    fn new(clip: mlvio::Clip) -> Result<Self> {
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
        warnings.extend(clip.warnings().iter().map(|w| format!("{:?}", w.kind)));
        let summary = ClipSummary {
            frames,
            fps: info.fps_rational,
            probed: Probed::mosaic(size),
            warnings,
        };
        Ok(Self {
            clip,
            summary,
            size,
            pattern,
            active,
            crop,
        })
    }
    fn camera_metadata(&self, meta: &FrameMeta) -> CameraMetadata {
        let info = self.clip.info();
        let name = info.camera.name.trim();
        let (make, model) = name.split_once(' ').unwrap_or(("", name));
        let mut metadata = CameraMetadata {
            make: make.into(),
            model: model.into(),
            warnings: self.summary.warnings.clone(),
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
impl Clip for Mlv {
    fn summary(&self) -> &ClipSummary {
        &self.summary
    }
    fn decode(&self, index: u32, normalize: Normalize, orient: OrientOptions) -> Result<Decoded> {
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
                normalize,
                recorded,
                orient.resolve(recorded),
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
}
