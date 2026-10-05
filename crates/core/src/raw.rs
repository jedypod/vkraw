//! rawler adapter. No white balance, clipping, or implicit exposure scaling.
use crate::image::{BayerImage, BayerPattern, Linear, Orientation, Plane, Rect, Size};
use anyhow::{Context, Result, bail, ensure};
use rawler::{
    RawImageData,
    decoders::{RawDecodeParams, WellKnownIFD},
    formats::tiff::Value,
    rawimage::RawPhotometricInterpretation,
    rawsource::RawSource,
};
use std::{collections::BTreeMap, path::Path};

#[derive(Debug, Clone, Default)]
pub struct CameraMetadata {
    pub make: String,
    pub model: String,
    pub as_shot_gains: Option<[f64; 3]>,
    /// Numeric DNG tags retained in f64, independent of decoder ownership.
    pub tags: BTreeMap<u16, Vec<f64>>,
    pub camera_signature: String,
    pub profile_signature: String,
}
pub struct RawFrame {
    pub mosaic: BayerImage<Linear>,
    pub crop: Rect,
    pub orientation: Orientation,
    pub clipping: [f32; 3],
    pub metadata: CameraMetadata,
}
/// Probe dimensions without asking rawler to decode a dummy frame (DNG's dummy
/// path still decodes). Non-TIFF layouts remain unknown and are admitted alone.
pub fn probe(path: &Path) -> Result<Option<Size>> {
    let source = RawSource::new(path)?;
    let decoder = rawler::get_decoder(&source)?;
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
fn numbers(v: &Value) -> Option<Vec<f64>> {
    Some(match v {
        Value::Rational(v) => v.iter().map(|r| r.n as f64 / r.d as f64).collect(),
        Value::SRational(v) => v.iter().map(|r| r.n as f64 / r.d as f64).collect(),
        Value::Double(v) => v.clone(),
        Value::Float(v) => v.iter().map(|&v| v as f64).collect(),
        Value::Short(v) => v.iter().map(|&v| v as f64).collect(),
        Value::Long(v) => v.iter().map(|&v| v as f64).collect(),
        Value::Byte(v) => v.iter().map(|&v| v as f64).collect(),
        _ => return None,
    })
}
const TAGS: &[u16] = &[
    50715, 50716, 50721, 50722, 50723, 50724, 50727, 50728, 50729, 50778, 50779, 50964, 50965,
];
pub fn load(path: &Path) -> Result<RawFrame> {
    let source = RawSource::new(path).with_context(|| format!("open {}", path.display()))?;
    let decoder = rawler::get_decoder(&source)?;
    let raw = decoder.raw_image(&source, &RawDecodeParams::default(), false)?;
    ensure!(
        raw.cpp == 1 && raw.fuji_rotation_width.is_none(),
        "unsupported multichannel or rotated sensor"
    );
    let RawPhotometricInterpretation::Cfa(config) = &raw.photometric else {
        bail!("only RGB Bayer sensors are supported");
    };
    ensure!(
        config.cfa.width == 2 && config.cfa.height == 2 && config.cfa.is_rgb(),
        "unsupported CFA: {}",
        config.cfa.name
    );
    let pattern = BayerPattern::ALL
        .into_iter()
        .find(|p| (0..2).all(|y| (0..2).all(|x| p.channel(x, y) == config.cfa.color_at(y, x))))
        .context("invalid RGB Bayer pattern")?;
    let size = Size::new(raw.width, raw.height)?;
    let rect = |r: rawler::imgop::Rect| Rect {
        x: r.p.x,
        y: r.p.y,
        width: r.d.w,
        height: r.d.h,
    };
    let active = raw.active_area.map(rect).unwrap_or(Rect::full(size));
    active.validate(size)?;
    let crop = raw.crop_area.map(rect).unwrap_or(active);
    crop.validate(size)?;
    ensure!(
        crop.x >= active.x
            && crop.y >= active.y
            && crop.x + crop.width <= active.x + active.width
            && crop.y + crop.height <= active.y + active.height,
        "camera crop is outside active area"
    );
    let wb = raw.wb_coeffs;
    let mut metadata = CameraMetadata {
        make: raw.clean_make.clone(),
        model: raw.clean_model.clone(),
        as_shot_gains: None,
        ..Default::default()
    };
    if wb[..3].iter().all(|v| v.is_finite() && *v > 0.) {
        metadata.as_shot_gains =
            Some([wb[0] as f64 / wb[1] as f64, 1., wb[2] as f64 / wb[1] as f64]);
    }
    for kind in [WellKnownIFD::Root, WellKnownIFD::Raw] {
        if let Some(ifd) = decoder.ifd(kind)? {
            for &tag in TAGS {
                if let Some(entry) = ifd.get_entry(tag)
                    && let Some(n) = numbers(&entry.value)
                {
                    metadata.tags.insert(tag, n);
                }
            }
            for (tag, signature) in [
                (50931, &mut metadata.camera_signature),
                (50932, &mut metadata.profile_signature),
            ] {
                if let Some(entry) = ifd.get_entry(tag as u16)
                    && let Value::Ascii(s) = &entry.value
                {
                    *signature = s.first().cloned().unwrap_or_default();
                }
            }
        }
    }
    if !metadata.tags.contains_key(&50721) {
        let mut matrices: Vec<_> = raw.color_matrix.iter().collect();
        matrices.sort_by_key(|(i, _)| u16::from(**i));
        for (index, (illuminant, matrix)) in matrices
            .into_iter()
            .filter(|(_, m)| m.len() == 9)
            .take(2)
            .enumerate()
        {
            metadata.tags.insert(
                50721 + index as u16,
                matrix.iter().map(|&v| v as f64).collect(),
            );
            metadata
                .tags
                .insert(50778 + index as u16, vec![u16::from(*illuminant) as f64]);
        }
    }
    let black = &raw.blacklevel;
    ensure!(
        black.cpp == 1
            && black.width > 0
            && black.height > 0
            && black.levels.len() == black.width * black.height,
        "invalid black-level pattern"
    );
    ensure!(
        [1, 3, 4].contains(&raw.whitelevel.0.len()),
        "unsupported white-level count"
    );
    let white = |x: usize, y: usize| match raw.whitelevel.0.len() {
        1 => raw.whitelevel.0[0],
        3 => raw.whitelevel.0[pattern.channel(x, y)],
        _ => raw.whitelevel.0[(y % 2) * 2 + x % 2],
    } as f32;
    let delta = |tag, length| -> Result<Option<&Vec<f64>>> {
        if let Some(v) = metadata.tags.get(&tag) {
            ensure!(v.len() == length, "invalid black-level delta dimensions");
            ensure!(v.iter().all(|x| x.is_finite()), "invalid black-level delta");
            Ok(Some(v))
        } else {
            Ok(None)
        }
    };
    let dh = delta(50715, active.width)?;
    let dv = delta(50716, active.height)?;
    let black_at = |x: usize, y: usize| {
        // DNG repeat pattern is anchored at the active-area origin.
        let bx = (x + black.width - active.x % black.width) % black.width;
        let by = (y + black.height - active.y % black.height) % black.height;
        let mut b = black.levels[by * black.width + bx].as_f32();
        if x >= active.x && x < active.x + active.width {
            b += dh.map_or(0., |v| v[x - active.x] as f32);
        }
        if y >= active.y && y < active.y + active.height {
            b += dv.map_or(0., |v| v[y - active.y] as f32);
        }
        b
    };
    let length = match &raw.data {
        RawImageData::Integer(v) => v.len(),
        RawImageData::Float(v) => v.len(),
    };
    ensure!(length == size.pixels(), "decoded sample count mismatch");
    // Validate before allocating. rawler already applies DNG LinearizationTable.
    let mut max_black = f32::NEG_INFINITY;
    for y in active.y..active.y + active.height {
        for x in active.x..active.x + active.width {
            ensure!(
                white(x, y) > black_at(x, y),
                "white level is not above black level"
            );
            max_black = max_black.max(black_at(x, y));
        }
    }
    // DNG chapter 5 uses the maximum computed black level of the sample
    // plane. A single scalar preserves camera-channel ratios. For cameras
    // exposing differing white levels, use the highest as the scale reference
    // and retain the actual minimum clipping point separately for each color.
    let scale = raw.whitelevel.0.iter().copied().max().unwrap() as f32 - max_black;
    ensure!(
        scale.is_finite() && scale > 0.,
        "invalid normalization scale"
    );
    let mut clipping = [f32::INFINITY; 3];
    for y in active.y..active.y + active.height {
        for x in active.x..active.x + active.width {
            let c = pattern.channel(x, y);
            clipping[c] = clipping[c].min((white(x, y) - black_at(x, y)) / scale);
        }
    }
    let plane = Plane::from_fn(size, |x, y| {
        let sample = match &raw.data {
            RawImageData::Integer(v) => v[y * size.width + x] as f32,
            RawImageData::Float(v) => v[y * size.width + x],
        };
        let black = black_at(x, y);
        normalize_sample(sample, black, scale)
    });
    let mut orientation = raw.orientation.to_u16();
    if (orientation == 0 || orientation == 1)
        && let Ok(m) = decoder.raw_metadata(&source, &RawDecodeParams::default())
    {
        orientation = m.exif.orientation.unwrap_or(orientation);
    }
    ensure!(orientation <= 8, "invalid camera orientation");
    Ok(RawFrame {
        mosaic: BayerImage::new(plane, pattern)?,
        crop,
        orientation: Orientation(if orientation == 0 {
            1
        } else {
            orientation as u8
        }),
        clipping,
        metadata,
    })
}
fn normalize_sample(sample: f32, black: f32, scale: f32) -> f32 {
    (sample - black) / scale
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn normalization_retains_sign_headroom_and_channel_ratios() {
        assert_eq!(normalize_sample(9., 10., 100.), -0.01);
        assert_eq!(normalize_sample(210., 10., 100.), 2.);
        assert_eq!(normalize_sample(60., 10., 100.), 0.5);
        assert_eq!(normalize_sample(61., 11., 100.), 0.5);
    }
}
