//! Conservative estimates of decoded CFA clipping plateaus for reconstruction.
//!
//! Never scale pixels. An ordinary dark/bright scene cannot calibrate sensor
//! saturation: v1 only raises the supplied reference after finding a spatially
//! flat, populated upper cluster with a shoulder and very little higher data.
//! All decisions use linear camera-space CFA, before transfer or white balance.
//! Sources stored demosaiced have their own estimator ([`rgb`]).
use crate::image::{CfaImage, CfaKind, Linear, Rect};
use anyhow::{Result, ensure};
pub mod rgb;

/// Plateau bins from `LOWER` to `UPPER`, after `SHOULDER` bins below `LOWER`:
/// a plateau just above `LOWER` still has its full shoulder.
const PLATEAU_BINS: usize = 2048;
const SHOULDER: usize = 16;
const BINS: usize = SHOULDER + PLATEAU_BINS;
const LOWER: f32 = 1.005;
const UPPER: f32 = 2.;
const SCALE: f32 = PLATEAU_BINS as f32 / (UPPER - LOWER);
const STEP: usize = 8;
const BAND: usize = 4;
const FLAT_RANGE: f32 = 0.003;
const MIN_SUPPORT: u32 = 32;

#[derive(Clone, Copy, Default)]
struct Bin {
    count: u32,
    flat: u32,
    sum: f64,
}
/// Fixed estimator storage, independent of sensor dimensions and thread count.
pub const SCRATCH_BYTES: usize = 4 * BINS * std::mem::size_of::<Bin>();

#[derive(Clone, Copy, Debug)]
pub struct Plateau {
    /// Normalized linear camera-space reference, not a WB-adjusted threshold.
    pub level: f32,
    pub flat_patches: u32,
    pub samples: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Estimate {
    pub levels: [f32; 3],
    /// Sensor-coordinate phase order: (0,0), (1,0), (0,1), (1,1).
    pub phases: [Option<Plateau>; 4],
    pub changed: [bool; 3],
}

impl Estimate {
    pub fn metadata(self) -> Vec<(String, String)> {
        vec![
            ("highlight-clipping".into(), format!("{:?}", self.levels)),
            (
                "highlight-clipping-estimator".into(),
                "spatial-plateau-v1".into(),
            ),
            (
                "highlight-clipping-source".into(),
                self.changed
                    .map(|v| if v { "plateau" } else { "normalization" })
                    .join(" "),
            ),
            (
                "highlight-clipping-phase-evidence".into(),
                format!("{:?}", self.phases),
            ),
        ]
    }
}

/// Find strong upper plateaus without modifying the mosaic. Masked pixels are
/// excluded by `active`, regardless of the requested output crop. Sparse 3x3
/// same-phase patches prevent isolated defects/edges from voting as plateaus.
/// No estimate (including no lower shoulder) means exact per-color fallback.
/// Both greens must independently agree before the shared green is changed.
pub fn estimate(image: &CfaImage<Linear>, active: Rect, fallback: [f32; 3]) -> Result<Estimate> {
    active.validate(image.size())?;
    ensure!(
        image.pattern.kind() == CfaKind::Bayer,
        "clipping estimation needs a Bayer sensor"
    );
    ensure!(
        fallback.iter().all(|v| v.is_finite() && *v > 0.),
        "invalid clipping references"
    );
    let mut result = Estimate {
        levels: fallback,
        phases: [None; 4],
        changed: [false; 3],
    };
    if active.width < 8 || active.height < 8 {
        return Ok(result);
    }
    let mut histogram = vec![Bin::default(); 4 * BINS];
    let mut eligible = [0u32; 4];
    let mut overflow = [0u32; 4];
    let mut below = [0u32; 4];
    let width = image.size().width;
    let samples = image.samples();
    for y0 in (active.y + 2..active.y + active.height - 3).step_by(STEP) {
        for x0 in (active.x + 2..active.x + active.width - 3).step_by(STEP) {
            for dy in 0..2 {
                for dx in 0..2 {
                    let (x, y) = (x0 + dx, y0 + dy);
                    let phase = (y & 1) * 2 + (x & 1);
                    let reference = fallback[image.pattern.channel(x, y)];
                    let value = samples[y * width + x];
                    if !value.is_finite() {
                        continue;
                    }
                    let ratio = value / reference;
                    if ratio < LOWER {
                        below[phase] += 1;
                        // Shoulder only: no plateau is searched below LOWER.
                        let under = ((LOWER - ratio) * SCALE).ceil() as usize;
                        if under <= SHOULDER {
                            histogram[phase * BINS + SHOULDER - under].count += 1;
                        }
                        continue;
                    }
                    eligible[phase] += 1;
                    if ratio >= UPPER {
                        overflow[phase] += 1;
                        continue;
                    }
                    let index = SHOULDER + ((ratio - LOWER) * SCALE) as usize;
                    let bin = &mut histogram[phase * BINS + index.min(BINS - 1)];
                    bin.count += 1;
                    let mut min = value;
                    let mut max = value;
                    let mut finite = true;
                    for yy in [y - 2, y, y + 2] {
                        for xx in [x - 2, x, x + 2] {
                            let v = samples[yy * width + xx];
                            finite &= v.is_finite();
                            min = min.min(v);
                            max = max.max(v);
                        }
                    }
                    if finite && max - min <= FLAT_RANGE * reference {
                        bin.flat += 1;
                        bin.sum += value as f64;
                    }
                }
            }
        }
    }
    for phase in 0..4 {
        // A completely uniform frame supplies no evidence of a clipping knee.
        if below[phase] < MIN_SUPPORT || eligible[phase] < 2 * MIN_SUPPORT {
            continue;
        }
        result.phases[phase] = plateau(
            &histogram[phase * BINS..(phase + 1) * BINS],
            eligible[phase],
            overflow[phase],
        );
    }
    let mut greens = [None; 2];
    let mut green = 0;
    for phase in 0..4 {
        let c = image.pattern.channel(phase % 2, phase / 2);
        if c == 1 {
            greens[green] = result.phases[phase];
            green += 1;
        } else if let Some(p) = result.phases[phase] {
            result.levels[c] = p.level;
            result.changed[c] = true;
        }
    }
    if let [Some(a), Some(b)] = greens
        && (a.level - b.level).abs() <= 0.005 * a.level.min(b.level)
    {
        result.levels[1] = a.level.min(b.level);
        result.changed[1] = true;
    }
    Ok(result)
}

fn plateau(histogram: &[Bin], eligible: u32, overflow: u32) -> Option<Plateau> {
    // Sliding window avoids a phase-dependent decision at histogram bin edges.
    let first = SHOULDER + BAND;
    let mut count: u32 = histogram[SHOULDER..=first + BAND]
        .iter()
        .map(|b| b.flat)
        .sum();
    let (mut best, mut center) = (count, first);
    for i in first + 1..BINS - BAND {
        count += histogram[i + BAND].flat;
        count -= histogram[i - BAND - 1].flat;
        if count > best {
            (best, center) = (count, i);
        }
    }
    let lo = center - BAND;
    let hi = center + BAND + 1;
    let band = &histogram[lo..hi];
    let total: u32 = band.iter().map(|b| b.count).sum();
    // Lossy reconstruction can overshoot a real plateau. Permit a nearby,
    // spatially incoherent tail, never a second supported plateau or a large
    // population of substantially brighter scene samples.
    let tail_end = (hi + 64).min(BINS);
    let near: u32 = histogram[hi..tail_end].iter().map(|b| b.count).sum();
    let above: u32 = histogram[tail_end..].iter().map(|b| b.count).sum::<u32>() + overflow;
    let flat_above: u32 = histogram[hi..].iter().map(|b| b.flat).sum();
    let shoulder: u32 = histogram[lo - SHOULDER..lo].iter().map(|b| b.count).sum();
    if best < MIN_SUPPORT
        || total < 2 * MIN_SUPPORT
        || best < total / 2
        || total < eligible / 50
        || above > total / 50
        || near > total / 4
        || flat_above > best / 50
        || shoulder < 4
        || total < 4 * shoulder
    {
        return None;
    }
    let sum: f64 = band.iter().map(|b| b.sum).sum();
    Some(Plateau {
        level: (sum / best as f64) as f32,
        flat_patches: best,
        samples: total,
    })
}
