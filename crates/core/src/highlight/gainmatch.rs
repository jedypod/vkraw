//! GainMatch, the accepted GainMatchCFA Nuke prototype.
//!
//! White balance turns a clipped neutral into the gain colour: the channel with
//! the largest gain (the lead) overshoots. Measure how far a photosite has moved
//! toward that cast, as the lead's overshoot over a reference channel divided by
//! their gain gap, and lift every channel toward the lead gain by that ratio.
//! A mask restricts the repair to bright, near-neutral photosites.
//!
//! Runs pointwise on linear Bayer or X-Trans data before demosaicing, so the
//! demosaicer never interpolates across inconsistent clipped channels. Missing
//! colours at a photosite are the mean of that colour's sites in its 3x3
//! window. Every X-Trans 3x3 window holds all three colours (a green sees two
//! red and two blue, red and blue see five green and three of the other), so
//! the window means need no layout tables.
use super::HighlightReconstruction;
use crate::{
    backend::ComputeBackend,
    image::{CfaImage, CfaKind, Linear, Plane, Rect, RgbImage},
};
use anyhow::{Result, ensure};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Unbalanced max(RGB), relative to clipping, where the mask starts; it
    /// reaches full strength at the clipping reference.
    pub luminance_threshold: f32,
    /// min/max(RGB) where the mask reaches full strength; lower values accept
    /// more saturated photosites.
    pub chrominance_threshold: f32,
}
impl Settings {
    pub const DEFAULT: Self = Self {
        luminance_threshold: 0.4,
        chrominance_threshold: 0.4,
    };
    pub fn validate(self) -> Result<()> {
        for (name, value) in [
            ("luminance", self.luminance_threshold),
            ("chrominance", self.chrominance_threshold),
        ] {
            ensure!(
                value.is_finite() && (0. ..=1.).contains(&value),
                "gainmatch {name} threshold must be finite and in [0, 1]"
            );
        }
        Ok(())
    }
}
impl Default for Settings {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GainMatch {
    pub settings: Settings,
}
pub static GAINMATCH: GainMatch = GainMatch {
    settings: Settings::DEFAULT,
};

static SETTINGS: [crate::backend::Setting; 2] = {
    use crate::backend::{Setting, SettingKind};
    const UNIT: SettingKind = SettingKind::Float {
        min: 0.,
        max: 1.,
        min_exclusive: false,
        log: false,
    };
    [
        Setting {
            id: "luminance-threshold",
            label: "Luminance threshold",
            help: "Unbalanced max(RGB), relative to clipping, where the repair mask starts; it reaches full strength at the clip.",
            kind: UNIT,
            default: 0.4,
            unit: "",
            slider: Some((0., 1.)),
        },
        Setting {
            id: "chrominance-threshold",
            label: "Chrominance threshold",
            help: "min/max(RGB) where the mask reaches full strength; lower values also repair more saturated photosites.",
            kind: UNIT,
            default: 0.4,
            unit: "",
            slider: Some((0., 1.)),
        },
    ]
};
impl HighlightReconstruction for GainMatch {
    fn name(&self) -> &'static str {
        "gainmatch"
    }
    /// The repair reads photosites at their clip level.
    fn cfa_clip_fraction(&self) -> Option<f32> {
        Some(1.)
    }
    fn label(&self) -> &'static str {
        "GainMatch"
    }
    fn description(&self) -> &'static str {
        "Removes the white-balance color cast of clipped near-neutral photosites, before demosaicing or on sources stored demosaiced."
    }
    fn settings(&self) -> &'static [crate::backend::Setting] {
        &SETTINGS
    }
    fn setting_values(&self) -> Vec<f64> {
        vec![
            crate::backend::widen(self.settings.luminance_threshold),
            crate::backend::widen(self.settings.chrominance_threshold),
        ]
    }
    fn configure(&self, values: &[f64]) -> Result<super::Method> {
        crate::backend::check_settings(&SETTINGS, values)?;
        let settings = Settings {
            luminance_threshold: values[0] as f32,
            chrominance_threshold: values[1] as f32,
        };
        settings.validate()?;
        Ok(std::sync::Arc::new(GainMatch { settings }))
    }
    fn scratch_bytes_per_pixel(&self) -> usize {
        // One f32 output mosaic; every estimate reads the original input.
        4
    }
    fn supports(&self, _: CfaKind) -> bool {
        true
    }
    fn metadata(&self) -> Vec<(String, String)> {
        vec![
            (
                "highlight-luminance-threshold".into(),
                self.settings.luminance_threshold.to_string(),
            ),
            (
                "highlight-chrominance-threshold".into(),
                self.settings.chrominance_threshold.to_string(),
            ),
        ]
    }
    /// Works per photosite, so the active area does not matter.
    fn apply_cfa(
        &self,
        image: &mut CfaImage<Linear>,
        _: Rect,
        clipping: [f32; 3],
        gains: [f32; 3],
        _: &dyn ComputeBackend,
    ) -> Result<Option<Vec<(String, String)>>> {
        self.repair(image, clipping, gains)?;
        Ok(Some(Vec::new()))
    }
    /// Works per pixel, in place. The cast is the clip color's, so a frame
    /// with an unclipped channel is left as recorded.
    fn apply_rgb(
        &self,
        image: &mut RgbImage<Linear>,
        _: Rect,
        clipping: [Option<f32>; 3],
        gains: [f32; 3],
        _: &dyn ComputeBackend,
    ) -> Result<Option<Vec<(String, String)>>> {
        if let [Some(r), Some(g), Some(b)] = clipping {
            self.repair_rgb(image, [r, g, b], gains)?;
        }
        Ok(Some(Vec::new()))
    }
}
impl GainMatch {
    fn repair(
        &self,
        image: &mut CfaImage<Linear>,
        clipping: [f32; 3],
        gains: [f32; 3],
    ) -> Result<()> {
        self.settings.validate()?;
        let bayer = image.pattern.kind() == CfaKind::Bayer;
        let model = Model::new(clipping, gains, self.settings)?;
        let size = image.size();
        let (w, h) = (size.width, size.height);
        let samples = image.samples();
        let mut output = vec![0.; size.pixels()];
        output
            .par_chunks_mut(w)
            .enumerate()
            .try_for_each(|(y, row)| -> Result<()> {
                for (x, out) in row.iter_mut().enumerate() {
                    // X-Trans windows take the general window means.
                    let interior = bayer && x > 0 && y > 0 && x + 1 < w && y + 1 < h;
                    let repaired = if interior {
                        model.interior(image, samples, x, y)
                    } else {
                        model.border(image, x, y)
                    };
                    *out = repaired.unwrap_or(samples[y * w + x]);
                    ensure!(out.is_finite(), "gainmatch produced a nonfinite sample");
                }
                Ok(())
            })?;
        image.plane = Plane::new(size, output)?;
        Ok(())
    }
    fn repair_rgb(
        &self,
        image: &mut RgbImage<Linear>,
        clipping: [f32; 3],
        gains: [f32; 3],
    ) -> Result<()> {
        self.settings.validate()?;
        let model = Model::new(clipping, gains, self.settings)?;
        let [r, g, b] = &mut image.planes;
        r.data_mut()
            .par_chunks_mut(4096)
            .zip(g.data_mut().par_chunks_mut(4096))
            .zip(b.data_mut().par_chunks_mut(4096))
            .try_for_each(|((r, g), b)| -> Result<()> {
                for i in 0..r.len() {
                    let raw = [r[i], g[i], b[i]];
                    if let Some(out) = model.finish(std::array::from_fn(|c| raw[c] / clipping[c])) {
                        ensure!(
                            out.iter().all(|v| v.is_finite()),
                            "gainmatch produced a nonfinite sample"
                        );
                        [r[i], g[i], b[i]] = out;
                    }
                }
                Ok(())
            })
    }
}

/// Per-frame constants, in sensor values normalized by each channel's clipping
/// reference. White balancing a normalized sample multiplies it by `gain`.
#[derive(Clone, Copy, Debug)]
struct Model {
    clipping: [f32; 3],
    /// Selected WB gains, to return repaired samples to camera space.
    wb: [f32; 3],
    /// Effective gains: clipping * WB gains.
    gain: [f32; 3],
    lead: usize,
    reference: usize,
    /// Lead gain minus reference gain, at least zero.
    gap: f32,
    /// Added per unit of overshoot ratio. The lead channel is pulled down to
    /// the reference, then restored by the same amount.
    lift: [f32; 3],
    settings: Settings,
}
impl Model {
    fn new(clipping: [f32; 3], wb: [f32; 3], settings: Settings) -> Result<Self> {
        ensure!(
            clipping
                .into_iter()
                .chain(wb)
                .all(|v| v.is_finite() && v > 0.),
            "invalid gainmatch sensor clipping levels or white-balance gains"
        );
        let gain: [f32; 3] = std::array::from_fn(|c| clipping[c] * wb[c]);
        ensure!(
            gain.into_iter().all(|v| v.is_finite() && v > 0.),
            "invalid gainmatch white-balanced clipping levels"
        );
        // Ties prefer red, then green.
        let lead = if gain[0] >= gain[1] && gain[0] >= gain[2] {
            0
        } else if gain[1] >= gain[2] {
            1
        } else {
            2
        };
        let reference = if lead == 0 { 1 } else { 0 };
        let target = gain[lead];
        let gap = target - gain[reference];
        let lift = std::array::from_fn(|c| target - gain[c] + if c == lead { gap } else { 0. });
        Ok(Self {
            clipping,
            wb,
            gain,
            lead,
            reference,
            gap,
            lift,
            settings,
        })
    }
    /// Interior photosite: the full 3x3 window has a fixed layout, so each
    /// missing colour is a cross, diagonal, horizontal or vertical mean.
    fn interior(&self, image: &CfaImage<Linear>, d: &[f32], x: usize, y: usize) -> Option<f32> {
        let w = image.size().width;
        let i = y * w + x;
        let (left, right, up, down) = (d[i - 1], d[i + 1], d[i - w], d[i + w]);
        let own = image.pattern.channel(x, y);
        let mut raw = [0f32; 3];
        raw[own] = d[i];
        if own == 1 {
            raw[image.pattern.channel(x + 1, y)] = 0.5 * (left + right);
            raw[image.pattern.channel(x, y + 1)] = 0.5 * (up + down);
        } else {
            raw[1] = 0.25 * (left + right + up + down);
            raw[2 - own] = 0.25 * (d[i - w - 1] + d[i - w + 1] + d[i + w - 1] + d[i + w + 1]);
        }
        self.finish(std::array::from_fn(|c| raw[c] / self.clipping[c]))
            .map(|out| out[own])
    }
    /// Border or X-Trans photosite: means over the in-bounds part of the 3x3
    /// window.
    fn border(&self, image: &CfaImage<Linear>, x: usize, y: usize) -> Option<f32> {
        let size = image.size();
        let own = image.pattern.channel(x, y);
        let mut sums = [0f32; 3];
        let mut counts = [0u32; 3];
        for ny in y.saturating_sub(1)..(y + 2).min(size.height) {
            for nx in x.saturating_sub(1)..(x + 2).min(size.width) {
                let c = image.pattern.channel(nx, ny);
                sums[c] += image.plane.get(nx, ny);
                counts[c] += 1;
            }
        }
        // Every Bayer window holds all colours, and every full X-Trans one;
        // an X-Trans edge window can lack one (a corner green block), so that
        // photosite keeps its recorded value.
        if counts.contains(&0) {
            return None;
        }
        let mut raw: [f32; 3] =
            std::array::from_fn(|c| sums[c] / counts[c] as f32 / self.clipping[c]);
        raw[own] = image.plane.get(x, y) / self.clipping[own];
        self.finish(raw).map(|out| out[own])
    }
    /// Repaired camera-space RGB from normalized RGB, or None to keep the
    /// original exactly.
    fn finish(&self, raw: [f32; 3]) -> Option<[f32; 3]> {
        let weight = self.mask(raw);
        if weight <= 0. {
            return None;
        }
        let repaired = self.repair(raw);
        Some(std::array::from_fn(|c| {
            let balanced = raw[c] * self.gain[c];
            (balanced + (repaired[c] - balanced) * weight) / self.wb[c]
        }))
    }
    /// White-balanced RGB with the gain cast removed, before masking.
    fn repair(&self, raw: [f32; 3]) -> [f32; 3] {
        let wb: [f32; 3] = std::array::from_fn(|c| raw[c] * self.gain[c]);
        let overshoot = (wb[self.lead] - wb[self.reference]).max(0.);
        // Equal lead/reference gains cannot define a ratio.
        let ratio = if self.gap == 0. {
            0.
        } else {
            overshoot / self.gap
        };
        std::array::from_fn(|c| {
            let pulled = if c == self.lead { overshoot } else { 0. };
            (wb[c] - pulled + ratio * self.lift[c]).max(0.)
        })
    }
    /// Bright and near-neutral before white balance.
    fn mask(&self, raw: [f32; 3]) -> f32 {
        let lo = raw[0].min(raw[1]).min(raw[2]);
        let hi = raw[0].max(raw[1]).max(raw[2]);
        if lo <= 0. {
            return 0.;
        }
        let luminance = smoothstep(self.settings.luminance_threshold, 1., hi);
        let neutrality = lo / hi;
        let chrominance = smoothstep(0., self.settings.chrominance_threshold, neutrality);
        (lo * luminance * chrominance).clamp(0., 1.)
    }
}

/// GLSL smoothstep; equal edges give a hard step at `edge1`.
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1. } else { 0. };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{BayerPattern, CfaPattern, Size, XTransPattern};

    const FUJI: &str = "GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG";

    /// Every Bayer layout and the X-Trans tile seen from each of its phases.
    fn patterns() -> Vec<CfaPattern> {
        let tile = XTransPattern::from_name(FUJI).unwrap();
        BayerPattern::ALL
            .into_iter()
            .map(CfaPattern::from)
            .chain((0..36).map(|i| tile.shifted(i % 6, i / 6).into()))
            .collect()
    }

    /// Independent transcription of the pointwise Nuke kernel (GainMatch.cpp),
    /// on unbalanced RGB normalized to sensor white.
    fn kernel(rgb: [f32; 3], gains: [f32; 3], settings: Settings) -> [f32; 3] {
        let [r, g, b] = gains;
        let red = r >= g && r >= b;
        let green = !red && g >= b;
        let lead_mask = if red {
            [1., 0., 0.]
        } else if green {
            [0., 1., 0.]
        } else {
            [0., 0., 1.]
        };
        let ref_mask = if red { [0., 1., 0.] } else { [1., 0., 0.] };
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let target = r.max(g).max(b);
        let gap = target - dot(gains, ref_mask);
        let lift: [f32; 3] = std::array::from_fn(|c| target - gains[c] + gap * lead_mask[c]);
        let wb: [f32; 3] = std::array::from_fn(|c| rgb[c] * gains[c]);
        let overshoot = (dot(wb, lead_mask) - dot(wb, ref_mask)).max(0.);
        let ratio = if gap == 0. { 0. } else { overshoot / gap };
        let repaired: [f32; 3] =
            std::array::from_fn(|c| (wb[c] - overshoot * lead_mask[c] + ratio * lift[c]).max(0.));
        let lo = rgb[0].min(rgb[1]).min(rgb[2]);
        let hi = rgb[0].max(rgb[1]).max(rgb[2]);
        let lum = smoothstep(settings.luminance_threshold, 1., hi);
        let neutrality = 1. - if hi == 0. { 0. } else { (hi - lo) / hi };
        let chroma = smoothstep(0., settings.chrominance_threshold, neutrality);
        let mix = (lo * chroma * lum).clamp(0., 1.);
        std::array::from_fn(|c| wb[c] + (repaired[c] - wb[c]) * mix)
    }

    /// Whether the in-bounds 3x3 window at (x, y) holds every colour.
    fn complete(pattern: CfaPattern, size: Size, x: usize, y: usize) -> bool {
        let mut seen = [false; 3];
        for ny in y.saturating_sub(1)..(y + 2).min(size.height) {
            for nx in x.saturating_sub(1)..(x + 2).min(size.width) {
                seen[pattern.channel(nx, ny)] = true;
            }
        }
        seen == [true; 3]
    }

    fn mosaic(size: Size, pattern: impl Into<CfaPattern>, rgb: [f32; 3]) -> CfaImage<Linear> {
        let pattern = pattern.into();
        CfaImage::new(
            Plane::from_fn(size, |x, y| rgb[pattern.channel(x, y)]),
            pattern,
        )
        .unwrap()
    }

    #[test]
    fn uniform_colour_matches_the_pointwise_kernel() {
        let size = Size::new(9, 7).unwrap();
        let colours = [
            [1., 1., 1.],
            [1., 0.9, 0.95],
            [0.99, 0.8, 0.9],
            [0.6, 0.5, 0.55],
            [1.2, 1.1, 1.3],
            [0.2, 0.3, 0.25],
            [0.95, 0.42, 0.7],
            [1.05, 0.3, 0.98],
        ];
        let mut repaired = 0;
        for gains in [
            [1.97, 1., 1.62],
            [1., 2., 1.5],
            [1.1, 1., 2.4],
            [1., 1., 1.],
            [2., 2., 1.],
        ] {
            for clipping in [[1.; 3], [1.1, 0.95, 1.02]] {
                let effective: [f32; 3] = std::array::from_fn(|c| gains[c] * clipping[c]);
                for normalized in colours {
                    let expected = kernel(normalized, effective, Settings::DEFAULT);
                    let camera: [f32; 3] = std::array::from_fn(|c| normalized[c] * clipping[c]);
                    for pattern in patterns() {
                        let mut image = mosaic(size, pattern, camera);
                        let original = image.samples().to_vec();
                        GAINMATCH.repair(&mut image, clipping, gains).unwrap();
                        for y in 0..size.height {
                            for x in 0..size.width {
                                let c = pattern.channel(x, y);
                                let i = y * size.width + x;
                                if !complete(pattern, size, x, y) {
                                    assert_eq!(image.samples()[i].to_bits(), original[i].to_bits());
                                    continue;
                                }
                                let actual = image.samples()[i] * gains[c];
                                let tolerance = 2e-6 * expected[c].abs().max(1.);
                                assert!(
                                    (actual - expected[c]).abs() <= tolerance,
                                    "{pattern:?} {gains:?} {clipping:?} {normalized:?} ({x},{y}): {actual} vs {}",
                                    expected[c]
                                );
                                repaired += usize::from(image.samples()[i] != original[i]);
                            }
                        }
                    }
                }
            }
        }
        assert!(repaired > 0);
    }

    #[test]
    fn untouched_samples_stay_bit_identical() {
        let size = Size::new(8, 6).unwrap();
        // Dark, signed, saturated-colour and below-threshold samples.
        for rgb in [
            [0.3, 0.35, 0.32],
            [-0.1, 0.5, 0.2],
            [0., 0., 0.],
            [-0.0, 1., 1.],
            [1., 0., 0.5],
        ] {
            for pattern in patterns() {
                let mut image = mosaic(size, pattern, rgb);
                let original = image.samples().to_vec();
                GAINMATCH
                    .repair(&mut image, [1.; 3], [1.97, 1., 1.62])
                    .unwrap();
                let same = image
                    .samples()
                    .iter()
                    .zip(&original)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{rgb:?} {pattern:?}");
            }
        }
    }

    #[test]
    fn clipped_neutral_balances_to_the_lead_gain() {
        let size = Size::new(6, 6).unwrap();
        let gains = [1.97, 1., 1.62];
        for pattern in patterns() {
            let mut image = mosaic(size, pattern, [1.; 3]);
            GAINMATCH.repair(&mut image, [1.; 3], gains).unwrap();
            for y in 0..size.height {
                for x in 0..size.width {
                    if !complete(pattern, size, x, y) {
                        continue;
                    }
                    let c = pattern.channel(x, y);
                    let balanced = image.samples()[y * size.width + x] * gains[c];
                    assert!((balanced - 1.97).abs() <= 1e-6, "{pattern:?} {balanced}");
                }
            }
        }
    }

    #[test]
    fn xtrans_edge_windows_without_a_colour_keep_their_sample() {
        let size = Size::new(12, 12).unwrap();
        let mut incomplete = 0;
        for pattern in patterns() {
            for y in 0..size.height {
                for x in 0..size.width {
                    let interior = x > 0 && y > 0 && x + 1 < size.width && y + 1 < size.height;
                    // Full windows always hold every colour.
                    assert!(!interior || complete(pattern, size, x, y), "{pattern:?}");
                    incomplete += usize::from(!complete(pattern, size, x, y));
                }
            }
        }
        // A green 2x2 block in a frame corner.
        assert!(incomplete > 0);
    }

    #[test]
    fn interior_stencil_matches_window_means() {
        let size = Size::new(12, 10).unwrap();
        for pattern in BayerPattern::ALL {
            let image = CfaImage::new(
                Plane::from_fn(size, |x, y| 0.5 + 0.06 * ((x * 7 + y * 3) % 11) as f32),
                pattern,
            )
            .unwrap();
            let model = Model::new([1., 0.97, 1.03], [1.97, 1., 1.62], Settings::DEFAULT).unwrap();
            let mut repaired = 0;
            for y in 1..size.height - 1 {
                for x in 1..size.width - 1 {
                    let fast = model.interior(&image, image.samples(), x, y);
                    let window = model.border(&image, x, y);
                    match (fast, window) {
                        (Some(a), Some(b)) => {
                            assert!((a - b).abs() <= 1e-6 * b.abs().max(1.), "{a} {b}");
                            repaired += 1;
                        }
                        (a, b) => assert_eq!(a, b),
                    }
                }
            }
            assert!(repaired > 0);
        }
    }

    #[test]
    fn borders_and_narrow_frames_stay_finite() {
        for (w, h) in [(2, 2), (3, 2), (2, 5), (5, 3), (6, 6), (7, 9), (17, 11)] {
            let size = Size::new(w, h).unwrap();
            for pattern in patterns() {
                if pattern.kind() == CfaKind::XTrans && w.min(h) < 6 {
                    continue;
                }
                let mut image = CfaImage::new(
                    Plane::from_fn(size, |x, y| 0.6 + 0.07 * ((x * 3 + y * 5) % 9) as f32),
                    pattern,
                )
                .unwrap();
                GAINMATCH
                    .repair(&mut image, [1.; 3], [2., 1., 1.5])
                    .unwrap();
                assert!(image.samples().iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn rejects_invalid_inputs() {
        let size = Size::new(4, 4).unwrap();
        let mut image = mosaic(size, BayerPattern::Rggb, [1.; 3]);
        for (clipping, gains) in [
            ([0., 1., 1.], [1.; 3]),
            ([1.; 3], [1., f32::NAN, 1.]),
            ([1.; 3], [-1., 1., 1.]),
        ] {
            assert!(GAINMATCH.repair(&mut image, clipping, gains).is_err());
        }
        let invalid = GainMatch {
            settings: Settings {
                luminance_threshold: 1.5,
                ..Settings::DEFAULT
            },
        };
        let mut image = mosaic(size, BayerPattern::Rggb, [1.; 3]);
        assert!(invalid.repair(&mut image, [1.; 3], [1.; 3]).is_err());
    }
}
