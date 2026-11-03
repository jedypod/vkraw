//! Lateral chromatic aberration correction on a Bayer mosaic, before
//! demosaicing.
//!
//! The red photosites of a Bayer mosaic are a half-size plane of the scene on
//! a regular lattice, and so are the blue ones; neither holds anything above
//! the half band, which is the band the post-demosaic warp moves. Resampling
//! those planes by the lens's displacement puts the samples where green's
//! are, and the demosaic then places green's detail on the corrected sites
//! by itself: no band split, and the device demosaic route stays open.
//!
//! Each channel is measured against green *at its own sites*, the mean of
//! the four axial green neighbours of every red (blue) site, which lies
//! exactly on that site. Measuring against green at an offset position and
//! leaving the constant offset to the fit's translation term does not work:
//! the one-step estimate reads a constant sub-sample shift with a
//! content-dependent gain, the translation absorbs only its mean, and the
//! rest lands in the radial terms (up to a pixel in the corners of a real
//! frame). With green on the sites the measurement of a field-free lattice
//! is exactly zero.
//!
//! The model is in sensor coordinates, centred on `area` with half its
//! diagonal as the radius, so one solve describes the lens whatever the
//! crop. Site `(X, Y)` of a channel reads its half plane at `(X, Y) + d / 2`
//! with Lanczos-3 in the signed log domain. The solve is measured in the
//! sensor stage, on the repaired raw mosaic, so it depends on the real
//! sites alone; the resampling runs at the start of the highlight stage,
//! before reconstruction, so that the reconstruction reads aligned,
//! defringed donors. Resampled across clipped sites, Lanczos rings above
//! and below a plateau and smears its edge into the band the reconstruction
//! reads as unclipped, which left colour blotches in what it rebuilt; so
//! ahead of a highlight method the warp keeps the clipped set as a set
//! ([`Frame::warp`]). X-Trans mosaics have no regular red or blue lattice
//! and keep the post-demosaic correction.
//!
//! Measuring ([`resolve`]) and resampling ([`warp`]) are apart so that a
//! backend that demosaics on a device can resample there, at the front of
//! its demosaic submit, from the same model and lattices
//! ([`MosaicCorrection`]); [`correct`] runs both here.
use super::{
    CLIP_LEVEL, Grid, LANCZOS_LOBES, MIN_SIDE, Model, PARAMS, Settings, Solve, Source, Warp, blur5,
    fit_planes, lanczos_table, toe_log,
};
use crate::{
    image::{BayerPattern, CfaImage, Linear, Plane, Rect},
    transfer::{self, DemosaicTransfer},
};
use anyhow::{Context, Result};
use rayon::prelude::*;

/// Peak bytes per sensor site of the pass: the output plane beside the
/// input, and one channel's half planes (the channel, its green, and the
/// blur's two) at a quarter of the sites.
pub(crate) const BYTES_PER_PIXEL: usize = 8;

/// A Bayer mosaic's correction: the pattern, the area in it, and the sensor
/// centre and radius the model is about.
struct Frame<'a> {
    mosaic: &'a CfaImage<Linear>,
    pattern: BayerPattern,
    area: Rect,
    centre: [f32; 2],
    radius: f32,
}

impl<'a> Frame<'a> {
    /// None when the mosaic is not Bayer or `area` is too small to measure.
    fn new(mosaic: &'a CfaImage<Linear>, area: Rect) -> Result<Option<Self>> {
        let Some(pattern) = mosaic.pattern.bayer() else {
            return Ok(None);
        };
        let area = area.validate(mosaic.size())?;
        if area.width < 2 * MIN_SIDE || area.height < 2 * MIN_SIDE {
            return Ok(None);
        }
        let (centre, radius) = centre_and_radius(area);
        Ok(Some(Self {
            mosaic,
            pattern,
            area,
            centre,
            radius,
        }))
    }

    /// Each channel's half plane and the green at its sites.
    fn lattice(&self, colour: usize) -> Option<(Lattice, Vec<f32>, Vec<f32>)> {
        let lattice = Lattice::new(self.pattern, colour, self.area);
        if lattice.w == 0 || lattice.h == 0 {
            return None;
        }
        let size = self.mosaic.size();
        let (plane, green) = lattice.planes(self.mosaic.samples(), size.width, size.height);
        Some((lattice, plane, green))
    }

    fn measure(&self, clipping: [f32; 3], settings: Settings) -> Solve {
        let mut model = Model {
            centre: self.centre,
            radius: self.radius,
            coeff: [[0.; PARAMS]; 2],
        };
        let clip = |c: usize| {
            if clipping[c].is_finite() {
                clipping[c]
            } else {
                1.
            }
        };
        for (colour, channel) in CHANNELS {
            let Some((lattice, plane, green)) = self.lattice(colour) else {
                continue;
            };
            let grid = Grid {
                w: lattice.w,
                h: lattice.h,
                scale: 2,
                // Site `i` is at `x0 + 2i`; the analysis maps it to `2i + 0.5`.
                origin: [lattice.x0 as f32 - 0.5, lattice.y0 as f32 - 0.5],
                high: toe_log(CLIP_LEVEL * clip(colour).min(clip(1))),
                tile_size: settings.tile_size,
            };
            let analysis = [encode(&plane, &grid), encode(&green, &grid), Vec::new()];
            drop((plane, green));
            fit_planes(&analysis, &[(0, channel)], &grid, &mut model);
        }
        Solve::from_model(&model)
    }

    /// The red and blue sites of the area resampled by `solve`. With `clip`,
    /// the per-colour level from which a sample is clipped, the clipped set
    /// moves with the model and nothing is resampled across it: a site whose
    /// nearest source is clipped takes that source's value, and a site with a
    /// clipped sample under its Lanczos taps is interpolated bilinearly, so
    /// no sample rings above a plateau into the band a highlight method
    /// reads as unclipped.
    fn warp(&self, solve: &Solve, clip: Option<[f32; 3]>) -> Result<Plane> {
        let model = solve.model(self.centre, self.radius);
        let size = self.mosaic.size();
        let mut out = self.mosaic.samples().to_vec();
        let table = lanczos_table();
        for (colour, channel) in CHANNELS {
            let Some((lattice, plane, _)) = self.lattice(colour) else {
                continue;
            };
            let (w, h) = (lattice.w, lattice.h);
            let guard = clip.map(|clip| {
                let clipped: Vec<bool> = plane.iter().map(|&v| v >= clip[colour]).collect();
                let near = dilate(&clipped, w, h, LANCZOS_LOBES);
                (clipped, near)
            });
            let mut encoded = plane;
            transfer::LOG.forward(&mut encoded);
            let warp = Warp {
                low: &encoded,
                w,
                h,
                model: &model,
                channel,
                table: &table,
            };
            let stride = size.width;
            out.par_chunks_mut(2 * stride)
                .skip(lattice.y0 / 2)
                .take(lattice.h)
                .enumerate()
                .for_each_init(
                    || vec![0f32; lattice.w],
                    |row, (j, rows)| {
                        let y = lattice.y0 + 2 * j;
                        for (i, v) in row.iter_mut().enumerate() {
                            let x = lattice.x0 + 2 * i;
                            let [dx, dy] = model.shift(channel, x as f32, y as f32);
                            let sx = (i as f32 + dx / 2.).clamp(0., (w - 1) as f32);
                            let sy = (j as f32 + dy / 2.).clamp(0., (h - 1) as f32);
                            *v = match &guard {
                                Some((clipped, near)) => {
                                    let n = sy.round() as usize * w + sx.round() as usize;
                                    if clipped[n] {
                                        encoded[n]
                                    } else if near[n] {
                                        bilinear(&encoded, w, h, sx, sy)
                                    } else {
                                        warp.sample(sx, sy)
                                    }
                                }
                                None => warp.sample(sx, sy),
                            };
                        }
                        transfer::LOG.inverse_chunk(row);
                        let line = &mut rows[(y % 2) * stride..(y % 2 + 1) * stride];
                        for (i, &v) in row.iter().enumerate() {
                            line[lattice.x0 + 2 * i] = v;
                        }
                    },
                );
        }
        Plane::new(size, out)
    }
}

/// Red and blue: the mosaic colour and the model channel of each.
const CHANNELS: [(usize, usize); 2] = [(0, 0), (2, 1)];

/// Whether a set site lies within `r` of each site, along both axes.
fn dilate(mask: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    let mut rows = vec![false; w * h];
    rows.par_chunks_mut(w)
        .zip(mask.par_chunks(w))
        .for_each(|(dst, src)| {
            for (x, d) in dst.iter_mut().enumerate() {
                *d = src[x.saturating_sub(r)..(x + r + 1).min(w)].contains(&true);
            }
        });
    let mut out = vec![false; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, dst)| {
        for yy in y.saturating_sub(r)..(y + r + 1).min(h) {
            for (d, &v) in dst.iter_mut().zip(&rows[yy * w..(yy + 1) * w]) {
                *d |= v;
            }
        }
    });
    out
}

/// Bilinear interpolation of `plane` at `(x, y)`, taps clamped to the plane.
fn bilinear(plane: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let (x0, y0) = (x0 as usize, y0 as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let at = |x: usize, y: usize| plane[y * w + x];
    let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * fx;
    let bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * fx;
    top + (bottom - top) * fy
}

/// The sensor centre and half diagonal of `area`, which a solve is about.
fn centre_and_radius(area: Rect) -> ([f32; 2], f32) {
    (
        [
            area.x as f32 + (area.width - 1) as f32 / 2.,
            area.y as f32 + (area.height - 1) as f32 / 2.,
        ],
        (area.width as f32 / 2.).hypot(area.height as f32 / 2.),
    )
}

/// The solve of `area` of a Bayer mosaic, measured; None when it is not
/// Bayer or too small.
pub fn solve(
    mosaic: &CfaImage<Linear>,
    area: Rect,
    clipping: [f32; 3],
    settings: Settings,
) -> Result<Option<Solve>> {
    settings.validate()?;
    Ok(Frame::new(mosaic, area)?.map(|frame| frame.measure(clipping, settings)))
}

/// The source's solve for `area`, measured here when the source has none:
/// what [`warp`] later applies, on the host or a device. None when the
/// mosaic is not Bayer or `area` is too small.
pub fn resolve(
    mosaic: &CfaImage<Linear>,
    area: Rect,
    clipping: [f32; 3],
    settings: Settings,
    source: &Source,
) -> Result<Option<Solve>> {
    settings.validate()?;
    Ok(Frame::new(mosaic, area)?.map(|frame| source.solve(|| frame.measure(clipping, settings))))
}

/// The red and blue sites of `area` resampled onto green by `solve`; every
/// other site as it was. `clip` is the per-colour level from which samples
/// are clipped when a highlight method reads the result (see
/// [`Frame::warp`]); None resamples everything alike. Fails when the mosaic
/// is not Bayer or `area` is too small to correct, which [`resolve`] reports
/// as None.
pub fn warp(
    mosaic: &CfaImage<Linear>,
    area: Rect,
    solve: &Solve,
    clip: Option<[f32; 3]>,
) -> Result<Plane> {
    let frame = Frame::new(mosaic, area)?
        .context("lateral CA correction needs a Bayer mosaic of at least 64x64 sites")?;
    frame.warp(solve, clip)
}

/// The red and blue sites of `area` resampled onto green by the source's
/// solve, measured here when the source has none, and that solve. None when
/// the mosaic is not Bayer or `area` is too small to measure.
pub fn correct(
    mosaic: &CfaImage<Linear>,
    area: Rect,
    clipping: [f32; 3],
    settings: Settings,
    source: &Source,
) -> Result<Option<(Plane, Solve)>> {
    let Some(solve) = resolve(mosaic, area, clipping, settings, source)? else {
        return Ok(None);
    };
    Ok(Some((warp(mosaic, area, &solve, None)?, solve)))
}

/// A frame's correction left for its demosaic backend to apply, which a
/// device does in the submit that demosaics: the area resampled (the active
/// area, whose centre the model is about) and the solve.
#[derive(Debug, Clone, PartialEq)]
pub struct MosaicCorrection {
    pub area: Rect,
    pub solve: Solve,
    /// Whether the sites outside `area` mirror those inside it. A cropped
    /// output's border is mirrored at the end of the highlight stage, after
    /// the host would have corrected the mosaic, so it holds uncorrected
    /// copies that the correction must replace with corrected ones.
    pub mirrored: bool,
}

impl MosaicCorrection {
    /// The model in sensor pixels of the full mosaic, about the area's
    /// centre, exactly as [`warp`] applies it.
    pub fn model(&self) -> Model {
        let (centre, radius) = centre_and_radius(self.area);
        self.solve.model(centre, radius)
    }

    /// The red and blue lattices of the area in a `pattern` mosaic.
    pub fn lattices(&self, pattern: BayerPattern) -> [Lattice; 2] {
        CHANNELS.map(|(colour, _)| Lattice::new(pattern, colour, self.area))
    }

    /// The column each column of `mosaic` copies and the row each row
    /// copies: the mirror's source outside the area when it is mirrored,
    /// itself everywhere else. A site's corrected value is the corrected
    /// value of the site it copies.
    pub fn folds(&self, mosaic: &CfaImage<Linear>) -> [Vec<usize>; 2] {
        let size = mosaic.size();
        self.mirrored
            .then(|| mosaic.mirror_folds(self.area))
            .flatten()
            .unwrap_or_else(|| [(0..size.width).collect(), (0..size.height).collect()])
    }

    /// The correction on the host, for a frame its backend declined to
    /// correct: the warp, then the mirror again. A device corrects only
    /// frames no highlight method reads, so nothing is clipped.
    pub fn apply(&self, mosaic: &mut CfaImage<Linear>) -> Result<()> {
        mosaic.plane = warp(mosaic, self.area, &self.solve, None)?;
        if self.mirrored {
            mosaic.mirror_outside(self.area, |_| {});
        }
        Ok(())
    }
}

/// A channel's sites within an area: the first site `(x0, y0)` and the
/// count along each axis, every second sensor site from there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lattice {
    pub x0: usize,
    pub y0: usize,
    pub w: usize,
    pub h: usize,
}

impl Lattice {
    pub fn new(pattern: BayerPattern, colour: usize, area: Rect) -> Self {
        let (px, py) = (0..2)
            .flat_map(|y| (0..2).map(move |x| (x, y)))
            .find(|&(x, y)| pattern.channel(x, y) == colour)
            .expect("a Bayer pattern has every colour");
        let first = |start: usize, parity: usize| start + (parity + 2 - start % 2) % 2;
        let count = |first: usize, end: usize| end.saturating_sub(first).div_ceil(2);
        let (x0, y0) = (first(area.x, px), first(area.y, py));
        Self {
            x0,
            y0,
            w: count(x0, area.x + area.width),
            h: count(y0, area.y + area.height),
        }
    }

    /// The channel's samples and the mean of the four axial green neighbours
    /// of each, reflected at the sensor's edge.
    fn planes(&self, samples: &[f32], width: usize, height: usize) -> (Vec<f32>, Vec<f32>) {
        let neighbour = |i: usize, n: usize| {
            [
                if i > 0 { i - 1 } else { i + 1 },
                if i + 1 < n { i + 1 } else { i - 1 },
            ]
        };
        let mut plane = vec![0f32; self.w * self.h];
        let mut green = vec![0f32; self.w * self.h];
        plane
            .par_chunks_mut(self.w)
            .zip(green.par_chunks_mut(self.w))
            .enumerate()
            .for_each(|(j, (plane, green))| {
                let y = self.y0 + 2 * j;
                let rows = neighbour(y, height);
                for (i, (p, g)) in plane.iter_mut().zip(green).enumerate() {
                    let x = self.x0 + 2 * i;
                    let cols = neighbour(x, width);
                    *p = samples[y * width + x];
                    *g = 0.25
                        * (samples[y * width + cols[0]]
                            + samples[y * width + cols[1]]
                            + samples[rows[0] * width + x]
                            + samples[rows[1] * width + x]);
                }
            });
        (plane, green)
    }
}

/// A half plane as the measurement sees it: toe-log encoded and blurred.
fn encode(plane: &[f32], grid: &Grid) -> Vec<f32> {
    let mut encoded: Vec<f32> = plane.par_iter().map(|&v| toe_log(v)).collect();
    encoded = blur5(&encoded, grid.w, grid.h);
    encoded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Size;

    const W: usize = 1600;
    const H: usize = 1200;

    fn scene(x: f32, y: f32) -> f32 {
        let texture = (x / 7.3).sin() * (y / 5.1).sin();
        let e1 = ((x / 23. + y / 31.).sin() * 6.).tanh();
        let e2 = ((x / 29. - y / 19.).sin() * 6.).tanh();
        0.42 + 0.06 * texture + 0.12 * e1 + 0.12 * e2
    }

    /// An RGGB mosaic of the scene, with red and blue scaled about the centre.
    fn mosaic(red: f32, blue: f32, gains: [f32; 2]) -> CfaImage<Linear> {
        let (cx, cy) = ((W - 1) as f32 / 2., (H - 1) as f32 / 2.);
        let plane = Plane::from_fn(Size::new(W, H).unwrap(), |x, y| {
            let (scale, gain) = match BayerPattern::Rggb.channel(x, y) {
                0 => (red, gains[0]),
                2 => (blue, gains[1]),
                _ => (1., 1.),
            };
            let (x, y) = (x as f32, y as f32);
            gain * scene(cx + (x - cx) * scale, cy + (y - cy) * scale)
        });
        CfaImage::new(plane, BayerPattern::Rggb).unwrap()
    }

    /// The model's shift at the frame's half width against the true one.
    fn fitted_gain(model: &Model, channel: usize, scale: f32) -> f32 {
        let truth = (1. / scale - 1.) * (W as f32 / 2.);
        let [dx, _] = model.shift(channel, model.centre[0] + W as f32 / 2., model.centre[1]);
        dx / truth
    }

    /// RMS difference between a channel's sites and the green scene at those
    /// sites, away from the edge, undoing the gain.
    fn error(plane: &Plane, colour: usize, gain: f32) -> f32 {
        let mut sum = 0f64;
        let mut n = 0f64;
        for y in 64..H - 64 {
            for x in (64..W - 64).filter(|x| BayerPattern::Rggb.channel(*x, y) == colour) {
                let c = plane.get(x, y) / gain;
                sum += ((c - scene(x as f32, y as f32)) as f64).powi(2);
                n += 1.;
            }
        }
        (sum / n).sqrt() as f32
    }

    fn corrected(mosaic: &CfaImage<Linear>) -> (Plane, Model) {
        let (plane, solve) = correct(
            mosaic,
            Rect::full(mosaic.size()),
            [1.; 3],
            Settings::default(),
            &Source::Measure,
        )
        .unwrap()
        .unwrap();
        let model = solve.model(
            [(W - 1) as f32 / 2., (H - 1) as f32 / 2.],
            (W as f32 / 2.).hypot(H as f32 / 2.),
        );
        (plane, model)
    }

    #[test]
    fn a_field_free_lattice_measures_zero() {
        let (_, model) = corrected(&mosaic(1., 1., [0.6, 0.8]));
        for channel in 0..2 {
            let [dx, dy] = model.shift(channel, model.centre[0] + 700., model.centre[1] + 500.);
            assert!(
                dx.abs() < 0.01 && dy.abs() < 0.01,
                "channel {channel}: {dx}, {dy}"
            );
        }
    }

    #[test]
    fn a_known_magnification_is_recovered_and_removed() {
        for (red, blue) in [(1.0015, 0.9985), (0.9985, 1.0015)] {
            let gains = [0.6, 0.8];
            let input = mosaic(red, blue, gains);
            let (plane, model) = corrected(&input);
            for (channel, colour, scale, gain) in [(0, 0, red, gains[0]), (1, 2, blue, gains[1])] {
                let fitted = fitted_gain(&model, channel, scale);
                assert!(
                    (fitted - 1.).abs() < 0.02,
                    "{red}/{blue} channel {channel}: gain {fitted}"
                );
                let (before, after) = (
                    error(&input.plane, colour, gain),
                    error(&plane, colour, gain),
                );
                assert!(
                    after < before / 3.,
                    "{red}/{blue} colour {colour}: {before} became {after}"
                );
            }
        }
    }

    #[test]
    fn green_sites_and_the_outside_of_the_area_are_untouched() {
        let input = mosaic(1.002, 0.998, [1., 1.]);
        let area = Rect {
            x: 101,
            y: 50,
            width: 1300,
            height: 1000,
        };
        let (plane, _) = correct(&input, area, [1.; 3], Settings::default(), &Source::Measure)
            .unwrap()
            .unwrap();
        for y in 0..H {
            for x in 0..W {
                let inside = (area.x..area.x + area.width).contains(&x)
                    && (area.y..area.y + area.height).contains(&y);
                let changed = plane.get(x, y) != input.plane.get(x, y);
                if BayerPattern::Rggb.channel(x, y) == 1 || !inside {
                    assert!(!changed, "({x}, {y}) changed");
                }
            }
        }
        assert_ne!(plane.get(800, 600), input.plane.get(800, 600));
    }

    /// Ahead of a highlight method the clipped set moves with the model as a
    /// set: no sample rings above the clip, the set keeps its size, and away
    /// from it the warp is the plain one.
    #[test]
    fn clipped_sites_stay_a_set_ahead_of_reconstruction() {
        let (dx0, dy0, r) = (1300f32, 300f32, 60f32);
        let input = mosaic(1.002, 0.998, [1., 1.]);
        let disc = |x: usize, y: usize| (x as f32 - dx0).hypot(y as f32 - dy0) < r;
        let plane = Plane::from_fn(input.size(), |x, y| {
            if disc(x, y) && BayerPattern::Rggb.channel(x, y) == 0 {
                1.
            } else {
                input.plane.get(x, y)
            }
        });
        let input = CfaImage::new(plane, BayerPattern::Rggb).unwrap();
        let solve =
            Solve::from_numbers(&[-2e-3, 1e-3, 0., 1e-3, 0., 2e-3, 0., -1e-3, 0., 1e-3]).unwrap();
        let area = Rect::full(input.size());
        let plain = warp(&input, area, &solve, None).unwrap();
        let guarded = warp(&input, area, &solve, Some([1.; 3])).unwrap();
        fn red(p: &Plane) -> impl Iterator<Item = (usize, usize, f32)> + '_ {
            (0..H)
                .flat_map(move |y| (0..W).map(move |x| (x, y)))
                .filter(|&(x, y)| BayerPattern::Rggb.channel(x, y) == 0)
                .map(move |(x, y)| (x, y, p.get(x, y)))
        }
        assert!(red(&plain).any(|(_, _, v)| v > 1.), "Lanczos rang nowhere");
        // Within the log transfer's round trip of the clip.
        let max = red(&guarded).map(|(_, _, v)| v).fold(0f32, f32::max);
        assert!(max <= 1. + 1e-6, "{max} above the clip");
        let count = |p: &Plane| red(p).filter(|&(_, _, v)| v >= 1.).count() as f32;
        let (before, after) = (count(&input.plane), count(&guarded));
        assert!(
            (after / before - 1.).abs() < 0.05,
            "{before} became {after}"
        );
        for (x, y, v) in red(&guarded) {
            if (x as f32 - dx0).hypot(y as f32 - dy0) > r + 12. {
                assert_eq!(v, plain.get(x, y), "({x}, {y})");
            }
        }
    }

    #[test]
    fn lattices_start_at_the_first_site_of_their_colour() {
        let area = Rect {
            x: 101,
            y: 50,
            width: 1300,
            height: 1000,
        };
        let red = Lattice::new(BayerPattern::Rggb, 0, area);
        assert_eq!((red.x0, red.y0, red.w, red.h), (102, 50, 650, 500));
        let blue = Lattice::new(BayerPattern::Rggb, 2, area);
        assert_eq!((blue.x0, blue.y0, blue.w, blue.h), (101, 51, 650, 500));
        let grbg = Lattice::new(BayerPattern::Grbg, 0, area);
        assert_eq!((grbg.x0, grbg.y0, grbg.w, grbg.h), (101, 50, 650, 500));
    }

    #[test]
    fn small_areas_are_declined() {
        let input = mosaic(1.002, 0.998, [1., 1.]);
        let small = Rect {
            x: 0,
            y: 0,
            width: 40,
            height: 40,
        };
        assert!(
            correct(
                &input,
                small,
                [1.; 3],
                Settings::default(),
                &Source::Measure
            )
            .unwrap()
            .is_none()
        );
    }
}
