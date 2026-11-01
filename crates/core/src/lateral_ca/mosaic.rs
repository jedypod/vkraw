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
//! with Lanczos-3 in the signed log domain; nothing is clipped. The pass
//! runs after highlight reconstruction: resampling clipped sites first
//! hands reconstruction inconsistent values and leaves colour blotches in
//! what it rebuilds, while resampling reconstructed data is harmless, and
//! the solve measured is the same either way. X-Trans mosaics have no
//! regular red or blue lattice and keep the post-demosaic correction.
use super::{
    CLIP_LEVEL, Grid, MIN_SIDE, Model, PARAMS, Settings, Solve, Source, Warp, blur5, fit_planes,
    lanczos_table, toe_log,
};
use crate::{
    image::{CfaImage, Linear, Plane, Rect},
    transfer::{self, DemosaicTransfer},
};
use anyhow::Result;
use rayon::prelude::*;

/// Peak bytes per sensor site of the pass: the output plane beside the
/// input, and one channel's half planes (the channel, its green, and the
/// blur's two) at a quarter of the sites.
pub(crate) const BYTES_PER_PIXEL: usize = 8;

/// A Bayer mosaic's correction: the pattern, the area in it, and the sensor
/// centre and radius the model is about.
struct Frame<'a> {
    mosaic: &'a CfaImage<Linear>,
    pattern: crate::image::BayerPattern,
    area: Rect,
    clipping: [f32; 3],
    centre: [f32; 2],
    radius: f32,
}

impl<'a> Frame<'a> {
    /// None when the mosaic is not Bayer or `area` is too small to measure.
    fn new(mosaic: &'a CfaImage<Linear>, area: Rect, clipping: [f32; 3]) -> Result<Option<Self>> {
        let Some(pattern) = mosaic.pattern.bayer() else {
            return Ok(None);
        };
        let area = area.validate(mosaic.size())?;
        if area.width < 2 * MIN_SIDE || area.height < 2 * MIN_SIDE {
            return Ok(None);
        }
        Ok(Some(Self {
            mosaic,
            pattern,
            area,
            clipping,
            centre: [
                area.x as f32 + (area.width - 1) as f32 / 2.,
                area.y as f32 + (area.height - 1) as f32 / 2.,
            ],
            radius: (area.width as f32 / 2.).hypot(area.height as f32 / 2.),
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

    fn measure(&self, settings: Settings) -> Solve {
        let mut model = Model {
            centre: self.centre,
            radius: self.radius,
            coeff: [[0.; PARAMS]; 2],
        };
        let clip = |c: usize| {
            if self.clipping[c].is_finite() {
                self.clipping[c]
            } else {
                1.
            }
        };
        for (colour, channel) in [(0usize, 0usize), (2, 1)] {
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
    Ok(Frame::new(mosaic, area, clipping)?.map(|frame| frame.measure(settings)))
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
    settings.validate()?;
    let Some(frame) = Frame::new(mosaic, area, clipping)? else {
        return Ok(None);
    };
    let solve = source.solve(|| frame.measure(settings));
    let model = solve.model(frame.centre, frame.radius);
    let size = mosaic.size();
    let mut out = mosaic.samples().to_vec();
    let table = lanczos_table();
    for (colour, channel) in [(0usize, 0usize), (2, 1)] {
        let Some((lattice, plane, _)) = frame.lattice(colour) else {
            continue;
        };
        let mut encoded = plane;
        transfer::LOG.forward(&mut encoded);
        let warp = Warp {
            low: &encoded,
            w: lattice.w,
            h: lattice.h,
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
                        let sx = (i as f32 + dx / 2.).clamp(0., (lattice.w - 1) as f32);
                        let sy = (j as f32 + dy / 2.).clamp(0., (lattice.h - 1) as f32);
                        *v = warp.sample(sx, sy);
                    }
                    transfer::LOG.inverse_chunk(row);
                    let line = &mut rows[(y % 2) * stride..(y % 2 + 1) * stride];
                    for (i, &v) in row.iter().enumerate() {
                        line[lattice.x0 + 2 * i] = v;
                    }
                },
            );
    }
    Ok(Some((Plane::new(size, out)?, solve)))
}

/// A channel's sites within an area: the first site `(x0, y0)` and the
/// count along each axis, every second sensor site from there.
struct Lattice {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
}

impl Lattice {
    fn new(pattern: crate::image::BayerPattern, colour: usize, area: Rect) -> Self {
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
    use crate::image::{BayerPattern, Size};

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
