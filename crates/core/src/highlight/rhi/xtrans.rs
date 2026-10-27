//! X-Trans RHI: the colour tables, MIN, the tile notch and the saturation
//! plateau. The model is Bayer RHI's; only what depends on the 6x6 layout is
//! here.
//!
//! - MIN: per colour, the normalized 3x3 tent (bilinear) average of its
//!   samples. On Bayer interiors this is exactly the aligned-phase MIN; every
//!   X-Trans 3x3 window holds all three colours.
//! - Graph: same-colour sites within sqrt(5) for red/blue (the block partner
//!   at distance 2 and four knight moves) and sqrt(2) for green (the 2x2
//!   cluster and the diagonals). Lattice coordinates (x/2, y/2) for red/blue
//!   and (x, y) for green are injective and turn every edge into a distinct
//!   king move, so the directional Galerkin hierarchy aggregates them.
//! - Notch: X-Trans sites see irregular neighbourhoods, so equal light gives
//!   samples that differ by tile phase (0.003 to 0.013 stops peak-to-peak per
//!   colour on X-T1, X-T2, X-T20). MIN copied that 6x6 pattern into every
//!   repaired photosite; the notch removes it from MIN.
//! - Plateau: X-T1 frames saturate over a ~0.5% spread and blue below the
//!   normalization reference. A blend ending at the reference left such
//!   samples part-way between measurement and prediction, phase by phase.
use super::{Clipped, MINIMUM, Minimum, Rect, View};
use crate::laplacian::{self, SLOTS};
use anyhow::{Result, ensure};
use rayon::prelude::*;

/// Per lower-left tile phase, the neighbor step held in each Laplacian slot.
pub(super) type Steps = [[Option<(isize, isize)>; SLOTS]; 36];
/// Graph radius squared: red/blue, green.
const RADIUS2: [isize; 2] = [5, 2];

/// Per-layout tables, built once per frame from the lower-left colour table.
pub(super) struct Tables {
    /// Per colour and lower-left tile phase `(y % 6) * 6 + x % 6`: the
    /// same-colour neighbor step held in each Laplacian slot.
    pub steps: [Steps; 3],
    /// Per colour and phase: the site's rank among its colour's sites in its
    /// tile row (compact field index).
    pub rank: [[u8; 36]; 3],
    /// Per colour: the most sites of that colour in one tile row.
    pub per_row: [usize; 3],
}
impl Tables {
    pub fn new(colors: &[[u8; 6]; 6]) -> Result<Self> {
        let color = |x: usize, y: usize| usize::from(colors[y % 6][x % 6]);
        // The tent MIN needs every colour in every 3x3 window.
        for y in 6..12 {
            for x in 6..12 {
                let mut seen = [false; 3];
                for yy in y - 1..=y + 1 {
                    for xx in x - 1..=x + 1 {
                        seen[color(xx, yy)] = true;
                    }
                }
                ensure!(
                    seen.iter().all(|&v| v),
                    "rhi: X-Trans layout has a 3x3 window without all three colours"
                );
            }
        }
        let mut steps = [[[None; SLOTS]; 36]; 3];
        let mut rank = [[0u8; 36]; 3];
        let mut per_row = [0usize; 3];
        for c in 0..3 {
            let green = c == 1;
            let r2 = RADIUS2[usize::from(green)];
            for py in 0..6 {
                let mut n = 0;
                for px in 0..6 {
                    if color(px, py) != c {
                        continue;
                    }
                    rank[c][py * 6 + px] = n as u8;
                    n += 1;
                    // Offset by one tile so that every neighbor is nonnegative.
                    let (x, y) = (px + 6, py + 6);
                    let a = coordinate(green, x, y);
                    let slots = &mut steps[c][py * 6 + px];
                    for dy in -2isize..=2 {
                        for dx in -2isize..=2 {
                            let (xx, yy) = (x.wrapping_add_signed(dx), y.wrapping_add_signed(dy));
                            if (dx, dy) == (0, 0) || dx * dx + dy * dy > r2 || color(xx, yy) != c {
                                continue;
                            }
                            let b = coordinate(green, xx, yy);
                            let k = laplacian::direction(b[0] - a[0], b[1] - a[1]);
                            let Some(k) = k.filter(|&k| slots[k].is_none()) else {
                                anyhow::bail!(
                                    "rhi: X-Trans layout neighbors are not distinct lattice steps"
                                );
                            };
                            slots[k] = Some((dx, dy));
                        }
                    }
                }
                per_row[c] = per_row[c].max(n);
            }
        }
        Ok(Self {
            steps,
            rank,
            per_row,
        })
    }
}

/// Lattice coordinates of an X-Trans site: red/blue (x/2, y/2), green (x, y).
pub(super) fn coordinate(green: bool, x: usize, y: usize) -> [i32; 2] {
    if green {
        [x as i32, y as i32]
    } else {
        [(x / 2) as i32, (y / 2) as i32]
    }
}

/// The colours X-Trans MIN takes `max(0, min)` of at a lower-left site: the
/// normalized 3x3 tent average of each. Borders drop outside taps and
/// renormalize; a colour with no tap left is infinite.
pub(super) fn rgb(v: &View<'_>, x: usize, y: usize) -> [f32; 3] {
    let mut sum = [0f32; 3];
    let mut weight = [0f32; 3];
    let interior = x > 0 && y > 0 && x + 1 < v.w && y + 1 < v.h;
    for dy in -1isize..=1 {
        for dx in -1isize..=1 {
            let (xx, yy) = if interior {
                (x.wrapping_add_signed(dx), y.wrapping_add_signed(dy))
            } else {
                let Some(p) = v.neighbor(x, y, dx, dy) else {
                    continue;
                };
                p
            };
            let w = [1., 0.5, 0.25][usize::from(dx != 0) + usize::from(dy != 0)];
            let c = v.color(xx, yy);
            sum[c] += w * v.raw(xx, yy);
            weight[c] += w;
        }
    }
    std::array::from_fn(|c| {
        if weight[c] > 0. {
            sum[c] / weight[c]
        } else {
            f32::INFINITY
        }
    })
}

/// Notch correction limit, stops. Sensor phase response is a few thousandths
/// of a stop; larger tile-periodic MIN content is scene texture and is kept.
pub(super) const NOTCH_LIMIT: f32 = 0.01;
/// Reach of the notch: 13x13 high-pass (6), same phase within +-3 tiles (18),
/// tile mean (3).
pub(super) const NOTCH_REACH: usize = 6 + 18 + 3;
/// Blocks of the notch's region search. Hot blocks grow by one block, which
/// covers the reach (`DOME_REACH`) at which MIN is read around a sample above
/// its threshold.
const BLOCK: usize = 64;

/// Remove MIN's local tile-periodic component near samples above their
/// repair threshold, the only places MIN is read. In log2: high-pass by a
/// 13x13 mean; average each phase's high-pass over the same phase within +-3
/// tiles; subtract that average's mean over one tile; clamp to
/// [`NOTCH_LIMIT`]; divide it out of MIN. Each region is computed with
/// [`NOTCH_REACH`] of context from the whole frame (MIN outside the window is
/// evaluated where needed), so its values equal a notch of the whole frame's
/// MIN and do not depend on the window.
pub(super) fn notch(view: &View<'_>, minimum: &mut Minimum, thresholds: [f32; 3]) {
    let window = minimum.window;
    let (w, h) = (window.width(), window.height());
    let (bw, bh) = (w.div_ceil(BLOCK), h.div_ceil(BLOCK));
    // Blocks holding a sample above its threshold (or NaN).
    let hot: Vec<bool> = (0..bh)
        .into_par_iter()
        .flat_map_iter(|by| {
            let mut row = vec![false; bw];
            for y in by * BLOCK..((by + 1) * BLOCK).min(h) {
                let y = window.y[0] + y;
                for (bx, hot) in row.iter_mut().enumerate() {
                    if *hot {
                        continue;
                    }
                    let x0 = window.x[0] + bx * BLOCK;
                    let x1 = (x0 + BLOCK).min(window.x[1] + 1);
                    *hot = (x0..x1).any(|x| {
                        let s = view.raw(x, y);
                        s > thresholds[view.color(x, y)] || s.is_nan()
                    });
                }
            }
            row
        })
        .collect();
    // Regions: hot blocks grown by one block, merged into disjoint rectangles.
    let mut regions: Vec<[usize; 4]> = Vec::new();
    for by in 0..bh {
        for bx in 0..bw {
            if hot[by * bw + bx] {
                regions.push([
                    bx.saturating_sub(1),
                    by.saturating_sub(1),
                    (bx + 1).min(bw - 1),
                    (by + 1).min(bh - 1),
                ]);
            }
        }
    }
    for [bx0, by0, bx1, by1] in merge(regions) {
        let core = Rect {
            x: [
                window.x[0] + bx0 * BLOCK,
                window.x[0] + ((bx1 + 1) * BLOCK).min(w) - 1,
            ],
            y: [
                window.y[0] + by0 * BLOCK,
                window.y[0] + ((by1 + 1) * BLOCK).min(h) - 1,
            ],
        };
        notch_region(view, minimum, core);
    }
}

/// Merge overlapping or touching block rectangles until none overlap.
fn merge(mut regions: Vec<[usize; 4]>) -> Vec<[usize; 4]> {
    loop {
        let mut merged: Vec<[usize; 4]> = Vec::with_capacity(regions.len());
        let mut changed = false;
        for r in regions {
            if let Some(m) = merged.iter_mut().find(|m| {
                r[0] <= m[2] + 1 && m[0] <= r[2] + 1 && r[1] <= m[3] + 1 && m[1] <= r[3] + 1
            }) {
                *m = [
                    m[0].min(r[0]),
                    m[1].min(r[1]),
                    m[2].max(r[2]),
                    m[3].max(r[3]),
                ];
                changed = true;
            } else {
                merged.push(r);
            }
        }
        regions = merged;
        if !changed {
            return regions;
        }
    }
}

/// Notch `core` (lower-left, inside the window) from its frame context.
fn notch_region(view: &View<'_>, minimum: &mut Minimum, core: Rect) {
    let context = core.grow(NOTCH_REACH, view.w, view.h);
    let (w, h) = (context.width(), context.height());
    let n = w * h;
    // Five context-sized buffers, reused. MIN at or below `MINIMUM` (no
    // vertex reads it) carries no weight in the statistics: `a` holds log2
    // MIN where valid and then its high-pass, `m` the valid mask.
    let mut a = vec![0f32; n];
    let mut m = vec![0f32; n];
    let (mut t, mut c, mut d) = (vec![0f32; n], vec![0f32; n], vec![0f32; n]);
    let window = minimum.window;
    a.par_chunks_mut(w)
        .zip(m.par_chunks_mut(w))
        .enumerate()
        .for_each(|(i, (row, valid))| {
            let y = context.y[0] + i;
            for (j, (out, valid)) in row.iter_mut().zip(valid).enumerate() {
                let x = context.x[0] + j;
                let v = if window.contains(x, y) {
                    minimum.at(x, y)
                } else {
                    view.minimum(x, y)
                };
                if v > MINIMUM {
                    *out = v.log2();
                    *valid = 1.;
                }
            }
        });
    let box13 = Taps::new(1, 6, false);
    // Same-phase taps are 6 apart, whatever the context's origin.
    let phase = Taps::new(6, 3, false);
    let tile = Taps::new(1, 3, true);
    // Weighted means: the filtered values over the filtered mask.
    let mean = |src: &[f32], taps: &Taps, t: &mut [f32], out: &mut [f32]| {
        taps.rows(src, t, w);
        taps.columns(t, out, w, h);
    };
    mean(&a, &box13, &mut t, &mut c);
    mean(&m, &box13, &mut t, &mut d);
    a.par_iter_mut()
        .zip(&m)
        .zip(c.par_iter().zip(&d))
        .for_each(|((l, &valid), (&s, &weight))| {
            *l = if valid > 0. { *l - s / weight } else { 0. };
        });
    // Same-phase averages of the high-pass in `c`, where any exist (`d`).
    mean(&a, &phase, &mut t, &mut c);
    mean(&m, &phase, &mut t, &mut d);
    c.par_iter_mut()
        .zip(d.par_iter_mut())
        .for_each(|(p, weight)| {
            if *weight > 0. {
                *p /= *weight;
                *weight = 1.;
            } else {
                *p = 0.;
            }
        });
    // Tile means of the averages: rows here, columns per output row below.
    tile.rows(&c, &mut t, w);
    tile.rows(&d, &mut a, w);
    // The last pass applies the correction: same-phase average minus its
    // tile mean, clamped, divided out of valid MIN inside the core.
    let ww = window.width();
    minimum
        .data
        .par_chunks_mut(ww)
        .enumerate()
        .skip(core.y[0] - window.y[0])
        .take(core.height())
        .for_each(|(i, row)| {
            let cy = window.y[0] + i - context.y[0];
            let (mut sum, mut weight) = (vec![0f32; w], vec![0f32; w]);
            tile.column(&t, &mut sum, w, h, cy);
            tile.column(&a, &mut weight, w, h, cy);
            for x in core.x[0]..=core.x[1] {
                let cx = x - context.x[0];
                let x = x - window.x[0];
                let k = cy * w + cx;
                if row[x] > MINIMUM && d[k] > 0. && weight[cx] > 0. {
                    let correction = (c[k] - sum[cx] / weight[cx]).clamp(-NOTCH_LIMIT, NOTCH_LIMIT);
                    row[x] *= (-correction).exp2();
                }
            }
        });
}

/// A normalized 1D mean: taps at `step * j`, `j` in `-radius..=radius`,
/// weight 1 (one half at `|j| = radius` when `half`), renormalized over the
/// taps inside the field. Each tap adds a shifted row (or a whole row), which
/// vectorizes.
struct Taps {
    taps: Vec<(isize, f32)>,
}
impl Taps {
    fn new(step: usize, radius: usize, half: bool) -> Self {
        Self {
            taps: (-(radius as isize)..=radius as isize)
                .map(|j| {
                    let k = if half && j.unsigned_abs() == radius {
                        0.5
                    } else {
                        1.
                    };
                    (j * step as isize, k)
                })
                .collect(),
        }
    }
    /// Reciprocal in-range weight at position `i` of an axis of `len`.
    fn norm(&self, i: usize, len: usize) -> f32 {
        let n: f32 = self
            .taps
            .iter()
            .filter(|&&(d, _)| (0..len as isize).contains(&(i as isize + d)))
            .map(|&(_, k)| k)
            .sum();
        1. / n
    }
    /// Filter along rows of width `w`.
    fn rows(&self, src: &[f32], dst: &mut [f32], w: usize) {
        let norm: Vec<f32> = (0..w).map(|x| self.norm(x, w)).collect();
        dst.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let from = &src[y * w..][..w];
            row.fill(0.);
            for &(d, k) in &self.taps {
                // Output x reads x + d where both are inside the row.
                let (o, s) = if d < 0 {
                    (-d as usize, 0)
                } else {
                    (0, d as usize)
                };
                if o.max(s) >= w {
                    continue;
                }
                let n = w - o.max(s);
                for (out, &v) in row[o..o + n].iter_mut().zip(&from[s..s + n]) {
                    *out += k * v;
                }
            }
            row.iter_mut().zip(&norm).for_each(|(v, n)| *v *= n);
        });
    }
    /// Output row `y` of the filter along columns (rows of width `w`).
    fn column(&self, src: &[f32], out: &mut [f32], w: usize, h: usize, y: usize) {
        out.fill(0.);
        for &(d, k) in &self.taps {
            let yy = y as isize + d;
            if (0..h as isize).contains(&yy) {
                for (o, &v) in out.iter_mut().zip(&src[yy as usize * w..][..w]) {
                    *o += k * v;
                }
            }
        }
        let n = self.norm(y, h);
        out.iter_mut().for_each(|v| *v *= n);
    }
    /// Filter along columns.
    fn columns(&self, src: &[f32], dst: &mut [f32], w: usize, h: usize) {
        dst.par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row)| self.column(src, row, w, h, y));
    }
}

/// Plateau histogram: samples between `LOW` and `TOP` times the reference,
/// in bins of `BIN` times the reference. The plateau is a sensor property, so
/// it is measured over this fixed band whatever the repair threshold.
const LOW: f32 = 0.96;
const BIN: f32 = 1e-4;
const TOP: f32 = 1.25;
const BINS: usize = ((TOP - LOW) / BIN) as usize + 1;
/// The plateau cluster: samples within `BAND` of the colour's maximum.
const BAND: f32 = 0.006;
/// Lowest accepted plateau, times the reference: X-T1 blue saturates at
/// 0.983. A flat unclipped area below it stays measured.
const FLOOR: f32 = 0.98;

/// Per colour: samples above the threshold; the maximum, count and
/// histogram of those above `LOW`.
#[derive(Clone)]
pub(super) struct Saturation {
    pub clipped: [Clipped; 3],
    top: [f32; 3],
    high: [usize; 3],
    histogram: Vec<u32>,
}
impl Saturation {
    fn empty() -> Self {
        Self {
            clipped: [Clipped::default(); 3],
            top: [f32::NEG_INFINITY; 3],
            high: [0; 3],
            histogram: vec![0; 3 * BINS],
        }
    }
    fn merge(mut self, other: Self) -> Self {
        for c in 0..3 {
            self.clipped[c] = self.clipped[c].merge(other.clipped[c]);
            self.top[c] = self.top[c].max(other.top[c]);
            self.high[c] += other.high[c];
        }
        for (a, b) in self.histogram.iter_mut().zip(&other.histogram) {
            *a += b;
        }
        self
    }
    /// Each colour's saturation level for the blend's upper end, at most its
    /// reference: the 5% quantile of the samples within 0.6% of the colour's
    /// robust maximum, when they hold at least half (and 64) of the samples
    /// above `LOW` and it is at least `FLOOR` times the reference;
    /// otherwise the reference. The robust maximum skips
    /// the highest 1% of those samples (hot pixels, a sparse tail above the
    /// plateau).
    pub fn levels(&self, clips: [f32; 3]) -> [f32; 3] {
        std::array::from_fn(|c| {
            let clip = clips[c];
            let above = self.high[c];
            if above < 64 {
                return clip;
            }
            let hist = &self.histogram[c * BINS..(c + 1) * BINS];
            let tail = above / 100;
            let mut seen = 0;
            let Some(highest) = (0..BINS).rev().find(|&i| {
                seen += hist[i] as usize;
                seen > tail
            }) else {
                return clip;
            };
            // At or past the histogram top (the last bin): the reference.
            if highest == BINS - 1 {
                return clip;
            }
            let top = self.top[c].min((LOW + (highest + 1) as f32 * BIN) * clip);
            let bin = |v: f32| (((v / clip - LOW) / BIN).max(0.) as usize).min(BINS - 1);
            let (lo, hi) = (bin(top - BAND * clip), bin(top));
            let cluster: usize = hist[lo..=hi].iter().map(|&n| n as usize).sum();
            if cluster < 64 || 2 * cluster < above {
                return clip;
            }
            let target = (cluster as f64 * 0.05).ceil().max(1.) as usize;
            let mut seen = 0;
            for (i, &n) in hist[lo..=hi].iter().enumerate() {
                seen += n as usize;
                if seen >= target {
                    let level = (LOW + (lo + i) as f32 * BIN) * clip;
                    let level = level.max(top - BAND * clip).min(top).min(clip);
                    return if level < FLOOR * clip { clip } else { level };
                }
            }
            clip
        })
    }
}

/// [`super::summarize`] for X-Trans, also collecting each colour's maximum
/// and histogram above its threshold for [`Saturation::levels`].
pub(super) fn summarize(view: &View<'_>, thresholds: [f32; 3], clips: [f32; 3]) -> Saturation {
    (0..view.h)
        .into_par_iter()
        .with_min_len(64)
        .fold(Saturation::empty, |mut acc, y| {
            let row = &view.raw[view.pixel(0, y)..][..view.w];
            for (x, &v) in row.iter().enumerate() {
                let c = view.color(x, y);
                if v > thresholds[c] || v.is_nan() {
                    acc.clipped[c].add(x, y);
                }
                if v > LOW * clips[c] && v.is_finite() {
                    acc.top[c] = acc.top[c].max(v);
                    acc.high[c] += 1;
                    let i = ((v / clips[c] - LOW) / BIN) as usize;
                    acc.histogram[c * BINS + i.min(BINS - 1)] += 1;
                }
            }
            acc
        })
        .reduce(Saturation::empty, Saturation::merge)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{CfaImage, Linear, Orientation, Plane, Size, XTransPattern};
    const FUJI: &str = "GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG";

    /// Every lower-left colour table a frame can present: 36 shifts of each
    /// of the 8 orientations.
    fn layouts() -> Vec<[[u8; 6]; 6]> {
        let fuji = XTransPattern::from_name(FUJI).unwrap();
        let mut out = Vec::new();
        for o in 1..=8 {
            let p = fuji.oriented(Orientation(o), Size::new(36, 36).unwrap());
            for sy in 0..6 {
                for sx in 0..6 {
                    let p = p.shifted(sx, sy);
                    out.push(std::array::from_fn(|y| {
                        std::array::from_fn(|x| p.channel(x, 5 - y) as u8)
                    }));
                }
            }
        }
        out
    }

    #[test]
    fn every_layout_gives_injective_coordinates_and_distinct_king_steps() {
        for colors in layouts() {
            let t = Tables::new(&colors).unwrap();
            let color = |x: usize, y: usize| usize::from(colors[y % 6][x % 6]);
            for c in 0..3 {
                let green = c == 1;
                let r2 = RADIUS2[usize::from(green)];
                let mut seen = std::collections::HashSet::new();
                let mut columns = std::collections::HashSet::new();
                for y in 6..30 {
                    for x in 6..30 {
                        if color(x, y) != c {
                            continue;
                        }
                        // Injective lattice coordinates and compact columns.
                        assert!(seen.insert(coordinate(green, x, y)));
                        let rank = usize::from(t.rank[c][(y % 6) * 6 + x % 6]);
                        assert!(rank < t.per_row[c]);
                        assert!(columns.insert((y, x / 6 * t.per_row[c] + rank)));
                        // The slots hold exactly the same-colour sites within the
                        // radius, each in the slot of its lattice step, and the
                        // relation is symmetric.
                        let steps = &t.steps[c][(y % 6) * 6 + x % 6];
                        let mut expected: Vec<(isize, isize)> = Vec::new();
                        for dy in -3isize..=3 {
                            for dx in -3isize..=3 {
                                let (xx, yy) =
                                    (x.wrapping_add_signed(dx), y.wrapping_add_signed(dy));
                                if (dx, dy) != (0, 0)
                                    && dx * dx + dy * dy <= r2
                                    && color(xx, yy) == c
                                {
                                    expected.push((dx, dy));
                                }
                            }
                        }
                        let mut held: Vec<_> = steps.iter().flatten().copied().collect();
                        held.sort_unstable();
                        expected.sort_unstable();
                        assert_eq!(held, expected);
                        assert_eq!(held.len(), if green { 4 } else { 5 });
                        for (k, step) in steps.iter().enumerate() {
                            let Some((dx, dy)) = *step else { continue };
                            let (xx, yy) = (x.wrapping_add_signed(dx), y.wrapping_add_signed(dy));
                            let (a, b) = (coordinate(green, x, y), coordinate(green, xx, yy));
                            assert_eq!(laplacian::direction(b[0] - a[0], b[1] - a[1]), Some(k));
                            let back = &t.steps[c][(yy % 6) * 6 + xx % 6];
                            assert!(back.contains(&Some((-dx, -dy))));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn layouts_without_distinct_lattice_steps_are_refused() {
        // Two horizontally adjacent reds share (x/2, y/2) at some phase.
        let mut colors = layouts()[0];
        let (x, y) = (0..36)
            .map(|p| (p % 6, p / 6))
            .find(|&(x, y)| colors[y][x] == 0 && x + 1 < 6 && colors[y][x + 1] == 1)
            .unwrap();
        colors[y][x + 1] = 0;
        assert!(Tables::new(&colors).is_err());
        // A 3x3 window without blue.
        let mut colors = layouts()[0];
        for row in colors.iter_mut().take(3) {
            for c in row.iter_mut().take(3) {
                if *c == 2 {
                    *c = 1;
                }
            }
        }
        assert!(Tables::new(&colors).is_err());
    }

    fn frame(
        w: usize,
        h: usize,
        value: impl Fn(usize, usize, usize) -> f32 + Sync,
    ) -> CfaImage<Linear> {
        let p = XTransPattern::from_name(FUJI).unwrap();
        CfaImage::new(
            Plane::from_fn(Size::new(w, h).unwrap(), |x, y| {
                value(x, y, p.channel(x, y))
            }),
            p,
        )
        .unwrap()
    }
    const W: usize = 330;
    const H: usize = 300;
    /// MIN of a clipped frame replaced by `field`, notched over its whole
    /// window or only around a hot square.
    fn notched(field: &dyn Fn(usize, usize) -> f32, hot: Option<[usize; 2]>) -> Vec<f32> {
        let (w, h) = (W, H);
        // `hot` is lower-left, like MIN; the frame is stored top-down.
        let image = frame(w, h, |x, y, _| match hot {
            Some([hx, hy])
                if !(hx..hx + 4).contains(&x) || !(hy..hy + 4).contains(&(h - 1 - y)) =>
            {
                0.5
            }
            _ => 1.,
        });
        let view = View::new(&image, crate::image::Rect::full(image.size()));
        let window = Rect {
            x: [0, w - 1],
            y: [0, h - 1],
        };
        let mut minimum = Minimum::new(&view, window);
        for y in 0..h {
            for x in 0..w {
                let i = minimum.index(x, y);
                minimum.data[i] = field(x, y);
            }
        }
        notch(&view, &mut minimum, [0.96; 3]);
        minimum.data
    }
    /// Peak-to-peak of the per-phase mean log2 ratio, away from the borders.
    fn ripple(a: &[f32], b: &[f32]) -> f32 {
        let (w, h) = (W, H);
        let mut sum = [0f64; 36];
        let mut n = [0f64; 36];
        for y in 30..h - 30 {
            for x in 30..w - 30 {
                let i = y * w + x;
                sum[(y % 6) * 6 + x % 6] += f64::from((a[i] / b[i]).log2());
                n[(y % 6) * 6 + x % 6] += 1.;
            }
        }
        let means: Vec<f64> = (0..36).map(|p| sum[p] / n[p]).collect();
        let max = means.iter().copied().fold(f64::MIN, f64::max);
        let min = means.iter().copied().fold(f64::MAX, f64::min);
        (max - min) as f32
    }

    #[test]
    fn the_notch_removes_a_small_tile_pattern_and_keeps_larger_texture() {
        let smooth = |x: usize, y: usize| 0.4 + 0.002 * x as f32 + 0.001 * y as f32;
        let pattern = |x: usize, y: usize| [1., -1., 0.5, -0.5, 0., 0.25][(x + 2 * y) % 6];
        for (amplitude, kept) in [(0.004f32, false), (0.05, true)] {
            let field = |x: usize, y: usize| smooth(x, y) * (amplitude * pattern(x, y)).exp2();
            let out = notched(&field, None);
            let truth: Vec<f32> = (0..H)
                .flat_map(|y| (0..W).map(move |x| smooth(x, y)))
                .collect();
            let before: Vec<f32> = (0..H)
                .flat_map(|y| (0..W).map(move |x| field(x, y)))
                .collect();
            let (left, had) = (ripple(&out, &truth), ripple(&before, &truth));
            if kept {
                // At most 0.01 stops per photosite is removed.
                assert!(left >= had - 2. * NOTCH_LIMIT - 1e-4, "{left} {had}");
            } else {
                assert!(left < 0.1 * had, "{left} {had}");
            }
        }
        // A smooth field is left alone.
        let out = notched(&smooth, None);
        for y in 30..H - 30 {
            for x in 30..W - 30 {
                assert!((out[y * W + x] / smooth(x, y) - 1.).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn zero_min_neither_weighs_in_the_notch_nor_is_corrected() {
        let smooth = |x: usize, y: usize| 0.4 + 0.002 * x as f32 + 0.001 * y as f32;
        let pattern = |x: usize, y: usize| [1., -1., 0.5, -0.5, 0., 0.25][(x + 2 * y) % 6];
        let hole = |x: usize, y: usize| (150..170).contains(&x) && (140..160).contains(&y);
        let field = |x: usize, y: usize| {
            if hole(x, y) {
                0.
            } else {
                smooth(x, y) * (0.004f32 * pattern(x, y)).exp2()
            }
        };
        let out = notched(&field, None);
        // Per-phase residual next to the hole, valid photosites only.
        let mut sum = [0f64; 36];
        let mut n = [0f64; 36];
        for y in 125..175 {
            for x in 135..185 {
                let v = out[y * W + x];
                if hole(x, y) {
                    assert_eq!(v, 0.);
                    continue;
                }
                let p = (y % 6) * 6 + x % 6;
                sum[p] += f64::from((v / smooth(x, y)).log2());
                n[p] += 1.;
            }
        }
        let means: Vec<f64> = (0..36).map(|p| sum[p] / n[p]).collect();
        let spread = means.iter().copied().fold(f64::MIN, f64::max)
            - means.iter().copied().fold(f64::MAX, f64::min);
        // The pattern spans 0.008 stops peak-to-peak.
        assert!(spread < 0.0008, "{spread}");
    }
    #[test]
    fn a_partial_notch_equals_the_whole_frame_notch_where_min_is_read() {
        let field = |x: usize, y: usize| {
            (0.3 + 0.001 * (x * y % 97) as f32)
                * (0.004f32 * [1., -1., 0.5, -0.5, 0., 0.3][x % 6]).exp2()
        };
        let whole = notched(&field, None);
        for hot in [[150, 140], [1, 2], [W - 4, H - 4]] {
            let part = notched(&field, Some(hot));
            // MIN is read within the dome's reach of a sample above its
            // threshold; there the partial notch is the whole one.
            for y in hot[1].saturating_sub(3)..(hot[1] + 7).min(H) {
                for x in hot[0].saturating_sub(3)..(hot[0] + 7).min(W) {
                    let i = y * W + x;
                    assert_eq!(part[i].to_bits(), whole[i].to_bits(), "{hot:?} ({x},{y})");
                }
            }
            // Far away, MIN is untouched.
            let far = if hot[0] > W / 2 { 0 } else { W - 1 };
            assert_eq!(part[far], field(far, 0));
        }
    }

    fn levels(values: impl Fn(usize, usize, usize) -> f32 + Sync, clips: [f32; 3]) -> [f32; 3] {
        let image = frame(97, 89, values);
        let view = View::new(&image, crate::image::Rect::full(image.size()));
        summarize(&view, clips.map(|c| LOW * c), clips).levels(clips)
    }

    #[test]
    fn a_lower_threshold_does_not_hide_the_plateau() {
        // Blue saturates at 0.985 inside a soft falloff that spends most of
        // its samples between 0.75 and 0.96 of the reference.
        let clipped = |x: usize, y: usize| (30..60).contains(&x) && (25..55).contains(&y);
        let falloff = |x: usize, y: usize| (20..70).contains(&x) && (10..60).contains(&y);
        let image = frame(97, 89, |x, y, c| {
            if clipped(x, y) && c == 2 {
                0.985
            } else if falloff(x, y) {
                0.76 + 0.004 * ((x * 7 + y * 3) % 50) as f32
            } else {
                0.3
            }
        });
        let view = View::new(&image, crate::image::Rect::full(image.size()));
        for threshold in [0.96, 0.75] {
            let found = summarize(&view, [threshold; 3], [1.; 3]).levels([1.; 3]);
            assert!((found[2] - 0.985).abs() < 2e-4, "{threshold}: {found:?}");
        }
    }
    #[test]
    fn the_plateau_is_measured_below_the_reference_and_never_above_it() {
        let clipped = |x: usize, y: usize| (20..70).contains(&x) && (10..60).contains(&y);
        let scene = |x: usize, y: usize| 0.3 + 0.004 * ((x * 7 + y * 3) % 50) as f32;
        // Blue saturates at 0.985, green at 1.0; red is not clipped.
        let found = levels(
            |x, y, c| {
                if clipped(x, y) && c > 0 {
                    [1., 1., 0.985][c]
                } else {
                    scene(x, y)
                }
            },
            [1.; 3],
        );
        assert_eq!(found[0], 1.);
        assert!((found[1] - 1.).abs() < 2e-4, "{found:?}");
        assert!((found[2] - 0.985).abs() < 2e-4, "{found:?}");
        // Above the reference: the reference.
        let found = levels(
            |x, y, _| if clipped(x, y) { 1.1 } else { scene(x, y) },
            [1.; 3],
        );
        assert_eq!(found, [1.; 3]);
        // Below the floor: a flat unclipped area, not a plateau.
        let found = levels(
            |x, y, c| {
                if clipped(x, y) && c > 0 {
                    [1., 0.97, 0.975][c]
                } else {
                    scene(x, y)
                }
            },
            [1.; 3],
        );
        assert_eq!(found, [1.; 3]);
        // Inert without a plateau: samples spread over the threshold band,
        // too few samples, or a cluster that is not the majority.
        let spread = levels(
            |x, y, _| {
                if clipped(x, y) {
                    0.965 + 0.0007 * ((x * 13 + y * 7) % 50) as f32
                } else {
                    scene(x, y)
                }
            },
            [1.; 3],
        );
        assert_eq!(spread, [1.; 3]);
        let few = levels(
            |x, y, _| if x < 4 && y < 4 { 0.98 } else { scene(x, y) },
            [1.; 3],
        );
        assert_eq!(few, [1.; 3]);
        let minority = levels(
            |x, y, _| {
                if clipped(x, y) {
                    if x < 30 {
                        0.98
                    } else {
                        0.965 + 0.0004 * (x % 20) as f32
                    }
                } else {
                    scene(x, y)
                }
            },
            [1.; 3],
        );
        assert_eq!(minority, [1.; 3]);
        // A hot pixel past the histogram, and a sparse tail above the
        // plateau, do not hide it.
        let plateau = |x: usize, y: usize, c: usize| {
            if !clipped(x, y) || c == 0 {
                scene(x, y)
            } else if x == 21 && y == 11 {
                1.6
            } else if (x * 31 + y * 17).is_multiple_of(300) {
                0.99 + 0.0004 * (x % 50) as f32
            } else {
                0.985
            }
        };
        let found = levels(plateau, [1.; 3]);
        assert!((found[1] - 0.985).abs() < 2e-4, "{found:?}");
        assert!((found[2] - 0.985).abs() < 2e-4, "{found:?}");
        // Per-colour references scale the search.
        let found = levels(
            |x, y, c| {
                if clipped(x, y) {
                    [0.5, 0.495, 0.8][c]
                } else {
                    0.1
                }
            },
            [0.5, 0.5, 0.8],
        );
        assert!(
            (found[0] - 0.5).abs() < 1e-4 && (found[1] - 0.495).abs() < 1e-4,
            "{found:?}"
        );
        assert!((found[2] - 0.8).abs() < 1e-4, "{found:?}");
    }
}
