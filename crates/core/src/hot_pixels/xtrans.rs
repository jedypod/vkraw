//! The X-Trans form: the Bayer method over per-tile-phase tables. X-Trans
//! neighbourhoods are not point-symmetric and a red or blue photosite has one
//! same-colour site within distance 2, so each of the 36 phases lists its own
//! neighbours, and the colour-difference guide tests one line direction at a
//! time (docs/src/internals/optical-internals.md).
use super::{guide_gain, mn, mx, outside};
use crate::image::{Rect, XTransPattern};
use anyhow::{Result, ensure};
use rayon::prelude::*;

type Offset = (isize, isize);

/// The guide's line directions: 0, 90, 45 and 135 degrees.
const DIRECTIONS: [Offset; 4] = [(1, 0), (0, 1), (1, 1), (1, -1)];
/// Steps along each direction searched for a same-colour neighbour.
const LINE_REACH: isize = 3;
/// Steps along each direction searched for a guide green.
const GREEN_REACH: isize = 2;
/// Farthest sample read: a neighbour's guide green.
const REACH: usize = (LINE_REACH + GREEN_REACH) as usize;
const ROWS: usize = 2 * REACH + 1;

/// Green along a line through a site, interpolated from its nearest green on
/// either side: `plus` (along the direction) moved `t` of the way to `minus`,
/// exact when the two agree.
#[derive(Clone, Copy)]
struct Line {
    plus: Offset,
    minus: Offset,
    t: f32,
}

/// One tile phase.
struct Site {
    neighbours: Vec<Offset>,
    /// Red and blue: green along each of `DIRECTIONS`.
    lines: Option<[Line; 4]>,
}

/// The 36 phases, indexed `y * 6 + x`.
fn sites(pattern: XTransPattern) -> Result<Vec<Site>> {
    (0..36).map(|i| site(pattern, i % 6, i / 6)).collect()
}

fn site(pattern: XTransPattern, x: usize, y: usize) -> Result<Site> {
    let at = |(dx, dy): Offset| {
        pattern.channel(
            (x as isize + dx).rem_euclid(6) as usize,
            (y as isize + dy).rem_euclid(6) as usize,
        )
    };
    let colour = at((0, 0));
    // Red and blue: the block partner and four knight's moves. A green on a
    // block corner: the six greens within 2. A block-centre green: its diagonals.
    let centre = colour == 1
        && [(1, 0), (-1, 0), (0, 1), (0, -1)]
            .map(at)
            .iter()
            .all(|&c| c != 1);
    let radius2 = match (colour, centre) {
        (1, true) => 2,
        (1, false) => 4,
        _ => 5,
    };
    let mut neighbours: Vec<Offset> = (-2..=2)
        .flat_map(|dy| (-2..=2).map(move |dx| (dx, dy)))
        .filter(|&(dx, dy)| {
            (dx, dy) != (0, 0) && dx * dx + dy * dy <= radius2 && at((dx, dy)) == colour
        })
        .collect();
    // The nearest same-colour site on each side of every line direction, so a
    // one-photosite line through the site always reaches one of its neighbours.
    for (dx, dy) in DIRECTIONS {
        for side in [1, -1] {
            let nearest = (1..=LINE_REACH)
                .map(|k| (side * k * dx, side * k * dy))
                .find(|&d| at(d) == colour);
            if let Some(d) = nearest.filter(|d| !neighbours.contains(d)) {
                neighbours.push(d);
            }
        }
    }
    ensure!(
        !neighbours.is_empty(),
        "X-Trans site ({x},{y}) has no same-colour neighbour"
    );
    let lines = if colour == 1 {
        None
    } else {
        let mut lines = [Line {
            plus: (0, 0),
            minus: (0, 0),
            t: 0.,
        }; 4];
        for (line, (dx, dy)) in lines.iter_mut().zip(DIRECTIONS) {
            let nearest =
                |side: isize| (1..=GREEN_REACH).find(|&k| at((side * k * dx, side * k * dy)) == 1);
            let (Some(a), Some(b)) = (nearest(1), nearest(-1)) else {
                anyhow::bail!(
                    "X-Trans site ({x},{y}) has no green on both sides along ({dx},{dy})"
                );
            };
            *line = Line {
                plus: (a * dx, a * dy),
                minus: (-b * dx, -b * dy),
                t: a as f32 / (a + b) as f32,
            };
        }
        Some(lines)
    };
    Ok(Site { neighbours, lines })
}

/// An index outside the image moves one tile inwards: the same tile phase, and
/// as every offset is under 6, never the site itself. X-Trans images are at
/// least one tile in each direction.
#[inline(always)]
fn inward(i: usize, d: isize, n: usize) -> usize {
    let j = i as isize + d;
    (if j < 0 {
        j + 6
    } else if j >= n as isize {
        j - 6
    } else {
        j
    }) as usize
}

/// A flagged red or blue site at (x, y) with neighbour bounds `lo`/`hi`: does a
/// line of green through it, in any one direction, predict its value from the
/// neighbours? The guide only widens the bounds.
fn guided(
    sites: &[Site],
    (x, y): (usize, usize),
    at: impl Fn(isize, isize) -> f32,
    (mut lo, mut hi): (f32, f32),
    threshold: f32,
) -> f32 {
    let phase = |dx: isize, dy: isize| {
        ((y as isize + dy).rem_euclid(6) * 6 + (x as isize + dx).rem_euclid(6)) as usize
    };
    let site = &sites[phase(0, 0)];
    let green = |(sx, sy): Offset, line: Line| {
        let plus = at(sx + line.plus.0, sy + line.plus.1);
        plus + line.t * (at(sx + line.minus.0, sy + line.minus.1) - plus)
    };
    let line_at = |d: Offset, direction: usize| match &sites[phase(d.0, d.1)].lines {
        Some(lines) => green(d, lines[direction]),
        None => unreachable!("red and blue neighbours are red and blue"),
    };
    let Some(lines) = &site.lines else {
        unreachable!("only red and blue sites are guided")
    };
    for (direction, &line) in lines.iter().enumerate() {
        let gc = green((0, 0), line);
        let (mut sv, mut sg) = (0., 0.);
        for &(dx, dy) in &site.neighbours {
            sv += at(dx, dy);
            sg += line_at((dx, dy), direction);
        }
        let k = guide_gain(sv, sg);
        for &(dx, dy) in &site.neighbours {
            let p = at(dx, dy) + k * (gc - line_at((dx, dy), direction));
            hi = mx(hi, p);
            lo = mn(lo, p);
        }
    }
    outside(at(0, 0), lo, hi, threshold)
}

/// Repairs `area` of `output`, a copy of `samples` with row stride `stride`;
/// `pattern` is relative to the area's origin. Each row runs as six stride-6
/// passes, one per tile column, so a pass has fixed neighbour taps. Areas
/// smaller than one tile pass through.
pub(super) fn filter(
    samples: &[f32],
    stride: usize,
    area: Rect,
    pattern: XTransPattern,
    settings: super::Settings,
    output: &mut [f32],
) -> Result<()> {
    if area.width < 6 || area.height < 6 {
        return Ok(());
    }
    let threshold = settings.threshold;
    let sites = sites(pattern)?;
    let width = area.width;
    output
        .par_chunks_mut(stride)
        .skip(area.y)
        .take(area.height)
        .enumerate()
        .for_each(|(y, row)| {
            let row = &mut row[area.x..area.x + width];
            let rows: [&[f32]; ROWS] = std::array::from_fn(|j| {
                let start = (area.y + inward(y, j as isize - REACH as isize, area.height)) * stride
                    + area.x;
                &samples[start..start + width]
            });
            let row_at = |dy: isize| rows[(dy + REACH as isize) as usize];
            let mut taps: Vec<(&[f32], isize)> = Vec::new();
            for column in 0..6 {
                let site = &sites[(y % 6) * 6 + column];
                taps.clear();
                taps.extend(site.neighbours.iter().map(|&(dx, dy)| (row_at(dy), dx)));
                for x in (column..width).step_by(6) {
                    let interior = x >= REACH && x + REACH < width;
                    let (mut hi, mut lo) = (f32::NEG_INFINITY, f32::INFINITY);
                    for &(r, dx) in &taps {
                        let n = if interior {
                            r[(x as isize + dx) as usize]
                        } else {
                            r[inward(x, dx, width)]
                        };
                        hi = mx(hi, n);
                        lo = mn(lo, n);
                    }
                    let v = rows[REACH][x];
                    let baseline = outside(v, lo, hi, threshold);
                    row[x] = if settings.color_difference && site.lines.is_some() && baseline != v {
                        let at = |dx, dy| row_at(dy)[inward(x, dx, width)];
                        guided(&sites, (x, y), at, (lo, hi), threshold)
                    } else {
                        baseline
                    };
                }
            }
        });
    Ok(())
}
