//! Weighted graph-Laplacian Dirichlet solves on compact lattices: one-RHS
//! symmetric Galerkin multigrid-PCG, shared by the CPU solver and devices.
//!
//! Aggregate 2x2 cells; restrict by sums and prolong by injection (P transpose).
//! Two weighted-Jacobi sweeps before AND after coarse correction make the
//! preconditioner symmetric. A terminal <=64-row Cholesky inverse is reused.
//! Pre-smoothing always starts from zero, so its first sweep needs no product.
//!
//! Float32 throughout: match CFA/pipeline and device storage, without a hidden
//! float64 solve. CPU/GPU reduction order may differ; retain the best true
//! residual iterate rather than promising bit-identical solver trajectories.
//!
//! Every level shares one flat, globally indexed structure-of-arrays layout:
//! device backends upload these vectors unchanged. Structured lattices use four
//! axial neighbor slots; directional ones (irregular X-Trans colour lattices)
//! add four diagonal slots in `column_hi`/`weight_hi` (see [`Row`]).
use anyhow::{Result, ensure};
use rayon::prelude::*;

/// Absent neighbor or child.
pub const NONE: i32 = -1;
/// Coarsening stops at or below this many rows; that level is inverted densely.
pub const TERMINAL_ROWS: usize = 64;
/// Smallest level range split across Rayon workers. Element results do not
/// depend on the split, so outputs are independent of worker count.
const PARALLEL_ROWS: usize = 4096;
/// Fixed reduction chunk: dot products are deterministic for any worker count.
const REDUCTION_CHUNK: usize = 8192;

/// Iteration cap and normalized residual tolerance: budgets, not a promise of
/// full convergence. Reaching the cap returns the best finite iterate.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub max_iterations: u32,
    pub tolerance: f32,
    /// Stop when the true residual exceeds eight times the best one. Ratio
    /// solves start near their answer and keep it; a Poisson solve started
    /// from zero can grow its residual before converging and must not.
    pub guard: bool,
}

/// Neighbor slots of a directional row: the four axial steps, then the four
/// diagonal ones.
pub const SLOTS: usize = 8;
/// Slot of a lattice step with both components in -1..=1, not both zero:
/// (-1,0), (1,0), (0,-1), (0,1), then (-1,-1), (1,-1), (-1,1), (1,1).
pub fn direction(dx: i32, dy: i32) -> Option<usize> {
    Some(match (dx, dy) {
        (-1, 0) => 0,
        (1, 0) => 1,
        (0, -1) => 2,
        (0, 1) => 3,
        (-1, -1) => 4,
        (1, -1) => 5,
        (-1, 1) => 6,
        (1, 1) => 7,
        _ => return None,
    })
}

/// One fine row: positive diagonal minus neighbor conductances.
///
/// Structured rows (`N = 4`, [`Hierarchy::new`]): neighbor slot `k` must step
/// in the same lattice direction for every row, so that 2x2 aggregation keeps
/// each slot pointing at one coarse neighbor. Directional rows (`N = SLOTS`,
/// [`Hierarchy::new_directional`]): slot `k` holds the neighbor whose lattice
/// coordinates differ by the step [`direction`] maps to `k`. Every edge is then
/// a king move between distinct coordinates, and so is every coarse edge,
/// because `|a/2 - b/2| <= 1` whenever `|a - b| <= 1`; aggregation recomputes
/// the coarse slot from the coarse coordinates.
#[derive(Clone, Debug)]
pub struct Row<const N: usize = 4> {
    pub diagonal: f32,
    pub column: [i32; N],
    pub weight: [f32; N],
}
impl<const N: usize> Default for Row<N> {
    fn default() -> Self {
        Self {
            diagonal: 0.,
            column: [NONE; N],
            weight: [0.; N],
        }
    }
}

/// The fine system and its Galerkin hierarchy.
#[derive(Clone, Debug, Default)]
pub struct Hierarchy {
    /// Level `k` occupies rows `offsets[k]..offsets[k + 1]`; level 0 is fine.
    pub offsets: Vec<usize>,
    pub diagonal: Vec<f32>,
    /// Global rows on the same level, or NONE.
    pub column: Vec<[i32; 4]>,
    pub weight: Vec<[f32; 4]>,
    /// Diagonal slots 4..8 of every row of a directional hierarchy, on every
    /// level; empty for structured hierarchies.
    pub column_hi: Vec<[i32; 4]>,
    pub weight_hi: Vec<[f32; 4]>,
    /// Coarse rows only, indexed by `row - offsets[1]`: global finer rows in
    /// 2x2 cell order, or NONE. Each finer row has exactly one parent.
    pub children: Vec<[i32; 4]>,
    /// Dense row-major inverse of the coarsest level.
    pub inverse: Vec<f32>,
    pub rhs: Vec<f32>,
    /// Initial value of every unknown, unless `start` is set.
    pub initial: f32,
    /// Optional per-row initial values of the fine level; empty uses `initial`.
    pub start: Vec<f32>,
    /// Residual tolerances are relative to this positive scale.
    pub scale: f32,
}

impl Hierarchy {
    /// Structured rows; `xy` are nonnegative lattice coordinates of the fine
    /// rows.
    pub fn new(
        rows: Vec<Row>,
        xy: Vec<[i32; 2]>,
        rhs: Vec<f32>,
        initial: f32,
        scale: f32,
    ) -> Result<Self> {
        Self::from_rows(rows, xy, rhs, initial, scale)
    }
    /// Directional rows (see [`Row`]); the edges are checked.
    pub fn new_directional(
        rows: Vec<Row<SLOTS>>,
        xy: Vec<[i32; 2]>,
        rhs: Vec<f32>,
        initial: f32,
        scale: f32,
    ) -> Result<Self> {
        Self::from_rows(rows, xy, rhs, initial, scale)
    }
    /// [`Self::new`] for 4-slot rows, [`Self::new_directional`] for 8.
    pub fn from_rows<const N: usize>(
        rows: Vec<Row<N>>,
        xy: Vec<[i32; 2]>,
        rhs: Vec<f32>,
        initial: f32,
        scale: f32,
    ) -> Result<Self> {
        ensure!(N == 4 || N == SLOTS, "Laplacian rows have 4 or 8 slots");
        let directional = N == SLOTS;
        let n = rows.len();
        ensure!(
            n > 0 && xy.len() == n && rhs.len() == n,
            "invalid Laplacian system"
        );
        ensure!(
            xy.iter().all(|p| p[0] >= 0 && p[1] >= 0),
            "negative Laplacian lattice coordinate"
        );
        if directional {
            for (i, row) in rows.iter().enumerate() {
                for (k, &c) in row.column.iter().enumerate() {
                    if c >= 0 {
                        let (a, b) = (xy[i], xy[c as usize]);
                        ensure!(
                            direction(b[0] - a[0], b[1] - a[1]) == Some(k),
                            "directional Laplacian row {i} slot {k} is not its lattice step"
                        );
                    }
                }
            }
        }
        let quad = |v: &[i32], at: usize| [v[at], v[at + 1], v[at + 2], v[at + 3]];
        let quadf = |v: &[f32], at: usize| [v[at], v[at + 1], v[at + 2], v[at + 3]];
        let mut h = Self {
            offsets: vec![0, n],
            diagonal: rows.iter().map(|r| r.diagonal).collect(),
            column: rows.iter().map(|r| quad(&r.column, 0)).collect(),
            weight: rows.iter().map(|r| quadf(&r.weight, 0)).collect(),
            rhs,
            initial,
            scale: scale.max(1.),
            ..Default::default()
        };
        if directional {
            h.column_hi = rows.iter().map(|r| quad(&r.column, 4)).collect();
            h.weight_hi = rows.iter().map(|r| quadf(&r.weight, 4)).collect();
        }
        drop(rows);
        let mut xy = xy;
        // Dense coarse-cell lookup, reused for every level. Coordinates halve
        // each level, so the first coarse level's bounding box is the largest.
        let mut grid: Vec<i32> = Vec::new();
        while h.level_len(h.levels() - 1) > TERMINAL_ROWS {
            xy = h.coarsen(&xy, &mut grid);
        }
        drop(grid);
        h.invert_terminal()?;
        Ok(h)
    }
    /// Start each fine row at its own value instead of the shared `initial`.
    pub fn with_start(mut self, start: Vec<f32>) -> Result<Self> {
        ensure!(
            start.len() == self.rhs.len() && start.iter().all(|v| v.is_finite()),
            "invalid Laplacian start vector"
        );
        self.start = start;
        Ok(self)
    }
    pub fn levels(&self) -> usize {
        self.offsets.len() - 1
    }
    pub fn rows(&self) -> usize {
        self.diagonal.len()
    }
    fn level_len(&self, k: usize) -> usize {
        self.offsets[k + 1] - self.offsets[k]
    }
    /// Coarse-cell lookup entries for a fine lattice bounding box.
    pub fn grid_cells(width: usize, height: usize) -> usize {
        width.div_ceil(2).saturating_mul(height.div_ceil(2))
    }
    fn coarsen(&mut self, xy: &[[i32; 2]], grid: &mut Vec<i32>) -> Vec<[i32; 2]> {
        let fine = self.offsets[self.levels() - 1];
        let start = self.rows();
        let width = xy.iter().map(|p| p[0] as usize).max().unwrap() / 2 + 1;
        let height = xy.iter().map(|p| p[1] as usize).max().unwrap() / 2 + 1;
        grid.clear();
        grid.resize(width * height, NONE);
        // First-encounter numbering in fine-row order, as the accepted model.
        let mut coarse_xy = Vec::new();
        let mut children = Vec::new();
        let mut parent = Vec::with_capacity(xy.len());
        for (i, &[x, y]) in xy.iter().enumerate() {
            let q = [x / 2, y / 2];
            let cell = &mut grid[q[1] as usize * width + q[0] as usize];
            if *cell == NONE {
                *cell = coarse_xy.len() as i32;
                coarse_xy.push(q);
                children.push([NONE; 4]);
            }
            let j = *cell as usize;
            parent.push(j);
            children[j][((y & 1) * 2 + (x & 1)) as usize] = (fine + i) as i32;
        }
        // Galerkin P^T A P. Each coarse row accumulates its children in
        // ascending fine order, reproducing a sequential fine-row sweep.
        // Structured rows keep slot k; directional rows take the slot of the
        // coarse step (see `Row`).
        if self.directional() {
            let coarse = self.galerkin_directional(&children, &parent, &coarse_xy, fine, start);
            for (d, c, w) in coarse {
                self.diagonal.push(d);
                self.column.push([c[0], c[1], c[2], c[3]]);
                self.weight.push([w[0], w[1], w[2], w[3]]);
                self.column_hi.push([c[4], c[5], c[6], c[7]]);
                self.weight_hi.push([w[4], w[5], w[6], w[7]]);
            }
        } else {
            let (diagonal, column, weight) = (&self.diagonal, &self.column, &self.weight);
            let coarse: Vec<(f32, [i32; 4], [f32; 4])> = children
                .par_iter()
                .with_min_len(PARALLEL_ROWS)
                .enumerate()
                .map(|(j, cell)| {
                    let mut members = *cell;
                    members.sort_unstable();
                    let mut d = 0f32;
                    let mut c = [NONE; 4];
                    let mut w = [0f32; 4];
                    for &i in members.iter().filter(|&&i| i >= 0) {
                        let i = i as usize;
                        d += diagonal[i];
                        for k in 0..4 {
                            let neighbor = column[i][k];
                            if neighbor < 0 {
                                continue;
                            }
                            let jj = parent[neighbor as usize - fine];
                            if jj == j {
                                d -= weight[i][k];
                            } else {
                                c[k] = (start + jj) as i32;
                                w[k] += weight[i][k];
                            }
                        }
                    }
                    (d, c, w)
                })
                .collect();
            for (d, c, w) in coarse {
                self.diagonal.push(d);
                self.column.push(c);
                self.weight.push(w);
            }
        }
        self.children.extend(children);
        self.offsets.push(self.rows());
        coarse_xy
    }
    /// Directional Galerkin rows. A coarse edge sums up to four fine edges
    /// (axial steps: two axial and two diagonal). Both of its rows add them in
    /// the same order, by fine edge, so the coarse matrix stays exactly
    /// symmetric; the diagonal keeps the sequential fine-row sweep.
    #[allow(clippy::type_complexity)]
    fn galerkin_directional(
        &self,
        children: &[[i32; 4]],
        parent: &[usize],
        coarse_xy: &[[i32; 2]],
        fine: usize,
        start: usize,
    ) -> Vec<(f32, [i32; SLOTS], [f32; SLOTS])> {
        children
            .par_iter()
            .with_min_len(PARALLEL_ROWS)
            .enumerate()
            .map(|(j, cell)| {
                let mut members = *cell;
                members.sort_unstable();
                let mut d = 0f32;
                let mut c = [NONE; SLOTS];
                // Per coarse slot, its fine edges (low, high row) and weights:
                // at most four cross between two adjacent cells.
                let mut edges = [[((usize::MAX, usize::MAX), 0f32); 4]; SLOTS];
                let mut count = [0usize; SLOTS];
                for &i in members.iter().filter(|&&i| i >= 0) {
                    let i = i as usize;
                    d += self.diagonal[i];
                    for k in 0..SLOTS {
                        let (neighbor, weight) = self.slot(i, k);
                        if neighbor < 0 {
                            continue;
                        }
                        let jj = parent[neighbor as usize - fine];
                        if jj == j {
                            d -= weight;
                        } else {
                            let (a, b) = (coarse_xy[j], coarse_xy[jj]);
                            let kk = direction(b[0] - a[0], b[1] - a[1])
                                .expect("aggregated king moves stay king moves");
                            c[kk] = (start + jj) as i32;
                            let n = neighbor as usize;
                            edges[kk][count[kk]] = ((i.min(n), i.max(n)), weight);
                            count[kk] += 1;
                        }
                    }
                }
                let w = std::array::from_fn(|k| {
                    let e = &mut edges[k][..count[k]];
                    e.sort_unstable_by_key(|&(edge, _)| edge);
                    e.iter().fold(0f32, |sum, &(_, weight)| sum + weight)
                });
                (d, c, w)
            })
            .collect()
    }
    fn invert_terminal(&mut self) -> Result<()> {
        let k = self.levels() - 1;
        let base = self.offsets[k];
        let n = self.level_len(k);
        let mut l = vec![0.; n * n];
        for i in 0..n {
            l[i * n + i] = self.diagonal[base + i];
            for k in 0..SLOTS {
                let (c, w) = self.slot(base + i, k);
                if c >= 0 {
                    l[i * n + c as usize - base] -= w;
                }
            }
        }
        for i in 0..n {
            for j in 0..=i {
                let mut v = l[i * n + j];
                for k in 0..j {
                    v -= l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    ensure!(v > 0. && v.is_finite(), "singular Laplacian coarse matrix");
                    l[i * n + j] = v.sqrt();
                } else {
                    l[i * n + j] = v / l[j * n + j];
                }
            }
        }
        self.inverse = vec![0.; n * n];
        let mut v = vec![0.; n];
        for col in 0..n {
            v.fill(0.);
            v[col] = 1.;
            for i in 0..n {
                for j in 0..i {
                    v[i] -= l[i * n + j] * v[j];
                }
                v[i] /= l[i * n + i];
            }
            for i in (0..n).rev() {
                for j in i + 1..n {
                    v[i] -= l[j * n + i] * v[j];
                }
                v[i] /= l[i * n + i];
            }
            for (i, &value) in v.iter().enumerate() {
                self.inverse[i * n + col] = value;
            }
        }
        Ok(())
    }

    /// Whether rows use the diagonal slots 4..8 (X-Trans RHI).
    pub fn directional(&self) -> bool {
        !self.column_hi.is_empty()
    }
    /// Neighbor slot `k` of global row `i`: column (or NONE) and weight.
    pub fn slot(&self, i: usize, k: usize) -> (i32, f32) {
        if k < 4 {
            (self.column[i][k], self.weight[i][k])
        } else if self.column_hi.is_empty() {
            (NONE, 0.)
        } else {
            (self.column_hi[i][k - 4], self.weight_hi[i][k - 4])
        }
    }
    /// Row `i` of A times `x`, where `x` holds this level from global `base`.
    fn product(&self, i: usize, x: &[f32], base: usize) -> f32 {
        let mut v = self.diagonal[i] * x[i - base];
        for k in 0..4 {
            let c = self.column[i][k];
            if c >= 0 {
                v -= self.weight[i][k] * x[c as usize - base];
            }
        }
        if !self.column_hi.is_empty() {
            for k in 0..4 {
                let c = self.column_hi[i][k];
                if c >= 0 {
                    v -= self.weight_hi[i][k] * x[c as usize - base];
                }
            }
        }
        v
    }
    fn norm(&self, r: &[f32]) -> f32 {
        // Maxima are order-independent: parallel results are exact.
        r.par_iter()
            .with_min_len(PARALLEL_ROWS)
            .zip(&self.diagonal[..r.len()])
            .map(|(v, d)| v.abs() / d)
            .reduce(|| 0., f32::max)
    }
    pub fn solve_cpu(&self, budget: Budget) -> Result<Vec<f32>> {
        ensure!(
            budget.tolerance.is_finite() && budget.tolerance > 0.,
            "Laplacian tolerance must be finite and positive"
        );
        let n = self.rhs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut x = if self.start.is_empty() {
            vec![self.initial; n]
        } else {
            self.start.clone()
        };
        let mut best = x.clone();
        let mut r = vec![0.; n];
        let mut p = vec![0.; n];
        let mut ap = vec![0.; n];
        let mut mg = Multigrid::new(self.rows());
        self.residual(&x, &mut r);
        let mut best_norm = self.norm(&r);
        let tol = budget.tolerance * self.scale;
        if best_norm > tol && budget.max_iterations > 0 {
            mg.precondition(self, &r);
            p.copy_from_slice(&mg.x[..n]);
            let mut rz = dot(&r, &mg.x[..n]);
            for iteration in 0..budget.max_iterations {
                ap.par_iter_mut()
                    .with_min_len(PARALLEL_ROWS)
                    .enumerate()
                    .for_each(|(i, v)| *v = self.product(i, &p, 0));
                let pap = dot(&p, &ap);
                if !(pap > 0. && pap.is_finite() && rz > 0. && rz.is_finite()) {
                    break;
                }
                let alpha = rz / pap;
                x.par_iter_mut()
                    .with_min_len(PARALLEL_ROWS)
                    .zip(&p)
                    .for_each(|(x, p)| *x += alpha * p);
                // True residual every step, rather than a drifting recursive
                // residual. Save the best finite estimate, not simply the last.
                self.residual(&x, &mut r);
                let norm = self.norm(&r);
                if norm.is_finite() && norm < best_norm {
                    best_norm = norm;
                    best.copy_from_slice(&x);
                }
                if !norm.is_finite()
                    || (budget.guard && norm > 8. * best_norm.max(1e-14))
                    || norm <= tol
                    || iteration + 1 == budget.max_iterations
                {
                    break;
                }
                mg.precondition(self, &r);
                let next = dot(&r, &mg.x[..n]);
                let beta = next / rz;
                rz = next;
                p.par_iter_mut()
                    .with_min_len(PARALLEL_ROWS)
                    .zip(&mg.x[..n])
                    .for_each(|(p, z)| *p = z + beta * *p);
            }
        }
        ensure!(
            best.par_iter().all(|v| v.is_finite()),
            "nonfinite Laplacian solve"
        );
        Ok(best)
    }
    fn residual(&self, x: &[f32], r: &mut [f32]) {
        r.par_iter_mut()
            .with_min_len(PARALLEL_ROWS)
            .enumerate()
            .for_each(|(i, r)| *r = self.rhs[i] - self.product(i, x, 0));
    }
}

/// Flat multigrid vectors for every level, indexed like the hierarchy.
struct Multigrid {
    x: Vec<f32>,
    rhs: Vec<f32>,
    tmp: Vec<f32>,
}
const OMEGA: f32 = 2. / 3.;
impl Multigrid {
    fn new(total: usize) -> Self {
        Self {
            x: vec![0.; total],
            rhs: vec![0.; total],
            tmp: vec![0.; total],
        }
    }
    /// One symmetric V-cycle for A z = r; z is left in `x[..n]`.
    fn precondition(&mut self, h: &Hierarchy, r: &[f32]) {
        let last = h.levels() - 1;
        let n = r.len();
        self.rhs[..n].copy_from_slice(r);
        if last == 0 {
            self.terminal(h, last);
            return;
        }
        self.smooth_from_zero(h, 0);
        for k in 0..last {
            self.sweep(h, k, false);
            self.restrict(h, k, k + 1 < last);
        }
        self.terminal(h, last);
        for k in (0..last).rev() {
            self.prolong(h, k);
            self.sweep(h, k, true);
            self.sweep(h, k, false);
        }
    }
    fn range(h: &Hierarchy, k: usize) -> std::ops::Range<usize> {
        h.offsets[k]..h.offsets[k + 1]
    }
    /// First weighted-Jacobi sweep from x = 0: tmp = w D^-1 rhs.
    fn smooth_from_zero(&mut self, h: &Hierarchy, k: usize) {
        let range = Self::range(h, k);
        let rhs = &self.rhs[range.clone()];
        let diagonal = &h.diagonal[range.clone()];
        self.tmp[range]
            .par_iter_mut()
            .with_min_len(PARALLEL_ROWS)
            .zip(rhs)
            .zip(diagonal)
            .for_each(|((t, b), d)| *t = OMEGA * b / d);
    }
    /// One weighted-Jacobi sweep: tmp from x when `to_tmp`, else x from tmp.
    fn sweep(&mut self, h: &Hierarchy, k: usize, to_tmp: bool) {
        let range = Self::range(h, k);
        let base = range.start;
        let rhs = &self.rhs[range.clone()];
        let (source, target) = if to_tmp {
            (&self.x[range.clone()], &mut self.tmp[range])
        } else {
            (&self.tmp[range.clone()], &mut self.x[range])
        };
        target
            .par_iter_mut()
            .with_min_len(PARALLEL_ROWS)
            .enumerate()
            .for_each(|(j, out)| {
                let i = base + j;
                *out = source[j] + OMEGA * (rhs[j] - h.product(i, source, base)) / h.diagonal[i];
            });
    }
    /// Sum level-`k` residuals into level `k + 1`; optionally fuse the coarse
    /// level's first zero-start sweep.
    fn restrict(&mut self, h: &Hierarchy, k: usize, smooth: bool) {
        let fine = Self::range(h, k);
        let coarse = Self::range(h, k + 1);
        let (lower, upper) = self.rhs.split_at_mut(coarse.start);
        let fine_rhs = &lower[fine.clone()];
        let fine_x = &self.x[fine.clone()];
        let base = fine.start;
        let start = coarse.start;
        let first_child = h.offsets[1];
        upper[..coarse.len()]
            .par_iter_mut()
            .with_min_len(PARALLEL_ROWS)
            .zip(&mut self.tmp[coarse])
            .enumerate()
            .for_each(|(j, (rhs, tmp))| {
                let mut v = 0.;
                for c in h.children[start + j - first_child] {
                    if c >= 0 {
                        let c = c as usize;
                        v += fine_rhs[c - base] - h.product(c, fine_x, base);
                    }
                }
                *rhs = v;
                if smooth {
                    *tmp = OMEGA * v / h.diagonal[start + j];
                }
            });
    }
    fn terminal(&mut self, h: &Hierarchy, k: usize) {
        let range = Self::range(h, k);
        let m = range.len();
        let rhs = &self.rhs[range.clone()];
        for (x, row) in self.x[range].iter_mut().zip(h.inverse.chunks_exact(m)) {
            *x = row.iter().zip(rhs).fold(0., |v, (a, b)| v + a * b);
        }
    }
    /// Inject level `k + 1` corrections into each child on level `k`.
    fn prolong(&mut self, h: &Hierarchy, k: usize) {
        let fine = Self::range(h, k);
        let coarse = Self::range(h, k + 1);
        let (lower, upper) = self.x.split_at_mut(coarse.start);
        let fine_x = &mut lower[fine.clone()];
        let first_child = h.offsets[1];
        // Each finer row has one parent, so a coarse-side scatter is race-free;
        // sequential order is irrelevant to its single addition.
        for (j, &correction) in upper[..coarse.len()].iter().enumerate() {
            for c in h.children[coarse.start + j - first_child] {
                if c >= 0 {
                    fine_x[c as usize - fine.start] += correction;
                }
            }
        }
    }
}

/// Float32 partial sums over fixed chunks, combined in chunk order.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let partial: Vec<f32> = a
        .par_chunks(REDUCTION_CHUNK)
        .zip(b.par_chunks(REDUCTION_CHUNK))
        .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a * b).sum())
        .collect();
    partial.into_iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A w x h unit-conductance lattice between fixed columns `a` (left) and
    /// `b` (right): its discrete harmonic solution is linear in x.
    fn ramp(w: usize, h: usize, a: f32, b: f32) -> Hierarchy {
        let index = |x: usize, y: usize| (y * w + x) as i32;
        let mut rows = Vec::new();
        let mut rhs = Vec::new();
        let mut xy = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let mut row = Row::default();
                let mut b_value = 0.;
                for (k, (dx, dy)) in [(-1, 0), (1, 0), (0, -1), (0, 1)].into_iter().enumerate() {
                    let (xx, yy) = (x as isize + dx, y as isize + dy);
                    if yy < 0 || yy >= h as isize {
                        continue;
                    }
                    row.diagonal += 1.;
                    if xx < 0 {
                        b_value += a;
                    } else if xx >= w as isize {
                        b_value += b;
                    } else {
                        row.column[k] = index(xx as usize, yy as usize);
                        row.weight[k] = 1.;
                    }
                }
                rows.push(row);
                rhs.push(b_value);
                xy.push([x as i32, y as i32]);
            }
        }
        Hierarchy::new(rows, xy, rhs, (a + b) / 2., a.abs().max(b.abs())).unwrap()
    }
    #[test]
    fn hierarchy_partitions_every_level_and_solves_a_ramp() {
        let (w, h) = (41, 29);
        let system = ramp(w, h, 1., 3.);
        assert!(system.levels() > 2);
        assert_eq!(system.children.len(), system.rows() - system.offsets[1]);
        for k in 1..system.levels() {
            let mut seen = vec![0; system.offsets[k] - system.offsets[k - 1]];
            for j in system.offsets[k]..system.offsets[k + 1] {
                for c in system.children[j - system.offsets[1]] {
                    if c >= 0 {
                        seen[c as usize - system.offsets[k - 1]] += 1;
                    }
                }
            }
            assert!(seen.iter().all(|&v| v == 1), "level {k}");
        }
        let x = system
            .solve_cpu(Budget {
                max_iterations: 200,
                tolerance: 1e-6,
                guard: true,
            })
            .unwrap();
        for (i, v) in x.iter().enumerate() {
            let expected = 1. + 2. * ((i % w) + 1) as f32 / (w + 1) as f32;
            assert!((v - expected).abs() < 1e-4, "{i}: {v} != {expected}");
        }
    }
    #[test]
    fn zero_iterations_return_the_initialization_and_workers_do_not_change_bits() {
        let system = ramp(53, 37, -0.5, 2.);
        let zero = system
            .solve_cpu(Budget {
                max_iterations: 0,
                tolerance: 1e-4,
                guard: true,
            })
            .unwrap();
        assert!(zero.iter().all(|&v| v == system.initial));
        let solve = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    system.solve_cpu(Budget {
                        max_iterations: 8,
                        tolerance: 1e-6,
                        guard: true,
                    })
                })
                .unwrap()
        };
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        assert_eq!(bits(solve(1)), bits(solve(7)));
    }
    #[test]
    fn a_uniform_start_vector_reproduces_the_scalar_start() {
        let system = ramp(53, 37, -0.5, 2.);
        let budget = Budget {
            max_iterations: 8,
            tolerance: 1e-6,
            guard: true,
        };
        let scalar = system.solve_cpu(budget).unwrap();
        let start = vec![system.initial; system.rhs.len()];
        let seeded = system
            .clone()
            .with_start(start)
            .unwrap()
            .solve_cpu(budget)
            .unwrap();
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&scalar), bits(&seeded));
        assert!(system.clone().with_start(vec![0.; 3]).is_err());
    }
    #[test]
    fn a_poisson_solve_from_zero_needs_no_divergence_guard() {
        // -Laplacian(x) = 1, x = 0 beyond the left and right ends (the ramp's
        // top and bottom are Neumann), started at zero: exactly
        // x_i = (i + 1)(w - i) / 2 along every row. Its residual can grow
        // before it falls, which the divergence guard would stop.
        let (w, h) = (61, 47);
        let mut system = ramp(w, h, 0., 0.);
        system.rhs = vec![1.; w * h];
        system.initial = 0.;
        let solve = |guard| {
            system
                .solve_cpu(Budget {
                    max_iterations: 64,
                    tolerance: 1e-5,
                    guard,
                })
                .unwrap()
        };
        let exact = |i: usize| ((i + 1) * (w - i)) as f32 / 2.;
        let peak = exact(w / 2);
        let free = solve(false);
        for (i, v) in free.iter().enumerate() {
            assert!((v - exact(i % w)).abs() < 1e-3 * peak, "{i}: {v}");
        }
        let guarded = solve(true);
        let error = guarded
            .iter()
            .enumerate()
            .map(|(i, v)| (v - exact(i % w)).abs())
            .fold(0f32, f32::max);
        assert!(
            error > 0.1 * peak,
            "the guard no longer stops this solve: {error}"
        );
    }
    /// A w x h king-move lattice (all eight slots) between fixed columns
    /// `a` (left) and `b` (right); unit conductances. Its harmonic solution
    /// is linear in x.
    fn king(w: usize, h: usize, a: f32, b: f32, random: bool) -> Hierarchy {
        // A symmetric, non-integer conductance per edge.
        let conductance = |p: usize, q: usize| {
            if !random {
                return 1.;
            }
            let (lo, hi) = (p.min(q) as f32, p.max(q) as f32);
            0.05 + ((lo * 12.9898 + hi * 78.233).sin() * 43758.547).rem_euclid(1.)
        };
        let mut rows = Vec::new();
        let mut rhs = Vec::new();
        let mut xy = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let mut row = Row::<SLOTS>::default();
                let mut b_value = 0.;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let Some(k) = direction(dx, dy) else { continue };
                        let (xx, yy) = (x as isize + dx as isize, y as isize + dy as isize);
                        if yy < 0 || yy >= h as isize {
                            continue;
                        }
                        if xx < 0 {
                            row.diagonal += 1.;
                            b_value += a;
                        } else if xx >= w as isize {
                            row.diagonal += 1.;
                            b_value += b;
                        } else {
                            let q = yy as usize * w + xx as usize;
                            let weight = conductance(y * w + x, q);
                            row.diagonal += weight;
                            row.column[k] = q as i32;
                            row.weight[k] = weight;
                        }
                    }
                }
                rows.push(row);
                rhs.push(b_value);
                xy.push([x as i32, y as i32]);
            }
        }
        Hierarchy::new_directional(rows, xy, rhs, (a + b) / 2., a.abs().max(b.abs())).unwrap()
    }
    #[test]
    fn a_directional_hierarchy_keeps_king_moves_and_solves_a_ramp() {
        // Random conductances: every coarse edge, a sum of up to four fine
        // edges, must be bit-identical seen from either end.
        for (w, h) in [(45, 31), (90, 70)] {
            let system = king(w, h, 1., 3., true);
            assert!(system.directional() && system.levels() > 2);
            let mut edges = 0;
            for i in system.offsets[1]..system.rows() {
                for k in 0..SLOTS {
                    let (j, wt) = system.slot(i, k);
                    if j >= 0 {
                        let back = (0..SLOTS)
                            .map(|kk| system.slot(j as usize, kk))
                            .find(|&(c, _)| c == i as i32)
                            .unwrap();
                        assert_eq!(back.1.to_bits(), wt.to_bits(), "{w}x{h} {i} {j}");
                        edges += 1;
                    }
                }
            }
            assert!(edges > 1000);
        }
        let (w, h) = (45, 31);
        let system = king(w, h, 1., 3., false);
        let x = system
            .solve_cpu(Budget {
                max_iterations: 200,
                tolerance: 1e-6,
                guard: true,
            })
            .unwrap();
        // Linear in x: a king lattice between two columns at distance w + 1.
        for (i, v) in x.iter().enumerate() {
            let expected = 1. + 2. * ((i % w) + 1) as f32 / (w + 1) as f32;
            assert!((v - expected).abs() < 1e-4, "{i}: {v} != {expected}");
        }
        // A neighbor in the wrong slot, or two steps away, is refused.
        let mut row = Row::<SLOTS> {
            diagonal: 1.,
            ..Default::default()
        };
        row.column[0] = 1;
        row.weight[0] = 1.;
        let rows = vec![
            row,
            Row::<SLOTS> {
                diagonal: 1.,
                ..Default::default()
            },
        ];
        assert!(
            Hierarchy::new_directional(rows.clone(), vec![[0, 0], [1, 0]], vec![0.; 2], 0., 1.)
                .is_err()
        );
        assert!(
            Hierarchy::new_directional(rows, vec![[2, 0], [0, 0]], vec![0.; 2], 0., 1.).is_err()
        );
    }
}
