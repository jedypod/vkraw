//! Float32 throughout: match CFA/pipeline and Vulkan storage, without a hidden
//! float64 solve. CPU/GPU reduction order may differ; retain the best true
//! residual iterate rather than promising bit-identical solver trajectories.
//! One-RHS compact symmetric Galerkin multigrid-PCG, shared CPU/GPU model.
//! Aggregate 2x2 cells; restrict by sums and prolong by injection (P transpose).
//! Two weighted-Jacobi sweeps before AND after coarse correction make the
//! preconditioner symmetric. A terminal <=64-row Cholesky inverse is reused.
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::collections::HashMap;
/// The accepted defaults are budgets, not a promise of full convergence.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub max_iterations: usize,
    pub tolerance: f64,
    /// Minimum neighbor conductance; positive values keep fixed donors coupled.
    pub edge_floor: f32,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            max_iterations: 8,
            tolerance: 0.0001,
            edge_floor: 0.01,
        }
    }
}
impl Settings {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.max_iterations <= u32::MAX as usize,
            "minrest iteration budget exceeds u32"
        );
        ensure!(
            (self.tolerance as f32).is_finite() && (self.tolerance as f32) > 0.,
            "minrest tolerance must be finite and positive"
        );
        ensure!(
            self.edge_floor.is_finite() && self.edge_floor > 0. && self.edge_floor <= 1.,
            "minrest edge floor must be finite and in (0, 1]"
        );
        Ok(())
    }
}
#[derive(Clone, Debug)]
pub struct Row {
    pub diagonal: f32,
    pub column: [i32; 4],
    pub weight: [f32; 4],
}
impl Default for Row {
    fn default() -> Self {
        Self {
            diagonal: 0.,
            column: [-1; 4],
            weight: [0.; 4],
        }
    }
}
impl Row {
    fn multiply(&self, x: &[f32], i: usize) -> f32 {
        let mut v = self.diagonal * x[i];
        for k in 0..4 {
            if self.column[k] >= 0 {
                v -= self.weight[k] * x[self.column[k] as usize];
            }
        }
        v
    }
}
#[derive(Default)]
pub struct Level {
    pub rows: Vec<Row>,
    pub parent: Vec<usize>,
    pub children: Vec<[i32; 4]>,
    pub inverse: Vec<f32>,
    xy: Vec<[i32; 2]>,
}
#[derive(Default)]
pub struct System {
    pub levels: Vec<Level>,
    pub rhs: Vec<f32>,
    pub mean: f32,
    pub scale: f32,
    pub pixels: Vec<usize>,
}
impl System {
    pub(super) fn build(&mut self, rows: Vec<Row>, xy: Vec<[i32; 2]>) -> Result<()> {
        self.scale = self.scale.max(1.);
        self.levels.push(Level {
            rows,
            xy,
            ..Default::default()
        });
        while self.levels.last().unwrap().rows.len() > 64 {
            let fine = self.levels.last_mut().unwrap();
            let mut coarse = Level::default();
            let mut index = HashMap::with_capacity(fine.rows.len());
            for (i, &[x, y]) in fine.xy.iter().enumerate() {
                let q = [x / 2, y / 2];
                let next = coarse.rows.len();
                let j = *index.entry(q).or_insert_with(|| {
                    coarse.rows.push(Row::default());
                    coarse.xy.push(q);
                    coarse.children.push([-1; 4]);
                    next
                });
                fine.parent.push(j);
                coarse.children[j][((y & 1) * 2 + (x & 1)) as usize] = i as i32;
            }
            for (i, r) in fine.rows.iter().enumerate() {
                let j = fine.parent[i];
                coarse.rows[j].diagonal += r.diagonal;
                for k in 0..4 {
                    if r.column[k] < 0 {
                        continue;
                    }
                    let jj = fine.parent[r.column[k] as usize];
                    if j == jj {
                        coarse.rows[j].diagonal -= r.weight[k];
                    } else {
                        coarse.rows[j].column[k] = jj as i32;
                        coarse.rows[j].weight[k] += r.weight[k];
                    }
                }
            }
            // Coordinates are assembly-only; retain only GPU/CPU solve data.
            fine.xy.clear();
            fine.xy.shrink_to_fit();
            self.levels.push(coarse);
        }
        let last = self.levels.last_mut().unwrap();
        let n = last.rows.len();
        let mut l = vec![0.; n * n];
        for (i, r) in last.rows.iter().enumerate() {
            l[i * n + i] = r.diagonal;
            for k in 0..4 {
                if r.column[k] >= 0 {
                    l[i * n + r.column[k] as usize] -= r.weight[k];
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
                    ensure!(v > 0. && v.is_finite(), "singular minrest coarse matrix");
                    l[i * n + j] = v.sqrt();
                } else {
                    l[i * n + j] = v / l[j * n + j];
                }
            }
        }
        last.inverse.resize(n * n, 0.);
        for col in 0..n {
            let mut v = vec![0.; n];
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
                last.inverse[i * n + col] = value;
            }
        }
        last.xy = Vec::new();
        Ok(())
    }
    pub fn solve_cpu(&self, settings: Settings) -> Result<Vec<f32>> {
        settings.validate()?;
        if self.rhs.is_empty() {
            return Ok(Vec::new());
        }
        let n = self.rhs.len();
        let mut x = vec![self.mean; n];
        let mut best = x.clone();
        let mut r = vec![0.; n];
        let mut z = vec![0.; n];
        let mut p = vec![0.; n];
        let mut ap = vec![0.; n];
        let mut work: Vec<_> = self
            .levels
            .iter()
            .map(|l| Work::new(l.rows.len()))
            .collect();
        self.multiply(&x, &mut ap);
        for i in 0..n {
            r[i] = self.rhs[i] - ap[i];
        }
        let mut norm = self.norm(&r);
        let mut best_norm = norm;
        let tol = settings.tolerance as f32 * self.scale;
        if norm > tol && settings.max_iterations > 0 {
            self.precondition(&r, &mut z, &mut work);
            p.copy_from_slice(&z);
            let mut rz = dot(&r, &z);
            for iteration in 0..settings.max_iterations {
                self.multiply(&p, &mut ap);
                let pap = dot(&p, &ap);
                if !(pap > 0. && pap.is_finite() && rz > 0. && rz.is_finite()) {
                    break;
                }
                let alpha = rz / pap;
                for i in 0..n {
                    x[i] += alpha * p[i];
                }
                // True residual every step, rather than a drifting recursive
                // residual. Save the best finite estimate, not simply step 8.
                self.multiply(&x, &mut ap);
                for i in 0..n {
                    r[i] = self.rhs[i] - ap[i];
                }
                norm = self.norm(&r);
                if norm.is_finite() && norm < best_norm {
                    best_norm = norm;
                    best.copy_from_slice(&x);
                }
                if !norm.is_finite()
                    || norm > 8. * best_norm.max(1e-14)
                    || norm <= tol
                    || iteration + 1 == settings.max_iterations
                {
                    break;
                }
                self.precondition(&r, &mut z, &mut work);
                let next = dot(&r, &z);
                let beta = next / rz;
                rz = next;
                for i in 0..n {
                    p[i] = z[i] + beta * p[i];
                }
            }
        }
        ensure!(
            best.iter().all(|v| v.is_finite()),
            "nonfinite minrest solve"
        );
        Ok(best)
    }
    fn multiply(&self, x: &[f32], out: &mut [f32]) {
        if out.len() > 65536 {
            out.par_iter_mut()
                .enumerate()
                .for_each(|(i, v)| *v = self.levels[0].rows[i].multiply(x, i));
        } else {
            for (i, v) in out.iter_mut().enumerate() {
                *v = self.levels[0].rows[i].multiply(x, i);
            }
        }
    }
    fn norm(&self, r: &[f32]) -> f32 {
        r.iter()
            .zip(&self.levels[0].rows)
            .map(|(v, row)| v.abs() / row.diagonal)
            .fold(0., f32::max)
    }
    fn precondition(&self, r: &[f32], z: &mut [f32], work: &mut [Work]) {
        work[0].rhs.copy_from_slice(r);
        work[0].x.fill(0.);
        cycle(&self.levels, work);
        z.copy_from_slice(&work[0].x);
    }
}
struct Work {
    x: Vec<f32>,
    tmp: Vec<f32>,
    rhs: Vec<f32>,
}
impl Work {
    fn new(n: usize) -> Self {
        Self {
            x: vec![0.; n],
            tmp: vec![0.; n],
            rhs: vec![0.; n],
        }
    }
}
fn smooth(l: &Level, w: &mut Work) {
    let compute = |i: usize| {
        w.x[i] + (2. / 3.) * (w.rhs[i] - l.rows[i].multiply(&w.x, i)) / l.rows[i].diagonal
    };
    if l.rows.len() > 65536 {
        w.tmp
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v = compute(i));
    } else {
        for (i, v) in w.tmp.iter_mut().enumerate() {
            *v = compute(i);
        }
    }
    std::mem::swap(&mut w.x, &mut w.tmp);
}
fn cycle(levels: &[Level], work: &mut [Work]) {
    let fine = &levels[0];
    let (f, remaining) = work.split_first_mut().unwrap();
    let n = f.x.len();
    if levels.len() == 1 {
        for i in 0..n {
            let mut v = 0.;
            for j in 0..n {
                v += fine.inverse[i * n + j] * f.rhs[j];
            }
            f.x[i] = v;
        }
        return;
    }
    smooth(fine, f);
    smooth(fine, f);
    let coarse = &levels[1];
    let c = &mut remaining[0];
    for j in 0..c.x.len() {
        let mut v = 0.;
        for i in coarse.children[j] {
            if i >= 0 {
                let i = i as usize;
                v += f.rhs[i] - fine.rows[i].multiply(&f.x, i);
            }
        }
        c.rhs[j] = v;
        c.x[j] = 0.;
    }
    cycle(&levels[1..], remaining);
    let c = &remaining[0];
    for i in 0..n {
        f.x[i] += c.x[fine.parent[i]];
    }
    smooth(fine, f);
    smooth(fine, f);
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
